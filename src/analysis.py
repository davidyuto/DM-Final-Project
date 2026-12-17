"""§4 exploratory analysis (train only) and §8 analysis (effects, slices, errors)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

import config as C
from src import metrics as M
from src.cv import purge_tail, select
from src.features import EXPECTED_SIGN, FEATURE_TO_GROUP, HYPOTHESIS


# ----------------------------------------------------------------------------
# §4 Exploratory feature analysis — call with the TRAINING portion only
# ----------------------------------------------------------------------------
def univariate_table(df_train: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per feature: mean monthly Spearman IC, NW t, MI with the label, expected sign."""
    rows = []
    sub = df_train.sample(min(len(df_train), 50_000), random_state=C.SEED)
    mi = mutual_info_classif(sub[features], sub["label"], random_state=C.SEED)
    for f, m in zip(features, mi):
        ic = M.monthly_ic(df_train, score=f)
        mean, _, t = M.newey_west_t(ic)
        exp = EXPECTED_SIGN.get(f, 0)
        rows.append({"feature": f, "group": FEATURE_TO_GROUP.get(f), "hypothesis":
                     HYPOTHESIS.get(FEATURE_TO_GROUP.get(f), "-"), "expected_sign": exp,
                     "ic_mean": mean, "ic_nw_t": t, "mutual_info": m,
                     "sign_ok": (np.sign(mean) == exp) if exp else np.nan})
    return pd.DataFrame(rows).sort_values("mutual_info", ascending=False).reset_index(drop=True)


def quintile_returns(df_train: pd.DataFrame, feature: str, n: int = 5) -> pd.Series:
    """Average next-month return by feature quintile (the §4 'target vs feature' plot)."""
    q = np.ceil(df_train.groupby(level="date")[feature].rank(pct=True, method="first") * n)
    return df_train.groupby(q)["fwd_ret"].mean()


def vif(df: pd.DataFrame, features: list[str]) -> pd.Series:
    """Variance inflation factors = diag(inverse correlation matrix)."""
    R = df[features].corr().to_numpy()
    return pd.Series(np.diag(np.linalg.pinv(R)), index=features, name="VIF").sort_values(ascending=False)


# ----------------------------------------------------------------------------
# §8.1 Permutation importance with block-bootstrap CIs
# ----------------------------------------------------------------------------
def permutation_importance(model, d_eval: pd.DataFrame, features: list[str],
                           n_repeats: int = 5, seed: int = C.SEED) -> pd.DataFrame:
    """Drop in mean monthly IC when one feature is shuffled *within each month*.

    Shuffling within month keeps the time structure intact; the CI comes from a
    block bootstrap over the monthly IC-drop series.
    """
    rng = np.random.default_rng(seed)
    base = M.monthly_ic(d_eval.assign(score=model.score(d_eval)))
    dates = d_eval.index.get_level_values("date")
    rows = []
    for f in features:
        drops = []
        for _ in range(n_repeats):
            d = d_eval.copy()
            d[f] = d.groupby(dates)[f].transform(lambda s: rng.permutation(s.to_numpy()))
            drops.append(base - M.monthly_ic(d.assign(score=model.score(d))))
        drop = pd.concat(drops, axis=1).mean(axis=1)
        lo, hi = M.block_bootstrap_ci(drop)
        rows.append({"feature": f, "group": FEATURE_TO_GROUP.get(f), "ic_drop": drop.mean(),
                     "ci_lo": lo, "ci_hi": hi, "significant": lo > 0})
    return pd.DataFrame(rows).sort_values("ic_drop", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# §8 Slices
# ----------------------------------------------------------------------------
def add_sectors(panel: pd.DataFrame, path=C.DATA_DIR / "sectors.csv") -> pd.DataFrame:
    """B3: attach the GICS sector of each ticker (data/sectors.csv, scripts/fetch_sectors.py)."""
    if not path.exists():
        print(f"[sectors] {path} not found - sector slices skipped (run scripts/fetch_sectors.py)")
        return panel
    sec = pd.read_csv(path).set_index("ticker")["sector"]
    out = panel.copy()
    out["sector"] = panel.index.get_level_values("ticker").map(sec).fillna("Unknown")
    return out


def slice_performance(pred: pd.DataFrame) -> pd.DataFrame:
    """Metrics by size tercile (dollar volume), by year, by market regime and by sector.

    Within a sector the cross-section is small (~15-80 stocks), so sector-level IC is
    noisy; with_portfolio=False because a top-20% book inside one sector is not traded.
    """
    rows = []
    dates = pred.index.get_level_values("date")

    t = np.ceil(pred.groupby(level="date")["dollar_vol_raw"].rank(pct=True, method="first") * 3)
    size = t.map({1.0: "small", 2.0: "mid", 3.0: "large"})
    for lab in ["small", "mid", "large"]:
        d = pred[size == lab]
        rows.append({"slice": f"size={lab}", **M.evaluate(d, with_portfolio=False)})
    for y in sorted(dates.year.unique()):
        d = pred[dates.year == y]
        rows.append({"slice": f"year={y}", **M.evaluate(d, with_portfolio=False)})
    for name, (a, b) in C.REGIMES.items():
        m = (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b) + pd.offsets.MonthEnd(0))
        if m.sum() > 0:
            rows.append({"slice": name, **M.evaluate(pred[m], with_portfolio=False)})
    if "sector" in pred.columns:
        for sec in sorted(pred["sector"].unique()):
            d = pred[pred["sector"] == sec]
            rows.append({"slice": f"sector={sec}", "n_stocks_per_month": d.groupby(level="date").size().mean(),
                         "top20_share": _top_share(pred, pred["sector"] == sec),
                         **M.evaluate(d, with_portfolio=False)})
    return pd.DataFrame(rows)


def _top_share(pred: pd.DataFrame, mask: pd.Series) -> float:
    """Share of the model's top-20% picks that fall in `mask` (sector tilt of the book)."""
    pct = pred.groupby(level="date")["score"].rank(pct=True, method="first")
    top = pct > 1 - C.TOP_Q
    return float(mask[top].mean())


# ----------------------------------------------------------------------------
# §8.2 Error analysis
# ----------------------------------------------------------------------------
def monthly_context(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per month: IC, vol-neutral IC, market return, dispersion, realised vol, mean |error|.

    Used to relate *when* the model fails to the market state (B2).
    """
    g = pred.groupby(level="date")
    ctx = pd.DataFrame({
        "ic": M.monthly_ic(pred),
        "vol_neutral_ic": M.vol_neutral_ic(pred) if "vol_60d" in pred.columns else np.nan,
        "mkt_ret": g["fwd_ret"].mean(),
        "dispersion": g["fwd_ret"].std(),                 # cross-sectional std of fwd returns
        "mean_abs_error": (pred["label"] - pred["score"]).abs().groupby(level="date").mean(),
    })
    if "fwd_vol" in pred.columns:
        ctx["mean_fwd_vol"] = g["fwd_vol"].mean()
    if "raw_r_1m" in pred.columns:
        ctx["mkt_prev_1m"] = g["raw_r_1m"].mean()        # market return over the month before t
    return ctx


def error_cases(pred: pd.DataFrame, k: int = C.N_ERROR_CASES) -> pd.DataFrame:
    """Largest over- and under-estimates in the evaluation predictions.

    over  = highest predicted probability among stocks that ended in the bottom 20%
    under = lowest predicted probability among stocks that ended in the top 20%
    error = label - predicted probability

    B2 context: realised volatility over the holding window (`fwd_vol`), the stock's
    previous-month return (`prev_ret_1m`), and that month's IC / market return /
    dispersion, so each case can be read against the market state it happened in.
    """
    p = pred.copy()
    p["score_pct"] = p.groupby(level="date")["score"].rank(pct=True)
    p["error"] = p["label"] - p["score"]
    if "raw_r_1m" in p.columns:
        p["prev_ret_1m"] = p["raw_r_1m"]
    if "fwd_vol" in p.columns and "raw_vol_60d" in p.columns:
        p["vol_surprise"] = p["fwd_vol"] / p["raw_vol_60d"]   # >1: riskier than its history
    ctx = monthly_context(pred).add_prefix("month_")
    p = p.join(ctx, on="date")
    over = p[p["fwd_rank"] <= 0.2].nlargest(k, "score").assign(kind="over-estimated")
    under = p[p["label"] == 1].nsmallest(k, "score").assign(kind="under-estimated")
    first = ["kind", "score", "score_pct", "label", "error", "fwd_ret", "fwd_rank", "fwd_vol",
             "vol_surprise", "prev_ret_1m", "sector"] + list(ctx.columns)
    out = pd.concat([over, under])
    cols = [c for c in first if c in out.columns] + [c for c in out.columns if c.startswith("raw_")]
    return out[cols].reset_index()


def error_profile(pred: pd.DataFrame) -> pd.DataFrame:
    """Shared pattern of the errors: average characteristics of groups of picks.

    Groups (each month, then pooled): every stock; the model's top-20% picks; picks
    that hit the top 20% ("hit"); picks that landed in the bottom 20% ("miss"); and
    true winners the model ranked in its bottom 20% ("missed winner").
    """
    p = pred.copy()
    pct = p.groupby(level="date")["score"].rank(pct=True, method="first")
    top, bottom = pct > 1 - C.TOP_Q, pct <= C.TOP_Q
    groups = {"all stocks": pd.Series(True, index=p.index), "top-20% picks": top,
              "hit (pick, top 20%)": top & (p["label"] == 1),
              "miss (pick, bottom 20%)": top & (p["fwd_rank"] <= C.TOP_Q),
              "missed winner (bottom pick, top 20%)": bottom & (p["label"] == 1)}
    if "fwd_vol" in p.columns and "raw_vol_60d" in p.columns:
        p["vol_surprise"] = p["fwd_vol"] / p["raw_vol_60d"]
    cols = [c for c in ["fwd_ret", "fwd_vol", "vol_surprise", "raw_vol_60d", "raw_r_1m", "raw_mom_12_1",
                        "raw_high52_ratio", "raw_log_price", "raw_log_dollar_vol", "raw_beta_252d"]
            if c in p.columns]
    rows = []
    for name, m in groups.items():
        rows.append({"group": name, "n": int(m.sum()), "share_of_month": float(m.mean()),
                     **p.loc[m, cols].median().to_dict()})
    return pd.DataFrame(rows)


RESIDUAL_FEATURES = ["vol_60d", "fwd_vol", "r_1m", "mom_12_1", "log_price", "log_dollar_vol"]


def residual_by_feature(pred: pd.DataFrame, features=RESIDUAL_FEATURES, n: int = 10) -> pd.DataFrame:
    """Mean residual (label - score) by monthly decile of each feature.

    A flat line at 0 = no systematic error along that feature. `fwd_vol` is the
    realised holding-period volatility (not known at t): it shows whether errors are
    concentrated in stocks that turned out riskier than expected.
    """
    p = pred.assign(resid=pred["label"] - pred["score"])
    rows = []
    for f in features:
        col = f if f == "fwd_vol" else f"raw_{f}"
        if col not in p.columns:
            continue
        dec = np.ceil(p.groupby(level="date")[col].rank(pct=True, method="first") * n)
        g = p.groupby(dec)
        rows.append(pd.DataFrame({"feature": f, "decile": g.size().index.astype(int),
                                  "mean_resid": g["resid"].mean().values,
                                  "hit_rate": g["label"].mean().values,
                                  "mean_score": g["score"].mean().values,
                                  "mean_fwd_ret": g["fwd_ret"].mean().values}))
    return pd.concat(rows, ignore_index=True)


def ic_drivers(ctx: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of the monthly IC (and vol-neutral IC) with the market state."""
    rows = []
    for target in ("ic", "vol_neutral_ic"):
        if target not in ctx or ctx[target].isna().all():
            continue
        for x in [c for c in ("mkt_ret", "mkt_prev_1m", "dispersion", "mean_fwd_vol") if c in ctx]:
            d = ctx[[target, x]].dropna()
            r = stats.spearmanr(d[target], d[x])
            rows.append({"target": target, "driver": x, "spearman_rho": r.statistic,
                         "p_value": r.pvalue, "n_months": len(d)})
    return pd.DataFrame(rows)


def residual_by_month(pred: pd.DataFrame) -> pd.Series:
    """Monthly IC over time — look for shared failure patterns (regime breaks)."""
    return M.monthly_ic(pred)


# ----------------------------------------------------------------------------
# Robustness: walk-forward, retrained every year (expanding window)
# ----------------------------------------------------------------------------
def walk_forward(model_factory, df: pd.DataFrame, min_years: int = C.WALK_FORWARD_MIN_YEARS,
                 last_year: int | None = None):
    """Retrain every January on all earlier years; predict that year.

    `last_year` caps the evaluated years (keeps the test segment untouched).
    """
    dates = df.index.get_level_values("date")
    years = sorted(dates.year.unique())
    months = np.sort(np.unique(dates))
    preds = []
    for y in years[min_years:]:
        if last_year is not None and y > last_year:
            break
        tr_m = purge_tail(months[pd.DatetimeIndex(months).year < y])
        te_m = months[pd.DatetimeIndex(months).year == y]
        model = model_factory()
        d_tr, d_te = select(df, tr_m), select(df, te_m)
        model.fit(d_tr)
        keep = [c for c in ("label", "label_raw", "fwd_ret", "fwd_rank", "fwd_vol", "dollar_vol_raw",
                            "vol_60d", "sector") if c in d_te.columns]
        preds.append(d_te[keep].assign(score=model.score(d_te)))
        print(f"[walk-forward] {y}: train {len(d_tr):,} rows, test {len(d_te):,} rows")
    return pd.concat(preds)


def regime_returns(pred: pd.DataFrame) -> pd.DataFrame:
    """Cumulative net return of the top-20% book vs the EW market in each C.REGIMES window."""
    from src.backtest import portfolio_returns
    pr = portfolio_returns(pred)
    rows = []
    for name, (a, b) in C.REGIMES.items():
        w = pr[(pr.index >= pd.Timestamp(a)) & (pr.index <= pd.Timestamp(b) + pd.offsets.MonthEnd(0))]
        if len(w) == 0:
            continue
        rows.append({"regime": name, "n_months": len(w),
                     "cum_net": float((1 + w["net"]).prod() - 1),
                     "cum_mkt": float((1 + w["mkt"]).prod() - 1),
                     "excess": float((1 + w["net"]).prod() - (1 + w["mkt"]).prod()),
                     "ic_mean": float(M.monthly_ic(pred.loc[w.index]).mean())})
    return pd.DataFrame(rows)
