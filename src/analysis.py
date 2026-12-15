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
def slice_performance(pred: pd.DataFrame) -> pd.DataFrame:
    """Metrics by size tercile (dollar volume), by year, and by market regime."""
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
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# §8.2 Error analysis
# ----------------------------------------------------------------------------
def error_cases(pred: pd.DataFrame, k: int = C.N_ERROR_CASES) -> pd.DataFrame:
    """Largest over- and under-estimates in the test predictions.

    over  = highest predicted probability among stocks that ended in the bottom 20%
    under = lowest predicted probability among stocks that ended in the top 20%
    error = label - predicted probability
    """
    p = pred.copy()
    p["score_pct"] = p.groupby(level="date")["score"].rank(pct=True)
    p["error"] = p["label"] - p["score"]
    over = p[p["fwd_rank"] <= 0.2].nlargest(k, "score").assign(kind="over-estimated")
    under = p[p["label"] == 1].nsmallest(k, "score").assign(kind="under-estimated")
    cols = ["kind", "score", "score_pct", "label", "error", "fwd_ret", "fwd_rank"] + \
           [c for c in p.columns if c.startswith("raw_")]
    return pd.concat([over, under])[cols].reset_index()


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
        keep = ["label", "fwd_ret", "fwd_rank", "dollar_vol_raw", "vol_60d"]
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
