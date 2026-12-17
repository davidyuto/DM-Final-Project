"""Leakage tests on a small synthetic market (no download needed).

1. Features at month-end t do not change when prices after t change.
2. The label is exactly the return over trading days t+2 .. t+22.
3. CV folds: validation months come after training months, with a purge gap.
4. Cross-sectional normalisation uses only the same month.
5. EXCLUDE drops exactly the rows whose windows touch the bad month.
"""
import numpy as np
import pandas as pd
import pytest

import config as C
from src import data as D
from src import features as F
from src.cv import PurgedMonthlySplit, outer_split, purge_tail

N_TICKERS = 40
N_DAYS = 1100
SCALE_FREE = [f for f in F.SET_C if f not in ("log_price", "log_dollar_vol", "beta_252d")]


def make_long(seed=0) -> pd.DataFrame:
    """Random-walk prices with staggered listings and a few suspended days."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=N_DAYS)
    rows = []
    for i in range(N_TICKERS):
        r = rng.normal(0.0003, 0.02, N_DAYS)
        close = 50 * np.exp(np.cumsum(r))
        df = pd.DataFrame({"date": dates, "ticker": f"T{i:02d}", "close": close,
                           "open": close * (1 + rng.normal(0, 0.005, N_DAYS)),
                           "high": close * (1 + rng.uniform(0, 0.02, N_DAYS)),
                           "low": close * (1 - rng.uniform(0, 0.02, N_DAYS)),
                           "volume": rng.integers(1e5, 1e6, N_DAYS).astype(float)})
        df = df.iloc[rng.integers(0, 150) if i % 4 == 0 else 0:]          # late listings
        df = df.drop(df.sample(5, random_state=i).index)                   # suspensions
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def build(long_df):
    w = D.to_wide(long_df)
    return w, F.build_panel(w)


@pytest.fixture(scope="module")
def base():
    long_df = make_long()
    w, panel = build(long_df)
    return long_df, w, panel


def month_ends(w):
    cal = w["px"].index
    return cal, F.month_end_positions(cal).values


# ----------------------------------------------------------------------------
# 1. No look-ahead in the features
# ----------------------------------------------------------------------------
def test_features_ignore_future_prices(base):
    long_df, w, panel = base
    cal, me = month_ends(w)
    t = cal[me[len(me) // 2]]                                  # a month-end in the middle

    rng = np.random.default_rng(1)
    shocked = long_df.copy()
    after = shocked["date"] > t
    for c in ("open", "high", "low", "close"):
        shocked.loc[after, c] *= rng.uniform(0.5, 1.5, after.sum())
    shocked.loc[after, "volume"] *= rng.uniform(0.1, 10, after.sum())
    w2, panel2 = build(shocked)

    # daily feature matrices: identical up to and including t
    f1, f2 = F.compute_daily_features(w), F.compute_daily_features(w2)
    for k in f1:
        pd.testing.assert_frame_equal(f1[k].loc[:t], f2[k].loc[:t], obj=k)

    # monthly panel, raw and normalised: identical for every month-end <= t
    p1 = panel[panel.index.get_level_values("date") <= t]
    p2 = panel2[panel2.index.get_level_values("date") <= t]
    pd.testing.assert_frame_equal(p1[F.SET_C], p2[F.SET_C])
    n1 = F.cs_normalize(p1, F.SET_C)[F.SET_C]
    n2 = F.cs_normalize(p2, F.SET_C)[F.SET_C]
    pd.testing.assert_frame_equal(n1, n2)
    # ... while the labels of months whose window reaches past t did change
    assert not p1["fwd_ret"].equals(p2["fwd_ret"])


# ----------------------------------------------------------------------------
# 2. Label = return over t+2 .. t+22
# ----------------------------------------------------------------------------
def test_label_window(base):
    _, w, panel = base
    px = w["px"]
    pos = pd.Series(np.arange(len(px)), index=px.index)
    r = px / px.shift(1) - 1
    checked = 0
    for (date, ticker), fwd in panel["fwd_ret"].sample(300, random_state=0).items():
        p = pos[date]
        s = px[ticker]
        if s.iloc[p + 1:p + 23].isna().any():                 # suspended inside the window
            continue
        expected = s.iloc[p + C.SKIP_DAYS + C.HORIZON_DAYS] / s.iloc[p + C.SKIP_DAYS] - 1
        assert fwd == pytest.approx(expected, rel=1e-12)
        # same thing as compounding the daily returns of t+2 .. t+22
        compounded = np.prod(1 + r[ticker].iloc[p + 2:p + 23]) - 1
        assert fwd == pytest.approx(compounded, rel=1e-9)
        checked += 1
    assert checked > 200


def test_label_is_top_quintile(base):
    _, _, panel = base
    for _, g in panel.groupby(level="date"):
        pos, neg = g.loc[g["label"] == 1, "fwd_ret"], g.loc[g["label"] == 0, "fwd_ret"]
        assert pos.min() >= neg.max()
        assert abs(len(pos) - C.TOP_Q * len(g)) <= 1


# ----------------------------------------------------------------------------
# 3. CV: validation after training, with a purge gap
# ----------------------------------------------------------------------------
def test_cv_folds_are_purged(base):
    _, w, panel = base
    cal, me = month_ends(w)
    month_pos = pd.Series(me, index=cal[me])
    dates = panel.index.get_level_values("date")
    months = np.sort(dates.unique())
    folds = list(PurgedMonthlySplit().split(panel))
    assert len(folds) == C.N_INNER_SPLITS
    for tr, va in folds:
        tr_m, va_m = np.unique(dates[tr]), np.unique(dates[va])
        assert tr_m.max() < va_m.min()
        between = ((months > tr_m.max()) & (months < va_m.min())).sum()
        assert between >= C.GAP_MONTHS
        # the last training label ends before the first validation label starts
        last_label_end = month_pos[tr_m.max()] + C.SKIP_DAYS + C.HORIZON_DAYS
        first_label_start = month_pos[va_m.min()] + C.SKIP_DAYS
        assert last_label_end < first_label_start


def test_outer_split_order(base):
    _, _, panel = base
    seg = outer_split(panel)
    assert seg["train"].max() < seg["val"].min() <= seg["val"].max() < seg["test"].min()
    n = sum(len(v) for v in seg.values())
    assert n == panel.index.get_level_values("date").nunique()
    fit = purge_tail(seg["train"])
    assert len(fit) == len(seg["train"]) - C.GAP_MONTHS


# ----------------------------------------------------------------------------
# 4. Cross-sectional normalisation sees only its own month
# ----------------------------------------------------------------------------
def test_cs_normalize_is_within_month(base):
    _, _, panel = base
    dates = panel.index.get_level_values("date")
    m = np.sort(dates.unique())[len(dates.unique()) // 2]

    other = panel.copy()
    rng = np.random.default_rng(2)
    not_m = dates != m
    other.loc[not_m, F.SET_C] = rng.normal(size=(not_m.sum(), len(F.SET_C)))

    full = F.cs_normalize(panel, F.SET_C)[F.SET_C]
    changed = F.cs_normalize(other, F.SET_C)[F.SET_C]
    alone = F.cs_normalize(panel[dates == m], F.SET_C)[F.SET_C]
    pd.testing.assert_frame_equal(full[dates == m], changed[dates == m])
    pd.testing.assert_frame_equal(full[dates == m], alone)
    assert ((full > 0) & (full <= 1)).all().all()


# ----------------------------------------------------------------------------
# 5. EXCLUDE removes every row a bad price can reach, and only those
# ----------------------------------------------------------------------------
def test_exclude_covers_contaminated_rows(base):
    long_df, w, panel = base
    cal, me = month_ends(w)
    bad_month = cal[me[len(me) // 2]].to_period("M")
    first_bad = cal[cal.to_period("M") == bad_month][3]       # an unadjusted halving

    shocked = long_df.copy()
    hit = (shocked["ticker"] == "T01") & (shocked["date"] >= first_bad)
    for c in ("open", "high", "low", "close"):
        shocked.loc[hit, c] *= 0.5
    _, panel2 = build(shocked)

    cleaned = F.drop_excluded(panel2, cal, me, exclude=[("T01", str(bad_month))])
    a = panel.xs("T01", level="ticker")
    b = cleaned.xs("T01", level="ticker")
    assert 0 < len(a) - len(b) <= 14                          # ~13 month-ends dropped
    # every kept row looks exactly like the clean data (scale-free features + label)
    pd.testing.assert_frame_equal(a.loc[b.index, SCALE_FREE + ["fwd_ret"]],
                                  b[SCALE_FREE + ["fwd_ret"]], rtol=1e-9)
    # and the rows that were dropped really were contaminated (the window keeps a
    # MAX_STALE_DAYS safety margin, so at most one extra month-end is dropped)
    dropped = a.index.difference(b.index)
    p2 = panel2.xs("T01", level="ticker").loc[dropped]
    diff = (a.loc[dropped, SCALE_FREE + ["fwd_ret"]] - p2[SCALE_FREE + ["fwd_ret"]]).abs()
    assert (diff.max(axis=1) > 1e-9).sum() >= len(dropped) - 1
    # other tickers are untouched
    assert len(cleaned) == len(panel2) - (len(a) - len(b))


# ----------------------------------------------------------------------------
# 6. B1 risk-adjusted label and B2 realised holding-period volatility
# ----------------------------------------------------------------------------
def test_vol_adj_label(base):
    _, _, panel = base
    for _, g in panel.groupby(level="date"):
        x = g["fwd_ret"] / g["vol_60d"].fillna(g["vol_60d"].median())
        pos, neg = x[g["label_vol_adj"] == 1], x[g["label_vol_adj"] == 0]
        assert pos.min() >= neg.max()
        assert abs(len(pos) - C.TOP_Q * len(g)) <= 1
    swapped = F.set_label_mode(panel, "vol_adj")
    assert (swapped["label"] == panel["label_vol_adj"]).all()
    assert (swapped["label_raw"] == panel["label"]).all()
    assert F.set_label_mode(panel, "raw") is panel


def test_fwd_vol_window(base):
    _, w, panel = base
    px = w["px"]
    pos = pd.Series(np.arange(len(px)), index=px.index)
    r = F.daily_returns(px)
    checked = 0
    for (date, ticker), v in panel["fwd_vol"].dropna().sample(200, random_state=0).items():
        p = pos[date]
        window = r[ticker].iloc[p + 2:p + 23]                  # trading days t+2 .. t+22
        if window.isna().any():
            continue
        assert v == pytest.approx(window.std(), rel=1e-9)
        checked += 1
    assert checked > 100


def test_latex_bold_best():
    from src.report import to_latex
    df = pd.DataFrame({"method": ["a", "b", "EW market"], "ic_mean": [0.01, 0.03, 0.5],
                       "turnover": [0.2, 0.4, 0.0], "cv": ["0.289 ± 0.015", "0.301 ± 0.010", None]})
    tex = to_latex(df, bold=True)
    assert r"\textbf{0.030}" in tex and r"\textbf{0.500}" not in tex     # market row skipped
    assert r"\textbf{0.200}" in tex                                        # lower turnover is better
    assert r"\textbf{0.301 $\pm$ 0.010}" in tex


def test_error_analysis_tables(base):
    from src import analysis as A
    _, _, panel = base
    p = F.cs_normalize(panel, F.SET_C)
    pred = p.assign(score=np.random.default_rng(0).random(len(p)))
    ec = A.error_cases(pred, k=3)
    assert list(ec["kind"]) == ["over-estimated"] * 3 + ["under-estimated"] * 3
    assert {"fwd_vol", "prev_ret_1m", "month_ic", "month_mkt_ret"} <= set(ec.columns)
    prof = A.error_profile(pred)
    assert prof.loc[0, "group"] == "all stocks" and prof.loc[0, "n"] == len(pred)
    res = A.residual_by_feature(pred)
    assert set(res["decile"]) == set(range(1, 11))
