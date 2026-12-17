"""§4–§5.1 Feature engineering, label construction and the monthly panel.

All rolling windows are trailing (look-back only). Features are sampled at the
last trading day of each month t; the label uses prices from t+1 onwards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

# ----------------------------------------------------------------------------
# Feature catalogue: group -> features, and the sign each hypothesis predicts
# ----------------------------------------------------------------------------
FEATURE_GROUPS = {
    "momentum": ["mom_6_1", "mom_12_1"],                      # H1 (+)
    "reversal": ["r_1m", "r_1w"],                             # H2 (-)
    "risk":     ["vol_60d", "dvol_60d", "beta_252d"],         # H3 (-) low-vol anomaly
    "volume":   ["vol_ratio_1_12", "log_dollar_vol"],         # H4
    "pattern":  ["high52_ratio", "max_ret_1m", "skew_60d"],   # H5
    "raw":      ["log_price", "log_volume_1m", "hl_range_1m"],
}
EXPECTED_SIGN = {
    "mom_6_1": +1, "mom_12_1": +1,
    "r_1m": -1, "r_1w": -1,
    "vol_60d": -1, "dvol_60d": -1, "beta_252d": -1,
    "vol_ratio_1_12": +1, "log_dollar_vol": -1,
    "high52_ratio": +1, "max_ret_1m": -1, "skew_60d": -1,
    "log_price": 0, "log_volume_1m": 0, "hl_range_1m": 0,   # 0 = no prior
}
HYPOTHESIS = {"momentum": "H1", "reversal": "H2", "risk": "H3",
              "volume": "H4", "pattern": "H5", "raw": "-"}

# Set A: only quantities that are (near-)direct transforms of the raw OHLCV columns
SET_A = ["r_1w", "r_1m", "log_price", "log_volume_1m", "hl_range_1m"]
# Set C: raw + engineered
SET_C = [f for g in FEATURE_GROUPS.values() for f in g]
FEATURE_TO_GROUP = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
# Level variables most exposed to survivorship bias (current constituents only)
SIZE_PRICE_FEATURES = ["log_price", "log_dollar_vol", "log_volume_1m"]


# ----------------------------------------------------------------------------
# Daily feature matrices
# ----------------------------------------------------------------------------
def _roll(x: pd.DataFrame, w: int, mp: float = 0.67):
    return x.rolling(w, min_periods=max(2, int(w * mp)))


def daily_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Return between consecutive *traded* days: a suspension is bridged, not filled."""
    prev = px.ffill().shift(1)
    return (px / prev - 1).where(px.notna())


def compute_daily_features(w: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    px = w["px"]
    pff = px.ffill(limit=C.MAX_STALE_DAYS)
    r = daily_returns(px)
    vol = w["volume"]
    mkt = r.mean(axis=1)                         # equal-weighted market (in-sample universe)

    f = {}
    # H1 momentum (skip the most recent month)
    f["mom_6_1"] = pff.shift(21) / pff.shift(126) - 1
    f["mom_12_1"] = pff.shift(21) / pff.shift(252) - 1
    # H2 short-term reversal
    f["r_1m"] = pff / pff.shift(21) - 1
    f["r_1w"] = pff / pff.shift(5) - 1
    # H3 risk
    f["vol_60d"] = _roll(r, 60).std()
    f["dvol_60d"] = np.sqrt(_roll(r.clip(upper=0) ** 2, 60).mean())
    M = pd.DataFrame(np.broadcast_to(mkt.values[:, None], r.shape),
                     index=r.index, columns=r.columns).where(r.notna())
    rb = lambda x: _roll(x, 252, 0.5).mean()
    cov = rb(r * M) - rb(r) * rb(M)
    var = rb(M * M) - rb(M) ** 2
    f["beta_252d"] = cov / var
    # H4 volume / liquidity
    # NOTE: raw volume is not split-adjusted; the 1m/12m ratio jumps around splits.
    f["vol_ratio_1_12"] = _roll(vol, 21).mean() / _roll(vol, 252).mean()
    f["log_dollar_vol"] = np.log1p(_roll(w["dollar_vol"], 21).mean())
    # H5 price pattern
    f["high52_ratio"] = pff / _roll(pff, 252, 0.8).max()
    f["max_ret_1m"] = _roll(r, 21).max()
    f["skew_60d"] = _roll(r, 60).skew()
    # raw-ish
    f["log_price"] = np.log(w["close"].ffill(limit=C.MAX_STALE_DAYS))
    f["log_volume_1m"] = np.log1p(_roll(vol, 21).mean())
    if "high" in w and "low" in w:
        f["hl_range_1m"] = _roll((w["high"] - w["low"]) / px, 21).mean()
    else:
        f["hl_range_1m"] = _roll(r.abs(), 21).mean()
    return f


# ----------------------------------------------------------------------------
# Monthly panel
# ----------------------------------------------------------------------------
def month_end_positions(index: pd.DatetimeIndex) -> pd.Series:
    """Integer position of the last trading day of each calendar month."""
    pos = pd.Series(np.arange(len(index)), index=index)
    return pos.groupby(index.to_period("M")).max()


def build_panel(w: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row = (month-end date, ticker). Contains features, fwd_ret and label."""
    px = w["px"]
    feats = compute_daily_features(w)
    me = month_end_positions(px.index).values
    dates = px.index[me]

    # Label: P[t+1+H] / P[t+1] - 1  (returns of trading days t+2 .. t+1+H)
    entry = px.shift(-C.SKIP_DAYS)
    exit_ = px.shift(-(C.SKIP_DAYS + C.HORIZON_DAYS))
    fwd = exit_ / entry - 1
    # Realised volatility over the same window (error analysis only, never a feature)
    r = daily_returns(px)
    fwd_vol = r.rolling(C.HORIZON_DAYS, min_periods=C.HORIZON_DAYS // 2).std() \
               .shift(-(C.SKIP_DAYS + C.HORIZON_DAYS))

    # Universe filters at t
    first_pos = px.notna().values.argmax(axis=0)                       # first valid day
    hist_ok = (np.arange(len(px))[:, None] - first_pos[None, :]) >= C.MIN_HISTORY_DAYS
    hist_ok = pd.DataFrame(hist_ok, index=px.index, columns=px.columns)
    traded = (w["volume"].fillna(0) > 0).astype(float).rolling(21, min_periods=1).sum() > 0
    priced = px.ffill(limit=C.MAX_STALE_DAYS).notna()
    eligible = hist_ok & traded & priced

    def at_me(df):
        return df.iloc[me].set_axis(dates).stack(future_stack=True)

    panel = pd.DataFrame({k: at_me(v) for k, v in feats.items()})
    panel["fwd_ret"] = at_me(fwd)
    panel["fwd_vol"] = at_me(fwd_vol)
    panel["dollar_vol_raw"] = at_me(_roll(w["dollar_vol"], 21).mean())  # for size slices
    panel["eligible"] = at_me(eligible)
    panel.index.names = ["date", "ticker"]

    panel = panel[panel["eligible"].fillna(False).astype(bool)].drop(columns="eligible")
    panel = drop_excluded(panel, px.index, me)
    panel = panel.dropna(subset=["mom_12_1"])        # 13-month history requirement
    panel = panel.dropna(subset=["fwd_ret"])          # last month / delisted -> no label
    n = panel.groupby(level="date")["fwd_ret"].transform("size")
    panel = panel[n >= C.MIN_STOCKS_PER_MONTH]        # thin early cross-sections
    panel = add_label(panel)
    print(f"[panel] {len(panel):,} rows, {panel.index.get_level_values('date').nunique()} months, "
          f"positive rate {panel['label'].mean():.3f}")
    return panel


def drop_excluded(panel: pd.DataFrame, cal: pd.DatetimeIndex, me: np.ndarray,
                  exclude=C.EXCLUDE) -> pd.DataFrame:
    """Drop rows of `C.EXCLUDE` tickers whose windows contain a bad price.

    A price error on day b reaches the features at month-end p if p - LOOKBACK <= b <= p
    (the longest look-back is 252 days, plus the forward-fill limit), and the label at p
    if p + 1 <= b <= p + SKIP + HORIZON. So the affected p lie in [b - 22, b + 257].
    """
    if not exclude:
        return panel
    lookback = 252 + C.MAX_STALE_DAYS
    fwd = C.SKIP_DAYS + C.HORIZON_DAYS
    months = cal.to_period("M")
    drop = []
    for ticker, month in exclude:
        pos = np.flatnonzero(months == pd.Period(month, "M"))
        if len(pos) == 0:
            continue
        hit = (me >= pos.min() - fwd) & (me <= pos.max() + lookback)
        drop += [(d, ticker) for d in cal[me[hit]]]
    mask = panel.index.isin(drop)
    print(f"[panel] EXCLUDE: dropped {mask.sum()} rows "
          f"({', '.join(f'{t} {m}' for t, m in exclude)})")
    return panel[~mask]


def add_label(panel: pd.DataFrame, q: float = C.TOP_Q) -> pd.DataFrame:
    """`label` (raw fwd_ret, top q) and `label_vol_adj` (fwd_ret / vol_60d, top q).

    vol_60d is the trailing 60-day volatility at t (raw, before normalisation), so the
    risk-adjusted target uses no information beyond t other than fwd_ret itself.
    """
    panel = panel.copy()
    pct = panel.groupby(level="date")["fwd_ret"].rank(pct=True, method="first")
    panel["fwd_rank"] = pct
    panel["label"] = (pct > 1 - q).astype(int)

    vol = panel["vol_60d"].fillna(panel.groupby(level="date")["vol_60d"].transform("median"))
    panel["fwd_ret_vol_adj"] = panel["fwd_ret"] / vol
    pct_va = panel.groupby(level="date")["fwd_ret_vol_adj"].rank(pct=True, method="first")
    panel["label_vol_adj"] = (pct_va > 1 - q).astype(int)
    return panel


def set_label_mode(panel: pd.DataFrame, mode: str = C.LABEL_MODE) -> pd.DataFrame:
    """Point `label` at the requested target. Every model and metric reads `label`."""
    if mode == "raw":
        return panel
    if mode == "vol_adj":
        if "label_raw" in panel.columns:
            return panel
        return panel.assign(label_raw=panel["label"], label=panel["label_vol_adj"])
    raise ValueError(f"unknown LABEL_MODE {mode!r}")


# ----------------------------------------------------------------------------
# Cross-sectional normalisation (per month, therefore leakage-free)
# ----------------------------------------------------------------------------
def cs_normalize(panel: pd.DataFrame, cols: list[str], method: str = C.CS_NORMALIZE,
                 winsor: tuple[float, float] = C.WINSOR) -> pd.DataFrame:
    """Winsorize each feature at the monthly 1%/99% quantiles, then rank or z-score.

    The raw (un-normalised) values are kept with a `raw_` prefix for EDA and the
    error analysis.
    """
    out = panel.copy()
    g = panel.groupby(level="date")[cols]
    lo, hi = g.transform(lambda s: s.quantile(winsor[0])), g.transform(lambda s: s.quantile(winsor[1]))
    x = panel[cols].clip(lo, hi, axis=None)
    for c in cols:
        out[f"raw_{c}"] = panel[c]
    gx = x.groupby(level="date")
    if method == "rank":
        n = gx.transform("count")
        z = (gx.rank(method="average") - 0.5) / n
        out[cols] = z.fillna(0.5)
    elif method == "zscore":
        z = (x - gx.transform("mean")) / gx.transform("std")
        out[cols] = z.fillna(0.0)
    else:
        raise ValueError(method)
    return out
