"""§3.2 Data: download, load, sanity-check and pivot the daily price data.

The Kaggle dataset layout is detected automatically:
  * one CSV per ticker (ticker taken from the file name), or
  * one long CSV with a ticker/symbol/name column.
If the layout differs, `load_raw` prints the columns it found so you can adapt
`COL_ALIASES`.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

COL_ALIASES = {
    "date": "date", "datetime": "date", "timestamp": "date", "time": "date",
    "ticker": "ticker", "symbol": "ticker", "name": "ticker", "stock": "ticker",
    "open": "open", "high": "high", "low": "low", "close": "close",
    "adj_close": "adj_close", "adjclose": "adj_close", "adjusted_close": "adj_close",
    "close_adj": "adj_close",
    "volume": "volume", "vol": "volume",
}
PRICE_COLS = ["open", "high", "low", "close", "adj_close", "volume"]


# ----------------------------------------------------------------------------
# Download & load
# ----------------------------------------------------------------------------
def download_dataset() -> Path:
    import kagglehub  # imported lazily: only needed once
    path = Path(kagglehub.dataset_download(C.KAGGLE_DATASET))
    print(f"[data] dataset files at: {path}")
    return path


def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for c in df.columns:
        key = re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
        ren[c] = COL_ALIASES.get(key, key)
    df = df.rename(columns=ren)
    return df.loc[:, ~df.columns.duplicated()]      # e.g. both Symbol and Name -> keep first


def load_raw(path: str | Path | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Return a long daily frame: date, ticker, open, high, low, close, [adj_close], volume."""
    cache = C.DATA_DIR / "daily_long.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)

    path = Path(path) if path else download_dataset()
    files = sorted(path.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files under {path}")

    frames = []
    for f in files:
        df = _normalize_cols(pd.read_csv(f))
        if "date" not in df.columns or "close" not in df.columns:
            print(f"[data] skip {f.name}: columns = {list(df.columns)[:12]}")
            continue
        if "ticker" not in df.columns:
            df["ticker"] = f.stem.upper()
        keep = ["date", "ticker"] + [c for c in PRICE_COLS if c in df.columns]
        frames.append(df[keep])
    if not frames:
        raise ValueError("No usable CSV found - adapt COL_ALIASES in src/data.py")

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    for c in PRICE_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    n0 = len(df)
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    df = df.drop_duplicates(["ticker", "date"], keep="last").sort_values(["ticker", "date"])
    print(f"[data] {len(df):,} rows kept of {n0:,}; {df.ticker.nunique()} tickers; "
          f"{df.date.min().date()} -> {df.date.max().date()}")
    df.reset_index(drop=True).to_pickle(cache)
    return df


# ----------------------------------------------------------------------------
# Sanity checks (report these in §3.2)
# ----------------------------------------------------------------------------
def adjustment_report(df: pd.DataFrame, jump: float = 0.5) -> dict:
    """Is the close price adjusted for splits / dividends?

    * If adj_close exists and adj_close/close varies within a ticker, `close` is
      NOT dividend-adjusted -> we use adj_close.
    * Large one-day moves (|r| > `jump`) in the chosen price series are a hint
      of unadjusted splits; inspect them manually.
    """
    rep = {"has_adj_close": "adj_close" in df.columns}
    if rep["has_adj_close"]:
        ratio = (df["adj_close"] / df["close"]).groupby(df["ticker"]).agg(lambda s: s.max() / s.min())
        rep["tickers_with_varying_adj_factor"] = int((ratio > 1.001).sum())
    pcol = "adj_close" if rep["has_adj_close"] else "close"
    r = df.groupby("ticker")[pcol].pct_change(fill_method=None)
    big = df.loc[r.abs() > jump, ["ticker", "date"]].assign(ret=r[r.abs() > jump])
    rep["price_col"] = pcol
    rep["n_abs_daily_ret_gt_50pct"] = int(len(big))
    rep["suspicious_jumps"] = big.sort_values("ret").head(20)
    if not rep["has_adj_close"]:
        print("[data] WARNING: no adj_close column - momentum/returns ignore dividends "
              "and may be distorted by splits. Verify `close` is split-adjusted.")
    return rep


# ----------------------------------------------------------------------------
# Wide matrices (date x ticker) on a common trading calendar
# ----------------------------------------------------------------------------
def to_wide(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pivot to date x ticker matrices. Suspended days stay NaN (no imputation)."""
    # Trading calendar: drop stray dates where only a handful of tickers report.
    counts = df.groupby("date")["ticker"].size()
    typical = counts.rolling(252, min_periods=20, center=False).median().bfill()
    cal = counts.index[counts >= 0.3 * typical]

    def piv(col):
        return df.pivot(index="date", columns="ticker", values=col).reindex(cal)

    out = {"close": piv("close"), "volume": piv("volume")}
    if "adj_close" in df.columns:
        out["px"] = piv("adj_close")
        factor = out["px"] / out["close"]
    else:
        out["px"] = out["close"].copy()
        factor = 1.0
    for c in ("open", "high", "low"):
        if c in df.columns:
            out[c] = piv(c) * factor          # put OHLC on the adjusted scale
    out["dollar_vol"] = out["close"] * out["volume"]  # raw price x raw volume
    print(f"[data] wide matrices: {out['px'].shape[0]} days x {out['px'].shape[1]} tickers")
    return out


def summary_tables(df: pd.DataFrame, panel: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """§3.2 summary statistics tables."""
    tabs = {}
    d = df.assign(year=df["date"].dt.year)
    tabs["stocks_per_year"] = d.groupby("year")["ticker"].nunique().rename("n_stocks").to_frame()
    pcol = "adj_close" if "adj_close" in df.columns else "close"
    r = df.groupby("ticker")[pcol].pct_change(fill_method=None)
    tabs["daily_distribution"] = pd.DataFrame({
        "daily_return": r.describe(percentiles=[.01, .25, .5, .75, .99]),
        "volume": df["volume"].describe(percentiles=[.01, .25, .5, .75, .99]),
    })
    if panel is not None:
        cs = panel.groupby("date").size()
        tabs["cross_section"] = pd.DataFrame({
            "n_months": [cs.size], "mean_stocks": [cs.mean()],
            "min_stocks": [cs.min()], "max_stocks": [cs.max()],
            "n_rows": [len(panel)], "positive_rate": [panel["label"].mean()],
        })
        tabs["fwd_ret_distribution"] = panel["fwd_ret"].describe(
            percentiles=[.01, .25, .5, .75, .99]).to_frame()
    return tabs
