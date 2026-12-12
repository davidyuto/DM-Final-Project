"""§6.2 Metrics and §7 significance tests.

Prediction frames used everywhere have index (date, ticker) and columns
`score`, `label`, `fwd_ret` (+ anything else).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

import config as C


# ----------------------------------------------------------------------------
# Classification / ranking metrics
# ----------------------------------------------------------------------------
def pr_auc(df: pd.DataFrame, score: str = "score") -> float:
    return float(average_precision_score(df["label"], df[score]))


def precision_at_q(df: pd.DataFrame, score: str = "score", q: float = C.TOP_Q) -> float:
    """Mean over months of: share of true top-20% stocks among the model's top 20%."""
    def _one(g):
        k = max(1, int(np.ceil(q * len(g))))
        return g.nlargest(k, score)["label"].mean()
    return float(df.groupby(level="date").apply(_one).mean())


def monthly_ic(df: pd.DataFrame, score: str = "score") -> pd.Series:
    """Spearman rank IC between score and realised forward return, per month."""
    return df.groupby(level="date").apply(
        lambda g: stats.spearmanr(g[score], g["fwd_ret"]).statistic if len(g) > 5 else np.nan
    ).dropna()


# ----------------------------------------------------------------------------
# Time-series statistics
# ----------------------------------------------------------------------------
def newey_west_t(x, lags: int | None = None) -> tuple[float, float, float]:
    """Mean, HAC (Bartlett) standard error and t-stat of a time series."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    T = len(x)
    if T < 3:
        return np.nan, np.nan, np.nan
    if lags is None:
        lags = int(np.floor(4 * (T / 100) ** (2 / 9)))
    u = x - x.mean()
    s = u @ u / T
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (u[L:] @ u[:-L]) / T
    se = np.sqrt(s / T)
    return float(x.mean()), float(se), float(x.mean() / se) if se > 0 else np.nan


def block_bootstrap_ci(x, stat=np.mean, block: int = C.BOOT_BLOCK, n_boot: int = C.N_BOOT,
                       alpha: float = 0.05, seed: int = C.SEED) -> tuple[float, float]:
    """Moving-block bootstrap CI over months (keeps serial dependence)."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    T = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    starts_max = max(1, T - block + 1)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        st = rng.integers(0, starts_max, n_blocks)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:T]
        boots[b] = stat(x[idx])
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_test(a: pd.Series, b: pd.Series, name_a="A", name_b="B") -> dict:
    """Compare two methods on aligned monthly series (IC or returns): a - b."""
    d = (a - b).dropna()
    mean, se, t = newey_west_t(d)
    lo, hi = block_bootstrap_ci(d)
    p = 2 * (1 - stats.norm.cdf(abs(t))) if np.isfinite(t) else np.nan
    return {"comparison": f"{name_a} - {name_b}", "mean_diff": mean, "nw_t": t, "p_value": p,
            "boot_ci_lo": lo, "boot_ci_hi": hi, "n_months": len(d)}


# ----------------------------------------------------------------------------
# One-stop evaluation
# ----------------------------------------------------------------------------
def evaluate(df: pd.DataFrame, score: str = "score", with_portfolio: bool = True) -> dict:
    from src.backtest import portfolio_returns, perf_stats  # avoid circular import

    ic = monthly_ic(df, score)
    ic_mean, _, ic_t = newey_west_t(ic)
    res = {"pr_auc": pr_auc(df, score), "p_at_20": precision_at_q(df, score),
           "ic_mean": ic_mean, "ic_nw_t": ic_t, "ic_ir": ic.mean() / ic.std() * np.sqrt(12)}
    if with_portfolio:
        res.update(perf_stats(portfolio_returns(df, score)))
    return res


def decision_rule(res: dict) -> bool:
    """§6 threshold: net excess >= 3%/yr vs EW market AND IC Newey-West t >= 2."""
    return bool(res.get("ann_excess_net", -np.inf) >= C.THRESH_EXCESS_ANN
                and res.get("ic_nw_t", -np.inf) >= C.THRESH_IC_NW_T)
