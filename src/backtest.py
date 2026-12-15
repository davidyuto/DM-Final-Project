"""§6.2 Economic evaluation: top-20% equal-weight portfolio with transaction costs.

Timing: scores at month-end t -> trade at t+1 -> hold over trading days t+2..t+22
(the same window as the label, so the backtest return equals `fwd_ret`).
Turnover ignores intra-month weight drift (a standard simplification; state it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C


def portfolio_returns(df: pd.DataFrame, score: str = "score", q: float = C.TOP_Q,
                      cost_bps: float = C.COST_BPS, long_short: bool = False) -> pd.DataFrame:
    rows, prev_w = [], pd.Series(dtype=float)
    for date, g in df.groupby(level="date"):
        g = g.droplevel("date")
        k = max(1, int(np.ceil(q * len(g))))
        top = g.nlargest(k, score)
        w = pd.Series(1.0 / k, index=top.index)
        gross = top["fwd_ret"].mean()
        if long_short:
            bot = g.nsmallest(k, score)
            w = w.sub(pd.Series(1.0 / k, index=bot.index), fill_value=0)
            gross = gross - bot["fwd_ret"].mean()
        traded = w.sub(prev_w, fill_value=0).abs().sum()     # buys + sells, fraction of NAV
        cost = traded * cost_bps / 1e4
        rows.append({"date": date, "gross": gross, "net": gross - cost,
                     "mkt": g["fwd_ret"].mean(), "turnover": traded / 2, "n_hold": k})
        prev_w = w
    out = pd.DataFrame(rows).set_index("date")
    out["excess_net"] = out["net"] - (0 if long_short else out["mkt"])
    return out


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def perf_stats(pr: pd.DataFrame) -> dict:
    n, x = pr["net"], pr["excess_net"]
    return {
        "ann_ret_net": float((1 + n).prod() ** (12 / len(n)) - 1),
        "ann_vol": float(n.std() * np.sqrt(12)),
        "sharpe_net": float(n.mean() / n.std() * np.sqrt(12)),
        "ann_excess_net": float(x.mean() * 12),
        "info_ratio": float(x.mean() / x.std() * np.sqrt(12)),
        "max_dd": max_drawdown(n),
        "turnover": float(pr["turnover"].mean()),
    }


def cost_sensitivity(preds: dict[str, pd.DataFrame], costs=(0, 10, 20, 50)) -> pd.DataFrame:
    """Net performance of each method's long-only and long-short book at several costs.

    `breakeven_bps` = one-way cost at which the annual net excess return hits 0.
    """
    rows = []
    for name, p in preds.items():
        for ls in (False, True):
            gross = portfolio_returns(p, cost_bps=0, long_short=ls)
            traded = 2 * gross["turnover"]
            edge = gross["excess_net"].mean()
            for c in costs:
                pr = portfolio_returns(p, cost_bps=c, long_short=ls)
                st = perf_stats(pr)
                rows.append({"method": name, "book": "long-short" if ls else "long-only",
                             "cost_bps": c, "ann_ret_net": st["ann_ret_net"],
                             "ann_excess_net": st["ann_excess_net"], "sharpe_net": st["sharpe_net"],
                             "max_dd": st["max_dd"], "turnover": st["turnover"],
                             "breakeven_bps": edge / traded.mean() * 1e4 if traded.mean() > 0 else np.nan})
    return pd.DataFrame(rows)


def market_stats(df: pd.DataFrame) -> dict:
    """Trivial baseline: equal-weight the whole eligible universe (no trading costs)."""
    m = df.groupby(level="date")["fwd_ret"].mean()
    return {"ann_ret_net": float((1 + m).prod() ** (12 / len(m)) - 1),
            "ann_vol": float(m.std() * np.sqrt(12)),
            "sharpe_net": float(m.mean() / m.std() * np.sqrt(12)),
            "ann_excess_net": 0.0, "max_dd": max_drawdown(m)}
