"""Paper figures (matplotlib). One y-axis per chart, fixed palette order,
labelled axes with units, captions are written in the paper."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": C.INK_2, "axes.labelcolor": C.INK, "xtick.color": C.INK_2,
    "ytick.color": C.INK_2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "axes.prop_cycle": matplotlib.cycler(color=C.PALETTE),
})


def _save(fig, name):
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[fig] {path}")


def quintile_bars(qret: dict[str, pd.Series], name="eda_quintiles"):
    """§4: mean next-month return by feature quintile, one small panel per feature."""
    n = len(qret)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.2 * rows), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (f, s) in zip(axes.ravel(), qret.items()):
        ax.bar(s.index.astype(int), s.values * 100, color=C.PALETTE[0], width=0.7)
        ax.set_title(f, fontsize=8, color=C.INK)
        ax.set_xticks(range(1, 6))
        ax.axhline(0, color=C.INK_2, lw=0.6)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean fwd return (%)")
    for ax in axes[-1, :]:
        ax.set_xlabel("Feature quintile (1=low)")
    _save(fig, name)


def corr_heatmap(corr: pd.DataFrame, name="eda_corr"):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    _save(fig, name)


def tuning_curves(curves: dict[str, pd.Series], metric: str, name="tuning_curves", top: int = 6):
    best = sorted(curves, key=lambda k: curves[k].max(), reverse=True)[:top]
    fig, ax = plt.subplots(figsize=(5, 3))
    for k in best:
        ax.plot(curves[k].index, curves[k].values, label=k.replace("'", ""))
    ax.set_xlabel("Number of trees")
    ax.set_ylabel(f"CV {metric} (mean over folds)")
    ax.legend(fontsize=6, frameon=False)
    _save(fig, name)


def cumulative_returns(series: dict[str, pd.Series], name="cum_returns"):
    fig, ax = plt.subplots(figsize=(5.5, 3))
    for label, r in series.items():
        ax.plot((1 + r).cumprod(), label=label)
    ax.set_yscale("log")
    # explicit "nice" ticks: the default log locator leaves a 1x-3x range with a single tick
    lo, hi = ax.get_ylim()
    nice = [m * 10.0 ** e for e in range(-2, 4) for m in (1, 1.5, 2, 3, 5, 7)]
    ticks = [t for t in nice if lo <= t <= hi]
    while len(ticks) > 8:
        ticks = ticks[::2]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_xlabel("Month")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, name)


def forest_plot(imp: pd.DataFrame, name="perm_importance"):
    d = imp.sort_values("ic_drop")
    fig, ax = plt.subplots(figsize=(4.5, 0.25 * len(d) + 1))
    y = np.arange(len(d))
    color = np.where(d["significant"], C.PALETTE[0], "#b3b3b3")
    ax.hlines(y, d["ci_lo"], d["ci_hi"], color=color, lw=1.6)
    ax.scatter(d["ic_drop"], y, color=color, s=18, zorder=3)
    ax.axvline(0, color=C.INK_2, lw=0.8)
    ax.set_yticks(y, d["feature"])
    ax.set_xlabel("Drop in mean monthly IC when shuffled\n[95% block-bootstrap CI]")
    _save(fig, name)


def monthly_ic_bar(ic: pd.Series, name="test_monthly_ic"):
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ax.bar(ic.index, ic.values, width=20,
           color=np.where(ic.values >= 0, C.PALETTE[0], C.PALETTE[1]))
    ax.axhline(ic.mean(), color=C.INK, lw=0.8, ls="--", label=f"mean = {ic.mean():.3f}")
    ax.set_ylabel("Spearman IC")
    ax.set_xlabel("Month")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, name)


def residual_by_feature(tab: pd.DataFrame, name="residual_by_feature"):
    """B2: mean residual (label - predicted prob) by monthly decile of each feature."""
    feats = list(dict.fromkeys(tab["feature"]))
    cols = 3
    rows = int(np.ceil(len(feats) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.0 * rows), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, f in zip(axes.ravel(), feats):
        d = tab[tab["feature"] == f]
        ax.bar(d["decile"], d["mean_resid"] * 100,
               color=np.where(d["mean_resid"] >= 0, C.PALETTE[0], C.PALETTE[1]), width=0.7)
        ax.axhline(0, color=C.INK_2, lw=0.6)
        title = f + (" (realised, t+2..t+22)" if f == "fwd_vol" else "")
        ax.set_title(title, fontsize=8, color=C.INK)
        ax.set_xticks([1, 5, 10])
    for ax in axes.ravel()[len(feats):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean residual (pp)")
    for ax in axes[-1, :]:
        ax.set_xlabel("Feature decile (1=low)")
    _save(fig, name)


def residual_over_time(ctx: pd.DataFrame, name="residual_over_time"):
    """B2: monthly IC against the market state (EW market return, return dispersion)."""
    panels = [("mkt_ret", "EW market return in holding month (%)"),
              ("dispersion", "Cross-sectional std of fwd returns (%)")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True, layout="constrained")
    for ax, (x, lab) in zip(axes, panels):
        d = ctx[[x, "ic"]].dropna()
        ax.scatter(d[x] * 100, d["ic"], s=10, color=C.PALETTE[0], alpha=0.8)
        if len(d) > 2:
            b = np.polyfit(d[x] * 100, d["ic"], 1)
            xs = np.linspace(d[x].min() * 100, d[x].max() * 100, 20)
            ax.plot(xs, np.polyval(b, xs), color=C.PALETTE[1], lw=1.2)
        ax.axhline(0, color=C.INK_2, lw=0.6)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Monthly Spearman IC")
    _save(fig, name)
