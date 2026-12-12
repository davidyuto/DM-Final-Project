"""§6.1 Validation protocol: outer chronological split + purged inner TimeSeriesSplit.

    [ train 60% (inner purged TimeSeriesSplit) ][ val 20% ][ test 20% (used once) ]

All methods use exactly the same fold indices (deterministic, no shuffling).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import config as C


def month_index(df: pd.DataFrame) -> np.ndarray:
    return df.index.get_level_values("date").values


def outer_split(df: pd.DataFrame, frac=C.SPLIT_FRAC) -> dict[str, np.ndarray]:
    """Split the *months* chronologically into train / val / test."""
    months = np.sort(np.unique(month_index(df)))
    n = len(months)
    n_tr, n_va = int(round(n * frac[0])), int(round(n * frac[1]))
    seg = {"train": months[:n_tr], "val": months[n_tr:n_tr + n_va], "test": months[n_tr + n_va:]}
    for k, m in seg.items():
        print(f"[split] {k:5s}: {pd.Timestamp(m[0]).date()} -> {pd.Timestamp(m[-1]).date()} ({len(m)} months)")
    return seg


def purge_tail(months: np.ndarray, gap: int = C.GAP_MONTHS) -> np.ndarray:
    """Drop the last `gap` months of a training block whose labels overlap the next block."""
    months = np.sort(months)
    return months[:-gap] if gap > 0 else months


def select(df: pd.DataFrame, months) -> pd.DataFrame:
    return df[np.isin(month_index(df), np.asarray(months))]


class PurgedMonthlySplit:
    """sklearn-style splitter over *months* with a gap (purging) between folds.

    Validation folds always follow their training data. `gap` months between
    train and validation remove label overlap (López de Prado, 2018).
    """

    def __init__(self, n_splits: int = C.N_INNER_SPLITS, gap: int = C.GAP_MONTHS):
        self.n_splits, self.gap = n_splits, gap

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        m = month_index(X)
        months = np.sort(np.unique(m))
        tss = TimeSeriesSplit(n_splits=self.n_splits, gap=self.gap)
        for tr_m, va_m in tss.split(months):
            yield (np.flatnonzero(np.isin(m, months[tr_m])),
                   np.flatnonzero(np.isin(m, months[va_m])))
