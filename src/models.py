"""§5.2 / §6.2 Models: baselines, our GBM, hyper-parameter search, CV prediction.

Every model exposes   .fit(df)   and   .score(df) -> np.ndarray   where df is a
slice of the normalised panel. Feature selection (Set B) happens inside .fit,
so it only ever sees the training fold.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from src import metrics as M
from src.cv import PurgedMonthlySplit
from src.features import SET_A, SET_C, SIZE_PRICE_FEATURES


# ----------------------------------------------------------------------------
# Scorers
# ----------------------------------------------------------------------------
class RandomScorer:
    """Trivial baseline: random ranking (expected PR-AUC = positive rate = 0.20)."""
    name = "Random"

    def __init__(self, seed=C.SEED):
        self.seed = seed

    def fit(self, df):
        return self

    def score(self, df):
        return np.random.default_rng(self.seed).random(len(df))


class RuleScorer:
    """Simple baseline: rank by one feature (e.g. 12-1 momentum), no fitting."""

    def __init__(self, feature="mom_12_1", sign=+1):
        self.feature, self.sign, self.name = feature, sign, f"Rule({feature})"

    def fit(self, df):
        return self

    def score(self, df):
        return self.sign * df[self.feature].to_numpy()


class SklearnScorer:
    def __init__(self, estimator, features, name, select_k: int | None = None):
        self.est, self.features, self.name, self.select_k = estimator, list(features), name, select_k

    def fit(self, df):
        feats = self.features
        if self.select_k:                       # Set B: top-k MI, chosen inside the fold
            feats = top_k_mutual_info(df, feats, self.select_k)
        self.used_features_ = feats
        self.est.fit(df[feats].to_numpy(), df["label"].to_numpy())
        return self

    def score(self, df):
        return self.est.predict_proba(df[self.used_features_].to_numpy())[:, 1]


def top_k_mutual_info(df, features, k, max_rows=50_000, seed=C.SEED):
    sub = df.sample(min(len(df), max_rows), random_state=seed)
    mi = mutual_info_classif(sub[features], sub["label"], random_state=seed)
    return list(pd.Series(mi, index=features).nlargest(k).index)


def make_hgb(max_depth=3, learning_rate=0.05, min_samples_leaf=500, max_iter=200):
    return HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=learning_rate, min_samples_leaf=min_samples_leaf,
        max_iter=max_iter, l2_regularization=1.0, early_stopping=False, random_state=C.SEED)


class SeedEnsemble:
    """Average predict_proba over copies of an estimator fitted with different seeds."""

    def __init__(self, make, seeds):
        self.make, self.seeds = make, list(seeds)

    def fit(self, X, y):
        self.members_ = [self.make(s).fit(X, y) for s in self.seeds]
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members_], axis=0)


def make_mlp(params=C.MLP_PARAMS, n_seeds=C.MLP_SEEDS):
    """B4: inputs are monthly ranks in (0,1]; standardise them, then a 2-layer MLP."""
    return SeedEnsemble(lambda s: make_pipeline(StandardScaler(), MLPClassifier(random_state=s, **params)),
                        seeds=range(C.SEED, C.SEED + n_seeds))


def build_models(ours_params: dict | None = None) -> dict:
    """Main comparison table (§7.1). `ours_params` comes from `tune_hgb`."""
    ours_params = ours_params or C.HGB_DEFAULT
    return {
        "Random": RandomScorer(),
        "12-1 momentum": RuleScorer("mom_12_1", +1),
        # High volatility alone puts stocks in both tails more often, so it scores a high
        # PR-AUC (0.280 on train). Ours must beat this, not only momentum.
        "Volatility (vol_60d)": RuleScorer("vol_60d", +1),
        "Single-feature LR": SklearnScorer(LogisticRegression(max_iter=1000), ["mom_12_1"], "LR(mom_12_1)"),
        "Random forest (raw)": SklearnScorer(RandomForestClassifier(random_state=C.SEED, **C.RF_PARAMS),
                                             SET_A, "RF raw"),
        "GBM (raw)": SklearnScorer(make_hgb(**ours_params), SET_A, "GBM raw"),
        "MLP (features)": SklearnScorer(make_mlp(), SET_C, "MLP"),
        "Ours (GBM + features)": SklearnScorer(make_hgb(**ours_params), SET_C, "Ours"),
    }


def build_ablation_models(params: dict) -> dict:
    """§7.2: same model + tuning, only the feature set changes."""
    from src.features import FEATURE_GROUPS
    models = {
        "Set A (raw)": SklearnScorer(make_hgb(**params), SET_A, "A"),
        f"Set B (top-{C.SET_B_K} MI)": SklearnScorer(make_hgb(**params), SET_C, "B", select_k=C.SET_B_K),
        "Set C (ours)": SklearnScorer(make_hgb(**params), SET_C, "C"),
    }
    for g, fs in FEATURE_GROUPS.items():
        if g == "raw":
            continue
        models[f"C - {g}"] = SklearnScorer(make_hgb(**params), [f for f in SET_C if f not in fs], f"C-{g}")
    # Survivorship-bias check: today's constituents -> "small/cheap in the past" looks
    # predictive by construction. The gap C vs this row estimates how much the bias contributes.
    models["C - size/price"] = SklearnScorer(
        make_hgb(**params), [f for f in SET_C if f not in SIZE_PRICE_FEATURES], "C-size/price")
    return models


# ----------------------------------------------------------------------------
# Cross-validated predictions with identical folds for every method
# ----------------------------------------------------------------------------
def cv_predict(model, df, splitter=None):
    """Return (out-of-fold prediction frame, list of per-fold metric dicts)."""
    splitter = splitter or PurgedMonthlySplit()
    preds, fold_res = [], []
    for k, (tr, va) in enumerate(splitter.split(df)):
        d_tr, d_va = df.iloc[tr], df.iloc[va]
        model.fit(d_tr)
        keep = [c for c in ("label", "label_raw", "fwd_ret", "vol_60d") if c in d_va.columns]
        p = d_va[keep].assign(score=model.score(d_va), fold=k)
        preds.append(p)
        fold_res.append(M.evaluate(p, with_portfolio=False))
    return pd.concat(preds), fold_res


# columns carried from the panel into every prediction frame (never used as features)
PRED_COLS = ("label", "label_raw", "fwd_ret", "fwd_rank", "fwd_vol", "dollar_vol_raw", "vol_60d", "sector")


def fit_predict(model, d_train, d_eval):
    model.fit(d_train)
    keep = [c for c in d_eval.columns if c in PRED_COLS or c.startswith("raw_")]
    return d_eval[keep].assign(score=model.score(d_eval))


# ----------------------------------------------------------------------------
# Hyper-parameter search for Ours (train portion only)
# ----------------------------------------------------------------------------
def _metric(df_va, s, metric):
    if metric == "pr_auc":
        return average_precision_score(df_va["label"], s)
    return M.monthly_ic(df_va.assign(score=s)).mean()


def tune_hgb(df_train, features=SET_C, grid=C.HGB_GRID, metric=C.TUNE_METRIC,
             splitter=None, fast=False):
    """Grid search with early stopping on the staged validation curve.

    Returns (best_params, results_table, curves) where curves[config] is the
    mean-over-folds validation score as a function of the number of trees.
    """
    splitter = splitter or PurgedMonthlySplit()
    folds = list(splitter.split(df_train))
    if fast:
        grid = {"max_depth": [2, 4], "learning_rate": [0.05], "min_samples_leaf": [500]}
    keys = list(grid)
    rows, curves = [], {}
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, vals))
        max_iter = C.HGB_MAX_ITER.get(p["learning_rate"], 300)
        checkpoints = np.arange(C.HGB_EVAL_EVERY, max_iter + 1, C.HGB_EVAL_EVERY)
        fold_curves = []
        t0 = time.time()
        for tr, va in folds:
            d_tr, d_va = df_train.iloc[tr], df_train.iloc[va]
            est = make_hgb(**p, max_iter=max_iter).fit(d_tr[features].to_numpy(), d_tr["label"].to_numpy())
            curve = []
            for i, proba in enumerate(est.staged_predict_proba(d_va[features].to_numpy()), start=1):
                if i % C.HGB_EVAL_EVERY == 0:
                    curve.append(_metric(d_va, proba[:, 1], metric))
            curve += [curve[-1]] * (len(checkpoints) - len(curve))   # if fewer iters were built
            fold_curves.append(curve)
        fc = np.array(fold_curves)
        mean_curve = fc.mean(axis=0)
        best = int(mean_curve.argmax())
        rows.append({**p, "best_n_iter": int(checkpoints[best]), f"cv_{metric}_mean": mean_curve[best],
                     f"cv_{metric}_std": fc[:, best].std(), "seconds": time.time() - t0})
        curves[str(p)] = pd.Series(mean_curve, index=checkpoints)
        print(f"[tune] {p} -> n_iter={checkpoints[best]}, {metric}={mean_curve[best]:.4f} "
              f"± {fc[:, best].std():.4f}")
    res = pd.DataFrame(rows).sort_values(f"cv_{metric}_mean", ascending=False).reset_index(drop=True)
    top = res.iloc[0]
    best_params = {k: (None if pd.isna(top[k]) else top[k]) for k in keys}
    best_params["max_depth"] = None if best_params["max_depth"] is None else int(best_params["max_depth"])
    best_params["min_samples_leaf"] = int(best_params["min_samples_leaf"])
    best_params["learning_rate"] = float(best_params["learning_rate"])
    best_params["max_iter"] = int(top["best_n_iter"])
    return best_params, res, curves
