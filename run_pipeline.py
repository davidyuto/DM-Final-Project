"""End-to-end pipeline: cross-sectional stock ranking and top-20% selection.

Usage (run steps in order; each step caches its output):
    python run_pipeline.py --steps data                 # §3  download, clean, panel, summary tables
    python run_pipeline.py --steps eda                  # §4  train-only EDA, hypotheses, MI ranking
    python run_pipeline.py --steps tune [--fast]        # §5.2 HGB grid search (train-only CV)
    python run_pipeline.py --steps main                 # §7.1 baselines vs ours (CV + validation)
    python run_pipeline.py --steps ablation             # §7.2 Set A/B/C + drop-one-group
    python run_pipeline.py --steps analysis             # §8  importance, slices, error cases
    python run_pipeline.py --steps walkforward          # robustness: yearly retraining

The TEST segment is only touched with --final-test. Run it ONCE, after every
design decision is frozen, e.g.:
    python run_pipeline.py --steps main analysis --final-test
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import config as C
from src import analysis as A
from src import backtest as B
from src import data as D
from src import features as F
from src import metrics as M
from src import models as MD
from src import plots as P
from src.cv import PurgedMonthlySplit, outer_split, purge_tail, select

PANEL_F = C.DATA_DIR / "panel.pkl"
PARAMS_F = C.OUT_DIR / "best_params.json"


def save_table(df: pd.DataFrame, name: str, index=False):
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=index, float_format="%.4f")
    print(f"\n=== {name} ===\n{df.to_string(index=index, float_format=lambda x: f'{x:.4f}')}")


def load_panel():
    if not PANEL_F.exists():
        raise SystemExit("Run `--steps data` first.")
    return pd.read_pickle(PANEL_F)


def load_params():
    if PARAMS_F.exists():
        return json.loads(PARAMS_F.read_text())
    print("[warn] no tuned params yet - using HGB_DEFAULT (run --steps tune)")
    return dict(C.HGB_DEFAULT)


def segments(panel, final_test: bool):
    """Return (fit data, eval data, eval name). Fit data is purged before eval data."""
    seg = outer_split(panel)
    if final_test:
        fit_m = purge_tail(np.concatenate([seg["train"], seg["val"]]))
        return select(panel, fit_m), select(panel, seg["test"]), "test", seg
    return select(panel, purge_tail(seg["train"])), select(panel, seg["val"]), "val", seg


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------
def step_data(args):
    df = D.load_raw(args.data_path, use_cache=not args.no_cache)
    rep = D.adjustment_report(df)
    print({k: v for k, v in rep.items() if k != "suspicious_jumps"})
    save_table(rep["suspicious_jumps"], "suspicious_jumps")
    w = D.to_wide(df)
    panel = F.build_panel(w)
    panel = F.cs_normalize(panel, F.SET_C)
    panel.to_pickle(PANEL_F)
    for name, t in D.summary_tables(df, panel).items():
        save_table(t, f"data_{name}", index=True)


def step_eda(args):
    panel = load_panel()
    seg = outer_split(panel)
    tr = select(panel, seg["train"])                      # TRAIN ONLY
    uni = A.univariate_table(tr, F.SET_C)
    save_table(uni, "eda_univariate")
    P.quintile_bars({f: A.quintile_returns(tr, f) for f in F.SET_C})
    P.corr_heatmap(tr[F.SET_C].corr(method="spearman"))
    save_table(A.vif(tr, F.SET_C).to_frame(), "eda_vif", index=True)


def step_tune(args):
    panel = load_panel()
    seg = outer_split(panel)
    tr = select(panel, seg["train"])
    best, res, curves = MD.tune_hgb(tr, F.SET_C, fast=args.fast)
    save_table(res, "tuning_results")
    P.tuning_curves(curves, C.TUNE_METRIC)
    PARAMS_F.write_text(json.dumps(best, indent=2))
    print(f"[tune] best params: {best}")


def step_main(args):
    panel = load_panel()
    params = load_params()
    d_fit, d_eval, ev, seg = segments(panel, args.final_test)
    d_train = select(panel, seg["train"])
    splitter = PurgedMonthlySplit()

    rows, monthly, preds, cv_folds = [], {}, {}, {}
    for name, model in MD.build_models(params).items():
        _, folds = MD.cv_predict(model, d_train, splitter)
        fdf = pd.DataFrame(folds)
        cv_folds[name] = fdf
        p = MD.fit_predict(model, d_fit, d_eval)
        res = M.evaluate(p)
        pr = B.portfolio_returns(p)
        monthly[name] = {"ic": M.monthly_ic(p), "ic_vol_neutral": M.vol_neutral_ic(p), "net": pr["net"]}
        preds[name] = p
        rows.append({"method": name,
                     "cv_pr_auc": f"{fdf.pr_auc.mean():.3f} ± {fdf.pr_auc.std():.3f}",
                     "cv_p_at_20": f"{fdf.p_at_20.mean():.3f} ± {fdf.p_at_20.std():.3f}",
                     "cv_ic": f"{fdf.ic_mean.mean():.4f} ± {fdf.ic_mean.std():.4f}",
                     "cv_vol_neutral_ic": f"{fdf.vol_neutral_ic.mean():.4f} ± {fdf.vol_neutral_ic.std():.4f}",
                     **{f"{ev}_{k}": v for k, v in res.items()},
                     "meets_threshold": M.decision_rule(res)})
    mk = B.market_stats(d_eval)
    rows.append({"method": "EW market", **{f"{ev}_{k}": v for k, v in mk.items()}})
    save_table(pd.DataFrame(rows), f"main_results_{ev}")

    # Significance: Ours vs every baseline, on monthly IC and monthly net return
    ours = "Ours (GBM + features)"
    tests = []
    for name in monthly:
        if name == ours:
            continue
        for what in ("ic", "ic_vol_neutral", "net"):
            tests.append({"series": what, **M.paired_test(monthly[ours][what], monthly[name][what], ours, name)})
    save_table(pd.DataFrame(tests), f"significance_{ev}")

    # Same comparison on the 5 CV folds (paired t-test across folds)
    save_table(M.cv_paired_tests(cv_folds, ours, metrics=("pr_auc", "p_at_20", "ic_mean", "vol_neutral_ic")),
               "cv_paired_tests")
    # Costs 0/10/20/50 bps, long-only and long-short
    save_table(B.cost_sensitivity(preds), f"cost_sensitivity_{ev}")

    cum = {k: v["net"] for k, v in monthly.items() if k in (ours, "12-1 momentum", "Volatility (vol_60d)", "GBM (raw)")}
    cum["EW market"] = d_eval.groupby(level="date")["fwd_ret"].mean()
    P.cumulative_returns(cum, name=f"cum_returns_{ev}")
    preds[ours].to_pickle(C.DATA_DIR / f"pred_ours_{ev}.pkl")


def step_ablation(args):
    panel = load_panel()
    params = load_params()
    d_fit, d_eval, ev, seg = segments(panel, args.final_test)
    d_train = select(panel, seg["train"])
    rows, slices = [], {}
    for name, model in MD.build_ablation_models(params).items():
        _, folds = MD.cv_predict(model, d_train)
        fdf = pd.DataFrame(folds)
        p = MD.fit_predict(model, d_fit, d_eval)
        res = M.evaluate(p)
        rows.append({"feature_set": name,
                     "cv_pr_auc_mean": fdf.pr_auc.mean(), "cv_pr_auc_std": fdf.pr_auc.std(),
                     "cv_p_at_20_mean": fdf.p_at_20.mean(), "cv_ic_mean": fdf.ic_mean.mean(),
                     "cv_vol_neutral_ic_mean": fdf.vol_neutral_ic.mean(),
                     **{f"{ev}_{k}": v for k, v in res.items()},
                     "features_used": ",".join(model.used_features_)})
        if name.startswith("Set"):
            slices[name] = A.slice_performance(p).set_index("slice")[["pr_auc", "p_at_20", "ic_mean"]]
    save_table(pd.DataFrame(rows), f"ablation_{ev}")
    sl = pd.concat(slices, axis=1)
    save_table(sl, f"ablation_slices_{ev}", index=True)


def step_analysis(args):
    panel = load_panel()
    params = load_params()
    d_fit, d_eval, ev, seg = segments(panel, args.final_test)
    model = MD.build_models(params)["Ours (GBM + features)"].fit(d_fit)

    imp = A.permutation_importance(model, d_eval, F.SET_C)
    uni = A.univariate_table(select(panel, seg["train"]), F.SET_C)[["feature", "expected_sign", "ic_mean", "sign_ok"]]
    save_table(imp.merge(uni, on="feature"), f"perm_importance_{ev}")
    P.forest_plot(imp, name=f"perm_importance_{ev}")

    pred = MD.fit_predict(model, d_fit, d_eval)
    save_table(A.slice_performance(pred), f"slices_{ev}")
    save_table(A.error_cases(pred), f"error_cases_{ev}")
    P.monthly_ic_bar(A.residual_by_month(pred), name=f"monthly_ic_{ev}")


def step_walkforward(args):
    panel = load_panel()
    params = load_params()
    # Without --final-test, stop at the end of the validation segment: the test years
    # (incl. 2022) are only evaluated in the single final run.
    seg = outer_split(panel)
    last = None if args.final_test else pd.Timestamp(seg["val"][-1]).year
    ev = "test" if args.final_test else "val"
    factories = {
        "Ours (GBM + features)": lambda: MD.SklearnScorer(MD.make_hgb(**params), F.SET_C, "Ours"),
        "GBM (raw)": lambda: MD.SklearnScorer(MD.make_hgb(**params), F.SET_A, "GBM raw"),
        "Volatility (vol_60d)": lambda: MD.RuleScorer("vol_60d", +1),
    }
    overall, slices, regimes, cum = [], [], [], {}
    for name, factory in factories.items():
        pred = A.walk_forward(factory, panel, last_year=last)
        if name.startswith("Ours"):
            pred.to_pickle(C.DATA_DIR / "pred_walkforward.pkl")
        res = M.evaluate(pred)
        overall.append({"method": name, **res, "meets_threshold": M.decision_rule(res)})
        slices.append(A.slice_performance(pred).assign(method=name))
        regimes.append(A.regime_returns(pred).assign(method=name))
        cum[name] = B.portfolio_returns(pred)["net"]
    cum["EW market"] = pred.groupby(level="date")["fwd_ret"].mean()
    save_table(pd.DataFrame(overall), f"walkforward_overall_{ev}")
    save_table(pd.concat(slices).pivot(index="slice", columns="method", values=["ic_mean", "vol_neutral_ic"])
               .reindex(slices[0]["slice"]), f"walkforward_slices_{ev}", index=True)
    save_table(pd.concat(regimes)[["regime", "method", "n_months", "cum_net", "cum_mkt", "excess", "ic_mean"]],
               f"walkforward_regimes_{ev}")
    P.cumulative_returns(cum, name=f"cum_returns_walkforward_{ev}")


STEPS = {"data": step_data, "eda": step_eda, "tune": step_tune, "main": step_main,
         "ablation": step_ablation, "analysis": step_analysis, "walkforward": step_walkforward}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["data", "eda", "tune", "main", "ablation", "analysis"],
                    choices=list(STEPS))
    ap.add_argument("--data-path", default=None, help="local dataset folder (skip kagglehub)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--fast", action="store_true", help="tiny grid for a smoke test")
    ap.add_argument("--final-test", action="store_true", help="evaluate on the held-out TEST set")
    args = ap.parse_args()
    if args.final_test:
        print("!!! FINAL TEST MODE: the test segment is being used. Do this once. !!!")
    np.random.seed(C.SEED)
    for s in args.steps:
        print(f"\n##### step: {s} #####")
        STEPS[s](args)
