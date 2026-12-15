"""Global configuration for the cross-sectional stock ranking project.

Every design decision that appears in the paper (§3 task card, §6 protocol and
decision threshold) lives here, so the report and the code cannot drift apart.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths  (set env var DM_WORKDIR to redirect caches/outputs, e.g. for smoke tests)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("DM_WORKDIR", ROOT))
DATA_DIR = WORK / "data"          # cached intermediate files (pickles)
OUT_DIR = WORK / "outputs"        # tables / figures for the paper
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
for _d in (DATA_DIR, OUT_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

KAGGLE_DATASET = "jacksaleeby/s-and-p500-historical-data"
SEED = 42

# ----------------------------------------------------------------------------
# §3.1 Task definition
# ----------------------------------------------------------------------------
# Prediction at month-end t (after close). Execution on day t+1.
# Target = cumulative return over trading days t+2 .. t+22
#        = P[t+1+HORIZON] / P[t+1] - 1   (one-day gap between features and label)
SKIP_DAYS = 1
HORIZON_DAYS = 21
TOP_Q = 0.20                      # positive class = top 20% of the cross-section

# ----------------------------------------------------------------------------
# §3.2 Preprocessing
# ----------------------------------------------------------------------------
MIN_HISTORY_DAYS = 273            # ~13 months, required by 12-1 momentum
MIN_STOCKS_PER_MONTH = 30         # drop months with a thinner cross-section
MAX_STALE_DAYS = 5               # forward-fill limit for prices (suspensions)
WINSOR = (0.01, 0.99)             # cross-sectional winsorize
CS_NORMALIZE = "rank"             # "rank" -> (0,1] ranks, "zscore" -> z-scores

# Known bad prices: (ticker, "YYYY-MM") = a one-day move in that month is a data error.
# Every panel row whose feature look-back or label window touches that month is dropped.
EXCLUDE = [
    ("JCI", "2007-07"),           # -53% on 2007-07-02: Tyco spin-off not adjusted
]

# ----------------------------------------------------------------------------
# §6.1 Validation protocol
# ----------------------------------------------------------------------------
SPLIT_FRAC = (0.60, 0.20, 0.20)   # train / validation / test, by month
N_INNER_SPLITS = 5                # TimeSeriesSplit folds inside train
GAP_MONTHS = 1                    # purge gap (label spans ~1 month)

# ----------------------------------------------------------------------------
# §6.2 Metrics, cost and decision threshold
# ----------------------------------------------------------------------------
COST_BPS = 10                     # one-way transaction cost (bps of traded notional)
THRESH_EXCESS_ANN = 0.03          # net annualised excess return vs EW market >= 3%
THRESH_IC_NW_T = 2.0              # Newey-West t-stat of monthly IC >= 2
BOOT_BLOCK = 6                    # months per block in block bootstrap
N_BOOT = 1000

# ----------------------------------------------------------------------------
# §5.2 Model and hyper-parameter search (train portion only)
# ----------------------------------------------------------------------------
HGB_GRID = {
    "max_depth": [2, 3, 4, 6, None],
    "learning_rate": [0.01, 0.05],
    "min_samples_leaf": [100, 500, 1000],
}
HGB_MAX_ITER = {0.01: 1000, 0.05: 400}   # upper bound; early stopping picks n_iter
HGB_EVAL_EVERY = 10                      # evaluate the staged curve every k trees
TUNE_METRIC = "pr_auc"                   # "pr_auc" or "ic"
HGB_DEFAULT = dict(max_depth=3, learning_rate=0.05, min_samples_leaf=500, max_iter=200)

RF_PARAMS = dict(n_estimators=300, max_depth=8, min_samples_leaf=500,
                 max_features="sqrt", n_jobs=-1)

SET_B_K = 8                       # top-k by mutual information (justify in §4)

# ----------------------------------------------------------------------------
# §8 Analysis
# ----------------------------------------------------------------------------
REGIMES = {
    "GFC 2008-09": ("2008-09", "2009-06"),
    "COVID crash": ("2020-02", "2020-06"),
    "Rate hikes 2022": ("2022-03", "2022-12"),
}
WALK_FORWARD_MIN_YEARS = 7        # first training window 2001-2007 -> first test year 2008 (GFC)
N_ERROR_CASES = 5

# Figure style (validated default categorical palette, fixed order)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
