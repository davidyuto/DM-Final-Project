#!/usr/bin/env bash
# Reproduce every table and figure in outputs/ from scratch (B6/B8).
#
#   python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
#   bash run_all.sh            # ~10-15 min on a laptop, most of it in `tune`
#
# The design is frozen; the final-test step re-runs the single recorded test
# evaluation (outputs/final_test_run.json), hence --allow-rerun.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

"$PY" -m pytest -q                                                        # leakage tests
"$PY" run_pipeline.py --steps data                                        # §3 (kagglehub download, pinned v1)
"$PY" run_pipeline.py --steps eda tune                                    # §4, §5.2 (train only)
"$PY" run_pipeline.py --steps main ablation analysis walkforward          # §7-§8, validation 2016-2020
"$PY" run_pipeline.py --steps main ablation analysis --label-mode vol_adj # B1 variant, validation
# Final test 2021-2025 (frozen design, see README §8 B5)
"$PY" run_pipeline.py --steps main ablation analysis walkforward --final-test --allow-rerun
"$PY" run_pipeline.py --steps main --label-mode vol_adj --final-test --allow-rerun
echo "Done: outputs/tables/*.csv|*.tex, outputs/figures/*.png"
