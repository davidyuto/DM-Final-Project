# Reproduce every table and figure in outputs/ from scratch (B6/B8), Windows PowerShell.
#
#   python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
#   .\run_all.ps1              # ~5 min
#
# The design is frozen; the final-test step re-runs the single recorded test
# evaluation (outputs/final_test_run.json), hence --allow-rerun.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }

function Run([string[]]$cmd) {
    & $py @cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($cmd -join ' ')" }
}

Run @("-m", "pytest", "-q")                                                           # leakage tests
Run @("run_pipeline.py", "--steps", "data")                                           # §3
Run @("run_pipeline.py", "--steps", "eda")                                            # §4
# §5.2 tuning: the design uses the frozen outputs/best_params.json. Re-tuning is optional
# and, once frozen, writes best_params_retune.json instead (uncomment to check it):
# Run @("run_pipeline.py", "--steps", "tune")
Run @("run_pipeline.py", "--steps", "main", "ablation", "analysis", "walkforward")    # validation
Run @("run_pipeline.py", "--steps", "main", "ablation", "analysis", "--label-mode", "vol_adj")
# Final test 2021-2025 (frozen design, see README §9 B5)
Run @("run_pipeline.py", "--steps", "main", "ablation", "analysis", "walkforward", "--final-test", "--allow-rerun")
Run @("run_pipeline.py", "--steps", "main", "--label-mode", "vol_adj", "--final-test", "--allow-rerun")
Write-Host "Done: outputs/tables/*.csv|*.tex, outputs/figures/*.png"
