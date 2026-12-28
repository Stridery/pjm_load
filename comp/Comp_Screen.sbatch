#!/bin/bash
#SBATCH --job-name=enre_comp_screen
#SBATCH --account=gts-sd111
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/comp_screen_%j.out
#SBATCH --error=logs/comp_screen_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=zyou46@gatech.edu

# Strictly CPU-only PACE Slurm runner for Single-Factor Screening & Significance Suite.
# Usage:
#   sbatch comp/Comp_Screen.sbatch
#   sbatch comp/Comp_Screen.sbatch screen_r7 16

set -euo pipefail
mkdir -p logs comp/runs

_run=${1:-screen_r7}
_jobs=${2:-${SLURM_CPUS_PER_TASK:-16}}

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "ENRE Single-Factor Screening | run: ${_run} | jobs: ${_jobs}"
echo "start $(date) | job ${SLURM_JOB_ID:-local} on $(hostname)"
echo "============================================================"

if [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
    PYTHON="${VIRTUAL_ENV}/bin/python"
else
    PYTHON="python3"
fi

"$PYTHON" -c "
import lightgbm, sklearn, scipy
print('  packages OK: lightgbm', lightgbm.__version__, 'sklearn', sklearn.__version__, 'scipy', scipy.__version__)
"

"$PYTHON" scripts/comp_screen.py --run "${_run}" --jobs "${_jobs}"
rc=$?

echo "============================================================"
echo "done $(date) | rc=${rc}"
echo "outputs: comp/runs/${_run}/significance_table.csv"
echo "         comp/runs/${_run}/residual_feature_screen.csv"
echo "         comp/runs/${_run}/interval_oof_ablation.csv"
echo "============================================================"
exit $rc
