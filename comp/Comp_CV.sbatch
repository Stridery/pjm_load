#!/bin/bash
# INFORMS ENRE 2026-27 Competition: 52-Window Expanding Rolling Origin CV Ablation (CPU-only).
# Completely isolated from the PJM load pipeline (no src/ imports, no GPU requested).
#
# Usage on PACE Phoenix:
#   sbatch comp/Comp_CV.sbatch                                        # full Round-2 ablation (15 models)
#   sbatch --export="ALL,COMP_STAGE=lgbm" comp/Comp_CV.sbatch         # LightGBM rows only (~2-3 min)
#   sbatch --export="ALL,COMP_RUN=ablation_r2_v2" comp/Comp_CV.sbatch # custom output folder name
#
# Prerequisite (one-time on a PACE login node, if not already installed in .venv):
#   .venv/bin/pip install catboost scipy
# (If catboost is absent, the script still runs all LightGBM experiments cleanly without crashing.)
#
# Logs:    logs/comp_cv_<jobid>.out  and  logs/comp_cv_<jobid>.err
# Outputs: comp/runs/${COMP_RUN}/scoreboard_full_year.csv, scoreboard_winter.csv, cqr_ablation.csv

#SBATCH --job-name=enre_comp_cv
#SBATCH --account=gts-sd111
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/comp_cv_%j.out
#SBATCH --error=logs/comp_cv_%j.err

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs comp/runs
source .venv/bin/activate

# Pin BLAS/OpenMP threads to 1 per worker so joblib parallelization across the 52 CV origins
# uses all allocated CPUs cleanly without thread oversubscription.
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

_stage="${COMP_STAGE:-all}"
_run="${COMP_RUN:-ablation_r6_phase2}"
_jobs="${SLURM_CPUS_PER_TASK:-16}"

echo "============================================================"
echo "ENRE Competition CV | stage: $_stage | run: $_run | jobs: $_jobs"
echo "start $(date) | job $SLURM_JOB_ID on $(hostname)"
echo "============================================================"

[ -f "data/comp/raw/train.csv" ] || { echo "!! data/comp/raw/train.csv missing — aborting."; exit 1; }

python -c "
import lightgbm, sklearn, scipy
print('  packages OK: lightgbm', lightgbm.__version__, 'sklearn', sklearn.__version__)
try:
    import catboost
    print('  catboost OK:', catboost.__version__)
except ImportError:
    print('  catboost NOT installed (will skip CatBoost/blend rows; run .venv/bin/pip install catboost on login node)')
"

python -u scripts/comp_cv.py --stage "$_stage" --run "$_run" --jobs "$_jobs"
rc=$?

echo "============================================================"
echo "done $(date) | rc=$rc"
echo "outputs: comp/runs/${_run}/scoreboard_full_year.csv"
echo "         comp/runs/${_run}/scoreboard_winter.csv"
echo "         comp/runs/${_run}/cqr_ablation.csv"
echo "============================================================"
exit $rc
