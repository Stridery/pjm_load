#!/bin/bash
# Full retrain from scratch, both zones: crawl -> build matrices -> train + evaluate the 12
# point models (6 architectures x direct/residual) -> one scoreboard per zone.
#
#   sbatch Retrain_All.sbatch                                   # crawl, then train dom + bge
#   sbatch --export="ALL,PJM_CRAWL=0" Retrain_All.sbatch        # reuse the cleaned CSVs on disk
#   sbatch --export="ALL,PJM_DATASET=dom" Retrain_All.sbatch    # one zone
#   sbatch --export="ALL,RUN_TIMESFM=1" Retrain_All.sbatch      # also the zero-shot TimesFM rows
#   sbatch --export="ALL,PJM_CRAWL=0,TRAIN_MODELS=archformer archformer_residual" Retrain_All.sbatch
#                                                               # only these models (space-separated)
#
# ARCHFormer trains as a 5-seed ensemble (config.ARCHFORMER_SEEDS), so it takes ~5x one model.
#
# Split, trend and features all come from src/config.py: trained on SPLIT_DATES' train window,
# early-stopped and scored on val, test untouched. dom is detrended (TREND_CONFIG).
#
# Parallelism: the crawl runs one zone at a time (both zones' price shards share data/lmp/), and
# it wipes data/{zone}/matrix* so nothing stale is reused. Training then runs the zones side by
# side, each with half the cores -- separate matrices, separate model and result dirs, so they
# never touch the same file. Inside a zone the 12 models train one after another.
#
# Logs: logs/retrain_<jobid>.out (this script), logs/retrain_<jobid>_<zone>.log (one per zone).

#SBATCH --job-name=pjm_retrain
#SBATCH --account=gts-sd111
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/retrain_%j.out
#SBATCH --error=logs/retrain_%j.err

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs
source .venv/bin/activate
export PYTHONUNBUFFERED=1

_zones="${PJM_DATASET:-dom bge}"
_crawl="${PJM_CRAWL:-1}"
_timesfm="${RUN_TIMESFM:-0}"
_models="${TRAIN_MODELS:-}"               # space-separated; empty = every model in TRAIN_CONFIG
unset PJM_DATASET PJM_TRAIN_ONLY          # every zone gets its own value
[ -n "$_models" ] && export PJM_TRAIN_ONLY="$(echo $_models | tr ' ' ',')"   # config's spelling
_nz=$(echo $_zones | wc -w)
_threads=$(( ${SLURM_CPUS_PER_TASK:-8} / _nz )); [ "$_threads" -lt 1 ] && _threads=1

echo "============================================================"
echo "zones: $_zones   crawl: $_crawl   timesfm: $_timesfm   threads/zone: $_threads"
echo "models: ${_models:-all (TRAIN_CONFIG)}"
echo "start $(date)   job $SLURM_JOB_ID on $(hostname)"
echo "============================================================"

# --- 1. Crawl, one zone at a time ----------------------------------------------------------
if [ "$_crawl" = "1" ]; then
    for z in $_zones; do
        echo "--- crawl $z | $(date) ---"
        PJM_DATASET=$z python scripts/run_crawler.py || { echo "!! crawl failed for $z — aborting."; exit 1; }
    done
fi
for z in $_zones; do
    for f in cleaned_pjm_load_weather.csv forecast.csv congestion.csv; do
        [ -f "data/$z/cleaned/$f" ] || { echo "!! data/$z/cleaned/$f missing — run with PJM_CRAWL=1."; exit 1; }
    done
    PJM_DATASET=$z python -c "import src.config as c; print(f'  {c.DATASET}: split {c.split_tag()}  trend {c.DATASET in c.TREND_CONFIG}')"
done

# --- 2. Train + evaluate, zones in parallel -------------------------------------------------
for z in $_zones; do
    (
        export PJM_DATASET=$z OMP_NUM_THREADS=$_threads MKL_NUM_THREADS=$_threads \
               OPENBLAS_NUM_THREADS=$_threads
        python -u scripts/Model_Training.py > "logs/retrain_${SLURM_JOB_ID}_${z}.log" 2>&1
        rc=$?
        echo "--- train $z finished rc=$rc | $(date) ---"
        exit $rc
    ) &
done
_failed=0
for job in $(jobs -p); do wait "$job" || _failed=$((_failed + 1)); done
echo "--- training done: $_failed zone(s) failed | $(date) ---"

# --- 3. Optional zero-shot TimesFM rows (nothing trained; needs the timesfm package) --------
if [ "$_timesfm" = "1" ]; then
    for z in $_zones; do
        for m in direct residual; do
            PJM_DATASET=$z OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} \
                python scripts/run_foundation.py --model timesfm --mode $m \
                || echo "!! TimesFM $m failed for $z — continuing."
        done
    done
fi

# --- 4. Scoreboard per zone (val metrics, read back from the metrics files) -----------------
for z in $_zones; do
    PJM_DATASET=$z python scripts/run_foundation.py --scoreboard \
        || echo "!! scoreboard failed for $z — the per-model metrics files are still on disk."
done

echo "============================================================"
echo "done $(date)   failed zones: $_failed"
echo "results:  results/{zone}/evaluation/<model>/<split>/   scoreboard: results/{zone}/evaluation/_scoreboard.csv"
echo "next:     ./bundle_serving.sh  (needs gh — run it from a login node)"
echo "============================================================"
[ "$_failed" -eq 0 ]
