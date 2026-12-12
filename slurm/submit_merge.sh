#!/bin/bash
#SBATCH --job-name=proel_merge
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/merge_%j.out
#SBATCH --error=logs/merge_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL
##SBATCH --exclude=node1,node2   # optional: nodes to avoid
# Run after both arrays (use their job ids):
#   sbatch --dependency=afterany:<K07_JOBID>:<K1_JOBID> slurm/submit_merge.sh
# Submit from the repository root; logs/ is relative to it.
WORK=${SLURM_SUBMIT_DIR:-$PWD}
PY=$HOME/proel_env/bin/python
cd "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_merge_${SLURM_JOB_ID}
$PY check_progress.py --run k07
$PY check_progress.py --run k1
$PY merge_results.py --raw results_k07/raw --out results_k07
$PY merge_results.py --raw results_k1/raw  --out results_k1
# Paper figures: kappa = 0.7 main analysis, kappa = 1 comparison
$PY make_plots.py --summary results_k07/summary.json --out results_k07/figures \
    --label "κ = 0.7" --compare results_k1/summary.json --compare-label "κ = 1"
# Bundle the summaries (small) for download
tar czf proel_summaries.tar.gz results_k07/summary*.json results_k07/summary_*.csv results_k07/tables \
    results_k07/figures results_k1/summary*.json results_k1/summary_*.csv results_k1/tables \
    results_realdata 2>/dev/null || true
echo "wrote $WORK/proel_summaries.tar.gz"
