#!/bin/bash
#SBATCH --job-name=proel_real
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/realdata_%j.out
#SBATCH --error=logs/realdata_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL
##SBATCH --exclude=node1,node2   # optional: nodes to avoid
# Real-data analysis (about 2 min):  sbatch slurm/submit_realdata.sh
# Submit from the repository root; logs/ is relative to it.
WORK=${SLURM_SUBMIT_DIR:-$PWD}
PY=$HOME/proel_env/bin/python
cd "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_real_${SLURM_JOB_ID}
mkdir -p results_realdata
$PY run_realdata.py --out-dir results_realdata                     # main: kappa 0.7, reported slope rule
$PY run_realdata.py --out-dir results_realdata --eps-rule sym      # sensitivity: symmetric slope quotient
$PY run_realdata.py --out-dir results_realdata --kappa 1.0         # sensitivity: kappa = 1
$PY fig_realdata.py results_realdata/realdata_results.json
