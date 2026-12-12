#!/bin/bash
#SBATCH --job-name=proel_k07
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=24:00:00
#SBATCH --output=logs/k07_%A_%a.out
#SBATCH --error=logs/k07_%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL
##SBATCH --exclude=node1,node2   # optional: nodes to avoid
#SBATCH --array=0-449,480-639%80
# MAIN ANALYSIS, kappa = 0.7: 45 main scenarios (tasks 0-449) + 16 applied-band scenarios (480-639).
#   sbatch slurm/submit_sim_k07.sh
# Submit from the repository root; logs/ is relative to it.
WORK=${SLURM_SUBMIT_DIR:-$PWD}
PY=$HOME/proel_env/bin/python
cd "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_k07_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p results_k07/raw
$PY run_sim.py --task-id $SLURM_ARRAY_TASK_ID --kappa 0.7 --out-dir results_k07/raw
