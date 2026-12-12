#!/bin/bash
# One-time setup on an HPC login node (about 5-10 min), run from the repository root:
#     bash slurm/setup_env_hpc.sh
# Creates a dedicated environment at $HOME/proel_env. Every script then calls
# $HOME/proel_env/bin/python by its full path, so shell aliases for "python" do not matter.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
ENV=$HOME/proel_env
type module >/dev/null 2>&1 || source /etc/profile
module load miniconda3   # adjust to the conda module name on your cluster
eval "$(conda shell.bash hook)"
if [ ! -x "$ENV/bin/python" ]; then
    conda create -y -p "$ENV" python=3.11
fi
"$ENV/bin/python" -m pip install --upgrade pip
"$ENV/bin/python" -m pip install "numpy>=1.26,<2.4" "scipy>=1.11" "numba>=0.59" "pandas>=2.0,<3.0" "matplotlib>=3.8"
"$ENV/bin/python" -c "import numpy, scipy, numba, pandas, matplotlib; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| numba', numba.__version__, '| pandas', pandas.__version__)"
NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_selftest_$$ "$ENV/bin/python" self_test.py
echo "Environment ready: $ENV"
