#!/bin/bash
# First job on the cluster: build the project venv on top of the shared torch container,
# check CUDA, run the test suite, and a 2-epoch GPU smoke training.
#   ssh fep "sbatch stcl/cluster/setup.sbatch"
#SBATCH --job-name=stcl-setup
#SBATCH --partition=dgxa100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=dgxa100-ncit-wn01
#SBATCH --output=stcl-setup-%j.out
set -uo pipefail
SIF=/export/projects/nlp/containers/torch-2.13.sif
cd "$HOME/stcl"
export APPTAINERENV_PYTHONNOUSERSITE=1          # ~/.local holds another project's packages
export APPTAINERENV_OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export APPTAINERENV_PROTOREC_THREADS="$SLURM_CPUS_PER_TASK"
echo "node=$(hostname) job=$SLURM_JOB_ID"

# srun inside dgxa100 batch jobs is broken on this cluster: call apptainer directly
apptainer exec --nv "$SIF" bash -lc '
set -e
python3 --version
python3 -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"-\")"
# the container has no ensurepip: a venv without pip that sees the packages of the container, pip included
if [ ! -f .venv/.ready ]; then rm -rf .venv; python3 -m venv --without-pip --system-site-packages .venv; fi
. .venv/bin/activate
python -m pip --version
python -m pip install --no-cache-dir -q "numpy>=1.26" "pandas>=2.0" "scikit-learn==1.7.2" "sklearn-crfsuite>=0.5" \
    "python-crfsuite>=0.9.10" "editdistance>=0.8" "panphon>=0.21" "lingpy==2.6.14" "lingrex==1.4.2" \
    "python-igraph>=0.11" "matplotlib>=3.8" "tqdm>=4.66" "requests>=2.31" pytest
touch .venv/.ready
python -m pip list 2>/dev/null | grep -i -E "^(torch|numpy|scikit-learn|lingpy|lingrex|python-crfsuite|igraph|python-igraph|panphon|editdistance) "
export PYTHONPATH=src:scripts
echo "=== tests"
python -X utf8 -m pytest tests -q 2>&1 | tail -3
echo "=== GPU smoke training"
python -X utf8 -m protorec.train --dataset purus_r0 --model gru --epochs 2 --device cuda \
    --out /tmp/stcl_smoke_$SLURM_JOB_ID 2>&1 | grep -v -i warn | tail -4
rm -rf /tmp/stcl_smoke_$SLURM_JOB_ID
'
echo "=== done (exit $?) ==="
