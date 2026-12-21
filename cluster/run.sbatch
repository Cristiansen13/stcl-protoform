#!/bin/bash
# Run any project command on one A100, inside the shared torch container with the project venv.
#   ssh fep "sbatch --job-name=wikihan --time=02:00:00 stcl/cluster/run.sbatch cluster/jobs/wikihan_gru_gpu.sh"
#   (a job file under cluster/jobs/, relative to ~/stcl; or the command itself as arguments)
# PROTOREC_DEVICE=cuda moves every model and batch to the GPU (scripts without a --device flag too).
# Limits: 2 jobs per user at a time, 12 h per job.
#SBATCH --job-name=stcl
#SBATCH --partition=dgxa100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --exclude=dgxa100-ncit-wn01
#SBATCH --output=stcl-%x-%j.out
set -uo pipefail
[ "$#" -gt 0 ] || { echo "usage: sbatch run.sbatch <command ...>"; exit 2; }
SIF=/export/projects/nlp/containers/torch-2.13.sif
cd "$HOME/stcl"
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export APPTAINERENV_PROTOREC_THREADS="$SLURM_CPUS_PER_TASK"
export APPTAINERENV_PROTOREC_DEVICE="${PROTOREC_DEVICE:-cuda}"
export APPTAINERENV_PYTHONPATH=src:scripts
echo "node=$(hostname) job=$SLURM_JOB_ID cmd: $*"
# a single argument naming a job file (cluster/jobs/*.sh) runs that file; anything else runs as given
if [ "$#" -eq 1 ] && [ -f "$1" ]; then set -- bash -e "$1"; fi
apptainer exec --nv "$SIF" bash -c '. .venv/bin/activate && exec "$@"' _ "$@"
rc=$?
echo "=== done (exit $rc) ==="
exit $rc
