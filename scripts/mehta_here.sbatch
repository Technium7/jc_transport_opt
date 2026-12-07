#!/bin/bash
# Parallel ion_npe command in the directory from which this script was submitted.
# Rank 0 runs the command and trains. Every task simulates its share of a batch.
#
#   sbatch scripts/mehta_here.sbatch joint -o results/example --speed 100 --noise 10 --diabatic
#SBATCH --job-name=ion-npe
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH -n 16
#SBATCH --ntasks-per-node=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/ion-npe-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/ion-npe-%j.err

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: sbatch scripts/mehta_here.sbatch <ion_npe arguments>" >&2
  exit 2
fi

cd "${SLURM_SUBMIT_DIR}"
mkdir -p /share/mehta/zx296/slurm_jobs
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export ION_NPE_FARM="${PWD}/outputs/farm/${SLURM_JOB_ID}"
export ION_FARM_DIR="${PWD}/outputs/farm/${SLURM_JOB_ID}"
mkdir -p "${ION_NPE_FARM}" "${ION_FARM_DIR}"

echo "host $(hostname)  dir ${PWD}  nodes ${SLURM_NNODES}  tasks ${SLURM_NTASKS}  start $(date)"
echo "command: ion_npe $*"

srun --overlap --ntasks="${SLURM_NTASKS}" \
  --ntasks-per-node="${SLURM_NTASKS_PER_NODE:-${SLURM_NTASKS}}" \
  --cpus-per-task=1 --cpu-bind=cores \
  /share/mehta/zx296/jc_transport_opt/.venv/bin/python -u -m ion_npe "$@"

echo "finished $(date)"
