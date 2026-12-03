#!/bin/bash
# Parallel ion_npe command on the mehta node.
# The mehta partition is one machine, mehta-cpu-01, with 16 cores.
# This allocation takes all of them. Rank 0 runs the command and trains.
# Every task simulates its own share of each collection batch.
#
#   sbatch scripts/mehta.sbatch nearby -o outputs/electrodes --noise 0 --seeds 0 \
#       -n 2000 --per-round 1000 --iterations 3 --epochs 40 --lbfgs 15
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
  echo "usage: sbatch scripts/mehta.sbatch <ion_npe arguments>" >&2
  exit 2
fi

PROJECT_DIR="${ION_NPE_ROOT:-${SLURM_SUBMIT_DIR}}"
PYTHON="${ION_NPE_PYTHON:-${PROJECT_DIR}/.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON=/share/mehta/zx296/jc_transport_opt/.venv/bin/python
fi
required="${ION_NPE_REQUIRED_FILE:-}"
if [[ -n "${required}" && ! -e "${required}" ]]; then
  echo "skipping: missing ${required}"
  exit 0
fi

cd "${PROJECT_DIR}"
mkdir -p /share/mehta/zx296/slurm_jobs

export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export ION_NPE_FARM="${PWD}/outputs/farm/${SLURM_JOB_ID}"
export ION_FARM_DIR="${PWD}/outputs/farm/${SLURM_JOB_ID}"
mkdir -p "${ION_NPE_FARM}" "${ION_FARM_DIR}"

echo "host $(hostname)  nodes ${SLURM_NNODES}  tasks ${SLURM_NTASKS}  start $(date)"
echo "code ${PROJECT_DIR}  python ${PYTHON}"
echo "command: ion_npe $*"

# The batch shell only waits. --overlap lets every allocated task use this step.
srun --overlap --ntasks="${SLURM_NTASKS}" \
  --ntasks-per-node="${SLURM_NTASKS_PER_NODE:-${SLURM_NTASKS}}" \
  --cpus-per-task=1 --cpu-bind=cores \
  "${PYTHON}" -u -m ion_npe "$@"

echo "finished $(date)"
