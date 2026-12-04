#!/bin/bash
# Resimulate ~2000 independent-return designs with the quartic spline, then
# label the previous fixed-height QD winner on that same spline.
#SBATCH --job-name=100ms-spl-col
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH -n 16
#SBATCH --ntasks-per-node=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/100ms-spl-col-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/100ms-spl-col-%j.err

set -euo pipefail

PROJECT_DIR="${ION_NPE_ROOT:-${SLURM_SUBMIT_DIR}}"
PYTHON="${ION_NPE_PYTHON:-${PROJECT_DIR}/.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON=/share/mehta/zx296/jc_transport_opt/.venv/bin/python
fi
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export ION_NPE_FARM="${PWD}/outputs/farm/${SLURM_JOB_ID}"
export ION_FARM_DIR="${PWD}/outputs/farm/${SLURM_JOB_ID}"
mkdir -p "${ION_NPE_FARM}" "${ION_FARM_DIR}"

source_archive="${SOURCE_ARCHIVE:?}"
out_archive="${OUT_ARCHIVE:?}"
winner_archive="${WINNER_ARCHIVE:?}"
winner_index="${WINNER_INDEX:?}"

echo "host $(hostname)  tasks ${SLURM_NTASKS}  start $(date)"
echo "code ${PROJECT_DIR}"
echo "collect-joint source ${source_archive}"
echo "winner ${winner_archive} index ${winner_index}"
echo "voltage hold 10 ns"

srun --overlap --ntasks="${SLURM_NTASKS}" \
  --ntasks-per-node="${SLURM_NTASKS_PER_NODE:-${SLURM_NTASKS}}" \
  --cpus-per-task=1 --cpu-bind=cores \
  "${PYTHON}" -u -m ion_npe collect-joint \
  --source "${source_archive}" \
  --n-per-row 1 \
  --seed 200 \
  --speed 100 --voltage-ns 10 --noise 10 --heating end --diabatic --fix-height \
  -o "${out_archive}"

srun --overlap --ntasks="${SLURM_NTASKS}" \
  --ntasks-per-node="${SLURM_NTASKS_PER_NODE:-${SLURM_NTASKS}}" \
  --cpus-per-task=1 --cpu-bind=cores \
  "${PYTHON}" -u scripts/append_exact_joint_row.py \
  --archive "${out_archive}/joint.npz" \
  --source "${winner_archive}" \
  --index "${winner_index}" \
  --speed 100 --voltage-ns 10 --noise 10 --heating end --diabatic --fix-height

echo "finished $(date)"
