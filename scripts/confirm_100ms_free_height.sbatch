#!/bin/bash
# Blinded confirmation: 476482 fixed-height winner vs unfixed-height CEM.
#SBATCH --job-name=confirm-100ms-fh
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/confirm-100ms-fh-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/confirm-100ms-fh-%j.err

set -euo pipefail
PROJECT_DIR="${ION_NPE_ROOT:-${SLURM_SUBMIT_DIR}}"
PYTHON="${ION_NPE_PYTHON:-${PROJECT_DIR}/.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON=/share/mehta/zx296/jc_transport_opt/.venv/bin/python
fi
cd "${PROJECT_DIR}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:-/share/mehta/zx296/jc_transport_opt/results/100ms_diabatic_ensemble_free_height}"
established="${ESTABLISHED_ARCHIVE:-/share/mehta/zx296/jc_transport_opt/results/100ms_diabatic_ensemble_waveforms/asymmetric/joint.npz}"
confirm_start="${CONFIRM_START_SEED:-3100}"

"${PYTHON}" -u scripts/confirm_field.py \
  --design established "${established}" best \
  --design freeheight "${workflow_root}/joint.npz" best \
  --start-seed "${confirm_start}" --count 64 --workers 16 \
  --speed 100 --diabatic --heating end \
  --out "${workflow_root}/confirmation"
