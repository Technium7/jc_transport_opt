#!/bin/bash
# Fresh-seed confirmation of the three 50 m/s fixed-height refinements.
#SBATCH --job-name=fh50-conf
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/fh50-conf-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/fh50-conf-%j.err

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
workflow_root="${WORKFLOW_ROOT:?WORKFLOW_ROOT is required}"
final_start_seed="${FINAL_START_SEED:?FINAL_START_SEED is required}"

"${PYTHON}" -u scripts/confirm_field.py \
  --design challenger0 "${workflow_root}/refine_0/joint.npz" best \
  --design challenger1 "${workflow_root}/refine_1/joint.npz" best \
  --design challenger2 "${workflow_root}/refine_2/joint.npz" best \
  --start-seed "${final_start_seed}" --count 64 --workers 16 \
  --speed 50 --voltage-ns 100 --diabatic --heating end \
  --out "${workflow_root}/confirmation"
