#!/bin/bash
# Fresh-seed confirmation of the three free-height refinements.
#SBATCH --job-name=confirm-free-h
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/confirm-free-h-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/confirm-free-h-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:?WORKFLOW_ROOT is required}"
final_start_seed="${FINAL_START_SEED:?FINAL_START_SEED is required}"

/share/mehta/zx296/jc_transport_opt/.venv/bin/python -u scripts/confirm_field.py \
  --design challenger0 "${workflow_root}/refine_0/joint.npz" best \
  --design challenger1 "${workflow_root}/refine_1/joint.npz" best \
  --design challenger2 "${workflow_root}/refine_2/joint.npz" best \
  --start-seed "${final_start_seed}" --count 64 --workers 16 \
  --speed 100 --voltage-ns 10 --diabatic --heating end \
  --out "${workflow_root}/confirmation"
