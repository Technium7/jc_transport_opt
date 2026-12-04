#!/bin/bash
# Blinded confirmation of 100 m/s diabatic fixed-height QD refinements.
#SBATCH --job-name=confirm-100ms-qd
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/confirm-100ms-qd-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/confirm-100ms-qd-%j.err

set -euo pipefail
cd /share/mehta/zx296/jc_transport_opt
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:-results/100ms_diabatic_qd}"
final_start_seed="${FINAL_START_SEED:-2800}"
established="${ESTABLISHED_ARCHIVE:-results/100ms_diabatic_base_symmetric/joint.npz}"

.venv/bin/python -u scripts/confirm_field.py \
  --design established "${established}" best \
  --design challenger0 "${workflow_root}/refine_0/joint.npz" best \
  --design challenger1 "${workflow_root}/refine_1/joint.npz" best \
  --design challenger2 "${workflow_root}/refine_2/joint.npz" best \
  --start-seed "${final_start_seed}" --count 64 --workers 16 \
  --speed 100 --diabatic --heating end \
  --out "${workflow_root}/confirmation"
