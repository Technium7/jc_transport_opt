#!/bin/bash
# Blinded confirmation of 1 um free-height CEM against the pinned 476482 winner.
#SBATCH --job-name=confirm-100ms-h1um
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/confirm-100ms-h1um-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/confirm-100ms-h1um-%j.err

set -euo pipefail
cd /share/mehta/zx296/jc_transport_opt
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:-results/100ms_diabatic_height_1um}"
source_archive="${SOURCE_ARCHIVE:-results/100ms_diabatic_ensemble_waveforms/asymmetric/joint.npz}"
confirm_start="${CONFIRM_START_SEED:-3100}"

.venv/bin/python -u scripts/confirm_field.py \
  --design established "${source_archive}" best \
  --design freeheight "${workflow_root}/cem/joint.npz" best \
  --start-seed "${confirm_start}" --count 64 --workers 16 \
  --speed 100 --diabatic --heating end \
  --out "${workflow_root}/confirmation"
