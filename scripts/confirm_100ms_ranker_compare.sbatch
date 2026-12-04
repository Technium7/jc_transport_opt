#!/bin/bash
# Blinded paired confirmation of joint-transformer vs mean-ensemble CEM winners.
#SBATCH --job-name=confirm-100ms-ranker
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/confirm-100ms-ranker-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/confirm-100ms-ranker-%j.err

set -euo pipefail
cd /share/mehta/zx296/jc_transport_opt
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:-results/100ms_diabatic_ranker_compare}"
confirm_start="${CONFIRM_START_SEED:-2000}"

.venv/bin/python -u scripts/confirm_field.py \
  --design established "${workflow_root}/base.npz" best \
  --design joint "${workflow_root}/joint/joint.npz" best \
  --design mean "${workflow_root}/mean/joint.npz" best \
  --start-seed "${confirm_start}" --count 64 --workers 16 \
  --speed 100 --diabatic --heating end \
  --out "${workflow_root}/confirmation"

.venv/bin/python -u scripts/compare_ranker_cem.py \
  --root "${workflow_root}" \
  --out "${workflow_root}/comparison.json"
