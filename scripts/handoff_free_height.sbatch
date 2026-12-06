#!/bin/bash
# Rank the free-height discovery regions on one shared fresh seed panel.
# Speed, voltage hold, and the diabatic flag are read from the discovery archive.
#SBATCH --job-name=handoff-free-h
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/handoff-free-h-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/handoff-free-h-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:?WORKFLOW_ROOT is required}"
handoff_start_seed="${HANDOFF_START_SEED:?HANDOFF_START_SEED is required}"
handoff_seed_count="${HANDOFF_SEED_COUNT:-24}"

/share/mehta/zx296/jc_transport_opt/.venv/bin/python -u scripts/rank_discovery_regions.py \
  --archive "${workflow_root}/discovery/joint.npz" \
  --out "${workflow_root}/handoff" \
  --start-seed "${handoff_start_seed}" --count "${handoff_seed_count}" --workers 16
