#!/bin/bash
#SBATCH --job-name=handoff-qd
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/handoff-qd-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/handoff-qd-%j.err

set -euo pipefail
cd /share/mehta/zx296/jc_transport_opt_100ms_fixqd
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:-outputs/gateway_gaussian}"
handoff_start_seed="${HANDOFF_START_SEED:-1400}"
handoff_seed_count="${HANDOFF_SEED_COUNT:-24}"

.venv/bin/python -u scripts/rank_discovery_regions.py \
  --archive "${workflow_root}/discovery/joint.npz" \
  --out "${workflow_root}/handoff" \
  --start-seed "${handoff_start_seed}" --count "${handoff_seed_count}" --workers 16
