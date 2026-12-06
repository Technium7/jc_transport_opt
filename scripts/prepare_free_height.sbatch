#!/bin/bash
# Split the three best free-height discovery regions into refinement archives.
#SBATCH --job-name=prepare-free-h
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=16G
#SBATCH --time=0:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=/share/mehta/zx296/slurm_jobs/prepare-free-h-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/prepare-free-h-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:?WORKFLOW_ROOT is required}"

/share/mehta/zx296/jc_transport_opt/.venv/bin/python scripts/prepare_basin_refinement.py \
  --discovery "${workflow_root}/discovery/joint.npz" \
  --base "${workflow_root}/collect/joint.npz" \
  --out "${workflow_root}/branches" \
  --handoff "${workflow_root}/handoff/summary.json" \
  --top 3
