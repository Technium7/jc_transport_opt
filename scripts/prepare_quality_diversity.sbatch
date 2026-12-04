#!/bin/bash
#SBATCH --job-name=prepare-qd
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=16G
#SBATCH --time=0:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=/share/mehta/zx296/slurm_jobs/prepare-qd-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/prepare-qd-%j.err

set -euo pipefail
cd /share/mehta/zx296/jc_transport_opt
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:-outputs/quality_diversity}"

.venv/bin/python scripts/prepare_basin_refinement.py \
  --discovery "${workflow_root}/discovery/joint.npz" \
  --base "${workflow_root}/base_2000.npz" \
  --out "${workflow_root}/branches" \
  --handoff "${workflow_root}/handoff/summary.json" \
  --top 3
