#!/bin/bash
# Split the best fixed-height discovery regions into refinement archives.
#SBATCH --job-name=fh50-prep
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=16G
#SBATCH --time=0:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=/share/mehta/zx296/slurm_jobs/fh50-prep-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/fh50-prep-%j.err

set -euo pipefail
PROJECT_DIR="${ION_NPE_ROOT:-${SLURM_SUBMIT_DIR}}"
PYTHON="${ION_NPE_PYTHON:-${PROJECT_DIR}/.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON=/share/mehta/zx296/jc_transport_opt/.venv/bin/python
fi
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:?WORKFLOW_ROOT is required}"

"${PYTHON}" scripts/prepare_basin_refinement.py \
  --discovery "${workflow_root}/discovery/joint.npz" \
  --base "${workflow_root}/collect/joint.npz" \
  --out "${workflow_root}/branches" \
  --handoff "${workflow_root}/handoff/summary.json" \
  --top 3
