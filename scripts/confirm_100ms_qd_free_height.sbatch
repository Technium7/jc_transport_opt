#!/bin/bash
# Blinded confirmation of unfixed-height 100 m/s diabatic QD refinements
# against the 476482 fixed-height ensemble CEM winner. Missing refine_N
# archives (prepare wrote fewer than three branches) are omitted.
#SBATCH --job-name=confirm-100ms-fh-qd
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/confirm-100ms-fh-qd-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/confirm-100ms-fh-qd-%j.err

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
workflow_root="${WORKFLOW_ROOT:-/share/mehta/zx296/jc_transport_opt/results/100ms_diabatic_qd_free_height}"
final_start_seed="${FINAL_START_SEED:-3800}"
established="${ESTABLISHED_ARCHIVE:-/share/mehta/zx296/jc_transport_opt/results/100ms_diabatic_ensemble_waveforms/asymmetric/joint.npz}"

designs=(--design established "${established}" best)
for region_index in 0 1 2; do
  archive="${workflow_root}/refine_${region_index}/joint.npz"
  if [[ -f "${archive}" ]]; then
    designs+=(--design "challenger${region_index}" "${archive}" best)
  else
    echo "omitting missing ${archive}"
  fi
done
if [[ ${#designs[@]} -lt 6 ]]; then
  echo "need established plus at least one refinement archive" >&2
  exit 2
fi

"${PYTHON}" -u scripts/confirm_field.py \
  "${designs[@]}" \
  --start-seed "${final_start_seed}" --count 64 --workers 16 \
  --speed 100 --diabatic --heating end \
  --out "${workflow_root}/confirmation"
