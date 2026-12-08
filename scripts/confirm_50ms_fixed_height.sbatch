#!/bin/bash
# Fresh-seed confirmation of the refinements that were actually written.
# --top 3 is a cap. Handoff can keep fewer regions, and this job confirms
# every refine_*/joint.npz that exists instead of requiring three archives.
#SBATCH --job-name=fh50-conf
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/fh50-conf-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/fh50-conf-%j.err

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
workflow_root="${WORKFLOW_ROOT:?WORKFLOW_ROOT is required}"
final_start_seed="${FINAL_START_SEED:?FINAL_START_SEED is required}"
voltage_ns="${VOLTAGE_NS:-100}"
case "${voltage_ns}" in
  10|  100) ;;
  *) echo "VOLTAGE_NS must be 10 or 100, got ${voltage_ns}" >&2; exit 2 ;;
esac

shopt -s nullglob
refines=("${workflow_root}"/refine_*/joint.npz)
if [[ ${#refines[@]} -eq 0 ]]; then
  echo "no refinement archives under ${workflow_root}" >&2
  exit 1
fi
IFS=$'\n' refines=($(printf '%s\n' "${refines[@]}" | sort))
unset IFS

args=()
index=0
for path in "${refines[@]}"; do
  args+=(--design "challenger${index}" "${path}" best)
  echo "confirm challenger${index} ${path}"
  index=$((index + 1))
done

"${PYTHON}" -u scripts/confirm_field.py \
  "${args[@]}" \
  --start-seed "${final_start_seed}" --count 64 --workers 16 \
  --speed 50 --voltage-ns "${voltage_ns}" --diabatic --heating end \
  --out "${workflow_root}/confirmation"
