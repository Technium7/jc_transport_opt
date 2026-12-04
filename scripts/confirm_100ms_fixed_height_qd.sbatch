#!/bin/bash
# Blinded confirmation of fixed-height 100 m/s QD refinements against 476482.
#SBATCH --job-name=confirm-100ms-fixqd
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/share/mehta/zx296/slurm_jobs/confirm-100ms-fixqd-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/confirm-100ms-fixqd-%j.err

set -euo pipefail
cd /share/mehta/zx296/jc_transport_opt_100ms_fixqd
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
workflow_root="${WORKFLOW_ROOT:-/share/mehta/zx296/jc_transport_opt/results/100ms_diabatic_fixed_height_qd}"
final_start_seed="${FINAL_START_SEED:-4800}"
established="${ESTABLISHED_ARCHIVE:-/share/mehta/zx296/jc_transport_opt/results/100ms_diabatic_ensemble_waveforms/asymmetric/joint.npz}"

shopt -s nullglob
refines=("${workflow_root}"/refine_*/joint.npz)
if [[ ${#refines[@]} -eq 0 ]]; then
  echo "no refinement archives under ${workflow_root}" >&2
  exit 1
fi
IFS=$'\n' refines=($(printf '%s\n' "${refines[@]}" | sort))
unset IFS

args=(--design established "${established}" best)
index=0
for path in "${refines[@]}"; do
  args+=(--design "challenger${index}" "${path}" best)
  index=$((index + 1))
done

.venv/bin/python -u scripts/confirm_field.py \
  "${args[@]}" \
  --start-seed "${final_start_seed}" --count 64 --workers 16 \
  --speed 100 --diabatic --heating end \
  --out "${workflow_root}/confirmation"
