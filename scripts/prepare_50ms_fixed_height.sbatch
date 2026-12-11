#!/bin/bash
# Write up to three handoff regions, then submit one refinement per branch
# that was actually written and a confirmation of those refinements.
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
refinement_audit_start="${REFINEMENT_AUDIT_START:?REFINEMENT_AUDIT_START is required}"
final_start="${FINAL_START_SEED:?FINAL_START_SEED is required}"
voltage_ns="${VOLTAGE_NS:-10}"
case "${voltage_ns}" in
  10) name_prefix=fh10ns ;;
  100) name_prefix=fh50 ;;
  *) echo "VOLTAGE_NS must be 10 or 100, got ${voltage_ns}" >&2; exit 2 ;;
esac

gate_args=()
if [[ "${NO_ELIGIBILITY_GATE:-}" == 1 ]]; then
  gate_args+=(--no-eligibility-gate)
fi

"${PYTHON}" scripts/prepare_basin_refinement.py \
  --discovery "${workflow_root}/discovery/joint.npz" \
  --base "${workflow_root}/collect/joint.npz" \
  --out "${workflow_root}/branches" \
  --handoff "${workflow_root}/handoff/summary.json" \
  --top 3 \
  "${gate_args[@]}"

shopt -s nullglob
mapfile -t branches < <(printf '%s\n' "${workflow_root}"/branches/branch_*.npz | sort)
if [[ ${#branches[@]} -eq 0 || ! -f "${branches[0]}" ]]; then
  echo "prepare wrote no branches" >&2
  exit 1
fi

physics=(--speed 50 --voltage-ns "${voltage_ns}" --noise 10 --heating end --diabatic --fix-height)
if [[ "${SYMMETRIC_WAVEFORM:-1}" == 0 ]]; then
  symmetric_on=0
else
  symmetric_on=1
fi
if [[ "${FREE_MID_TIME:-}" == 1 && "${symmetric_on}" == 1 ]]; then
  echo "FREE_MID_TIME and SYMMETRIC_WAVEFORM cannot both be set" >&2
  exit 2
fi
if [[ "${FREE_MID_TIME:-}" == 1 ]]; then
  physics+=(--free-mid-time)
  name_prefix="${name_prefix}-mid"
fi
if [[ "${symmetric_on}" == 1 ]]; then
  physics+=(--symmetric-waveform)
  name_prefix="${name_prefix}-sym"
fi
refinement_jobs=()
for path in "${branches[@]}"; do
  region_index="${path##*/branch_}"
  region_index="${region_index%.npz}"
  refinement_seed=$((90 + region_index))
  refinement_job=$(sbatch --parsable --time=16:00:00 --job-name="${name_prefix}-r${region_index}" \
    --export=ALL,ION_NPE_ROOT="${PROJECT_DIR}" \
    scripts/mehta.sbatch field-cem \
    --data "${path}" \
    --init "${workflow_root}/discovery/round_6.pt" \
    --ranker-weights "${workflow_root}/discovery/mean_round_6" \
    --seed "${refinement_seed}" --iterations 4 --screen 2000 --simulate 152 \
    --acquisition hybrid --ranker mean --mean-ensemble 5 \
    --exploit 112 --explore 24 --control 16 \
    --cold-rank-weight 1 --reference-weight 1 \
    --cold-quantile 0.3 --reliability-power 1 \
    --race-seed-stages 4 8 20 --race-promotions 24 8 \
    --audit-seed-count 12 --audit-start-seed "${refinement_audit_start}" --audit-z 1.0 --audit-margin 0 \
    --audit-candidates-per-group 2 \
    --correlated-local --local-scales 0.05 0.1 0.2 0.4 --local-fraction 0.75 \
    --adaptive-local-cem --local-cem-centers 4 --local-cem-elite 32 \
    --local-cem-radius 6.0 --local-cem-shrinkage 0.25 \
    --adaptive-trust --trust-expand 1.10 --trust-shrink 0.50 \
    --trust-min-scale 0.005 --trust-max-scale 0.40 \
    --local-delta-gp --local-thompson \
    "${physics[@]}" \
    -o "${workflow_root}/refine_${region_index}")
  refinement_jobs+=("${refinement_job}")
  echo "refinement ${region_index} ${refinement_job} ${path}"
done

refinement_dependency=$(IFS=:; echo "${refinement_jobs[*]}")
confirm_job=$(sbatch --parsable --dependency="afterok:${refinement_dependency}" \
  --job-name="${name_prefix}-conf" \
  --export=ALL,ION_NPE_ROOT="${PROJECT_DIR}",WORKFLOW_ROOT="${workflow_root}",FINAL_START_SEED="${final_start}",VOLTAGE_NS="${voltage_ns}" \
  scripts/confirm_50ms_fixed_height.sbatch)
echo "confirmation ${confirm_job} after ${refinement_dependency}"
echo "branches ${#branches[@]}"
