#!/bin/bash
# 50 m/s quartic fixed-height cycle. Height stays at 50 um. There is no Ez gate.
#
# Collection resimulates the fixed-height source. The default mirrors the
# return (g4-g7 = -outbound[::-1]). SYMMETRIC_WAVEFORM=0 draws one
# independent return instead. FREE_MID_TIME=1 draws t_mid in [0.35, 0.65]
# and stays off unless set. The two switches cannot both be set.
# Discovery, one refinement per handoff region, and confirmation then search
# that same model: --speed 50, 10 ns, 10 V/m, end heating, diabatic,
# --fix-height. VOLTAGE_NS selects the hold (10 by default, 100 for the
# 100 ns cycle). Each physics flag is passed once.
# Prepare keeps at most three regions. It submits a refinement only for each
# branch file it wrote, and confirmation reads those refine archives.
# NO_ELIGIBILITY_GATE=1 ranks every region by its best complete row. The
# default still requires an audit-eligible row. Handoff does not take either
# waveform switch. RESUME_HANDOFF=1 reuses an existing collect and discovery
# via SOURCE_WORKFLOW.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"
mkdir -p /share/mehta/zx296/slurm_jobs

workflow_root="${WORKFLOW_ROOT:-${root}/results/50ms_fixed_height_10ns_symmetric}"
source_archive="${SOURCE_ARCHIVE:-/share/mehta/zx296/jc_transport_opt/results/100ms_diabatic_base_asymmetric/joint.npz}"
discovery_audit_start=9100
handoff_start=9200
refinement_audit_start=9300
final_start=9400
voltage_ns="${VOLTAGE_NS:-10}"
case "${voltage_ns}" in
  10) name_prefix=fh10ns ;;
  100) name_prefix=fh50 ;;
  *) echo "VOLTAGE_NS must be 10 or 100, got ${voltage_ns}" >&2; exit 2 ;;
esac
physics=(--speed 50 --voltage-ns "${voltage_ns}" --noise 10 --heating end --diabatic --fix-height)
if [[ "${NO_ELIGIBILITY_GATE:-}" == 1 ]]; then
  name_prefix="${name_prefix}-t3"
fi
if [[ "${SYMMETRIC_WAVEFORM:-1}" == 0 ]]; then
  symmetric_on=0
else
  symmetric_on=1
fi
if [[ "${FREE_MID_TIME:-}" == 1 && "${symmetric_on}" == 1 ]]; then
  echo "FREE_MID_TIME and SYMMETRIC_WAVEFORM cannot both be set" >&2
  exit 2
fi
free_mid=()
if [[ "${FREE_MID_TIME:-}" == 1 ]]; then
  free_mid=(--free-mid-time)
  name_prefix="${name_prefix}-mid"
fi
symmetric=()
if [[ "${symmetric_on}" == 1 ]]; then
  symmetric=(--symmetric-waveform)
  name_prefix="${name_prefix}-sym"
fi

if [[ "${RESUME_HANDOFF:-}" == 1 ]]; then
  source_workflow="${SOURCE_WORKFLOW:?SOURCE_WORKFLOW is required}"
  if [[ "${workflow_root}" -ef "${source_workflow}" ]]; then
    echo "refusing to reuse ${source_workflow} in place" >&2
    exit 2
  fi
  if [[ -e "${workflow_root}/handoff" || -e "${workflow_root}/branches" \
     || -e "${workflow_root}/confirmation" || -e "${workflow_root}/refine_0" ]]; then
    echo "refusing to overwrite an existing workflow at ${workflow_root}" >&2
    exit 2
  fi
  if [[ ! -f "${source_workflow}/collect/joint.npz" || ! -f "${source_workflow}/discovery/joint.npz" ]]; then
    echo "source workflow is missing collect or discovery" >&2
    exit 1
  fi
  mkdir -p "${workflow_root}"
  ln -s "${source_workflow}/collect" "${workflow_root}/collect"
  ln -s "${source_workflow}/discovery" "${workflow_root}/discovery"
  handoff_job=$(env -u FREE_MID_TIME -u SYMMETRIC_WAVEFORM sbatch --parsable --job-name="${name_prefix}-hand" \
    --export=ALL,ION_NPE_ROOT="${root}",WORKFLOW_ROOT="${workflow_root}",HANDOFF_START_SEED=${handoff_start},HANDOFF_SEED_COUNT=24,NO_ELIGIBILITY_GATE="${NO_ELIGIBILITY_GATE:-0}" \
    scripts/handoff_quality_diversity.sbatch)
  prepare_job=$(sbatch --parsable --dependency=afterok:${handoff_job} --job-name="${name_prefix}-prep" \
    --export=ALL,ION_NPE_ROOT="${root}",WORKFLOW_ROOT="${workflow_root}",REFINEMENT_AUDIT_START=${refinement_audit_start},FINAL_START_SEED=${final_start},VOLTAGE_NS=${voltage_ns},NO_ELIGIBILITY_GATE="${NO_ELIGIBILITY_GATE:-0}",FREE_MID_TIME="${FREE_MID_TIME:-0}",SYMMETRIC_WAVEFORM="${symmetric_on}" \
    scripts/prepare_50ms_fixed_height.sbatch)
  echo "output ${workflow_root}"
  echo "reused collect ${source_workflow}/collect"
  echo "reused discovery ${source_workflow}/discovery"
  echo "physics ${physics[*]} ${free_mid[*]} ${symmetric[*]}"
  echo "eligibility gate $([[ "${NO_ELIGIBILITY_GATE:-}" == 1 ]] && echo off || echo on)"
  echo "fresh panels handoff ${handoff_start}-$((handoff_start + 23)), refinement ${refinement_audit_start}-$((refinement_audit_start + 47)), confirmation ${final_start}-$((final_start + 63))"
  echo "handoff ${handoff_job}"
  echo "prepare ${prepare_job} submits one refinement per written branch, then confirmation"
  exit 0
fi

if [[ "${RESUME_CONFIRM:-}" == 1 ]]; then
  shopt -s nullglob
  existing=("${workflow_root}"/refine_*/joint.npz)
  if [[ ${#existing[@]} -eq 0 || ! -f "${existing[0]}" ]]; then
    echo "no finished refinement under ${workflow_root}" >&2
    exit 1
  fi
  confirm_job=$(sbatch --parsable --job-name="${name_prefix}-conf" \
    --export=ALL,ION_NPE_ROOT="${root}",WORKFLOW_ROOT="${workflow_root}",FINAL_START_SEED=${final_start},VOLTAGE_NS=${voltage_ns} \
    scripts/confirm_50ms_fixed_height.sbatch)
  echo "output ${workflow_root}"
  echo "confirmation ${confirm_job}"
  printf 'refinements'
  printf ' %s' "${existing[@]}"
  printf '\n'
  exit 0
fi

if [[ -e "${workflow_root}/collect/joint.npz" \
   || -e "${workflow_root}/discovery" \
   || -e "${workflow_root}/confirmation" ]]; then
  echo "refusing to overwrite an existing workflow at ${workflow_root}" >&2
  exit 2
fi

mkdir -p "${workflow_root}"

collect_job=$(sbatch --parsable --time=16:00:00 --job-name="${name_prefix}-collect" \
  --export=ALL,ION_NPE_ROOT="${root}" \
  scripts/mehta.sbatch collect-joint \
  --source "${source_archive}" \
  --n-per-row 1 \
  --seed 200 \
  "${physics[@]}" \
  "${free_mid[@]}" \
  "${symmetric[@]}" \
  -o "${workflow_root}/collect")

discovery_job=$(sbatch --parsable --dependency=afterok:${collect_job} \
  --time=16:00:00 --job-name="${name_prefix}-disc" \
  --export=ALL,ION_NPE_ROOT="${root}" \
  scripts/mehta.sbatch field-cem \
  --data "${workflow_root}/collect/joint.npz" \
  --init none --ranker-weights none \
  --seed 80 --iterations 6 --screen 2000 --simulate 160 \
  --acquisition hybrid --ranker mean --mean-ensemble 5 \
  --exploit 112 --explore 32 --control 16 \
  --cold-rank-weight 1 --reference-weight 1 \
  --cold-quantile 0.3 --reliability-power 1 \
  --race-seed-stages 4 12 20 --race-promotions 40 16 \
  --audit-seed-count 12 --audit-start-seed ${discovery_audit_start} --audit-z 1.0 --audit-margin 0 \
  --audit-candidates-per-group 2 \
  --basins 10 --basin-elite 64 \
  --gateway-pool 100 --gateway-count 50 --gateway-absolute 10 \
  --gateway-quality-weight 0.75 \
  --basin-prune-after 0 --basin-prune-z 1.645 --basin-prune-margin 0.10 \
  --basin-leader-fraction 0.30 \
  --global-discovery-fraction 0.25 --global-gateway-gaussian --global-gateway-scale 1.25 \
  --bridge-discovery-fraction 0.15 \
  --correlated-local --local-scales 0.1 0.2 0.4 --local-fraction 0.65 \
  "${physics[@]}" \
  "${free_mid[@]}" \
  "${symmetric[@]}" \
  -o "${workflow_root}/discovery")

handoff_job=$(env -u FREE_MID_TIME -u SYMMETRIC_WAVEFORM sbatch --parsable --dependency=afterok:${discovery_job} --job-name="${name_prefix}-hand" \
  --export=ALL,ION_NPE_ROOT="${root}",WORKFLOW_ROOT="${workflow_root}",HANDOFF_START_SEED=${handoff_start},HANDOFF_SEED_COUNT=24,NO_ELIGIBILITY_GATE="${NO_ELIGIBILITY_GATE:-0}" \
  scripts/handoff_quality_diversity.sbatch)

prepare_job=$(sbatch --parsable --dependency=afterok:${handoff_job} --job-name="${name_prefix}-prep" \
  --export=ALL,ION_NPE_ROOT="${root}",WORKFLOW_ROOT="${workflow_root}",REFINEMENT_AUDIT_START=${refinement_audit_start},FINAL_START_SEED=${final_start},VOLTAGE_NS=${voltage_ns},NO_ELIGIBILITY_GATE="${NO_ELIGIBILITY_GATE:-0}",FREE_MID_TIME="${FREE_MID_TIME:-0}",SYMMETRIC_WAVEFORM="${symmetric_on}" \
  scripts/prepare_50ms_fixed_height.sbatch)

echo "output ${workflow_root}"
echo "source ${source_archive}"
echo "physics ${physics[*]} ${free_mid[*]} ${symmetric[*]}"
echo "fresh panels discovery ${discovery_audit_start}-$((discovery_audit_start + 71)), handoff ${handoff_start}-$((handoff_start + 23)), refinement ${refinement_audit_start}-$((refinement_audit_start + 47)), confirmation ${final_start}-$((final_start + 63))"
echo "collection ${collect_job}"
echo "discovery ${discovery_job}"
echo "handoff ${handoff_job}"
echo "prepare ${prepare_job} submits one refinement per written branch, then confirmation"
