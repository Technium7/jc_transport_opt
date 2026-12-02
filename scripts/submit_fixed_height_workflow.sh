#!/bin/bash
# 100 m/s diabatic fixed-height field-cem.
#
# Do not train on 7.5 m/s adiabatic heating. Rebuild the start archive
# first (prepare_100ms_diabatic_base.py) or point SOURCE_ARCHIVE at a
# cache that already stores speed_m_s=100 and diabatic=true.
#
# Cluster (mehta), after a 100 m/s diabatic base exists:
#   SOURCE_ARCHIVE=results/100ms_diabatic_base/joint.npz \
#     bash scripts/submit_fixed_height_workflow.sh
#
# Local (this repo's field-cem CLI; no Slurm):
#   LOCAL=1 LIMIT=256 bash scripts/submit_fixed_height_workflow.sh
#
# If the cluster tree still has quality-diversity helpers
# (prepare_quality_diversity_base.py, hybrid --acquisition, …) those
# flags are forwarded. GitHub field-cem only has CEM + transformer.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -d /share/mehta/zx296/jc_transport_opt && -z "${PROJECT_DIR:-}" && -z "${LOCAL:-}" ]]; then
  root=/share/mehta/zx296/jc_transport_opt
fi
cd "${PROJECT_DIR:-$root}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export PROJECT_DIR="${PWD}"

speed="${SPEED:-100}"
noise="${NOISE:-10}"
workflow_root="${WORKFLOW_ROOT:-results/100ms_diabatic_field_cem}"
source_archive="${SOURCE_ARCHIVE:-results/100ms_diabatic_base/joint.npz}"
include_archive="${INCLUDE_ARCHIVE:-results/100ms_fixed_height_diabatic/joint.npz}"
geometry_source="${GEOMETRY_SOURCE:-results/field_by_amp/noise_10/joint.npz}"
limit="${LIMIT:-}"
init="${INIT:-none}"
local_run="${LOCAL:-0}"
collect="${COLLECT:-1}"
py="${ION_PYTHON:-}"
if [[ -z "$py" ]]; then
  if [[ -x .venv/bin/python ]]; then
    py=.venv/bin/python
  else
    py=python3
  fi
fi

physics=(--speed "${speed}" --noise "${noise}" --heating end --diabatic --fix-height)
if [[ "${speed}" != "100" ]]; then
  echo "refusing SPEED=${speed}; this workflow is the 100 m/s diabatic search" >&2
  exit 2
fi

if [[ -e "${workflow_root}/discovery" || -e "${workflow_root}/joint.npz" || -e "${workflow_root}/summary.txt" ]]; then
  echo "refusing to overwrite an existing workflow at ${workflow_root}" >&2
  exit 2
fi

has_qd=0
if [[ -f scripts/prepare_quality_diversity_base.py ]] \
  && "$py" -m ion_npe field-cem --help 2>/dev/null | grep -q -- '--acquisition'; then
  has_qd=1
fi

need_collect=0
if [[ ! -f "${source_archive}" ]]; then
  need_collect=1
fi
if [[ "${collect}" != "0" && -f "${source_archive}" ]]; then
  "$py" - <<PY
import sys
from pathlib import Path
import numpy as np
path = Path("${source_archive}")
try:
    data = np.load(path, allow_pickle=False)
except Exception as err:
    print("cannot read {}: {}".format(path, err), file=sys.stderr)
    sys.exit(3)
speed = float(data["speed_m_s"]) if "speed_m_s" in data.files else float("nan")
diabatic = bool(data["diabatic"]) if "diabatic" in data.files else False
if abs(speed - ${speed}) > 1e-6 or not diabatic:
    print(
        "{} is not a ${speed} m/s diabatic cache (speed_m_s={}, diabatic={})".format(
            path, speed, diabatic
        ),
        file=sys.stderr,
    )
    sys.exit(4)
print("using {}  {} rows  speed {}  diabatic {}".format(path, len(data["rows"]), speed, diabatic))
PY
  status=$?
  if [[ $status -eq 4 ]]; then
    echo "rebuild the start archive; 7.5 m/s adiabatic heating cannot seed this search" >&2
    need_collect=1
  elif [[ $status -ne 0 ]]; then
    exit $status
  fi
fi

if [[ "${need_collect}" -eq 1 ]]; then
  echo "collecting 100 m/s diabatic start archive into ${source_archive}"
  collect_args=(
    --source "${geometry_source}"
    --out "${source_archive}"
    --speed "${speed}"
    --noise "${noise}"
    --seed 100
  )
  if [[ -f "${include_archive}" ]]; then
    collect_args+=(--include "${include_archive}")
  fi
  if [[ -n "${limit}" ]]; then
    collect_args+=(--limit "${limit}")
  fi
  "$py" -u scripts/prepare_100ms_diabatic_base.py "${collect_args[@]}"
fi

mkdir -p "${workflow_root}" logs

field_cem_args=(
  field-cem
  --data "${source_archive}"
  --init "${init}"
  --noise "${noise}"
  --seed 80
  --fix-height
  --speed "${speed}"
  --diabatic
  --heating end
  -o "${workflow_root}/discovery"
)

if [[ "${has_qd}" -eq 1 ]]; then
  discovery_audit_start=2200
  handoff_start=2300
  refinement_audit_start=2340
  final_start=2400
  "$py" scripts/prepare_quality_diversity_base.py \
    --source "${source_archive}" \
    --out "${workflow_root}/base_2000.npz"
  field_cem_args=(
    field-cem
    --data "${workflow_root}/base_2000.npz"
    --ranker-weights "${RANKER_WEIGHTS:-results/surrogate_by_amp_parts/mean_transformer.pt}"
    --noise "${noise}" --seed 80 --iterations "${ITERATIONS:-6}" --screen "${SCREEN:-2000}" --simulate "${SIMULATE:-160}"
    --acquisition hybrid --ranker mean --mean-ensemble 5
    --exploit 112 --explore 32 --control 16
    --cold-rank-weight 1 --reference-weight 1
    --cold-quantile 0.3 --reliability-power 1
    --race-seed-stages 4 12 20 --race-promotions 40 16
    --audit-seed-count 12 --audit-start-seed ${discovery_audit_start} --audit-z 1.0 --audit-margin 0
    --audit-candidates-per-group 2
    --basins 10 --basin-elite 64
    --gateway-pool 100 --gateway-count 50 --gateway-absolute 10
    --gateway-quality-weight 0.75
    --basin-prune-after 0 --basin-prune-z 1.645 --basin-prune-margin 0.10
    --basin-leader-fraction 0.30
    --global-discovery-fraction 0.25 --global-gateway-gaussian --global-gateway-scale 1.25
    --bridge-discovery-fraction 0.15
    --correlated-local --local-scales 0.1 0.2 0.4 --local-fraction 0.65
    --fix-height --speed "${speed}" --diabatic --heating end
    -o "${workflow_root}/discovery"
  )
else
  field_cem_args+=(
    --iterations "${ITERATIONS:-4}"
    --screen "${SCREEN:-512}"
    --simulate "${SIMULATE:-24}"
    --epochs "${EPOCHS:-40}"
    --patience "${PATIENCE:-10}"
  )
  echo "quality-diversity field-cem is not in this checkout; using transformer CEM"
fi

launch() {
  local job_name="$1"
  shift
  if [[ "${local_run}" != "0" ]]; then
    echo "local: $py -m ion_npe $*"
    "$py" -u -m ion_npe "$@"
    return 0
  fi
  if ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch is not available here; rerun with LOCAL=1 or submit from mehta" >&2
    echo "would have run: sbatch --job-name=${job_name} scripts/mehta.sbatch $*" >&2
    exit 5
  fi
  sbatch --parsable --job-name="${job_name}" scripts/mehta.sbatch "$@"
}

echo "workflow ${workflow_root}"
echo "source ${source_archive}"
echo "physics ${physics[*]}"
echo "qd ${has_qd}"

if [[ "${local_run}" != "0" ]]; then
  launch 100ms-diabatic-cem "${field_cem_args[@]}"
  echo "local field-cem finished at ${workflow_root}/discovery"
  exit 0
fi

discovery_job=$(launch 100ms-dia-disc "${field_cem_args[@]}")
echo "discovery ${discovery_job}"

if [[ "${has_qd}" -eq 1 ]]; then
  handoff_job=$(sbatch --parsable --dependency=afterok:${discovery_job} --job-name=handoff-100ms \
    --export=ALL,WORKFLOW_ROOT="${workflow_root}",HANDOFF_START_SEED=2300,HANDOFF_SEED_COUNT=24 \
    scripts/handoff_quality_diversity.sbatch)
  prepare_job=$(sbatch --parsable --dependency=afterok:${handoff_job} --job-name=prepare-100ms \
    --export=ALL,WORKFLOW_ROOT="${workflow_root}" \
    scripts/prepare_quality_diversity.sbatch)
  refinement_jobs=()
  for region_index in 0 1 2; do
    refinement_seed=$((90 + region_index))
    refinement_job=$(sbatch --parsable --dependency=afterok:${prepare_job} \
      --job-name=100ms-refine${region_index} scripts/mehta.sbatch field-cem \
      --data "${workflow_root}/branches/branch_${region_index}.npz" \
      --init "${workflow_root}/discovery/round_6.pt" \
      --ranker-weights "${workflow_root}/discovery/mean_round_6" \
      --noise "${noise}" --seed ${refinement_seed} --iterations 4 --screen 2000 --simulate 152 \
      --acquisition hybrid --ranker mean --mean-ensemble 5 \
      --exploit 112 --explore 24 --control 16 \
      --cold-rank-weight 1 --reference-weight 1 \
      --cold-quantile 0.3 --reliability-power 1 \
      --race-seed-stages 4 8 20 --race-promotions 24 8 \
      --audit-seed-count 12 --audit-start-seed 2340 --audit-z 1.0 --audit-margin 0 \
      --audit-candidates-per-group 2 \
      --correlated-local --local-scales 0.05 0.1 0.2 0.4 --local-fraction 0.75 \
      --adaptive-local-cem --local-cem-centers 4 --local-cem-elite 32 \
      --local-cem-radius 6.0 --local-cem-shrinkage 0.25 \
      --adaptive-trust --trust-expand 1.10 --trust-shrink 0.50 \
      --trust-min-scale 0.005 --trust-max-scale 0.40 \
      --local-delta-gp --local-thompson \
      --fix-height --speed "${speed}" --diabatic --heating end \
      -o "${workflow_root}/refine_${region_index}")
    refinement_jobs+=("${refinement_job}")
  done
  refinement_dependency=$(IFS=:; echo "${refinement_jobs[*]}")
  confirm_job=$(sbatch --parsable --dependency=afterok:${refinement_dependency} --job-name=confirm-100ms \
    --export=ALL,WORKFLOW_ROOT="${workflow_root}",FINAL_START_SEED=2400 \
    scripts/confirm_quality_diversity.sbatch)
  echo "handoff ${handoff_job}"
  echo "prepare ${prepare_job}"
  echo "refinements ${refinement_dependency}"
  echo "confirmation ${confirm_job}"
fi
