#!/bin/bash
# 100 m/s diabatic, 10 V/m, height pinned at 50 um, independent 24-D gates.
# Collection uses the quartic end-rest spline. The previous QD winner is
# resimulated on that spline and is the confirmation incumbent.
set -euo pipefail

code="$(cd "$(dirname "$0")/.." && pwd)"
results=/share/mehta/zx296/jc_transport_opt/results
cd "${code}"
export PYTHONPATH="${code}${PYTHONPATH:+:${PYTHONPATH}}"

workflow_root="${WORKFLOW_ROOT:-${results}/100ms_diabatic_spline_qd}"
source_archive="${SOURCE_ARCHIVE:-${results}/100ms_diabatic_base_asymmetric/joint.npz}"
winner_archive="${WINNER_ARCHIVE:-${results}/100ms_diabatic_fixed_height_qd/refine_0/joint.npz}"
winner_index="${WINNER_INDEX:-6439}"
incumbent="${workflow_root}/incumbent/joint.npz"
discovery_audit_start=5200
handoff_start=5300
refinement_audit_start=5400
final_start=5500

if [[ -e "${workflow_root}/base/joint.npz" || -e "${workflow_root}/cem" || -e "${workflow_root}/confirmation" ]]; then
  echo "refusing to overwrite ${workflow_root}" >&2
  exit 2
fi
mkdir -p "${workflow_root}/base" "${workflow_root}/incumbent"

"${code}/.venv/bin/python" - << PY
import numpy as np
from pathlib import Path
source = np.load("${winner_archive}")
index = int("${winner_index}")
row_keys = ("rows", "quanta", "totals", "origin", "complete", "incumbent_eligible")
n = source["rows"].shape[0]
if not 0 <= index < n:
    raise SystemExit("winner index {} outside {}".format(index, n))
if source["rows"].shape[1] != 24:
    raise SystemExit("winner width {} is not 24".format(source["rows"].shape[1]))
payload = {}
for key in source.files:
    values = source[key]
    if key == "voltage_update_s":
        continue
    if key in row_keys and getattr(values, "shape", ()) and values.shape[0] == n:
        payload[key] = values[index:index + 1]
    else:
        payload[key] = values
Path("${incumbent}").parent.mkdir(parents=True, exist_ok=True)
np.savez("${incumbent}", **payload)
print("wrote incumbent", "${incumbent}", "from index", index)
PY

physics=(--speed 100 --voltage-ns 10 --noise 10 --heating end --diabatic --fix-height)

collect_job=$(sbatch --parsable --time=8:00:00 --job-name=100ms-spl-col \
  --export=ALL,ION_NPE_ROOT="${code}",SOURCE_ARCHIVE="${source_archive}",OUT_ARCHIVE="${workflow_root}/base",WINNER_ARCHIVE="${winner_archive}",WINNER_INDEX="${winner_index}" \
  scripts/collect_100ms_spline.sbatch)

cem_job=$(sbatch --parsable --dependency=afterok:${collect_job} \
  --time=12:00:00 --job-name=100ms-spl-cem \
  --export=ALL,ION_NPE_ROOT="${code}" \
  scripts/mehta.sbatch field-cem \
  --data "${workflow_root}/base/joint.npz" \
  --init none --ranker-weights none \
  --ranker mean --mean-ensemble 5 \
  --cold-rank-weight 1 --reference-weight 1 \
  --cold-quantile 0.3 --reliability-power 1 \
  --acquisition nn \
  --seed 80 --iterations 6 --screen 2000 --simulate 160 \
  --correlated-local --local-scale 0.4 \
  "${physics[@]}" \
  -o "${workflow_root}/cem")

discovery_job=$(sbatch --parsable --dependency=afterok:${cem_job} \
  --time=12:00:00 --job-name=100ms-spl-disc \
  --export=ALL,ION_NPE_ROOT="${code}" \
  scripts/mehta.sbatch field-cem \
  --data "${workflow_root}/cem/joint.npz" \
  --init "${workflow_root}/cem/round_6.pt" \
  --ranker-weights "${workflow_root}/cem/mean_round_6" \
  --noise 10 --seed 80 --iterations 6 --screen 2000 --simulate 160 \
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
  -o "${workflow_root}/discovery")

handoff_job=$(sbatch --parsable --dependency=afterok:${discovery_job} --job-name=100ms-spl-hand \
  --export=ALL,ION_NPE_ROOT="${code}",WORKFLOW_ROOT="${workflow_root}",HANDOFF_START_SEED=${handoff_start},HANDOFF_SEED_COUNT=24 \
  scripts/handoff_quality_diversity.sbatch)

prepare_job=$(sbatch --parsable --dependency=afterok:${handoff_job} --job-name=100ms-spl-prep \
  --export=ALL,ION_NPE_ROOT="${code}",WORKFLOW_ROOT="${workflow_root}",ESTABLISHED_ARCHIVE="${incumbent}",REFINEMENT_AUDIT_START=${refinement_audit_start},FINAL_START_SEED=${final_start} \
  scripts/launch_spline_refinements.sbatch)

echo "output ${workflow_root}"
echo "source ${source_archive}"
echo "winner ${winner_archive} index ${winner_index}"
echo "physics ${physics[*]}"
echo "fresh panels discovery ${discovery_audit_start}-$((discovery_audit_start + 71)), handoff ${handoff_start}-$((handoff_start + 23)), refinement ${refinement_audit_start}-$((refinement_audit_start + 47)), confirmation ${final_start}-$((final_start + 63))"
echo "collect ${collect_job}"
echo "cem ${cem_job}"
echo "discovery ${discovery_job}"
echo "handoff ${handoff_job}"
echo "prepare ${prepare_job}"
