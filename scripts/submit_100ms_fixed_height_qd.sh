#!/bin/bash
# 100 m/s diabatic, 10 V/m, height pinned at 50 um, independent 24-D gates.
# CEM uses the existing 476482 archive (no recollect), then hybrid QD.
# Prepare writes however many handoff regions exist (cap 3) and only those refine.
set -euo pipefail

code=/share/mehta/zx296/jc_transport_opt_100ms_fixqd
results=/share/mehta/zx296/jc_transport_opt/results
cd "${code}"
export PYTHONPATH="${code}${PYTHONPATH:+:${PYTHONPATH}}"

workflow_root="${WORKFLOW_ROOT:-${results}/100ms_diabatic_fixed_height_qd}"
source_archive="${SOURCE_ARCHIVE:-${results}/100ms_diabatic_ensemble_waveforms/asymmetric/joint.npz}"
discovery_audit_start=4500
handoff_start=4600
refinement_audit_start=4700
final_start=4800

if [[ -e "${workflow_root}/cem" || -e "${workflow_root}/discovery" || -e "${workflow_root}/confirmation" ]]; then
  echo "refusing to overwrite ${workflow_root}" >&2
  exit 2
fi
mkdir -p "${workflow_root}"

physics=(--speed 100 --noise 10 --heating end --diabatic --fix-height)

cem_job=$(sbatch --parsable --time=12:00:00 --job-name=100ms-fix-cem \
  scripts/mehta.sbatch field-cem \
  --data "${source_archive}" \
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
  --time=12:00:00 --job-name=100ms-fix-disc \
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

handoff_job=$(sbatch --parsable --dependency=afterok:${discovery_job} --job-name=100ms-fix-hand \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}",HANDOFF_START_SEED=${handoff_start},HANDOFF_SEED_COUNT=24 \
  scripts/handoff_quality_diversity.sbatch)

prepare_job=$(sbatch --parsable --dependency=afterok:${handoff_job} --job-name=100ms-fix-prep \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}",ESTABLISHED_ARCHIVE="${source_archive}",REFINEMENT_AUDIT_START=${refinement_audit_start},FINAL_START_SEED=${final_start} \
  scripts/launch_fixed_height_refinements.sbatch)

echo "output ${workflow_root}"
echo "source ${source_archive}"
echo "physics ${physics[*]}"
echo "incumbent 476482 search-seed 46.656 fresh 58.5 on 2100-2163"
echo "fresh panels discovery ${discovery_audit_start}-$((discovery_audit_start + 71)), handoff ${handoff_start}-$((handoff_start + 23)), refinement ${refinement_audit_start}-$((refinement_audit_start + 47)), confirmation ${final_start}-$((final_start + 63))"
echo "cem ${cem_job}"
echo "discovery ${discovery_job}"
echo "handoff ${handoff_job}"
echo "prepare ${prepare_job}"
