#!/bin/bash
# Collect a free-height 100 m/s, 10 ns, 10 V/m, diabatic dataset, then run the
# quality-diversity cycle: ten-basin discovery, shared handoff, three adaptive
# local refinements, and a 64-seed confirmation.
#
# Height ends stay at 50 um. The nine interior knots, including the crossing,
# are free within ±10 um. Waveform gates are the eight stored offsets. The
# time law is the cubic spline. This script does not pass --fix-height.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"
mkdir -p /share/mehta/zx296/slurm_jobs

workflow_root="${WORKFLOW_ROOT:-${root}/results/100ms_free_height_10ns}"
n_collect="${N_COLLECT:-2000}"
discovery_audit_start=7100
handoff_start=7200
refinement_audit_start=7300
final_start=7400

if [[ -e "${workflow_root}/collect/joint.npz" \
   || -e "${workflow_root}/discovery" \
   || -e "${workflow_root}/confirmation" ]]; then
  echo "refusing to overwrite an existing workflow at ${workflow_root}" >&2
  exit 2
fi

mkdir -p "${workflow_root}"
physics=(--speed 100 --voltage-ns 10 --noise 10 --heating end --diabatic)

collect_job=$(sbatch --parsable --time=16:00:00 --job-name=free-h-collect \
  scripts/mehta_here.sbatch joint \
  -o "${workflow_root}/collect" \
  -n "${n_collect}" --iterations 0 --active 0 --epochs 1 --lbfgs 0 --seed 0 \
  "${physics[@]}")

discovery_job=$(sbatch --parsable --dependency=afterok:${collect_job} \
  --time=16:00:00 --job-name=free-h-disc \
  scripts/mehta_here.sbatch field-cem \
  --data "${workflow_root}/collect/joint.npz" \
  --init none --ranker-weights none \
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

handoff_job=$(sbatch --parsable --dependency=afterok:${discovery_job} --job-name=free-h-hand \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}",HANDOFF_START_SEED=${handoff_start},HANDOFF_SEED_COUNT=24 \
  scripts/handoff_free_height.sbatch)

prepare_job=$(sbatch --parsable --dependency=afterok:${handoff_job} --job-name=free-h-prep \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}" \
  scripts/prepare_free_height.sbatch)

refinement_jobs=()
for region_index in 0 1 2; do
  refinement_seed=$((90 + region_index))
  refinement_job=$(sbatch --parsable --dependency=afterok:${prepare_job} \
    --time=16:00:00 --job-name=free-h-r${region_index} \
    scripts/mehta_here.sbatch field-cem \
    --data "${workflow_root}/branches/branch_${region_index}.npz" \
    --init "${workflow_root}/discovery/round_6.pt" \
    --ranker-weights "${workflow_root}/discovery/mean_round_6" \
    --noise 10 --seed ${refinement_seed} --iterations 4 --screen 2000 --simulate 152 \
    --acquisition hybrid --ranker mean --mean-ensemble 5 \
    --exploit 112 --explore 24 --control 16 \
    --cold-rank-weight 1 --reference-weight 1 \
    --cold-quantile 0.3 --reliability-power 1 \
    --race-seed-stages 4 8 20 --race-promotions 24 8 \
    --audit-seed-count 12 --audit-start-seed ${refinement_audit_start} --audit-z 1.0 --audit-margin 0 \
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
done

refinement_dependency=$(IFS=:; echo "${refinement_jobs[*]}")
confirm_job=$(sbatch --parsable --dependency=afterok:${refinement_dependency} --job-name=free-h-conf \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}",FINAL_START_SEED=${final_start} \
  scripts/confirm_free_height.sbatch)

echo "output ${workflow_root}"
echo "physics ${physics[*]}"
echo "collection designs ${n_collect}  seeds 0-19"
echo "fresh panels discovery ${discovery_audit_start}-$((discovery_audit_start + 71)), handoff ${handoff_start}-$((handoff_start + 23)), refinement ${refinement_audit_start}-$((refinement_audit_start + 47)), confirmation ${final_start}-$((final_start + 63))"
echo "collection ${collect_job}"
echo "discovery ${discovery_job}"
echo "handoff ${handoff_job}"
echo "prepare ${prepare_job}"
echo "refinements ${refinement_dependency}"
echo "confirmation ${confirm_job}"
