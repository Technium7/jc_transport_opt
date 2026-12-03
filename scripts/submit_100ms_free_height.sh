#!/bin/bash
# Unfixed-height 100 m/s diabatic chain: independent-return collection, mean-
# ensemble CEM, then hybrid / basin QD. Same knobs as
# submit_100ms_varied_return.sh + submit_100ms_qd_varied.sh, without --fix-height.
#
# Heights h0_z…h6_z stay free. Return gates g4–g7 are redrawn independently.
# Heating is 100 m/s diabatic; source geometries come from field_by_amp (do not
# reuse 7.5 m/s totals or outputs/cem_10vm). The 476482 fixed-height CEM archive
# is included so the 46.7 incumbent stays in the table.
set -euo pipefail

CODE="${ION_NPE_ROOT:-/share/mehta/zx296/jc_transport_opt_100ms_freeh}"
RESULTS="${RESULTS_ROOT:-/share/mehta/zx296/jc_transport_opt/results}"
PYTHON="${ION_NPE_PYTHON:-/share/mehta/zx296/jc_transport_opt/.venv/bin/python}"

cd "${CODE}"
export ION_NPE_ROOT="${CODE}"
export ION_NPE_PYTHON="${PYTHON}"
export PYTHONPATH="${CODE}${PYTHONPATH:+:${PYTHONPATH}}"

out_archive="${OUT_ARCHIVE:-${RESULTS}/100ms_diabatic_base_free_height}"
cem_root="${CEM_ROOT:-${RESULTS}/100ms_diabatic_ensemble_free_height}"
qd_root="${QD_ROOT:-${RESULTS}/100ms_diabatic_qd_free_height}"
source_archive="${SOURCE_ARCHIVE:-${RESULTS}/field_by_amp/noise_10/joint.npz}"
include_archive="${INCLUDE_ARCHIVE:-${RESULTS}/100ms_diabatic_ensemble_waveforms/asymmetric/joint.npz}"
confirm_start="${CONFIRM_START_SEED:-3100}"
discovery_audit_start=3500
handoff_start=3600
refinement_audit_start=3700
final_start=3800

if [[ -e "${out_archive}/joint.npz" ]]; then
  echo "refusing to overwrite ${out_archive}/joint.npz" >&2
  exit 2
fi
if [[ -e "${cem_root}/joint.npz" || -e "${cem_root}/round_6.pt" ]]; then
  echo "refusing to overwrite an existing CEM run at ${cem_root}" >&2
  exit 2
fi
if [[ -e "${qd_root}/base_2000.npz" \
   || -e "${qd_root}/discovery" \
   || -e "${qd_root}/confirmation" ]]; then
  echo "refusing to overwrite an existing QD workflow at ${qd_root}" >&2
  exit 2
fi
if [[ -e "${RESULTS}/100ms_diabatic_qd_varied/discovery" ]]; then
  echo "leaving ${RESULTS}/100ms_diabatic_qd_varied/discovery untouched" >&2
fi

mkdir -p "${out_archive}" "${cem_root}" "${qd_root}"

physics=(--speed 100 --noise 10 --heating end --diabatic)
export_env="ALL,ION_NPE_ROOT=${CODE},ION_NPE_PYTHON=${PYTHON}"

collect_job=$(sbatch --parsable --time=8:00:00 --job-name=100ms-fh-col \
  --export="${export_env}" \
  scripts/mehta.sbatch collect-joint \
  --source "${source_archive}" \
  --include "${include_archive}" \
  --n-per-row 1 \
  --seed 200 \
  "${physics[@]}" \
  -o "${out_archive}")

ensemble=(
  --init none --ranker-weights none
  --ranker mean --mean-ensemble 5
  --cold-rank-weight 1 --reference-weight 1
  --cold-quantile 0.3 --reliability-power 1
  --acquisition nn
  --seed 80 --iterations 6 --screen 2000 --simulate 160
  --correlated-local --local-scale 0.4
  "${physics[@]}"
)

cem_job=$(sbatch --parsable --dependency=afterok:${collect_job} \
  --time=12:00:00 --job-name=100ms-fh-cem \
  --export="${export_env}" \
  scripts/mehta.sbatch field-cem \
  --data "${out_archive}/joint.npz" \
  "${ensemble[@]}" \
  -o "${cem_root}")

confirm_job=$(sbatch --parsable --dependency=afterok:${cem_job} \
  --job-name=100ms-fh-cmp \
  --export="${export_env},WORKFLOW_ROOT=${cem_root},ESTABLISHED_ARCHIVE=${include_archive},CONFIRM_START_SEED=${confirm_start}" \
  scripts/confirm_100ms_free_height.sbatch)

qd_seed_job=$(sbatch --parsable --dependency=afterok:${confirm_job} \
  --job-name=100ms-fh-qds \
  --export="${export_env},QD_ROOT=${qd_root},CEM_ARCHIVE=${cem_root}/joint.npz" \
  scripts/seed_qd_archive.sbatch)

discovery_job=$(sbatch --parsable --dependency=afterok:${qd_seed_job} \
  --time=12:00:00 --job-name=100ms-fh-disc \
  --export="${export_env}" \
  scripts/mehta.sbatch field-cem \
  --data "${qd_root}/base_2000.npz" \
  --init "${cem_root}/round_6.pt" \
  --ranker-weights "${cem_root}/mean_round_6" \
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
  -o "${qd_root}/discovery")

handoff_job=$(sbatch --parsable --dependency=afterok:${discovery_job} --job-name=100ms-fh-hand \
  --export="${export_env},WORKFLOW_ROOT=${qd_root},HANDOFF_START_SEED=${handoff_start},HANDOFF_SEED_COUNT=24" \
  scripts/handoff_quality_diversity.sbatch)

prepare_job=$(sbatch --parsable --dependency=afterok:${handoff_job} --job-name=100ms-fh-prep \
  --export="${export_env},WORKFLOW_ROOT=${qd_root}" \
  scripts/prepare_quality_diversity.sbatch)

refinement_jobs=()
for region_index in 0 1 2; do
  refinement_seed=$((90 + region_index))
  refinement_job=$(sbatch --parsable --dependency=afterok:${prepare_job} \
    --time=12:00:00 --job-name=100ms-fh-r${region_index} \
    --export="${export_env},ION_NPE_REQUIRED_FILE=${qd_root}/branches/branch_${region_index}.npz" \
    scripts/mehta.sbatch field-cem \
    --data "${qd_root}/branches/branch_${region_index}.npz" \
    --init "${qd_root}/discovery/round_6.pt" \
    --ranker-weights "${qd_root}/discovery/mean_round_6" \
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
    -o "${qd_root}/refine_${region_index}")
  refinement_jobs+=("${refinement_job}")
done

refinement_dependency=$(IFS=:; echo "${refinement_jobs[*]}")
qd_confirm_job=$(sbatch --parsable --dependency=afterok:${refinement_dependency} --job-name=100ms-fh-qcmp \
  --export="${export_env},WORKFLOW_ROOT=${qd_root},FINAL_START_SEED=${final_start},ESTABLISHED_ARCHIVE=${include_archive}" \
  scripts/confirm_100ms_qd_free_height.sbatch)

echo "code ${CODE}"
echo "python ${PYTHON}"
echo "physics ${physics[*]}  (no --fix-height)"
echo "source ${source_archive}"
echo "include ${include_archive}"
echo "collection ${out_archive}  job ${collect_job}"
echo "cem ${cem_root}  job ${cem_job}"
echo "cem confirmation ${confirm_job}  seeds ${confirm_start}-$((confirm_start + 63))"
echo "qd ${qd_root}  seed ${qd_seed_job}  discovery ${discovery_job}"
echo "handoff ${handoff_job}"
echo "prepare ${prepare_job}"
echo "refinements ${refinement_dependency}"
echo "qd confirmation ${qd_confirm_job}  seeds ${final_start}-$((final_start + 63))"
echo "fresh panels discovery ${discovery_audit_start}-$((discovery_audit_start + 71)), handoff ${handoff_start}-$((handoff_start + 23)), refinement ${refinement_audit_start}-$((refinement_audit_start + 47))"
