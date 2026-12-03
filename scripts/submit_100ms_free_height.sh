#!/bin/bash
# Collect 100 m/s diabatic labels with free path height (±1 um), then mean-
# ensemble CEM without --fix-height. Existing 476482 geometries are kept and
# reused; only the seven height controls are redrawn.
set -euo pipefail

cd /share/mehta/zx296/jc_transport_opt
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

out_archive="${OUT_ARCHIVE:-results/100ms_diabatic_base_height_1um}"
workflow_root="${WORKFLOW_ROOT:-results/100ms_diabatic_height_1um}"
source_archive="${SOURCE_ARCHIVE:-results/100ms_diabatic_ensemble_waveforms/asymmetric/joint.npz}"
init_weights="${INIT_WEIGHTS:-results/100ms_diabatic_ensemble_waveforms/asymmetric/round_6.pt}"
ranker_weights="${RANKER_WEIGHTS:-results/100ms_diabatic_ensemble_waveforms/asymmetric/mean_round_6}"
confirm_start="${CONFIRM_START_SEED:-3100}"
n_height="${N_HEIGHT:-2000}"

if [[ -e "${out_archive}/joint.npz" ]]; then
  echo "refusing to overwrite ${out_archive}/joint.npz" >&2
  exit 2
fi
if [[ -e "${workflow_root}/cem" ]]; then
  echo "refusing to overwrite ${workflow_root}/cem" >&2
  exit 2
fi

mkdir -p "${out_archive}" "${workflow_root}"

physics=(--speed 100 --noise 10 --heating end --diabatic --height-cap-um 1)

collect_job=$(sbatch --parsable --time=8:00:00 --job-name=100ms-h1um-col \
  scripts/mehta.sbatch collect-height \
  --source "${source_archive}" \
  --include "${source_archive}" \
  -n "${n_height}" \
  --seed 300 \
  "${physics[@]}" \
  -o "${out_archive}")

ensemble=(
  --init "${init_weights}"
  --ranker-weights "${ranker_weights}"
  --ranker mean --mean-ensemble 5
  --cold-rank-weight 1 --reference-weight 1
  --cold-quantile 0.3 --reliability-power 1
  --acquisition nn
  --seed 80 --iterations 6 --screen 2000 --simulate 160
  --correlated-local --local-scale 0.4
  "${physics[@]}"
)

cem_job=$(sbatch --parsable --dependency=afterok:${collect_job} \
  --time=12:00:00 --job-name=100ms-h1um-cem \
  scripts/mehta.sbatch field-cem \
  --data "${out_archive}/joint.npz" \
  "${ensemble[@]}" \
  -o "${workflow_root}/cem")

confirm_job=$(sbatch --parsable --dependency=afterok:${cem_job} \
  --job-name=100ms-h1um-cmp \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}",SOURCE_ARCHIVE="${source_archive}",CONFIRM_START_SEED="${confirm_start}" \
  scripts/confirm_100ms_free_height.sbatch)

echo "output archive ${out_archive}"
echo "cem ${workflow_root}/cem"
echo "collection ${collect_job}"
echo "cem ${cem_job}"
echo "confirmation ${confirm_job}"
echo "fresh seeds ${confirm_start}-$((confirm_start + 63))"
echo "physics ${physics[*]}"
echo "n_height ${n_height}"
