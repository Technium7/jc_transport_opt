#!/bin/bash
# Matched 100 m/s diabatic CEM: joint transformer vs a separately trained
# mean-ensemble ranker. Same data, physics, seed, budget, and NN acquisition.
# Ranking is the only intended difference.
set -euo pipefail

cd /share/mehta/zx296/jc_transport_opt
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

workflow_root="${WORKFLOW_ROOT:-results/100ms_diabatic_ranker_compare}"
source_archive="${SOURCE_ARCHIVE:-results/100ms_diabatic_base_symmetric/joint.npz}"
confirm_start="${CONFIRM_START_SEED:-2000}"

if [[ -e "${workflow_root}/base.npz" \
   || -e "${workflow_root}/joint" \
   || -e "${workflow_root}/mean" \
   || -e "${workflow_root}/confirmation" ]]; then
  echo "refusing to overwrite an existing comparison at ${workflow_root}" >&2
  exit 2
fi

mkdir -p "${workflow_root}"
cp -f "${source_archive}" "${workflow_root}/base.npz"

physics=(--speed 100 --noise 10 --heating end --diabatic --fix-height)
shared=(
  --data "${workflow_root}/base.npz"
  --init none
  --ranker-weights none
  --seed 80 --iterations 6 --screen 2000 --simulate 160
  --acquisition nn
  --correlated-local --local-scale 0.4
  "${physics[@]}"
)

joint_job=$(sbatch --parsable --time=12:00:00 --job-name=100ms-joint-cem \
  scripts/mehta.sbatch field-cem \
  "${shared[@]}" \
  --ranker joint \
  -o "${workflow_root}/joint")

mean_job=$(sbatch --parsable --dependency=afterok:${joint_job} \
  --time=12:00:00 --job-name=100ms-mean-cem \
  scripts/mehta.sbatch field-cem \
  "${shared[@]}" \
  --ranker mean --mean-ensemble 5 \
  --cold-rank-weight 1 --reference-weight 1 \
  --cold-quantile 0.3 --reliability-power 1 \
  -o "${workflow_root}/mean")

confirm_job=$(sbatch --parsable --dependency=afterok:${mean_job} \
  --job-name=100ms-ranker-cmp \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}",CONFIRM_START_SEED="${confirm_start}" \
  scripts/confirm_100ms_ranker_compare.sbatch)

echo "output ${workflow_root}"
echo "source ${source_archive}"
echo "physics ${physics[*]}"
echo "joint ${joint_job}"
echo "mean ${mean_job}"
echo "confirmation ${confirm_job}"
echo "fresh seeds ${confirm_start}-$((confirm_start + 63))"
