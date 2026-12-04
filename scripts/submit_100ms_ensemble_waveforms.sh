#!/bin/bash
# 100 m/s diabatic CEM with the mean-ensemble ranker as the default scorer.
# Symmetric 20-D labels are padded to 24-D (return gates start mirrored, then
# become free). Asymmetric labels are already 24-D. Sequential on mehta.
set -euo pipefail

cd /share/mehta/zx296/jc_transport_opt
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

workflow_root="${WORKFLOW_ROOT:-results/100ms_diabatic_ensemble_waveforms}"
sym_archive="${SYM_ARCHIVE:-results/100ms_diabatic_base_symmetric/joint.npz}"
asym_archive="${ASYM_ARCHIVE:-results/100ms_diabatic_base_asymmetric/joint.npz}"
confirm_start="${CONFIRM_START_SEED:-2100}"

if [[ -e "${workflow_root}/symmetric" || -e "${workflow_root}/asymmetric" ]]; then
  echo "refusing to overwrite an existing run at ${workflow_root}" >&2
  exit 2
fi

mkdir -p "${workflow_root}"
cp -f "${sym_archive}" "${workflow_root}/base_symmetric.npz"
cp -f "${asym_archive}" "${workflow_root}/base_asymmetric.npz"

physics=(--speed 100 --noise 10 --heating end --diabatic --fix-height)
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

sym_job=$(sbatch --parsable --time=12:00:00 --job-name=100ms-ens-sym \
  scripts/mehta.sbatch field-cem \
  --data "${workflow_root}/base_symmetric.npz" \
  "${ensemble[@]}" \
  -o "${workflow_root}/symmetric")

asym_job=$(sbatch --parsable --dependency=afterok:${sym_job} \
  --time=12:00:00 --job-name=100ms-ens-asym \
  scripts/mehta.sbatch field-cem \
  --data "${workflow_root}/base_asymmetric.npz" \
  "${ensemble[@]}" \
  -o "${workflow_root}/asymmetric")

confirm_job=$(sbatch --parsable --dependency=afterok:${asym_job} \
  --job-name=100ms-ens-cmp \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}",CONFIRM_START_SEED="${confirm_start}" \
  scripts/confirm_100ms_ensemble_waveforms.sbatch)

echo "output ${workflow_root}"
echo "symmetric ${sym_job}"
echo "asymmetric ${asym_job}"
echo "confirmation ${confirm_job}"
echo "fresh seeds ${confirm_start}-$((confirm_start + 63))"
