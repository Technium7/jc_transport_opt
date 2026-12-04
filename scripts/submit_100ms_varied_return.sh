#!/bin/bash
# Collect 100 m/s diabatic labels whose return gates actually vary, then run
# mean-ensemble CEM on that archive. The previous "asymmetric" collection
# only padded 20-D rows by mirroring (return = -outbound[::-1]).
#
# Leaves the in-flight symmetric CEM (473157) running. Confirmation waits
# for that job and for this new collection+CEM.
set -euo pipefail

cd /share/mehta/zx296/jc_transport_opt
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

out_archive="${OUT_ARCHIVE:-results/100ms_diabatic_base_varied_waveform}"
workflow_root="${WORKFLOW_ROOT:-results/100ms_diabatic_ensemble_waveforms}"
source_archive="${SOURCE_ARCHIVE:-results/100ms_diabatic_base_asymmetric/joint.npz}"
sym_job="${SYM_JOB:-473157}"
confirm_start="${CONFIRM_START_SEED:-2100}"

if [[ -e "${out_archive}/joint.npz" ]]; then
  echo "refusing to overwrite ${out_archive}/joint.npz" >&2
  exit 2
fi
if [[ -e "${workflow_root}/asymmetric" ]]; then
  echo "refusing to overwrite ${workflow_root}/asymmetric" >&2
  exit 2
fi

mkdir -p "${out_archive}" "${workflow_root}"

physics=(--speed 100 --noise 10 --heating end --diabatic --fix-height)

collect_job=$(sbatch --parsable --time=8:00:00 --job-name=100ms-var-ret \
  scripts/mehta.sbatch collect-joint \
  --source "${source_archive}" \
  --include "${source_archive}" \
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
  --time=12:00:00 --job-name=100ms-ens-asym \
  scripts/mehta.sbatch field-cem \
  --data "${out_archive}/joint.npz" \
  "${ensemble[@]}" \
  -o "${workflow_root}/asymmetric")

confirm_job=$(sbatch --parsable --dependency=afterok:${sym_job}:${cem_job} \
  --job-name=100ms-ens-cmp \
  --export=ALL,WORKFLOW_ROOT="${workflow_root}",CONFIRM_START_SEED="${confirm_start}" \
  scripts/confirm_100ms_ensemble_waveforms.sbatch)

echo "output archive ${out_archive}"
echo "cem ${workflow_root}/asymmetric"
echo "collection ${collect_job}"
echo "asymmetric cem ${cem_job}"
echo "confirmation ${confirm_job} (after ${sym_job} and ${cem_job})"
echo "fresh seeds ${confirm_start}-$((confirm_start + 63))"
