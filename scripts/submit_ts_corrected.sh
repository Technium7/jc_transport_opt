#!/bin/bash
# Refinement and confirmation only, on the corrected local Thompson posterior.
# Archived discovery checkpoints and branch npz files are read, not rewritten.
# The unsuffixed one-branch run shares top3 branch 0, so it is not submitted again.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "${root}"
rev="$(git rev-parse --short=12 HEAD)"
out_root="${root}/results/ts_corrected_${rev}"
python="${root}/.venv/bin/python"
audit_start=9300
final_start=9400

if [[ ! -x "${python}" ]]; then
  echo "missing ${python}" >&2
  exit 1
fi

declare -A archive_for symmetric_for freemid_for source_for
archive_for[symmetric]="${root}/results/50ms_fixed_height_10ns_symmetric"
archive_for[top3]="${root}/results/50ms_fixed_height_10ns_top3"
archive_for[freemid]="${root}/results/50ms_fixed_height_10ns_freemid"
symmetric_for[symmetric]=1
symmetric_for[top3]=0
symmetric_for[freemid]=0
freemid_for[symmetric]=0
freemid_for[top3]=0
freemid_for[freemid]=1
source_for[symmetric]="2480 2867 2282"
source_for[top3]="2207 2559 2855"
source_for[freemid]="2767 2940 2259"

mkdir -p "${out_root}"
printf 'revision %s\nroot %s\n' "${rev}" "${out_root}" | tee "${out_root}/launch.txt"

for name in symmetric top3 freemid; do
  archive="${archive_for[${name}]}"
  dest="${out_root}/${name}"
  if compgen -G "${dest}/refine_*/joint.npz" > /dev/null || [[ -d "${dest}/confirmation" ]]; then
    echo "refusing to overwrite ${dest}" >&2
    exit 1
  fi
  for index in 0 1 2; do
    branch="${archive}/branches/branch_${index}.npz"
    if [[ ! -f "${branch}" ]]; then
      echo "missing ${branch}" >&2
      exit 1
    fi
  done
  if [[ ! -f "${archive}/discovery/round_6.pt" || ! -f "${archive}/discovery/mean_round_6/ensemble.pt" ]]; then
    echo "missing discovery checkpoint under ${archive}" >&2
    exit 1
  fi
  members="$(find "${archive}/discovery/mean_round_6" -name 'member_*.pt' | wc -l)"
  if [[ "${members}" -ne 5 ]]; then
    echo "expected five mean members in ${archive}, found ${members}" >&2
    exit 1
  fi
  "${python}" - "${archive}/branches/manifest.json" ${source_for[${name}]} << 'PY'
import json, sys
manifest = json.loads(open(sys.argv[1]).read())
expected = [int(item) for item in sys.argv[2:]]
found = [int(item["source_index"]) for item in manifest]
if found != expected:
    raise SystemExit("source rows {} != {}".format(found, expected))
PY
  mkdir -p "${dest}"
  physics=(--speed 50 --voltage-ns 10 --noise 10 --heating end --diabatic --fix-height)
  if [[ "${freemid_for[${name}]}" == 1 ]]; then
    physics+=(--free-mid-time)
  fi
  if [[ "${symmetric_for[${name}]}" == 1 ]]; then
    physics+=(--symmetric-waveform)
  fi
  jobs=()
  for index in 0 1 2; do
    job="$(sbatch --parsable --time=2:00:00 --job-name="tsc-${name}-r${index}" \
      --export=ALL,ION_NPE_ROOT="${root}" \
      scripts/mehta.sbatch field-cem \
      --data "${archive}/branches/branch_${index}.npz" \
      --init "${archive}/discovery/round_6.pt" \
      --ranker-weights "${archive}/discovery/mean_round_6" \
      --seed "$((90 + index))" --iterations 4 --screen 2000 --simulate 152 \
      --acquisition hybrid --ranker mean --mean-ensemble 5 \
      --exploit 112 --explore 24 --control 16 \
      --cold-rank-weight 1 --reference-weight 1 \
      --cold-quantile 0.3 --reliability-power 1 \
      --race-seed-stages 4 8 20 --race-promotions 24 8 \
      --audit-seed-count 12 --audit-start-seed "${audit_start}" --audit-z 1.0 --audit-margin 0 \
      --audit-candidates-per-group 2 \
      --correlated-local --local-scales 0.05 0.1 0.2 0.4 --local-fraction 0.75 \
      --adaptive-local-cem --local-cem-centers 4 --local-cem-elite 32 \
      --local-cem-radius 6.0 --local-cem-shrinkage 0.25 \
      --adaptive-trust --trust-expand 1.10 --trust-shrink 0.50 \
      --trust-min-scale 0.005 --trust-max-scale 0.40 \
      --local-delta-gp --local-thompson \
      "${physics[@]}" \
      -o "${dest}/refine_${index}")"
    jobs+=("${job}")
    echo "${name} refine_${index} ${job}" | tee -a "${out_root}/launch.txt"
  done
  dependency="$(IFS=:; echo "${jobs[*]}")"
  confirm="$(sbatch --parsable --dependency="afterok:${dependency}" \
    --job-name="tsc-${name}-conf" \
    --export=ALL,ION_NPE_ROOT="${root}",WORKFLOW_ROOT="${dest}",FINAL_START_SEED="${final_start}",VOLTAGE_NS=10 \
    scripts/confirm_50ms_fixed_height.sbatch)"
  echo "${name} confirm ${confirm} after ${dependency}" | tee -a "${out_root}/launch.txt"
done

echo "one-branch row reuses ${out_root}/top3/refine_0; no separate job" | tee -a "${out_root}/launch.txt"
