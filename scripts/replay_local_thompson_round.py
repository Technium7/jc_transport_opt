"""Replay the first symmetric refinement selection under both Thompson versions.

Training is replaced by the archived round-0 mean ensemble, and trajectory
updates are not run. The proposal pools and the acquisition RNG are the same
ones ``optimize_at_field`` would use for seed 90. Only exploration is allowed
to differ between the report revision and the corrected posterior.
"""

import copy
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARCHIVE = ROOT / "results/50ms_fixed_height_10ns_symmetric"
BRANCH = ARCHIVE / "branches/branch_0.npz"
RANKER = ARCHIVE / "refine_0/mean_round_0"
ATTEMPTS = ARCHIVE / "refine_0/attempts.csv"
REPORT_REVISION = "19f286e87984058df3359cf63a96047ed724ae36"


def _report_selector():
    source = subprocess.check_output(
        ["git", "show", "{}:ion_npe/surrogate/acquisition.py".format(REPORT_REVISION)],
        cwd=ROOT, text=True,
    )
    source = source.replace(
        "from .predict import rank_candidates",
        "from ion_npe.surrogate.predict import rank_candidates",
    )
    namespace = {"__name__": "acquisition_report_revision"}
    exec(compile(source, "acquisition_{}.py".format(REPORT_REVISION[:7]), "exec"), namespace)
    return namespace["select_hybrid_batch"]


def _rows_by_source(chosen, sources, label):
    mask = np.asarray(sources) == label
    return np.asarray(chosen, dtype=float)[mask]


def main():
    from ion_npe.surrogate.model import MeanEnsemblePredictor
    from ion_npe.surrogate import search as search_mod
    from ion_npe.surrogate.acquisition import select_hybrid_batch as corrected_select

    report_select = _report_selector()
    ensemble = MeanEnsemblePredictor.load(RANKER)
    records = []

    class _DummyPredictor:
        history = {"train": [0.0], "val": [0.0]}
        best_score = 0.0

        def save(self, *_args, **_kwargs):
            return None

    def skip_surrogate(*_args, **_kwargs):
        return _DummyPredictor()

    def saved_ensemble(*_args, **_kwargs):
        ensemble.history = [_DummyPredictor.history]
        ensemble.best_score = 0.0
        return ensemble

    def skip_save(*_args, **_kwargs):
        return None

    def compare_select(*args, **kwargs):
        rng = args[9]
        state = copy.deepcopy(rng.bit_generator.state)
        report = report_select(*args, **kwargs)
        rng.bit_generator.state = state
        corrected = corrected_select(*args, **kwargs)
        pool = np.asarray(args[1], dtype=float)
        report_rows, report_scores, report_sources = report
        corrected_rows, corrected_scores, corrected_sources = corrected
        records.append({
            "pool": pool,
            "report_rows": np.asarray(report_rows, dtype=float),
            "report_scores": np.asarray(report_scores, dtype=float),
            "report_sources": np.asarray(report_sources),
            "corrected_rows": np.asarray(corrected_rows, dtype=float),
            "corrected_scores": np.asarray(corrected_scores, dtype=float),
            "corrected_sources": np.asarray(corrected_sources),
        })
        return corrected

    def stop_before_trajectories(*_args, **_kwargs):
        raise RuntimeError("stop before trajectory updates")

    search_mod.train_surrogate = skip_surrogate
    search_mod.train_mean_ensemble = saved_ensemble
    search_mod.save_training = skip_save
    search_mod.select_hybrid_batch = compare_select
    search_mod._simulate_attempts = stop_before_trajectories
    ensemble.save = skip_save

    out = Path(tempfile.mkdtemp(prefix="thompson-replay-"))
    try:
        search_mod.optimize_at_field(
            out,
            BRANCH,
            sigma=10.0,
            init_weights=ARCHIVE / "discovery/round_6.pt",
            ranker_weights=RANKER,
            iterations=1,
            n_screen=2000,
            n_simulate=152,
            epochs=1,
            patience=1,
            seed=90,
            simulate_kwargs={
                "speed_m_s": 50.0,
                "voltage_update_s": 1e-8,
                "heating": "end",
                "diabatic": True,
                "seeds": list(range(20)),
            },
            acquisition="hybrid",
            ranker="mean",
            mean_ensemble=5,
            exploit=112,
            explore=24,
            control=16,
            cold_rank_weight=1.0,
            reference_weight=1.0,
            cold_quantile=0.3,
            reliability_power=1.0,
            local_scales=(0.05, 0.1, 0.2, 0.4),
            local_fraction=0.75,
            race_seed_stages=(4, 8, 20),
            race_promotions=(24, 8),
            local_delta_gp=True,
            local_thompson=True,
            adaptive_trust=True,
            trust_expand=1.10,
            trust_shrink=0.50,
            trust_min_scale=0.005,
            trust_max_scale=0.40,
            adaptive_local_cem=True,
            local_cem_centers=4,
            local_cem_elite=32,
            local_cem_radius=6.0,
            local_cem_shrinkage=0.25,
            audit_seed_count=12,
            audit_start_seed=9300,
            audit_z=1.0,
            audit_margin=0.0,
            audit_candidates_per_group=2,
            fix_height=True,
            height_cap_m=1.5e-5,
            symmetric_waveform=True,
        )
    except RuntimeError as exc:
        if "stop before trajectory updates" not in str(exc):
            raise
    if not records:
        raise SystemExit("selection did not run")

    mismatches = []
    for index, item in enumerate(records):
        for label in ("control", "exploit"):
            report_rows = _rows_by_source(item["report_rows"], item["report_sources"], label)
            corrected_rows = _rows_by_source(item["corrected_rows"], item["corrected_sources"], label)
            report_scores = item["report_scores"][item["report_sources"] == label]
            corrected_scores = item["corrected_scores"][item["corrected_sources"] == label]
            if report_rows.shape != corrected_rows.shape or not np.allclose(report_rows, corrected_rows):
                mismatches.append("{} cloud {} rows differ".format(label, index))
            elif not np.allclose(report_scores, corrected_scores):
                mismatches.append("{} cloud {} scores differ".format(label, index))
        report_explore = _rows_by_source(item["report_rows"], item["report_sources"], "explore")
        corrected_explore = _rows_by_source(item["corrected_rows"], item["corrected_sources"], "explore")
        explore_same = (
            report_explore.shape == corrected_explore.shape
            and np.allclose(report_explore, corrected_explore)
        )
        print(
            "cloud {} pool {} control {} exploit {} explore {}".format(
                index, len(item["pool"]),
                int(np.sum(item["corrected_sources"] == "control")),
                int(np.sum(item["corrected_sources"] == "exploit")),
                "same" if explore_same else "differs",
            )
        )
    historical = []
    with ATTEMPTS.open() as handle:
        for row in csv.DictReader(handle):
            if row["round"] == "1" and row["cloud"].endswith("-x"):
                historical.append(float(row["predicted_mean"]))
    replay_exploit = np.concatenate([
        item["corrected_scores"][item["corrected_sources"] == "exploit"] for item in records
    ])
    historical = np.sort(np.asarray(historical, dtype=float))
    replay_sorted = np.sort(replay_exploit)
    history_matches = (
        historical.shape == replay_sorted.shape and np.allclose(historical, replay_sorted)
    )
    print("historical exploit scores match replay: {}".format(history_matches))
    print("clouds {} exploit {} historical {}".format(
        len(records), len(replay_sorted), len(historical),
    ))
    if mismatches:
        print("MISMATCH")
        for line in mismatches:
            print(line)
        return 1
    print("control, exploitation, and their scores match; exploration may differ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
