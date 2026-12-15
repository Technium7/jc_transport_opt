"""Compare original and corrected 50 m/s refinement archives.

The corrected tree is read-only input. Confirmation intervals use 20,000 paired
resamples of the stored per-seed totals. Prediction rows use the once-corrected
score saved with each attempt; pass --rescore to also recover the raw ensemble
score and the incumbent-rescaled score from the archived mean ensemble.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CONFIGS = ("symmetric", "top3", "freemid")
ORIGINAL = {
    "symmetric": "results/50ms_fixed_height_10ns_symmetric",
    "top3": "results/50ms_fixed_height_10ns_top3",
    "freemid": "results/50ms_fixed_height_10ns_freemid",
    "one": "results/50ms_fixed_height_10ns",
}


def _totals(quanta):
    return np.asarray(quanta, dtype=float).sum(axis=-1)


def _bootstrap_difference(left, right, draws=20000, seed=0):
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    rng = np.random.default_rng(seed)
    choice = rng.integers(len(delta), size=(int(draws), len(delta)))
    samples = delta[choice].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(delta.mean()), float(low), float(high), int(np.sum(delta < 0)), int(np.sum(delta > 0))


def confirmation_rows(path):
    summary_path = Path(path) / "confirmation" / "summary.json"
    npz_path = Path(path) / "confirmation" / "confirmation.npz"
    if not summary_path.exists():
        return []
    summary = json.loads(summary_path.read_text())
    with np.load(npz_path) as archive:
        totals = _totals(archive["quanta"])
        labels = [str(item) for item in archive["labels"]]
    winner = int(np.argmin(totals.mean(axis=1)))
    rows = []
    for index, item in enumerate(summary):
        mean_delta, low, high, wins, losses = _bootstrap_difference(totals[index], totals[winner])
        rows.append({
            "label": labels[index],
            "archive": item["archive"],
            "index": int(item["index"]),
            "mean": float(totals[index].mean()),
            "q90": float(np.quantile(totals[index], 0.9)),
            "paired_mean_vs_winner": mean_delta,
            "bootstrap_low": low,
            "bootstrap_high": high,
            "wins_vs_winner": wins,
            "losses_vs_winner": losses,
            "ties_vs_winner": int(len(totals[index]) - wins - losses),
            "is_winner": bool(index == winner),
        })
    return rows


def _suffix(cloud):
    return str(cloud).rsplit("-", 1)[-1]


def attempt_frame(refine):
    path = Path(refine) / "attempts.csv"
    with path.open() as handle:
        return list(csv.DictReader(handle))


def count_rows(refine):
    rows = attempt_frame(refine)
    counts = {"x": 0, "u": 0, "r": 0, "other": 0}
    depths = {}
    full = 0
    first = 0
    for row in rows:
        if row.get("ok") != "True":
            continue
        first += 1
        suffix = _suffix(row["cloud"])
        counts[suffix if suffix in counts else "other"] += 1
        depth = str(row["seeds"])
        depths[depth] = depths.get(depth, 0) + 1
        if row["complete"] == "True" and depth == "20":
            full += 1
    audits = []
    for path in sorted(Path(refine).glob("audit_round_*.json")):
        payload = json.loads(path.read_text())
        for group in payload.get("groups", []):
            audits.append(group.get("status", "missing"))
    accepted = sum(status == "accepted" for status in audits)
    return {
        "attempts": first,
        "exploit": counts["x"],
        "explore": counts["u"],
        "control": counts["r"],
        "full_panel": full,
        "depths": depths,
        "audit_groups": len(audits),
        "accepted": accepted,
        "audit_status": {status: audits.count(status) for status in sorted(set(audits))},
    }


def search_progress(refine):
    refine = Path(refine)
    progress = []
    for path in sorted(refine.glob("enrichment_*.json")):
        payload = json.loads(path.read_text())
        progress.append({
            "round": int(payload["round"]),
            "incoming_incumbent": float(payload["incumbent_total"]),
        })
    with np.load(refine / "joint.npz") as archive:
        totals = np.asarray(archive["totals"], dtype=float)
        eligible = np.ones(len(totals), dtype=bool)
        if "incumbent_eligible" in archive.files:
            eligible &= np.asarray(archive["incumbent_eligible"], dtype=bool)
        if "complete" in archive.files:
            eligible &= np.asarray(archive["complete"], dtype=bool)
        finite = eligible & np.isfinite(totals)
        index = int(np.argmin(np.where(finite, totals, np.inf)))
        progress.append({
            "round": "final",
            "index": index,
            "mean": float(totals[index]),
            "origin": str(np.asarray(archive["origin"])[index]) if "origin" in archive.files else "",
        })
    return progress


def prediction_rows(refine, rescore=False):
    refine = Path(refine)
    frame = []
    for round_number in range(1, 5):
        attempts = refine / "attempts_{}.npz".format(round_number)
        if not attempts.exists():
            continue
        with np.load(attempts) as archive:
            predicted = np.asarray(archive["predicted_mean"], dtype=float)
            actual = np.asarray(archive["totals"], dtype=float)
            seeds = np.asarray(archive["seed_counts"], dtype=int)
            complete = np.asarray(archive["complete"], dtype=bool)
            ok = np.asarray(archive["ok"], dtype=bool)
            origin = np.asarray(archive["origin"]).astype(str)
        for index in np.flatnonzero(ok & np.isfinite(predicted) & np.isfinite(actual) & (actual > 0)):
            frame.append({
                "round": round_number,
                "origin": origin[index],
                "seeds": int(seeds[index]),
                "complete": bool(complete[index]),
                "predicted": float(predicted[index]),
                "actual": float(actual[index]),
                "ratio": float(predicted[index] / actual[index]),
            })
    if not rescore:
        return frame
    from ion_npe.design import DesignSpace
    from ion_npe.surrogate.acquisition import _local_delta_posterior
    from ion_npe.surrogate.model import MeanEnsemblePredictor
    from ion_npe.surrogate.search import _at_fixed_height, _bounds, _height_columns

    space = DesignSpace(height_cap_m=1.5e-5)
    lower, upper = _bounds(space, free_mid_time=frame and False)
    # Width decides the free-mid bound. A 25-column archive uses the extra coordinate.
    rescored = []
    for round_number in range(1, 5):
        attempts_path = refine / "attempts_{}.npz".format(round_number)
        train_path = refine / "round_{}_train.npz".format(round_number - 1)
        model_path = refine / "mean_round_{}".format(round_number - 1)
        if not (attempts_path.exists() and train_path.exists() and model_path.exists()):
            continue
        with np.load(train_path) as train:
            rows = np.asarray(train["rows"], dtype=float)
            totals = np.asarray(train["totals"], dtype=float)
            complete = np.isfinite(train["quanta"]).all(axis=(1, 2))
        free_mid = rows.shape[1] == space.dim + 8 + 1
        lower, upper = _bounds(space, free_mid_time=free_mid)
        height = _height_columns(space)
        eligible = complete & _at_fixed_height(rows, height) & np.isfinite(totals)
        incumbent = int(np.argmin(np.where(eligible, totals, np.inf)))
        ensemble = MeanEnsemblePredictor.load(model_path)
        with np.load(attempts_path) as archive:
            pool = np.asarray(archive["rows"], dtype=float)
            predicted = np.asarray(archive["predicted_mean"], dtype=float)
            actual = np.asarray(archive["totals"], dtype=float)
            seeds = np.asarray(archive["seed_counts"], dtype=int)
            done = np.asarray(archive["complete"], dtype=bool)
            ok = np.asarray(archive["ok"], dtype=bool)
            origin = np.asarray(archive["origin"]).astype(str)
        raw = np.asarray(ensemble.expected_total(pool, 10.0), dtype=float)
        uncertainty = np.asarray(ensemble.epistemic_total_std(pool, 10.0), dtype=float)
        corrected, _uncertainty = _local_delta_posterior(
            ensemble, pool, rows, np.where(complete, totals, np.nan), lower, upper, 10.0,
            fallback_scores=raw, fallback_uncertainty=uncertainty,
            reference_design=rows[incumbent], reference_total=float(totals[incumbent]),
        )
        reference_score = float(np.asarray(
            ensemble.expected_total(rows[incumbent].reshape(1, -1), 10.0)
        ).reshape(-1)[0])
        rescaled = raw * float(totals[incumbent]) / reference_score
        for index in np.flatnonzero(ok & np.isfinite(actual) & (actual > 0)):
            rescored.append({
                "round": round_number,
                "origin": origin[index],
                "seeds": int(seeds[index]),
                "complete": bool(done[index]),
                "raw_ensemble": float(raw[index]),
                "incumbent_rescaled": float(rescaled[index]),
                "once_corrected": float(corrected[index]),
                "stored_predicted": float(predicted[index]),
                "actual": float(actual[index]),
            })
    return rescored


def _spearman(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if len(left) < 2:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(left)), np.argsort(np.argsort(right)))[0, 1])


def prediction_summary(rows, predicted_key="predicted", actual_key="actual"):
    if not rows:
        return {}
    predicted = np.array([row[predicted_key] for row in rows], dtype=float)
    actual = np.array([row[actual_key] for row in rows], dtype=float)
    ratio = predicted / actual
    order = np.argsort(predicted)
    best = int(np.argmin(actual))
    return {
        "rows": int(len(rows)),
        "mae": float(np.mean(np.abs(predicted - actual))),
        "spearman": _spearman(predicted, actual),
        "rank_of_best": int(np.flatnonzero(order == best)[0]) + 1,
        "median_ratio": float(np.median(ratio)),
    }


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(root, label, rescore=False):
    root = Path(root)
    payload = {"label": label, "root": str(root)}
    payload["confirmation"] = confirmation_rows(root)
    branches = []
    for index in range(3):
        refine = root / "refine_{}".format(index)
        if not refine.exists():
            continue
        branches.append({
            "branch": index,
            "counts": count_rows(refine),
            "progress": search_progress(refine),
        })
        if rescore and label == "symmetric":
            branches[-1]["predictions"] = prediction_rows(refine, rescore=True)
    payload["branches"] = branches
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    corrected = {}
    original = {}
    for name in CONFIGS:
        corrected[name] = collect(args.corrected / name, name, rescore=args.rescore)
        original[name] = collect(args.repo / ORIGINAL[name], name, rescore=args.rescore)
    original["one"] = collect(args.repo / ORIGINAL["one"], "one", rescore=False)
    (args.out / "corrected.json").write_text(json.dumps(corrected, indent=2) + "\n")
    (args.out / "original.json").write_text(json.dumps(original, indent=2) + "\n")
    for name in CONFIGS:
        write_csv(
            args.out / "confirmation_{}.csv".format(name),
            [
                dict(item, version=version)
                for version, payload in (("original", original[name]), ("corrected", corrected[name]))
                for item in payload["confirmation"]
            ],
        )
    print("wrote {}".format(args.out))


if __name__ == "__main__":
    main()
