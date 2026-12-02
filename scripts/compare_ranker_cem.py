"""Summarize matched joint-transformer vs mean-ensemble field-cem runs."""

import argparse
import json
from pathlib import Path

import numpy as np


def _best(path):
    with np.load(path, allow_pickle=True) as archive:
        totals = np.asarray(archive["totals"], dtype=float)
        origin = np.asarray(archive["origin"])
        complete = (
            np.asarray(archive["complete"], dtype=bool)
            if "complete" in archive.files
            else np.ones(len(totals), dtype=bool)
        )
        eligible = (
            np.asarray(archive["incumbent_eligible"], dtype=bool)
            if "incumbent_eligible" in archive.files
            else np.ones(len(totals), dtype=bool)
        )
        usable = np.isfinite(totals) & complete & eligible
        if not usable.any():
            raise ValueError("no finite complete incumbent in {}".format(path))
        index = int(np.argmin(np.where(usable, totals, np.inf)))
        acquired = np.array(
            [str(item).startswith(("cem", "elite", "local", "best")) for item in origin],
            dtype=bool,
        )
        return {
            "archive": str(path),
            "n_rows": int(len(totals)),
            "n_new": int(np.sum(~np.isin(origin, ["include", "resim", "train"]))),
            "best_index": index,
            "best_total": float(totals[index]),
            "best_origin": str(origin[index]),
            "n_acquired_finite": int(np.sum(usable & acquired)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/100ms_diabatic_ranker_compare"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {
        "established": _best(args.root / "base.npz"),
        "joint": _best(args.root / "joint" / "joint.npz"),
        "mean": _best(args.root / "mean" / "joint.npz"),
    }
    confirm = args.root / "confirmation" / "summary.json"
    if confirm.exists():
        report["confirmation"] = json.loads(confirm.read_text())
        by_label = {item["label"]: item for item in report["confirmation"]}
        if "joint" in by_label and "mean" in by_label:
            delta = float(by_label["mean"]["mean"]) - float(by_label["joint"]["mean"])
            report["mean_minus_joint_fresh"] = delta
            report["winner"] = "mean" if delta < 0 else "joint" if delta > 0 else "tie"
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
