"""Rank discovery regions on one shared fresh seed panel.

By default a region qualifies only when it has a complete, finite, and
audit-eligible row. ``--no-eligibility-gate`` ranks every region by its best
complete finite row instead. The fresh-seed panel is unchanged either way.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ion_npe.constants import TRANSPORT_SPEED_M_S, VOLTAGE_UPDATE_S
from ion_npe.farm import evaluate_row
from ion_npe.simulate import simulation_settings


def _region(tag):
    tag = str(tag)
    if tag.startswith("basin"):
        return tag.split("-", 1)[0]
    if tag.startswith("global-"):
        return "global"
    if tag.startswith("bridge"):
        return "bridge"
    return None


def _simulate_block(task):
    design, row, settings, seeds = task
    result = evaluate_row("joint", row, dict(settings, seeds=seeds))
    if not result["ok"]:
        raise RuntimeError("region {}, seeds {}: {}".format(design, seeds, result["message"]))
    return design, seeds, result["quanta"]


def rank_regions(archive_path, out, start_seed=1400, count=24, workers=1, require_eligible=True):
    archive_path = Path(archive_path)
    out = Path(out)
    if int(count) < 2 or int(start_seed) < 0 or int(workers) < 1:
        raise ValueError("handoff ranking needs at least two seeds and one worker")
    seeds = np.arange(int(start_seed), int(start_seed) + int(count), dtype=int)
    with np.load(archive_path, allow_pickle=True) as archive:
        if np.intersect1d(seeds, archive["seeds"]).size:
            raise ValueError("handoff seeds overlap the search panel")
        rows = np.asarray(archive["rows"], dtype=float)
        totals = np.asarray(archive["totals"], dtype=float)
        origin = np.asarray(archive["origin"]).astype(str)
        complete = (
            np.asarray(archive["complete"], dtype=bool)
            if "complete" in archive.files else np.isfinite(archive["quanta"]).all(axis=(1, 2))
        )
        eligible = (
            np.asarray(archive["incumbent_eligible"], dtype=bool)
            if "incumbent_eligible" in archive.files else complete.copy()
        )
        fields = float(archive["noise_std_Vm"])
        heating = archive["heating"].item() if "heating" in archive.files else "end"
        speed = float(archive["speed_m_s"]) if "speed_m_s" in archive.files else TRANSPORT_SPEED_M_S
        update = (
            float(archive["voltage_update_s"])
            if "voltage_update_s" in archive.files else VOLTAGE_UPDATE_S
        )
        diabatic = bool(archive["diabatic"]) if "diabatic" in archive.files else False
    labels = np.asarray([_region(item) for item in origin], dtype=object)
    states = []
    for name in sorted({item for item in labels if item is not None}):
        mask = (labels == name) & complete & np.isfinite(totals)
        if require_eligible:
            mask = mask & eligible
        members = np.flatnonzero(mask)
        if len(members):
            index = int(members[np.argmin(totals[members])])
            states.append((str(name), index, rows[index], float(totals[index])))
    if not states:
        if require_eligible:
            raise ValueError("no audit-accepted discovery regions are available")
        raise ValueError("no complete discovery regions are available")
    settings = simulation_settings(dict(
        noise_std_Vm=fields, speed_m_s=speed, voltage_update_s=update, heating=heating,
        diabatic=diabatic,
    ))
    workers = min(int(workers), len(states) * len(seeds))
    n_blocks = min(len(seeds), max(1, int(np.ceil(workers / len(states)))))
    blocks = [block.tolist() for block in np.array_split(seeds, n_blocks)]
    tasks = [
        (design_index, state[2], settings, block)
        for design_index, state in enumerate(states) for block in blocks
    ]
    quanta = np.empty((len(states), len(seeds), 3), dtype=float)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for design_index, block, values in pool.map(_simulate_block, tasks):
            slots = np.searchsorted(seeds, np.asarray(block, dtype=int))
            quanta[design_index, slots] = values
    per_seed = quanta.sum(axis=-1)
    summary = [
        {
            "region": state[0], "index": int(state[1]),
            "search_mean": float(state[3]),
            "handoff_mean": float(per_seed[i].mean()),
            "handoff_q90": float(np.quantile(per_seed[i], 0.9)),
        }
        for i, state in enumerate(states)
    ]
    summary.sort(key=lambda item: item["handoff_mean"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "handoff.npz", seeds=seeds,
        regions=np.asarray([state[0] for state in states], dtype="U32"),
        indices=np.asarray([state[1] for state in states], dtype=int),
        rows=np.stack([state[2] for state in states]), quanta=quanta,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--start-seed", type=int, default=1400)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument(
        "--no-eligibility-gate", action="store_true",
        help="rank each region by its best complete finite row, ignoring incumbent_eligible",
    )
    args = parser.parse_args()
    print(json.dumps(rank_regions(
        args.archive, args.out, args.start_seed, args.count, args.workers,
        require_eligible=not args.no_eligibility_gate,
    ), indent=2))


if __name__ == "__main__":
    main()
