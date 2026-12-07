"""Evaluate stored joint designs on shared fresh seeds in a Slurm CPU allocation."""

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


def simulate_block(task):
    design, row, settings, seeds = task
    result = evaluate_row("joint", row, dict(settings, seeds=seeds))
    if not result["ok"]:
        raise RuntimeError(f"design {design}, seeds {seeds}: {result['message']}")
    return design, seeds, result["quanta"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", nargs=3, action="append", required=True,
                        metavar=("LABEL", "ARCHIVE", "INDEX_OR_BEST"),
                        help="select a row by index, best overall, or best-new among acquired designs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-seed", type=int, default=20)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--speed", type=float, default=TRANSPORT_SPEED_M_S)
    parser.add_argument("--voltage-ns", type=float, default=VOLTAGE_UPDATE_S * 1e9)
    parser.add_argument("--heating", choices=("off", "end", "velocity"), default="end")
    parser.add_argument("--diabatic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = parser.parse_args()
    if args.count < 2 or args.workers < 1 or args.start_seed < 0:
        parser.error("need at least two fresh seeds, a nonnegative seed and a positive worker count")
    seeds = np.arange(args.start_seed, args.start_seed + args.count)
    states = []
    for label, path, index in args.design:
        with np.load(path) as archive:
            if np.intersect1d(seeds, archive["seeds"]).size:
                parser.error(f"confirmation overlaps the search seeds in {path}")
            if index in ("best", "best-new"):
                totals = archive["totals"]
                if index == "best-new":
                    acquired = np.isin(archive["origin"], ["cem-best", "cem-elite"])
                    totals = np.where(acquired, totals, np.nan)
                if "complete" in archive:
                    totals = np.where(archive["complete"], totals, np.nan)
                if "incumbent_eligible" in archive:
                    totals = np.where(archive["incumbent_eligible"], totals, np.nan)
                if not np.isfinite(totals).any():
                    parser.error(f"no finite {index} design in {path}")
                i = int(np.nanargmin(totals))
            else:
                i = int(index)
            for key, expected in (("heating", args.heating), ("speed_m_s", args.speed),
                                  ("voltage_update_s", args.voltage_ns * 1e-9),
                                  ("diabatic", args.diabatic)):
                if key not in archive:
                    continue
                actual = archive[key].item()
                matches = actual == expected if key in ("heating", "diabatic") else np.isclose(actual, expected, rtol=1e-10, atol=0)
                if not matches:
                    parser.error(f"confirmation {key} differs from search settings in {path}")
            states.append((label, path, i, archive["rows"][i], float(archive["noise_std_Vm"])))
    fields = {state[4] for state in states}
    names = [state[0] for state in states]
    if len(fields) != 1 or len(set(names)) != len(names):
        parser.error("paired designs need one field and distinct labels")
    settings = simulation_settings(dict(noise_std_Vm=fields.pop(),
                                        speed_m_s=args.speed, voltage_update_s=args.voltage_ns * 1e-9,
                                        heating=args.heating, diabatic=args.diabatic))
    rows = np.stack([state[3] for state in states])
    unique_rows, inverse = np.unique(rows, axis=0, return_inverse=True)
    workers = min(args.workers, len(unique_rows) * len(seeds))
    n_blocks = min(len(seeds), max(1, int(np.ceil(workers / len(unique_rows)))))
    blocks = [s.tolist() for s in np.array_split(seeds, n_blocks)]
    tasks = [(i, row, settings, block) for i, row in enumerate(unique_rows) for block in blocks]
    unique_quanta = np.empty((len(unique_rows), len(seeds), 3))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, block, values in pool.map(simulate_block, tasks):
            unique_quanta[i, np.asarray(block) - seeds[0]] = values
    quanta = unique_quanta[inverse.reshape(-1)]
    totals = quanta.sum(axis=-1)
    rng = np.random.default_rng(0)
    draws = rng.integers(len(seeds), size=(10000, len(seeds)))
    summary = []
    for i, state in enumerate(states):
        delta = totals[i] - totals[0]
        summary.append(dict(label=state[0], archive=state[1], index=state[2], mean=float(totals[i].mean()),
                            q90=float(np.quantile(totals[i], .9)), paired_mean_difference=float(delta.mean()),
                            paired_bootstrap_ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "confirmation.npz", rows=rows, labels=names,
             seeds=seeds, quanta=quanta, noise_std_Vm=settings["noise_std_Vm"], speed_m_s=args.speed,
             voltage_update_s=settings["voltage_update_s"], heating=args.heating)
    report = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
