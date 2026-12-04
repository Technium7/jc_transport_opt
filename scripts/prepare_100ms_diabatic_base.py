#!/usr/bin/env python3
"""Resimulate existing joint geometries at 100 m/s with diabatic voltages.

The 7.5 m/s field_by_amp archives store the right design vectors and the
wrong heating. field-cem trains on those labels as-is, so a high-speed
search has to rebuild the cache. Heights are pinned at 50 um.

Already-simulated 100 m/s diabatic rows (--include) are kept and not run
again. Writes a field-cem archive (rows, quanta, totals, noise_std_Vm,
seeds, origin, speed_m_s, diabatic).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ion_npe.farm import get_farm  # noqa: E402
from ion_npe.joint import pin_height_rows, project_joint_row  # noqa: E402
from ion_npe.simulate import simulation_settings, total_heating  # noqa: E402


def _load_rows(path):
    archive = np.load(path, allow_pickle=False)
    rows = np.asarray(archive["rows"], dtype=float)
    origin = np.asarray(archive["origin"]) if "origin" in archive.files else np.array(
        ["source"] * len(rows), dtype="U16"
    )
    totals = np.asarray(archive["totals"], dtype=float) if "totals" in archive.files else None
    quanta = np.asarray(archive["quanta"], dtype=float) if "quanta" in archive.files else None
    return rows, origin, totals, quanta, archive


def _key(row):
    return tuple(np.round(np.asarray(row, dtype=float).reshape(-1), 8).tolist())


def _choose_source(rows, totals, limit, seed, always):
    n = len(rows)
    take = n if limit is None else min(int(limit), n)
    chosen = []
    used = set()
    for index in always:
        if 0 <= int(index) < n and int(index) not in used:
            chosen.append(int(index))
            used.add(int(index))
    remaining = take - len(chosen)
    if remaining <= 0:
        return np.asarray(chosen[:take], dtype=int)
    leftover = [i for i in range(n) if i not in used]
    n_cold = min(max(remaining // 4, 0), len(leftover))
    if totals is not None and n_cold:
        finite = np.array(leftover, dtype=int)
        scores = np.where(np.isfinite(totals[finite]), totals[finite], np.inf)
        order = finite[np.argsort(scores)]
        for index in order[:n_cold]:
            chosen.append(int(index))
            used.add(int(index))
            leftover = [i for i in leftover if i != int(index)]
    leftover = [i for i in leftover if i not in used]
    n_rand = min(take - len(chosen), len(leftover))
    if n_rand:
        rng = np.random.default_rng(seed)
        pick = rng.choice(leftover, size=n_rand, replace=False)
        chosen.extend(int(i) for i in np.sort(pick))
    return np.asarray(chosen, dtype=int)


def _save(path, rows, quanta, totals, origin, kwargs, n_train=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        rows=np.asarray(rows, dtype=float),
        quanta=np.asarray(quanta, dtype=float),
        totals=np.asarray(totals, dtype=float),
        noise_std_Vm=np.float64(kwargs["noise_std_Vm"]),
        seeds=np.asarray(kwargs["seeds"], dtype=int),
        n_train=np.int64(len(rows) if n_train is None else n_train),
        origin=np.asarray(origin, dtype="U16"),
        speed_m_s=np.float64(kwargs["speed_m_s"]),
        diabatic=np.bool_(kwargs["diabatic"]),
        heating=np.asarray(str(kwargs["heating"])),
        fix_height=np.bool_(True),
    )
    np.savez(path, **payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="results/field_by_amp/noise_10/joint.npz",
        help="7.5 m/s (or other) joint archive whose design vectors are reused",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        help="already-simulated 100 m/s diabatic archive to keep (repeatable)",
    )
    parser.add_argument("-o", "--out", default="results/100ms_diabatic_base/joint.npz")
    parser.add_argument("--limit", type=int, default=None, help="max new source rows to resimulate")
    parser.add_argument("--speed", type=float, default=100.0)
    parser.add_argument("--noise", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--always",
        type=int,
        nargs="*",
        default=[530],
        help="source row indices always included before the mixed sample",
    )
    parser.add_argument("--chunk", type=int, default=16, help="farm batch size")
    args = parser.parse_args()

    kwargs = simulation_settings({
        "speed_m_s": args.speed,
        "noise_std_Vm": args.noise,
        "heating": "end",
        "diabatic": True,
    })
    out = Path(args.out)
    log_path = out.with_suffix(".json")

    kept_rows = []
    kept_q = []
    kept_tot = []
    kept_origin = []
    seen = set()
    for path in args.include:
        rows, origin, totals, quanta, archive = _load_rows(path)
        if quanta is None or totals is None:
            raise SystemExit("{} has no heating; pass it as --source, not --include".format(path))
        if "speed_m_s" in archive.files and abs(float(archive["speed_m_s"]) - args.speed) > 1e-6:
            print("warning: {} speed_m_s={} (expected {})".format(path, float(archive["speed_m_s"]), args.speed), flush=True)
        if "diabatic" in archive.files and not bool(archive["diabatic"]):
            print("warning: {} is not marked diabatic".format(path), flush=True)
        pinned = pin_height_rows([project_joint_row(row) for row in rows])
        for row, q, tot, orig in zip(pinned, quanta, totals, origin):
            key = _key(row)
            if key in seen or not np.isfinite(tot):
                continue
            seen.add(key)
            kept_rows.append(row)
            kept_q.append(np.asarray(q, dtype=float))
            kept_tot.append(float(tot))
            kept_origin.append("include")
        print("kept {} unique rows from {}".format(len(kept_rows), path), flush=True)

    source_rows, _origin, source_totals, _q, _archive = _load_rows(args.source)
    source_rows = pin_height_rows([project_joint_row(row) for row in source_rows])
    chosen = _choose_source(source_rows, source_totals, args.limit, args.seed, args.always)
    pending_rows = []
    pending_origin = []
    for index in chosen:
        row = source_rows[int(index)]
        key = _key(row)
        if key in seen:
            continue
        seen.add(key)
        pending_rows.append(row)
        pending_origin.append("resim-{}".format(int(index)))
    print(
        "resimulating {} source rows (limit {}) plus {} included; speed {} diabatic True fix-height".format(
            len(pending_rows), args.limit, len(kept_rows), args.speed,
        ),
        flush=True,
    )

    rows = list(kept_rows)
    quanta = list(kept_q)
    totals = list(kept_tot)
    origin = list(kept_origin)
    farm = get_farm()
    chunk = max(int(args.chunk), 1)
    failed = 0
    for start in range(0, len(pending_rows), chunk):
        batch = np.vstack(pending_rows[start:start + chunk])
        packed = farm.simulate("joint", batch, kwargs)
        for row, tag, result in zip(pending_rows[start:start + chunk], pending_origin[start:start + chunk], packed):
            if not result["ok"] or not np.isfinite(result["quanta"]).all():
                failed += 1
                print("  skip {}: {}".format(tag, result["message"]), flush=True)
                continue
            q = np.asarray(result["quanta"], dtype=float)
            rows.append(row)
            quanta.append(q)
            totals.append(float(total_heating(q)))
            origin.append("resim")
        _save(out, rows, quanta, totals, origin, kwargs)
        print(
            "  {:>5}/{:<5}  saved {}  best {:.4g}  failed {}".format(
                min(start + chunk, len(pending_rows)), len(pending_rows),
                len(totals), float(np.nanmin(totals)) if totals else np.nan, failed,
            ),
            flush=True,
        )

    if not totals:
        raise SystemExit("no successful simulations")
    totals = np.asarray(totals, dtype=float)
    finite = np.isfinite(totals)
    summary = {
        "out": str(out),
        "source": args.source,
        "include": args.include,
        "n": int(len(totals)),
        "n_include": int(sum(o == "include" for o in origin)),
        "n_resim": int(sum(o == "resim" for o in origin)),
        "n_failed": int(failed),
        "speed_m_s": float(args.speed),
        "noise_std_Vm": float(args.noise),
        "diabatic": True,
        "fix_height": True,
        "best_total": float(np.min(totals[finite])),
        "median_total": float(np.median(totals[finite])),
        "p90_total": float(np.percentile(totals[finite], 90)),
        "worst_total": float(np.max(totals[finite])),
        "n_above_1e4": int(np.sum(totals[finite] > 1e4)),
        "n_above_1e6": int(np.sum(totals[finite] > 1e6)),
        "n_above_1e8": int(np.sum(totals[finite] > 1e8)),
    }
    log_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
