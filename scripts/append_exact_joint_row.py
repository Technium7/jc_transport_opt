"""Resimulate one stored joint row and append it to a new archive.

Included rows from ``collect-joint --include`` keep their old heating labels.
This script is for a design that must be labeled again, such as a winner from
a previous trajectory, so the archive does not mix two spline settings.
"""

import argparse
from pathlib import Path

import numpy as np

from ion_npe.design import DesignSpace, N_FREE_GATES
from ion_npe.farm import get_farm
from ion_npe.joint import _pin_heights, _row_key, _save_field_archive, project_joint_row
from ion_npe.simulate import simulation_settings, total_heating


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="joint.npz to append to")
    parser.add_argument("--source", type=Path, required=True, help="archive that holds the design")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--origin", default="qd-winner")
    parser.add_argument("--speed", type=float, default=100.0)
    parser.add_argument("--voltage-ns", type=float, default=10.0)
    parser.add_argument("--noise", type=float, default=10.0)
    parser.add_argument("--heating", default="end")
    parser.add_argument("--diabatic", action="store_true")
    parser.add_argument("--fix-height", action="store_true")
    args = parser.parse_args()

    space = DesignSpace()
    width = space.dim + N_FREE_GATES
    with np.load(args.source) as source:
        row = np.asarray(source["rows"][int(args.index)], dtype=float)
    if row.shape != (width,):
        raise SystemExit(
            "source row {} has shape {}, expected ({},)".format(args.index, row.shape, width)
        )
    prepared = _pin_heights(row, space) if args.fix_height else project_joint_row(row)

    with np.load(args.archive) as archive:
        rows = np.asarray(archive["rows"], dtype=float)
        quanta = np.asarray(archive["quanta"], dtype=float)
        totals = np.asarray(archive["totals"], dtype=float)
        origin = np.asarray(archive["origin"]).astype(str)
        seeds = tuple(int(seed) for seed in archive["seeds"])
        saved = {
            "noise_std_Vm": float(archive["noise_std_Vm"]),
            "speed_m_s": float(archive["speed_m_s"]),
            "heating": str(archive["heating"].item() if getattr(archive["heating"], "shape", ()) == () else archive["heating"]),
            "diabatic": bool(archive["diabatic"]),
        }
        if "voltage_update_s" in archive.files:
            saved["voltage_update_s"] = float(archive["voltage_update_s"])
    if rows.shape[1] != width:
        raise SystemExit("archive width {} is not {}".format(rows.shape[1], width))
    if any(_row_key(existing) == _row_key(prepared) for existing in rows):
        print("row already in {}".format(args.archive), flush=True)
        return
    kwargs = simulation_settings({
        "speed_m_s": args.speed,
        "voltage_update_s": args.voltage_ns * 1e-9,
        "noise_std_Vm": args.noise,
        "heating": args.heating,
        "diabatic": bool(args.diabatic),
        "seeds": seeds,
    })
    for key, expected in (
        ("noise_std_Vm", args.noise),
        ("speed_m_s", args.speed),
        ("voltage_update_s", args.voltage_ns * 1e-9),
        ("diabatic", bool(args.diabatic)),
    ):
        if key not in saved:
            continue
        actual = saved[key]
        matches = actual == expected if key == "diabatic" else np.isclose(actual, expected)
        if not matches:
            raise SystemExit("archive {} is {}, job asked for {}".format(key, actual, expected))
    if saved["heating"] != args.heating:
        raise SystemExit("archive heating is {}, job asked for {}".format(saved["heating"], args.heating))

    packed = get_farm().simulate("joint", prepared.reshape(1, -1), kwargs)
    result = packed[0]
    if not result["ok"] or not np.isfinite(result["quanta"]).all():
        raise SystemExit("winner row failed: {}".format(result.get("message", "")))
    q = np.asarray(result["quanta"], dtype=float)
    rows = np.vstack([rows, prepared])
    quanta = np.concatenate([quanta, q.reshape(1, -1, 3)], axis=0)
    totals = np.concatenate([totals, [float(total_heating(q))]])
    origin = np.concatenate([origin, [args.origin]])
    _save_field_archive(
        args.archive, rows, quanta, totals, origin, kwargs, bool(args.fix_height),
    )
    print(
        "appended {} index {} as row {}  total {:.6g}  archive {}".format(
            args.origin, args.index, len(totals) - 1, float(totals[-1]), args.archive,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
