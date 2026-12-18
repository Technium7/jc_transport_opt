"""Regenerate nearby with/without stray-field result figures.

Uses the project plotting helpers and the earlier comparison layout:
full-fork junction overlay, transport waveform, and mode-1/2 heating bars.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / ".mplcache"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ion_npe.constants import RF_SEP, RF_WIDTH
from ion_npe.design import DesignSpace
from ion_npe.joint import _unpack
from ion_npe.junction import _rotate, _spline_curve
from ion_npe.plotting import _motion, plot_best_design, plot_trajectory


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "field_off": {
        "npz": ROOT / "outputs/nearby/local.npz",
        "label": "field off",
        "color": "#4C78A8",
    },
    "field_on": {
        "npz": ROOT / "outputs/stray/local.npz",
        "label": "field on (100 V/m)",
        "color": "#E45756",
    },
}


def edges(controls, sample_size=180):
    ai, da, bi_x, bi_y, bo_x, bo_y, ci_l, co_l = np.asarray(controls, dtype=float)
    ao = ai + da
    angle = np.pi / 3.0

    def tip(length, half_gap):
        return np.array([
            np.cos(angle) * length + np.sin(angle) * half_gap,
            np.sin(angle) * length - np.cos(angle) * half_gap,
        ])

    outer = np.vstack([
        tip(co_l, RF_SEP / 2.0 + RF_WIDTH),
        [bo_x, bo_y],
        [ao, 0.0],
        [bo_x, -bo_y],
        tip(co_l, RF_SEP / 2.0 + RF_WIDTH) * np.array([1.0, -1.0]),
    ])
    inner = np.vstack([
        tip(ci_l, RF_SEP / 2.0),
        [bi_x, bi_y],
        [ai, 0.0],
        [bi_x, -bi_y],
        tip(ci_l, RF_SEP / 2.0) * np.array([1.0, -1.0]),
    ])
    curves, points = [], []
    for turn in range(3):
        rotation = turn * 2.0 * np.pi / 3.0
        curves.append(_rotate(_spline_curve(outer, sample_size), rotation))
        curves.append(_rotate(_spline_curve(inner, sample_size), rotation))
        points.append(_rotate(outer, rotation))
        points.append(_rotate(inner, rotation))
    return curves, points


def load_best(path):
    data = np.load(path, allow_pickle=True)
    index = int(np.argmin(data["totals"]))
    space = DesignSpace()
    design = _unpack(space, data["rows"][index])
    quanta = np.asarray(data["quanta"][index], dtype=float)
    if quanta.ndim == 2:
        modes = np.mean(quanta, axis=0)
    else:
        modes = quanta.reshape(-1)
    return {
        "space": space,
        "design": design,
        "total": float(data["totals"][index]),
        "modes": modes,
        "origin": str(data["origin"][index]),
    }


def write_best_figures(name, best, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_trajectory(best["design"], None, out_dir / "best_path.png")
    plot_best_design(
        best["design"],
        out_dir / "best_design.png",
        reference=best["space"].nominal_design(),
        total_quanta=best["total"],
    )
    print(
        "wrote {} best figures ({:.6g} quanta, {})".format(
            name, best["total"], best["origin"]
        )
    )


def write_comparison(name, best, out_path, schedule_npz=None):
    space = best["space"]
    nominal = space.nominal_design()
    rows = [
        (
            "nominal path",
            nominal,
            np.array([1.46826174, 5.33274751]),
            6.80101,
            "#9a9a9a",
            "--",
        ),
    ]
    if schedule_npz is not None and schedule_npz.exists():
        wave = space.nominal_design()
        wave.gate_offsets = np.asarray(
            np.load(schedule_npz)["best_offsets"], dtype=float
        )
        rows.append(
            (
                "waveform only",
                wave,
                np.array([0.00282485, 0.0211361]),
                0.023961,
                "#E45756",
                "-",
            )
        )
    color = RUNS[name]["color"]
    rows.append(
        (
            RUNS[name]["label"],
            best["design"],
            np.asarray(best["modes"][:2], dtype=float),
            best["total"],
            color,
            "-",
        )
    )

    fig = plt.figure(figsize=(10.6, 7.6), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    jx = fig.add_subplot(grid[:, 0])
    ax = fig.add_subplot(grid[0, 1])
    bx = fig.add_subplot(grid[1, 1])

    legend_handles = [
        Line2D([0], [0], color="#9a9a9a", ls="--", lw=1.2, label="nominal"),
    ]
    for controls, edge_color, ls, lw, label in (
        (nominal.junction, "#9a9a9a", "--", 1.15, "nominal"),
        (best["design"].junction, color, "-", 1.5, RUNS[name]["label"]),
    ):
        curves, points = edges(controls)
        for curve in curves:
            jx.plot(curve[:, 0], curve[:, 1], color=edge_color, ls=ls, lw=lw, solid_capstyle="round")
        jx.scatter(np.vstack(points)[:, 0], np.vstack(points)[:, 1], s=14, color=edge_color, zorder=4)
        if label != "nominal":
            legend_handles.append(
                Line2D([0], [0], color=edge_color, lw=1.5, label=label)
            )

    jx.set_aspect("equal")
    jx.set_xlim(-6.4, 6.4)
    jx.set_ylim(-6.2, 6.2)
    jx.set_xlabel("x (trap heights)")
    jx.set_ylabel("y (trap heights)")
    jx.set_title("junction electrodes")
    jx.legend(handles=legend_handles, frameon=False, fontsize=8, loc="upper left")

    for label, design, quanta, total, row_color, ls in rows:
        _xyz, distance, speed = _motion(design)
        ax.plot(
            distance * 1e6,
            speed,
            color=row_color,
            ls=ls,
            lw=1.7,
            label="{}  {:.3g}".format(label, total),
        )
    ax.set_xlabel("distance along the path (μm)")
    ax.set_ylabel("speed (m/s)")
    ax.set_xlim(0, 496.2)
    ax.set_ylim(0, 16)
    ax.set_title("transport waveform")
    ax.legend(frameon=False, fontsize=8)

    x = np.arange(2)
    width = 0.8 / max(len(rows), 1)
    for k, (label, design, quanta, total, row_color, ls) in enumerate(rows):
        bx.bar(x + (k - 0.5 * (len(rows) - 1)) * width, quanta, width=width * 0.9, color=row_color, label=label)
    bx.set_xticks(x)
    bx.set_xticklabels(["mode 1", "mode 2"])
    bx.set_yscale("log")
    bx.set_ylabel("final quanta")
    bx.set_title("heating by mode  (mode 3 is 0)")
    bx.legend(frameon=False, fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print("wrote", out_path)


def write_both_overlay(bests, out_path):
    """One figure with field-off and field-on against the nominal junction."""
    space = DesignSpace()
    nominal = space.nominal_design()
    fig = plt.figure(figsize=(10.6, 7.6), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    jx = fig.add_subplot(grid[:, 0])
    ax = fig.add_subplot(grid[0, 1])
    bx = fig.add_subplot(grid[1, 1])

    series = [
        ("nominal", nominal.junction, "#9a9a9a", "--", 1.15),
        ("field off", bests["field_off"]["design"].junction, "#4C78A8", "-", 1.5),
        ("field on (100 V/m)", bests["field_on"]["design"].junction, "#E45756", "-", 1.5),
    ]
    handles = []
    for label, controls, color, ls, lw in series:
        curves, points = edges(controls)
        for curve in curves:
            jx.plot(curve[:, 0], curve[:, 1], color=color, ls=ls, lw=lw, solid_capstyle="round")
        jx.scatter(np.vstack(points)[:, 0], np.vstack(points)[:, 1], s=14, color=color, zorder=4)
        handles.append(Line2D([0], [0], color=color, ls=ls, lw=lw, label=label))
    jx.set_aspect("equal")
    jx.set_xlim(-6.4, 6.4)
    jx.set_ylim(-6.2, 6.2)
    jx.set_xlabel("x (trap heights)")
    jx.set_ylabel("y (trap heights)")
    jx.set_title("junction electrodes")
    jx.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")

    rows = [
        ("nominal path", nominal, np.array([1.46826174, 5.33274751]), 6.80101, "#9a9a9a", "--"),
        (
            "field off",
            bests["field_off"]["design"],
            np.asarray(bests["field_off"]["modes"][:2], dtype=float),
            bests["field_off"]["total"],
            "#4C78A8",
            "-",
        ),
        (
            "field on (100 V/m)",
            bests["field_on"]["design"],
            np.asarray(bests["field_on"]["modes"][:2], dtype=float),
            bests["field_on"]["total"],
            "#E45756",
            "-",
        ),
    ]
    for label, design, quanta, total, color, ls in rows:
        _xyz, distance, speed = _motion(design)
        ax.plot(distance * 1e6, speed, color=color, ls=ls, lw=1.7, label="{}  {:.3g}".format(label, total))
    ax.set_xlabel("distance along the path (μm)")
    ax.set_ylabel("speed (m/s)")
    ax.set_xlim(0, 496.2)
    ax.set_ylim(0, 16)
    ax.set_title("transport waveform")
    ax.legend(frameon=False, fontsize=8)

    x = np.arange(2)
    width = 0.25
    for k, (label, design, quanta, total, color, ls) in enumerate(rows):
        bx.bar(x + (k - 1) * width, quanta, width=width, color=color, label=label)
    bx.set_xticks(x)
    bx.set_xticklabels(["mode 1", "mode 2"])
    bx.set_yscale("log")
    bx.set_ylabel("final quanta")
    bx.set_title("heating by mode  (mode 3 is 0)")
    bx.legend(frameon=False, fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print("wrote", out_path)


def main():
    results = ROOT / "results"
    schedule = ROOT / "outputs/schedule/schedule.npz"
    bests = {}
    for name, spec in RUNS.items():
        best = load_best(spec["npz"])
        bests[name] = best
        write_best_figures(name, best, results / name)
        write_comparison(name, best, results / "{}_comparison.png".format(name), schedule)
    write_both_overlay(bests, results / "nearby_field_comparison.png")


if __name__ == "__main__":
    main()
