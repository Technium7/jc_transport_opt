"""One search over the junction, the trajectory, and the waveform.

The training sample is a Gaussian. Its mean is the center of each legal range
and each coordinate's variance is that of a uniform draw over that range.
Cross-entropy rounds then simulate the designs the network ranks as coldest.
Height along the arm and through the bend, including the crossing, stays
within 15 um of 50 um. The start and the end stay at 50 um. The free
trajectory coordinates are the bend radius and the seven height controls.
``(a, b)`` stays at ``(3, 1.5)``.
The waveform coordinates are eight gates: four outbound and four return.
The center gate stays at 0. A legacy four-gate row is expanded by mirroring.
``free_mid_time`` appends one coordinate, the center gate's normalized time.
"""

import contextvars
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .constants import ION_HEIGHT, L_SCALE, TRANSPORT_SPEED_M_S
from .dataset import design_is_admissible
from .design import (
    DesignSpace,
    N_FREE_GATES,
    N_OUTBOUND_GATES,
    N_RETURN_GATES,
    N_SPLINE_GATES,
    expand_free_gates,
    free_gate_offsets,
)
from .schedule import schedule_is_admissible
from .trajectory import T_MID_DEFAULT, T_MID_MAX, T_MID_MIN
from .simulate import (
    force_line,
    heating_line,
    simulate_design,
    simulation_settings,
    stray_field_line,
    total_heating,
)
from .active import active_ranking
from .train import finetune, train_predictor

# The spline has nine interior gates. The search stores eight of them
# (outbound and return). The center gate is fixed at 0.
N_GATES = N_SPLINE_GATES
GATE_LIMIT = 0.10


def _coordinate_names(space, width):
    """Names of a joint vector. The optional last coordinate is ``t_mid``."""
    names = list(space.names) + ["g{}".format(i) for i in range(N_FREE_GATES)]
    width = int(width)
    if width == len(names) + 1:
        names.append("t_mid")
    if width != len(names):
        raise ValueError("joint width {} does not match {}".format(width, len(names)))
    return names


def _bounds(space, free_mid_time=False):
    lower = np.concatenate([space.lower, np.full(N_FREE_GATES, -GATE_LIMIT)])
    upper = np.concatenate([space.upper, np.full(N_FREE_GATES, GATE_LIMIT)])
    if free_mid_time:
        lower = np.concatenate([lower, [T_MID_MIN]])
        upper = np.concatenate([upper, [T_MID_MAX]])
    return lower, upper


def _latin_half(space, lower, upper):
    """Half-width of the first Latin sample around the nominal path.

    Junction moves stay within 20% of their full span, bend radius and height
    within 40%, ``(a, b)`` within 30%, and each free gate within 0.08 of the
    path. That matches the nearby-search neighborhood and keeps most draws
    near the developed design.
    """
    span = upper - lower
    names = _coordinate_names(space, len(lower))
    half = np.empty(len(names))
    for index, name in enumerate(names):
        if name.startswith("g"):
            half[index] = 0.08
        elif name == "t_mid":
            half[index] = 0.50 * span[index]
        elif name == "cross_s" or name.endswith("_z") or name.startswith("z_"):
            half[index] = 0.40 * span[index]
        elif name in ("curve_a", "curve_b"):
            half[index] = 0.30 * span[index]
        else:
            half[index] = 0.20 * span[index]
    return half


def _latin_bounds(space, lower, upper, center=None, scale=1.0):
    """Clip a neighborhood of ``center`` to the legal joint box."""
    if center is None:
        center = np.concatenate([space.nominal(), np.zeros(N_FREE_GATES)])
        if len(lower) == center.size + 1:
            center = np.concatenate([center, [T_MID_DEFAULT]])
    center = np.asarray(center, dtype=float).reshape(-1)
    half = float(scale) * _latin_half(space, lower, upper)
    lo = np.maximum(center - half, lower)
    hi = np.minimum(center + half, upper)
    hi = np.maximum(hi, lo + 1e-8)
    return lo, hi


def _std(space, lower, upper, gate_std):
    span = upper - lower
    names = _coordinate_names(space, len(lower))
    std = np.empty(len(names))
    for index, name in enumerate(names):
        if name.startswith("g"):
            std[index] = gate_std
        elif name == "t_mid":
            std[index] = 0.15 * span[index]
        elif name == "cross_s" or name.endswith("_z") or name.startswith("z_"):
            std[index] = 0.22 * span[index]
        elif name in ("curve_a", "curve_b"):
            std[index] = 0.12 * span[index]
        else:
            std[index] = 0.08 * span[index]
    return std


def _has_free_mid_time(values, dim):
    """A trailing mid time is in ``[0.35, 0.65]``; a ninth gate offset is not."""
    tail = int(values.size - dim)
    if tail != N_FREE_GATES + 1:
        return False
    last = float(values[-1])
    return T_MID_MIN - 1e-8 <= last <= T_MID_MAX + 1e-8


_symmetric_waveform = contextvars.ContextVar("ion_npe_symmetric_waveform", default=False)


@contextmanager
def symmetric_waveform_scope(enabled=True):
    """Force every projected joint row to mirror its return gates.

    Off, ``project_joint_row`` keeps an independent return. The scope is the
    search-time switch for ``--symmetric-waveform`` and resets on exit.
    """
    token = _symmetric_waveform.set(bool(enabled))
    try:
        yield
    finally:
        _symmetric_waveform.reset(token)


def _project_joint_row(row):
    """Joint search vector: the design, then eight waveform gates.

    Legacy rows with four outbound gates are padded by mirroring the return
    half. A nine-gate spline drops the center gate and keeps both sides.
    A free mid time stays as one extra coordinate after the eight gates.
    This projection does not apply the symmetric-waveform scope.
    """
    values = np.asarray(row, dtype=float).reshape(-1)
    dim = DesignSpace().dim
    if _has_free_mid_time(values, dim):
        gates = free_gate_offsets(values[dim:-1])
        return np.concatenate([values[:dim], gates, [float(values[-1])]])
    n_gate = values.size - dim
    if n_gate not in (N_OUTBOUND_GATES, N_FREE_GATES, N_SPLINE_GATES):
        raise ValueError(
            "joint vector must have length {}, {}, or {}, got {}".format(
                dim + N_OUTBOUND_GATES, dim + N_FREE_GATES, dim + N_SPLINE_GATES, values.size
            )
        )
    gates = free_gate_offsets(values[dim:])
    return np.concatenate([values[:dim], gates])


def _force_mirror(values):
    """Set ``g4``–``g7`` to ``-g0``–``g3`` reversed. The mid gate stays at 0.5."""
    values = np.asarray(values, dtype=float).copy()
    dim = DesignSpace().dim
    if _has_free_mid_time(values, dim) or values.size != dim + N_FREE_GATES:
        raise ValueError("a symmetric waveform keeps the mid gate at half the transport time")
    outbound = values[-N_FREE_GATES:-N_RETURN_GATES]
    values[-N_RETURN_GATES:] = -outbound[::-1]
    return values


def project_joint_row(row):
    """Project a joint row, mirroring the return half inside the symmetric scope."""
    prepared = _project_joint_row(row)
    if _symmetric_waveform.get():
        prepared = _force_mirror(prepared)
    return prepared


def _unpack(space, row):
    prepared = project_joint_row(row)
    if prepared.size == space.dim + N_FREE_GATES + 1:
        design = space.unpack(prepared[:space.dim])
        design.gate_offsets = expand_free_gates(prepared[space.dim:-1])
        design.t_mid = float(prepared[-1])
        return design
    design = space.unpack(prepared[:-N_FREE_GATES])
    design.gate_offsets = expand_free_gates(prepared[-N_FREE_GATES:])
    return design


def _admissible(design):
    if not design_is_admissible(design):
        return False
    if not T_MID_MIN - 1e-9 <= float(design.t_mid) <= T_MID_MAX + 1e-9:
        return False
    return schedule_is_admissible(
        design.gate_offsets, design.curves, design.n_time_gates, limit=GATE_LIMIT,
        t_mid=design.t_mid,
    )


def _saved_gates():
    path = Path("outputs/schedule/schedule.npz")
    if not path.exists():
        return np.zeros(N_FREE_GATES)
    gates = np.asarray(np.load(path)["best_offsets"], dtype=float).reshape(-1)
    if gates.size not in (N_OUTBOUND_GATES, N_FREE_GATES, N_GATES):
        return np.zeros(N_FREE_GATES)
    return free_gate_offsets(gates)


def _simulate_row(space, row, simulate_kwargs):
    design = _unpack(space, row)
    if not _admissible(design):
        return None
    result = simulate_design(design, **simulate_kwargs)
    if not result.ok:
        print("  skip: {}".format(result.message), flush=True)
        return None
    return result


def _draw(rng, n, mean, std, lower, upper, space, pinned=None):
    """Draw an admissible diagonal Gaussian. ``pinned`` columns stay at 50 um."""
    if pinned is not None:
        mean = np.asarray(mean, dtype=float).copy()
        std = np.asarray(std, dtype=float).copy()
        pinned = np.asarray(pinned, dtype=int)
        mean[pinned] = ION_HEIGHT
        std[pinned] = 0.0
    rows = []
    tries = 0
    cap = max(int(n) * 80, 80)
    while len(rows) < int(n) and tries < cap:
        tries += 1
        row = np.clip(rng.normal(mean, std), lower, upper)
        if pinned is not None:
            row[pinned] = ION_HEIGHT
        prepared = project_joint_row(row)
        if _admissible(_unpack(space, prepared)):
            rows.append(prepared)
    if len(rows) < int(n):
        raise RuntimeError("could not draw {} admissible joint designs".format(n))
    return np.vstack(rows)


def _extend_joint(rows, quanta, totals, prepared, packed, limit, label, log_every):
    """Append successful integrations, in order, until ``limit`` rows are stored."""
    for row, result in zip(prepared, packed):
        if len(rows) >= int(limit):
            break
        if not result["ok"]:
            if result["message"]:
                print("  skip: {}".format(result["message"]), flush=True)
            continue
        heating = float(total_heating(result["quanta"]))
        rows.append(np.asarray(row, dtype=float))
        quanta.append(result["quanta"])
        totals.append(heating)
        if log_every <= 1 or len(rows) == 1 or len(rows) % int(log_every) == 0 or len(rows) == int(limit):
            print(
                "  {} {:4d}/{}  this design {:.4g}  best so far {:.4g}".format(
                    label, len(rows), int(limit), heating, min(totals),
                ),
                flush=True,
            )
    return rows, quanta, totals


def _range_mean(lower, upper):
    """Center of each legal interval. The Gaussian sample is drawn around this."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return 0.5 * (lower + upper)


def _gaussian_std(lower, upper):
    """Standard deviation of a uniform draw across each legal range.

    The Gaussian mean is the center of each legal interval. Its variance on
    coordinate ``i`` is ``(upper - lower) ** 2 / 12``.
    """
    span = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    return span / np.sqrt(12.0)


def _draw_gaussian(rng, n, mean, lower, upper, space):
    """Admissible joint rows from a Gaussian at ``mean``, clipped to the box."""
    mean = np.asarray(mean, dtype=float).reshape(-1)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    std = _gaussian_std(lower, upper)
    rows = []
    seen = 0
    cap = max(int(n) * 80, 80)
    while len(rows) < int(n) and seen < cap:
        batch_n = min(max((int(n) - len(rows)) * 3, 64), 512)
        drawn = np.clip(rng.normal(mean, std, size=(batch_n, mean.size)), lower, upper)
        seen += batch_n
        for row in drawn:
            prepared = project_joint_row(row)
            if _admissible(_unpack(space, prepared)):
                rows.append(prepared)
                if len(rows) >= int(n):
                    break
    if len(rows) < int(n):
        raise RuntimeError(
            "could not draw {} admissible Gaussian designs after {} tries".format(n, seen)
        )
    return np.vstack(rows)


def _height_indices(space):
    return np.asarray(
        [index for index, name in enumerate(space.names) if name.endswith("_z")],
        dtype=int,
    )


def _pin_heights(row, space):
    values = np.asarray(row, dtype=float).copy()
    values[_height_indices(space)] = ION_HEIGHT
    return project_joint_row(values)


def return_is_mirrored(row, atol=1e-12):
    """True when the stored return gates are ``-outbound[::-1]``.

    The symmetric-waveform scope is ignored, so this still detects an
    independent return while that scope is on. A trailing ``t_mid`` is not
    a gate and is ignored.
    """
    values = _project_joint_row(row)
    if _has_free_mid_time(values, DesignSpace().dim):
        values = values[:-1]
    if values.size != DesignSpace().dim + N_FREE_GATES:
        return False
    outbound = values[-N_FREE_GATES:-N_RETURN_GATES]
    return bool(np.allclose(values[-N_RETURN_GATES:], -outbound[::-1], atol=atol))


def resample_symmetric_gates(rows, fix_height=True):
    """Keep junction, path, and outbound gates; mirror the return half.

    Stored return gates are discarded, including an independent return on a
    24-parameter source. A 20-parameter source is already that mirror. Each
    source row contributes one 24-parameter design, and the mid gate stays
    at half the transport time.
    """
    rows = np.asarray(rows, dtype=float)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    space = DesignSpace()
    drawn = []
    for row in rows:
        base = _force_mirror(_project_joint_row(row))
        if fix_height:
            base = _force_mirror(_pin_heights(base, space))
        if _admissible(_unpack(space, base)):
            drawn.append(base)
    if not drawn:
        return np.zeros((0, space.dim + N_FREE_GATES))
    return np.vstack(drawn)


def resample_return_gates(
    rows, rng, n_per_row=1, max_tries=160, fix_height=True, free_mid_time=False,
):
    """Keep junction, path, and outbound gates; draw independent return gates.

    Return offsets are a clipped Gaussian at 0, not the outbound mirror. A
    source row is skipped when no admissible return draw is found. With
    ``free_mid_time``, each draw also takes ``t_mid`` uniformly from
    ``[0.35, 0.65]`` and keeps the row only when that waveform is admissible.
    The default leaves the 24-parameter vector unchanged.
    """
    rows = np.asarray(rows, dtype=float)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    space = DesignSpace()
    gate_lower, gate_upper = _bounds(space)
    gate_std = _gaussian_std(gate_lower, gate_upper)[-N_RETURN_GATES:]
    n_each = max(int(n_per_row), 1)
    cap = max(int(max_tries), 1)
    width = space.dim + N_FREE_GATES + (1 if free_mid_time else 0)
    drawn = []
    for row in rows:
        base = project_joint_row(row)
        if _has_free_mid_time(base, space.dim):
            base = base[:-1]
        if fix_height:
            base = _pin_heights(base, space)
        if free_mid_time:
            base = np.concatenate([base, [T_MID_DEFAULT]])
        for _ in range(n_each):
            found = None
            for _try in range(cap):
                candidate = np.array(base, dtype=float, copy=True)
                if free_mid_time:
                    candidate[-(N_RETURN_GATES + 1):-1] = np.clip(
                        rng.normal(0.0, gate_std),
                        gate_lower[-N_RETURN_GATES:],
                        gate_upper[-N_RETURN_GATES:],
                    )
                    candidate[-1] = float(rng.uniform(T_MID_MIN, T_MID_MAX))
                else:
                    candidate[-N_RETURN_GATES:] = np.clip(
                        rng.normal(0.0, gate_std),
                        gate_lower[-N_RETURN_GATES:],
                        gate_upper[-N_RETURN_GATES:],
                    )
                if _admissible(_unpack(space, candidate)):
                    found = candidate
                    break
            if found is not None:
                drawn.append(found)
    if not drawn:
        return np.zeros((0, width))
    return np.vstack(drawn)


def resample_heights(rows, rng, n=2000, height_cap_m=1e-6, max_tries=160):
    """Keep junction, bend radius, and gates; redraw the seven height controls.

    Heights are a clipped Gaussian at 50 um, inside ``height_cap_m``. Cold
    source rows are reused first when ``rows`` is already heating-sorted.
    """
    rows = np.asarray(rows, dtype=float)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if len(rows) == 0 or int(n) < 1:
        space = DesignSpace(height_cap_m=height_cap_m)
        return np.zeros((0, space.dim + N_FREE_GATES))
    space = DesignSpace(height_cap_m=height_cap_m)
    lower, upper = _bounds(space)
    columns = _height_indices(space)
    z_lo = float(lower[columns[0]])
    z_hi = float(upper[columns[0]])
    std = 0.40 * (z_hi - z_lo)
    cap = max(int(max_tries), 1)
    wanted = int(n)
    drawn = []
    seen = set()
    for offset in range(max(len(rows) * cap, wanted * cap)):
        if len(drawn) >= wanted:
            break
        base = project_joint_row(rows[offset % len(rows)])
        found = None
        for _try in range(cap):
            candidate = np.array(base, dtype=float, copy=True)
            candidate[columns] = np.clip(
                rng.normal(ION_HEIGHT, std, size=len(columns)), z_lo, z_hi,
            )
            key = _row_key(candidate)
            if key in seen:
                continue
            if _admissible(_unpack(space, candidate)):
                found = candidate
                seen.add(key)
                break
        if found is not None:
            drawn.append(found)
    if not drawn:
        return np.zeros((0, space.dim + N_FREE_GATES))
    return np.vstack(drawn)


def _row_key(row):
    return tuple(np.round(np.asarray(row, dtype=float).reshape(-1), 8).tolist())


def _save_field_archive(path, rows, quanta, totals, origin, kwargs, fix_height, height_cap_m=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        rows=np.asarray(rows, dtype=float),
        quanta=np.asarray(quanta, dtype=float),
        totals=np.asarray(totals, dtype=float),
        noise_std_Vm=np.float64(kwargs["noise_std_Vm"]),
        seeds=np.asarray(kwargs["seeds"], dtype=int),
        n_train=np.int64(len(rows)),
        origin=np.asarray(origin, dtype="U16"),
        speed_m_s=np.float64(kwargs["speed_m_s"]),
        voltage_update_s=np.float64(kwargs["voltage_update_s"]),
        diabatic=np.bool_(kwargs["diabatic"]),
        heating=np.asarray(str(kwargs["heating"])),
        fix_height=np.bool_(fix_height),
    )
    if height_cap_m is not None:
        payload["height_cap_m"] = np.float64(height_cap_m)
    np.savez(path, **payload)


def _load_joint_archive(path):
    archive = np.load(path, allow_pickle=False)
    rows = np.asarray(archive["rows"], dtype=float)
    origin = (
        np.asarray(archive["origin"]).astype(str)
        if "origin" in archive.files
        else np.array(["include"] * len(rows), dtype="U16")
    )
    totals = np.asarray(archive["totals"], dtype=float) if "totals" in archive.files else None
    quanta = np.asarray(archive["quanta"], dtype=float) if "quanta" in archive.files else None
    return rows, origin, totals, quanta, archive


def collect_independent_return(
    out,
    source,
    include=(),
    n_per_row=1,
    seed=0,
    simulate_kwargs=None,
    fix_height=True,
    limit=None,
    free_mid_time=False,
    symmetric_waveform=False,
):
    """Resimulate existing geometries with a new waveform.

    Included archives are kept as-is. Each source row is padded from 20-D if
    needed. The default then redraws ``g4``…``g7`` independently of the
    outbound half. ``symmetric_waveform`` instead sets those return gates to
    ``-outbound[::-1]`` and does not reuse an independent return.
    ``free_mid_time`` appends ``t_mid`` drawn from ``[0.35, 0.65]``. Off, the
    stored vector stays 24-dimensional and the center gate stays at half time.
    The two options are separate. Passing both is rejected, because a
    symmetric waveform keeps the mid gate at half the transport time.
    """
    from .farm import get_farm, width_for

    out = Path(out)
    if out.suffix != ".npz":
        out = out / "joint.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = simulation_settings(simulate_kwargs)
    space = DesignSpace()
    rng = np.random.default_rng(seed)

    kept_rows = []
    kept_q = []
    kept_tot = []
    kept_origin = []
    seen = set()
    for path in include:
        rows, origin, totals, quanta, _archive = _load_joint_archive(path)
        if quanta is None or totals is None:
            raise ValueError("{} has no heating; pass it as --source, not --include".format(path))
        for row, q, tot, orig in zip(rows, quanta, totals, origin):
            prepared = _pin_heights(row, space) if fix_height else project_joint_row(row)
            key = _row_key(prepared)
            if key in seen or not np.isfinite(tot):
                continue
            seen.add(key)
            kept_rows.append(prepared)
            kept_q.append(np.asarray(q, dtype=float))
            kept_tot.append(float(tot))
            kept_origin.append(str(orig))
        print("kept {} unique rows from {}".format(len(kept_rows), path), flush=True)

    source_rows, _origin, _totals, _q, _archive = _load_joint_archive(source)
    if limit is not None:
        source_rows = source_rows[: max(int(limit), 0)]
    if symmetric_waveform and free_mid_time:
        raise ValueError(
            "a symmetric waveform keeps the mid gate at half the transport time"
        )
    if symmetric_waveform:
        if int(n_per_row) != 1:
            raise ValueError(
                "a symmetric waveform is fixed by the outbound gates; pass --n-per-row 1"
            )
        if any(not return_is_mirrored(row) for row in kept_rows):
            raise ValueError(
                "symmetric collection cannot keep an included archive with an independent return"
            )
        pending = resample_symmetric_gates(source_rows, fix_height=fix_height)
        waveform_kind = "symmetric"
    else:
        pending = resample_return_gates(
            source_rows, rng, n_per_row=n_per_row, fix_height=fix_height,
            free_mid_time=free_mid_time,
        )
        waveform_kind = "independent-return"
    pending = [row for row in pending if _row_key(row) not in seen]
    for row in pending:
        seen.add(_row_key(row))
    print(
        "simulating {} {} waveforms ({} per source) plus {} included".format(
            len(pending), waveform_kind, int(n_per_row), len(kept_rows),
        ),
        flush=True,
    )

    rows = list(kept_rows)
    quanta = list(kept_q)
    totals = list(kept_tot)
    origin = list(kept_origin)
    farm = get_farm()
    failed = 0
    start = 0
    while start < len(pending):
        need = len(pending) - start
        take = width_for(need, farm.size) if farm.size > 1 else min(need, 16)
        batch = np.vstack(pending[start:start + take])
        packed = farm.simulate("joint", batch, kwargs)
        for row, result in zip(pending[start:start + take], packed):
            if not result["ok"] or not np.isfinite(result["quanta"]).all():
                failed += 1
                if result["message"]:
                    print("  skip: {}".format(result["message"]), flush=True)
                continue
            q = np.asarray(result["quanta"], dtype=float)
            rows.append(np.asarray(row, dtype=float))
            quanta.append(q)
            totals.append(float(total_heating(q)))
            origin.append("symmetric" if symmetric_waveform else "varied")
        start += take
        _save_field_archive(out, rows, quanta, totals, origin, kwargs, fix_height)
        print(
            "  {:>5}/{:<5}  saved {}  best {:.4g}  failed {}".format(
                min(start, len(pending)), len(pending),
                len(totals), float(np.nanmin(totals)) if totals else np.nan, failed,
            ),
            flush=True,
        )

    if not totals:
        raise RuntimeError("no successful simulations")
    totals_arr = np.asarray(totals, dtype=float)
    finite = np.isfinite(totals_arr)
    n_varied = int(sum(tag in ("varied", "symmetric") for tag in origin))
    n_mirrored = int(sum(return_is_mirrored(row) for row in rows))
    summary = {
        "out": str(out),
        "source": str(source),
        "include": [str(path) for path in include],
        "n": int(len(totals_arr)),
        "n_include": int(len(totals_arr) - n_varied),
        "n_varied": n_varied,
        "n_failed": int(failed),
        "n_mirrored": n_mirrored,
        "n_independent_return": int(len(totals_arr) - n_mirrored),
        "speed_m_s": float(kwargs["speed_m_s"]),
        "noise_std_Vm": float(kwargs["noise_std_Vm"]),
        "diabatic": bool(kwargs["diabatic"]),
        "fix_height": bool(fix_height),
        "free_mid_time": bool(free_mid_time),
        "symmetric_waveform": bool(symmetric_waveform),
        "best_total": float(np.min(totals_arr[finite])),
        "median_total": float(np.median(totals_arr[finite])),
        "p90_total": float(np.percentile(totals_arr[finite], 90)),
        "worst_total": float(np.max(totals_arr[finite])),
    }
    log_path = out.with_suffix(".json")
    log_path.write_text(json.dumps(summary, indent=2))
    sidecar = out.parent / "waveform.json"
    if symmetric_waveform:
        waveform_name = "symmetric"
        joint_dim = int(space.dim + N_FREE_GATES)
        encoding = "mirrored-return-24d"
        gate_note = (
            "outbound g0-g3 kept; return g4-g7 set to -outbound[::-1]; "
            "independent return gates are not reused"
        )
    else:
        waveform_name = "asymmetric"
        joint_dim = int(space.dim + N_FREE_GATES + (1 if free_mid_time else 0))
        encoding = "independent-return-{}d".format(joint_dim)
        gate_note = "outbound g0-g3 kept; return g4-g7 drawn independently, not mirrored"
        if free_mid_time:
            gate_note += "; t_mid drawn uniformly in [0.35, 0.65]"
    sidecar.write_text(json.dumps({
        "waveform": waveform_name,
        "encoding": encoding,
        "gates": gate_note,
        "joint_dim": joint_dim,
        "free_mid_time": bool(free_mid_time),
        "symmetric_waveform": bool(symmetric_waveform),
        "speed_m_s": float(kwargs["speed_m_s"]),
        "diabatic": bool(kwargs["diabatic"]),
        "fix_height": bool(fix_height),
        "noise_std_Vm": float(kwargs["noise_std_Vm"]),
        "source": str(source),
        "include": [str(path) for path in include],
        "out": str(out),
        "n_per_row": int(n_per_row),
        "seed": int(seed),
    }, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("wrote", out, flush=True)
    return summary


def collect_variable_height(
    out,
    source,
    include=(),
    n=2000,
    seed=0,
    height_cap_m=1e-6,
    simulate_kwargs=None,
):
    """Keep existing geometries and simulate new path heights inside ``height_cap_m``.

    Included archives are kept as-is. Each new row copies a source junction,
    bend radius, and waveform, then redraws the seven height controls. Source
    rows are used coldest-first when totals are present.
    """
    from .farm import get_farm, width_for

    out = Path(out)
    if out.suffix != ".npz":
        out = out / "joint.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = simulation_settings(simulate_kwargs)
    space = DesignSpace(height_cap_m=height_cap_m)
    rng = np.random.default_rng(seed)

    kept_rows = []
    kept_q = []
    kept_tot = []
    kept_origin = []
    seen = set()
    for path in include:
        rows, origin, totals, quanta, _archive = _load_joint_archive(path)
        if quanta is None or totals is None:
            raise ValueError("{} has no heating; pass it as --source, not --include".format(path))
        for row, q, tot, orig in zip(rows, quanta, totals, origin):
            prepared = project_joint_row(row)
            key = _row_key(prepared)
            if key in seen or not np.isfinite(tot):
                continue
            seen.add(key)
            kept_rows.append(prepared)
            kept_q.append(np.asarray(q, dtype=float))
            kept_tot.append(float(tot))
            kept_origin.append(str(orig))
        print("kept {} unique rows from {}".format(len(kept_rows), path), flush=True)

    source_rows, _origin, source_totals, _q, _archive = _load_joint_archive(source)
    source_rows = np.asarray([project_joint_row(row) for row in source_rows], dtype=float)
    if source_totals is not None:
        order = np.argsort(np.where(np.isfinite(source_totals), source_totals, np.inf))
        source_rows = source_rows[order]
    pending = resample_heights(source_rows, rng, n=int(n), height_cap_m=height_cap_m)
    pending = [row for row in pending if _row_key(row) not in seen]
    for row in pending:
        seen.add(_row_key(row))
    print(
        "simulating {} height-varied designs, cap {:.4g} um, plus {} included".format(
            len(pending), float(height_cap_m) * 1e6, len(kept_rows),
        ),
        flush=True,
    )

    rows = list(kept_rows)
    quanta = list(kept_q)
    totals = list(kept_tot)
    origin = list(kept_origin)
    farm = get_farm()
    failed = 0
    start = 0
    while start < len(pending):
        need = len(pending) - start
        take = width_for(need, farm.size) if farm.size > 1 else min(need, 16)
        batch = np.vstack(pending[start:start + take])
        packed = farm.simulate("joint", batch, kwargs)
        for row, result in zip(pending[start:start + take], packed):
            if not result["ok"] or not np.isfinite(result["quanta"]).all():
                failed += 1
                if result["message"]:
                    print("  skip: {}".format(result["message"]), flush=True)
                continue
            q = np.asarray(result["quanta"], dtype=float)
            rows.append(np.asarray(row, dtype=float))
            quanta.append(q)
            totals.append(float(total_heating(q)))
            origin.append("height")
        start += take
        _save_field_archive(
            out, rows, quanta, totals, origin, kwargs, False, height_cap_m=height_cap_m,
        )
        print(
            "  {:>5}/{:<5}  saved {}  best {:.4g}  failed {}".format(
                min(start, len(pending)), len(pending),
                len(totals), float(np.nanmin(totals)) if totals else np.nan, failed,
            ),
            flush=True,
        )

    if not totals:
        raise RuntimeError("no successful simulations")
    totals_arr = np.asarray(totals, dtype=float)
    finite = np.isfinite(totals_arr)
    n_height = int(sum(tag == "height" for tag in origin))
    columns = _height_indices(space)
    height_dev = np.max(np.abs(np.asarray(rows)[:, columns] - ION_HEIGHT), axis=1) * L_SCALE
    summary = {
        "out": str(out),
        "source": str(source),
        "include": [str(path) for path in include],
        "n": int(len(totals_arr)),
        "n_include": int(len(totals_arr) - n_height),
        "n_height": n_height,
        "n_failed": int(failed),
        "speed_m_s": float(kwargs["speed_m_s"]),
        "noise_std_Vm": float(kwargs["noise_std_Vm"]),
        "diabatic": bool(kwargs["diabatic"]),
        "fix_height": False,
        "height_cap_m": float(height_cap_m),
        "height_cap_um": float(height_cap_m) * 1e6,
        "max_height_deviation_um": float(np.max(height_dev) * 1e6) if len(height_dev) else 0.0,
        "best_total": float(np.min(totals_arr[finite])),
        "median_total": float(np.median(totals_arr[finite])),
        "p90_total": float(np.percentile(totals_arr[finite], 90)),
        "worst_total": float(np.max(totals_arr[finite])),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("wrote", out, flush=True)
    return summary


def _collect_gaussian(rng, n, mean, lower, upper, space, simulate_kwargs):
    """Simulate admissible Gaussian draws until ``n`` succeed."""
    from .farm import get_farm, width_for

    farm = get_farm()
    rows = []
    quanta = []
    totals = []
    queue = []
    while len(rows) < int(n):
        if not queue:
            need = int(n) - len(rows)
            queue = list(_draw_gaussian(rng, max(need * 2, 64), mean, lower, upper, space))
        need = int(n) - len(rows)
        take = min(len(queue), width_for(need, farm.size))
        chunk = queue[:take]
        del queue[:take]
        packed = farm.simulate("joint", np.vstack(chunk), simulate_kwargs)
        rows, quanta, totals = _extend_joint(
            rows, quanta, totals, chunk, packed, n, "varied", log_every=50,
        )
    return np.vstack(rows), np.stack(quanta), np.asarray(totals, dtype=float)


def _noise_tag(amplitude):
    return "{:.3g}".format(float(amplitude)).replace(".", "p").replace("-", "m")


def _field_seed(seed, amplitude):
    """Stable seed for one amplitude. Different fields draw different designs."""
    return int(seed) + int(round(float(amplitude) * 1e6))


def collect_noise_sweep(out, amplitudes, n=1000, seed=0, simulate_kwargs=None):
    """Simulate a separate range-centered Gaussian sample at each stray field.

    Each amplitude draws its own designs from the same distribution. Zero
    field uses one seed. A positive field uses 20 seeds. A finished
    ``joint.npz`` is kept.
    """
    from .farm import get_farm

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    amplitudes = [float(item) for item in amplitudes]
    if not amplitudes or any(item < 0.0 for item in amplitudes):
        raise ValueError("stray-field amplitudes must be non-negative")
    space = DesignSpace()
    lower, upper = _bounds(space)
    nominal = np.concatenate([space.nominal(), np.zeros(N_FREE_GATES)])
    center = _range_mean(lower, upper)
    farm = get_farm()
    for amplitude in amplitudes:
        tag = _noise_tag(amplitude)
        folder = out / "noise_{}".format(tag)
        folder.mkdir(parents=True, exist_ok=True)
        cache = folder / "joint.npz"
        design_path = folder / "designs.npz"
        field_seed = _field_seed(seed, amplitude)
        kwargs = dict(simulate_kwargs or {})
        kwargs["noise_std_Vm"] = float(amplitude)
        kwargs = simulation_settings(kwargs)
        if cache.exists():
            data = np.load(cache)
            quanta = np.asarray(data["quanta"], dtype=float)
            if (
                quanta.shape[0] == int(n) + 1
                and quanta.shape[1] == len(kwargs["seeds"])
                and float(data["noise_std_Vm"]) == float(amplitude)
            ):
                print("keeping saved {:.4g} V/m sample".format(amplitude), flush=True)
                continue
        if design_path.exists():
            saved = np.load(design_path)
            rows = np.asarray(saved["rows"], dtype=float)
            if rows.shape != (int(n) + 1, len(lower)) or int(saved["seed"]) != field_seed:
                raise RuntimeError(
                    "saved designs in {} do not match n={} seed={}".format(
                        design_path, n, field_seed
                    )
                )
            print(
                "loaded {} designs for {:.4g} V/m".format(len(rows), amplitude),
                flush=True,
            )
        else:
            print(
                "drawing {} gaussian designs for {:.4g} V/m, mean at the center of "
                "each legal range".format(int(n), amplitude),
                flush=True,
            )
            varied = _draw_gaussian(
                np.random.default_rng(field_seed), int(n), center, lower, upper, space,
            )
            rows = np.vstack([nominal.reshape(1, -1), varied])
            np.savez(
                design_path,
                rows=rows,
                seed=np.int64(field_seed),
                amplitude=np.float64(amplitude),
                lower=lower,
                upper=upper,
            )
        print(
            "simulating {} designs at {:.4g} V/m, {} seeds".format(
                len(rows), amplitude, len(kwargs["seeds"])
            ),
            flush=True,
        )
        done = 0
        quanta_parts = []
        total_parts = []
        if cache.exists():
            data = np.load(cache)
            saved_q = np.asarray(data["quanta"], dtype=float)
            saved_rows = np.asarray(data["rows"], dtype=float)
            if (
                saved_q.ndim == 3
                and saved_q.shape[1] == len(kwargs["seeds"])
                and float(data["noise_std_Vm"]) == float(amplitude)
                and saved_rows.shape[0] == saved_q.shape[0]
                and saved_q.shape[0] <= len(rows)
                and np.allclose(saved_rows, rows[:saved_rows.shape[0]])
            ):
                done = int(saved_q.shape[0])
                quanta_parts.append(saved_q)
                total_parts.append(np.asarray(data["totals"], dtype=float))
                print("  resuming at {}/{}".format(done, len(rows)), flush=True)
        while done < len(rows):
            chunk = rows[done:done + 128]
            packed = farm.simulate("joint", chunk, kwargs)
            quanta_parts.append(np.stack([item["quanta"] for item in packed]))
            total_parts.append(np.asarray([
                float(total_heating(item["quanta"])) if item["ok"] else np.nan
                for item in packed
            ]))
            done += len(chunk)
            quanta = np.concatenate(quanta_parts, axis=0)
            totals = np.concatenate(total_parts)
            failed = int(np.sum(~np.isfinite(totals)))
            np.savez(
                cache,
                rows=rows[:done],
                quanta=quanta,
                totals=totals,
                noise_std_Vm=np.float64(amplitude),
                seeds=np.asarray(kwargs["seeds"], dtype=int),
                n_train=np.int64(done),
                origin=np.array(["nominal"] + ["gaussian"] * (done - 1), dtype="U16"),
            )
            print(
                "  {:.4g} V/m  {:4d}/{}  failed {}".format(amplitude, done, len(rows), failed),
                flush=True,
            )
        quanta = np.concatenate(quanta_parts, axis=0)
        totals = np.concatenate(total_parts)
        failed = int(np.sum(~np.isfinite(totals)))
        np.savez(
            cache,
            rows=rows,
            quanta=quanta,
            totals=totals,
            noise_std_Vm=np.float64(amplitude),
            seeds=np.asarray(kwargs["seeds"], dtype=int),
            n_train=np.int64(len(rows)),
            origin=np.array(["nominal"] + ["gaussian"] * int(n), dtype="U16"),
        )
        print(
            "  {:.4g} V/m  nominal {:.4g}  best varied {:.4g}  failed {}".format(
                amplitude,
                float(totals[0]) if np.isfinite(totals[0]) else float("nan"),
                float(np.nanmin(totals[1:])) if np.isfinite(totals[1:]).any() else float("nan"),
                failed,
            ),
            flush=True,
        )
    print("field sweep saved under {}".format(out), flush=True)


def _collect_latin(rng, n, lower, upper, space, simulate_kwargs, sample_lower=None, sample_upper=None):
    """Space-filling joint designs inside a box.

    ``sample_lower`` and ``sample_upper`` set the Latin box. They default to
    the full legal range. The training sample used by ``optimize_joint`` is
    the nominal Gaussian, not this hypercube.
    """
    from scipy.stats.qmc import LatinHypercube

    from .farm import get_farm, width_for

    if sample_lower is None:
        sample_lower = lower
    if sample_upper is None:
        sample_upper = upper
    sample_lower = np.asarray(sample_lower, dtype=float)
    sample_upper = np.asarray(sample_upper, dtype=float)
    farm = get_farm()
    rows = []
    quanta = []
    totals = []
    queue = []
    while len(rows) < int(n):
        if not queue:
            batch_n = max((int(n) - len(rows)) * 2, 64)
            unit = LatinHypercube(d=len(sample_lower), seed=rng).random(batch_n)
            batch = sample_lower + unit * (sample_upper - sample_lower)
            for row in batch:
                prepared = project_joint_row(row)
                if _admissible(_unpack(space, prepared)):
                    queue.append(prepared)
            if not queue:
                continue
        need = int(n) - len(rows)
        take = min(len(queue), width_for(need, farm.size))
        chunk = queue[:take]
        del queue[:take]
        packed = farm.simulate("joint", np.vstack(chunk), simulate_kwargs)
        rows, quanta, totals = _extend_joint(
            rows, quanta, totals, chunk, packed, n, "varied", log_every=50,
        )
    return np.vstack(rows), np.stack(quanta), np.asarray(totals, dtype=float)


def _collect(rng, n, mean, std, lower, upper, space, simulate_kwargs, label):
    from .farm import get_farm, width_for

    farm = get_farm()
    rows = []
    quanta = []
    totals = []
    pending = []
    tries = 0
    cap = max(int(n) * 40, 40)

    def _flush():
        nonlocal rows, quanta, totals
        if not pending:
            return
        packed = farm.simulate("joint", np.vstack(pending), simulate_kwargs)
        rows, quanta, totals = _extend_joint(
            rows, quanta, totals, pending, packed, n, label, log_every=1,
        )
        pending.clear()

    while len(rows) < int(n) and tries < cap:
        if pending and len(pending) >= width_for(int(n) - len(rows), farm.size):
            _flush()
            continue
        tries += 1
        row = np.clip(rng.normal(mean, std), lower, upper)
        prepared = project_joint_row(row)
        if not _admissible(_unpack(space, prepared)):
            continue
        pending.append(prepared)
    _flush()
    if len(rows) < int(n):
        raise RuntimeError("could not simulate {} joint designs".format(n))
    return np.vstack(rows), np.stack(quanta), np.asarray(totals, dtype=float)


def _load_cache(path):
    data = np.load(path)
    n_train = int(np.asarray(data["n_train"])) if "n_train" in data.files else None
    if "origin" in data.files:
        origin = np.asarray(data["origin"]).astype(str)
    else:
        origin = None
    return (
        np.asarray(data["rows"], dtype=float),
        np.asarray(data["quanta"], dtype=float),
        np.asarray(data["totals"], dtype=float),
        n_train,
        origin,
    )


def _save_cache(path, rows, quanta, totals, n_train, origin):
    np.savez(
        path,
        rows=rows,
        quanta=quanta,
        totals=totals,
        n_train=np.int64(n_train),
        origin=np.asarray(origin, dtype="U16"),
    )


def _location(predictor, pool, rng, n_samples=32):
    """Predicted total quanta and the std of its ``log10``, one row per design."""
    logs = predictor.predict_log_samples(pool, n_samples=n_samples, rng=rng)
    total = np.maximum(np.sum(10.0 ** logs, axis=-1), 1e-30)
    log_total = np.log10(total)
    return 10.0 ** log_total.mean(axis=0), np.maximum(log_total.std(axis=0), 1e-6)


def _novel(row, existing, lower, upper, tol=0.03):
    if len(existing) == 0:
        return True
    span = np.maximum(upper - lower, 1e-8)
    unit = (row - lower) / span
    have = (existing - lower) / span
    return float(np.min(np.linalg.norm(have - unit, axis=1))) >= tol


def _pick_lowest(scores, n):
    """Indices of the ``n`` smallest scores, best first."""
    order = np.argsort(np.asarray(scores, dtype=float))
    return [int(i) for i in order[: int(n)]]


def _latin_pool(rng, n, lower, upper, space, pinned=None):
    from scipy.stats.qmc import LatinHypercube

    rows = []
    while len(rows) < int(n):
        batch_n = max((int(n) - len(rows)) * 2, 64)
        unit = LatinHypercube(d=len(lower), seed=rng).random(batch_n)
        batch = lower + unit * (upper - lower)
        for row in batch:
            if len(rows) >= int(n):
                break
            if pinned is not None:
                row = np.array(row, dtype=float, copy=True)
                row[np.asarray(pinned, dtype=int)] = ION_HEIGHT
            prepared = project_joint_row(row)
            if _admissible(_unpack(space, prepared)):
                rows.append(prepared)
    return np.vstack(rows)


def _simulate_ordered(space, pool, order, predicted, existing, lower, upper, n_take, simulate_kwargs, label):
    """Integrate novel rows in ``order`` until ``n_take`` succeed."""
    from .farm import get_farm, width_for

    farm = get_farm()
    kept = []
    quanta = []
    totals = []
    pending_index = []
    pending_row = []

    def _flush():
        nonlocal existing
        if not pending_row:
            return
        packed = farm.simulate("joint", np.vstack(pending_row), simulate_kwargs)
        for index, row, result in zip(pending_index, pending_row, packed):
            if len(kept) >= int(n_take):
                break
            if not _novel(row, existing, lower, upper):
                continue
            if not result["ok"]:
                if result["message"]:
                    print("  skip: {}".format(result["message"]), flush=True)
                continue
            heating = float(total_heating(result["quanta"]))
            print(
                "  {} heating {:.4g}  predicted {:.4g}".format(
                    label, heating, float(predicted[index])
                ),
                flush=True,
            )
            kept.append(row)
            quanta.append(np.asarray(result["quanta"], dtype=float))
            totals.append(heating)
            existing = np.vstack([existing, np.asarray(row, dtype=float).reshape(1, -1)])
        pending_index.clear()
        pending_row.clear()

    for index in order:
        if len(kept) >= int(n_take):
            break
        row = project_joint_row(pool[index])
        if not _novel(row, existing, lower, upper):
            continue
        if not _admissible(_unpack(space, row)):
            continue
        pending_index.append(int(index))
        pending_row.append(row)
        if len(pending_row) >= width_for(int(n_take) - len(kept), farm.size):
            _flush()
    _flush()
    return kept, quanta, totals


def _append(rows, quanta, totals, origin, kept, new_q, new_total, tag):
    if not kept:
        return rows, quanta, totals, origin
    stacked = [np.asarray(q, dtype=float).reshape(1, -1, 3) for q in new_q]
    return (
        np.vstack([rows, np.vstack(kept)]),
        np.concatenate([quanta, np.concatenate(stacked, axis=0)], axis=0),
        np.concatenate([totals, np.asarray(new_total, dtype=float)]),
        np.concatenate([origin, np.full(len(kept), tag, dtype="U16")]),
    )


def _shifts(row, nominal, space):
    unit = space.to_unit(row[:-N_FREE_GATES])
    base = space.to_unit(nominal[:-N_FREE_GATES])
    junction = float(np.linalg.norm(unit[:8] - base[:8]))
    path = float(np.linalg.norm(unit[8:] - base[8:]))
    gates = float(np.linalg.norm(row[-N_FREE_GATES:] - nominal[-N_FREE_GATES:]))
    return junction, path, gates


def _cache_is_ready(path, n):
    if not path.exists():
        return False
    rows, _quanta, _totals, n_train, _origin = _load_cache(path)
    have = len(rows) if n_train is None else max(len(rows), n_train)
    return have >= int(n) and rows.shape[1] == len(_bounds(DesignSpace())[0])


def optimize_joint(
    out,
    n=5000,
    iterations=6,
    active_rounds=4,
    n_screen=256,
    n_simulate=8,
    n_elite=16,
    epochs=40,
    lbfgs_maxiter=20,
    seed=0,
    latin_scale=1.0,
    simulate_kwargs=None,
):
    """Train on the joint sample, then add CEM and active-learning simulations.

    The training set is a Gaussian centered on the middle of each legal range.
    Each coordinate uses the variance of a uniform draw over that range, and
    samples are clipped to the range. ``(a, b)`` stays at ``(3, 1.5)``. It is
    resimulated only when a saved
    sample of at least ``n`` designs is not already on disk. ``latin_scale``
    is accepted so older command lines still run; the Gaussian does not use
    it. Each CEM round draws an elite cloud and a neighborhood of the best
    design, both of which move the junction, the path, and the gates, and
    integrates the designs the network ranks lowest in each cloud. Each active
    round screens a fresh space-filling pool and integrates the low-heating,
    high-uncertainty designs.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    simulate_kwargs = simulation_settings(simulate_kwargs)
    space = DesignSpace()
    lower, upper = _bounds(space)
    nominal = np.concatenate([space.nominal(), np.zeros(N_FREE_GATES)])
    cache = out / "joint.npz"
    rng = np.random.default_rng(seed)
    local_std = _std(space, lower, upper, 0.03)

    if _cache_is_ready(cache, n):
        rows, quanta, totals, n_train, origin = _load_cache(cache)
        if quanta.ndim != 3 or quanta.shape[1] != len(simulate_kwargs["seeds"]):
            raise RuntimeError(
                "saved joint designs have {} stray-field samples; this run uses {}".format(
                    quanta.shape[1] if quanta.ndim == 3 else 1, len(simulate_kwargs["seeds"])
                )
            )
        if n_train is None:
            n_train = len(rows)
        if origin is None or len(origin) != len(rows):
            origin = np.array(["train"] * len(rows), dtype="U16")
        print(
            "loaded {} joint designs, {} of them the training set".format(len(rows), n_train),
            flush=True,
        )
    else:
        waveform = nominal.copy()
        waveform[-N_FREE_GATES:] = _saved_gates()
        print("nominal junction, trajectory, and waveform", flush=True)
        nominal_result = _simulate_row(space, nominal, simulate_kwargs)
        if nominal_result is None:
            raise RuntimeError("nominal joint design is not admissible")
        pieces = [nominal.reshape(1, -1)]
        quanta_parts = [nominal_result.quanta.reshape(1, *nominal_result.quanta.shape)]
        total_parts = [float(total_heating(nominal_result.quanta))]
        print("  heating {:.4g}".format(total_parts[-1]), flush=True)
        if np.any(waveform[-N_FREE_GATES:]):
            print("same junction and path, reshaped waveform", flush=True)
            wave_result = _simulate_row(space, waveform, simulate_kwargs)
            if wave_result is not None:
                pieces.append(waveform.reshape(1, -1))
                quanta_parts.append(wave_result.quanta.reshape(1, *wave_result.quanta.shape))
                total_parts.append(float(total_heating(wave_result.quanta)))
                print("  heating {:.4g}".format(total_parts[-1]), flush=True)
        print(
            "gaussian sample of {} designs, mean at the center of each legal range, "
            "variance of that range".format(int(n)),
            flush=True,
        )
        drawn, drawn_q, drawn_total = _collect_gaussian(
            rng, int(n), _range_mean(lower, upper), lower, upper, space, simulate_kwargs,
        )
        pieces.append(drawn)
        quanta_parts.append(drawn_q)
        total_parts.append(drawn_total)
        rows = np.vstack(pieces)
        quanta = np.concatenate(quanta_parts, axis=0)
        totals = np.concatenate([np.atleast_1d(item) for item in total_parts])
        n_train = len(rows)
        origin = np.array(["train"] * n_train, dtype="U16")
        _save_cache(cache, rows, quanta, totals, n_train, origin)
        print("saved {} joint designs".format(len(rows)), flush=True)

    kind = "stochastic" if quanta.shape[1] >= 2 else "deterministic"
    print(
        "training a {} network on {} joint designs".format(kind, len(rows)),
        flush=True,
    )
    predictor, _history = train_predictor(
        rows, quanta, kind=kind, hidden=48, epochs=epochs, seed=seed,
        val_fraction=0.2, lbfgs_maxiter=lbfgs_maxiter, log_every=20, batch_size=64,
    )
    n_cem_each = max(int(n_simulate) // 2, 1)
    for iteration in range(int(iterations)):
        elite = np.argsort(totals)[: max(int(n_elite), 2)]
        mean = rows[elite].mean(axis=0)
        std = np.maximum(rows[elite].std(axis=0), 0.5 * local_std)
        best = rows[int(np.argmin(totals))]
        print(
            "CEM round {}  elite cloud and a neighborhood of the best design".format(iteration + 1),
            flush=True,
        )
        elite_pool = _draw(rng, max(int(n_screen) // 2, n_cem_each), mean, std, lower, upper, space)
        best_pool = _draw(rng, max(int(n_screen) // 2, n_cem_each), best, local_std, lower, upper, space)
        for pool, tag, take in (
            (elite_pool, "cem-elite", n_cem_each),
            (best_pool, "cem-best", n_cem_each),
        ):
            predicted, _log_std = _location(predictor, pool, rng)
            kept, new_q, new_total = _simulate_ordered(
                space, pool, _pick_lowest(predicted, len(predicted)), predicted,
                rows, lower, upper, take, simulate_kwargs, tag,
            )
            rows, quanta, totals, origin = _append(
                rows, quanta, totals, origin, kept, new_q, new_total, tag,
            )
        print("  best so far {:.4g} over {} simulations".format(float(np.min(totals)), len(totals)), flush=True)
        _save_cache(cache, rows, quanta, totals, n_train, origin)
        finetune(
            predictor, rows, quanta, epochs=max(epochs // 2, 10), seed=seed + iteration + 1,
            log_every=0, lbfgs_maxiter=lbfgs_maxiter, batch_size=64,
        )

    for step in range(int(active_rounds)):
        print(
            "active round {}  space-filling pool over the junction, the trajectory, and the waveform".format(step + 1),
            flush=True,
        )
        pool = _latin_pool(rng, int(n_screen), lower, upper, space)
        predicted, log_std = _location(predictor, pool, rng)
        order = active_ranking(predicted, 10.0 ** log_std, phonon_quantile=0.5)
        kept, new_q, new_total = _simulate_ordered(
            space, pool, order, predicted, rows, lower, upper,
            int(n_simulate), simulate_kwargs, "active",
        )
        rows, quanta, totals, origin = _append(
            rows, quanta, totals, origin, kept, new_q, new_total, "active",
        )
        print("  best so far {:.4g} over {} simulations".format(float(np.min(totals)), len(totals)), flush=True)
        _save_cache(cache, rows, quanta, totals, n_train, origin)
        if kept:
            finetune(
                predictor, rows, quanta, epochs=max(epochs // 2, 10), seed=seed + 100 + step,
                log_every=0, lbfgs_maxiter=lbfgs_maxiter, batch_size=64,
            )
    predictor.save(out / "stochastic.npz")

    train_rows = np.flatnonzero(origin == "train")
    n_ref = 2 if len(train_rows) > 1 and np.any(rows[train_rows[1], -N_FREE_GATES:]) else 1
    latin = train_rows[n_ref:]
    cem = np.flatnonzero((origin == "cem-elite") | (origin == "cem-best"))
    active = np.flatnonzero(origin == "active")
    added = np.concatenate([cem, active]) if len(cem) or len(active) else np.array([], dtype=int)
    plot_i = int(added[np.argmin(totals[added])]) if len(added) else int(latin[np.argmin(totals[latin])])
    design = _unpack(space, rows[plot_i])
    junction_shift, path_shift, gate_shift = _shifts(rows[plot_i], nominal, space)
    from .plotting import plot_best_design, plot_trajectory

    plot_trajectory(design, None, out / "best_path.png")
    plot_best_design(
        design, out / "best_design.png",
        reference=space.nominal_design(), total_quanta=float(totals[plot_i]),
        speed_m_s=float(simulate_kwargs.get("speed_m_s", TRANSPORT_SPEED_M_S)),
    )
    _save_cache(cache, rows, quanta, totals, n_train, origin)
    unit = space.to_unit(rows[latin, :-N_FREE_GATES])
    gate_unit = (rows[latin, -N_FREE_GATES:] - lower[-N_FREE_GATES:]) / (
        upper[-N_FREE_GATES:] - lower[-N_FREE_GATES:]
    )

    def _best(indices):
        if len(indices) == 0:
            return None
        return float(np.min(totals[indices]))

    lines = [
        "training set is a gaussian at the center of each legal range, variance of that range",
        force_line(simulate_kwargs),
        stray_field_line(simulate_kwargs),
        heating_line(simulate_kwargs),
        "start and end height: fixed at 50 um",
        "height controls: seven, from the start to the crossing, return is the mirror",
        "free waveform gates: {} (outbound {} and return {}; center fixed)".format(
            N_FREE_GATES, N_OUTBOUND_GATES, N_FREE_GATES - N_OUTBOUND_GATES
        ),
        "training designs: {}".format(int(n_train)),
        "gaussian varied designs: {}".format(len(latin)),
        "junction unit std: {:.3f}".format(float(unit[:, :8].std())),
        "trajectory unit std: {:.3f}".format(float(unit[:, 8:].std())),
        "waveform unit std: {:.3f}".format(float(gate_unit.std())),
        "nominal total quanta: {:.6g}".format(float(totals[0])),
        "reference waveform quanta: {:.6g}".format(float(totals[1]) if n_ref > 1 else float("nan")),
        "best gaussian total quanta: {:.6g}".format(_best(latin)),
        "CEM rounds: {}".format(int(iterations)),
        "CEM simulations: {}".format(len(cem)),
        "best CEM total quanta: {}".format(
            "{:.6g}".format(_best(cem)) if len(cem) else "none"
        ),
        "active rounds: {}".format(int(active_rounds)),
        "active simulations: {}".format(len(active)),
        "best active total quanta: {}".format(
            "{:.6g}".format(_best(active)) if len(active) else "none"
        ),
        "designs simulated: {}".format(len(totals)),
        "best additional total quanta: {}".format(
            "{:.6g}".format(_best(added)) if len(added) else "none"
        ),
        "best additional quanta: {}".format(
            " ".join("{:.6g}".format(float(v)) for v in quanta[plot_i].reshape(-1))
            if len(added) else "none"
        ),
        "best total quanta, including the training set: {:.6g}".format(float(np.min(totals))),
        "plotted design origin: {}".format(str(origin[plot_i])),
        "junction shift from nominal, unit norm: {:.4g}".format(junction_shift),
        "trajectory shift from nominal, unit norm: {:.4g}".format(path_shift),
        "waveform shift from nominal, gate norm: {:.4g}".format(gate_shift),
        "plotted bend radius s: {:.2f} um".format(design.cross_s * L_SCALE * 1e6),
        "plotted start and end height: 50 um",
        "plotted crossing height: {:.2f} um".format(design.z_cross * L_SCALE * 1e6),
        "plotted height controls: {:.2f} to {:.2f} um".format(
            design.height_z.min() * L_SCALE * 1e6,
            design.height_z.max() * L_SCALE * 1e6,
        ),
    ]
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text)
    print(text, flush=True)
    return {"best": float(np.min(totals)), "nominal": float(totals[0])}
