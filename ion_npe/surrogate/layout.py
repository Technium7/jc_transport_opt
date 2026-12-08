"""Tokens and bounds for the current 24-parameter joint design.

Order, matching ``DesignSpace.pack`` plus eight waveform gates:

- 8 junction controls
- bend radius ``cross_s``
- 7 height controls ``h0_z`` ... ``h6_z``
- 8 waveform-gate offsets (outbound ``g0``…``g3``, return ``g4``…``g7``)

``(a, b)`` is fixed at ``(3, 1.5)`` and is not a coordinate. Height stations
are equal steps of inbound arc length. ``h0_z`` is the first station after
the fixed 50 um start, and ``h6_z`` is the crossing. Gate positions are the
nominal normalized times of the eight stored spline gates; the center gate
stays at mid-path. ``free_mid_time`` appends ``t_mid`` and makes the vector
25 parameters. The default remains 24.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ion_npe.design import (
    DesignSpace,
    N_FREE_GATES,
    N_HEIGHT,
    N_OUTBOUND_GATES,
    N_RETURN_GATES,
    N_TIME_GATES,
)
from ion_npe.model import LOG_FLOOR
from ion_npe.trajectory import T_MID_MAX, T_MID_MIN, height_fractions

# Same limit as ion_npe.joint.GATE_LIMIT. Kept here so this module does not
# import the simulator or the electrode package.
GATE_LIMIT = 0.10
LOG_EPS = float(LOG_FLOOR)
E_REF_DEFAULT = 10.0

GROUP_JUNCTION = "junction"
GROUP_TRAJECTORY = "trajectory"
GROUP_WAVEFORM = "waveform"
GROUP_FIELD = "field"
GROUP_CLS = "cls"


@dataclass(frozen=True)
class TokenSpec:
    name: str
    group: str
    column: int
    position: float


def legal_bounds(free_mid_time=False):
    """Physical box of one joint vector, shape ``(24,)`` or ``(25,)``."""
    space = DesignSpace()
    lower = np.concatenate([space.lower, np.full(N_FREE_GATES, -GATE_LIMIT)])
    upper = np.concatenate([space.upper, np.full(N_FREE_GATES, GATE_LIMIT)])
    if free_mid_time:
        lower = np.concatenate([lower, [T_MID_MIN]])
        upper = np.concatenate([upper, [T_MID_MAX]])
    return lower.astype(np.float64), upper.astype(np.float64)


def joint_dim(free_mid_time=False):
    extra = 1 if free_mid_time else 0
    return int(DesignSpace().dim + N_FREE_GATES + extra)


JOINT_DIM = int(DesignSpace().dim + N_FREE_GATES)
LEGACY_JOINT_DIM = int(DesignSpace().dim + N_OUTBOUND_GATES)


def joint_names(free_mid_time=False):
    space = DesignSpace()
    names = tuple(space.names) + tuple("g{}".format(i) for i in range(N_FREE_GATES))
    if free_mid_time:
        names = names + ("t_mid",)
    return names


def height_positions():
    """Arc-length fraction of each free height. The start itself is not free."""
    stations = np.asarray(height_fractions(None), dtype=np.float64)
    if stations.size != N_HEIGHT + 1:
        raise RuntimeError("height stations must be the start plus {} controls".format(N_HEIGHT))
    return stations[1:]


def gate_positions():
    """Normalized time of each stored gate. The center gate is omitted."""
    knots = np.linspace(0.0, 1.0, int(N_TIME_GATES) + 1)
    interior = knots[1:-1]
    return np.concatenate([interior[:N_OUTBOUND_GATES], interior[N_OUTBOUND_GATES + 1:]]).astype(
        np.float64
    )


def pad_legacy_joint_rows(rows):
    """Expand 20-parameter (4-gate) rows to the current 24-parameter vector."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if rows.shape[1] in (JOINT_DIM, JOINT_DIM + 1):
        return rows
    space_dim = DesignSpace().dim
    if rows.shape[1] == LEGACY_JOINT_DIM:
        outbound = rows[:, space_dim:]
        return np.concatenate([rows[:, :space_dim], outbound, -outbound[:, ::-1]], axis=1)
    raise ValueError(
        "joint rows have width {}; expected {} or {}".format(
            rows.shape[1], LEGACY_JOINT_DIM, JOINT_DIM
        )
    )


def pad_legacy_bounds(lower, upper):
    """Expand 20-parameter gate bounds. Return-gate limits stay at GATE_LIMIT."""
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    if lower.size != upper.size:
        raise ValueError("lower and upper bounds have different widths")
    if lower.size == JOINT_DIM:
        return lower, upper
    if lower.size == LEGACY_JOINT_DIM:
        extra_lo = np.full(N_RETURN_GATES, -GATE_LIMIT, dtype=np.float64)
        extra_hi = np.full(N_RETURN_GATES, GATE_LIMIT, dtype=np.float64)
        return np.concatenate([lower, extra_lo]), np.concatenate([upper, extra_hi])
    raise ValueError(
        "bounds have width {}; expected {} or {}".format(lower.size, LEGACY_JOINT_DIM, JOINT_DIM)
    )


def joint_tokens(free_mid_time=False):
    """One token per joint coordinate, in vector order."""
    names = joint_names(free_mid_time=free_mid_time)
    if len(names) != joint_dim(free_mid_time=free_mid_time):
        raise RuntimeError("joint names and dimension disagree")
    heights = height_positions()
    gates = gate_positions()
    tokens = []
    n_height = 0
    n_gate = 0
    for column, name in enumerate(names):
        if column < 8:
            group = GROUP_JUNCTION
            position = 0.0
        elif name == "cross_s":
            group = GROUP_TRAJECTORY
            position = 1.0
        elif name.endswith("_z"):
            group = GROUP_TRAJECTORY
            position = float(heights[n_height])
            n_height += 1
        elif name == "t_mid":
            group = GROUP_WAVEFORM
            position = 0.5
        else:
            group = GROUP_WAVEFORM
            position = float(gates[n_gate])
            n_gate += 1
        tokens.append(TokenSpec(name, group, column, position))
    if n_height != N_HEIGHT or n_gate != N_FREE_GATES:
        raise RuntimeError("joint tokenization did not consume the height and gate blocks")
    return tuple(tokens)


def normalize_design(design, lower, upper):
    """Map each coordinate from its physical box onto ``[-1, 1]``."""
    design = np.asarray(design, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    span = np.maximum(upper - lower, 1e-8)
    return (2.0 * (design - lower) / span - 1.0).astype(np.float32)


def field_features(sigma, e_ref=E_REF_DEFAULT):
    """``[log(1 + sigma/E_ref), (sigma/E_ref)^2]``. Zero field is the zero vector.

    The square is a linear-response feature. The network is not constrained
    to increase heating with field strength.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    if np.any(sigma < 0.0):
        raise ValueError("stray-field amplitude must be non-negative")
    e_ref = float(e_ref)
    if e_ref <= 0.0:
        raise ValueError("E_ref must be positive")
    ratio = sigma / e_ref
    feat = np.stack([np.log1p(ratio), ratio ** 2], axis=-1)
    return feat.astype(np.float32)


def quanta_to_log(quanta, eps=LOG_EPS):
    """``log10(n + eps)`` for finite, non-negative quanta. Invalid entries stay NaN."""
    quanta = np.asarray(quanta, dtype=np.float64)
    out = np.full(quanta.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(quanta) & (quanta >= 0.0)
    out[ok] = np.log10(quanta[ok] + float(eps))
    return out


def log_to_quanta(log_quanta, eps=LOG_EPS):
    """Inverse of :func:`quanta_to_log`. Negative results are clipped to zero."""
    raw = np.power(10.0, np.asarray(log_quanta, dtype=np.float64)) - float(eps)
    return np.maximum(raw, 0.0)
