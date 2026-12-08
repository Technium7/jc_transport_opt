"""Three-dimensional transport path and the time law that moves along it.

The ion starts at ``(x_start, 0, 50 um)`` and ends at the reflection of that
point, also at 50 um. Seven height controls run from just after the start to
the crossing, equally spaced in arc length and independent of the waveform.
The last one is the crossing. The return copies those heights in reverse. The arm ``(x, y)``
stays on the developed path. The bend radius ``cross_s`` fixes the bend
``(x, y)``. ``z`` is taken from the height controls. It is not solved from a
height model.
"""

import numpy as np
from scipy.interpolate import BSpline, CubicSpline

from .constants import HEIGHT_CAP_M, ION_HEIGHT, L_SCALE
from .design import N_HEIGHT, N_OUTBOUND_GATES, N_RETURN_GATES, N_TIME_GATES, TransportDesign


def generate_knot_vector(num_ctrlpts, degree=3):
    """Open uniform knot vector, matching the developed spline code."""
    n = num_ctrlpts - 1
    knots = [0.0] * (degree + 1)
    middle = [i / (n - degree + 1) for i in range(1, n - degree + 1)]
    knots.extend(middle)
    knots.extend([1.0] * (degree + 1))
    return np.asarray(knots, dtype=float)

MIRROR_ANGLE = 2.0 * np.pi / 3.0
MIRROR_HAT = np.array([np.cos(MIRROR_ANGLE), np.sin(MIRROR_ANGLE)])
NORMAL_HAT = np.array([
    np.cos(MIRROR_ANGLE - 0.5 * np.pi),
    np.sin(MIRROR_ANGLE - 0.5 * np.pi),
])


def reflect_xy(points):
    """Reflect xy points across the line through the origin at +120 degrees."""
    points = np.asarray(points, dtype=float)
    proj = np.sum(points * MIRROR_HAT, axis=-1, keepdims=True)
    return 2.0 * proj * MIRROR_HAT - points


def end_point(x_start):
    """Image of the inbound start. The outbound leg finishes here."""
    return reflect_xy(np.array([x_start, 0.0]))


def _rho(x, a, b):
    zeta = np.exp(a * b * (2.0 * x - 1.0))
    w = (zeta - 1j * np.exp(-a)) / (zeta - 1j * np.exp(a))
    return np.log(np.abs(w))


def profile_func(x, a, b):
    """Smooth step from 0 at x = 0 to 1 at x = 1."""
    return (_rho(x, a, b) - _rho(0.0, a, b)) / (_rho(1.0, a, b) - _rho(0.0, a, b))


def _spline_basis(tau):
    tau = float(tau)
    return np.array([1.0, tau, tau ** 2, tau ** 3, tau ** 4], dtype=float)


def _spline_dbasis(tau):
    tau = float(tau)
    return np.array([0.0, 1.0, 2.0 * tau, 3.0 * tau ** 2, 4.0 * tau ** 3], dtype=float)


def _spline_ddbasis(tau):
    tau = float(tau)
    return np.array([0.0, 0.0, 2.0, 6.0 * tau, 12.0 * tau ** 2], dtype=float)


def _block_diag(blocks):
    size = sum(block.shape[0] for block in blocks)
    out = np.zeros((size, size))
    start = 0
    for block in blocks:
        k = block.shape[0]
        out[start:start + k, start:start + k] = block
        start += k
    return out


def _solve_spline_1d(x0, gates, dt):
    """Quartic coefficients. Position matches the gates.

    Velocity and acceleration are zero at both ends. Interior knots match
    position, velocity, and acceleration. A cubic cannot meet the gate
    positions together with those end conditions and continuous acceleration,
    so each piece is one degree higher. The remaining freedom minimizes the
    integrated squared acceleration.
    """
    n_segments = len(dt)
    n_coeffs = 5 * n_segments

    def segment_row(index, basis):
        row = np.zeros(n_coeffs)
        row[5 * index:5 * index + 5] = basis
        return row

    rows = [segment_row(0, _spline_basis(0.0))]
    rhs = [float(x0)]
    rows.append(segment_row(0, _spline_dbasis(0.0)))
    rhs.append(0.0)
    rows.append(segment_row(0, _spline_ddbasis(0.0)))
    rhs.append(0.0)
    rows.append(segment_row(n_segments - 1, _spline_dbasis(dt[-1])))
    rhs.append(0.0)
    rows.append(segment_row(n_segments - 1, _spline_ddbasis(dt[-1])))
    rhs.append(0.0)
    for i in range(n_segments):
        rows.append(segment_row(i, _spline_basis(dt[i])))
        rhs.append(float(gates[i]))
    for i in range(n_segments - 1):
        rows.append(
            segment_row(i, _spline_basis(dt[i])) - segment_row(i + 1, _spline_basis(0.0))
        )
        rhs.append(0.0)
        rows.append(
            segment_row(i, _spline_dbasis(dt[i]))
            - segment_row(i + 1, _spline_dbasis(0.0))
        )
        rhs.append(0.0)
        rows.append(
            segment_row(i, _spline_ddbasis(dt[i]))
            - segment_row(i + 1, _spline_ddbasis(0.0))
        )
        rhs.append(0.0)
    constraint = np.stack(rows)
    target = np.asarray(rhs, dtype=float)
    blocks = []
    for duration in dt:
        t = float(duration)
        blocks.append(np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0 * t, 6.0 * t ** 2, 8.0 * t ** 3],
            [0.0, 0.0, 6.0 * t ** 2, 12.0 * t ** 3, 18.0 * t ** 4],
            [0.0, 0.0, 8.0 * t ** 3, 18.0 * t ** 4, (144.0 / 5.0) * t ** 5],
        ]))
    cost = _block_diag(blocks)
    n_constraints = constraint.shape[0]
    kkt = np.block([
        [2.0 * cost, constraint.T],
        [constraint, np.zeros((n_constraints, n_constraints))],
    ])
    kkt_rhs = np.concatenate([np.zeros(n_coeffs), target])
    return np.linalg.solve(kkt, kkt_rhs)[:n_coeffs]


def _eval_spline_1d(coeffs, times, dt):
    times = np.asarray(times, dtype=float)
    cumulative = np.cumsum(dt)
    segment = np.clip(np.searchsorted(cumulative, times, side="right"), 0, len(dt) - 1)
    starts = np.concatenate([[0.0], cumulative[:-1]])
    local = times - starts[segment]
    values = np.empty(times.shape)
    for i in range(len(dt)):
        chosen = segment == i
        if not np.any(chosen):
            continue
        c0, c1, c2, c3, c4 = coeffs[5 * i:5 * i + 5]
        t = local[chosen]
        values[chosen] = c0 + c1 * t + c2 * t * t + c3 * t ** 3 + c4 * t ** 4
    return values


# The mirrored return puts the junction crossing at half the round-trip
# parameter length. A free mid time may move the gate's clock time, but the
# sample stays on this arc fraction.
CROSSING_ARC_FRACTION = 0.5
T_MID_DEFAULT = 0.5
T_MID_MIN = 0.35
T_MID_MAX = 0.65


def crossing_arc_fraction(design):
    """Arc-length fraction of the junction crossing on one round trip.

    The outbound half is the inbound path and the return is its reflection,
    so the crossing is half the parameter length even when the arm and the
    bend have different lengths. The fraction is of that parameter, which is
    also the 3D arc length when the height is constant.
    """
    inbound, _ctrl = make_inbound(design)
    total = 2.0 * inbound.length
    if total <= 0.0:
        raise ValueError("transport path has zero length")
    return float(inbound.length / total)


def waveform_knots(n_gates=10, t_mid=T_MID_DEFAULT):
    """Normalized times of the waveform knots, including both ends.

    The default is uniform. A mid time other than one half spaces ``g0``–``g3``
    evenly on ``[0, t_mid]`` and ``g4``–``g7`` evenly on ``[t_mid, 1]``. The
    center knot is ``t_mid``. Other gate counts stay uniform.
    """
    n_gates = int(n_gates)
    t_mid = float(T_MID_DEFAULT if t_mid is None else t_mid)
    if n_gates != N_TIME_GATES or abs(t_mid - T_MID_DEFAULT) <= 1e-15:
        return np.linspace(0.0, 1.0, n_gates + 1)
    if not 0.0 < t_mid < 1.0:
        raise ValueError("mid-gate time must lie strictly between 0 and 1")
    outbound = np.linspace(0.0, t_mid, N_OUTBOUND_GATES + 2)
    returning = np.linspace(t_mid, 1.0, N_RETURN_GATES + 2)
    return np.concatenate([outbound, returning[1:]])


def time_gate_samples(curves, n_gates=10, gate_offsets=None, t_mid=T_MID_DEFAULT, crossing_fraction=None):
    """Arc-fraction samples of the transport waveform, including the fixed ends.

    ``gate_offsets`` moves the interior samples, the same freedom as the
    intermediate gates in the straight-line transport search. The ends stay
    at 0 and 1. The spline leaves and arrives at rest with zero acceleration,
    and acceleration is continuous at every interior gate. The interior gates
    are equally spaced and one sits at mid-path unless ``t_mid`` moves that
    center time. A symmetric waveform uses the five gates from the start
    through that center. The center offset stays at zero, and the gates after
    it mirror the first four. When the center time moves, its sample stays at
    the junction crossing instead of following the nominal profile.
    """
    a, b = curves
    knots = waveform_knots(n_gates, t_mid)
    samples = np.real(profile_func(knots, a, b)).astype(float).copy()
    if gate_offsets is not None:
        offsets = np.asarray(gate_offsets, dtype=float).reshape(-1)
        if offsets.size != int(n_gates) - 1:
            raise ValueError(
                "gate offsets must have length {}, one per interior time gate".format(
                    int(n_gates) - 1
                )
            )
        samples[1:-1] = samples[1:-1] + offsets
    if int(n_gates) == N_TIME_GATES and abs(float(t_mid) - T_MID_DEFAULT) > 1e-12:
        mid = 1 + N_OUTBOUND_GATES
        fraction = CROSSING_ARC_FRACTION if crossing_fraction is None else float(crossing_fraction)
        samples[mid] = fraction
    return knots, samples


def one_sided_time_gates(curves, n_gates=10, gate_offsets=None, t_mid=T_MID_DEFAULT, crossing_fraction=None):
    """Interior gates on the first half, including the center gate.

    Returns ``(tau, arc fraction)``. The last gate is at mid-path. Gates on
    the return half are omitted; use ``interior_time_gates`` when the return
    offsets are independent of the outbound half.
    """
    knots, samples = time_gate_samples(curves, n_gates, gate_offsets, t_mid, crossing_fraction)
    center = 1 + (samples.size - 2) // 2
    return knots[1:center + 1], samples[1:center + 1]


def interior_time_gates(curves, n_gates=10, gate_offsets=None, t_mid=T_MID_DEFAULT, crossing_fraction=None):
    """All interior waveform gates: outbound, center, and return.

    Returns ``(tau, arc fraction)``. Ends stay at 0 and 1 and are omitted.
    """
    knots, samples = time_gate_samples(curves, n_gates, gate_offsets, t_mid, crossing_fraction)
    return knots[1:-1], samples[1:-1]


def interior_time_gate_labels(n_interior):
    """Names for the interior spline gates, matching the stored g0–g7 vector."""
    n_interior = int(n_interior)
    labels = []
    for index in range(n_interior):
        if index < N_OUTBOUND_GATES:
            labels.append("g{}".format(index))
        elif index == N_OUTBOUND_GATES and n_interior == N_OUTBOUND_GATES + 1 + N_RETURN_GATES:
            labels.append("mid")
        elif n_interior == N_OUTBOUND_GATES + 1 + N_RETURN_GATES:
            labels.append("g{}".format(index - 1))
        else:
            labels.append("g{}".format(index))
    return labels


def s_of_tau(tau, curves, n_gates=10, gate_offsets=None, t_mid=T_MID_DEFAULT, crossing_fraction=None):
    """Arc-length fraction versus tau.

    Velocity and acceleration are zero at tau = 0 and tau = 1. Acceleration
    is continuous at every interior gate. ``t_mid`` is the center knot. The
    default of one half keeps the uniform knots.
    """
    knots, samples = time_gate_samples(
        curves, n_gates, gate_offsets, t_mid, crossing_fraction,
    )
    dt = np.diff(knots)
    coeffs = _solve_spline_1d(samples[0], samples[1:], dt)
    return _eval_spline_1d(coeffs, tau, dt)


def _require_design(design):
    if not isinstance(design, TransportDesign):
        raise TypeError("expected a TransportDesign")


def arm_polygon(design):
    """Clamped controls of the inbound arm.

    The path leaves the start at 50 um, tangent to the arm, and the end of the
    round trip returns to 50 um. It arrives at the bend entrance at
    ``z_bend``, with a flat vertical tangent. The arm controls keep the
    developed ``(x, y)`` and use the searched heights.
    """
    _require_design(design)
    start = np.array([design.x_start, 0.0, design.z_arm])
    depart = np.array([design.x_start + design.arm_handle, 0.0, design.z_arm])
    arrive = np.array([design.bend_x - design.arm_handle, 0.0, design.z_bend])
    join = np.array([design.bend_x, 0.0, design.z_bend])
    return np.vstack([start, depart, design.arm_xyz, arrive, join])


def control_polygon(design):
    """Clamped ``(x, y, z)`` controls of the inbound bend.

    The curve leaves the arm at ``z_bend`` and arrives at ``z_cross``.
    ``handle`` sets the tangent on the arm. ``end_handle`` is shorter, so the
    two squares at the crossing continue the tightening of the free controls.
    Interior ``(x, y)`` is the tangent-matched bend at radius ``cross_s``.
    Those coordinates stay on that curve. The crossing stays on the +120
    degree line so the return path is its reflection.
    """
    _require_design(design)
    p_cross_xy = design.cross_s * MIRROR_HAT
    p0 = np.array([design.bend_x, 0.0, design.z_bend])
    p1 = np.array([design.bend_x + design.handle, 0.0, design.z_bend])
    p_cross = np.array([p_cross_xy[0], p_cross_xy[1], design.z_cross])
    p_prev = np.array([
        p_cross_xy[0] - design.end_handle * NORMAL_HAT[0],
        p_cross_xy[1] - design.end_handle * NORMAL_HAT[1],
        design.z_cross,
    ])
    return np.vstack([p0, p1, design.interior_xyz, p_prev, p_cross])


def clamped_spline(ctrl, n_sample=500):
    """Cubic B-spline of ``ctrl`` as a function of arc length, and its length."""
    ctrl = np.asarray(ctrl, dtype=float)
    if float(np.max(np.ptp(ctrl[:, :2], axis=0))) <= 1e-12:
        point = np.array([ctrl[0, 0], ctrl[0, 1], float(np.mean(ctrl[:, 2]))])

        def at_point(distance):
            distance = np.asarray(distance, dtype=float)
            return np.broadcast_to(point, np.shape(distance) + (3,)).copy()

        return at_point, 0.0
    degree = 3
    knots = generate_knot_vector(len(ctrl), degree)
    splines = [BSpline(knots, ctrl[:, k], degree) for k in range(ctrl.shape[1])]
    u = np.linspace(0.0, 1.0, n_sample)
    pts = np.column_stack([spline(u) for spline in splines])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    return CubicSpline(arc, pts), float(arc[-1])


class InboundPath:
    """Straight arm from the start, then the junction bend."""

    def __init__(self, arm_of_s, arm_length, bend_of_s, bend_length):
        self.arm_of_s = arm_of_s
        self.arm_length = float(arm_length)
        self.bend_of_s = bend_of_s
        self.bend_length = float(bend_length)

    @property
    def length(self):
        return self.arm_length + self.bend_length

    def points(self, distance):
        distance = np.asarray(distance, dtype=float)
        out = np.empty(distance.shape + (3,))
        on_arm = distance <= self.arm_length
        out[on_arm] = self.arm_of_s(np.clip(distance[on_arm], 0.0, self.arm_length))
        if self.bend_length > 0.0:
            out[~on_arm] = self.bend_of_s(
                np.clip(distance[~on_arm] - self.arm_length, 0.0, self.bend_length)
            )
        elif np.any(~on_arm):
            out[~on_arm] = self.arm_of_s(self.arm_length)
        return out


def make_inbound(design):
    """Inbound geometry. The arm and the bend are separate clamped splines."""
    arm = arm_polygon(design)
    bend = control_polygon(design)
    arm_of_s, arm_length = clamped_spline(arm)
    bend_of_s, bend_length = clamped_spline(bend)
    return InboundPath(arm_of_s, arm_length, bend_of_s, bend_length), bend


def height_fractions(design):
    """Where the seven height controls sit between the start and the crossing.

    The stations are equal steps of inbound arc length. They do not follow the
    transport waveform, so a change in ``(a, b)`` or the time gates does not
    move them. The first fraction is the start and the last is the crossing.
    """
    del design
    return np.linspace(0.0, 1.0, N_HEIGHT + 1)


def inbound_height(design, fraction):
    """Ion height on the way to the crossing.

    ``fraction`` 0 is the start and is fixed at 50 um. The seven entries of
    ``height_z`` sit at equal steps of inbound arc length, and the last one is
    the crossing. The return trip uses the same function on the way back.
    """
    fraction = np.clip(np.asarray(fraction, dtype=float), 0.0, 1.0)
    stations = height_fractions(design)
    values = np.concatenate([
        [ION_HEIGHT],
        np.asarray(design.height_z, dtype=float).reshape(N_HEIGHT),
    ])
    return CubicSpline(stations, values, bc_type="natural")(fraction)


def _round_trip_at(inbound, design, distance_dimless):
    """Points at dimensionless distances along the round trip."""
    total = 2.0 * inbound.length
    distance = np.asarray(distance_dimless, dtype=float)
    on_outbound = distance > inbound.length
    inbound_s = np.where(on_outbound, total - distance, distance)
    xyz = inbound.points(inbound_s)
    xyz = np.array(xyz, copy=True)
    xyz[on_outbound, :2] = reflect_xy(xyz[on_outbound, :2])
    if inbound.length > 0.0:
        xyz[:, 2] = inbound_height(design, inbound_s / inbound.length)
    return xyz


def controls_stay_ordered(design):
    """Arm and bend control x both increase, so neither polygon folds."""
    arm_ordered = np.all(np.diff(arm_polygon(design)[:, 0]) > 1e-4)
    bend_ordered = np.all(np.diff(control_polygon(design)[:, 0]) > 1e-4)
    return bool(arm_ordered and bend_ordered)


def round_trip_arc(design, n=1201):
    """Parameter distance and 3D arc length of one round trip.

    Both arrays are dimensionless trap heights. Parameter 0 is the start and
    half the parameter range is the crossing. The arc length includes the
    height variation, so it is the distance drawn on the height plot.
    """
    inbound, _ctrl = make_inbound(design)
    path = path_geometry(design, n=int(n))
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(step)])
    parameter = np.linspace(0.0, 2.0 * inbound.length, path.shape[0])
    return parameter, arc


def height_within_cap(design, n=241):
    """The ion stays within 15 um of the 50 um height along the whole path."""
    path = path_geometry(design, n=int(n))
    deviation_m = float(np.max(np.abs(path[:, 2] - ION_HEIGHT))) * L_SCALE
    return deviation_m <= HEIGHT_CAP_M + 1e-9


def path_geometry(design, n=601):
    """Round-trip samples spaced uniformly in arc length. Shape ``(n, 3)``."""
    inbound, _ctrl = make_inbound(design)
    if inbound.length <= 0.0:
        raise ValueError("transport path has zero length")
    distance = np.linspace(0.0, 2.0 * inbound.length, int(n))
    return _round_trip_at(inbound, design, distance)


def dynamics_grid(design, speed_m_s, l_scale, sim_dt):
    """Round trip on the integration grid.

    Duration is path length / ``speed_m_s``. The outbound half is the inbound
    path reflected across +120 degrees. Height is not reflected.
    """
    if speed_m_s <= 0.0:
        raise ValueError("transport speed must be positive")
    inbound, ctrl = make_inbound(design)
    length_dimless = 2.0 * inbound.length
    if length_dimless <= 0.0:
        raise ValueError("transport path has zero length")
    length_m = length_dimless * l_scale
    n_steps = max(int(round(length_m / speed_m_s / sim_dt)), 1)
    tau = np.arange(n_steps + 1) / float(n_steps)
    crossing = float(inbound.length / length_dimless)
    s_prof = s_of_tau(
        tau, design.curves, design.n_time_gates, design.gate_offsets,
        design.t_mid, crossing,
    )
    xyz = _round_trip_at(inbound, design, s_prof * length_dimless)
    return {
        "xyz": xyz,
        "tau": tau,
        "n_steps": n_steps,
        "length_m": length_m,
        "duration_s": n_steps * sim_dt,
        "controls": ctrl,
    }
