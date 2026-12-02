"""Integrate one junction and one three-dimensional trajectory.

The ion moves in the RF pseudopotential and in the field of the solved DC
voltage set on the segmented electrodes. Those voltages are least squares for
the target well, held for 100 ns, and the electrode field is evaluated at the
ion. That electrode force is the default transport model. The ideal harmonic
well is only an optional comparison when ``with_ideal`` is set. The stray
field is off unless ``noise_std_Vm`` is set.
"""

from dataclasses import dataclass

import numpy as np

from .constants import (
    FORCE_ELECTRODE_VOLTAGES,
    L_SCALE,
    NOISE_SEEDS,
    NOISE_STD_VM,
    SIM_DT,
    TRANSPORT_SPEED_M_S,
    VOLTAGE_UPDATE_S,
)
from .control import electrode_acceleration, solve_transport_voltages
from .dynamics import hold_steps, integrate, integrate_acceleration, path_directions, path_frame_noise
from .junction import build_junction, path_frequencies
from .trajectory import dynamics_grid


@dataclass
class RunResult:
    """Final heating for one design. Quanta are tangent, normal, vertical."""

    ok: bool
    quanta: np.ndarray
    quanta_ideal: np.ndarray
    peak_quanta: np.ndarray
    noise_max_Vm: np.ndarray
    message: str
    duration_s: float
    length_m: float
    f_trans_MHz: tuple
    z_range: tuple
    n_hold: int
    t_s: np.ndarray | None = None
    ion_xyz_m: np.ndarray | None = None
    well_xyz_m: np.ndarray | None = None
    quanta_t: np.ndarray | None = None


def _fail(message):
    nan3 = np.full(3, np.nan)
    return RunResult(
        ok=False,
        quanta=nan3.reshape(1, 3),
        quanta_ideal=nan3.reshape(1, 3),
        peak_quanta=nan3.reshape(1, 3),
        noise_max_Vm=nan3.reshape(1, 3),
        message=message,
        duration_s=np.nan,
        length_m=np.nan,
        f_trans_MHz=(np.nan, np.nan),
        z_range=(np.nan, np.nan),
        n_hold=0,
    )


def simulation_settings(simulate_kwargs=None):
    """Noise amplitude, force model, and the samples drawn for one design.

    Transport defaults to the electrode field of the solved DC voltages. A
    positive stray field needs ``NOISE_SEEDS`` samples. One sample has no
    variance, so the stochastic network cannot be trained on it.
    """
    kwargs = dict(simulate_kwargs or {})
    kwargs.setdefault("force", FORCE_ELECTRODE_VOLTAGES)
    kwargs.setdefault("noise_std_Vm", NOISE_STD_VM)
    kwargs.setdefault("heating", "end")
    kwargs.setdefault("diabatic", False)
    if kwargs["heating"] not in ("off", "velocity", "end"):
        raise ValueError(
            "heating must be 'off', 'velocity', or 'end'; got {!r}".format(kwargs["heating"])
        )
    if kwargs["force"] != FORCE_ELECTRODE_VOLTAGES:
        raise ValueError(
            "simulation force must be {!r} (solved DC electrode voltages); got {!r}".format(
                FORCE_ELECTRODE_VOLTAGES, kwargs["force"]
            )
        )
    amplitude = float(kwargs["noise_std_Vm"])
    if amplitude < 0.0:
        raise ValueError("noise amplitude must be non-negative")
    if "seeds" in kwargs and kwargs["seeds"] is not None:
        seeds = tuple(int(seed) for seed in kwargs["seeds"])
    elif amplitude == 0.0:
        seeds = (0,)
    else:
        seeds = tuple(int(seed) for seed in NOISE_SEEDS)
    if not seeds:
        raise ValueError("noise seeds are empty")
    if amplitude > 0.0 and len(seeds) < len(NOISE_SEEDS):
        raise ValueError(
            "stray field {:.4g} V/m needs at least {} samples per design "
            "for the stochastic network; got {}".format(amplitude, len(NOISE_SEEDS), len(seeds))
        )
    kwargs["seeds"] = seeds
    return kwargs


def force_line(simulate_kwargs=None):
    """One summary line for the transport force model."""
    force = FORCE_ELECTRODE_VOLTAGES if simulate_kwargs is None else simulate_kwargs.get(
        "force", FORCE_ELECTRODE_VOLTAGES
    )
    if force == FORCE_ELECTRODE_VOLTAGES:
        return "force: solved DC electrode voltages"
    return "force: {}".format(force)


def stray_field_line(simulate_kwargs):
    """One summary line for the stray field actually used."""
    amplitude = float(simulate_kwargs["noise_std_Vm"])
    if amplitude == 0.0:
        return "stray field: off"
    return "stray field: {:.4g} V/m, {} samples per design".format(
        amplitude, len(simulate_kwargs["seeds"])
    )


def heating_line(simulate_kwargs):
    """One summary line for anomalous heating."""
    mode = simulate_kwargs.get("heating", "end")
    if mode == "velocity":
        return "anomalous heating: added to each mode velocity at every step, 300/s at 1.5 MHz, omega^-2"
    if mode == "end":
        return "anomalous heating: accumulated each step and added to the final quanta, 300/s at 1.5 MHz, omega^-2"
    return "anomalous heating: off"


def simulate_design(
    design,
    seeds=(0,),
    speed_m_s=TRANSPORT_SPEED_M_S,
    voltage_update_s=VOLTAGE_UPDATE_S,
    noise_std_Vm=NOISE_STD_VM,
    force=FORCE_ELECTRODE_VOLTAGES,
    with_ideal=False,
    sim_dt=SIM_DT,
    n_geom=120,
    heating="end",
    diabatic=False,
    record=False,
):
    """Final motional quanta for ``design``.

    ``seeds`` each draw an independent stray field. With ``noise_std_Vm`` 0
    the field is omitted and one trajectory is integrated. The default force
    is the electrode field of the solved DC voltages on the segmented
    junction. The default heating accumulates the omega^{-2} quanta and adds
    them at the end of the transport. ``with_ideal`` also integrates the
    harmonic well that follows the path at every step, only as a comparison.
    ``record`` keeps the subsampled ion and well coordinates of the last seed.
    """
    try:
        if heating not in ("off", "velocity", "end"):
            raise ValueError(
                "heating must be 'off', 'velocity', or 'end'; got {!r}".format(heating)
            )
        if force != FORCE_ELECTRODE_VOLTAGES:
            raise ValueError(
                "simulation force must be {!r} (solved DC electrode voltages); got {!r}".format(
                    FORCE_ELECTRODE_VOLTAGES, force
                )
            )
        sampled = dynamics_grid(design, speed_m_s, L_SCALE, sim_dt)
        junction = build_junction(design.junction)
        xyz = sampled["xyz"]
        omega2, f_trans = path_frequencies(junction, xyz, sampled["tau"], n_geom=n_geom)
        directions = path_directions(xyz)
        r0 = xyz * L_SCALE
        n_hold = hold_steps(voltage_update_s, sim_dt)
        solved = solve_transport_voltages(
            junction, xyz, omega2, directions, n_hold, sim_dt=sim_dt, diabatic=diabatic,
        )

        def acceleration(position, hold):
            slot = min(hold // n_hold, len(solved.voltages) - 1)
            return electrode_acceleration(
                junction, solved.voltages[slot], solved.scale, position
            )

        amplitude = float(noise_std_Vm)
        if amplitude < 0.0:
            raise ValueError("noise amplitude must be non-negative")
        seed_list = [int(seed) for seed in seeds]
        if not seed_list:
            raise ValueError("noise seeds are empty")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as err:
        return _fail(str(err))

    quanta = []
    ideal_rows = []
    peaks = []
    noise_max = []
    traces = {}
    try:
        quiet = None
        for seed in seed_list:
            e_path = None if amplitude == 0.0 else path_frame_noise(len(r0), amplitude, seed)
            if amplitude == 0.0 and quiet is not None and not record:
                physical = quiet
            else:
                physical = integrate_acceleration(
                    r0, omega2, directions, n_hold, acceleration, sim_dt=sim_dt, e_path=e_path,
                    heating=heating,
                    record=record,
                )
                if amplitude == 0.0:
                    quiet = physical
            quanta.append(np.array(physical["final_quanta"], copy=True))
            peaks.append(np.array(physical["peak_quanta"], copy=True))
            if e_path is None:
                noise_max.append(np.zeros(3))
            else:
                noise_max.append(np.max(np.abs(e_path), axis=0))
            if with_ideal:
                ideal = integrate(r0, omega2, directions, n_hold=1, sim_dt=sim_dt, e_path=e_path)
                ideal_rows.append(ideal["final_quanta"])
            if not np.isfinite(physical["final_quanta"]).all():
                raise ValueError("heating is not finite")
            if record:
                traces = dict(
                    t_s=physical["t_s"],
                    ion_xyz_m=physical["ion_xyz_m"],
                    well_xyz_m=physical["well_xyz_m"],
                    quanta_t=physical["quanta_t"],
                )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as err:
        return _fail(str(err))

    quanta = np.vstack(quanta)
    peaks = np.vstack(peaks)
    noise_max = np.vstack(noise_max)
    if with_ideal:
        quanta_ideal = np.vstack(ideal_rows)
    else:
        quanta_ideal = np.full_like(quanta, np.nan)
    return RunResult(
        ok=True,
        quanta=quanta,
        quanta_ideal=quanta_ideal,
        peak_quanta=peaks,
        noise_max_Vm=noise_max,
        message="",
        duration_s=float(sampled["duration_s"]),
        length_m=float(sampled["length_m"]),
        f_trans_MHz=(float(f_trans.min() / 1e6), float(f_trans.max() / 1e6)),
        z_range=(float(xyz[:, 2].min()), float(xyz[:, 2].max())),
        n_hold=n_hold,
        **traces,
    )


def total_heating(quanta):
    """Mean over noise seeds of the sum of the three final quanta."""
    summed = np.sum(np.asarray(quanta, dtype=float), axis=-1)
    return np.mean(summed, axis=-1)


def _simulate_vector(payload):
    """One design vector. Imported names stay local so worker processes start cleanly."""
    vector, seeds, simulate_kwargs = payload
    from .design import DesignSpace

    design = DesignSpace().unpack(vector)
    return simulate_design(design, seeds=seeds, **simulate_kwargs)


def simulate_vectors(vectors, seeds, workers=1, **simulate_kwargs):
    """Simulate design vectors in sample order.

    Inside a step from ``scripts/mehta.sbatch``, the SLURM tasks split the
    batch. Otherwise ``workers`` above 1 gives each design its own process.
    Results stay in the same order as ``vectors``.
    """
    from .parallel import in_step, map_designs

    vectors = [np.asarray(vector, dtype=float) for vector in vectors]
    if in_step() and len(vectors) > 1:
        return map_designs(vectors, seeds, simulate_kwargs)
    payloads = [
        (vector, tuple(int(seed) for seed in seeds), dict(simulate_kwargs))
        for vector in vectors
    ]
    if len(payloads) <= 1 or int(workers) <= 1:
        return [_simulate_vector(item) for item in payloads]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    n_workers = min(int(workers), len(payloads))
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=context) as pool:
        return list(pool.map(_simulate_vector, payloads))
