"""Command line for simulation, training, and co-optimization.

From the project directory, with the trapsim environment:

    python -m ion_npe simulate
    python -m ion_npe collect -n 40 -o data/train.npz
    python -m ion_npe train -d data/train.npz -o data/models
    python -m ion_npe optimize -d data/train.npz -m data/models/stochastic.npz
    python -m ion_npe study -o outputs/study
    python -m ion_npe joint -o outputs/joint
    python -m ion_npe nearby -o outputs/nearby
    python -m ion_npe schedule -o outputs/schedule
    python -m ion_npe demo

On the G2 mehta partition, submit from the project directory:

    sbatch cluster/run.sbatch collect -n 400 -o data/train.npz
    sbatch --nodes=1 --ntasks=1 cluster/run.sbatch train -d data/train.npz -o data/models
    sbatch cluster/run.sbatch optimize -d data/train.npz -m data/models/stochastic.npz

Or one allocation for all three: ``sbatch cluster/pipeline.sbatch``.
``study``, ``joint``, and ``nearby`` go through ``cluster/run.sbatch`` as well.
The default request is 10 nodes at 4G each (40G). The cap is 16 nodes and 128G.
"""

import argparse
from pathlib import Path

import numpy as np

from .cem import cooptimize
from .constants import L_SCALE, NOISE_SEEDS, NOISE_STD_VM, SIM_DT, TRANSPORT_SPEED_M_S, VOLTAGE_UPDATE_S
from .dataset import Dataset, collect_dataset
from .design import DesignSpace
from .demo import run_demo
from .joint import (
    collect_independent_return,
    collect_noise_sweep,
    collect_variable_height,
    optimize_joint,
)
from .local import optimize_local
from .pathopt import optimize_trajectory
from .plotting import plot_archive_winner, plot_trajectory
from .schedule import optimize_schedule
from .simulate import simulate_design, total_heating
from .study import run_study
from .train import train_predictor
from .trajectory import path_geometry


def _fmt(values):
    return ", ".join("{:.4g}".format(float(v)) for v in np.asarray(values).reshape(-1))


def _add_physics(parser):
    parser.add_argument("--speed", type=float, default=TRANSPORT_SPEED_M_S, help="transport speed, m/s")
    parser.add_argument("--voltage-ns", type=float, default=VOLTAGE_UPDATE_S * 1e9, help="DC update hold, nanoseconds")
    parser.add_argument("--noise", type=float, default=NOISE_STD_VM, help="stray-field amplitude std, V/m")
    parser.add_argument(
        "--heating",
        choices=("off", "velocity", "end"),
        default="end",
        help="anomalous heating: add the accumulated quanta at the end (default), kick each mode velocity every step, or off",
    )
    parser.add_argument(
        "--diabatic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="fit the DC gradient to the waveform acceleration and keep the Hessian. Default is the adiabatic well (zero gradient)",
    )


def _physics(args):
    return {
        "speed_m_s": args.speed,
        "voltage_update_s": args.voltage_ns * 1e-9,
        "noise_std_Vm": args.noise,
        "heating": args.heating,
        "diabatic": bool(getattr(args, "diabatic", False)),
    }


def _cmd_simulate(args):
    space = DesignSpace()
    design = space.nominal_design()
    if args.z_controls is not None:
        heights = np.asarray(args.z_controls, dtype=float)
        if heights.size != len(design.interior_z):
            raise SystemExit(
                "--z-controls needs {} heights, one per bend control".format(
                    len(design.interior_z)
                )
            )
        design.interior_z = heights
    if args.cross_s is not None:
        design.cross_s = float(args.cross_s)
    seeds = tuple(args.seeds)
    result = simulate_design(design, seeds=seeds, with_ideal=True, **_physics(args))
    if not result.ok:
        raise SystemExit(result.message)
    print("length {:.2f} um, duration {:.2f} us, hold {:.4g} ns".format(
        result.length_m * 1e6,
        result.duration_s * 1e6,
        result.n_hold * SIM_DT * 1e9,
    ))
    print("start and end height fixed at 50 um")
    print("bend entrance {:.2f} um, crossing height {:.2f} um".format(
        design.z_bend * L_SCALE * 1e6, design.z_cross * L_SCALE * 1e6
    ))
    print("path z {:.2f} to {:.2f} um".format(
        result.z_range[0] * L_SCALE * 1e6, result.z_range[1] * L_SCALE * 1e6
    ))
    print("bend radius s {:.2f} um".format(design.cross_s * L_SCALE * 1e6))
    print("bend controls (xy fixed by s, z in um):")
    for index, (height, point) in enumerate(zip(design.interior_z, design.interior_xyz)):
        print("  c{}  z={:.2f}  xy=({:.3f}, {:.3f})".format(
            index, height * L_SCALE * 1e6, point[0], point[1],
        ))
    print("transverse frequency {:.3f} to {:.3f} MHz".format(*result.f_trans_MHz))
    for index, seed in enumerate(seeds):
        print("seed {}  physical final quanta: {}".format(seed, _fmt(result.quanta[index])))
        print("         ideal final quanta:     {}".format(_fmt(result.quanta_ideal[index])))
        print("         peak physical quanta:   {}".format(_fmt(result.peak_quanta[index])))
        print("         noise max V/m:          {}".format(_fmt(result.noise_max_Vm[index])))
    print("mean physical total quanta: {:.6g}".format(float(total_heating(result.quanta))))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        plot_trajectory(design, path_geometry(design), out)
        print("wrote {}".format(out))


def _cmd_plot_winner(args):
    written = plot_archive_winner(
        args.archive,
        args.out,
        index=args.index,
        seed=args.seed,
        simulate=not args.skip_simulate,
    )
    for path in written:
        print("wrote {}".format(path))


def _cmd_collect_joint(args):
    collect_independent_return(
        args.out,
        args.source,
        include=tuple(args.include or ()),
        n_per_row=args.n_per_row,
        seed=args.seed,
        simulate_kwargs=_physics(args),
        fix_height=args.fix_height,
        limit=args.limit,
        free_mid_time=args.free_mid_time,
        symmetric_waveform=args.symmetric_waveform,
    )


def _cmd_collect_height(args):
    collect_variable_height(
        args.out,
        args.source,
        include=tuple(args.include or ()),
        n=args.n,
        seed=args.seed,
        height_cap_m=args.height_cap_um * 1e-6,
        simulate_kwargs=_physics(args),
    )


def _cmd_collect(args):
    dataset = collect_dataset(
        args.n,
        seeds=tuple(args.seeds),
        fraction=args.fraction,
        seed=args.seed,
        **_physics(args),
    )
    dataset.save(args.out)
    print("wrote {} designs to {}".format(len(dataset), args.out))


def _cmd_train(args):
    dataset = Dataset.load(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mask = dataset.successful()
    kinds = ("deterministic", "stochastic") if args.kind == "both" else (args.kind,)
    for kind in kinds:
        print("training {}".format(kind), flush=True)
        model, _history = train_predictor(
            dataset.x[mask],
            dataset.quanta[mask],
            kind=kind,
            hidden=args.hidden,
            epochs=args.epochs,
            seed=args.seed,
            noise_samples=args.noise_samples,
            lbfgs_maxiter=args.lbfgs,
        )
        path = out / "{}.npz".format(kind)
        model.save(path)
        print("wrote {}".format(path))


def _cmd_optimize(args):
    dataset = Dataset.load(args.data)
    from .model import HeatingPredictor

    if args.model:
        model = HeatingPredictor.load(args.model)
    else:
        mask = dataset.successful()
        print("training an initial stochastic network", flush=True)
        model, _history = train_predictor(
            dataset.x[mask],
            dataset.quanta[mask],
            kind="stochastic",
            hidden=args.hidden,
            epochs=args.epochs,
            seed=args.seed,
            noise_samples=args.noise_samples,
            lbfgs_maxiter=args.lbfgs,
        )
    model, dataset, history = cooptimize(
        model,
        dataset,
        iterations=args.iterations,
        n_samples=args.samples,
        n_simulate=args.simulate,
        n_elite=args.elite,
        beta=args.beta,
        seed=args.seed,
        finetune_epochs=args.finetune_epochs,
        lbfgs_maxiter=args.lbfgs,
        noise_samples=args.noise_samples,
        simulate_kwargs=_physics(args),
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dataset.save(out / "dataset.npz")
    model.save(out / "stochastic.npz")
    best = int(np.argmin(dataset.total_mean()))
    np.save(out / "best_design.npy", dataset.x[best])
    plot_trajectory(
        dataset.space.unpack(dataset.x[best]),
        path_geometry(dataset.space.unpack(dataset.x[best])),
        out / "best_path.png",
    )
    print("best total quanta {:.6g}".format(dataset.total_mean()[best]))
    print("wrote {}".format(out))
    for row in history:
        print("  iteration {}  best {:.6g}".format(row["iteration"], row["best_heating"]))


def _cmd_demo(args):
    run_demo(args.out, seed=args.seed)


def _cmd_nearby(args):
    optimize_local(
        args.out,
        n=args.n,
        per_round=args.per_round,
        iterations=args.iterations,
        epochs=args.epochs,
        lbfgs_maxiter=args.lbfgs,
        seed=args.seed,
        simulate_kwargs=dict(_physics(args), seeds=tuple(args.seeds)),
        cooptimize=args.cooptimize,
        warm_start=args.warm or None,
    )


def _cmd_sweep(args):
    collect_noise_sweep(
        args.out,
        args.noise_levels,
        n=args.n,
        seed=args.seed,
        simulate_kwargs=_physics(args),
    )


def _cmd_field_cem(args):
    from .surrogate.search import optimize_at_field

    init = args.init
    if init in (None, "", "none", "random"):
        init = None
    ranker_weights = args.ranker_weights or None
    if ranker_weights in ("", "none"):
        ranker_weights = None
    optimize_at_field(
        args.out,
        args.data,
        sigma=args.noise,
        acquisition=args.acquisition,
        ts_rounds=args.ts_rounds,
        ranker=args.ranker,
        ranker_weights=ranker_weights,
        racing_seeds=args.racing_seeds,
        promote=args.promote,
        correlated_local=args.correlated_local,
        local_scale=args.local_scale,
        mean_ensemble=args.mean_ensemble,
        exploit=args.exploit,
        explore=args.explore,
        control=args.control,
        cold_rank_weight=args.cold_rank_weight,
        reference_weight=args.reference_weight,
        cold_quantile=args.cold_quantile,
        reliability_power=args.reliability_power,
        local_scales=args.local_scales,
        local_fraction=args.local_fraction,
        race_seed_stages=args.race_seed_stages,
        race_promotions=args.race_promotions,
        local_delta_gp=args.local_delta_gp,
        local_thompson=args.local_thompson,
        ranker_replay=args.ranker_replay,
        ranker_target_fraction=args.ranker_target_fraction,
        ranker_epoch_samples=args.ranker_epoch_samples,
        seed_delta=args.seed_delta,
        adaptive_trust=args.adaptive_trust,
        trust_expand=args.trust_expand,
        trust_shrink=args.trust_shrink,
        trust_min_scale=args.trust_min_scale,
        trust_max_scale=args.trust_max_scale,
        adaptive_local_cem=args.adaptive_local_cem,
        local_cem_centers=args.local_cem_centers,
        local_cem_elite=args.local_cem_elite,
        local_cem_radius=args.local_cem_radius,
        local_cem_shrinkage=args.local_cem_shrinkage,
        basins=args.basins,
        basin_elite=args.basin_elite,
        basin_prune_after=args.basin_prune_after,
        basin_prune_z=args.basin_prune_z,
        basin_prune_margin=args.basin_prune_margin,
        basin_leader_fraction=args.basin_leader_fraction,
        global_discovery_fraction=args.global_discovery_fraction,
        global_space_filling=args.global_space_filling,
        global_gateway_gaussian=args.global_gateway_gaussian,
        global_gateway_scale=args.global_gateway_scale,
        bridge_discovery_fraction=args.bridge_discovery_fraction,
        gateway_pool=args.gateway_pool,
        gateway_count=args.gateway_count,
        gateway_absolute=args.gateway_absolute,
        gateway_quality_weight=args.gateway_quality_weight,
        audit_seed_count=args.audit_seed_count,
        audit_start_seed=args.audit_start_seed,
        audit_z=args.audit_z,
        audit_margin=args.audit_margin,
        audit_candidates_per_group=args.audit_candidates_per_group,
        fix_height=args.fix_height,
        height_cap_m=None if args.height_cap_um is None else args.height_cap_um * 1e-6,
        free_mid_time=args.free_mid_time,
        symmetric_waveform=args.symmetric_waveform,
        init_weights=init,
        iterations=args.iterations,
        n_screen=args.screen,
        n_simulate=args.simulate,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        simulate_kwargs=_physics(args),
    )


def _cmd_joint(args):
    optimize_joint(
        args.out,
        n=args.n,
        iterations=args.iterations,
        active_rounds=args.active,
        n_screen=args.screen,
        n_simulate=args.simulate,
        epochs=args.epochs,
        lbfgs_maxiter=args.lbfgs,
        seed=args.seed,
        latin_scale=args.latin_scale,
        simulate_kwargs=_physics(args),
    )


def _cmd_trajectory(args):
    optimize_trajectory(
        args.out,
        n=args.n,
        iterations=args.iterations,
        epochs=args.epochs,
        lbfgs_maxiter=args.lbfgs,
        seed=args.seed,
        simulate_kwargs=_physics(args),
    )


def _cmd_schedule(args):
    optimize_schedule(
        args.out,
        n=args.n,
        iterations=args.iterations,
        epochs=args.epochs,
        lbfgs_maxiter=args.lbfgs,
        seed=args.seed,
        simulate_kwargs=_physics(args),
    )


def _cmd_study(args):
    run_study(
        args.out,
        n=args.n,
        n_fine=args.fine,
        seeds=tuple(args.seeds),
        fraction=args.fraction,
        seed=args.seed,
        epochs=args.epochs,
        lbfgs_maxiter=args.lbfgs,
        iterations=args.iterations,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ion_npe", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sim = sub.add_parser("simulate", help="integrate the nominal design, with optional heights")
    _add_physics(sim)
    sim.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sim.add_argument(
        "--z-controls", type=float, nargs="+", default=None,
        help="height of each bend control, in trap heights; default is 50 um",
    )
    sim.add_argument(
        "--cross-s", type=float, default=None,
        help="bend radius s along the +120 degree line, in trap heights; default is 0.1",
    )
    sim.add_argument("--out", type=str, default="", help="optional path figure")
    sim.set_defaults(func=_cmd_simulate)

    collect = sub.add_parser("collect", help="simulate random designs into an npz dataset")
    _add_physics(collect)
    collect.add_argument("-n", type=int, default=24)
    collect.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    collect.add_argument("--fraction", type=float, default=0.5, help="box width about the nominal design, 0 to 1")
    collect.add_argument("--seed", type=int, default=0)
    collect.add_argument("-o", "--out", type=str, default="data/train.npz")
    collect.set_defaults(func=_cmd_collect)

    collect_joint = sub.add_parser(
        "collect-joint",
        help="resimulate existing geometries with independently varied return-side waveform gates",
    )
    _add_physics(collect_joint)
    collect_joint.add_argument(
        "--source", required=True,
        help="joint archive whose geometries are reused; 20-D rows pad by mirroring before the return half is redrawn",
    )
    collect_joint.add_argument(
        "--include", action="append", default=[],
        help="already-simulated archive to keep (repeatable)",
    )
    collect_joint.add_argument("-o", "--out", type=str, required=True)
    collect_joint.add_argument(
        "--n-per-row", type=int, default=1,
        help="independent return-gate draws per source geometry",
    )
    collect_joint.add_argument("--limit", type=int, default=None, help="max source rows to resample")
    collect_joint.add_argument("--seed", type=int, default=200)
    collect_joint.add_argument(
        "--fix-height", action="store_true",
        help="pin the seven path-height controls at 50 um",
    )
    collect_joint.add_argument(
        "--free-mid-time", action="store_true",
        help="draw t_mid in [0.35, 0.65] and store the 25-parameter vector; "
        "off by default, which keeps the 24-parameter collection",
    )
    collect_joint.add_argument(
        "--symmetric-waveform", action="store_true",
        help="set return gates g4-g7 to -outbound[::-1] and do not draw or reuse an independent return; "
        "off by default, which keeps the 24-parameter independent-return collection. "
        "Cannot be combined with --free-mid-time",
    )
    collect_joint.set_defaults(func=_cmd_collect_joint)

    collect_height = sub.add_parser(
        "collect-height",
        help="resimulate existing geometries with path-height controls varied inside a cap",
    )
    _add_physics(collect_height)
    collect_height.add_argument(
        "--source", required=True,
        help="joint archive whose junction, bend radius, and waveform are reused",
    )
    collect_height.add_argument(
        "--include", action="append", default=[],
        help="already-simulated archive to keep (repeatable)",
    )
    collect_height.add_argument("-o", "--out", type=str, required=True)
    collect_height.add_argument(
        "-n", type=int, default=2000,
        help="new height-varied designs to simulate, coldest source rows first",
    )
    collect_height.add_argument("--seed", type=int, default=300)
    collect_height.add_argument(
        "--height-cap-um", type=float, default=1.0,
        help="max |z-50 um| for the seven path-height controls, micrometres",
    )
    collect_height.set_defaults(func=_cmd_collect_height)

    plot_winner = sub.add_parser(
        "plot-winner",
        help="render plot_best_design, plot_trajectory, and the simulated ion path for one joint archive row",
    )
    plot_winner.add_argument("-i", "--archive", required=True, help="joint.npz from a CEM or collection run")
    plot_winner.add_argument("-o", "--out", required=True, help="directory for best_design.png, best_path.png, ion_trajectory.png")
    plot_winner.add_argument(
        "--index", type=int, default=None,
        help="row to plot; default is the lowest-heating eligible design",
    )
    plot_winner.add_argument("--seed", type=int, default=0, help="stray-field seed for the recorded ion path")
    plot_winner.add_argument(
        "--skip-simulate", action="store_true",
        help="only draw the geometric well path and waveform, skip the Verlet ion",
    )
    plot_winner.set_defaults(func=_cmd_plot_winner)

    train = sub.add_parser("train", help="fit deterministic and stochastic heating networks")
    train.add_argument("-d", "--data", type=str, required=True)
    train.add_argument("-o", "--out", type=str, default="data/models")
    train.add_argument("--kind", choices=("both", "deterministic", "stochastic"), default="both")
    train.add_argument("--hidden", type=int, default=32)
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--lbfgs", type=int, default=40, help="L-BFGS iterations after Adam; 0 skips it")
    train.add_argument("--noise-samples", type=int, default=8)
    train.add_argument("--seed", type=int, default=0)
    train.set_defaults(func=_cmd_train)

    opt = sub.add_parser("optimize", help="cross-entropy co-optimization")
    _add_physics(opt)
    opt.add_argument("-d", "--data", type=str, required=True)
    opt.add_argument("-m", "--model", type=str, default="", help="trained stochastic network; trained from the data if omitted")
    opt.add_argument("-o", "--out", type=str, default="outputs/optimize")
    opt.add_argument("--iterations", type=int, default=4)
    opt.add_argument("--samples", type=int, default=48)
    opt.add_argument("--simulate", type=int, default=6)
    opt.add_argument("--elite", type=int, default=8)
    opt.add_argument("--beta", type=float, default=0.0, help="weight on the predictive std in the screening score")
    opt.add_argument("--hidden", type=int, default=32)
    opt.add_argument("--epochs", type=int, default=200)
    opt.add_argument("--lbfgs", type=int, default=40, help="L-BFGS iterations after each Adam stage")
    opt.add_argument("--finetune-epochs", type=int, default=30)
    opt.add_argument("--noise-samples", type=int, default=8)
    opt.add_argument("--seed", type=int, default=0)
    opt.set_defaults(func=_cmd_optimize)

    demo = sub.add_parser("demo", help="small end-to-end run")
    demo.add_argument("-o", "--out", type=str, default="outputs/demo")
    demo.add_argument("--seed", type=int, default=0)
    demo.set_defaults(func=_cmd_demo)

    study = sub.add_parser(
        "study",
        help="center data on the nominal path, then actively collect low-phonon uncertain designs",
    )
    study.add_argument("-o", "--out", type=str, default="outputs/study")
    study.add_argument("-n", type=int, default=900, help="space-filling designs over the wider junction and trajectory range")
    study.add_argument("--fine", type=int, default=400, help="finer space-filling designs around the nominal path")
    study.add_argument("--seeds", type=int, nargs="+", default=[0])
    study.add_argument("--fraction", type=float, default=0.55, help="how far the wide sample moves from the nominal design")
    study.add_argument("--seed", type=int, default=0)
    study.add_argument("--epochs", type=int, default=60)
    study.add_argument("--lbfgs", type=int, default=25)
    study.add_argument("--iterations", type=int, default=4, help="active-learning rounds")
    study.set_defaults(func=_cmd_study)

    sched = sub.add_parser(
        "schedule",
        help="move the transport waveform gates and cross-entropy search them",
    )
    _add_physics(sched)
    sched.add_argument("-o", "--out", type=str, default="outputs/schedule")
    sched.add_argument("-n", type=int, default=180, help="waveforms drawn around the nominal time law")
    sched.add_argument("--iterations", type=int, default=8)
    sched.add_argument("--epochs", type=int, default=60)
    sched.add_argument("--lbfgs", type=int, default=25)
    sched.add_argument("--seed", type=int, default=0)
    sched.set_defaults(func=_cmd_schedule)

    traj = sub.add_parser(
        "trajectory",
        help="search bend radius and height from the start of the transport, and (a, b)",
    )
    _add_physics(traj)
    traj.add_argument("-o", "--out", type=str, default="outputs/trajectory")
    traj.add_argument("-n", type=int, default=120)
    traj.add_argument("--iterations", type=int, default=6)
    traj.add_argument("--epochs", type=int, default=40)
    traj.add_argument("--lbfgs", type=int, default=20)
    traj.add_argument("--seed", type=int, default=0)
    traj.set_defaults(func=_cmd_trajectory)

    joint = sub.add_parser(
        "joint",
        help="search the junction, the trajectory, and the waveform in one vector",
    )
    _add_physics(joint)
    joint.add_argument("-o", "--out", type=str, default="outputs/joint")
    joint.add_argument("-n", type=int, default=5000, help="Gaussian training designs, mean at the center of each legal range")
    joint.add_argument("--iterations", type=int, default=6, help="cross-entropy rounds; each round adds simulations")
    joint.add_argument("--active", type=int, default=4, help="active-learning rounds after the cross-entropy rounds")
    joint.add_argument("--screen", type=int, default=256, help="candidate designs scored by the network each round")
    joint.add_argument("--simulate", type=int, default=8, help="new dynamics simulations each round")
    joint.add_argument(
        "--latin-scale",
        type=float,
        default=1.0,
        help="kept for older command lines; the training sample is a Gaussian and does not use this",
    )
    joint.add_argument("--epochs", type=int, default=40)
    joint.add_argument("--lbfgs", type=int, default=20)
    joint.add_argument("--seed", type=int, default=0)
    joint.set_defaults(func=_cmd_joint)

    field_cem = sub.add_parser(
        "field-cem",
        help="train the field surrogate and cross-entropy search at one stray-field amplitude",
    )
    _add_physics(field_cem)
    field_cem.add_argument("-o", "--out", type=str, default="outputs/cem_10vm")
    field_cem.add_argument(
        "--data", type=str, default="results/field_by_amp/noise_10/joint.npz",
        help="initial simulations; the amplitude stored in the file is the search field",
    )
    field_cem.add_argument(
        "--init", type=str, default="results/surrogate_by_amp/transformer_gauss_lognorm.pt",
        help="checkpoint to start from; later rounds continue from the previous fit",
    )
    field_cem.add_argument("--iterations", type=int, default=4, help="cross-entropy rounds after the first fit")
    field_cem.add_argument("--screen", type=int, default=1000, help="candidates scored by the surrogate each round")
    field_cem.add_argument("--simulate", type=int, default=40, help="new dynamics simulations each round")
    field_cem.add_argument("--acquisition", choices=("nn", "thompson", "ts-then-nn", "hybrid"),
                           help="use a fixed attempt budget per round (failures count)")
    field_cem.add_argument("--ts-rounds", type=int, default=1,
                           help="initial Thompson rounds for ts-then-nn")
    field_cem.add_argument(
        "--ranker", choices=("joint", "mean"), default="joint",
        help="score candidates with the joint distribution model or a separately trained mean model",
    )
    field_cem.add_argument(
        "--ranker-weights", type=str,
        default="results/surrogate_by_amp_parts/mean_transformer.pt",
        help="initial mean-only checkpoint, used with --ranker mean",
    )
    field_cem.add_argument(
        "--racing-seeds", type=int, default=0,
        help="shared seeds used to screen each simulated design; 0 uses every archived seed",
    )
    field_cem.add_argument(
        "--promote", type=int, default=0,
        help="screened designs promoted to every seed per round; 0 promotes every design",
    )
    field_cem.add_argument(
        "--correlated-local", action="store_true",
        help="correlate adjacent height and waveform moves in the incumbent-centered cloud",
    )
    field_cem.add_argument(
        "--local-scale", type=float, default=1.0,
        help="scale of the incumbent-centered proposal cloud",
    )
    field_cem.add_argument(
        "--local-scales", type=float, nargs="+",
        help="multiple incumbent-centered trust-region scales",
    )
    field_cem.add_argument(
        "--local-fraction", type=float, default=0.5,
        help="fraction of screened and simulated candidates assigned to local clouds",
    )
    field_cem.add_argument(
        "--mean-ensemble", type=int, default=5,
        help="independent mean transformers used for hybrid epistemic uncertainty",
    )
    field_cem.add_argument(
        "--exploit", type=int, default=80,
        help="hybrid slots selected by lowest ensemble mean",
    )
    field_cem.add_argument(
        "--explore", type=int, default=16,
        help="hybrid slots selected by cold-region ensemble disagreement",
    )
    field_cem.add_argument(
        "--control", type=int, default=16,
        help="hybrid slots selected randomly as an enrichment control",
    )
    field_cem.add_argument(
        "--cold-rank-weight", type=float, default=1.0,
        help="pairwise ranking-loss weight for cold designs",
    )
    field_cem.add_argument(
        "--reference-weight", type=float, default=1.0,
        help="loss weight for improvement relative to the current incumbent",
    )
    field_cem.add_argument(
        "--cold-quantile", type=float, default=0.3,
        help="fraction of the training batch emphasized by the cold ranking loss",
    )
    field_cem.add_argument(
        "--reliability-power", type=float, default=1.0,
        help="down-weight partial seed panels by (observed fraction)^power",
    )
    field_cem.add_argument(
        "--race-seed-stages", type=int, nargs="+",
        help="cumulative common-seed counts for successive-halving stages",
    )
    field_cem.add_argument(
        "--race-promotions", type=int, nargs="+",
        help="candidate counts retained between successive seed stages",
    )
    field_cem.add_argument(
        "--local-delta-gp", action="store_true",
        help="correct ensemble scores with a local GP on log improvement over the incumbent",
    )
    field_cem.add_argument(
        "--local-thompson", action="store_true",
        help="select hybrid exploration slots from correlated local-GP posterior draws",
    )
    field_cem.add_argument(
        "--ranker-replay", type=str, nargs="+",
        help="additional field archives used only to train the mean ranker",
    )
    field_cem.add_argument(
        "--ranker-target-fraction", type=float, default=0.5,
        help="fraction of replay minibatches assigned to the optimized field",
    )
    field_cem.add_argument(
        "--ranker-epoch-samples", type=int, default=0,
        help="replacement-sampled ranker examples per epoch; 0 uses the full replay table size",
    )
    field_cem.add_argument(
        "--seed-delta", action="store_true",
        help="rank with an ensemble that predicts paired per-seed improvement from Fourier noise draws",
    )
    field_cem.add_argument(
        "--adaptive-trust", action="store_true",
        help="expand local proposal scales after improvement and shrink them after a failed round",
    )
    field_cem.add_argument("--trust-expand", type=float, default=1.25)
    field_cem.add_argument("--trust-shrink", type=float, default=0.70)
    field_cem.add_argument("--trust-min-scale", type=float, default=0.01)
    field_cem.add_argument("--trust-max-scale", type=float, default=0.40)
    field_cem.add_argument(
        "--adaptive-local-cem", action="store_true",
        help="fit a multi-center local Gaussian and covariance from nearby audited elites",
    )
    field_cem.add_argument(
        "--local-cem-centers", type=int, default=4,
        help="quality-diverse elite centers retained by adaptive local CEM",
    )
    field_cem.add_argument(
        "--local-cem-elite", type=int, default=32,
        help="nearby audited elites used to learn the local CEM covariance",
    )
    field_cem.add_argument(
        "--local-cem-radius", type=float, default=6.0,
        help="maximum incumbent distance in baseline local-standard-deviation units",
    )
    field_cem.add_argument(
        "--local-cem-shrinkage", type=float, default=0.25,
        help="covariance shrinkage toward the smooth hand-designed local correlation",
    )
    field_cem.add_argument(
        "--basins", type=int, default=1,
        help="spatial elite basins maintained as separate Gaussian/refinement components",
    )
    field_cem.add_argument(
        "--basin-elite", type=int, default=64,
        help="cold completed designs clustered to initialize and update basin centers",
    )
    field_cem.add_argument(
        "--basin-prune-after", type=int, default=0,
        help="rounds before paired dominance may prune basins; 0 keeps every basin",
    )
    field_cem.add_argument(
        "--basin-prune-z", type=float, default=1.645,
        help="one-sided paired log-heating z threshold used to prune a basin",
    )
    field_cem.add_argument(
        "--basin-prune-margin", type=float, default=0.10,
        help="minimum relative disadvantage required in addition to paired confidence",
    )
    field_cem.add_argument(
        "--basin-leader-fraction", type=float, default=0.50,
        help="proposal fraction assigned to the current best basin before per-basin floors",
    )
    field_cem.add_argument(
        "--global-discovery-fraction", type=float, default=0.0,
        help="proposal fraction reserved for an unclustered global elite Gaussian",
    )
    field_cem.add_argument(
        "--global-space-filling", action="store_true",
        help="use an admissible Latin hypercube instead of the elite Gaussian for global discovery",
    )
    field_cem.add_argument(
        "--global-gateway-gaussian", action="store_true",
        help="fit one fixed wide full-covariance global Gaussian to the quality-diverse gateways",
    )
    field_cem.add_argument(
        "--global-gateway-scale", type=float, default=1.25,
        help="covariance inflation applied to the fixed quality-diverse gateway Gaussian",
    )
    field_cem.add_argument(
        "--bridge-discovery-fraction", type=float, default=0.0,
        help="proposal fraction reserved for interpolated, perturbed designs between active basins",
    )
    field_cem.add_argument(
        "--gateway-pool", type=int, default=0,
        help="cold completed archive pool considered for quality-diverse gateway selection; 0 uses basin elites",
    )
    field_cem.add_argument(
        "--gateway-count", type=int, default=0,
        help="quality-diverse archive gateways clustered into persistent basins; 0 uses basin elites",
    )
    field_cem.add_argument(
        "--gateway-absolute", type=int, default=10,
        help="absolute coldest gateways retained before quality-weighted maximin selection",
    )
    field_cem.add_argument(
        "--gateway-quality-weight", type=float, default=0.75,
        help="tradeoff favoring cold gateway rank over normalized maximin distance",
    )
    field_cem.add_argument(
        "--audit-seed-count", type=int, default=0,
        help="fresh paired seeds used to audit each round winner before incumbent replacement",
    )
    field_cem.add_argument(
        "--audit-start-seed", type=int, default=1000,
        help="first seed in the non-overlapping sequence of per-round audit panels",
    )
    field_cem.add_argument(
        "--audit-z", type=float, default=1.0,
        help="one-sided standard-error multiplier required for audit acceptance",
    )
    field_cem.add_argument(
        "--audit-margin", type=float, default=0.0,
        help="minimum relative fresh-panel improvement required for audit acceptance",
    )
    field_cem.add_argument(
        "--audit-candidates-per-group", type=int, default=1,
        help="search-ranked challengers audited per region; the first passing candidate is accepted",
    )
    field_cem.add_argument(
        "--fix-height", action="store_true",
        help="hold the seven path-height controls at 50 um and optimize the junction, bend radius, and waveform",
    )
    field_cem.add_argument(
        "--free-mid-time", action="store_true",
        help="add t_mid in [0.35, 0.65] so the center gate can leave half the transport time; "
        "it stays at the junction crossing. Off by default, which keeps the 24-parameter vector",
    )
    field_cem.add_argument(
        "--symmetric-waveform", action="store_true",
        help="keep return gates g4-g7 equal to -outbound[::-1] during the search; "
        "off by default, which leaves the return half free. "
        "Cannot be combined with --free-mid-time",
    )
    field_cem.add_argument(
        "--height-cap-um", type=float, default=None,
        help="max |z-50 um| for free path-height controls, micrometres; default is 15 um",
    )
    field_cem.add_argument("--epochs", type=int, default=40)
    field_cem.add_argument("--patience", type=int, default=10)
    field_cem.add_argument("--seed", type=int, default=0)
    field_cem.set_defaults(func=_cmd_field_cem, noise=10.0)

    sweep = sub.add_parser(
        "sweep",
        help="simulate one nominal Gaussian sample at several stray-field amplitudes",
    )
    _add_physics(sweep)
    sweep.add_argument("-o", "--out", type=str, default="outputs/field_gauss")
    sweep.add_argument("-n", type=int, default=1000, help="varied designs; the nominal design is added")
    sweep.add_argument(
        "--noise-levels",
        type=float,
        nargs="+",
        default=[0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
        help="stray-field amplitudes in V/m; each amplitude draws its own designs. Zero uses one seed and a positive field uses 20",
    )
    sweep.add_argument("--seed", type=int, default=0)
    sweep.set_defaults(func=_cmd_sweep)

    nearby = sub.add_parser(
        "nearby",
        help="start at the nominal path and iteratively collect nearby junction, trajectory, and waveform designs",
    )
    _add_physics(nearby)
    nearby.add_argument("-o", "--out", type=str, default="outputs/nearby")
    nearby.add_argument("-n", type=int, default=2000, help="designs around the nominal path before the first fit")
    nearby.add_argument("--per-round", type=int, default=1000, help="new designs collected in each proposed region")
    nearby.add_argument("--iterations", type=int, default=3, help="optimization rounds after the nominal neighborhood")
    nearby.add_argument("--epochs", type=int, default=40)
    nearby.add_argument("--lbfgs", type=int, default=15)
    nearby.add_argument("--seed", type=int, default=0)
    nearby.add_argument(
        "--seeds", type=int, nargs="+", default=list(NOISE_SEEDS),
        help="stray-field samples per design; at least {} when the field is on".format(len(NOISE_SEEDS)),
    )
    nearby.add_argument(
        "--cooptimize", action="store_true",
        help="search the junction, the trajectory, and the waveform; each may be updated or kept",
    )
    nearby.add_argument(
        "--warm", type=str, default="",
        help="npz from an earlier search; round 0 is centered on its best design",
    )
    nearby.set_defaults(func=_cmd_nearby)

    args = parser.parse_args(argv)
    from .farm import get_farm

    farm = get_farm()
    if farm.size > 1 and not farm.is_root:
        farm.serve()
        return
    try:
        args.func(args)
    except BaseException:
        if farm.size > 1 and farm.is_root:
            try:
                farm.stop()
            except Exception as err:
                print("farm shutdown: {}".format(err), flush=True)
        raise
    else:
        if farm.size > 1 and farm.is_root:
            farm.stop()


if __name__ == "__main__":
    main()
