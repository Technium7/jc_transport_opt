"""Train the field surrogate, then search at one stray-field amplitude.

Each round fits the transformer Gaussian-lognormal model on the simulations
collected so far, screens a cross-entropy cloud, and integrates the designs
it ranks coldest. The initial fit starts from the checkpoint trained on the
per-field archive.
"""

import csv
import inspect
import json
from pathlib import Path

import numpy as np

from ion_npe.constants import HEIGHT_CAP_M, ION_HEIGHT, TRANSPORT_SPEED_M_S, VOLTAGE_UPDATE_S
from ion_npe.design import N_FREE_GATES, DesignSpace
from ion_npe.surrogate.layout import pad_legacy_joint_rows
from ion_npe.farm import get_farm
from ion_npe.joint import (
    _append,
    _admissible,
    _bounds,
    _draw,
    _latin_pool,
    _simulate_ordered,
    _std,
    _unpack,
    project_joint_row,
    return_is_mirrored,
    symmetric_waveform_scope,
)
from ion_npe.plotting import plot_best_design, plot_trajectory
from ion_npe.simulate import simulation_settings, total_heating
from ion_npe.surrogate.acquisition import (
    local_delta_fallback_counts,
    reset_local_delta_fallbacks,
    select_batch,
    select_hybrid_batch,
)
from ion_npe.surrogate.novelty import elite_novelty_radius
from ion_npe.surrogate.data import load_field_data, make_split, split_payload
from ion_npe.surrogate.delta import train_seed_delta_ensemble
from ion_npe.surrogate.model import SurrogateConfig
from ion_npe.surrogate.predict import rank_candidates
from ion_npe.surrogate.train import (
    save_training,
    train_mean_ensemble,
    train_mean_model,
    train_surrogate,
)


def _holding_symmetric_waveform(fn):
    """Apply ``symmetric_waveform`` for the whole search, then reset it."""
    def wrapped(*args, **kwargs):
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        enabled = bool(bound.arguments.get("symmetric_waveform", False))
        with symmetric_waveform_scope(enabled):
            return fn(*args, **kwargs)
    return wrapped


@_holding_symmetric_waveform
def optimize_at_field(
    out,
    data,
    sigma=10.0,
    init_weights=None,
    iterations=4,
    n_screen=1000,
    n_simulate=40,
    epochs=40,
    patience=10,
    seed=0,
    simulate_kwargs=None,
    acquisition=None,
    ts_rounds=1,
    ranker="joint",
    ranker_weights=None,
    racing_seeds=0,
    promote=0,
    correlated_local=False,
    local_scale=1.0,
    mean_ensemble=1,
    exploit=0,
    explore=0,
    control=0,
    cold_rank_weight=1.0,
    reference_weight=1.0,
    cold_quantile=0.3,
    reliability_power=1.0,
    local_scales=None,
    local_fraction=0.5,
    race_seed_stages=None,
    race_promotions=None,
    local_delta_gp=False,
    local_thompson=False,
    ranker_replay=None,
    ranker_target_fraction=0.5,
    ranker_epoch_samples=0,
    seed_delta=False,
    adaptive_trust=False,
    trust_expand=1.25,
    trust_shrink=0.70,
    trust_min_scale=0.01,
    trust_max_scale=0.40,
    adaptive_local_cem=False,
    local_cem_centers=4,
    local_cem_elite=32,
    local_cem_radius=6.0,
    local_cem_shrinkage=0.25,
    basins=1,
    basin_elite=64,
    basin_prune_after=0,
    basin_prune_z=1.645,
    basin_prune_margin=0.10,
    basin_leader_fraction=0.50,
    global_discovery_fraction=0.0,
    global_space_filling=False,
    global_gateway_gaussian=False,
    global_gateway_scale=1.25,
    bridge_discovery_fraction=0.0,
    gateway_pool=0,
    gateway_count=0,
    gateway_absolute=10,
    gateway_quality_weight=0.75,
    audit_seed_count=0,
    audit_start_seed=1000,
    audit_z=1.0,
    audit_margin=0.0,
    audit_candidates_per_group=1,
    fix_height=False,
    height_cap_m=None,
    free_mid_time=False,
    symmetric_waveform=False,
):
    """Fit on ``data``, then run ``iterations`` of screening and simulation."""
    if symmetric_waveform and free_mid_time:
        raise ValueError("symmetric waveform keeps the mid gate at half the transport time")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if acquisition not in (None, "nn", "thompson", "ts-then-nn", "hybrid") or ts_rounds < 0:
        raise ValueError("invalid acquisition policy or switch round")
    if ranker not in ("joint", "mean"):
        raise ValueError("ranker must be 'joint' or 'mean'")
    if int(racing_seeds) < 0 or int(promote) < 0:
        raise ValueError("racing seed and promotion counts must be nonnegative")
    if float(local_scale) <= 0.0:
        raise ValueError("local scale must be positive")
    local_scales = tuple(float(item) for item in (local_scales or (local_scale,)))
    if not local_scales or min(local_scales) <= 0.0:
        raise ValueError("local scales must be positive")
    if not 0.0 < float(local_fraction) < 1.0:
        raise ValueError("local fraction must lie strictly between zero and one")
    if local_thompson and not local_delta_gp:
        raise ValueError("localized Thompson exploration requires --local-delta-gp")
    if local_delta_gp or local_thompson:
        reset_local_delta_fallbacks()
    if ranker_replay and not 0.0 < float(ranker_target_fraction) < 1.0:
        raise ValueError("ranker target-field fraction must lie strictly between zero and one")
    if int(ranker_epoch_samples) < 0:
        raise ValueError("ranker epoch samples must be nonnegative")
    if float(trust_expand) <= 1.0 or not 0.0 < float(trust_shrink) < 1.0:
        raise ValueError("trust expansion must exceed one and shrinkage must lie between zero and one")
    if not 0.0 < float(trust_min_scale) <= float(trust_max_scale):
        raise ValueError("trust scale limits must be positive and ordered")
    if int(local_cem_centers) < 1 or int(local_cem_elite) < int(local_cem_centers):
        raise ValueError("local CEM needs at least one center and one elite per center")
    if float(local_cem_radius) <= 0.0:
        raise ValueError("local CEM radius must be positive")
    if not 0.0 <= float(local_cem_shrinkage) <= 1.0:
        raise ValueError("local CEM covariance shrinkage must lie in [0, 1]")
    if adaptive_local_cem and int(basins) != 1:
        raise ValueError("adaptive local CEM is a refinement mode and requires --basins 1")
    if int(basins) < 1:
        raise ValueError("basins must be positive")
    if int(basin_elite) < int(basins):
        raise ValueError("basin elite count must be at least the number of basins")
    if int(basin_prune_after) < 0 or float(basin_prune_z) < 0.0:
        raise ValueError("basin pruning round and z threshold must be nonnegative")
    if float(basin_prune_margin) < 0.0:
        raise ValueError("basin pruning margin must be nonnegative")
    if not 0.0 < float(basin_leader_fraction) <= 1.0:
        raise ValueError("basin leader fraction must lie in (0, 1]")
    if not 0.0 <= float(global_discovery_fraction) < 1.0:
        raise ValueError("global discovery fraction must lie in [0, 1)")
    if not 0.0 <= float(bridge_discovery_fraction) < 1.0:
        raise ValueError("bridge discovery fraction must lie in [0, 1)")
    if float(global_discovery_fraction) + float(bridge_discovery_fraction) >= 1.0:
        raise ValueError("global and bridge discovery fractions must sum to less than one")
    if global_space_filling and global_gateway_gaussian:
        raise ValueError("choose either space-filling or gateway-Gaussian global discovery")
    if float(global_gateway_scale) <= 0.0:
        raise ValueError("global gateway Gaussian scale must be positive")
    if global_gateway_gaussian and int(gateway_count) < 2:
        raise ValueError("global gateway Gaussian requires at least two archive gateways")
    if int(basins) == 1 and (
        float(global_discovery_fraction) > 0.0 or float(bridge_discovery_fraction) > 0.0
    ):
        raise ValueError("global and bridge discovery fractions require multiple basins")
    if int(gateway_pool) < 0 or int(gateway_count) < 0 or int(gateway_absolute) < 0:
        raise ValueError("gateway counts must be nonnegative")
    if int(gateway_count) and int(gateway_count) < int(basins):
        raise ValueError("gateway count must be at least the number of basins")
    if int(gateway_pool) and int(gateway_count) > int(gateway_pool):
        raise ValueError("gateway count cannot exceed the gateway pool")
    if not 0.0 <= float(gateway_quality_weight) <= 1.0:
        raise ValueError("gateway quality weight must lie in [0, 1]")
    if int(audit_seed_count) < 0 or int(audit_start_seed) < 0:
        raise ValueError("audit seed count and start must be nonnegative")
    if int(audit_candidates_per_group) < 1:
        raise ValueError("audit candidates per group must be positive")
    if float(audit_z) < 0.0 or float(audit_margin) < 0.0:
        raise ValueError("audit z threshold and margin must be nonnegative")
    if int(audit_seed_count) and not acquisition:
        raise ValueError("rolling audit panels require an explicit acquisition policy")
    if acquisition and (n_simulate < 1 or n_screen < n_simulate):
        raise ValueError("need a positive simulation budget and at least as many screened candidates")
    if acquisition == "hybrid":
        if ranker != "mean" or int(mean_ensemble) < 2:
            raise ValueError("hybrid acquisition needs --ranker mean and at least two ensemble members")
        if int(exploit) + int(explore) + int(control) != int(n_simulate):
            raise ValueError("hybrid exploit, explore, and control counts must sum to --simulate")
        if min(int(exploit), int(explore), int(control)) < 0:
            raise ValueError("hybrid selection counts must be nonnegative")
    with np.load(data) as archive:
        settings = dict(simulate_kwargs or {}, noise_std_Vm=float(sigma))
        if "seeds" in archive and settings.get("seeds") is None:
            settings["seeds"] = archive["seeds"]
        simulate_kwargs = simulation_settings(settings)
        if "noise_std_Vm" in archive and float(archive["noise_std_Vm"]) != sigma:
            raise ValueError("search field differs from the archived field")
        if "seeds" in archive and not np.array_equal(archive["seeds"], simulate_kwargs["seeds"]):
            raise ValueError("search seeds differ from the archived panel")
        raw_rows = np.asarray(archive["rows"], dtype=float)
        free_width = DesignSpace().dim + N_FREE_GATES + 1
        if free_mid_time and raw_rows.ndim == 2 and raw_rows.shape[1] == free_width:
            rows = raw_rows
        elif free_mid_time:
            rows = pad_legacy_joint_rows(raw_rows)
            rows = np.concatenate([rows, np.full((len(rows), 1), 0.5)], axis=1)
        else:
            rows = pad_legacy_joint_rows(raw_rows)
        if symmetric_waveform:
            broken = int(sum(not return_is_mirrored(row) for row in rows))
            if broken:
                raise ValueError(
                    "symmetric waveform search needs a mirrored archive; "
                    "{} of {} rows have an independent return".format(broken, len(rows))
                )
            print(
                "symmetric waveform: return gates mirror the outbound gates",
                flush=True,
            )
        quanta = np.asarray(archive["quanta"], dtype=float)
        totals = np.asarray(archive["totals"], dtype=float) if "totals" in archive.files else np.array([
            float(total_heating(item)) if np.isfinite(item).all() else np.nan for item in quanta
        ])
        archived_origin = (
            np.asarray(archive["origin"]).astype("U32")
            if "origin" in archive.files else np.full(len(rows), "train", dtype="U32")
        )
        archived_eligible = (
            np.asarray(archive["incumbent_eligible"], dtype=bool)
            if "incumbent_eligible" in archive.files else None
        )
    if quanta.shape != (len(rows), len(simulate_kwargs["seeds"]), 3):
        raise ValueError("archived quanta do not match the search seed panel")
    seed_count = len(simulate_kwargs["seeds"])
    if int(audit_seed_count) == 1:
        raise ValueError("rolling audit panels need at least two seeds")
    if int(audit_seed_count):
        audit_seeds = np.arange(
            int(audit_start_seed),
            int(audit_start_seed) + int(audit_seed_count) * int(iterations),
            dtype=int,
        )
        if np.intersect1d(audit_seeds, np.asarray(simulate_kwargs["seeds"], dtype=int)).size:
            raise ValueError("audit seeds overlap the fixed search panel")
    racing_seeds = seed_count if not racing_seeds else int(racing_seeds)
    promote = int(n_simulate) if not promote else int(promote)
    if not 1 <= racing_seeds <= seed_count:
        raise ValueError("racing seeds must be between one and the archived seed count")
    if not 1 <= promote <= int(n_simulate):
        raise ValueError("promotion count must be between one and --simulate")
    if race_seed_stages:
        seed_stages = tuple(int(item) for item in race_seed_stages)
        promotion_counts = tuple(int(item) for item in (race_promotions or ()))
    else:
        seed_stages = (racing_seeds, seed_count) if racing_seeds < seed_count else (seed_count,)
        promotion_counts = (promote,) if len(seed_stages) > 1 else ()
    if (
        not seed_stages or seed_stages[-1] != seed_count
        or any(left >= right for left, right in zip(seed_stages, seed_stages[1:]))
        or seed_stages[0] < 1
    ):
        raise ValueError("race seed stages must increase and end at the archived seed count")
    if len(promotion_counts) != len(seed_stages) - 1:
        raise ValueError("race promotions need one count between each pair of seed stages")
    budgets = (int(n_simulate),) + promotion_counts
    if any(value < 1 for value in promotion_counts) or any(
        right > left for left, right in zip(budgets, budgets[1:])
    ):
        raise ValueError("race promotion counts must be positive and nonincreasing")
    required_groups = (
        int(basins)
        + int(int(basins) > 1 and float(global_discovery_fraction) > 0.0)
        + int(int(basins) > 1 and float(bridge_discovery_fraction) > 0.0)
    )
    if int(basins) > 1 and promotion_counts and min(promotion_counts) < required_groups:
        raise ValueError("every race stage must retain at least one candidate per proposal region")
    complete = np.isfinite(quanta).all(axis=(1, 2))
    eligible = complete.copy() if archived_eligible is None else archived_eligible & complete
    if eligible.shape != complete.shape:
        raise ValueError("archived incumbent eligibility does not match the design table")
    cap = HEIGHT_CAP_M if height_cap_m is None else float(height_cap_m)
    if cap <= 0.0:
        raise ValueError("height cap must be positive")
    space = DesignSpace(height_cap_m=cap)
    simulate_kwargs = dict(simulate_kwargs)
    simulate_kwargs["height_cap_m"] = cap
    if not fix_height:
        print(
            "ion height free within {:.4g} um of 50 um".format(cap * 1e6),
            flush=True,
        )
    lower, upper = _bounds(space, free_mid_time=free_mid_time)
    height_columns = _height_columns(space)
    pinned = height_columns if fix_height else None
    origin = archived_origin.copy()
    if fix_height:
        eligible = eligible & _at_fixed_height(rows, height_columns)
        if not np.any(eligible & np.isfinite(totals)):
            rows, quanta, totals, origin, complete, eligible = _seed_fixed_height(
                rows, quanta, totals, origin, complete, eligible, space, simulate_kwargs,
                free_mid_time=free_mid_time,
            )
        print(
            "ion height fixed at 50 um; {} archived designs are eligible incumbents".format(
                int(np.sum(eligible & np.isfinite(totals)))
            ),
            flush=True,
        )
    attempted = rows.copy()
    ts_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    if acquisition:
        with (out / "attempts.csv").open("w", newline="") as handle:
            csv.writer(handle).writerow([
                "round", "cloud", "policy", "predicted_mean", "total", "seeds",
                "promoted", "complete", "ok", "message",
            ])
    rng = np.random.default_rng(seed)
    local_std = _std(space, lower, upper, 0.03)
    weights = init_weights
    mean_weights = ranker_weights
    delta_weights = None
    trust_multiplier = 1.0
    basin_states = None
    global_gateway_support = None
    print(
        "field CEM at {:.4g} V/m  {} stored designs  {} seeds".format(
            sigma, len(rows), quanta.shape[1]
        ),
        flush=True,
    )
    for step in range(int(iterations) + 1):
        finite_incumbent = np.isfinite(totals) & eligible
        if not np.any(finite_incumbent):
            raise ValueError("no finite complete incumbent in archive")
        incumbent_index = int(np.argmin(np.where(finite_incumbent, totals, np.inf)))
        incumbent_design = rows[incumbent_index]
        incumbent_total = float(totals[incumbent_index])
        table_path = out / "round_{}_train.npz".format(step)
        _write_archive(table_path, rows, quanta, totals, sigma, simulate_kwargs["seeds"])
        all_table = load_field_data(table_path)
        mean_table = (
            load_field_data([table_path] + list(ranker_replay))
            if ranker_replay else all_table
        )
        mean_split = make_split(mean_table, holdout_fields=(), seed=seed + step)
        if ranker == "mean" and not np.all(complete):
            complete_path = out / "round_{}_complete.npz".format(step)
            _write_archive(
                complete_path, rows[complete], quanta[complete], totals[complete], sigma,
                simulate_kwargs["seeds"],
            )
            table = load_field_data(complete_path)
        else:
            table = all_table
        split = make_split(table, holdout_fields=(), seed=seed + step)
        config = _with_mid_time(_config(weights), rows.shape[1])
        print(
            "training round {}  {} pairs  init {}".format(
                step, len(table), "checkpoint" if weights else "random"
            ),
            flush=True,
        )
        predictor = train_surrogate(
            split,
            config,
            epochs=epochs if step == 0 else max(int(epochs) // 2, 12),
            patience=patience if step == 0 else max(int(patience) // 2, 4),
            seed=seed + step,
            log_every=5,
            init_weights=weights,
            shape_epochs=max(int(epochs) // 3, 8) if step == 0 else 8,
        )
        weights = out / "round_{}.pt".format(step)
        save_training(
            weights, predictor, split, predictor.history,
            epoch=len(predictor.history["train"]), best_score=predictor.best_score,
        )
        rank_predictor = predictor
        if ranker == "mean" and not seed_delta:
            mean_config = _with_mid_time(
                _config(mean_weights) if mean_weights else SurrogateConfig(arch="transformer"),
                rows.shape[1],
            )
            mean_config.lambda_rank = float(cold_rank_weight)
            mean_config.lambda_reference = float(reference_weight)
            mean_config.cold_quantile = float(cold_quantile)
            mean_config.reliability_power = float(reliability_power)
            print(
                "training mean ranker round {}  {} member(s)  init {}".format(
                    step, int(mean_ensemble), "checkpoint" if mean_weights else "random"
                ),
                flush=True,
            )
            mean_kwargs = dict(
                epochs=epochs if step == 0 else max(int(epochs) // 2, 12),
                patience=patience if step == 0 else max(int(patience) // 2, 4),
                log_every=5,
                reference_design=incumbent_design,
                reference_total=incumbent_total,
                reference_sigma=float(sigma),
                target_field_fraction=(
                    float(ranker_target_fraction) if ranker_replay else None
                ),
                samples_per_epoch=(
                    int(ranker_epoch_samples) if int(ranker_epoch_samples) > 0 else None
                ),
            )
            if int(mean_ensemble) > 1:
                rank_predictor = train_mean_ensemble(
                    mean_split, mean_config, n_members=mean_ensemble,
                    seed=seed + step, init_weights=mean_weights, **mean_kwargs,
                )
                mean_weights = out / "mean_round_{}".format(step)
                rank_predictor.save(mean_weights, extra={
                    "split": split_payload(mean_split),
                    "best_score": rank_predictor.best_score,
                })
            else:
                rank_predictor = train_mean_model(
                    mean_split, mean_config, seed=seed + step,
                    init_weights=mean_weights, **mean_kwargs,
                )
                mean_weights = out / "mean_round_{}.pt".format(step)
                save_training(
                    mean_weights, rank_predictor, mean_split, rank_predictor.history,
                    epoch=len(rank_predictor.history["train"]), best_score=rank_predictor.best_score,
                )
        if seed_delta:
            delta_config = _with_mid_time(
                _config(mean_weights) if mean_weights else SurrogateConfig(arch="transformer"),
                rows.shape[1],
            )
            print(
                "training seed-conditioned delta ranker round {}  {} member(s)  init {}".format(
                    step, int(mean_ensemble), "checkpoint" if delta_weights else "random"
                ),
                flush=True,
            )
            rank_predictor = train_seed_delta_ensemble(
                mean_split,
                simulate_kwargs["seeds"],
                incumbent_design,
                quanta[incumbent_index],
                delta_config,
                n_members=mean_ensemble,
                epochs=epochs if step == 0 else max(int(epochs) // 2, 12),
                patience=patience if step == 0 else max(int(patience) // 2, 4),
                seed=seed + step,
                init_weights=delta_weights,
                log_every=5,
            )
            delta_weights = out / "seed_delta_round_{}".format(step)
            rank_predictor.save(delta_weights, extra={
                "split": split_payload(mean_split),
                "best_score": rank_predictor.best_score,
            })
        if step == int(iterations):
            break
        finite = np.isfinite(totals) & complete
        order = np.argsort(np.where(finite, totals, np.inf))
        elite = order[finite[order]][:16]
        if not len(elite):
            raise ValueError("no finite CEM design in archive")
        n_global = (
            int(round(float(n_simulate) * float(global_discovery_fraction)))
            if int(basins) > 1 else 0
        )
        n_bridge = (
            int(round(float(n_simulate) * float(bridge_discovery_fraction)))
            if int(basins) > 1 else 0
        )
        screen_global = (
            int(round(float(n_screen) * float(global_discovery_fraction)))
            if int(basins) > 1 else 0
        )
        screen_bridge = (
            int(round(float(n_screen) * float(bridge_discovery_fraction)))
            if int(basins) > 1 else 0
        )
        remaining_simulate = int(n_simulate) - n_global - n_bridge
        remaining_screen = int(n_screen) - screen_global - screen_bridge
        n_elite = (
            max(1, int(round(float(remaining_simulate) * (1.0 - float(local_fraction)))))
            if acquisition else max(remaining_simulate // 2, 1)
        )
        n_best = remaining_simulate - n_elite if acquisition else n_elite
        screen_elite = max(
            int(round(float(remaining_screen) * (1.0 - float(local_fraction))))
            if acquisition else remaining_screen // 2,
            n_elite,
        )
        screen_best = max(remaining_screen - screen_elite if acquisition else remaining_screen // 2, n_best)
        print(
            "CEM round {}  screen {}  simulate {}".format(step + 1, n_screen, n_simulate),
            flush=True,
        )
        clouds = []
        round_scales = tuple(
            float(np.clip(scale * trust_multiplier, trust_min_scale, trust_max_scale))
            if adaptive_trust else float(scale)
            for scale in local_scales
        )
        if int(basins) == 1:
            best_index = int(incumbent_index if adaptive_local_cem or fix_height else order[0])
            best = rows[best_index]
            local_cem = None
            if adaptive_local_cem:
                local_cem = _fit_local_cem(
                    rows, totals, complete & eligible, best_index, local_std,
                    _local_correlation(space, len(best)),
                    centers=int(local_cem_centers), elite_count=int(local_cem_elite),
                    radius=float(local_cem_radius),
                    shrinkage=float(local_cem_shrinkage),
                )
                _write_local_cem_report(out, step + 1, local_cem, round_scales)
            if n_elite:
                if local_cem is not None:
                    elite_pool = _draw_local_cem_mixture(
                        rng, screen_elite, local_cem, local_std, lower, upper, space,
                        scale=max(round_scales), pinned=pinned,
                    )
                    elite_tag = "cem-adaptive"
                else:
                    mean = rows[elite].mean(axis=0)
                    std = np.maximum(rows[elite].std(axis=0), 0.5 * local_std)
                    elite_pool = _draw(
                        rng, screen_elite, mean, std, lower, upper, space, pinned=pinned,
                    )
                    elite_tag = "cem-elite"
                clouds.append((
                    elite_pool, elite_tag, n_elite,
                    elite_novelty_radius(max(round_scales)), best_index,
                ))
            local_take = _integer_split(n_best, len(round_scales))
            local_screen = _integer_split(screen_best, len(round_scales))
            for scale_index, (scale, take, screen_count) in enumerate(zip(
                round_scales, local_take, local_screen,
            )):
                if local_cem is not None:
                    best_pool = _draw_local_cem_mixture(
                        rng, screen_count, local_cem, local_std, lower, upper, space,
                        scale=scale, pinned=pinned,
                    )
                elif correlated_local:
                    best_pool = _draw_correlated(
                        rng, screen_count, best, local_std, lower, upper, space, scale=scale,
                        pinned=pinned,
                    )
                else:
                    best_pool = _draw(
                        rng, screen_count, best, float(scale) * local_std, lower, upper, space,
                        pinned=pinned,
                    )
                novelty_tol = min(0.03, max(0.003, 0.06 * float(scale)))
                tag_root = "cem-mixture" if local_cem is not None else "cem-best"
                clouds.append((
                    best_pool, "{}-s{}".format(tag_root, scale_index), int(take),
                    novelty_tol, best_index,
                ))
            race_reference = quanta[incumbent_index]
            audit_reference = {"all": incumbent_index}
        else:
            if basin_states is None:
                discovered = _cluster_elite_basins(
                    rows, totals, complete if fix_height else eligible, lower, upper,
                    int(basins), int(basin_elite),
                    gateway_pool=int(gateway_pool), gateway_count=int(gateway_count),
                    gateway_absolute=int(gateway_absolute),
                    gateway_quality_weight=float(gateway_quality_weight),
                    inactive=pinned,
                )
                _write_gateway_report(out, discovered, rows, totals)
                global_gateway_support = rows[np.unique(np.concatenate([
                    np.asarray(item["members"], dtype=int) for item in discovered
                ]))]
            else:
                discovered = _update_persistent_basins(
                    basin_states, rows, totals, complete if fix_height else eligible,
                    origin, int(basin_elite),
                )
            considered = discovered
            if int(basin_prune_after) and step >= int(basin_prune_after):
                discovered = _prune_dominated_basins(
                    discovered, quanta, float(basin_prune_z), float(basin_prune_margin),
                )
            basin_states = {int(item["id"]): item for item in discovered}
            basin_ids = list(basin_states)
            _write_basin_report(
                out, step + 1, considered, quanta, float(basin_prune_z),
                float(basin_prune_margin), int(basin_prune_after),
                active_ids=basin_ids,
            )
            if n_elite < len(discovered) or n_best < len(discovered) * len(round_scales):
                raise ValueError(
                    "simulation budget is too small for one elite and one local slot per active basin/scale"
                )
            race_reference = {}
            audit_reference = {}
            if n_global:
                if global_space_filling:
                    global_pool = _latin_pool(
                        rng, max(screen_global, n_global), lower, upper, space, pinned=pinned,
                    )
                    global_tag = "global-space"
                elif global_gateway_gaussian:
                    global_pool = _draw_gateway_gaussian(
                        rng, max(screen_global, n_global), global_gateway_support,
                        local_std, lower, upper, space, scale=float(global_gateway_scale),
                        pinned=pinned,
                    )
                    global_tag = "global-gateway"
                else:
                    global_mean = rows[elite].mean(axis=0)
                    global_std = np.maximum(rows[elite].std(axis=0), 0.5 * local_std)
                    global_pool = _draw(
                        rng, max(screen_global, n_global), global_mean, global_std,
                        lower, upper, space, pinned=pinned,
                    )
                    global_tag = "global-elite"
                clouds.append((
                    global_pool, global_tag, int(n_global), 0.03, incumbent_index,
                ))
                race_reference["global"] = quanta[incumbent_index]
                audit_reference["global"] = incumbent_index
            if n_bridge:
                bridge_pool = _draw_bridge_pool(
                    rng, max(screen_bridge, n_bridge), discovered, local_std,
                    lower, upper, space, pinned=pinned,
                )
                clouds.append((
                    bridge_pool, "bridge", int(n_bridge), 0.03, incumbent_index,
                ))
                race_reference["bridge"] = quanta[incumbent_index]
                audit_reference["bridge"] = incumbent_index
            basin_weights = _basin_allocation_weights(discovered, float(basin_leader_fraction))
            elite_take = _weighted_integer_split(n_elite, basin_weights, minimum=1)
            elite_screen = _weighted_integer_split(screen_elite, basin_weights, minimum=1)
            local_take_by_basin = _weighted_integer_split(
                n_best, basin_weights, minimum=len(round_scales),
            )
            local_screen_by_basin = _weighted_integer_split(
                screen_best, basin_weights, minimum=len(round_scales),
            )
            for basin_index, basin in enumerate(discovered):
                geometry_index = int(basin["incumbent_index"])
                reference_index = int(incumbent_index if fix_height else geometry_index)
                tag_root = "basin{}".format(int(basin["id"]))
                race_reference[tag_root] = quanta[reference_index]
                audit_reference[tag_root] = reference_index
                pool = _draw(
                    rng, int(elite_screen[basin_index]), basin["center"],
                    np.maximum(basin["std"], 0.5 * local_std), lower, upper, space,
                    pinned=pinned,
                )
                clouds.append((
                    pool, tag_root + "-elite", int(elite_take[basin_index]), 0.03,
                    reference_index,
                ))
                scale_take = _integer_split(local_take_by_basin[basin_index], len(round_scales))
                scale_screen = _integer_split(local_screen_by_basin[basin_index], len(round_scales))
                for scale_index, scale in enumerate(round_scales):
                    take = int(scale_take[scale_index])
                    screen_count = int(scale_screen[scale_index])
                    center = rows[geometry_index]
                    if correlated_local:
                        pool = _draw_correlated(
                            rng, screen_count, center, local_std, lower, upper, space, scale=scale,
                            pinned=pinned,
                        )
                    else:
                        pool = _draw(
                            rng, screen_count, center, float(scale) * local_std,
                            lower, upper, space, pinned=pinned,
                        )
                    novelty_tol = min(0.03, max(0.003, 0.06 * float(scale)))
                    clouds.append((
                        pool, tag_root + "-s{}".format(scale_index), take, novelty_tol,
                        reference_index,
                    ))
            print(
                "  active basins {}  {} {}".format(
                    len(discovered),
                    "archive centers" if fix_height else "incumbents",
                    ", ".join("{:.6g}".format(item["incumbent_total"]) for item in discovered),
                ),
                flush=True,
            )
        if acquisition:
            policy = acquisition
            if policy == "ts-then-nn":
                policy = "thompson" if step < ts_rounds else "nn"
            batch = []
            allocation = None
            if policy == "hybrid":
                allocation = _allocation_matrix(
                    [item[2] for item in clouds], [int(exploit), int(explore), int(control)],
                )
            for cloud_index, (pool, tag, take, novelty_tol, reference_index) in enumerate(clouds):
                if policy == "hybrid":
                    selected, scores, sources = select_hybrid_batch(
                        rank_predictor, pool, attempted, lower, upper, sigma,
                        *allocation[cloud_index], ts_rng,
                        rows=rows, totals=np.where(complete, totals, np.nan),
                        use_local_delta=bool(local_delta_gp),
                        use_local_thompson=bool(local_thompson),
                        reference_design=rows[reference_index],
                        reference_total=totals[reference_index],
                        novelty_tol=novelty_tol,
                    )
                    short = {"exploit": "x", "explore": "u", "control": "r"}
                    batch.extend(
                        (row, "{}-{}".format(tag, short[source]), score)
                        for row, score, source in zip(selected, scores, sources)
                    )
                else:
                    selected, scores = select_batch(
                        rank_predictor, pool, rows, np.where(complete, totals, np.nan), attempted,
                        lower, upper, sigma, take, policy, ts_rng, novelty_tol=novelty_tol,
                    )
                    batch.extend((row, tag, score) for row, score in zip(selected, scores))
                attempted = np.vstack((attempted, selected))
            if policy == "hybrid" and (local_delta_gp or local_thompson):
                fallback_counts = local_delta_fallback_counts()
                (out / "local_delta_fallbacks.json").write_text(json.dumps({
                    "insufficient": int(fallback_counts["insufficient"]),
                    "nonfinite": int(fallback_counts["nonfinite"]),
                    "factorization": int(fallback_counts["factorization"]),
                }, indent=2) + "\n")
                print(
                    "  local-delta fallbacks insufficient {} nonfinite {} factorization {}".format(
                        fallback_counts["insufficient"],
                        fallback_counts["nonfinite"],
                        fallback_counts["factorization"],
                    ),
                    flush=True,
                )
            selected, new_q, measured, tags, new_complete = _simulate_attempts(
                batch, simulate_kwargs, step + 1, policy, out,
                seed_stages=seed_stages, promotion_counts=promotion_counts,
                incumbent_quanta=race_reference,
            )
            if policy == "hybrid":
                _write_enrichment(out, step + 1, tags, measured, incumbent_total)
            new_eligible = new_complete.copy()
            if int(audit_seed_count):
                new_eligible = _audit_round_candidates(
                    selected, measured, tags, new_complete,
                    rows, totals, audit_reference, simulate_kwargs,
                    round_number=step + 1, out=out,
                    seed_count=int(audit_seed_count), start_seed=int(audit_start_seed),
                    z=float(audit_z), margin=float(audit_margin),
                    candidates_per_group=int(audit_candidates_per_group),
                )
            good = np.isfinite(measured)
            rows = np.concatenate((rows, selected[good]))
            quanta = np.concatenate((quanta, new_q[good]))
            totals = np.concatenate((totals, measured[good]))
            origin = np.concatenate((origin, tags[good]))
            complete = np.concatenate((complete, new_complete[good]))
            eligible = np.concatenate((eligible, new_eligible[good]))
        else:
            for pool, tag, take, _novelty_tol, _reference_index in clouds:
                rank, scores, _ok = rank_candidates(predictor, pool, float(sigma), rng=seed + step)
                kept, new_q, new_total = _simulate_ordered(
                    space, pool, rank, scores, rows, lower, upper, take, simulate_kwargs, tag,
                )
                rows, quanta, totals, origin = _append(
                    rows, quanta, totals, origin, kept, new_q, new_total, tag,
                )
                if kept:
                    complete = np.concatenate((complete, np.ones(len(kept), dtype=bool)))
                    eligible = np.concatenate((eligible, np.ones(len(kept), dtype=bool)))
        best_now = float(np.nanmin(np.where(eligible, totals, np.nan)))
        if adaptive_trust:
            improved = bool(best_now < incumbent_total)
            previous_multiplier = trust_multiplier
            if improved:
                trust_multiplier *= float(trust_expand)
            else:
                trust_multiplier *= float(trust_shrink)
            minimum_multiplier = float(trust_min_scale) / max(min(local_scales), 1e-30)
            maximum_multiplier = float(trust_max_scale) / max(max(local_scales), 1e-30)
            trust_multiplier = float(np.clip(trust_multiplier, minimum_multiplier, maximum_multiplier))
            (out / "trust_round_{}.json".format(step + 1)).write_text(json.dumps({
                "round": int(step + 1),
                "incumbent_before": float(incumbent_total),
                "best_after": float(best_now),
                "improved": improved,
                "scales": [float(value) for value in round_scales],
                "multiplier_before": float(previous_multiplier),
                "multiplier_after": float(trust_multiplier),
                "expand": float(trust_expand),
                "shrink": float(trust_shrink),
            }, indent=2) + "\n")
            print(
                "  adaptive trust {} multiplier {:.3g} -> {:.3g}".format(
                    "expanded" if improved else "shrunk", previous_multiplier, trust_multiplier,
                ),
                flush=True,
            )
        print("  best so far {:.6g} over {} simulations".format(best_now, len(totals)), flush=True)
        _write_archive(
            out / "joint.npz", rows, quanta, totals, sigma, simulate_kwargs["seeds"],
            origin, simulate_kwargs, complete=complete, incumbent_eligible=eligible,
            fix_height=fix_height,
        )

    finite = np.isfinite(totals) & eligible
    plot_i = int(np.argmin(np.where(finite, totals, np.inf)))
    design = _unpack(space, rows[plot_i])
    plot_trajectory(design, None, out / "best_path.png")
    plot_best_design(
        design, out / "best_design.png",
        reference=space.nominal_design(),
        total_quanta=float(totals[plot_i]),
        title="best design at {:.4g} V/m, {:.3g} quanta".format(sigma, float(totals[plot_i])),
        speed_m_s=float(simulate_kwargs.get("speed_m_s", TRANSPORT_SPEED_M_S)),
    )
    _write_archive(
        out / "joint.npz", rows, quanta, totals, sigma, simulate_kwargs["seeds"],
        origin, simulate_kwargs, complete=complete, incumbent_eligible=eligible,
        fix_height=fix_height,
    )
    print(
        "saved {}  best {:.6g} quanta  origin {}".format(out, float(totals[plot_i]), origin[plot_i]),
        flush=True,
    )


def _simulate_attempts(
    batch, settings, round_number, policy, out, racing_seed_count=None, promote_count=None,
    seed_stages=None, promotion_counts=None, incumbent_quanta=None,
):
    """Record every proposed design, including failed integrations, in proposal order."""
    selected = np.stack([row for row, _, _ in batch])
    tags = np.array([tag for _, tag, _ in batch])
    scores = np.array([score for _, _, score in batch])
    all_seeds = np.asarray(settings["seeds"], dtype=int)
    if seed_stages is None:
        first_count = len(all_seeds) if racing_seed_count is None else int(racing_seed_count)
        seed_stages = (first_count, len(all_seeds)) if first_count < len(all_seeds) else (len(all_seeds),)
        promotion_counts = (
            (len(selected) if promote_count is None else int(promote_count)),
        ) if len(seed_stages) > 1 else ()
    seed_stages = tuple(int(item) for item in seed_stages)
    promotion_counts = tuple(int(item) for item in (promotion_counts or ()))
    panels = _stage_seed_panels(all_seeds, seed_stages, round_number)
    quanta = np.full((len(selected), len(all_seeds), 3), np.nan)
    first_ok = np.zeros(len(selected), dtype=bool)
    messages = np.full(len(selected), "", dtype="U400")
    active = np.arange(len(selected), dtype=int)
    final_promoted = active.copy()
    for stage_index, panel in enumerate(panels):
        if not len(active):
            break
        results = get_farm().simulate(
            "joint", selected[active], dict(settings, seeds=panel),
        )
        slots = _seed_slots(all_seeds, panel)
        stage_ok = np.zeros(len(active), dtype=bool)
        for local_index, (index, result) in enumerate(zip(active, results)):
            if result["ok"]:
                quanta[index, slots] = result["quanta"]
                stage_ok[local_index] = True
            elif result["message"]:
                messages[index] = result["message"]
        if stage_index == 0:
            first_ok[active] = stage_ok
        active = active[stage_ok]
        final_promoted = active.copy()
        if stage_index < len(panels) - 1:
            scores_now = _paired_promotion_scores(quanta, incumbent_quanta, tags=tags)
            eligible = np.full(len(selected), np.nan)
            eligible[active] = scores_now[active]
            absolute = np.full(len(selected), np.nan)
            absolute[active] = _partial_totals(quanta)[active]
            wanted = min(int(promotion_counts[stage_index]), len(active))
            active = _promotion_indices(eligible, tags, wanted, fill_scores=absolute)
            final_promoted = active.copy()
    complete = np.isfinite(quanta).all(axis=(1, 2))
    ok = first_ok
    totals = _partial_totals(quanta)
    promotion_score = _paired_promotion_scores(quanta, incumbent_quanta, tags=tags)
    seed_counts = np.isfinite(quanta).all(axis=-1).sum(axis=1)
    np.savez(out / f"attempts_{round_number}.npz", rows=selected, quanta=quanta,
             seeds=settings["seeds"], noise_std_Vm=settings["noise_std_Vm"], policy=policy,
             origin=tags, predicted_mean=scores, totals=totals, ok=ok,
             promotion_score=promotion_score, seed_counts=seed_counts,
             promoted=np.isin(np.arange(len(selected)), final_promoted), complete=complete)
    with (out / "attempts.csv").open("a", newline="") as handle:
        writer = csv.writer(handle)
        for index, (tag, predicted, measured) in enumerate(zip(tags, scores, totals)):
            writer.writerow([
                round_number, tag, policy, predicted, measured,
                int(seed_counts[index]),
                bool(index in final_promoted), bool(complete[index]), bool(ok[index]), messages[index],
            ])
    return selected, quanta, totals, tags, complete


def _paired_audit_evidence(candidate_quanta, reference_quanta, z=1.0, margin=0.0):
    """One-sided paired arithmetic-mean evidence on fresh audit seeds."""
    candidate = np.sum(np.asarray(candidate_quanta, dtype=float), axis=-1)
    reference = np.sum(np.asarray(reference_quanta, dtype=float), axis=-1)
    valid = (
        np.isfinite(candidate) & np.isfinite(reference)
        & (candidate > 0.0) & (reference > 0.0)
    )
    delta = candidate[valid] - reference[valid]
    if len(delta) < 2:
        return dict(
            accepted=False, mean=None, upper=None, threshold=None, seeds=int(len(delta)),
            metric="paired_arithmetic_difference",
        )
    mean = float(np.mean(delta))
    error = float(np.std(delta, ddof=1) / np.sqrt(len(delta)))
    upper = mean + float(z) * error
    threshold = -float(margin) * float(np.mean(reference[valid]))
    return dict(
        accepted=bool(upper < threshold), mean=mean, upper=upper,
        threshold=threshold, seeds=int(len(delta)), metric="paired_arithmetic_difference",
    )


def _audit_round_candidates(
    selected, measured, tags, complete, archive_rows, archive_totals,
    reference_indices, settings, round_number, out, seed_count,
    start_seed, z=1.0, margin=0.0, candidates_per_group=1,
):
    """Audit one search-panel winner per proposal region on a fresh seed block."""
    selected = np.asarray(selected, dtype=float)
    measured = np.asarray(measured, dtype=float)
    tags = np.asarray(tags).astype(str)
    complete = np.asarray(complete, dtype=bool)
    archive_rows = np.asarray(archive_rows, dtype=float)
    archive_totals = np.asarray(archive_totals, dtype=float)
    accepted = np.zeros(len(selected), dtype=bool)
    audit_seeds = np.arange(
        int(start_seed) + (int(round_number) - 1) * int(seed_count),
        int(start_seed) + int(round_number) * int(seed_count),
        dtype=int,
    )
    groups = np.full(len(tags), "all", dtype="U32") if "all" in reference_indices else np.asarray([
        _promotion_group(tag) for tag in tags
    ], dtype="U32")
    comparisons = []
    report = {
        "round": int(round_number), "seeds": audit_seeds.tolist(),
        "z": float(z), "relative_margin": float(margin), "groups": [],
    }
    for group, reference_index in reference_indices.items():
        candidates = np.flatnonzero(
            (groups == str(group)) & complete & np.isfinite(measured)
        )
        reference_index = int(reference_index)
        reference_total = float(archive_totals[reference_index])
        if not len(candidates):
            report["groups"].append({
                "group": str(group), "status": "no_complete_challenger",
                "reference_index": reference_index,
            })
            continue
        candidates = candidates[np.argsort(measured[candidates], kind="mergesort")]
        candidate_index = int(candidates[0])
        improving = candidates[measured[candidates] < reference_total]
        if not len(improving):
            report["groups"].append({
                "group": str(group), "status": "no_search_improvement",
                "candidate_index": candidate_index,
                "candidate_search_total": float(measured[candidate_index]),
                "reference_index": reference_index,
                "reference_search_total": reference_total,
            })
            continue
        for rank, chosen in enumerate(improving[:int(candidates_per_group)]):
            comparisons.append((str(group), int(chosen), reference_index, int(rank)))
    audit_quanta = np.full((len(comparisons), 2, len(audit_seeds), 3), np.nan)
    if comparisons:
        designs = np.vstack([
            design
            for _group, candidate_index, reference_index, _rank in comparisons
            for design in (selected[candidate_index], archive_rows[reference_index])
        ])
        results = get_farm().simulate(
            "joint", designs, dict(settings, seeds=audit_seeds),
        )
        accepted_group = set()
        for comparison_index, (group, candidate_index, reference_index, candidate_rank) in enumerate(comparisons):
            candidate_result = results[2 * comparison_index]
            reference_result = results[2 * comparison_index + 1]
            status = "simulation_failed"
            evidence = dict(accepted=False, mean=None, upper=None, threshold=None, seeds=0)
            if candidate_result["ok"] and reference_result["ok"]:
                audit_quanta[comparison_index, 0] = candidate_result["quanta"]
                audit_quanta[comparison_index, 1] = reference_result["quanta"]
                evidence = _paired_audit_evidence(
                    candidate_result["quanta"], reference_result["quanta"], z=z, margin=margin,
                )
                can_accept = bool(evidence["accepted"] and group not in accepted_group)
                status = "accepted" if can_accept else (
                    "passing_runner_up" if evidence["accepted"] else "rejected"
                )
                accepted[candidate_index] = can_accept
                if can_accept:
                    accepted_group.add(group)
            report["groups"].append({
                "group": group, "status": status,
                "candidate_rank": int(candidate_rank),
                "candidate_index": int(candidate_index),
                "candidate_search_total": float(measured[candidate_index]),
                "reference_index": int(reference_index),
                "reference_search_total": float(archive_totals[reference_index]),
                "candidate_audit_mean": (
                    None if not np.isfinite(audit_quanta[comparison_index, 0]).all()
                    else float(np.sum(audit_quanta[comparison_index, 0], axis=-1).mean())
                ),
                "reference_audit_mean": (
                    None if not np.isfinite(audit_quanta[comparison_index, 1]).all()
                    else float(np.sum(audit_quanta[comparison_index, 1], axis=-1).mean())
                ),
                "paired_audit_evidence": evidence,
            })
    np.savez(
        Path(out) / "audit_round_{}.npz".format(int(round_number)),
        seeds=audit_seeds, groups=np.asarray([item[0] for item in comparisons], dtype="U32"),
        candidate_indices=np.asarray([item[1] for item in comparisons], dtype=int),
        reference_indices=np.asarray([item[2] for item in comparisons], dtype=int),
        candidate_ranks=np.asarray([item[3] for item in comparisons], dtype=int),
        quanta=audit_quanta,
    )
    (Path(out) / "audit_round_{}.json".format(int(round_number))).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return accepted


def _stage_seed_panels(seeds, cumulative_counts, round_number):
    """Disjoint rotating panels whose cumulative sizes match the race stages."""
    seeds = np.asarray(seeds, dtype=int)
    counts = np.asarray(cumulative_counts, dtype=int)
    if not len(counts) or counts[-1] != len(seeds) or np.any(np.diff(counts) <= 0):
        raise ValueError("invalid cumulative seed stages")
    offset = ((int(round_number) - 1) * int(counts[0])) % len(seeds)
    order = np.roll(np.arange(len(seeds)), -offset)
    starts = np.concatenate(([0], counts[:-1]))
    return [seeds[order[left:right]] for left, right in zip(starts, counts)]


def _paired_promotion_scores(quanta, incumbent_quanta=None, tags=None):
    """Mean paired log heating difference on the seeds observed so far."""
    quanta = np.asarray(quanta, dtype=float)
    if incumbent_quanta is None:
        return _partial_totals(quanta)
    candidate_total = np.sum(quanta, axis=-1)
    if isinstance(incumbent_quanta, dict):
        if tags is None or len(tags) != len(quanta):
            raise ValueError("basin-specific incumbents require one tag per candidate")
        references = []
        for tag in tags:
            group = _promotion_group(tag)
            if group not in incumbent_quanta:
                raise ValueError("missing incumbent seed panel for {}".format(group))
            references.append(np.asarray(incumbent_quanta[group], dtype=float))
        incumbent = np.stack(references)
        if incumbent.shape != quanta.shape:
            raise ValueError("basin incumbents do not match candidate seed panels")
        incumbent_total = np.sum(incumbent, axis=-1)
    else:
        incumbent = np.asarray(incumbent_quanta, dtype=float)
        if incumbent.shape != quanta.shape[1:]:
            raise ValueError("incumbent quanta do not match the search seed panel")
        incumbent_total = np.broadcast_to(np.sum(incumbent, axis=-1), candidate_total.shape)
    valid = np.isfinite(candidate_total) & np.isfinite(incumbent_total)
    delta = (
        np.log10(np.maximum(candidate_total, 1e-30))
        - np.log10(np.maximum(incumbent_total, 1e-30))
    )
    count = valid.sum(axis=1)
    summed = np.where(valid, delta, 0.0).sum(axis=1)
    return np.divide(summed, count, out=np.full(len(quanta), np.nan), where=count > 0)


def _seed_panels(seeds, count, round_number):
    """Rotate the shared screening panel between rounds."""
    seeds = np.asarray(seeds, dtype=int)
    count = int(count)
    offset = ((int(round_number) - 1) * count) % len(seeds)
    order = np.roll(np.arange(len(seeds)), -offset)
    first = seeds[order[:count]]
    second = seeds[order[count:]]
    return first, second


def _partial_totals(quanta):
    per_seed = np.sum(np.asarray(quanta, dtype=float), axis=-1)
    valid = np.isfinite(per_seed)
    count = valid.sum(axis=1)
    total = np.where(valid, per_seed, 0.0).sum(axis=1)
    return np.divide(total, count, out=np.full(len(total), np.nan), where=count > 0)


def _height_columns(space):
    """Columns of the seven path-height controls in a joint design vector."""
    columns = [index for index, name in enumerate(space.names) if name.endswith("_z")]
    if len(columns) != 7:
        raise RuntimeError("expected seven height controls, found {}".format(len(columns)))
    return np.asarray(columns, dtype=int)


def _at_fixed_height(rows, columns, atol=1e-8):
    """True for rows whose path-height controls are already 50 um."""
    height = np.asarray(rows, dtype=float)[:, np.asarray(columns, dtype=int)]
    return np.all(np.isclose(height, ION_HEIGHT, rtol=0.0, atol=atol), axis=1)


def _seed_fixed_height(
    rows, quanta, totals, origin, complete, eligible, space, simulate_kwargs, free_mid_time=False,
):
    """Evaluate the nominal flat-height design so the constrained search has an incumbent."""
    nominal = np.concatenate([space.nominal(), np.zeros(N_FREE_GATES)])
    if free_mid_time:
        nominal = np.concatenate([nominal, [0.5]])
    nominal = project_joint_row(nominal)
    if not _admissible(_unpack(space, nominal)):
        raise RuntimeError("nominal fixed-height design is not admissible")
    result = get_farm().simulate("joint", nominal.reshape(1, -1), simulate_kwargs)[0]
    if not result["ok"]:
        raise RuntimeError("nominal fixed-height design failed: {}".format(result["message"]))
    heating = float(total_heating(result["quanta"]))
    print("seeded nominal fixed-height design at {:.6g} quanta".format(heating), flush=True)
    quanta_row = np.asarray(result["quanta"], dtype=float).reshape(1, quanta.shape[1], 3)
    return (
        np.vstack([rows, nominal]),
        np.concatenate([quanta, quanta_row]),
        np.concatenate([totals, [heating]]),
        np.concatenate([origin, np.asarray(["fixed-height"], dtype=origin.dtype)]),
        np.concatenate([complete, [True]]),
        np.concatenate([eligible, [True]]),
    )


def _unit_coordinates(rows, lower, upper, inactive=None):
    """Normalize rows to the search box. Inactive columns do not affect distance."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    unit = (np.asarray(rows, dtype=float) - lower) / np.maximum(upper - lower, 1e-8)
    if inactive is not None and len(inactive):
        unit = np.array(unit, dtype=float, copy=True)
        unit[..., np.asarray(inactive, dtype=int)] = 0.0
    return unit


def _zero_fixed_covariance(covariance, columns):
    """Drop every variance and covariance of columns that are held fixed."""
    covariance = np.array(covariance, dtype=float, copy=True)
    columns = np.asarray(columns, dtype=int)
    covariance[columns, :] = 0.0
    covariance[:, columns] = 0.0
    return (covariance + covariance.T) / 2.0


def _sample_gaussian(rng, center, covariance):
    """Draw one Gaussian vector. A singular covariance is allowed."""
    center = np.asarray(center, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    covariance = (covariance + covariance.T) / 2.0
    eigenvalue, eigenvector = np.linalg.eigh(covariance)
    eigenvalue = np.clip(eigenvalue, 0.0, None)
    return center + eigenvector @ (np.sqrt(eigenvalue) * rng.standard_normal(len(center)))


def _clip_pinned(row, lower, upper, columns):
    row = np.clip(np.asarray(row, dtype=float), lower, upper)
    row[np.asarray(columns, dtype=int)] = ION_HEIGHT
    return row


def _covariance_factor(covariance, columns):
    """Cholesky factor. Fixed columns get no random move and no coupling into free columns."""
    covariance = np.asarray(covariance, dtype=float)
    covariance = (covariance + covariance.T) / 2.0
    if columns is None:
        return np.linalg.cholesky(covariance + 1e-10 * np.eye(covariance.shape[0]))
    free = np.ones(covariance.shape[0], dtype=bool)
    free[np.asarray(columns, dtype=int)] = False
    factor = np.zeros_like(covariance)
    block = covariance[np.ix_(free, free)]
    block = (block + block.T) / 2.0 + 1e-10 * np.eye(int(free.sum()))
    factor[np.ix_(free, free)] = np.linalg.cholesky(block)
    return factor


def _quality_diverse_gateways(
    rows, totals, complete, lower, upper, pool_count=200, gateway_count=50,
    absolute_count=10, quality_weight=0.75, inactive=None,
):
    """Choose cold archive gateways without letting one dense basin fill the set.

    The absolute coldest designs are always retained.  Remaining gateways are
    selected from a larger cold pool by a quality-weighted maximin rule in the
    normalized design space.  This treats archived CEM samples as evidence but
    does not reuse their single fitted Gaussian as the discovery distribution.
    """
    rows = np.asarray(rows, dtype=float)
    totals = np.asarray(totals, dtype=float)
    complete = np.asarray(complete, dtype=bool)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    valid = np.flatnonzero(complete & np.isfinite(totals))
    if not len(valid):
        raise ValueError("cannot select gateways without complete finite designs")
    ordered = valid[np.argsort(totals[valid], kind="mergesort")]
    pool_count = len(ordered) if int(pool_count) <= 0 else min(int(pool_count), len(ordered))
    gateway_count = pool_count if int(gateway_count) <= 0 else min(int(gateway_count), pool_count)
    absolute_count = min(int(absolute_count), gateway_count)
    if not 0.0 <= float(quality_weight) <= 1.0:
        raise ValueError("gateway quality weight must lie in [0, 1]")
    pool = ordered[:pool_count]
    unit = _unit_coordinates(rows[pool], lower, upper, inactive)
    chosen = list(range(absolute_count))
    if not chosen and gateway_count:
        chosen = [0]
    quality_rank = np.linspace(0.0, 1.0, len(pool), endpoint=True)
    while len(chosen) < gateway_count:
        distance = np.min(
            np.linalg.norm(unit[:, None, :] - unit[np.asarray(chosen)][None, :, :], axis=2),
            axis=1,
        )
        quality_factor = 1.0 - float(quality_weight) * quality_rank
        score = distance * quality_factor
        score[np.asarray(chosen)] = -np.inf
        chosen.append(int(np.argmax(score)))
    return pool[np.asarray(chosen, dtype=int)]


def _cluster_elite_basins(
    rows, totals, complete, lower, upper, count, elite_count, initial_centers=None,
    initial_ids=None, max_radius=0.35, gateway_pool=0, gateway_count=0,
    gateway_absolute=10, gateway_quality_weight=0.75, inactive=None,
):
    """Partition cold completed designs into persistent, spatially separated basins."""
    rows = np.asarray(rows, dtype=float)
    totals = np.asarray(totals, dtype=float)
    complete = np.asarray(complete, dtype=bool)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    valid = np.flatnonzero(complete & np.isfinite(totals))
    if not len(valid):
        raise ValueError("cannot discover basins without complete finite designs")
    if initial_centers is None and int(gateway_count) > 0:
        elite = _quality_diverse_gateways(
            rows, totals, complete, lower, upper,
            pool_count=int(gateway_pool), gateway_count=int(gateway_count),
            absolute_count=int(gateway_absolute), quality_weight=float(gateway_quality_weight),
            inactive=inactive,
        )
    else:
        elite = valid[np.argsort(totals[valid])[:min(int(elite_count), len(valid))]]
    k = min(int(count), len(elite))
    unit = _unit_coordinates(rows[elite], lower, upper, inactive)
    if initial_centers is None:
        chosen = [0]
        while len(chosen) < k:
            distance = np.min(
                np.linalg.norm(unit[:, None, :] - unit[np.asarray(chosen)][None, :, :], axis=2),
                axis=1,
            )
            distance[np.asarray(chosen)] = -np.inf
            chosen.append(int(np.argmax(distance)))
        centers = unit[np.asarray(chosen)].copy()
        basin_ids = list(range(k))
    else:
        centers = _unit_coordinates(initial_centers, lower, upper, inactive)
        if centers.ndim != 2 or centers.shape[1] != rows.shape[1]:
            raise ValueError("basin centers do not match the design dimension")
        k = min(k, len(centers))
        centers = centers[:k].copy()
        basin_ids = list(range(k)) if initial_ids is None else [int(item) for item in initial_ids[:k]]
        if len(basin_ids) != k:
            raise ValueError("basin IDs do not match the active centers")
        nearest = np.min(np.linalg.norm(unit[:, None, :] - centers[None, :, :], axis=2), axis=1)
        retained = nearest <= float(max_radius)
        if int(retained.sum()) < k:
            retained[np.argsort(nearest)[:k]] = True
        elite = elite[retained]
        unit = unit[retained]
    assignment = np.zeros(len(elite), dtype=int)
    for _ in range(32):
        distance = np.linalg.norm(unit[:, None, :] - centers[None, :, :], axis=2)
        updated_assignment = np.argmin(distance, axis=1)
        updated_centers = centers.copy()
        for basin_index in range(k):
            members = np.flatnonzero(updated_assignment == basin_index)
            if len(members):
                updated_centers[basin_index] = unit[members].mean(axis=0)
            else:
                nearest = np.min(distance, axis=1)
                replacement = int(np.argmax(nearest))
                updated_assignment[replacement] = basin_index
                updated_centers[basin_index] = unit[replacement]
        if np.array_equal(updated_assignment, assignment) and np.allclose(updated_centers, centers):
            assignment = updated_assignment
            centers = updated_centers
            break
        assignment = updated_assignment
        centers = updated_centers
    result = []
    for basin_index in range(k):
        members = elite[assignment == basin_index]
        if not len(members):
            continue
        incumbent_index = int(members[np.argmin(totals[members])])
        result.append({
            "id": int(basin_ids[basin_index]),
            "members": members,
            "center": rows[members].mean(axis=0),
            "std": rows[members].std(axis=0),
            "incumbent_index": incumbent_index,
            "incumbent_total": float(totals[incumbent_index]),
            "pruned": False,
        })
    return result


def _write_gateway_report(out, basins, rows, totals):
    """Record the archive gateways that initialized every persistent basin."""
    payload = {"basins": []}
    for basin in basins:
        members = np.asarray(basin["members"], dtype=int)
        payload["basins"].append({
            "id": int(basin["id"]),
            "member_indices": members.tolist(),
            "member_totals": np.asarray(totals, dtype=float)[members].tolist(),
            "incumbent_index": int(basin["incumbent_index"]),
            "incumbent_total": float(basin["incumbent_total"]),
            "center": np.asarray(basin["center"], dtype=float).tolist(),
        })
    Path(out, "gateways_initial.json").write_text(json.dumps(payload, indent=2) + "\n")


def _paired_basin_evidence(candidate_quanta, best_quanta, z=1.645, margin=0.10):
    """One-sided paired log evidence that a basin incumbent is materially worse."""
    candidate = np.sum(np.asarray(candidate_quanta, dtype=float), axis=-1)
    best = np.sum(np.asarray(best_quanta, dtype=float), axis=-1)
    valid = np.isfinite(candidate) & np.isfinite(best) & (candidate > 0.0) & (best > 0.0)
    delta = np.log10(candidate[valid]) - np.log10(best[valid])
    if len(delta) < 2:
        return dict(dominated=False, mean=None, lower=None, seeds=int(len(delta)))
    mean = float(np.mean(delta))
    error = float(np.std(delta, ddof=1) / np.sqrt(len(delta)))
    lower = mean - float(z) * error
    threshold = float(np.log10(1.0 + float(margin)))
    return dict(
        dominated=bool(lower > threshold), mean=mean, lower=lower,
        threshold=threshold, seeds=int(len(delta)),
    )


def _update_persistent_basins(basin_states, rows, totals, complete, origin, elite_count):
    """Update tagged basin histories without ever discarding a best-ever incumbent."""
    rows = np.asarray(rows, dtype=float)
    totals = np.asarray(totals, dtype=float)
    complete = np.asarray(complete, dtype=bool)
    origin = np.asarray(origin).astype(str)
    updated = []
    for basin_id, previous in basin_states.items():
        tag = "basin{}".format(int(basin_id))
        tagged = np.asarray([_promotion_group(item) == tag for item in origin], dtype=bool)
        candidates = np.unique(np.concatenate((
            np.asarray(previous["members"], dtype=int),
            np.flatnonzero(tagged & complete & np.isfinite(totals)),
            np.asarray([int(previous["incumbent_index"])], dtype=int),
        )))
        candidates = candidates[complete[candidates] & np.isfinite(totals[candidates])]
        if not len(candidates):
            raise ValueError("active basin {} lost every completed member".format(basin_id))
        ordered = candidates[np.argsort(totals[candidates])]
        members = ordered[:min(int(elite_count), len(ordered))]
        incumbent_index = int(ordered[0])
        if float(totals[incumbent_index]) > float(previous["incumbent_total"]) + 1e-12:
            raise RuntimeError("basin incumbent worsened despite persistent history")
        updated.append({
            "id": int(basin_id),
            "members": members,
            "center": rows[members].mean(axis=0),
            "std": rows[members].std(axis=0),
            "incumbent_index": incumbent_index,
            "incumbent_total": float(totals[incumbent_index]),
            "pruned": False,
        })
    return updated


def _prune_dominated_basins(basins, quanta, z=1.645, margin=0.10):
    """Keep the best basin and every basin not confidently worse than it."""
    if len(basins) <= 1:
        return basins
    best = min(basins, key=lambda item: item["incumbent_total"])
    kept = []
    for basin in basins:
        evidence = _paired_basin_evidence(
            quanta[basin["incumbent_index"]], quanta[best["incumbent_index"]], z, margin,
        )
        basin["evidence"] = evidence
        basin["pruned"] = bool(basin is not best and evidence["dominated"])
        if not basin["pruned"]:
            kept.append(basin)
    return kept or [best]


def _write_basin_report(
    out, round_number, basins, quanta, z, margin, prune_after, active_ids=None,
):
    active_ids = {int(item) for item in (active_ids or [basin["id"] for basin in basins])}
    payload = {
        "round": int(round_number),
        "requested_prune_after": int(prune_after),
        "dominance_z": float(z),
        "relative_margin": float(margin),
        "basins": [],
    }
    if basins:
        best = min(basins, key=lambda item: item["incumbent_total"])
        for basin in basins:
            evidence = basin.get("evidence") or _paired_basin_evidence(
                quanta[basin["incumbent_index"]], quanta[best["incumbent_index"]], z, margin,
            )
            payload["basins"].append({
                "id": int(basin["id"]),
                "active": bool(int(basin["id"]) in active_ids),
                "pruned": bool(basin.get("pruned", False)),
                "elite_members": int(len(basin["members"])),
                "incumbent_index": int(basin["incumbent_index"]),
                "incumbent_total": float(basin["incumbent_total"]),
                "center": np.asarray(basin["center"], dtype=float).tolist(),
                "paired_evidence_vs_best": evidence,
            })
    Path(out, "basins_round_{}.json".format(int(round_number))).write_text(
        json.dumps(payload, indent=2) + "\n"
    )


def _promotion_group(tag):
    text = str(tag)
    if text.startswith("cem-elite"):
        return "cem-elite"
    if text.startswith("cem-best"):
        return "cem-best"
    if text.startswith("cem-adaptive"):
        return "cem-adaptive"
    if text.startswith("cem-mixture"):
        return "cem-mixture"
    if text.startswith("basin"):
        return text.split("-", 1)[0]
    if text.startswith("global-"):
        return "global"
    if text.startswith("bridge"):
        return "bridge"
    return text


def _seed_slots(all_seeds, chosen):
    """Positions of ``chosen`` in ``all_seeds``, retaining chosen order."""
    lookup = {int(seed): index for index, seed in enumerate(np.asarray(all_seeds, dtype=int))}
    return np.asarray([lookup[int(seed)] for seed in chosen], dtype=int)


def _promotion_indices(totals, tags, count, fill_scores=None):
    """Promote the coldest candidates while retaining both proposal clouds."""
    totals = np.asarray(totals, dtype=float)
    tags = np.asarray(tags)
    fill_scores = totals if fill_scores is None else np.asarray(fill_scores, dtype=float)
    if fill_scores.shape != totals.shape:
        raise ValueError("promotion fill scores must match the paired scores")
    count = min(int(count), int(np.isfinite(totals).sum()))
    chosen = []
    promotion_group = np.asarray([_promotion_group(tag) for tag in tags])
    groups = np.unique(promotion_group)
    basin_race = bool(len(groups) and all(
        str(group).startswith("basin") or str(group) in ("global", "bridge")
        for group in groups
    ))
    for group in groups:
        members = np.flatnonzero((promotion_group == group) & np.isfinite(totals))
        take = min(1 if basin_race else count // len(groups), len(members))
        chosen.extend(members[np.argsort(totals[members])[:take]].tolist())
    remaining = count - len(chosen)
    if remaining:
        available = np.flatnonzero(
            np.isfinite(totals) & np.isfinite(fill_scores)
            & ~np.isin(np.arange(len(totals)), chosen)
        )
        chosen.extend(available[np.argsort(fill_scores[available])[:remaining]].tolist())
    return np.asarray(chosen, dtype=int)


def _allocation_matrix(cloud_counts, policy_counts):
    """Integer proportional allocation with exact row and column totals."""
    rows = np.asarray(cloud_counts, dtype=int)
    cols = np.asarray(policy_counts, dtype=int)
    if np.any(rows < 0) or np.any(cols < 0) or int(rows.sum()) != int(cols.sum()):
        raise ValueError("cloud and policy budgets must be nonnegative and have the same total")
    if int(rows.sum()) == 0:
        return np.zeros((len(rows), len(cols)), dtype=int)
    raw = rows[:, None] * cols[None, :] / float(rows.sum())
    result = np.floor(raw).astype(int)
    row_need = rows - result.sum(axis=1)
    col_need = cols - result.sum(axis=0)
    fractional = raw - np.floor(raw)
    while int(row_need.sum()) > 0:
        eligible = (row_need[:, None] > 0) & (col_need[None, :] > 0)
        if not np.any(eligible):
            raise RuntimeError("could not apportion hybrid selection budget")
        score = np.where(eligible, fractional, -np.inf)
        left, right = np.unravel_index(int(np.argmax(score)), score.shape)
        result[left, right] += 1
        row_need[left] -= 1
        col_need[right] -= 1
        fractional[left, right] = -1.0
    return result


def _integer_split(total, parts):
    """Nearly equal nonnegative integers that sum exactly to ``total``."""
    total, parts = int(total), int(parts)
    if total < 0 or parts < 1:
        raise ValueError("integer split needs a nonnegative total and positive part count")
    base, extra = divmod(total, parts)
    return np.asarray([base + (index < extra) for index in range(parts)], dtype=int)


def _basin_allocation_weights(basins, leader_fraction=0.50):
    """Give the best basin a larger share while retaining every alternative."""
    count = len(basins)
    if count < 1:
        raise ValueError("basin allocation requires at least one basin")
    if count == 1:
        return np.ones(1, dtype=float)
    leader = int(np.argmin([item["incumbent_total"] for item in basins]))
    fraction = max(float(leader_fraction), 1.0 / count)
    weights = np.full(count, (1.0 - fraction) / (count - 1), dtype=float)
    weights[leader] = fraction
    return weights


def _weighted_integer_split(total, weights, minimum=0):
    """Largest-remainder allocation with an optional floor for every component."""
    total = int(total)
    weights = np.asarray(weights, dtype=float)
    minimum = int(minimum)
    if weights.ndim != 1 or not len(weights) or np.any(weights < 0.0):
        raise ValueError("allocation weights must be a nonempty nonnegative vector")
    reserved = minimum * len(weights)
    if total < reserved or float(weights.sum()) <= 0.0:
        raise ValueError("budget cannot satisfy the requested per-component minimum")
    remaining = total - reserved
    raw = remaining * weights / weights.sum()
    result = np.full(len(weights), minimum, dtype=int) + np.floor(raw).astype(int)
    extra = total - int(result.sum())
    if extra:
        order = np.argsort(-(raw - np.floor(raw)), kind="mergesort")
        result[order[:extra]] += 1
    return result


def _write_enrichment(out, round_number, tags, totals, incumbent_total):
    """Save per-policy hit rates against the pre-round incumbent."""
    tags = np.asarray(tags).astype(str)
    totals = np.asarray(totals, dtype=float)
    suffixes = {"x": "exploit", "u": "explore", "r": "control"}
    report = {
        "round": int(round_number),
        "incumbent_total": float(incumbent_total),
        "groups": {},
    }
    for suffix, name in suffixes.items():
        chosen = np.char.endswith(tags, "-" + suffix)
        finite = chosen & np.isfinite(totals)
        values = totals[finite]
        report["groups"][name] = {
            "selected": int(chosen.sum()),
            "finite": int(finite.sum()),
            "mean": None if not len(values) else float(values.mean()),
            "median": None if not len(values) else float(np.median(values)),
            "best": None if not len(values) else float(values.min()),
            "beat_incumbent": int(np.sum(values < float(incumbent_total))),
        }
    path = Path(out) / "enrichment_{}.json".format(int(round_number))
    path.write_text(json.dumps(report, indent=2) + "\n")


def _draw_correlated(rng, n, center, std, lower, upper, space, scale=1.0, pinned=None):
    """Draw a tight local cloud with smooth height and gate perturbations."""
    correlation = _local_correlation(space, len(center))
    center = np.asarray(center, dtype=float).copy()
    scaled = float(scale) * np.asarray(std, dtype=float)
    covariance = scaled[:, None] * correlation * scaled[None, :]
    if pinned is not None:
        center[np.asarray(pinned, dtype=int)] = ION_HEIGHT
        covariance = _zero_fixed_covariance(covariance, pinned)
    rows = []
    cap = max(int(n) * 80, 80)
    for _ in range(cap):
        if pinned is None:
            row = np.clip(rng.multivariate_normal(center, covariance), lower, upper)
        else:
            row = _clip_pinned(_sample_gaussian(rng, center, covariance), lower, upper, pinned)
        prepared = project_joint_row(row)
        if _admissible(_unpack(space, prepared)):
            rows.append(prepared)
            if len(rows) == int(n):
                return np.vstack(rows)
    raise RuntimeError("could not draw {} correlated local designs".format(n))


def _fit_local_cem(
    rows,
    totals,
    eligible,
    incumbent_index,
    local_std,
    base_correlation,
    centers=4,
    elite_count=32,
    radius=6.0,
    shrinkage=0.25,
):
    """Fit a quality-diverse local CEM mixture around an audited incumbent.

    The covariance is learned in coordinates normalized by ``local_std``.  Its
    trace is kept fixed, so the separate trust multiplier controls radius while
    the elite covariance learns sensitive directions.  Shrinkage toward the
    smooth hand-designed correlation keeps the estimate usable when only a few
    audited local designs are available.
    """
    rows = np.asarray(rows, dtype=float)
    totals = np.asarray(totals, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    local_std = np.maximum(np.asarray(local_std, dtype=float), 1e-12)
    base_correlation = np.asarray(base_correlation, dtype=float)
    incumbent_index = int(incumbent_index)
    valid = np.flatnonzero(eligible & np.isfinite(totals))
    if incumbent_index not in valid:
        raise ValueError("local CEM incumbent must be finite and eligible")
    normalized = (rows[valid] - rows[incumbent_index]) / local_std
    distance = np.linalg.norm(normalized, axis=1)
    near = valid[distance <= float(radius)]
    required = min(len(valid), max(int(centers), 2))
    if len(near) < required:
        near = valid[np.argsort(distance)[:required]]
    local_order = near[np.argsort(totals[near])]
    elite_indices = local_order[:min(int(elite_count), len(local_order))]
    if incumbent_index not in elite_indices:
        elite_indices = np.concatenate(([incumbent_index], elite_indices[:-1]))

    standardized = (rows[elite_indices] - rows[incumbent_index]) / local_std
    rank = np.arange(len(elite_indices), dtype=float)
    rank_scale = max(float(len(elite_indices)) / 4.0, 1.0)
    elite_weight = np.exp(-rank / rank_scale)
    elite_weight /= elite_weight.sum()
    elite_mean = np.sum(standardized * elite_weight[:, None], axis=0)
    centered = standardized - elite_mean
    empirical = (centered * elite_weight[:, None]).T @ centered
    dimension = rows.shape[1]
    empirical_trace = float(np.trace(empirical))
    if len(elite_indices) < 2 or empirical_trace <= 1e-12:
        empirical = base_correlation.copy()
    else:
        empirical *= float(dimension) / empirical_trace
    covariance = (
        (1.0 - float(shrinkage)) * empirical
        + float(shrinkage) * base_correlation
    )
    covariance = (covariance + covariance.T) / 2.0
    eigenvalue, eigenvector = np.linalg.eigh(covariance)
    eigenvalue = np.clip(eigenvalue, 0.05, 4.0)
    for _ in range(8):
        eigenvalue *= float(dimension) / eigenvalue.sum()
        eigenvalue = np.clip(eigenvalue, 0.05, 4.0)
    covariance = eigenvector @ np.diag(eigenvalue) @ eigenvector.T
    covariance = (covariance + covariance.T) / 2.0

    wanted = min(int(centers), len(elite_indices))
    chosen_positions = [0]
    elite_unit = standardized
    quality = 1.0 - rank / max(float(len(elite_indices) - 1), 1.0)
    while len(chosen_positions) < wanted:
        remaining = np.asarray([
            index for index in range(len(elite_indices)) if index not in chosen_positions
        ], dtype=int)
        separation = np.min(
            np.linalg.norm(
                elite_unit[remaining, None, :] - elite_unit[chosen_positions][None, :, :],
                axis=2,
            ),
            axis=1,
        )
        if float(separation.max()) > 0.0:
            separation /= float(separation.max())
        score = 0.65 * quality[remaining] + 0.35 * separation
        chosen_positions.append(int(remaining[int(np.argmax(score))]))
    center_indices = elite_indices[np.asarray(chosen_positions, dtype=int)]
    center_rank = np.asarray(chosen_positions, dtype=float)
    center_weight = np.exp(-center_rank / max(float(wanted), 1.0))
    center_weight /= center_weight.sum()
    return {
        "centers": rows[center_indices].copy(),
        "center_indices": center_indices,
        "center_weights": center_weight,
        "elite_indices": elite_indices,
        "covariance": covariance,
        "eigenvalues": np.linalg.eigvalsh(covariance),
        "incumbent_index": incumbent_index,
        "radius": float(radius),
        "shrinkage": float(shrinkage),
    }


def _draw_local_cem_mixture(rng, n, state, std, lower, upper, space, scale=1.0, pinned=None):
    """Draw admissible proposals from an elite-learned local Gaussian mixture."""
    centers = np.asarray(state["centers"], dtype=float)
    weights = np.asarray(state["center_weights"], dtype=float)
    covariance = np.asarray(state["covariance"], dtype=float)
    std = np.asarray(std, dtype=float)
    factor = _covariance_factor(covariance, pinned)
    rows = []
    cap = max(int(n) * 100, 100)
    for _ in range(cap):
        center = np.array(centers[int(rng.choice(len(centers), p=weights))], dtype=float, copy=True)
        if pinned is not None:
            center[np.asarray(pinned, dtype=int)] = ION_HEIGHT
        move = float(scale) * std * (factor @ rng.standard_normal(len(center)))
        row = np.clip(center + move, lower, upper)
        if pinned is not None:
            row[np.asarray(pinned, dtype=int)] = ION_HEIGHT
        prepared = project_joint_row(row)
        if _admissible(_unpack(space, prepared)):
            rows.append(prepared)
            if len(rows) == int(n):
                return np.vstack(rows)
    raise RuntimeError("could not draw {} adaptive local CEM designs".format(n))


def _write_local_cem_report(out, round_number, state, scales):
    report = {
        "round": int(round_number),
        "incumbent_index": int(state["incumbent_index"]),
        "center_indices": [int(value) for value in state["center_indices"]],
        "center_weights": [float(value) for value in state["center_weights"]],
        "elite_indices": [int(value) for value in state["elite_indices"]],
        "covariance_eigenvalues": [float(value) for value in state["eigenvalues"]],
        "radius": float(state["radius"]),
        "shrinkage": float(state["shrinkage"]),
        "proposal_scales": [float(value) for value in scales],
    }
    (Path(out) / "local_cem_round_{}.json".format(int(round_number))).write_text(
        json.dumps(report, indent=2) + "\n"
    )


def _draw_bridge_pool(rng, n, basins, std, lower, upper, space, scale=0.50, pinned=None):
    """Draw admissible proposals between persistent basin incumbents.

    Each draw interpolates between a different pair of basin centers and adds
    a smooth correlated perturbation.  These proposals can expose bridge
    designs that are absent from every incumbent-centered local cloud.
    """
    basins = list(basins)
    if len(basins) < 2:
        raise ValueError("bridge proposals require at least two basins")
    pairs = [
        (left, right)
        for left in range(len(basins)) for right in range(left + 1, len(basins))
    ]
    rng.shuffle(pairs)
    correlation = _local_correlation(space, len(lower))
    scaled = float(scale) * np.asarray(std, dtype=float)
    covariance = scaled[:, None] * correlation * scaled[None, :]
    if pinned is not None:
        covariance = _zero_fixed_covariance(covariance, pinned)
    rows = []
    cap = max(int(n) * 120, 120)
    for attempt in range(cap):
        left, right = pairs[attempt % len(pairs)]
        alpha = rng.uniform(0.20, 0.80)
        center = (
            alpha * np.asarray(basins[left]["center"], dtype=float)
            + (1.0 - alpha) * np.asarray(basins[right]["center"], dtype=float)
        )
        if pinned is None:
            row = np.clip(rng.multivariate_normal(center, covariance), lower, upper)
        else:
            center = np.array(center, dtype=float, copy=True)
            center[np.asarray(pinned, dtype=int)] = ION_HEIGHT
            row = _clip_pinned(_sample_gaussian(rng, center, covariance), lower, upper, pinned)
        prepared = project_joint_row(row)
        if _admissible(_unpack(space, prepared)):
            rows.append(prepared)
            if len(rows) == int(n):
                return np.vstack(rows)
    raise RuntimeError("could not draw {} admissible bridge designs".format(n))


def _draw_gateway_gaussian(rng, n, gateways, std, lower, upper, space, scale=1.25, pinned=None):
    """Draw a wide full-covariance cloud fitted to fixed diverse gateways."""
    gateways = np.asarray(gateways, dtype=float)
    if gateways.ndim != 2 or len(gateways) < 2:
        raise ValueError("gateway Gaussian needs at least two design rows")
    center = gateways.mean(axis=0)
    covariance = np.atleast_2d(np.cov(gateways, rowvar=False, ddof=1))
    floor = np.square(0.5 * np.asarray(std, dtype=float))
    covariance = float(scale) ** 2 * covariance + np.diag(floor)
    if pinned is not None:
        center = np.array(center, dtype=float, copy=True)
        center[np.asarray(pinned, dtype=int)] = ION_HEIGHT
        covariance = _zero_fixed_covariance(covariance, pinned)
    rows = []
    cap = max(int(n) * 160, 160)
    for _ in range(cap):
        if pinned is None:
            row = np.clip(rng.multivariate_normal(center, covariance), lower, upper)
        else:
            row = _clip_pinned(_sample_gaussian(rng, center, covariance), lower, upper, pinned)
        prepared = project_joint_row(row)
        if _admissible(_unpack(space, prepared)):
            rows.append(prepared)
            if len(rows) == int(n):
                return np.vstack(rows)
    raise RuntimeError("could not draw {} admissible gateway-Gaussian designs".format(n))


def _with_mid_time(config, width):
    """Turn the extra token on only when the archive carries ``t_mid``."""
    config.free_mid_time = int(width) == DesignSpace().dim + N_FREE_GATES + 1
    return config


def _local_correlation(space, dimension):
    """Correlation matrix for smooth path-height and gate moves."""
    tail = int(dimension) - space.dim
    if tail == N_FREE_GATES + 1:
        names = list(space.names) + ["g{}".format(i) for i in range(N_FREE_GATES)] + ["t_mid"]
    else:
        names = list(space.names) + ["g{}".format(i) for i in range(tail)]
    correlation = np.eye(len(names))
    for chosen, rho in (
        ([i for i, name in enumerate(names) if name.endswith("_z")], 0.75),
        ([i for i, name in enumerate(names) if name.startswith("g")], 0.65),
    ):
        for left in chosen:
            for right in chosen:
                correlation[left, right] = rho ** abs(chosen.index(left) - chosen.index(right))
    return correlation


def _config(path):
    if not path:
        return SurrogateConfig(arch="transformer", head="gauss_lognorm", n_components=1, lambda_mean=1.0)
    import torch
    path = Path(path)
    checkpoint = path / "member_0.pt" if path.is_dir() else path
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    allowed = {item.name for item in __import__("dataclasses").fields(SurrogateConfig)}
    values = {key: value for key, value in payload["config"].items() if key in allowed}
    return SurrogateConfig(**values)


def _write_archive(
    path, rows, quanta, totals, sigma, seeds, origin=None, settings=None,
    complete=None, incumbent_eligible=None, fix_height=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        rows=np.asarray(rows, dtype=float),
        quanta=np.asarray(quanta, dtype=float),
        totals=np.asarray(totals, dtype=float),
        noise_std_Vm=np.float64(sigma),
        seeds=np.asarray(seeds, dtype=int),
        n_train=np.int64(len(rows)),
    )
    if origin is not None:
        payload["origin"] = np.asarray(origin, dtype="U32")
    if complete is not None:
        payload["complete"] = np.asarray(complete, dtype=bool)
    if incumbent_eligible is not None:
        payload["incumbent_eligible"] = np.asarray(incumbent_eligible, dtype=bool)
    if settings is not None:
        payload.update(
            heating=settings["heating"],
            speed_m_s=settings.get("speed_m_s", TRANSPORT_SPEED_M_S),
            voltage_update_s=settings.get("voltage_update_s", VOLTAGE_UPDATE_S),
            diabatic=np.bool_(settings.get("diabatic", False)),
            fix_height=np.bool_(
                fix_height if fix_height is not None else settings.get("fix_height", False)
            ),
            height_cap_m=np.float64(settings.get("height_cap_m", HEIGHT_CAP_M)),
        )
    np.savez(path, **payload)
