"""Batch selection for fixed-attempt field CEM, on the shared search seed panel."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.spatial.distance import cdist, pdist

from ion_npe.joint import _novel
from .predict import rank_candidates


def _matern(left, right, length):
    r = (np.sqrt(3) / length) * cdist(left, right)
    return (1 + r) * np.exp(-r)


def _residual_paths(predictor, pool, predicted, rows, totals, lower, upper, sigma, count, rng):
    # Bound the dense training solve and condition on finite observations near this CEM cloud.
    span = np.maximum(upper - lower, 1e-8)
    candidates = (pool - lower) / span
    valid = np.flatnonzero(np.isfinite(totals) & (totals >= 0))
    if not len(valid):
        raise ValueError("Thompson sampling requires at least one finite archived design.")
    unit = (rows[valid] - lower) / span
    nearest = np.argsort(np.linalg.norm(unit - candidates.mean(axis=0), axis=1))[:128]
    observed = unit[nearest]
    base = predictor.expected_total(rows[valid[nearest]], sigma)
    if not np.isfinite(base).all():
        raise ValueError("nonfinite NN prediction at a GP conditioning point")
    residual = np.log10(np.maximum(totals[valid[nearest]], 1e-30)) - np.log10(np.maximum(base, 1e-30))
    distances = pdist(observed)
    length = np.median(distances[distances > 0]) if np.any(distances > 0) else 1.0
    kernel = _matern(observed, observed, length)
    kernel.flat[::len(observed) + 1] += 1e-7
    solver = cho_factor(kernel, lower=True)
    cross = _matern(candidates, observed, length)
    mean = np.log10(np.maximum(predicted, 1e-30)) + residual.mean()
    mean += cross @ cho_solve(solver, residual - residual.mean())
    covariance = _matern(candidates, candidates, length) - cross @ cho_solve(solver, cross.T)
    covariance = (covariance + covariance.T) / 2
    covariance.flat[::len(pool) + 1] += 1e-7
    paths = cholesky(covariance, lower=True) @ rng.standard_normal((len(pool), count))
    return mean[:, None] + residual.std() * paths


def select_batch(
    predictor, pool, rows, totals, attempted, lower, upper, sigma, count, policy, rng,
    novelty_tol=0.03,
):
    """Choose novel admissible designs. Each TS slot minimizes a joint posterior draw."""
    _, scores, admissible = rank_candidates(predictor, pool, sigma)
    legal = np.flatnonzero(admissible & np.isfinite(scores))
    legal = np.asarray([
        i for i in legal if _novel(pool[i], attempted, lower, upper, tol=float(novelty_tol))
    ], dtype=int)
    if len(legal) < count:
        raise ValueError(f"only {len(legal)} novel candidates for {count} slots; increase --screen")
    points = pool[legal]
    if policy == "thompson":
        paths = _residual_paths(predictor, points, scores[legal], rows, totals, lower, upper,
                                sigma, count, rng)
    elif policy == "nn":
        paths = np.broadcast_to(scores[legal, None], (len(legal), count))
    else:
        raise ValueError(f"unknown acquisition policy {policy!r}")
    choices = []
    available = np.ones(len(legal), dtype=bool)
    span = np.maximum(upper - lower, 1e-8)
    for path in paths.T:
        if not available.any():
            raise ValueError("not enough mutually novel designs; increase --screen")
        chosen = np.argmin(np.where(available, path, np.inf))
        choices.append(legal[chosen])
        available &= np.linalg.norm((points - points[chosen]) / span, axis=1) >= float(novelty_tol)
    return pool[choices], scores[choices]


def select_hybrid_batch(
    predictor,
    pool,
    attempted,
    lower,
    upper,
    sigma,
    exploit,
    explore,
    control,
    rng,
    rows=None,
    totals=None,
    use_local_delta=False,
    use_local_thompson=False,
    reference_design=None,
    reference_total=None,
    novelty_tol=0.03,
):
    """Mix low predicted mean, ensemble uncertainty, and random controls.

    Exploration is restricted to the colder half of the candidate cloud.  The
    random controls are drawn from the remaining legal candidates, providing a
    per-round estimate of the transformer's enrichment over random screening.
    """
    from ion_npe.active import active_ranking

    counts = np.asarray([exploit, explore, control], dtype=int)
    if np.any(counts < 0) or int(counts.sum()) < 1:
        raise ValueError("hybrid selection counts must be nonnegative and nonempty")
    _order, scores, admissible = rank_candidates(predictor, pool, sigma)
    raw_scores = np.array(scores, dtype=float, copy=True)
    uncertainty = predictor.epistemic_total_std(pool, float(sigma))
    raw_uncertainty = None if uncertainty is None else np.array(uncertainty, dtype=float, copy=True)
    if use_local_delta:
        scores, uncertainty = _local_delta_posterior(
            predictor, pool, rows, totals, lower, upper, sigma,
            fallback_scores=raw_scores, fallback_uncertainty=raw_uncertainty,
            reference_design=reference_design, reference_total=reference_total,
        )
    legal = np.flatnonzero(admissible & np.isfinite(scores))
    legal = np.asarray([
        i for i in legal if _novel(pool[i], attempted, lower, upper, tol=float(novelty_tol))
    ], dtype=int)
    if len(legal) < int(counts.sum()):
        raise ValueError("only {} legal novel candidates for {} hybrid slots".format(
            len(legal), int(counts.sum())
        ))

    if uncertainty is None:
        raise ValueError("hybrid exploration requires a mean ensemble")
    uncertainty = np.asarray(uncertainty, dtype=float)[legal]
    control_order = legal[rng.permutation(len(legal))]
    if use_local_thompson and int(explore) > 0:
        # `_local_delta_posterior` already stored one residual correction in
        # `scores`. Thompson sampling adds that correction itself, so it has
        # to start from the raw ensemble scores.
        if use_local_delta:
            thompson_scores = raw_scores[legal]
            thompson_uncertainty = None if raw_uncertainty is None else raw_uncertainty[legal]
        else:
            thompson_scores = scores[legal]
            thompson_uncertainty = uncertainty
        paths = _local_delta_thompson_paths(
            predictor, pool[legal], rows, totals, lower, upper, sigma,
            fallback_scores=thompson_scores,
            fallback_uncertainty=thompson_uncertainty,
            count=int(explore),
            rng=rng,
            reference_design=reference_design,
            reference_total=reference_total,
        )
        # Interleave the best unused point from every posterior draw.  This
        # yields one Thompson proposal per draw before considering any draw's
        # second choice, while the selector below still enforces novelty.
        explore_order = legal[np.argsort(paths, axis=0).reshape(-1)]
    else:
        active_local = active_ranking(scores[legal], uncertainty, phonon_quantile=0.5)
        explore_order = np.concatenate((
            legal[np.asarray(active_local, dtype=int)],
            legal[np.argsort(-np.nan_to_num(uncertainty, nan=-np.inf))],
        ))
    # Reserve the random controls before looking at model scores.  They are
    # therefore an unbiased sample of each legal proposal cloud rather than a
    # sample of the leftovers after exploitation.
    orders = (
        control_order,
        legal[np.argsort(scores[legal], kind="mergesort")],
        explore_order,
    )
    labels = ("control", "exploit", "explore")
    requested = (int(control), int(exploit), int(explore))
    chosen = []
    sources = []
    span = np.maximum(np.asarray(upper) - np.asarray(lower), 1e-8)
    for wanted, order, label in zip(requested, orders, labels):
        if int(wanted) == 0:
            continue
        before = len(chosen)
        for index in order:
            index = int(index)
            if index in chosen:
                continue
            if chosen and np.min(np.linalg.norm(
                (pool[np.asarray(chosen)] - pool[index]) / span, axis=1,
            )) < float(novelty_tol):
                continue
            chosen.append(index)
            sources.append(label)
            if len(chosen) - before == int(wanted):
                break
        if len(chosen) - before != int(wanted):
            raise ValueError("not enough mutually novel {} candidates; increase --screen".format(label))
    chosen = np.asarray(chosen, dtype=int)
    return pool[chosen], scores[chosen], np.asarray(sources, dtype="U8")


def _local_delta_thompson_paths(
    predictor,
    pool,
    rows,
    totals,
    lower,
    upper,
    sigma,
    fallback_scores,
    fallback_uncertainty,
    count,
    rng,
    reference_design=None,
    reference_total=None,
    max_points=256,
):
    """Draw correlated local log-score functions for Thompson exploration."""
    pool = np.asarray(pool, dtype=float)
    rows = np.asarray(rows, dtype=float)
    totals = np.asarray(totals, dtype=float)
    fallback_scores = np.asarray(fallback_scores, dtype=float)
    draws = int(count)
    if draws < 1:
        return np.empty((len(pool), 0), dtype=float)
    valid = np.flatnonzero(np.isfinite(totals) & (totals > 0.0))
    ensemble_log_std = np.zeros(len(pool), dtype=float)
    if fallback_uncertainty is not None:
        ensemble_log_std = (
            np.asarray(fallback_uncertainty, dtype=float)
            / np.maximum(fallback_scores, 1e-30)
            / np.log(10.0)
        )
        ensemble_log_std = np.nan_to_num(ensemble_log_std, nan=0.0, posinf=0.0, neginf=0.0)
    if len(valid) < 8:
        shock = ensemble_log_std[:, None] * rng.standard_normal((len(pool), draws))
        return np.log10(np.maximum(fallback_scores, 1e-30))[:, None] + shock

    if reference_design is None:
        incumbent_index = valid[int(np.argmin(totals[valid]))]
        incumbent = rows[incumbent_index]
        incumbent_total = float(totals[incumbent_index])
    else:
        incumbent = np.asarray(reference_design, dtype=float).reshape(-1)
        incumbent_total = float(reference_total)
        if incumbent.shape != (rows.shape[1],) or not np.isfinite(incumbent_total):
            raise ValueError("invalid local-GP reference design or total")
    span = np.maximum(np.asarray(upper) - np.asarray(lower), 1e-8)
    unit = (rows[valid] - lower) / span
    center = (incumbent - lower) / span
    nearest = np.argsort(np.linalg.norm(unit - center, axis=1))[:int(max_points)]
    chosen = valid[nearest]
    observed = (rows[chosen] - lower) / span
    candidates = (pool - lower) / span
    base_incumbent = float(np.asarray(
        predictor.expected_total(incumbent.reshape(1, -1), float(sigma))
    ).reshape(-1)[0])
    base_observed = np.asarray(predictor.expected_total(rows[chosen], float(sigma)), dtype=float)
    if not np.isfinite(base_observed).all() or not np.isfinite(base_incumbent):
        shock = ensemble_log_std[:, None] * rng.standard_normal((len(pool), draws))
        return np.log10(np.maximum(fallback_scores, 1e-30))[:, None] + shock
    residual = (
        np.log10(np.maximum(totals[chosen] / incumbent_total, 1e-30))
        - np.log10(np.maximum(base_observed / base_incumbent, 1e-30))
    )
    distances = pdist(observed)
    positive = distances[distances > 0]
    length = float(np.median(positive)) if len(positive) else 0.2
    length = float(np.clip(length, 0.03, 0.5))
    kernel = _matern(observed, observed, length)
    kernel.flat[::len(observed) + 1] += 1e-4
    try:
        solver = cho_factor(kernel, lower=True)
    except np.linalg.LinAlgError:
        shock = ensemble_log_std[:, None] * rng.standard_normal((len(pool), draws))
        return np.log10(np.maximum(fallback_scores, 1e-30))[:, None] + shock
    cross = _matern(candidates, observed, length)
    centered = residual - residual.mean()
    corrected_relative = (
        np.log10(np.maximum(fallback_scores / base_incumbent, 1e-30))
        + residual.mean() + cross @ cho_solve(solver, centered)
    )
    posterior = _matern(candidates, candidates, length) - cross @ cho_solve(solver, cross.T)
    posterior = (posterior + posterior.T) / 2.0
    residual_scale = max(float(np.std(residual)), 0.05)
    covariance = residual_scale ** 2 * posterior
    covariance.flat[::len(pool) + 1] += ensemble_log_std ** 2 + 1e-8
    try:
        factor = cholesky(covariance, lower=True)
    except np.linalg.LinAlgError:
        eigenvalue, eigenvector = np.linalg.eigh(covariance)
        factor = eigenvector @ np.diag(np.sqrt(np.maximum(eigenvalue, 1e-8)))
    paths = factor @ rng.standard_normal((len(pool), draws))
    return np.log10(max(incumbent_total, 1e-30)) + corrected_relative[:, None] + paths


def _local_delta_posterior(
    predictor,
    pool,
    rows,
    totals,
    lower,
    upper,
    sigma,
    fallback_scores,
    fallback_uncertainty,
    reference_design=None,
    reference_total=None,
    max_points=256,
):
    """Local GP correction for log improvement relative to the incumbent."""
    pool = np.asarray(pool, dtype=float)
    rows = np.asarray(rows, dtype=float)
    totals = np.asarray(totals, dtype=float)
    fallback_scores = np.asarray(fallback_scores, dtype=float)
    valid = np.flatnonzero(np.isfinite(totals) & (totals > 0.0))
    if len(valid) < 8:
        return fallback_scores, fallback_uncertainty

    if reference_design is None:
        incumbent_index = valid[int(np.argmin(totals[valid]))]
        incumbent = rows[incumbent_index]
        incumbent_total = float(totals[incumbent_index])
    else:
        incumbent = np.asarray(reference_design, dtype=float).reshape(-1)
        incumbent_total = float(reference_total)
        if incumbent.shape != (rows.shape[1],) or not np.isfinite(incumbent_total):
            raise ValueError("invalid local-GP reference design or total")
    span = np.maximum(np.asarray(upper) - np.asarray(lower), 1e-8)
    unit = (rows[valid] - lower) / span
    center = (incumbent - lower) / span
    nearest = np.argsort(np.linalg.norm(unit - center, axis=1))[:int(max_points)]
    chosen = valid[nearest]
    observed = (rows[chosen] - lower) / span
    candidates = (pool - lower) / span

    base_incumbent = float(np.asarray(
        predictor.expected_total(incumbent.reshape(1, -1), float(sigma))
    ).reshape(-1)[0])
    base_observed = np.asarray(predictor.expected_total(rows[chosen], float(sigma)), dtype=float)
    if not np.isfinite(base_observed).all() or not np.isfinite(base_incumbent):
        return fallback_scores, fallback_uncertainty
    residual = (
        np.log10(np.maximum(totals[chosen] / incumbent_total, 1e-30))
        - np.log10(np.maximum(base_observed / base_incumbent, 1e-30))
    )
    distances = pdist(observed)
    positive = distances[distances > 0]
    length = float(np.median(positive)) if len(positive) else 0.2
    length = float(np.clip(length, 0.03, 0.5))
    kernel = _matern(observed, observed, length)
    kernel.flat[::len(observed) + 1] += 1e-4
    try:
        solver = cho_factor(kernel, lower=True)
    except np.linalg.LinAlgError:
        return fallback_scores, fallback_uncertainty
    cross = _matern(candidates, observed, length)
    centered = residual - residual.mean()
    solved_residual = cho_solve(solver, centered)
    corrected = (
        np.log10(np.maximum(fallback_scores / base_incumbent, 1e-30))
        + residual.mean() + cross @ solved_residual
    )
    scores = incumbent_total * np.power(10.0, np.clip(corrected, -12.0, 12.0))

    solved_cross = cho_solve(solver, cross.T).T
    posterior_var = np.maximum(1.0 - np.sum(cross * solved_cross, axis=1), 0.0)
    residual_scale = max(float(np.std(residual)), 0.05)
    gp_log_std = residual_scale * np.sqrt(posterior_var)
    if fallback_uncertainty is None:
        ensemble_log_std = np.zeros(len(pool))
    else:
        ensemble_log_std = np.asarray(fallback_uncertainty, dtype=float)
        ensemble_log_std = ensemble_log_std / np.maximum(fallback_scores, 1e-30) / np.log(10.0)
    combined_log_std = np.sqrt(gp_log_std ** 2 + ensemble_log_std ** 2)
    # active_ranking logs this value, so 10**sigma preserves ordering by the
    # uncertainty of log improvement rather than by the absolute heating scale.
    uncertainty = np.power(10.0, np.clip(combined_log_std, -12.0, 12.0))
    return scores, uncertainty
