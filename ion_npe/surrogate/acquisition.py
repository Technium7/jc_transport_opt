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
    fit = None
    if use_local_delta or use_local_thompson:
        fit, _status = _consume_local_delta_fit(
            predictor, rows, totals, lower, upper, sigma,
            reference_design=reference_design, reference_total=reference_total,
        )
        if use_local_delta and fit is not None:
            units = _unit_rows(pool, lower, upper)
            _mean_log, relative = _local_delta_mean(fit, units, raw_scores)
            scores = _exploitation_scores(fit, relative)
            if not (use_local_thompson and int(explore) > 0):
                uncertainty = _ranking_uncertainty(fit, units, raw_scores, raw_uncertainty)
        elif use_local_delta:
            scores = raw_scores
            uncertainty = raw_uncertainty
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
        # One GP fit supplies the exploitation mean. A Thompson draw adds only
        # a zero-mean sample from that posterior, not a second residual and
        # not the ensemble uncertainty used by deterministic exploration.
        if fit is not None:
            paths = _local_delta_draws(
                fit, _unit_rows(pool[legal], lower, upper), raw_scores[legal],
                int(explore), rng,
            )
        else:
            paths = _ensemble_fallback_paths(
                raw_scores[legal],
                None if raw_uncertainty is None else raw_uncertainty[legal],
                int(explore), rng,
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


_FALLBACK_COUNTS = {"insufficient": 0, "nonfinite": 0, "factorization": 0}


def local_delta_fallback_counts():
    """How often the shared local GP declined to correct or draw."""
    return dict(_FALLBACK_COUNTS)


def reset_local_delta_fallbacks():
    for key in _FALLBACK_COUNTS:
        _FALLBACK_COUNTS[key] = 0


class _LocalDeltaFit:
    """One local log-residual GP, shared by exploitation and Thompson draws."""

    def __init__(
        self, incumbent_total, base_incumbent, residual_mean, residual_scale,
        length, solver, observed, solved_residual,
    ):
        self.incumbent_total = float(incumbent_total)
        self.base_incumbent = float(base_incumbent)
        self.residual_mean = float(residual_mean)
        self.residual_scale = float(residual_scale)
        self.length = float(length)
        self.solver = solver
        self.observed = np.asarray(observed, dtype=float)
        self.solved_residual = np.asarray(solved_residual, dtype=float)


def _unit_rows(rows, lower, upper):
    span = np.maximum(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float), 1e-8)
    return (np.asarray(rows, dtype=float) - np.asarray(lower, dtype=float)) / span


def _fit_local_delta(
    predictor, rows, totals, lower, upper, sigma,
    reference_design=None, reference_total=None, max_points=256,
):
    """Fit the local residual GP. The status is ok, insufficient, nonfinite, or factorization."""
    rows = np.asarray(rows, dtype=float)
    totals = np.asarray(totals, dtype=float)
    valid = np.flatnonzero(np.isfinite(totals) & (totals > 0.0))
    if len(valid) < 8:
        return None, "insufficient"
    if reference_design is None:
        incumbent_index = valid[int(np.argmin(totals[valid]))]
        incumbent = rows[incumbent_index]
        incumbent_total = float(totals[incumbent_index])
    else:
        incumbent = np.asarray(reference_design, dtype=float).reshape(-1)
        incumbent_total = float(reference_total)
        if incumbent.shape != (rows.shape[1],) or not np.isfinite(incumbent_total):
            raise ValueError("invalid local-GP reference design or total")
    unit = _unit_rows(rows[valid], lower, upper)
    center = _unit_rows(incumbent.reshape(1, -1), lower, upper)[0]
    nearest = np.argsort(np.linalg.norm(unit - center, axis=1))[:int(max_points)]
    chosen = valid[nearest]
    observed = _unit_rows(rows[chosen], lower, upper)
    base_incumbent = float(np.asarray(
        predictor.expected_total(incumbent.reshape(1, -1), float(sigma))
    ).reshape(-1)[0])
    base_observed = np.asarray(predictor.expected_total(rows[chosen], float(sigma)), dtype=float)
    if not np.isfinite(base_observed).all() or not np.isfinite(base_incumbent):
        return None, "nonfinite"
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
        return None, "factorization"
    solved_residual = cho_solve(solver, residual - residual.mean())
    fit = _LocalDeltaFit(
        incumbent_total, base_incumbent, residual.mean(),
        max(float(np.std(residual)), 0.05), length, solver, observed, solved_residual,
    )
    return fit, "ok"


def _consume_local_delta_fit(*args, **kwargs):
    fit, status = _fit_local_delta(*args, **kwargs)
    if status != "ok":
        _FALLBACK_COUNTS[status] += 1
    return fit, status


def _local_delta_mean(fit, candidates, raw_scores):
    """Log10 posterior mean on one scale: base(d) + mu(d)."""
    raw_scores = np.asarray(raw_scores, dtype=float)
    cross = _matern(candidates, fit.observed, fit.length)
    relative = (
        np.log10(np.maximum(raw_scores / fit.base_incumbent, 1e-30))
        + fit.residual_mean + cross @ fit.solved_residual
    )
    mean_log = np.log10(max(fit.incumbent_total, 1e-30)) + relative
    return mean_log, relative


def _exploitation_scores(fit, relative):
    return fit.incumbent_total * np.power(10.0, np.clip(relative, -12.0, 12.0))


def _ranking_uncertainty(fit, candidates, raw_scores, fallback_uncertainty):
    """Diagonal uncertainty for deterministic exploration. Not used by Thompson draws."""
    cross = _matern(candidates, fit.observed, fit.length)
    solved_cross = cho_solve(fit.solver, cross.T).T
    posterior_var = np.maximum(1.0 - np.sum(cross * solved_cross, axis=1), 0.0)
    gp_log_std = fit.residual_scale * np.sqrt(posterior_var)
    if fallback_uncertainty is None:
        ensemble_log_std = np.zeros(len(candidates))
    else:
        ensemble_log_std = np.asarray(fallback_uncertainty, dtype=float)
        ensemble_log_std = ensemble_log_std / np.maximum(raw_scores, 1e-30) / np.log(10.0)
        ensemble_log_std = np.nan_to_num(ensemble_log_std, nan=0.0, posinf=0.0, neginf=0.0)
    combined_log_std = np.sqrt(gp_log_std ** 2 + ensemble_log_std ** 2)
    # active_ranking logs this value, so 10**sigma preserves ordering by the
    # uncertainty of log improvement rather than by the absolute heating scale.
    return np.power(10.0, np.clip(combined_log_std, -12.0, 12.0))


def _posterior_covariance(fit, candidates):
    """Joint residual covariance. Formed only for Thompson candidates."""
    cross = _matern(candidates, fit.observed, fit.length)
    posterior = _matern(candidates, candidates, fit.length) - cross @ cho_solve(fit.solver, cross.T)
    posterior = (posterior + posterior.T) / 2.0
    covariance = fit.residual_scale ** 2 * posterior
    covariance.flat[::len(candidates) + 1] += 1e-8
    return covariance


def _factor_covariance(covariance):
    try:
        return cholesky(covariance, lower=True)
    except np.linalg.LinAlgError:
        eigenvalue, eigenvector = np.linalg.eigh(covariance)
        return eigenvector @ np.diag(np.sqrt(np.maximum(eigenvalue, 1e-8)))


def _local_delta_draws(fit, candidates, raw_scores, count, rng):
    mean_log, _relative = _local_delta_mean(fit, candidates, raw_scores)
    factor = _factor_covariance(_posterior_covariance(fit, candidates))
    shock = factor @ rng.standard_normal((len(candidates), int(count)))
    return mean_log[:, None] + shock


def _ensemble_log_std(raw_scores, fallback_uncertainty):
    if fallback_uncertainty is None:
        return np.zeros(len(raw_scores), dtype=float)
    ensemble_log_std = (
        np.asarray(fallback_uncertainty, dtype=float)
        / np.maximum(np.asarray(raw_scores, dtype=float), 1e-30)
        / np.log(10.0)
    )
    return np.nan_to_num(ensemble_log_std, nan=0.0, posinf=0.0, neginf=0.0)


def _ensemble_fallback_paths(raw_scores, fallback_uncertainty, count, rng):
    raw_scores = np.asarray(raw_scores, dtype=float)
    shock = _ensemble_log_std(raw_scores, fallback_uncertainty)[:, None] * rng.standard_normal(
        (len(raw_scores), int(count))
    )
    return np.log10(np.maximum(raw_scores, 1e-30))[:, None] + shock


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
    fallback_scores = np.asarray(fallback_scores, dtype=float)
    draws = int(count)
    if draws < 1:
        return np.empty((len(pool), 0), dtype=float)
    fit, _status = _consume_local_delta_fit(
        predictor, rows, totals, lower, upper, sigma,
        reference_design=reference_design, reference_total=reference_total,
        max_points=max_points,
    )
    if fit is None:
        return _ensemble_fallback_paths(fallback_scores, fallback_uncertainty, draws, rng)
    return _local_delta_draws(
        fit, _unit_rows(pool, lower, upper), fallback_scores, draws, rng,
    )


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
    fallback_scores = np.asarray(fallback_scores, dtype=float)
    fit, _status = _fit_local_delta(
        predictor, rows, totals, lower, upper, sigma,
        reference_design=reference_design, reference_total=reference_total,
        max_points=max_points,
    )
    if fit is None:
        return fallback_scores, fallback_uncertainty
    candidates = _unit_rows(pool, lower, upper)
    _mean_log, relative = _local_delta_mean(fit, candidates, fallback_scores)
    scores = _exploitation_scores(fit, relative)
    uncertainty = _ranking_uncertainty(fit, candidates, fallback_scores, fallback_uncertainty)
    return scores, uncertainty
