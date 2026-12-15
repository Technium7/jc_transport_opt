"""Local Thompson sampling uses one GP residual correction and its covariance."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from ion_npe.surrogate.acquisition import (
    _exploitation_scores,
    _fit_local_delta,
    _local_delta_draws,
    _local_delta_mean,
    _local_delta_thompson_paths,
    _posterior_covariance,
    _unit_rows,
    local_delta_fallback_counts,
    reset_local_delta_fallbacks,
    select_hybrid_batch,
)


class _SlopePredictor:
    def __init__(self, scale=0.0):
        self.scale = float(scale)

    def expected_total(self, rows, sigma):
        rows = np.atleast_2d(np.asarray(rows, dtype=float))
        return 20.0 + 10.0 * rows[:, 0]

    def epistemic_total_std(self, rows, sigma):
        return np.full(len(np.atleast_2d(rows)), self.scale, dtype=float)


class _UnitPredictor:
    def __init__(self, scale=0.0):
        self.scale = float(scale)

    def expected_total(self, rows, sigma):
        return np.ones(len(np.atleast_2d(rows)), dtype=float)

    def epistemic_total_std(self, rows, sigma):
        return np.full(len(np.atleast_2d(rows)), self.scale, dtype=float)


class _QuietRng:
    def permutation(self, n):
        return np.arange(int(n))

    def standard_normal(self, size):
        return np.zeros(size)


class _FixedRng:
    def __init__(self, draws):
        self.draws = np.asarray(draws, dtype=float)

    def permutation(self, n):
        return np.arange(int(n))

    def standard_normal(self, size):
        return np.array(self.draws, dtype=float, copy=True).reshape(size)


def _rank_without_geometry(predictor, pool, sigma):
    scores = np.asarray(predictor.expected_total(pool, sigma), dtype=float)
    return np.argsort(scores), scores, np.ones(len(pool), dtype=bool)


def _analytical_covariance(observed, candidates, residual, length):
    def matern(left, right):
        distance = (np.sqrt(3.0) / length) * cdist(left, right)
        return (1.0 + distance) * np.exp(-distance)

    kernel = matern(observed, observed)
    kernel.flat[::len(observed) + 1] += 1e-4
    cross = matern(candidates, observed)
    posterior = matern(candidates, candidates) - cross @ cho_solve(cho_factor(kernel, lower=True), cross.T)
    posterior = (posterior + posterior.T) / 2.0
    covariance = max(float(np.std(residual)), 0.05) ** 2 * posterior
    covariance.flat[::len(candidates) + 1] += 1e-8
    return covariance


class LocalThompsonResidualTests(unittest.TestCase):
    def test_exploration_adds_the_gp_residual_once(self):
        xs = np.linspace(0.05, 0.95, 16)
        rows = np.column_stack([xs, np.full(16, 0.4)])
        totals = 30.0 + 4.0 * rows[:, 0]
        lower = np.zeros(2)
        upper = np.ones(2)
        pool = np.array([[0.15, 0.4], [0.45, 0.4], [0.75, 0.4]])
        reference = rows[0]
        reference_total = float(totals[0])
        predictor = _SlopePredictor()
        raw = predictor.expected_total(pool, 10.0)
        quiet = _QuietRng()
        once = _local_delta_thompson_paths(
            predictor, pool, rows, totals, lower, upper, 10.0,
            fallback_scores=raw, fallback_uncertainty=np.zeros(len(pool)),
            count=1, rng=quiet, reference_design=reference, reference_total=reference_total,
        )[:, 0]
        # Feeding the once-corrected linear scores back in adds the residual again.
        twice = _local_delta_thompson_paths(
            predictor, pool, rows, totals, lower, upper, 10.0,
            fallback_scores=np.power(10.0, once),
            fallback_uncertainty=np.zeros(len(pool)),
            count=1, rng=quiet, reference_design=reference, reference_total=reference_total,
        )[:, 0]
        self.assertNotEqual(int(np.argmin(once)), int(np.argmin(twice)))

        with patch("ion_npe.surrogate.acquisition.rank_candidates", _rank_without_geometry):
            chosen, _scores, sources = select_hybrid_batch(
                predictor, pool, np.zeros((0, 2)), lower, upper, 10.0,
                0, 1, 0, _QuietRng(),
                rows=rows, totals=totals,
                use_local_delta=True, use_local_thompson=True,
                reference_design=reference, reference_total=reference_total,
            )
        self.assertEqual(list(sources), ["explore"])
        np.testing.assert_allclose(chosen[0], pool[int(np.argmin(once))])
        self.assertFalse(np.allclose(chosen[0], pool[int(np.argmin(twice))]))

    def test_unit_reference_residual_is_one_half_not_one_quarter(self):
        rows = np.column_stack([
            np.linspace(0.05, 0.95, 8),
            np.full(8, 0.2),
        ])
        totals = np.full(8, 0.5)
        lower = np.zeros(2)
        upper = np.ones(2)
        pool = np.array([[0.4, 0.2]])
        predictor = _UnitPredictor()
        with patch("ion_npe.surrogate.acquisition.rank_candidates", _rank_without_geometry):
            chosen, scores, sources = select_hybrid_batch(
                predictor, pool, np.zeros((0, 2)), lower, upper, 10.0,
                1, 0, 0, _QuietRng(),
                rows=rows, totals=totals,
                use_local_delta=True, use_local_thompson=True,
                reference_design=rows[0], reference_total=1.0,
            )
        self.assertEqual(list(sources), ["exploit"])
        np.testing.assert_allclose(chosen[0], pool[0])
        np.testing.assert_allclose(scores, [0.5])
        self.assertGreater(abs(float(scores[0]) - 0.25), 0.1)

    def test_zero_innovation_draws_match_log_exploitation_scores(self):
        xs = np.linspace(0.05, 0.95, 12)
        rows = np.column_stack([xs, np.full(12, 0.3)])
        totals = 8.0 + 3.0 * rows[:, 0]
        lower = np.zeros(2)
        upper = np.ones(2)
        pool = np.array([[0.2, 0.3], [0.5, 0.3], [0.8, 0.3]])
        reference = rows[3]
        reference_total = float(totals[3])
        predictor = _SlopePredictor()
        self.assertNotAlmostEqual(float(predictor.expected_total(reference.reshape(1, -1), 10.0)[0]), 1.0)
        self.assertNotAlmostEqual(reference_total, 1.0)
        raw = predictor.expected_total(pool, 10.0)
        fit, status = _fit_local_delta(
            predictor, rows, totals, lower, upper, 10.0,
            reference_design=reference, reference_total=reference_total,
        )
        self.assertEqual(status, "ok")
        units = _unit_rows(pool, lower, upper)
        _mean, relative = _local_delta_mean(fit, units, raw)
        scores = _exploitation_scores(fit, relative)
        draws = _local_delta_draws(fit, units, raw, 1, _QuietRng())[:, 0]
        self.assertFalse(np.allclose(relative, relative[0]))
        np.testing.assert_allclose(draws, np.log10(scores), rtol=1e-10, atol=1e-10)
        with patch("ion_npe.surrogate.acquisition.rank_candidates", _rank_without_geometry):
            chosen, chosen_scores, sources = select_hybrid_batch(
                predictor, pool, np.zeros((0, 2)), lower, upper, 10.0,
                0, 1, 0, _QuietRng(),
                rows=rows, totals=totals,
                use_local_delta=True, use_local_thompson=True,
                reference_design=reference, reference_total=reference_total,
            )
        self.assertEqual(list(sources), ["explore"])
        np.testing.assert_allclose(chosen[0], pool[int(np.argmin(scores))])
        np.testing.assert_allclose(chosen_scores, [scores[int(np.argmin(scores))]])

    def test_joint_covariance_matches_the_analytical_gp(self):
        rows = np.column_stack([
            np.linspace(0.1, 0.9, 8),
            np.linspace(0.2, 0.8, 8),
        ])
        totals = np.array([1.2, 0.8, 1.5, 0.7, 1.1, 0.9, 1.4, 0.6])
        lower = np.zeros(2)
        upper = np.ones(2)
        pool = np.array([[0.25, 0.35], [0.55, 0.45], [0.8, 0.7]])
        predictor = _UnitPredictor()
        reference = rows[0]
        reference_total = 2.0
        fit, status = _fit_local_delta(
            predictor, rows, totals, lower, upper, 10.0,
            reference_design=reference, reference_total=reference_total,
        )
        self.assertEqual(status, "ok")
        observed = _unit_rows(rows, lower, upper)
        base = predictor.expected_total(rows, 10.0)
        base_reference = float(predictor.expected_total(reference.reshape(1, -1), 10.0)[0])
        residual = (
            np.log10(totals / reference_total)
            - np.log10(base / base_reference)
        )
        expected = _analytical_covariance(
            observed, _unit_rows(pool, lower, upper), residual, fit.length,
        )
        np.testing.assert_allclose(
            _posterior_covariance(fit, _unit_rows(pool, lower, upper)),
            expected, rtol=1e-10, atol=1e-12,
        )

    def test_ensemble_uncertainty_does_not_change_gp_draws(self):
        xs = np.linspace(0.05, 0.95, 10)
        rows = np.column_stack([xs, np.full(10, 0.4)])
        totals = 12.0 + 2.0 * rows[:, 0]
        lower = np.zeros(2)
        upper = np.ones(2)
        pool = np.array([[0.2, 0.4], [0.5, 0.4], [0.8, 0.4]])
        reference = rows[0]
        reference_total = float(totals[0])
        recorded = []
        real_factor = __import__(
            "ion_npe.surrogate.acquisition", fromlist=["cholesky"]
        ).cholesky

        def spy(matrix, lower=True):
            recorded.append(np.array(matrix, copy=True))
            return real_factor(matrix, lower=lower)

        shock = np.array([4.0, -3.0, 2.5, -1.0, 0.5, -2.0])
        chosen = []
        with patch("ion_npe.surrogate.acquisition.rank_candidates", _rank_without_geometry), \
                patch("ion_npe.surrogate.acquisition.cholesky", spy):
            for scale in (0.0, 6.0):
                picked, _scores, _sources = select_hybrid_batch(
                    _SlopePredictor(scale), pool, np.zeros((0, 2)), lower, upper, 10.0,
                    0, 2, 0, _FixedRng(shock),
                    rows=rows, totals=totals,
                    use_local_delta=True, use_local_thompson=True,
                    reference_design=reference, reference_total=reference_total,
                )
                chosen.append(picked)
        self.assertEqual(len(recorded), 2)
        np.testing.assert_allclose(recorded[0], recorded[1])
        np.testing.assert_allclose(chosen[0], chosen[1])

    def test_reproducible_and_distinct_selections(self):
        rows = np.column_stack([
            np.linspace(0.05, 0.95, 9),
            np.full(9, 0.25),
        ])
        totals = 5.0 + rows[:, 0]
        lower = np.zeros(2)
        upper = np.ones(2)
        pool = np.array([[0.15, 0.25], [0.55, 0.25], [0.9, 0.25]])
        reference = rows[0]
        reference_total = float(totals[0])

        def pick(rng):
            with patch("ion_npe.surrogate.acquisition.rank_candidates", _rank_without_geometry):
                chosen, _scores, sources = select_hybrid_batch(
                    _SlopePredictor(), pool, np.zeros((0, 2)), lower, upper, 10.0,
                    0, 1, 0, rng,
                    rows=rows, totals=totals,
                    use_local_delta=True, use_local_thompson=True,
                    reference_design=reference, reference_total=reference_total,
                )
            self.assertEqual(list(sources), ["explore"])
            return chosen

        first = pick(np.random.default_rng(4))
        second = pick(np.random.default_rng(4))
        np.testing.assert_allclose(first, second)
        flipped = pick(_FixedRng(np.array([30.0, -30.0, 30.0])))
        stayed = pick(_FixedRng(np.zeros(3)))
        self.assertFalse(np.allclose(flipped, stayed))

    def test_fallbacks_are_counted_separately(self):
        lower = np.zeros(2)
        upper = np.ones(2)
        pool = np.array([[0.4, 0.2]])
        reset_local_delta_fallbacks()
        short_rows = np.column_stack([np.linspace(0.1, 0.7, 7), np.full(7, 0.2)])
        with patch("ion_npe.surrogate.acquisition.rank_candidates", _rank_without_geometry):
            _chosen, scores, _sources = select_hybrid_batch(
                _UnitPredictor(), pool, np.zeros((0, 2)), lower, upper, 10.0,
                1, 0, 0, _QuietRng(),
                rows=short_rows, totals=np.full(7, 0.5),
                use_local_delta=True, use_local_thompson=True,
                reference_design=short_rows[0], reference_total=1.0,
            )
        np.testing.assert_allclose(scores, [1.0])
        self.assertEqual(local_delta_fallback_counts()["insufficient"], 1)
        self.assertEqual(local_delta_fallback_counts()["factorization"], 0)

        reset_local_delta_fallbacks()
        rows = np.column_stack([np.linspace(0.05, 0.95, 8), np.full(8, 0.2)])

        def broken_factor(*_args, **_kwargs):
            raise np.linalg.LinAlgError("singular")

        with patch("ion_npe.surrogate.acquisition.rank_candidates", _rank_without_geometry), \
                patch("ion_npe.surrogate.acquisition.cho_factor", broken_factor):
            _chosen, scores, _sources = select_hybrid_batch(
                _UnitPredictor(), pool, np.zeros((0, 2)), lower, upper, 10.0,
                1, 0, 0, _QuietRng(),
                rows=rows, totals=np.full(8, 0.5),
                use_local_delta=True, use_local_thompson=True,
                reference_design=rows[0], reference_total=1.0,
            )
        np.testing.assert_allclose(scores, [1.0])
        self.assertEqual(local_delta_fallback_counts()["factorization"], 1)
        self.assertEqual(local_delta_fallback_counts()["insufficient"], 0)

    def test_local_thompson_disabled_skips_the_joint_covariance(self):
        rows = np.column_stack([np.linspace(0.05, 0.95, 8), np.full(8, 0.2)])
        lower = np.zeros(2)
        upper = np.ones(2)
        pool = np.array([[0.2, 0.2], [0.6, 0.2]])

        def forbid_dense(*_args, **_kwargs):
            raise AssertionError("dense candidate covariance was formed")

        with patch("ion_npe.surrogate.acquisition.rank_candidates", _rank_without_geometry), \
                patch("ion_npe.surrogate.acquisition.cholesky", forbid_dense):
            _chosen, scores, sources = select_hybrid_batch(
                _UnitPredictor(), pool, np.zeros((0, 2)), lower, upper, 10.0,
                0, 1, 0, _QuietRng(),
                rows=rows, totals=np.full(8, 0.5),
                use_local_delta=True, use_local_thompson=False,
                reference_design=rows[0], reference_total=1.0,
            )
        self.assertEqual(list(sources), ["explore"])
        np.testing.assert_allclose(scores, [0.5])


if __name__ == "__main__":
    unittest.main()
