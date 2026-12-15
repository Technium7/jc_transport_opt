"""Local Thompson sampling applies the GP residual correction once."""

import unittest
from unittest.mock import patch

import numpy as np

from ion_npe.surrogate.acquisition import (
    _local_delta_thompson_paths,
    select_hybrid_batch,
)


class _SlopePredictor:
    def expected_total(self, rows, sigma):
        rows = np.atleast_2d(np.asarray(rows, dtype=float))
        return 20.0 + 10.0 * rows[:, 0]

    def epistemic_total_std(self, rows, sigma):
        return np.zeros(len(np.atleast_2d(rows)), dtype=float)


class _QuietRng:
    def permutation(self, n):
        return np.arange(int(n))

    def standard_normal(self, size):
        return np.zeros(size)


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

        def rank_without_geometry(predictor, pool, sigma):
            scores = np.asarray(predictor.expected_total(pool, sigma), dtype=float)
            return np.argsort(scores), scores, np.ones(len(pool), dtype=bool)

        with patch("ion_npe.surrogate.acquisition.rank_candidates", rank_without_geometry):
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


if __name__ == "__main__":
    unittest.main()
