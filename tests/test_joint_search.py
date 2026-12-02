"""Selection helpers for the joint search. No ion dynamics."""

import unittest

import numpy as np

from ion_npe.design import DesignSpace, N_OUTBOUND_GATES, expand_free_gates
from ion_npe.constants import ION_HEIGHT
from ion_npe.joint import (
    N_FREE_GATES, N_GATES, _bounds, _draw, _draw_gaussian, _field_seed, _gaussian_std, _latin_bounds, _range_mean,
    _pick_lowest, _std, _unpack, height_pin_columns, pin_height_rows, project_joint_row,
)


class JointSearchTests(unittest.TestCase):
    def test_pick_lowest_is_best_first(self):
        scores = np.array([4.0, 0.5, 3.0, 0.2])
        self.assertEqual(_pick_lowest(scores, 2), [3, 1])

    def test_search_stores_eight_waveform_gates(self):
        space = DesignSpace()
        self.assertEqual(N_GATES, 9)
        self.assertEqual(N_FREE_GATES, 8)
        self.assertEqual(N_OUTBOUND_GATES, 4)
        lower, upper = _bounds(space)
        self.assertEqual(len(lower), space.dim + N_FREE_GATES)
        free = np.array([0.04, -0.01, 0.02, 0.01, 0.03, -0.02, 0.015, -0.005])
        design = _unpack(space, np.concatenate([space.nominal(), free]))
        out = design.gate_offsets
        np.testing.assert_allclose(out, expand_free_gates(free))
        self.assertEqual(float(out[4]), 0.0)
        self.assertAlmostEqual(float(out[0]), 0.04)
        self.assertAlmostEqual(float(out[1]), -0.01)
        self.assertAlmostEqual(float(out[2]), 0.02)
        self.assertAlmostEqual(float(out[3]), 0.01)
        self.assertAlmostEqual(float(out[5]), 0.03)
        self.assertAlmostEqual(float(out[8]), -0.005)

    def test_a_saved_nine_gate_row_drops_the_center_and_keeps_both_sides(self):
        space = DesignSpace()
        legacy = np.array([0.04, -0.01, 0.02, 0.01, 0.9, 0.03, -0.02, 0.01, -0.05])
        row = project_joint_row(np.concatenate([space.nominal(), legacy]))
        self.assertEqual(len(row), space.dim + N_FREE_GATES)
        np.testing.assert_allclose(row[-N_FREE_GATES:], [0.04, -0.01, 0.02, 0.01, 0.03, -0.02, 0.01, -0.05])
        design = _unpack(space, row)
        self.assertEqual(float(design.gate_offsets[4]), 0.0)
        self.assertAlmostEqual(float(design.gate_offsets[5]), 0.03)

    def test_a_four_gate_row_is_padded_by_mirroring(self):
        space = DesignSpace()
        outbound = np.array([0.04, -0.01, 0.02, 0.01])
        row = project_joint_row(np.concatenate([space.nominal(), outbound]))
        self.assertEqual(len(row), space.dim + 8)
        np.testing.assert_allclose(row[-8:], [0.04, -0.01, 0.02, 0.01, -0.01, -0.02, 0.01, -0.04])
        from ion_npe.surrogate.layout import JOINT_DIM, pad_legacy_joint_rows
        self.assertEqual(JOINT_DIM, 24)
        padded = pad_legacy_joint_rows(row[:20])
        np.testing.assert_allclose(padded[0], row)

    def test_latin_box_is_a_neighborhood_of_the_nominal_path(self):
        space = DesignSpace()
        lower, upper = _bounds(space)
        nominal = np.concatenate([space.nominal(), np.zeros(N_FREE_GATES)])
        lo, hi = _latin_bounds(space, lower, upper, center=nominal, scale=1.0)
        self.assertTrue(np.all(lo >= lower - 1e-12))
        self.assertTrue(np.all(hi <= upper + 1e-12))
        self.assertTrue(np.all(lo < hi))
        self.assertTrue(np.all(lo <= nominal))
        self.assertTrue(np.all(nominal <= hi))
        # Junction span is 20% of the full box; the first coordinate is ai.
        self.assertAlmostEqual(float(hi[0] - lo[0]), 0.40 * float(upper[0] - lower[0]))
        # Free gates stay within 0.08 of the path.
        self.assertAlmostEqual(float(hi[-1] - lo[-1]), 0.16)
        # A larger scale still cannot leave the legal box.
        wide_lo, wide_hi = _latin_bounds(space, lower, upper, center=nominal, scale=10.0)
        np.testing.assert_allclose(wide_lo, lower)
        np.testing.assert_allclose(wide_hi, upper)

    def test_gaussian_variance_is_the_uniform_range(self):
        space = DesignSpace()
        lower, upper = _bounds(space)
        std = _gaussian_std(lower, upper)
        np.testing.assert_allclose(std ** 2, (upper - lower) ** 2 / 12.0)
        mean = _range_mean(lower, upper)
        np.testing.assert_allclose(mean, 0.5 * (lower + upper))
        self.assertNotIn("curve_a", space.names)
        self.assertNotEqual(_field_seed(0, 0.0), _field_seed(0, 0.1))
        self.assertNotEqual(_field_seed(0, 0.1), _field_seed(0, 10.0))
        rows = _draw_gaussian(np.random.default_rng(0), 30, mean, lower, upper, space)
        self.assertEqual(rows.shape, (30, len(lower)))
        self.assertTrue(np.all(rows >= lower - 1e-12))
        self.assertTrue(np.all(rows <= upper + 1e-12))
        self.assertTrue(np.all(np.isfinite(rows)))

    def test_fix_height_pins_the_seven_height_controls(self):
        space = DesignSpace()
        lower, upper = _bounds(space)
        pinned = height_pin_columns(space)
        self.assertEqual(list(pinned), [9, 10, 11, 12, 13, 14, 15])
        mean = _range_mean(lower, upper)
        mean[pinned] = ION_HEIGHT + 0.1
        std = _std(space, lower, upper, 0.03)
        drawn = _draw(np.random.default_rng(1), 20, mean, std, lower, upper, space, pinned=pinned)
        np.testing.assert_allclose(drawn[:, pinned], ION_HEIGHT)
        gauss = _draw_gaussian(np.random.default_rng(2), 20, mean, lower, upper, space, pinned=pinned)
        np.testing.assert_allclose(gauss[:, pinned], ION_HEIGHT)
        varied = np.vstack([mean, drawn[0]])
        varied[:, pinned] = ION_HEIGHT + 0.25
        np.testing.assert_allclose(pin_height_rows(varied, space)[:, pinned], ION_HEIGHT)


if __name__ == "__main__":
    unittest.main()
