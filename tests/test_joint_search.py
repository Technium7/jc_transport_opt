"""Selection helpers for the joint search. No ion dynamics."""

import unittest

import numpy as np

from ion_npe.design import DesignSpace, N_OUTBOUND_GATES, expand_free_gates
from ion_npe.joint import (
    N_FREE_GATES, N_GATES, _admissible, _bounds, _draw, _draw_gaussian, _field_seed, _gaussian_std,
    _latin_bounds, _pin_heights, _range_mean, _pick_lowest, _unpack, project_joint_row,
    resample_heights, resample_return_gates, resample_symmetric_gates, return_is_mirrored,
    symmetric_waveform_scope,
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

    def test_a_mirrored_row_is_detected(self):
        space = DesignSpace()
        outbound = np.array([0.04, -0.01, 0.02, 0.01])
        row = project_joint_row(np.concatenate([space.nominal(), outbound]))
        self.assertTrue(return_is_mirrored(row))
        broken = np.array(row, copy=True)
        broken[-1] = 0.07
        self.assertFalse(return_is_mirrored(broken))

    def test_resample_return_keeps_outbound_and_breaks_the_mirror(self):
        space = DesignSpace()
        outbound = np.array([0.02, -0.01, 0.01, 0.005])
        mirrored = project_joint_row(np.concatenate([space.nominal(), outbound]))
        self.assertTrue(return_is_mirrored(mirrored))
        self.assertTrue(_admissible(_unpack(space, mirrored)))
        varied = resample_return_gates(mirrored, np.random.default_rng(0), n_per_row=12)
        self.assertEqual(varied.shape[1], space.dim + N_FREE_GATES)
        self.assertGreaterEqual(len(varied), 8)
        for row in varied:
            np.testing.assert_allclose(row[:-4], mirrored[:-4])
            self.assertTrue(_admissible(_unpack(space, row)))
        delta = np.max(np.abs(varied[:, -4:] + varied[:, -8:-4][:, ::-1]), axis=1)
        self.assertGreater(float(np.median(delta)), 1e-3)
        self.assertGreater(int(np.sum(~np.array([return_is_mirrored(row) for row in varied]))), 0)

    def test_free_mid_time_collection_draws_t_mid_and_keeps_the_outbound_gates(self):
        space = DesignSpace()
        outbound = np.array([0.02, -0.01, 0.01, 0.005])
        mirrored = project_joint_row(np.concatenate([space.nominal(), outbound]))
        self.assertTrue(return_is_mirrored(np.concatenate([mirrored, [0.48]])))
        varied = resample_return_gates(
            mirrored, np.random.default_rng(5), n_per_row=8, free_mid_time=True,
        )
        self.assertEqual(varied.shape[1], space.dim + N_FREE_GATES + 1)
        self.assertGreaterEqual(len(varied), 4)
        for row in varied:
            np.testing.assert_allclose(row[:space.dim + 4], mirrored[:space.dim + 4])
            self.assertGreaterEqual(float(row[-1]), 0.35)
            self.assertLess(float(row[-1]), 0.65)
            self.assertTrue(_admissible(_unpack(space, row)))
        self.assertGreater(float(np.ptp(varied[:, -1])), 0.02)
        plain = resample_return_gates(mirrored, np.random.default_rng(5), n_per_row=2)
        self.assertEqual(plain.shape[1], space.dim + N_FREE_GATES)

    def test_symmetric_collection_discards_an_independent_return(self):
        space = DesignSpace()
        outbound = np.array([0.02, -0.01, 0.01, 0.005])
        independent = np.concatenate([
            space.nominal(), outbound, np.array([0.08, -0.02, 0.03, -0.04]),
        ])
        self.assertFalse(return_is_mirrored(independent))
        restored = resample_symmetric_gates(independent)
        self.assertEqual(restored.shape, (1, space.dim + N_FREE_GATES))
        np.testing.assert_allclose(restored[0, :space.dim + 4], independent[:space.dim + 4])
        np.testing.assert_allclose(restored[0, -4:], -outbound[::-1])
        self.assertTrue(return_is_mirrored(restored[0]))
        self.assertFalse(np.allclose(restored[0, -4:], independent[-4:]))
        legacy = np.concatenate([space.nominal(), outbound])
        from_legacy = resample_symmetric_gates(legacy)
        np.testing.assert_allclose(from_legacy, restored)
        self.assertTrue(_admissible(_unpack(space, restored[0])))

    def test_symmetric_scope_mirrors_a_search_draw_and_resets(self):
        space = DesignSpace()
        outbound = np.array([0.02, -0.01, 0.01, 0.005])
        independent = np.concatenate([
            space.nominal(), outbound, np.array([0.08, -0.02, 0.03, -0.04]),
        ])
        untouched = project_joint_row(independent)
        self.assertFalse(return_is_mirrored(untouched))
        lower, upper = _bounds(space)
        center = project_joint_row(np.concatenate([space.nominal(), outbound]))
        with symmetric_waveform_scope(True):
            proposed = project_joint_row(independent)
            self.assertTrue(return_is_mirrored(proposed))
            drawn = _draw(
                np.random.default_rng(0), 6, center,
                np.full(center.size, 0.02), lower, upper, space,
            )
        self.assertTrue(all(return_is_mirrored(row) for row in drawn))
        self.assertFalse(return_is_mirrored(project_joint_row(independent)))

    def test_symmetric_waveform_rejects_a_free_mid_time(self):
        from ion_npe.surrogate.search import optimize_at_field
        with self.assertRaises(ValueError):
            optimize_at_field(
                "unused", "unused", symmetric_waveform=True, free_mid_time=True,
            )

    def test_symmetric_collection_rejects_a_free_mid_time(self):
        import tempfile
        from pathlib import Path
        from ion_npe.joint import collect_independent_return

        space = DesignSpace()
        outbound = np.array([0.02, -0.01, 0.01, 0.005])
        row = project_joint_row(np.concatenate([space.nominal(), outbound]))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.npz"
            np.savez(source, rows=row.reshape(1, -1))
            with self.assertRaises(ValueError):
                collect_independent_return(
                    Path(tmp) / "out.npz", source,
                    symmetric_waveform=True, free_mid_time=True, limit=1,
                )

    def test_resample_return_accepts_a_legacy_four_gate_row(self):
        space = DesignSpace()
        outbound = np.array([0.02, -0.01, 0.01, 0.005])
        legacy = np.concatenate([space.nominal(), outbound])
        self.assertEqual(legacy.size, 20)
        varied = resample_return_gates(legacy, np.random.default_rng(1), n_per_row=3)
        padded = project_joint_row(legacy)
        self.assertEqual(varied.shape, (3, 24))
        np.testing.assert_allclose(varied[:, :-4], np.repeat(padded[:-4][None, :], 3, axis=0))

    def test_pin_heights_holds_the_path_at_50_um(self):
        from ion_npe.constants import ION_HEIGHT
        space = DesignSpace()
        row = np.concatenate([space.nominal(), np.zeros(N_FREE_GATES)])
        row[space.names.index("h0_z")] = ION_HEIGHT + 0.2
        pinned = _pin_heights(row, space)
        z_index = [index for index, name in enumerate(space.names) if name.endswith("_z")]
        np.testing.assert_allclose(pinned[z_index], ION_HEIGHT)

    def test_resample_heights_stays_inside_a_one_micron_cap(self):
        from ion_npe.constants import ION_HEIGHT, L_SCALE

        space = DesignSpace(height_cap_m=1e-6)
        row = np.concatenate([space.nominal(), np.zeros(N_FREE_GATES)])
        varied = resample_heights(row, np.random.default_rng(4), n=12, height_cap_m=1e-6)
        self.assertEqual(varied.shape[0], 12)
        columns = [index for index, name in enumerate(space.names) if name.endswith("_z")]
        deviation_m = np.max(np.abs(varied[:, columns] - ION_HEIGHT)) * L_SCALE
        self.assertLessEqual(float(deviation_m), 1e-6 + 1e-12)
        np.testing.assert_allclose(
            np.delete(varied, columns, axis=1),
            np.repeat(np.delete(row, columns)[None, :], 12, axis=0),
        )

    def test_resample_return_keeps_source_heights_when_unfixed(self):
        from ion_npe.constants import ION_HEIGHT
        space = DesignSpace()
        row = project_joint_row(np.concatenate([space.nominal(), np.zeros(N_OUTBOUND_GATES)]))
        z_index = [index for index, name in enumerate(space.names) if name.endswith("_z")]
        row[z_index] = ION_HEIGHT + 0.08
        varied = resample_return_gates(
            row, np.random.default_rng(3), n_per_row=4, fix_height=False,
        )
        self.assertGreaterEqual(len(varied), 1)
        for drawn in varied:
            np.testing.assert_allclose(drawn[z_index], ION_HEIGHT + 0.08)
            np.testing.assert_allclose(drawn[:9], row[:9])

    def test_free_mid_time_is_opt_in_and_grows_the_joint_vector(self):
        from ion_npe.surrogate.layout import joint_dim, joint_tokens

        space = DesignSpace()
        lower, upper = _bounds(space)
        self.assertEqual(len(lower), space.dim + N_FREE_GATES)
        self.assertEqual(joint_dim(), space.dim + N_FREE_GATES)
        self.assertEqual(len(joint_tokens()), space.dim + N_FREE_GATES)
        wide_lo, wide_hi = _bounds(space, free_mid_time=True)
        self.assertEqual(len(wide_lo), space.dim + N_FREE_GATES + 1)
        self.assertEqual(joint_dim(free_mid_time=True), len(wide_lo))
        self.assertAlmostEqual(float(wide_lo[-1]), 0.35)
        self.assertAlmostEqual(float(wide_hi[-1]), 0.65)
        self.assertEqual(joint_tokens(free_mid_time=True)[-1].name, "t_mid")
        nine = np.concatenate([
            space.nominal(),
            [0.01, 0.02, 0.03, 0.04, 0.0, -0.04, -0.03, -0.02, -0.01],
        ])
        dropped = project_joint_row(nine)
        self.assertEqual(dropped.size, space.dim + N_FREE_GATES)
        self.assertAlmostEqual(float(dropped[-1]), -0.01)
        row = np.concatenate([space.nominal(), np.zeros(N_FREE_GATES), [0.48]])
        kept = project_joint_row(row)
        self.assertEqual(kept.size, row.size)
        self.assertAlmostEqual(float(kept[-1]), 0.48)
        design = _unpack(space, kept)
        self.assertAlmostEqual(design.t_mid, 0.48)
        self.assertEqual(float(design.gate_offsets[4]), 0.0)
        self.assertTrue(_admissible(design))


if __name__ == "__main__":
    unittest.main()
