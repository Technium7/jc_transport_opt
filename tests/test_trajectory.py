"""Trajectory geometry, including a free ion height."""

import unittest

import numpy as np

from ion_npe.constants import ION_HEIGHT
from ion_npe.dataset import design_is_admissible
from ion_npe.design import DesignSpace, N_INTERIOR, symmetric_gate_offsets
from ion_npe.trajectory import (
    MIRROR_HAT,
    control_polygon,
    end_point,
    height_fractions,
    height_within_cap,
    path_height,
    one_sided_time_gates,
    path_geometry,
    s_of_tau,
    time_gate_samples,
    waveform_time_gates,
)


class TrajectoryTests(unittest.TestCase):
    def test_time_spline_is_cubic(self):
        from ion_npe.trajectory import _spline_basis, _spline_dbasis

        self.assertEqual(_spline_basis(0.4).size, 4)
        self.assertEqual(_spline_dbasis(0.4).size, 4)

    def test_time_law_starts_and_ends_at_rest(self):
        tau = np.linspace(0.0, 1.0, 40)
        distance = s_of_tau(tau, (3.0, 1.5), n_gates=8)
        self.assertAlmostEqual(distance[0], 0.0, places=8)
        self.assertAlmostEqual(distance[-1], 1.0, places=8)
        self.assertTrue(np.all(np.diff(distance) >= -1e-8))
        zeros = np.zeros(7)
        np.testing.assert_allclose(
            s_of_tau(tau, (3.0, 1.5), n_gates=8, gate_offsets=zeros),
            distance,
        )
        shifted = zeros.copy()
        shifted[0] = 0.04
        _knots, samples = time_gate_samples((3.0, 1.5), 8, shifted)
        _knots, nominal_samples = time_gate_samples((3.0, 1.5), 8)
        self.assertGreater(samples[1], nominal_samples[1])
        self.assertAlmostEqual(samples[0], 0.0, places=8)
        self.assertAlmostEqual(samples[-1], 1.0, places=8)

    def test_a_design_waveform_is_symmetric_about_mid_path(self):
        design = DesignSpace().nominal_design()
        design.gate_offsets = np.array([
            0.04, -0.02, 0.03, 0.01, 0.0, -0.01, -0.03, 0.02, -0.04,
        ])
        gates = design.gate_offsets
        self.assertEqual(len(gates), 9)
        self.assertAlmostEqual(float(gates[0]), -float(gates[8]))
        self.assertAlmostEqual(float(gates[1]), -float(gates[7]))
        self.assertAlmostEqual(float(gates[2]), -float(gates[6]))
        self.assertAlmostEqual(float(gates[3]), -float(gates[5]))
        self.assertEqual(float(gates[4]), 0.0)
        tau_gates, shown = one_sided_time_gates(design.curves, design.n_time_gates, gates)
        self.assertEqual(len(shown), 5)
        self.assertAlmostEqual(float(tau_gates[-1]), 0.5)
        np.testing.assert_allclose(symmetric_gate_offsets(gates), gates)
        tau = np.linspace(0.0, 1.0, 241)
        distance = s_of_tau(tau, design.curves, design.n_time_gates, gates)
        np.testing.assert_allclose(distance + distance[::-1], 1.0, atol=1e-8)

    def test_an_asymmetric_waveform_shows_every_interior_gate(self):
        design = DesignSpace().nominal_design()
        design.gate_offsets = np.array([
            0.04, -0.02, 0.03, 0.01, 0.0, 0.02, -0.04, 0.015, -0.005,
        ])
        tau_gates, shown = waveform_time_gates(
            design.curves, design.n_time_gates, design.gate_offsets,
        )
        self.assertEqual(len(shown), 9)
        np.testing.assert_allclose(
            tau_gates, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        )
        outbound = one_sided_time_gates(
            design.curves, design.n_time_gates, design.gate_offsets,
        )[1]
        self.assertEqual(len(outbound), 5)
        self.assertNotAlmostEqual(float(shown[5]), float(2.0 * shown[4] - shown[3]))

    def test_a_large_gate_shift_is_rejected(self):
        from ion_npe.schedule import schedule_is_admissible

        self.assertTrue(schedule_is_admissible(np.zeros(7), (3.0, 1.5), 8))
        too_far = np.zeros(7)
        too_far[0] = 0.2
        too_far[-1] = -0.2
        self.assertFalse(schedule_is_admissible(too_far, (3.0, 1.5), 8))

    def test_constant_height_path(self):
        design = DesignSpace().nominal_design()
        path = path_geometry(design, n=601)
        np.testing.assert_allclose(path[:, 2], 1.0, atol=1e-8)
        np.testing.assert_allclose(path[0, :2], [design.x_start, 0.0], atol=1e-8)
        np.testing.assert_allclose(path[-1, :2], end_point(design.x_start), atol=1e-6)
        mid = path[len(path) // 2]
        np.testing.assert_allclose(mid[:2], design.cross_s * MIRROR_HAT, atol=0.03)
        np.testing.assert_allclose(mid[2], design.z_cross, atol=1e-6)

    def test_height_follows_every_waveform_knot(self):
        design = DesignSpace().nominal_design()
        design.height_z = np.array([
            0.85, 1.1, 0.9, 1.15, 1.05, 0.8, 1.05, 0.95, 1.12,
        ])
        path = path_geometry(design, n=1201)
        self.assertAlmostEqual(path[0, 2], 1.0, places=5)
        self.assertAlmostEqual(path[-1, 2], 1.0, places=5)
        self.assertAlmostEqual(path[len(path) // 2, 2], 1.05, places=5)
        self.assertLess(path[:, 2].min(), 0.9)
        self.assertGreater(path[:, 2].max(), 1.1)
        fractions = height_fractions(design)
        np.testing.assert_allclose(
            fractions, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        )
        design.curves = (4.2, 2.1)
        design.gate_offsets = np.array([
            0.02, -0.01, 0.015, -0.005, 0.0, 0.005, -0.015, 0.01, -0.02,
        ])
        np.testing.assert_allclose(height_fractions(design), fractions)
        self.assertAlmostEqual(float(path_height(design, 0.0)), 1.0, places=6)
        self.assertAlmostEqual(float(path_height(design, 0.5)), 1.05, places=6)
        self.assertAlmostEqual(float(path_height(design, 1.0)), 1.0, places=6)
        self.assertAlmostEqual(float(path_height(design, 0.2)), 1.1, places=6)
        self.assertAlmostEqual(float(path_height(design, 0.8)), 0.95, places=6)
        self.assertGreater(
            abs(float(path_height(design, 0.2)) - float(path_height(design, 0.8))),
            0.02,
        )

    def test_height_controls_share_the_waveform_gate_stations(self):
        from ion_npe.plotting import _height_control_points
        from ion_npe.trajectory import round_trip_arc

        design = DesignSpace().nominal_design()
        design.height_z = 0.88 + 0.02 * np.arange(9)
        distance, height, labels = _height_control_points(design)["height"]
        parameter, arc = round_trip_arc(design)
        crossing = float(np.interp(0.5 * parameter[-1], parameter, arc))
        self.assertAlmostEqual(float(distance[labels.index("center")]), crossing, places=6)
        self.assertAlmostEqual(float(height[labels.index("center")]), 48.0, places=6)
        self.assertAlmostEqual(float(distance[labels.index("start")]), 0.0, places=6)
        self.assertAlmostEqual(float(height[labels.index("start")]), 50.0, places=6)
        self.assertAlmostEqual(float(distance[labels.index("end")]), float(arc[-1]), places=6)
        self.assertAlmostEqual(float(height[labels.index("end")]), 50.0, places=6)
        self.assertAlmostEqual(
            float(distance[labels.index("h0")]),
            float(np.interp(0.1 * parameter[-1], parameter, arc)),
            places=6,
        )

    def test_a_folded_waveform_does_not_move_the_height_stations(self):
        from ion_npe.schedule import schedule_is_admissible

        design = DesignSpace().nominal_design()
        design.curves = (3.97315116465764, 2.448456161080315)
        design.gate_offsets = np.array([
            -0.07269218, 0.08740643, 0.07770415, 0.04510903, 0.0,
            -0.04510903, -0.07770415, -0.08740643, 0.07269218,
        ])
        np.testing.assert_allclose(
            height_fractions(design), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        )
        self.assertTrue(height_within_cap(design))
        self.assertFalse(schedule_is_admissible(
            design.gate_offsets, design.curves, design.n_time_gates,
        ))

    def test_height_does_not_move_the_waveform_centerline(self):
        design = DesignSpace().nominal_design()
        base = path_geometry(design, n=601)
        design.height_z = np.array([
            0.85, 1.1, 0.9, 1.15, 1.05, 0.8, 1.05, 0.95, 1.12,
        ])
        moved = path_geometry(design, n=601)
        np.testing.assert_allclose(moved[:, :2], base[:, :2], atol=1e-8)
        np.testing.assert_allclose(control_polygon(design)[:, 2], ION_HEIGHT, atol=1e-8)
        self.assertAlmostEqual(float(moved[len(moved) // 2, 2]), design.z_cross, places=5)
        self.assertAlmostEqual(float(moved[len(moved) // 2, 2]), 1.05, places=5)

    def test_radius_fixes_bend_xy(self):
        design = DesignSpace().nominal_design()
        nominal_xy = design.interior_xyz[:, :2].copy()
        design.cross_s = 0.2
        moved = design.interior_xyz[:, :2].copy()
        self.assertGreater(np.linalg.norm(moved - nominal_xy), 1e-3)
        design.interior_z = np.full(N_INTERIOR, 0.9)
        np.testing.assert_allclose(design.interior_xyz[:, :2], moved)
        polygon = control_polygon(design)
        np.testing.assert_allclose(polygon[-1, :2], design.cross_s * MIRROR_HAT)
        path = path_geometry(design, n=601)
        self.assertAlmostEqual(path[0, 2], 1.0, places=6)
        self.assertAlmostEqual(path[-1, 2], 1.0, places=6)

    def test_spacing_keeps_closing_through_the_junction(self):
        design = DesignSpace().nominal_design()
        polygon = control_polygon(design)
        tail = polygon[2:, :2]
        chords = np.linalg.norm(np.diff(tail, axis=0), axis=1)
        self.assertTrue(np.all(np.diff(chords) < 0.0))
        self.assertAlmostEqual(chords[-1], design.end_handle, places=6)
        self.assertLess(chords[-1], chords[-2])

    def test_nominal_height_is_inside_the_cap_and_a_tall_bend_is_not(self):
        design = DesignSpace().nominal_design()
        self.assertTrue(height_within_cap(design))
        design.interior_z = np.full(N_INTERIOR, 1.8)
        design.height_z = np.full(9, 1.8)
        self.assertFalse(height_within_cap(design))


if __name__ == "__main__":
    unittest.main()
