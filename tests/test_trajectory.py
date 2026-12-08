"""Trajectory geometry, including a free ion height."""

import unittest

import numpy as np

from ion_npe.dataset import design_is_admissible
from ion_npe.design import DesignSpace, N_INTERIOR, symmetric_gate_offsets
from ion_npe.trajectory import (
    MIRROR_HAT,
    control_polygon,
    end_point,
    height_fractions,
    height_within_cap,
    interior_time_gate_labels,
    interior_time_gates,
    one_sided_time_gates,
    path_geometry,
    s_of_tau,
    time_gate_samples,
)


class TrajectoryTests(unittest.TestCase):
    def test_time_law_starts_and_ends_at_rest(self):
        tau = np.linspace(0.0, 1.0, 40)
        distance = s_of_tau(tau, (3.0, 1.5), n_gates=8)
        self.assertAlmostEqual(distance[0], 0.0, places=8)
        self.assertAlmostEqual(distance[-1], 1.0, places=8)
        self.assertTrue(np.all(np.diff(distance) >= -1e-8))
        from ion_npe.trajectory import _solve_spline_1d

        knots, samples = time_gate_samples((3.0, 1.5), 8)
        dt = np.diff(knots)
        coeffs = _solve_spline_1d(samples[0], samples[1:], dt)
        def derivs(segment, local):
            c0, c1, c2, c3, c4 = coeffs[5 * segment:5 * segment + 5]
            value = c0 + c1 * local + c2 * local ** 2 + c3 * local ** 3 + c4 * local ** 4
            slope = c1 + 2.0 * c2 * local + 3.0 * c3 * local ** 2 + 4.0 * c4 * local ** 3
            curvature = 2.0 * c2 + 6.0 * c3 * local + 12.0 * c4 * local ** 2
            return value, slope, curvature
        self.assertAlmostEqual(derivs(0, 0.0)[1], 0.0, places=8)
        self.assertAlmostEqual(derivs(0, 0.0)[2], 0.0, places=8)
        self.assertAlmostEqual(derivs(len(dt) - 1, dt[-1])[1], 0.0, places=8)
        self.assertAlmostEqual(derivs(len(dt) - 1, dt[-1])[2], 0.0, places=8)
        for segment, duration in enumerate(dt[:-1]):
            _value, slope, curvature = derivs(segment, duration)
            _next_value, next_slope, next_curvature = derivs(segment + 1, 0.0)
            self.assertAlmostEqual(slope, next_slope, places=8)
            self.assertAlmostEqual(curvature, next_curvature, places=8)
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
        all_tau, all_frac = interior_time_gates(design.curves, design.n_time_gates, gates)
        self.assertEqual(len(all_frac), 9)
        self.assertGreater(float(all_tau[-1]), 0.5)
        np.testing.assert_allclose(all_tau[:5], tau_gates)
        self.assertEqual(
            interior_time_gate_labels(len(all_frac)),
            ["g0", "g1", "g2", "g3", "mid", "g4", "g5", "g6", "g7"],
        )
        np.testing.assert_allclose(symmetric_gate_offsets(gates), gates)
        tau = np.linspace(0.0, 1.0, 241)
        distance = s_of_tau(tau, design.curves, design.n_time_gates, gates)
        np.testing.assert_allclose(distance + distance[::-1], 1.0, atol=1e-8)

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

    def test_height_follows_the_seven_controls_and_is_symmetric(self):
        design = DesignSpace().nominal_design()
        design.height_z = np.full(7, 0.85)
        path = path_geometry(design, n=601)
        self.assertAlmostEqual(path[0, 2], 1.0, places=6)
        self.assertAlmostEqual(path[-1, 2], 1.0, places=6)
        self.assertAlmostEqual(path[len(path) // 2, 2], 0.85, places=5)
        self.assertLess(path[:, 2].min(), 0.95)
        np.testing.assert_allclose(path[:, 2], path[::-1, 2], atol=1e-8)
        fractions = height_fractions(design)
        np.testing.assert_allclose(fractions, np.linspace(0.0, 1.0, 8))
        design.curves = (4.2, 2.1)
        design.gate_offsets = np.array([
            0.02, -0.01, 0.015, -0.005, 0.0, 0.005, -0.015, 0.01, -0.02,
        ])
        np.testing.assert_allclose(height_fractions(design), fractions)

    def test_last_height_control_is_the_crossing(self):
        from ion_npe.plotting import _height_control_points
        from ion_npe.trajectory import round_trip_arc

        design = DesignSpace().nominal_design()
        design.height_z = np.array([1.1, 0.9, 1.15, 0.85, 1.05, 0.95, 1.2])
        distance, _height, labels = _height_control_points(design)["height"]
        parameter, arc = round_trip_arc(design)
        crossing = float(np.interp(0.5 * parameter[-1], parameter, arc))
        self.assertAlmostEqual(float(distance[labels.index("h6")]), crossing, places=6)
        self.assertAlmostEqual(float(distance[labels.index("end")]), float(arc[-1]), places=6)

    def test_a_folded_waveform_does_not_move_the_height_stations(self):
        from ion_npe.schedule import schedule_is_admissible

        design = DesignSpace().nominal_design()
        design.curves = (3.97315116465764, 2.448456161080315)
        design.gate_offsets = np.array([
            -0.07269218, 0.08740643, 0.07770415, 0.04510903, 0.0,
            -0.04510903, -0.07770415, -0.08740643, 0.07269218,
        ])
        np.testing.assert_allclose(height_fractions(design), np.linspace(0.0, 1.0, 8))
        self.assertTrue(height_within_cap(design))
        self.assertFalse(schedule_is_admissible(
            design.gate_offsets, design.curves, design.n_time_gates,
        ))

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
        design.height_z = np.full(7, 1.8)
        self.assertFalse(height_within_cap(design))

    def test_waveform_samples_scale_with_the_requested_speed(self):
        from ion_npe.plotting import _motion

        design = DesignSpace().nominal_design()
        _xyz, _distance, slow = _motion(design, n=160, speed_m_s=7.5)
        _xyz, _distance, fast = _motion(design, n=160, speed_m_s=100.0)
        ratio = float(np.nanmax(fast)) / max(float(np.nanmax(slow)), 1e-12)
        self.assertGreater(ratio, 10.0)

    def test_uniform_knots_stay_the_default_and_a_free_mid_time_stays_on_the_crossing(self):
        from ion_npe.constants import L_SCALE
        from ion_npe.trajectory import (
            T_MID_DEFAULT,
            crossing_arc_fraction,
            dynamics_grid,
            waveform_knots,
        )

        design = DesignSpace().nominal_design()
        uniform = waveform_knots(design.n_time_gates, T_MID_DEFAULT)
        np.testing.assert_allclose(uniform, np.linspace(0.0, 1.0, design.n_time_gates + 1))
        self.assertAlmostEqual(crossing_arc_fraction(design), 0.5, places=12)
        design.cross_s = 0.25
        self.assertAlmostEqual(crossing_arc_fraction(design), 0.5, places=12)
        design.t_mid = 0.42
        knots, samples = time_gate_samples(
            design.curves, design.n_time_gates, design.gate_offsets, design.t_mid,
        )
        self.assertAlmostEqual(float(knots[5]), 0.42)
        self.assertAlmostEqual(float(samples[5]), 0.5)
        np.testing.assert_allclose(np.diff(knots[:6]), np.full(5, 0.42 / 5.0))
        np.testing.assert_allclose(np.diff(knots[5:]), np.full(5, 0.58 / 5.0))
        distance = s_of_tau(
            np.array([0.42]), design.curves, design.n_time_gates, design.gate_offsets, design.t_mid,
        )
        self.assertAlmostEqual(float(distance[0]), 0.5, places=8)
        grid = dynamics_grid(design, 50.0, L_SCALE, 1e-9)
        index = int(np.argmin(np.abs(grid["tau"] - 0.42)))
        crossing = design.cross_s * MIRROR_HAT
        self.assertLess(np.linalg.norm(grid["xyz"][index, :2] - crossing) * L_SCALE * 1e6, 0.05)


if __name__ == "__main__":
    unittest.main()
