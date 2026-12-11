"""Tests for cloak.color (Formulas 01, 02, 03, 16, 17)."""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.color import (
    BT709_WEIGHTS,
    CIELAB_DELTA,
    CIELAB_DELTA3,
    D65_WHITE,
    bt709_orthonormal_basis,
    ciede2000,
    cielab_f,
    hue_difference_deg,
    iso_to_rgb,
    lab_hue_deg,
    linear_rgb_to_xyz,
    linear_to_srgb,
    orthogonal_projections,
    orthogonality_residual,
    project_parallel,
    project_perpendicular,
    rgb_to_iso,
    srgb_to_lab,
    srgb_to_linear,
    xyz_to_lab,
)


class TestColorFormulas(unittest.TestCase):
    def test_f01_bt709_orthonormal_basis_properties(self) -> None:
        m = bt709_orthonormal_basis()
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-15)
        np.testing.assert_allclose(m.T @ m, np.eye(3), atol=1e-15)
        self.assertAlmostEqual(float(np.linalg.det(m)), 1.0, places=15)
        np.testing.assert_allclose(np.cross(m[0], m[1]), m[2], atol=1e-15)

        # Coordinate 0 is Y / ||w||_2
        rng = np.random.default_rng(1)
        x = rng.uniform(0.0, 1.0, size=(16, 16, 3))
        q = rgb_to_iso(x)
        y = x @ BT709_WEIGHTS
        np.testing.assert_allclose(q[..., 0], y / np.linalg.norm(BT709_WEIGHTS), atol=1e-15)
        np.testing.assert_allclose(iso_to_rgb(q), x, atol=1e-15)

        # Changes in opponent channels leave Y invariant
        q_mod = q.copy()
        q_mod[..., 1] += 0.25
        q_mod[..., 2] -= 0.17
        x_mod = iso_to_rgb(q_mod)
        np.testing.assert_allclose(x_mod @ BT709_WEIGHTS, y, atol=1e-15)

        # Verification note: uncorrected red-green direction luminance leak
        rg_uncorr = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
        self.assertAlmostEqual(float(BT709_WEIGHTS @ rg_uncorr), -0.3553918681, places=6)

    def test_f02_pointwise_orthogonal_projections(self) -> None:
        p_par, p_perp = orthogonal_projections(BT709_WEIGHTS, normalize=True)
        np.testing.assert_allclose(p_par @ p_perp, np.zeros((3, 3)), atol=1e-15)
        np.testing.assert_allclose(p_par @ p_par, p_par, atol=1e-15)
        np.testing.assert_allclose(p_perp @ p_perp, p_perp, atol=1e-15)
        np.testing.assert_allclose(p_par + p_perp, np.eye(3), atol=1e-15)

        rng = np.random.default_rng(2)
        a = rng.normal(size=(8, 8, 3))
        b = rng.normal(size=(8, 8, 3))
        f = rng.normal(size=(8, 8, 1))
        m = rng.normal(size=(8, 8, 1))
        a_par = f * project_parallel(a, BT709_WEIGHTS)
        b_perp = m * project_perpendicular(b, BT709_WEIGHTS)
        self.assertLess(orthogonality_residual(a_par, b_perp), 1e-14)
        np.testing.assert_allclose(b_perp @ BT709_WEIGHTS, 0.0, atol=1e-14)

        with self.assertRaises(ValueError):
            orthogonal_projections([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            orthogonal_projections([1.0, 1.0, 0.0], normalize=False)

    def test_f03_cielab_hue_under_linear_gain(self) -> None:
        # C^1 join at delta^3 (analytical slope = 1/(3*delta^2) = 841/108)
        eps = 1e-9
        f_at = float(cielab_f(CIELAB_DELTA3))
        self.assertAlmostEqual(f_at, CIELAB_DELTA, places=15)
        slope_left = (float(cielab_f(CIELAB_DELTA3)) - float(cielab_f(CIELAB_DELTA3 - eps))) / eps
        slope_right = (float(cielab_f(CIELAB_DELTA3 + eps)) - float(cielab_f(CIELAB_DELTA3))) / eps
        self.assertAlmostEqual(slope_left, 841.0 / 108.0, places=5)
        self.assertAlmostEqual(slope_right, 841.0 / 108.0, places=5)

        # Formula 03 explicit verification counterexample: r = (0.018, 0.009, 0.004), c = 1/2
        r = np.array([0.018, 0.009, 0.004])
        lab1 = xyz_to_lab(r * D65_WHITE, D65_WHITE)
        lab2 = xyz_to_lab(0.5 * r * D65_WHITE, D65_WHITE)
        h1 = float(lab_hue_deg(lab1[1], lab1[2]))
        h2 = float(lab_hue_deg(lab2[1], lab2[2]))
        self.assertAlmostEqual(h1, 16.067126, places=6)
        self.assertAlmostEqual(h2, 12.530881, places=6)

        # Invariant when all 6 inputs remain strictly inside cubic branch
        r_high = np.array([0.4, 0.25, 0.15])
        lab_a = xyz_to_lab(r_high * D65_WHITE, D65_WHITE)
        lab_b = xyz_to_lab(1.7 * r_high * D65_WHITE, D65_WHITE)
        dh = float(hue_difference_deg(lab_hue_deg(lab_a[1], lab_a[2]), lab_hue_deg(lab_b[1], lab_b[2])))
        self.assertAlmostEqual(dh, 0.0, places=12)

        # Invariant when all 6 inputs remain strictly inside linear branch
        r_low = np.array([0.004, 0.002, 0.001])
        lab_c = xyz_to_lab(r_low * D65_WHITE, D65_WHITE)
        lab_d = xyz_to_lab(0.5 * r_low * D65_WHITE, D65_WHITE)
        dh_low = float(hue_difference_deg(lab_hue_deg(lab_c[1], lab_c[2]), lab_hue_deg(lab_d[1], lab_d[2])))
        self.assertAlmostEqual(dh_low, 0.0, places=12)

        # Wrapping check for hue_difference_deg
        self.assertAlmostEqual(float(hue_difference_deg(179.0, -179.0)), 2.0, places=12)
        self.assertAlmostEqual(float(hue_difference_deg(-179.0, 179.0)), -2.0, places=12)

    def test_f16_srgb_transfer_functions(self) -> None:
        # Exact endpoints
        self.assertEqual(float(linear_to_srgb(0.0)), 0.0)
        self.assertAlmostEqual(float(linear_to_srgb(1.0)), 1.0, places=15)
        self.assertEqual(float(srgb_to_linear(0.0)), 0.0)
        self.assertAlmostEqual(float(srgb_to_linear(1.0)), 1.0, places=15)

        # Exact round-trip away from published breakpoint
        vals = np.linspace(0.0, 1.0, 1001)
        np.testing.assert_allclose(srgb_to_linear(linear_to_srgb(vals)), vals, atol=1e-7)
        np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(vals)), vals, atol=1e-7)

        # White maps to L*=100, a*=0, b*=0
        white_lab = srgb_to_lab(np.array([1.0, 1.0, 1.0]))
        np.testing.assert_allclose(white_lab, [100.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(linear_rgb_to_xyz([1.0, 1.0, 1.0]), D65_WHITE, atol=1e-5)

    def test_f17_ciede2000_sharma_reference_and_properties(self) -> None:
        # Sharma, Wu & Dalal (2005) Table 1 published reference pairs
        sharma_cases = [
            # Pair 1: blue region with R_T active
            ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
            # Pair 2 & 3: blue-region signed Delta H' checks
            ([50.0, 3.1571, -77.2803], [50.0, 0.0, -82.7485], 2.8615),
            ([50.0, 2.8361, -74.0200], [50.0, 0.0, -82.7485], 3.4412),
            # Pair 17: large lightness/chroma/hue shift
            ([50.0, 2.5, 0.0], [73.0, 25.0, -18.0], 27.1492),
            # Pair 21: unit-difference calibration check
            ([50.0, 2.5, 0.0], [50.0, 3.1736, 0.5854], 1.0000),
            # Pair 25: green-yellow quadrant
            ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644),
            # Pair 34: dark near-neutral pair
            ([2.0776, 0.0795, -1.1350], [0.9033, -0.0636, -0.5514], 0.9082),
            # Zero-chroma reference color (C1'=0 branch)
            ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
            # Both zero chroma (pure lightness difference)
            ([50.0, 0.0, 0.0], [51.0, 0.0, 0.0], 1.0 / (1.0 + 0.015 * 0.25 / math.sqrt(20.25))),
        ]
        for lab1, lab2, expected in sharma_cases:
            got = float(ciede2000(lab1, lab2))
            self.assertAlmostEqual(got, expected, places=4)
            # Symmetry
            got_rev = float(ciede2000(lab2, lab1))
            self.assertAlmostEqual(got, got_rev, places=12)

        # Identical colors -> 0
        rng = np.random.default_rng(17)
        colors = rng.uniform([0, -60, -60], [100, 60, 60], size=(32, 3))
        np.testing.assert_allclose(ciede2000(colors, colors), 0.0, atol=1e-14)

        # Near-180 deg hue wrapping & h1' + h2' < 360 vs >= 360 branches
        c_a = np.array([50.0, 20.0, 1.0])   # h ~ 3 deg
        c_b = np.array([50.0, 20.0, -1.0])  # h ~ 357 deg
        de_wrap = float(ciede2000(c_a, c_b))
        self.assertGreater(de_wrap, 0.0)
        self.assertLess(de_wrap, 5.0)
        self.assertAlmostEqual(de_wrap, float(ciede2000(c_b, c_a)), places=12)

        # IEEE-754 float64 regression: tiny negative b1 must wrap to h1'=0, not 360.0
        de_tiny_neg = float(ciede2000([50.0, 10.0, -1e-20], [50.0, -10.0, 0.0]))
        de_zero_b = float(ciede2000([50.0, 10.0, 0.0], [50.0, -10.0, 0.0]))
        self.assertAlmostEqual(de_tiny_neg, de_zero_b, places=12)

        # Non-unit parametric weights (k_l=2 halves pure lightness contribution)
        de_l1 = float(ciede2000([50.0, 0.0, 0.0], [55.0, 0.0, 0.0], k_l=1.0))
        de_l2 = float(ciede2000([50.0, 0.0, 0.0], [55.0, 0.0, 0.0], k_l=2.0))
        self.assertAlmostEqual(de_l2, 0.5 * de_l1, places=14)

        with self.assertRaises(ValueError):
            ciede2000([50, 0, 0], [50, 0, 0], k_l=0.0)


if __name__ == "__main__":
    unittest.main()
