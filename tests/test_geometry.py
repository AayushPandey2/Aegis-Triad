"""Tests for cloak.geometry (Formulas 11, 12, 13, 14, 15)."""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.geometry import (
    brown_conrady_distort,
    brown_conrady_radial_eigenvalues,
    brown_conrady_undistort,
    cubic_bspline_eval_2d,
    cubic_bspline_weights,
    jacobian_2d,
    jacobian_barrier_grad_j,
    jacobian_barrier_grad_matrix,
    jacobian_determinant_barrier,
    lie_flow_scaling_and_squaring,
    sample_grid_bilinear,
    thin_plate_bending_energy,
    warp_image_bilinear,
)


class TestGeometryFormulas(unittest.TestCase):
    def test_f11_lie_flow_scaling_and_squaring(self) -> None:
        # Constant velocity produces exact translation at every step
        v_const = np.zeros((2, 32, 32), dtype=np.float64)
        v_const[0] = 2.25
        v_const[1] = -1.75
        disp = lie_flow_scaling_and_squaring(v_const, steps=6)
        np.testing.assert_allclose(disp[0], 2.25, atol=1e-12)
        np.testing.assert_allclose(disp[1], -1.75, atol=1e-12)

        # Smooth localized velocity: exp(v) o exp(-v) ~= identity on interior & det(J) > 0
        yy, xx = np.meshgrid(np.linspace(-1, 1, 48), np.linspace(-1, 1, 48), indexing="ij")
        env = np.exp(-3.0 * (yy**2 + xx**2))
        v = np.stack([1.5 * env * np.sin(math.pi * xx), 1.5 * env * np.cos(math.pi * yy)], axis=0)
        d_fwd = lie_flow_scaling_and_squaring(v, steps=7)
        d_inv = lie_flow_scaling_and_squaring(v, steps=7, inverse=True)

        _, det_j = jacobian_2d(d_fwd, is_displacement=True)
        self.assertTrue(np.all(det_j > 0.5))

        # Check forward-then-inverse composition error on interior
        gy, gx = np.meshgrid(np.arange(48, dtype=np.float64), np.arange(48, dtype=np.float64), indexing="ij")
        id_grid = np.stack([gy, gx], axis=0)
        composed = d_inv + sample_grid_bilinear(d_fwd, id_grid + d_inv)
        self.assertLess(float(np.max(np.abs(composed[:, 6:-6, 6:-6]))), 0.05)

        # Image warp sanity
        img = np.sin(0.2 * gx) * np.cos(0.2 * gy)
        warped = warp_image_bilinear(img, np.zeros_like(d_fwd))
        np.testing.assert_allclose(warped, img, atol=1e-15)

    def test_f12_uniform_cubic_bspline(self) -> None:
        # Exact knot weights at t=0 and t=1
        w0_at_0 = [float(w) for w in cubic_bspline_weights(0.0)]
        w0_at_1 = [float(w) for w in cubic_bspline_weights(1.0)]
        np.testing.assert_allclose(w0_at_0, [1 / 6, 4 / 6, 1 / 6, 0.0], atol=1e-15)
        np.testing.assert_allclose(w0_at_1, [0.0, 1 / 6, 4 / 6, 1 / 6], atol=1e-15)

        # Partition of unity and nonnegativity across [0, 1]
        ts = np.linspace(0.0, 1.0, 201)
        ws = cubic_bspline_weights(ts)
        for w in ws:
            self.assertTrue(np.all(w >= -1e-15))
        np.testing.assert_allclose(sum(ws), 1.0, atol=1e-15)

        # Constant control lattice reproduction everywhere including borders
        ctrl_const = np.full((2, 6, 7), 3.14)
        gy, gx = np.meshgrid(np.linspace(0, 5, 25), np.linspace(0, 6, 29), indexing="ij")
        out = cubic_bspline_eval_2d(ctrl_const, np.stack([gy, gx], axis=0))
        np.testing.assert_allclose(out, 3.14, atol=1e-14)

        # Convex hull property
        ctrl_rand = np.random.default_rng(12).uniform(-2.0, 5.0, size=(6, 6))
        out_rand = cubic_bspline_eval_2d(ctrl_rand, np.stack([gy, gx], axis=0))
        self.assertGreaterEqual(float(np.min(out_rand)), float(np.min(ctrl_rand)) - 1e-14)
        self.assertLessEqual(float(np.max(out_rand)), float(np.max(ctrl_rand)) + 1e-14)

    def test_f13_brown_conrady_lens_distortion(self) -> None:
        # Zero coefficients -> identity; optical center fixed
        x = np.linspace(-0.4, 0.4, 9)
        y = np.linspace(-0.3, 0.3, 9)
        xd0, yd0 = brown_conrady_distort(x, y)
        np.testing.assert_allclose(xd0, x, atol=1e-15)
        np.testing.assert_allclose(yd0, y, atol=1e-15)

        xd_c, yd_c = brown_conrady_distort(0.0, 0.0, k1=-0.2, k2=0.05, k3=-0.01, p1=0.002, p2=-0.003)
        self.assertEqual(float(xd_c), 0.0)
        self.assertEqual(float(yd_c), 0.0)

        # Forward + inverse round-trip to machine precision
        params = dict(k1=-0.18, k2=0.04, k3=-0.005, p1=0.0015, p2=-0.002)
        xx, yy = np.meshgrid(np.linspace(-0.5, 0.5, 11), np.linspace(-0.4, 0.4, 11))
        xd, yd = brown_conrady_distort(xx, yy, **params)
        xu, yu = brown_conrady_undistort(xd, yd, **params)
        np.testing.assert_allclose(xu, xx, atol=1e-11)
        np.testing.assert_allclose(yu, yy, atol=1e-11)

        # Radial Jacobian eigenvalues match finite-difference Jacobian eigenvalues
        r_pt = 0.35
        tang, rad = brown_conrady_radial_eigenvalues(r_pt**2, k1=-0.18, k2=0.04, k3=-0.005)
        eps = 1e-7
        x0, y0 = r_pt, 0.0
        f_px, _ = brown_conrady_distort(x0 + eps, y0, k1=-0.18, k2=0.04, k3=-0.005)
        f_mx, _ = brown_conrady_distort(x0 - eps, y0, k1=-0.18, k2=0.04, k3=-0.005)
        _, f_py = brown_conrady_distort(x0, y0 + eps, k1=-0.18, k2=0.04, k3=-0.005)
        _, f_my = brown_conrady_distort(x0, y0 - eps, k1=-0.18, k2=0.04, k3=-0.005)
        self.assertAlmostEqual(float(rad), float((f_px - f_mx) / (2 * eps)), places=8)
        self.assertAlmostEqual(float(tang), float((f_py - f_my) / (2 * eps)), places=8)

    def test_f14_jacobian_determinant_barrier(self) -> None:
        tau = 0.91
        self.assertAlmostEqual(float(jacobian_determinant_barrier(1.0, tau=tau)), 0.0, places=15)
        self.assertAlmostEqual(float(jacobian_barrier_grad_j(1.0, tau=tau)), 0.0, places=15)
        # Strictly positive away from 1
        self.assertGreater(float(jacobian_determinant_barrier(0.95, tau=tau)), 0.0)
        self.assertGreater(float(jacobian_determinant_barrier(1.10, tau=tau)), 0.0)

        # Matrix gradient finite-difference check
        j_mat = np.array([[1.08, 0.04], [-0.03, 0.97]], dtype=np.float64)
        grad_ana = jacobian_barrier_grad_matrix(j_mat, tau=tau)
        eps = 1e-7
        grad_num = np.zeros_like(j_mat)
        for r in range(2):
            for c in range(2):
                jp = j_mat.copy()
                jm = j_mat.copy()
                jp[r, c] += eps
                jm[r, c] -= eps
                bp = float(jacobian_determinant_barrier(np.linalg.det(jp), tau=tau))
                bm = float(jacobian_determinant_barrier(np.linalg.det(jm), tau=tau))
                grad_num[r, c] = (bp - bm) / (2 * eps)
        np.testing.assert_allclose(grad_ana, grad_num, atol=1e-7)

        # Infeasible j <= tau raises
        with self.assertRaises(ValueError):
            jacobian_determinant_barrier(0.91, tau=0.91)
        with self.assertRaises(ValueError):
            jacobian_determinant_barrier(0.5, tau=0.91)

    def test_f15_thin_plate_bending_energy(self) -> None:
        yy, xx = np.meshgrid(np.arange(16, dtype=np.float64), np.arange(20, dtype=np.float64), indexing="ij")
        # Every affine displacement has exact zero energy
        affine = np.stack([2.0 * xx - 3.5 * yy + 1.2, -0.7 * xx + 4.1 * yy - 0.5], axis=0)
        self.assertAlmostEqual(thin_plate_bending_energy(affine), 0.0, places=12)

        # Scalar u(x, y) = x * y has energy 2 * |Omega_interior|
        saddle = xx * yy
        n_interior = (16 - 2) * (20 - 2)
        self.assertAlmostEqual(thin_plate_bending_energy(saddle), 2.0 * n_interior, places=10)
        self.assertAlmostEqual(thin_plate_bending_energy(saddle, mean=True), 2.0, places=10)

        # Pure quadratic u = 0.5 * x^2 -> u_xx = 1 -> energy = 1 * |Omega_interior|
        quad = 0.5 * xx * xx
        self.assertAlmostEqual(thin_plate_bending_energy(quad), float(n_interior), places=10)


if __name__ == "__main__":
    unittest.main()
