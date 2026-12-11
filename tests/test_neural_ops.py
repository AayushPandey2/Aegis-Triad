"""Tests for cloak.neural_ops (Formulas 10, 21, 31, 38, 41)."""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.neural_ops import (
    TuckerFNO2dLayer,
    adain,
    bounded_tanh,
    bounded_tanh_grad,
    bounded_tanh_hess,
    bounded_tanh_lipschitz_bounds,
    film_modulate,
    init_topiq_params,
    topiq_cross_scale_fusion,
    tucker_parameter_counts,
    tucker_reconstruct,
)


class TestNeuralOpsFormulas(unittest.TestCase):
    def test_f10_bounded_tanh_derivatives(self) -> None:
        r, s = 1.25, 4.0
        lip_b, lip_bp = bounded_tanh_lipschitz_bounds(s)
        self.assertAlmostEqual(lip_b, 0.25, places=15)
        self.assertAlmostEqual(lip_bp, 1.0 / (12.0 * math.sqrt(3.0)), places=15)

        zs = np.linspace(-15.0, 15.0, 401)
        eps = 1e-6
        b = bounded_tanh(zs, r=r, s=s)
        bp = bounded_tanh_grad(zs, r=r, s=s)
        bpp = bounded_tanh_hess(zs, r=r, s=s)

        fd1 = (bounded_tanh(zs + eps, r=r, s=s) - bounded_tanh(zs - eps, r=r, s=s)) / (2 * eps)
        fd2 = (bounded_tanh_grad(zs + eps, r=r, s=s) - bounded_tanh_grad(zs - eps, r=r, s=s)) / (2 * eps)
        np.testing.assert_allclose(bp, fd1, atol=1e-9)
        np.testing.assert_allclose(bpp, fd2, atol=1e-9)

        self.assertTrue(np.all(np.abs(b) < 1.0))
        self.assertLessEqual(float(np.max(np.abs(bp))), lip_b + 1e-15)
        self.assertLessEqual(float(np.max(np.abs(bpp))), lip_bp + 1e-15)
        # Attains global max |b''| at tanh((z-r)/s) = 1/sqrt(3)
        z_peak = r + s * math.atanh(1.0 / math.sqrt(3.0))
        self.assertAlmostEqual(abs(float(bounded_tanh_hess(z_peak, r=r, s=s))), lip_bp, places=15)

    def test_f21_tucker_fno(self) -> None:
        # Parameter count example from Formula 21 Verification
        dense, tucker, ratio = tucker_parameter_counts((96, 96, 32, 32), (16, 16, 16, 16))
        self.assertEqual(dense, 9_437_184)
        self.assertEqual(tucker, 69_632)
        self.assertAlmostEqual(ratio, 135.5294117647, places=5)

        # Full-rank identity factors recover dense tensor exactly
        rng = np.random.default_rng(21)
        core = rng.normal(size=(4, 3, 5, 6)) + 1j * rng.normal(size=(4, 3, 5, 6))
        rec = tucker_reconstruct(core, np.eye(4), np.eye(3), np.eye(5), np.eye(6))
        np.testing.assert_allclose(rec, core, atol=1e-14)

        # Factorized spectral multiply matches dense Tucker reconstruction exactly
        layer = TuckerFNO2dLayer(
            in_channels=4,
            out_channels=5,
            modes_h=4,
            modes_w=5,
            ranks=(2, 2, 2, 2),
            activation=lambda x: x,
            rng=rng,
        )
        u = rng.normal(size=(2, 4, 16, 16))
        y = layer.forward(u)
        self.assertEqual(y.shape, (2, 5, 16, 16))
        self.assertEqual(y.dtype, np.float64)

        # Compare against dense reconstructed R_pos / R_neg
        r_pos = tucker_reconstruct(
            layer.core_pos, layer.u1_pos, layer.u2_pos, layer.u3_pos, layer.u4_pos
        )
        r_neg = tucker_reconstruct(
            layer.core_neg, layer.u1_neg, layer.u2_neg, layer.u3_neg, layer.u4_neg
        )
        u_hat = np.fft.rfft2(u, axes=(-2, -1))
        y_hat_dense = np.zeros((2, 5, 16, 9), dtype=np.complex128)
        y_hat_dense[..., :4, :5] = np.einsum("oikl,...ikl->...okl", r_pos, u_hat[..., :4, :5])
        y_hat_dense[..., -4:, :5] = np.einsum("oikl,...ikl->...okl", r_neg, u_hat[..., -4:, :5])
        y_dense = np.einsum("oi,...ihw->...ohw", layer.b_mix, u) + np.fft.irfft2(
            y_hat_dense, s=(16, 16), axes=(-2, -1)
        )
        np.testing.assert_allclose(y, y_dense, atol=1e-12)

    def test_f31_film_modulate(self) -> None:
        rng = np.random.default_rng(31)
        u = rng.normal(size=(2, 6, 8, 8))
        # Identity a=1, b=0 recovers u
        np.testing.assert_allclose(
            film_modulate(u, np.ones((2, 6)), np.zeros((2, 6))), u, atol=1e-15
        )
        # Zero a eliminates content and returns offset b
        b = rng.normal(size=(2, 6))
        out_zero = film_modulate(u, np.zeros((2, 6)), b)
        np.testing.assert_allclose(out_zero, b[:, :, None, None] * np.ones((1, 1, 8, 8)), atol=1e-15)

    def test_f38_adain(self) -> None:
        rng = np.random.default_rng(38)
        x = rng.normal(loc=2.0, scale=3.0, size=(4, 16, 16))
        y = rng.normal(loc=-1.5, scale=0.7, size=(4, 12, 12))

        # Unregularized exact moment matching
        z = adain(x, y, eps=0.0)
        np.testing.assert_allclose(np.mean(z, axis=(1, 2)), np.mean(y, axis=(1, 2)), atol=1e-13)
        np.testing.assert_allclose(np.std(z, axis=(1, 2)), np.std(y, axis=(1, 2)), atol=1e-13)

        # Safe eps variance formula from Formula 38 Verification
        eps = 0.25
        z_safe = adain(x, y, eps=eps)
        var_x = np.var(x, axis=(1, 2))
        var_y = np.var(y, axis=(1, 2))
        expected_var = var_y * var_x / (var_x + eps)
        np.testing.assert_allclose(np.var(z_safe, axis=(1, 2)), expected_var, atol=1e-13)

        # Constant input raises when eps=0, returns constant mu_y when eps > 0
        c_in = np.full((2, 8, 8), 5.0)
        with self.assertRaises(ValueError):
            adain(c_in, y[:2], eps=0.0)
        z_c = adain(c_in, y[:2], eps=1e-6)
        np.testing.assert_allclose(np.var(z_c, axis=(1, 2)), 0.0, atol=1e-15)

        # Weighted AdaIN
        w = rng.uniform(0.1, 2.0, size=(12, 12))
        z_w = adain(x[:, :12, :12], y, eps=0.0, weights=w)
        wn = w / np.sum(w)
        mu_z_w = np.sum(z_w * wn[None, :, :], axis=(1, 2))
        mu_y_w = np.sum(y * wn[None, :, :], axis=(1, 2))
        np.testing.assert_allclose(mu_z_w, mu_y_w, atol=1e-13)

    def test_f41_topiq_cross_scale_fusion(self) -> None:
        rng = np.random.default_rng(41)
        params = init_topiq_params(
            scale_channels=(4, 8, 12),
            token_grid=(3, 3),
            d_model=10,
            d_k=6,
            d_hidden=8,
            rng=rng,
        )
        ref = [
            rng.normal(size=(4, 12, 12)),
            rng.normal(size=(8, 6, 6)),
            rng.normal(size=(12, 3, 3)),
        ]
        dist = [f + 0.2 * rng.normal(size=f.shape) for f in ref]

        score_diff = topiq_cross_scale_fusion(ref, dist, params)
        score_same = topiq_cross_scale_fusion(ref, ref, params)
        self.assertTrue(math.isfinite(score_diff))
        self.assertTrue(math.isfinite(score_same))
        # Formula 41 Verification note: identical inputs need not produce exact 0
        self.assertNotAlmostEqual(score_same, 0.0, places=6)
        self.assertNotAlmostEqual(score_diff, score_same, places=6)


if __name__ == "__main__":
    unittest.main()
