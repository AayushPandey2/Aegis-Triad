"""Tests for cloak.spatial (Formulas 04, 05, 06, 07, 20, 39)."""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.spatial import (
    HAAR_2X2_MATRIX,
    alias_fold_frequency,
    dft_product_convolution,
    downsampled_frequency,
    gaussian_optical_mtf,
    gaussian_psf_2d,
    haar_dwt2d_level1,
    haar_dwt2d_level2,
    haar_idwt2d_level1,
    haar_idwt2d_level2,
    is_alias_free,
    outside_energy_fraction,
    raised_cosine_taper,
    raised_cosine_taper_derivative,
    spectral_band_energy_fraction,
    structure_tensor,
    structure_tensor_eigenvalues,
)


class TestSpatialFormulas(unittest.TestCase):
    def test_f04_raised_cosine_taper(self) -> None:
        self.assertEqual(float(raised_cosine_taper(-10.0, 48.0)), 0.0)
        self.assertEqual(float(raised_cosine_taper(0.0, 48.0)), 0.0)
        self.assertAlmostEqual(float(raised_cosine_taper(24.0, 48.0)), 0.5, places=15)
        self.assertEqual(float(raised_cosine_taper(48.0, 48.0)), 1.0)
        self.assertEqual(float(raised_cosine_taper(100.0, 48.0)), 1.0)

        # Derivative vanishes at joins and matches finite difference inside
        self.assertEqual(float(raised_cosine_taper_derivative(0.0, 48.0)), 0.0)
        self.assertEqual(float(raised_cosine_taper_derivative(48.0, 48.0)), 0.0)
        pts = np.linspace(1.0, 47.0, 20)
        eps = 1e-6
        fd = (raised_cosine_taper(pts + eps, 48.0) - raised_cosine_taper(pts - eps, 48.0)) / (2 * eps)
        np.testing.assert_allclose(raised_cosine_taper_derivative(pts, 48.0), fd, atol=1e-9)

        # Masked field has exact zero outside energy fraction
        d = np.linspace(-20.0, 60.0, 64)[:, None] * np.ones((1, 64))
        z = np.random.default_rng(4).normal(size=(64, 64, 3))
        self.assertEqual(outside_energy_fraction(d, z, skirt_width=48.0), 0.0)
        with self.assertRaises(ValueError):
            raised_cosine_taper(0.0, skirt_width=0.0)

    def test_f05_fourier_product_and_energy(self) -> None:
        rng = np.random.default_rng(5)
        # 1D convolution theorem check
        m1 = rng.normal(size=32)
        z1 = rng.normal(size=32)
        np.testing.assert_allclose(dft_product_convolution(m1, z1), np.fft.fft(m1 * z1), atol=1e-12)

        # 2D convolution theorem check
        m2 = rng.normal(size=(12, 10))
        z2 = rng.normal(size=(12, 10))
        np.testing.assert_allclose(dft_product_convolution(m2, z2), np.fft.fft2(m2 * z2), atol=1e-12)

        # Verification example: 1D cosine carrier * raised-cosine mask -> sidebands carry 1/3 energy
        n = 64
        p = np.arange(n, dtype=np.float64)
        j, q = 10, 3
        z_cos = np.cos(2.0 * math.pi * j * p / n)
        m_cos = 0.5 * (1.0 + np.cos(2.0 * math.pi * q * p / n))
        prod = m_cos * z_cos
        sideband_mask = np.zeros(n, dtype=bool)
        for freq in (j - q, j + q, n - (j - q), n - (j + q)):
            sideband_mask[freq] = True
        frac = spectral_band_energy_fraction(prod, sideband_mask, spatial_axes=(0,))
        self.assertAlmostEqual(frac, 1.0 / 3.0, places=12)

    def test_f06_gaussian_optical_mtf(self) -> None:
        # DC gain is 1
        self.assertEqual(float(gaussian_optical_mtf([0.0, 0.0], sigma=1.5)), 1.0)
        # Doubling frequency raises MTF to 4th power
        f = np.array([0.12, -0.07])
        mtf1 = float(gaussian_optical_mtf(f, sigma=2.0))
        mtf2 = float(gaussian_optical_mtf(2.0 * f, sigma=2.0))
        self.assertAlmostEqual(mtf2, mtf1**4, places=14)

        # Numerical 2D PSF integral ~= 1 and discrete FT matches analytical MTF
        sigma = 2.5
        grid = np.arange(-24, 25, dtype=np.float64)
        yy, xx = np.meshgrid(grid, grid, indexing="ij")
        coords = np.stack([yy, xx], axis=-1)
        psf = gaussian_psf_2d(coords, sigma)
        self.assertAlmostEqual(float(np.sum(psf)), 1.0, places=10)
        # Check FT at a low spatial frequency
        fx, fy = 0.08, -0.05
        ft_num = abs(np.sum(psf * np.exp(-2j * math.pi * (fx * xx + fy * yy))))
        ft_ana = float(gaussian_optical_mtf([fx, fy], sigma))
        self.assertAlmostEqual(ft_num, ft_ana, places=10)

    def test_f07_downsampling_and_nyquist(self) -> None:
        self.assertAlmostEqual(float(downsampled_frequency(0.30, 0.5)), 0.60, places=15)
        self.assertAlmostEqual(float(alias_fold_frequency(downsampled_frequency(0.30, 0.5))), -0.40, places=15)
        self.assertAlmostEqual(float(downsampled_frequency(0.20, 0.5)), 0.40, places=15)
        self.assertTrue(bool(is_alias_free(0.20, 0.5)))
        self.assertFalse(bool(is_alias_free(0.25, 0.5)))  # strict inequality excludes Nyquist
        self.assertFalse(bool(is_alias_free(0.30, 0.5)))

    def test_f20_two_level_haar_dwt(self) -> None:
        # Matrix orthogonality
        np.testing.assert_allclose(HAAR_2X2_MATRIX @ HAAR_2X2_MATRIX.T, np.eye(4), atol=1e-15)

        rng = np.random.default_rng(20)
        # Level 1 invertibility and Parseval energy conservation
        x1 = rng.normal(size=(3, 16, 20))
        c1 = haar_dwt2d_level1(x1)
        self.assertEqual(c1.shape, (3, 4, 8, 10))
        np.testing.assert_allclose(haar_idwt2d_level1(c1), x1, atol=1e-14)
        self.assertAlmostEqual(float(np.sum(c1**2)), float(np.sum(x1**2)), places=11)

        # Level 2 architecture shape check: (7, 64, 64) -> (112, 16, 16) in both modes
        x2 = rng.normal(size=(7, 64, 64))
        for mode in ("packet", "pyramid"):
            c2 = haar_dwt2d_level2(x2, mode=mode)
            self.assertEqual(c2.shape, (112, 16, 16))
            np.testing.assert_allclose(haar_idwt2d_level2(c2, mode=mode), x2, atol=1e-13)
            self.assertAlmostEqual(float(np.sum(c2**2)), float(np.sum(x2**2)), places=10)

        with self.assertRaises(ValueError):
            haar_dwt2d_level2(np.zeros((1, 6, 8)))

    def test_f39_structure_tensor(self) -> None:
        # Constant image -> zero eigenvalues
        const_img = np.full((32, 32), 0.42)
        j11, j12, j22 = structure_tensor(const_img, sigma=1.0, rho=2.0)
        lp, lm = structure_tensor_eigenvalues(j11, j12, j22)
        np.testing.assert_allclose(lp, 0.0, atol=1e-14)
        np.testing.assert_allclose(lm, 0.0, atol=1e-14)

        # Linear ramp I(x, y) = a * x -> interior tensor ~= diag(a^2, 0)
        a = 3.5
        xx = np.tile(np.arange(64, dtype=np.float64), (64, 1))
        ramp = a * xx
        j11, j12, j22 = structure_tensor(ramp, sigma=1.0, rho=2.0)
        lp, lm = structure_tensor_eigenvalues(j11, j12, j22)
        interior = (slice(16, 48), slice(16, 48))
        np.testing.assert_allclose(j11[interior], a * a, rtol=1e-3)
        np.testing.assert_allclose(j12[interior], 0.0, atol=1e-12)
        np.testing.assert_allclose(j22[interior], 0.0, atol=1e-12)
        np.testing.assert_allclose(lp[interior], a * a, rtol=1e-3)
        np.testing.assert_allclose(lm[interior], 0.0, atol=1e-12)

        # PSD check on random image
        rand_img = np.random.default_rng(39).normal(size=(32, 32))
        j11, j12, j22 = structure_tensor(rand_img, sigma=1.0, rho=2.0)
        lp, lm = structure_tensor_eigenvalues(j11, j12, j22)
        self.assertTrue(np.all(lp >= lm - 1e-14))
        self.assertTrue(np.all(lm >= -1e-14))


if __name__ == "__main__":
    unittest.main()
