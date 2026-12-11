"""Tests for cloak.psychophysics and cloak.crypto_keying (Formulas 08, 09, 18, 19, 40, 43)."""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.crypto_keying import (
    HKDF_MAX_OUTPUT_LEN,
    haar_orthogonal_matrix,
    hkdf_expand,
    hkdf_extract,
    hkdf_sha256,
    keyed_haar_orthogonal_matrix,
    projected_spherical_moments,
    signed_qr,
)
from cloak.psychophysics import (
    angular_spatial_frequency_cpd,
    stelacsf_sensitivity,
    subtended_visual_angle_deg,
    threshold_modulation,
    threshold_normalized_contrast,
    weber_fechner_finite_jnd,
    weber_fechner_jnd,
    weber_fechner_perceptual_diff,
)


class TestPsychophysicsAndCryptoFormulas(unittest.TestCase):
    def test_f08_haar_orthogonal_matrix(self) -> None:
        rng = np.random.default_rng(8)
        g = rng.standard_normal((16, 16))
        q_h, r_plus = signed_qr(g)
        np.testing.assert_allclose(q_h.T @ q_h, np.eye(16), atol=1e-13)
        np.testing.assert_allclose(q_h @ r_plus, g, atol=1e-13)
        self.assertTrue(np.all(np.diag(r_plus) >= 0.0))

        # Left-invariance property Q_H(U G) = U Q_H(G) for fixed U in O(d)
        u = haar_orthogonal_matrix(16, rng=rng)
        q_ug, _ = signed_qr(u @ g)
        np.testing.assert_allclose(q_ug, u @ q_h, atol=1e-12)

        # Norm preservation
        z = rng.normal(size=16)
        self.assertAlmostEqual(float(np.linalg.norm(q_h @ z)), float(np.linalg.norm(z)), places=13)

        # Edge case: singular matrix with exact 0 on R diagonal still yields orthogonal Q_H
        g_zero = np.zeros((4, 4))
        q_z, _ = signed_qr(g_zero)
        np.testing.assert_allclose(q_z.T @ q_z, np.eye(4), atol=1e-14)

        # Keyed deterministic reproducibility + context separation
        q_a1 = keyed_haar_orthogonal_matrix(8, b"secret-key", context=b"ctx-a")
        q_a2 = keyed_haar_orthogonal_matrix(8, b"secret-key", context=b"ctx-a")
        q_b = keyed_haar_orthogonal_matrix(8, b"secret-key", context=b"ctx-b")
        np.testing.assert_array_equal(q_a1, q_a2)
        self.assertFalse(np.allclose(q_a1, q_b))

    def test_f09_projected_spherical_moments(self) -> None:
        # Identity W=I at d=48 -> second moment = 1/48
        mean_id, var_id = projected_spherical_moments(np.eye(48), r=1.0, s=1.0)
        self.assertEqual(mean_id, 0.0)
        self.assertAlmostEqual(var_id, 1.0 / 48.0, places=15)

        # Monte Carlo verification for arbitrary non-orthogonal W and radii r, s
        rng = np.random.default_rng(9)
        d, m = 12, 5
        w = rng.normal(size=(m, d))
        r, s = 2.3, 1.7
        mean_th, var_th = projected_spherical_moments(w, r=r, s=s)

        n_samples = 40000
        u = rng.normal(size=(n_samples, d))
        u = r * u / np.linalg.norm(u, axis=1, keepdims=True)
        v = rng.normal(size=(n_samples, d))
        v = s * v / np.linalg.norm(v, axis=1, keepdims=True)
        dots = np.sum((u @ w.T) * (v @ w.T), axis=1)
        self.assertAlmostEqual(float(np.mean(dots)), mean_th, delta=0.15)
        np.testing.assert_allclose(float(np.var(dots)), var_th, rtol=0.05)

    def test_f18_chromatic_contrast_sensitivity(self) -> None:
        # Grating with 20 cycles across 10 deg -> 2 cpd
        # Choose width/distance so Theta = 10 deg: w / (2 d) = tan(5 deg)
        d = 50.0
        w = 2.0 * d * math.tan(math.radians(5.0))
        self.assertAlmostEqual(float(subtended_visual_angle_deg(w, d)), 10.0, places=12)
        self.assertAlmostEqual(float(angular_spatial_frequency_cpd(20.0, w, d)), 2.0, places=12)
        self.assertAlmostEqual(float(threshold_modulation(50.0)), 0.02, places=15)
        self.assertAlmostEqual(float(threshold_normalized_contrast(0.02, 50.0)), 1.0, places=15)

    def test_f19_weber_fechner_threshold(self) -> None:
        k, l0, lum = 0.02, 1.5, 50.0
        jnd_lin = float(weber_fechner_jnd(lum, k=k, l0=l0))
        self.assertAlmostEqual(jnd_lin, k * (lum + l0), places=14)

        # Finite 1-JND increment produces exact Delta P = 1.0
        dl_exact = float(weber_fechner_finite_jnd(lum, k=k, l0=l0))
        dp = float(weber_fechner_perceptual_diff(lum + dl_exact, lum, k=k, l0=l0))
        self.assertAlmostEqual(dp, 1.0, places=14)

        # First-order agreement for small eps
        eps = 1e-4
        dp_small = float(weber_fechner_perceptual_diff(lum + eps, lum, k=k, l0=l0))
        self.assertAlmostEqual(dp_small, eps / jnd_lin, places=8)

    def test_f40_hkdf_sha256_rfc5869_vectors(self) -> None:
        # RFC 5869 Appendix A.1 Test Case 1
        ikm1 = bytes.fromhex("0b" * 22)
        salt1 = bytes.fromhex("000102030405060708090a0b0c")
        info1 = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
        prk1 = hkdf_extract(salt1, ikm1)
        self.assertEqual(
            prk1.hex(),
            "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5",
        )
        okm1 = hkdf_sha256(ikm1, 42, salt=salt1, info=info1)
        self.assertEqual(
            okm1.hex(),
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865",
        )
        # Prefix property
        self.assertEqual(hkdf_sha256(ikm1, 16, salt=salt1, info=info1), okm1[:16])

        # RFC 5869 Appendix A.2 Test Case 2 (longer inputs/outputs, 82 bytes)
        ikm2 = bytes(range(0x00, 0x50))
        salt2 = bytes(range(0x60, 0xB0))
        info2 = bytes(range(0xB0, 0x100))
        prk2 = hkdf_extract(salt2, ikm2)
        self.assertEqual(
            prk2.hex(),
            "06a6b88c5853361a06104c9ceb35b45cef760014904671014a193f40c15fc244",
        )
        okm2 = hkdf_sha256(ikm2, 82, salt=salt2, info=info2)
        self.assertEqual(
            okm2.hex(),
            "b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c"
            "59045a99cac7827271cb41c65e590e09da3275600c2f09b8367793a9aca3db71"
            "cc30c58179ec3e87c14c01d5c1f3434f1d87",
        )

        # RFC 5869 Appendix A.3 Test Case 3 (empty salt and info)
        prk3 = hkdf_extract(None, ikm1)
        self.assertEqual(
            prk3.hex(),
            "19ef24a32c717b167f33a91d6f648bdf96596776afdb6377ac434c1c293ccb04",
        )
        okm3 = hkdf_sha256(ikm1, 42, salt=b"", info=b"")
        self.assertEqual(
            okm3.hex(),
            "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8",
        )

        # Boundary lengths: L=0 and L > 8160
        self.assertEqual(hkdf_expand(prk1, b"", 0), b"")
        with self.assertRaises(ValueError):
            hkdf_expand(prk1, b"", HKDF_MAX_OUTPUT_LEN + 1)

    def test_f43_stelacsf_achromatic_model(self) -> None:
        # Positive across domain and expected psychophysical bandpass shape at L=100, A=10, nu=0
        freqs = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
        sens = stelacsf_sensitivity(freqs, 0.0, 100.0, 10.0)
        self.assertTrue(np.all(sens > 0.0))
        peak_freq = freqs[int(np.argmax(sens))]
        self.assertIn(peak_freq, (2.0, 4.0))

        # Eccentricity monotonically decreases sensitivity
        s_e0 = float(stelacsf_sensitivity(4.0, 0.0, 100.0, 10.0, eccentricity=0.0))
        s_e10 = float(stelacsf_sensitivity(4.0, 0.0, 100.0, 10.0, eccentricity=10.0))
        self.assertGreater(s_e0, s_e10)

        # Nasal (theta=180) decays slower than temporal (theta=0) at nonzero eccentricity
        s_nasal = float(stelacsf_sensitivity(4.0, 0.0, 100.0, 10.0, eccentricity=20.0, theta=180.0))
        s_temp = float(stelacsf_sensitivity(4.0, 0.0, 100.0, 10.0, eccentricity=20.0, theta=0.0))
        self.assertGreater(s_nasal, s_temp)

        # Angle wrapping equivalence: theta=-180 == theta=180
        s_neg180 = float(stelacsf_sensitivity(4.0, 0.0, 100.0, 10.0, eccentricity=20.0, theta=-180.0))
        self.assertAlmostEqual(s_nasal, s_neg180, places=12)

        # High luminance stability (no catastrophic cancellation at L=1e8)
        s_bright = float(stelacsf_sensitivity(2.0, 0.0, 1e8, 10.0))
        self.assertTrue(math.isfinite(s_bright) and s_bright > 0.0)

        with self.assertRaises(ValueError):
            stelacsf_sensitivity(0.0, 0.0, 100.0, 10.0)


if __name__ == "__main__":
    unittest.main()
