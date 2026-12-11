"""Tests for cloak.metrics and cloak.pipeline (Formulas 32, 33, 34, 35, 36, 37 + Phase 1 E2E)."""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.metrics import (
    MSSSIM_DEFAULT_WEIGHTS,
    biometric_eval_curve,
    biometric_fmr,
    biometric_fnmr,
    cosine_similarity,
    cosine_similarity_grad,
    dists_from_features,
    ms_ssim,
    ssim,
    transaction_far,
    two_afc_accuracy,
    two_afc_two_sided_pvalue,
)
from cloak.pipeline import CloakConfig, apply_phase1_cloak, elliptical_signed_distance


class TestMetricsAndPipeline(unittest.TestCase):
    def test_f32_ssim(self) -> None:
        rng = np.random.default_rng(32)
        img = rng.uniform(0.0, 1.0, size=(32, 32, 3))
        # Identical images score 1.0
        self.assertAlmostEqual(ssim(img, img, data_range=1.0), 1.0, places=14)
        self.assertAlmostEqual(ssim(img, img, data_range=1.0, padding="valid"), 1.0, places=14)

        # Constant windows: only luminance term remains
        c1 = (0.01 * 1.0) ** 2
        a_const = np.full((16, 16), 0.2)
        b_const = np.full((16, 16), 0.7)
        expected = (2 * 0.2 * 0.7 + c1) / (0.2**2 + 0.7**2 + c1)
        self.assertAlmostEqual(ssim(a_const, b_const, data_range=1.0), expected, places=13)

        # Symmetry
        noisy = np.clip(img + 0.05 * rng.normal(size=img.shape), 0.0, 1.0)
        s_ab = ssim(img, noisy, data_range=1.0)
        s_ba = ssim(noisy, img, data_range=1.0)
        self.assertAlmostEqual(s_ab, s_ba, places=14)
        self.assertLess(s_ab, 1.0)

    def test_f33_ms_ssim(self) -> None:
        # Published weights sum to 1.0001
        self.assertAlmostEqual(sum(MSSSIM_DEFAULT_WEIGHTS), 1.0001, places=10)

        rng = np.random.default_rng(33)
        img = rng.uniform(0.0, 1.0, size=(64, 64, 3))
        # Identical images give 1.0
        self.assertAlmostEqual(ms_ssim(img, img, data_range=1.0), 1.0, places=13)

        # Single scale with exponent 1 recovers SSIM exactly
        noisy = np.clip(img + 0.08 * rng.normal(size=img.shape), 0.0, 1.0)
        self.assertAlmostEqual(
            ms_ssim(img, noisy, data_range=1.0, weights=(1.0,)),
            ssim(img, noisy, data_range=1.0),
            places=13,
        )

        # Inverted contrast image triggers negative cs clamping cleanly (no NaN)
        inv = 1.0 - img
        val_clamped = ms_ssim(img, inv, data_range=1.0, clamp_negative=True)
        self.assertTrue(math.isfinite(val_clamped))
        self.assertGreaterEqual(val_clamped, 0.0)

    def test_f34_dists(self) -> None:
        rng = np.random.default_rng(34)
        f_ref = [rng.normal(size=(3, 16, 16)), rng.normal(size=(5, 8, 8))]
        f_dist = [f + 0.2 * rng.normal(size=f.shape) for f in f_ref]
        # Normalized nonnegative weights summing to 1 across 3+5 = 8 channels * 2 = 16 terms
        alpha = [np.full(3, 1.0 / 16.0), np.full(5, 1.0 / 16.0)]
        beta = [np.full(3, 1.0 / 16.0), np.full(5, 1.0 / 16.0)]

        # Identical maps -> exact 0
        self.assertAlmostEqual(dists_from_features(f_ref, f_ref, alpha, beta), 0.0, places=14)
        # Symmetric and positive for distinct maps
        d12 = dists_from_features(f_ref, f_dist, alpha, beta)
        d21 = dists_from_features(f_dist, f_ref, alpha, beta)
        self.assertGreater(d12, 0.0)
        self.assertAlmostEqual(d12, d21, places=14)

        # Unnormalized weights raise
        with self.assertRaises(ValueError):
            dists_from_features(f_ref, f_dist, [np.ones(3), np.ones(5)], beta)

    def test_f35_cosine_similarity_and_grad(self) -> None:
        x = np.array([1.5, -2.0, 0.7, 3.1])
        y = np.array([-0.5, 1.2, 2.3, 0.4])

        # Identical / opposite / orthogonal / scale-invariant checks
        self.assertAlmostEqual(float(cosine_similarity(x, x)), 1.0, places=14)
        self.assertAlmostEqual(float(cosine_similarity(x, -x)), -1.0, places=14)
        self.assertAlmostEqual(float(cosine_similarity(x, 2.5 * y)), float(cosine_similarity(x, y)), places=14)
        np.testing.assert_allclose(cosine_similarity_grad(x, x), 0.0, atol=1e-14)
        np.testing.assert_allclose(cosine_similarity_grad(x, -x), 0.0, atol=1e-14)

        # Finite difference gradient check + orthogonality to x
        grad = cosine_similarity_grad(x, y)
        self.assertAlmostEqual(float(x @ grad), 0.0, places=13)
        eps = 1e-6
        fd = np.zeros_like(x)
        for i in range(x.size):
            xp, xm = x.copy(), x.copy()
            xp[i] += eps
            xm[i] -= eps
            fd[i] = (float(cosine_similarity(xp, y)) - float(cosine_similarity(xm, y))) / (2 * eps)
        np.testing.assert_allclose(grad, fd, atol=1e-8)

        with self.assertRaises(ValueError):
            cosine_similarity([0.0, 0.0], [1.0, 0.0])

    def test_f36_biometric_error_rates(self) -> None:
        # 10 false matches out of 10,000 -> FMR = 0.001
        non_mated = np.zeros(10_000)
        non_mated[:10] = 0.5
        self.assertAlmostEqual(biometric_fmr(non_mated, 0.22), 0.001, places=15)

        mated = np.array([0.8, 0.6, 0.15, 0.22])
        self.assertAlmostEqual(biometric_fnmr(mated, 0.22), 0.25, places=15)

        # Transaction FAR for k independent attempts
        self.assertAlmostEqual(transaction_far(0.01, 1), 0.01, places=15)
        self.assertAlmostEqual(transaction_far(0.1, 3), 1.0 - 0.9**3, places=15)

        fmrs, fnmrs = biometric_eval_curve(mated, non_mated, [0.1, 0.22, 0.7])
        self.assertTrue(np.all(np.diff(fmrs) <= 0.0))
        self.assertTrue(np.all(np.diff(fnmrs) >= 0.0))

    def test_f37_two_alternative_forced_choice(self) -> None:
        responses = [1] * 50 + [0] * 50
        self.assertAlmostEqual(two_afc_accuracy(responses), 0.5, places=15)
        self.assertAlmostEqual(two_afc_two_sided_pvalue(50, 100), 1.0, places=15)

        # Exact small-n check: n=4, k=4 -> P(K=0 or K=4) = 2/16 = 0.125
        self.assertAlmostEqual(two_afc_two_sided_pvalue(4, 4), 0.125, places=15)
        self.assertAlmostEqual(two_afc_two_sided_pvalue(0, 4), 0.125, places=15)
        # n=4, k=3 -> P(K in {0,1,3,4}) = 10/16 = 0.625
        self.assertAlmostEqual(two_afc_two_sided_pvalue(3, 4), 0.625, places=15)

        # Large-n stability check (log-gamma branch)
        p_large = two_afc_two_sided_pvalue(600, 1200)
        self.assertAlmostEqual(p_large, 1.0, places=12)
        p_extreme = two_afc_two_sided_pvalue(700, 1200)
        self.assertGreater(p_extreme, 0.0)
        self.assertLess(p_extreme, 1e-7)

    def test_phase1_pipeline_end_to_end(self) -> None:
        # Synthetic textured portrait-like RGB image (64x64x3)
        yy, xx = np.meshgrid(np.linspace(0.0, 1.0, 64), np.linspace(0.0, 1.0, 64), indexing="ij")
        img = np.stack(
            [
                0.55 + 0.20 * np.sin(4.0 * math.pi * xx) * np.cos(3.0 * math.pi * yy),
                0.45 + 0.15 * np.cos(5.0 * math.pi * yy),
                0.40 + 0.18 * np.sin(6.0 * math.pi * (xx + yy)),
            ],
            axis=-1,
        )
        img = np.clip(img, 0.05, 0.95)
        sd = elliptical_signed_distance(64, 64)
        cfg = CloakConfig(skirt_width=16.0, chroma_amplitude=0.012, warp_amplitude_px=0.5)

        out1 = apply_phase1_cloak(img, sd, ikm=b"phase1-test-key", salt=b"salt-01", config=cfg)
        out2 = apply_phase1_cloak(img, sd, ikm=b"phase1-test-key", salt=b"salt-01", config=cfg)
        out_diff_key = apply_phase1_cloak(img, sd, ikm=b"different-key", salt=b"salt-01", config=cfg)

        # Deterministic reproducibility & key sensitivity
        np.testing.assert_array_equal(out1.cloaked_srgb, out2.cloaked_srgb)
        self.assertFalse(np.allclose(out1.cloaked_srgb, out_diff_key.cloaked_srgb))

        # Strict Phase 1 mathematical invariants verified by CloakReport
        rep = out1.report
        self.assertLess(rep.pre_clip_orthogonality_residual, 1e-14)
        self.assertEqual(rep.outside_mask_energy_fraction, 0.0)
        self.assertGreater(rep.spectral_band_energy_fraction, 0.5)
        self.assertGreater(rep.min_jacobian_det, cfg.jacobian_tau)
        self.assertGreaterEqual(rep.mean_jacobian_barrier, 0.0)
        self.assertGreaterEqual(rep.thin_plate_bending_energy, 0.0)
        self.assertGreater(rep.mean_ciede2000, 0.0)
        self.assertLess(rep.mean_ciede2000, 5.0)
        self.assertGreater(rep.ssim_score, 0.90)
        self.assertGreater(rep.ms_ssim_score, 0.90)
        self.assertGreater(rep.stelacsf_reference_threshold, 0.0)
        self.assertLess(rep.haar_level2_roundtrip_error, 1e-13)

        # Outside mask (d <= 0), cloaked image is untouched because both delta and warp vanish!
        outside = sd <= 0.0
        np.testing.assert_allclose(out1.cloaked_srgb[outside], img[outside], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
