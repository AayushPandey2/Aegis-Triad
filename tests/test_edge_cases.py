"""Explicit edge-case, boundary-value, and error-path tests across all Phase 1 modules."""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.color import (
    ciede2000,
    iso_to_rgb,
    linear_to_srgb,
    orthogonality_residual,
    project_parallel,
    project_perpendicular,
    rgb_to_iso,
    srgb_to_linear,
    xyz_to_lab,
)
from cloak.crypto_keying import (
    HKDF_MAX_OUTPUT_LEN,
    haar_orthogonal_matrix,
    hkdf_expand,
    hkdf_extract,
    hkdf_sha256,
    projected_spherical_moments,
    signed_qr,
)
from cloak.geometry import (
    brown_conrady_radial_eigenvalues,
    cubic_bspline_weights,
    jacobian_2d,
    jacobian_barrier_grad_matrix,
    jacobian_determinant_barrier,
    lie_flow_scaling_and_squaring,
    sample_grid_bilinear,
    thin_plate_bending_energy,
    warp_image_bilinear,
)
from cloak.metrics import (
    biometric_fmr,
    biometric_fnmr,
    cosine_similarity_grad,
    dists_from_features,
    ms_ssim,
    ssim,
    transaction_far,
    two_afc_accuracy,
    two_afc_two_sided_pvalue,
)
from cloak.neural_ops import (
    TuckerFNO2dLayer,
    adain,
    bounded_tanh,
    bounded_tanh_lipschitz_bounds,
    film_modulate,
    init_topiq_params,
    topiq_cross_scale_fusion,
    tucker_parameter_counts,
    tucker_reconstruct,
)
from cloak.optimization import (
    cagrad_direction,
    ddpm_forward_marginal,
    ddpm_schedule,
    ddpm_snr,
    diagonal_gaussian_entropy,
    ema_update,
    lazy_r1_penalty,
    moving_anchor_blend,
    one_step_fomaml,
    relativistic_average_hinge_loss,
    sinkhorn_ot,
    tweedie_denoise_noise,
    tweedie_denoise_score,
)
from cloak.pipeline import CloakConfig, apply_phase1_cloak, elliptical_signed_distance
from cloak.psychophysics import (
    angular_spatial_frequency_cpd,
    stelacsf_sensitivity,
    subtended_visual_angle_deg,
    threshold_modulation,
    weber_fechner_jnd,
)
from cloak.spatial import (
    dft_product_convolution,
    downsampled_frequency,
    gaussian_optical_mtf,
    gaussian_psf_2d,
    haar_dwt2d_level1,
    haar_dwt2d_level2,
    haar_idwt2d_level1,
    haar_idwt2d_level2,
    outside_energy_fraction,
    spectral_band_energy_fraction,
    structure_tensor,
)


class TestEdgeCasesAndErrorPaths(unittest.TestCase):
    def test_color_validation_and_boundaries(self) -> None:
        with self.assertRaises(ValueError):
            rgb_to_iso(np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            iso_to_rgb(np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            project_parallel(np.zeros((2, 2)), [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            project_perpendicular(np.zeros((2, 2)), [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            orthogonality_residual(np.zeros((2, 3)), np.zeros((3, 3)))
        self.assertEqual(orthogonality_residual(np.zeros((0, 3)), np.zeros((0, 3))), 0.0)
        with self.assertRaises(ValueError):
            xyz_to_lab([0.1, 0.2, 0.3], white_point=[0.0, 1.0, 1.0])

        # sRGB exact breakpoint continuity tolerance (IEC published rounded constants)
        s_at = float(linear_to_srgb(0.0031308))
        self.assertAlmostEqual(s_at, 0.04045, delta=1e-6)
        self.assertAlmostEqual(float(srgb_to_linear(0.04045)), 0.0031308, delta=1e-7)

        # CIEDE2000 with both colors at exact neutral black (0, 0, 0)
        self.assertEqual(float(ciede2000([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])), 0.0)

    def test_spatial_validation_and_boundaries(self) -> None:
        with self.assertRaises(ValueError):
            outside_energy_fraction(np.zeros((4, 4)), np.zeros((4, 4, 3)))
        with self.assertRaises(ValueError):
            spectral_band_energy_fraction(np.zeros((4, 4)), np.ones((4, 4), dtype=bool))
        with self.assertRaises(ValueError):
            dft_product_convolution(np.zeros((2, 2, 2)), np.zeros((2, 2, 2)))
        with self.assertRaises(ValueError):
            gaussian_psf_2d([0.0, 0.0], sigma=0.0)
        with self.assertRaises(ValueError):
            gaussian_optical_mtf(0.1, sigma=-1.0)
        with self.assertRaises(ValueError):
            downsampled_frequency(0.1, rho=0.0)
        with self.assertRaises(ValueError):
            haar_dwt2d_level1(np.zeros((3, 4)))
        with self.assertRaises(ValueError):
            haar_idwt2d_level1(np.zeros((3, 4, 4)))
        with self.assertRaises(ValueError):
            haar_dwt2d_level2(np.zeros((1, 8, 8)), mode="invalid")
        with self.assertRaises(ValueError):
            haar_idwt2d_level2(np.zeros((15, 2, 2)))
        with self.assertRaises(ValueError):
            structure_tensor(np.zeros((4, 4, 3)))
        with self.assertRaises(ValueError):
            structure_tensor(np.zeros((4, 4)), rho=0.0)

    def test_geometry_validation_and_boundaries(self) -> None:
        # zero border_mode in bilinear sampling
        field = np.ones((4, 4))
        sampled = sample_grid_bilinear(field, np.array([[-1.0, 1.5], [-1.0, 1.5]]), border_mode="zero")
        self.assertEqual(sampled[0], 0.0)
        self.assertAlmostEqual(sampled[1], 1.0, places=15)

        # Lie flow steps=0 is exact Euler seed
        v = np.random.default_rng(11).normal(size=(2, 8, 8))
        np.testing.assert_allclose(lie_flow_scaling_and_squaring(v, steps=0), v, atol=1e-15)
        with self.assertRaises(ValueError):
            lie_flow_scaling_and_squaring(v, steps=-1)
        with self.assertRaises(ValueError):
            warp_image_bilinear(np.zeros((4, 4)), np.zeros((2, 5, 5)))
        with self.assertRaises(ValueError):
            cubic_bspline_weights(-0.1)
        with self.assertRaises(ValueError):
            brown_conrady_radial_eigenvalues(-0.01)
        with self.assertRaises(ValueError):
            jacobian_2d(np.zeros((2, 4, 4)), spacing=0.0)
        with self.assertRaises(ValueError):
            jacobian_determinant_barrier(1.0, tau=1.0)
        with self.assertRaises(ValueError):
            jacobian_barrier_grad_matrix(np.eye(3))
        with self.assertRaises(ValueError):
            thin_plate_bending_energy(np.zeros((2, 2)))

    def test_psychophysics_and_crypto_validation(self) -> None:
        with self.assertRaises(ValueError):
            subtended_visual_angle_deg(0.0, 50.0)
        with self.assertRaises(ValueError):
            angular_spatial_frequency_cpd(-1.0, 10.0, 50.0)
        with self.assertRaises(ValueError):
            threshold_modulation(0.0)
        with self.assertRaises(ValueError):
            weber_fechner_jnd(-0.1, k=0.02, l0=1.0)
        with self.assertRaises(ValueError):
            stelacsf_sensitivity(1.0, -0.1, 100.0, 10.0)
        with self.assertRaises(ValueError):
            stelacsf_sensitivity(1.0, 0.0, 0.0, 10.0)
        with self.assertRaises(ValueError):
            stelacsf_sensitivity(1.0, 0.0, 100.0, 0.0)
        with self.assertRaises(ValueError):
            stelacsf_sensitivity(1.0, 0.0, 100.0, 10.0, eccentricity=-1.0)

        # HKDF max length 8160 works cleanly
        prk = hkdf_extract(b"salt", b"ikm")
        max_okm = hkdf_expand(prk, b"info", HKDF_MAX_OUTPUT_LEN)
        self.assertEqual(len(max_okm), HKDF_MAX_OUTPUT_LEN)
        with self.assertRaises(ValueError):
            hkdf_expand(b"short", b"", 32)
        with self.assertRaises(ValueError):
            hkdf_sha256(b"ikm", -1)
        with self.assertRaises(ValueError):
            signed_qr(np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            haar_orthogonal_matrix(0)
        with self.assertRaises(ValueError):
            projected_spherical_moments(np.eye(3), r=-1.0)

    def test_neural_ops_validation(self) -> None:
        with self.assertRaises(ValueError):
            bounded_tanh(0.0, s=0.0)
        with self.assertRaises(ValueError):
            bounded_tanh_lipschitz_bounds(-1.0)
        with self.assertRaises(ValueError):
            tucker_parameter_counts((4, 4, 4, 4), (0, 2, 2, 2))
        with self.assertRaises(ValueError):
            tucker_reconstruct(np.zeros((2, 2, 2, 2)), np.zeros((3, 3)), np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 2)))
        layer = TuckerFNO2dLayer(2, 2, 4, 4, (2, 2, 2, 2))
        with self.assertRaises(ValueError):
            layer.forward(np.zeros((1, 2, 6, 6)))  # 2*modes_h > H
        with self.assertRaises(ValueError):
            film_modulate(np.zeros((3, 4, 4)), np.ones(2), np.zeros(2))
        with self.assertRaises(ValueError):
            adain(np.ones((2, 4, 4)), np.ones((2, 4, 4)), eps=-1e-3)
        params = init_topiq_params((2,), (2, 2))
        with self.assertRaises(ValueError):
            topiq_cross_scale_fusion([], [], params)

    def test_optimization_validation(self) -> None:
        with self.assertRaises(ValueError):
            sinkhorn_ot(np.zeros((2, 2)), [0.5, 0.5], [0.5, 0.5], eps=0.0)
        with self.assertRaises(ValueError):
            sinkhorn_ot(np.zeros((2, 2)), [0.0, 1.0], [0.5, 0.5], eps=0.1)
        with self.assertRaises(ValueError):
            sinkhorn_ot(np.zeros((2, 2)), [0.3, 0.3], [0.5, 0.5], eps=0.1)
        with self.assertRaises(ValueError):
            ddpm_schedule([0.0, 0.1])
        with self.assertRaises(ValueError):
            ddpm_schedule([0.1, 1.0])
        with self.assertRaises(ValueError):
            ddpm_forward_marginal([1.0], 1.0)
        with self.assertRaises(ValueError):
            ddpm_snr(0.0)
        with self.assertRaises(ValueError):
            tweedie_denoise_score([1.0], [0.0], a=0.0, sigma=1.0)
        with self.assertRaises(ValueError):
            tweedie_denoise_noise([1.0], [0.0], a=1.0, sigma=0.0)
        with self.assertRaises(ValueError):
            relativistic_average_hinge_loss([], [0.0])
        with self.assertRaises(ValueError):
            lazy_r1_penalty(np.ones((2, 3)), gamma=-1.0, step=0)
        with self.assertRaises(ValueError):
            one_step_fomaml([1.0], [], lambda _i, x: x, alpha=0.1)
        with self.assertRaises(ValueError):
            cagrad_direction(np.ones((2, 3)), c=1.0)
        # Single-task CAGrad: d* = (1 + c) g_0
        res1 = cagrad_direction(np.array([[3.0, 4.0]]), c=0.5)
        np.testing.assert_allclose(res1.direction, [4.5, 6.0], atol=1e-14)
        # Zero gradients CAGrad -> d* = 0
        res_z = cagrad_direction(np.zeros((3, 4)), c=0.5)
        np.testing.assert_allclose(res_z.direction, 0.0, atol=1e-15)
        with self.assertRaises(ValueError):
            ema_update([1.0], [2.0], rho=0.0)
        with self.assertRaises(ValueError):
            moving_anchor_blend([1.0], [0.0], lam_t=1.5, rho=0.5)
        with self.assertRaises(ValueError):
            diagonal_gaussian_entropy([math.inf])

    def test_metrics_and_pipeline_stress_cases(self) -> None:
        with self.assertRaises(ValueError):
            ssim(np.zeros((8, 8)), np.zeros((8, 8)), win_size=10)
        with self.assertRaises(ValueError):
            ms_ssim(np.zeros((8, 8)), np.zeros((8, 8)), weights=())
        with self.assertRaises(ValueError):
            dists_from_features([], [], [], [])
        with self.assertRaises(ValueError):
            cosine_similarity_grad([0.0, 0.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            biometric_fmr([], 0.5)
        with self.assertRaises(ValueError):
            biometric_fnmr([], 0.5)
        with self.assertRaises(ValueError):
            transaction_far(1.2, 3)
        with self.assertRaises(ValueError):
            two_afc_accuracy([0, 2, 1])
        with self.assertRaises(ValueError):
            two_afc_two_sided_pvalue(5, 4)

        # Pipeline stress 1: completely masked-out image (d <= 0 everywhere) -> zero change
        img = np.full((32, 32, 3), 0.5)
        sd_out = np.full((32, 32), -5.0)
        out_empty = apply_phase1_cloak(img, sd_out, ikm=b"key")
        np.testing.assert_allclose(out_empty.cloaked_srgb, img, atol=1e-12)
        self.assertEqual(out_empty.report.outside_mask_energy_fraction, 0.0)
        self.assertAlmostEqual(out_empty.report.min_jacobian_det, 1.0, places=12)

        # Pipeline stress 2: very large warp_amplitude_px automatically guarded so min_det > tau!
        sd = elliptical_signed_distance(32, 32)
        cfg_heavy = CloakConfig(skirt_width=8.0, warp_amplitude_px=25.0, jacobian_tau=0.91)
        out_heavy = apply_phase1_cloak(img, sd, ikm=b"heavy-warp", config=cfg_heavy)
        self.assertGreater(out_heavy.report.min_jacobian_det, 0.91)
        self.assertTrue(math.isfinite(out_heavy.report.mean_jacobian_barrier))

        # Pipeline stress 3: extreme warp_amplitude_px=1e6 never crashes barrier check
        cfg_extreme = CloakConfig(skirt_width=8.0, warp_amplitude_px=1e6, jacobian_tau=0.91)
        out_extreme = apply_phase1_cloak(img, sd, ikm=b"extreme-warp", config=cfg_extreme)
        self.assertGreater(out_extreme.report.min_jacobian_det, 0.91)

        # Pipeline validation: too-small image and invalid config raise ValueError
        with self.assertRaises(ValueError):
            apply_phase1_cloak(np.full((2, 2, 3), 0.5), np.zeros((2, 2)), ikm=b"k")
        with self.assertRaises(ValueError):
            apply_phase1_cloak(img, sd, ikm=b"k", config=CloakConfig(skirt_width=-1.0))

    def test_reviewer_regression_fixes(self) -> None:
        import warnings
        from cloak.geometry import brown_conrady_undistort
        from cloak.neural_ops import _sigmoid

        # 1. gaussian_optical_mtf explicit scalar vs vector disambiguation on length-2 input
        mtf_s = gaussian_optical_mtf([0.1, 0.2], sigma=1.0, vector=False)
        mtf_v = gaussian_optical_mtf([0.1, 0.2], sigma=1.0, vector=True)
        self.assertEqual(mtf_s.shape, (2,))
        self.assertEqual(mtf_v.shape, ())

        # 2. _sigmoid emits zero RuntimeWarnings on extreme magnitudes
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            vals = _sigmoid(np.array([-1000.0, 0.0, 1000.0]))
            self.assertEqual(len(caught), 0)
            np.testing.assert_allclose(vals, [0.0, 0.5, 1.0], atol=1e-15)

        # 3. TuckerFNO2dLayer produces Hermitian-symmetric spectrum on self-conjugate columns
        fno = TuckerFNO2dLayer(2, 2, modes_h=3, modes_w=3, ranks=(2, 2, 2, 2), rng=np.random.default_rng(7))
        u = np.random.default_rng(8).normal(size=(2, 16, 16))
        y_hat = fno.spectral_forward(u)
        rt = np.fft.rfft2(np.fft.irfft2(y_hat, s=(16, 16), axes=(-2, -1)), axes=(-2, -1))
        np.testing.assert_allclose(y_hat, rt, atol=1e-13)

        # 4. CAGrad adversarial cases: c=0 weights, 1e6:1 scale disparity, tiny 1e-8, 0 in conv{g_i}
        g_c0 = np.array([[1.0, 0.0], [0.0, 1.0], [-0.5, 0.5]])
        r_c0 = cagrad_direction(g_c0, c=0.0)
        g0 = np.mean(g_c0, axis=0)
        self.assertAlmostEqual(float(g0 @ (g_c0.T @ r_c0.weights)), r_c0.dual_value, places=14)

        for g_adv in [
            np.array([[1e6, 0.0, 0.0], [-1e6, 1.0, 0.0], [0.0, -1.0, 1.0], [0.0, 1.0, 1.0]]),
            np.array([[1e-8, 0.0], [-0.5e-8, 1e-8], [0.2e-8, -0.8e-8], [0.5e-8, 0.5e-8]]),
            np.array([[1.0, 0.0], [-1.0, 0.0], [0.1, 1.0]]),
        ]:
            r_adv = cagrad_direction(g_adv, c=0.5)
            g0_norm2 = float(np.linalg.norm(np.mean(g_adv, axis=0)) ** 2)
            self.assertLess((r_adv.dual_value - r_adv.primal_value) / g0_norm2, 1e-9)

        # 5. Sinkhorn convergence at small eps=1e-3 and 1e-2
        rng = np.random.default_rng(7)
        c_mat = rng.uniform(0.0, 1.0, size=(16, 16))
        unif = np.full(16, 1.0 / 16.0)
        for eps in (1e-2, 1e-3):
            sk = sinkhorn_ot(c_mat, unif, unif, eps=eps, max_iter=4000, tol=1e-10)
            self.assertTrue(sk.converged)
            self.assertLessEqual(sk.marginal_error, 1e-10)

        # 6. MS-SSIM continuity at M=1 around w=1.0
        im_a = rng.uniform(0.1, 0.9, size=(32, 32))
        im_b = np.clip(im_a + rng.normal(0.0, 0.15, size=(32, 32)), 0.0, 1.0)
        m1 = ms_ssim(im_a, im_b, weights=(1.0,))
        m1_eps = ms_ssim(im_a, im_b, weights=(0.9999,))
        self.assertAlmostEqual(m1_eps, m1**0.9999, places=13)

        # 7. transaction_far accuracy at tiny attempt_fmr = 1e-13
        far_val = transaction_far(1e-13, 10)
        self.assertAlmostEqual(far_val, 10 * 1e-13 - 45 * 1e-26, delta=1e-26)

        # 8. Brown-Conrady raises ValueError when failing to converge (not silent garbage)
        with self.assertRaises(ValueError):
            brown_conrady_undistort(0.6, 0.6, k1=-0.3, max_iter=5, tol=1e-12)

        # 9. NaN validation rejections across modules
        with self.assertRaises(ValueError):
            stelacsf_sensitivity(math.nan, 0.0, 100.0, 10.0)
        with self.assertRaises(ValueError):
            weber_fechner_jnd(math.nan, k=0.01, l0=1.0)
        with self.assertRaises(ValueError):
            jacobian_determinant_barrier(math.nan)
        with self.assertRaises(ValueError):
            ddpm_snr(math.nan)


if __name__ == "__main__":
    unittest.main()
