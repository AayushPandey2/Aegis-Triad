"""Tier 0 PyTorch parity, autograd, and edge-case test suite."""

from __future__ import annotations

import math
import unittest
from typing import TypedDict

import numpy as np

from cloak import color as np_color
from cloak import crypto_keying as np_crypto
from cloak import geometry as np_geometry
from cloak import metrics as np_metrics
from cloak import neural_ops as np_neural
from cloak import optimization as np_opt
from cloak import psychophysics as np_psych
from cloak import spatial as np_spatial
from cloak.objectives import GARIPOAdam as NpGARIPOAdam

try:
    import torch
except ModuleNotFoundError as exc:  # Phase 1 also runs without PyTorch.
    if exc.name != "torch":
        raise
    TORCH_AVAILABLE = False
else:
    import torch.nn.functional as F

    import cloak_torch
    from cloak_torch import color as pt_color
    from cloak_torch import compositor as pt_compositor
    from cloak_torch import crypto_keying as pt_crypto
    from cloak_torch import geometry as pt_geometry
    from cloak_torch import metrics as pt_metrics
    from cloak_torch import neural_ops as pt_neural
    from cloak_torch import objectives as pt_objectives
    from cloak_torch import optimization as pt_opt
    from cloak_torch import psychophysics as pt_psych
    from cloak_torch import recapture as pt_recapture
    from cloak_torch import spatial as pt_spatial
    from cloak_torch import wavetfno as pt_wavetfno
    from cloak import compositor as np_compositor
    from cloak import objectives as np_objectives
    from cloak import portraits as np_portraits
    from cloak import wavetfno as np_wavetfno

    TORCH_AVAILABLE = True


def _to_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


class _LensCoefficients(TypedDict):
    k1: float
    k2: float
    k3: float
    p1: float
    p2: float


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchTier0Exports(unittest.TestCase):
    def test_package_exports_match_tier0_symbols(self) -> None:
        self.assertEqual(cloak_torch.__version__, "0.1.0")
        expected = {
            "__version__",
            "BT709_WEIGHTS",
            "D65_WHITE",
            "SRGB_TO_XYZ_D65",
            "bt709_orthonormal_basis",
            "rgb_to_iso",
            "iso_to_rgb",
            "orthogonal_projections",
            "project_parallel",
            "project_perpendicular",
            "orthogonality_residual",
            "srgb_to_linear",
            "linear_to_srgb",
            "cielab_f",
            "linear_rgb_to_xyz",
            "xyz_to_lab",
            "srgb_to_lab",
            "lab_hue_deg",
            "hue_difference_deg",
            "ciede2000",
            "HAAR_2X2_MATRIX",
            "raised_cosine_taper",
            "raised_cosine_taper_derivative",
            "outside_energy_fraction",
            "dft_product_convolution",
            "spectral_band_energy_fraction",
            "gaussian_psf_2d",
            "gaussian_optical_mtf",
            "downsampled_frequency",
            "is_alias_free",
            "alias_fold_frequency",
            "haar_dwt2d_level1",
            "haar_idwt2d_level1",
            "haar_dwt2d_level2",
            "haar_idwt2d_level2",
            "gaussian_kernel_1d",
            "gaussian_smooth_2d",
            "structure_tensor",
            "structure_tensor_eigenvalues",
            "sample_grid_bilinear",
            "lie_flow_scaling_and_squaring",
            "warp_image_bilinear",
            "cubic_bspline_weights",
            "cubic_bspline_eval_2d",
            "brown_conrady_distort",
            "brown_conrady_radial_eigenvalues",
            "brown_conrady_undistort",
            "jacobian_2d",
            "jacobian_determinant_barrier",
            "jacobian_barrier_grad_j",
            "jacobian_barrier_grad_matrix",
            "thin_plate_bending_energy",
            "subtended_visual_angle_deg",
            "angular_spatial_frequency_cpd",
            "threshold_modulation",
            "threshold_normalized_contrast",
            "weber_fechner_jnd",
            "weber_fechner_perceptual_diff",
            "weber_fechner_finite_jnd",
            "stelacsf_sensitivity",
            "HKDF_HASH_LEN",
            "HKDF_MAX_OUTPUT_LEN",
            "hkdf_extract",
            "hkdf_expand",
            "hkdf_sha256",
            "signed_qr",
            "haar_orthogonal_matrix",
            "keyed_haar_orthogonal_matrix",
            "projected_spherical_moments",
            "MSSSIM_DEFAULT_WEIGHTS",
            "ssim_components",
            "ssim",
            "ms_ssim",
            "dists_from_features",
            "cosine_similarity",
            "cosine_similarity_grad",
            "biometric_fmr",
            "biometric_fnmr",
            "transaction_far",
            "biometric_eval_curve",
            "two_afc_accuracy",
            "two_afc_two_sided_pvalue",
        }
        self.assertTrue(expected.issubset(set(cloak_torch.__all__)))
        for sym in expected:
            self.assertTrue(hasattr(cloak_torch, sym), f"Missing export: {sym}")


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchColorParity(unittest.TestCase):
    def test_constants_and_linear_transforms_parity(self) -> None:
        np.testing.assert_allclose(_to_np(pt_color.BT709_WEIGHTS), np_color.BT709_WEIGHTS, atol=1e-15)
        np.testing.assert_allclose(_to_np(pt_color.SRGB_TO_XYZ_D65), np_color.SRGB_TO_XYZ_D65, atol=1e-15)
        np.testing.assert_allclose(_to_np(pt_color.D65_WHITE), np_color.D65_WHITE, atol=1e-15)
        np.testing.assert_allclose(_to_np(pt_color.bt709_orthonormal_basis()), np_color.bt709_orthonormal_basis(), atol=1e-15)

        rng = np.random.default_rng(101)
        rgb_np = rng.uniform(0.0, 1.0, size=(8, 8, 3))
        rgb_t = torch.tensor(rgb_np, dtype=torch.float64)

        np.testing.assert_allclose(_to_np(pt_color.rgb_to_iso(rgb_t)), np_color.rgb_to_iso(rgb_np), atol=1e-14)
        np.testing.assert_allclose(
            _to_np(pt_color.iso_to_rgb(pt_color.rgb_to_iso(rgb_t))),
            rgb_np,
            atol=1e-14,
        )

        p_par_t, p_perp_t = pt_color.orthogonal_projections(pt_color.BT709_WEIGHTS)
        p_par_np, p_perp_np = np_color.orthogonal_projections(np_color.BT709_WEIGHTS)
        np.testing.assert_allclose(_to_np(p_par_t), p_par_np, atol=1e-14)
        np.testing.assert_allclose(_to_np(p_perp_t), p_perp_np, atol=1e-14)

        a_par_t = pt_color.project_parallel(rgb_t, pt_color.BT709_WEIGHTS)
        b_perp_t = pt_color.project_perpendicular(rgb_t, pt_color.BT709_WEIGHTS)
        res_t = pt_color.orthogonality_residual(a_par_t, b_perp_t)
        self.assertEqual(res_t.ndim, 0)
        self.assertLess(float(res_t.item()), 1e-14)

        # Empty residual returns 0-D tensor 0.0
        empty_res = pt_color.orthogonality_residual(torch.zeros((0, 3), dtype=torch.float64), torch.zeros((0, 3), dtype=torch.float64))
        self.assertEqual(empty_res.ndim, 0)
        self.assertEqual(float(empty_res.item()), 0.0)

        # float32 dtype preservation even with default module constants
        rgb_f32 = torch.tensor(rgb_np, dtype=torch.float32)
        self.assertEqual(pt_color.rgb_to_iso(rgb_f32).dtype, torch.float32)
        self.assertEqual(pt_color.project_parallel(rgb_f32, pt_color.BT709_WEIGHTS).dtype, torch.float32)
        self.assertEqual(pt_color.srgb_to_lab(rgb_f32).dtype, torch.float32)
        np.testing.assert_allclose(_to_np(pt_color.srgb_to_lab(rgb_f32)), np_color.srgb_to_lab(rgb_np), rtol=1e-5, atol=1e-4)

    def test_transfer_lab_and_ciede2000_parity(self) -> None:
        vals = np.linspace(0.0, 1.0, 101)
        vals_t = torch.tensor(vals, dtype=torch.float64)
        np.testing.assert_allclose(_to_np(pt_color.linear_to_srgb(vals_t)), np_color.linear_to_srgb(vals), atol=1e-14)
        np.testing.assert_allclose(_to_np(pt_color.srgb_to_linear(vals_t)), np_color.srgb_to_linear(vals), atol=1e-14)
        np.testing.assert_allclose(_to_np(pt_color.cielab_f(vals_t)), np_color.cielab_f(vals), atol=1e-14)

        rng = np.random.default_rng(102)
        srgb = rng.uniform(0.0, 1.0, size=(16, 3))
        srgb_t = torch.tensor(srgb, dtype=torch.float64)
        np.testing.assert_allclose(_to_np(pt_color.srgb_to_lab(srgb_t)), np_color.srgb_to_lab(srgb), atol=1e-13)

        lab1 = rng.uniform([5, -50, -50], [95, 50, 50], size=(20, 3))
        lab2 = rng.uniform([5, -50, -50], [95, 50, 50], size=(20, 3))
        de_t = pt_color.ciede2000(torch.tensor(lab1), torch.tensor(lab2), k_l=1.1, k_c=0.9, k_h=1.2)
        de_np = np_color.ciede2000(lab1, lab2, k_l=1.1, k_c=0.9, k_h=1.2)
        np.testing.assert_allclose(_to_np(de_t), de_np, atol=1e-12)

        # Hue >= 360 edge case (b1 = -1e-20 in fp64 and -1e-9 in fp32)
        de_tiny_64 = float(pt_color.ciede2000([50.0, 10.0, -1e-20], [50.0, -10.0, 0.0]).item())
        de_zero_64 = float(pt_color.ciede2000([50.0, 10.0, 0.0], [50.0, -10.0, 0.0]).item())
        self.assertAlmostEqual(de_tiny_64, de_zero_64, places=12)

        l1_f32 = torch.tensor([50.0, 10.0, -1e-9], dtype=torch.float32)
        l2_f32 = torch.tensor([50.0, -10.0, 0.0], dtype=torch.float32)
        de_f32 = pt_color.ciede2000(l1_f32, l2_f32)
        self.assertEqual(de_f32.dtype, torch.float32)
        self.assertAlmostEqual(float(de_f32.item()), de_zero_64, places=4)

        # Hue helpers parity
        np.testing.assert_allclose(
            _to_np(pt_color.lab_hue_deg(torch.tensor(lab1[:, 1]), torch.tensor(lab1[:, 2]))),
            np_color.lab_hue_deg(lab1[:, 1], lab1[:, 2]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            _to_np(pt_color.hue_difference_deg([179.0, -179.0], [-179.0, 179.0])),
            np_color.hue_difference_deg([179.0, -179.0], [-179.0, 179.0]),
            atol=1e-13,
        )

    def test_color_autograd_and_singularities(self) -> None:
        x = torch.tensor([[0.2, 0.5, 0.8], [0.02, 0.4, 0.9]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(pt_color.rgb_to_iso, (x,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(pt_color.srgb_to_linear, (x,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(pt_color.linear_to_srgb, (x,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(pt_color.srgb_to_lab, (x,), eps=1e-6, atol=1e-4))

        # CIEDE2000 gradcheck away from neutral/branch kinks
        l1 = torch.tensor([[55.0, 18.0, 12.0], [38.0, -15.0, 22.0]], dtype=torch.float64, requires_grad=True)
        l2 = torch.tensor([[52.0, 21.0, 14.0], [41.0, -12.0, 19.0]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(pt_color.ciede2000, (l1, l2), eps=1e-6, atol=1e-4))

        # Singularity backward safety: zero/negative sRGB & cielab_f, (0,0) hue, identical & neutral CIEDE2000
        neg_x = torch.tensor([-0.2, 0.0, 0.5], dtype=torch.float64, requires_grad=True)
        for fn in (pt_color.linear_to_srgb, pt_color.srgb_to_linear, pt_color.cielab_f):
            (gradient,) = torch.autograd.grad(fn(neg_x).sum(), neg_x)
            self.assertTrue(torch.all(torch.isfinite(gradient)).item())

        clipped_x = torch.tensor([-0.1, 0.0, 1.2], dtype=torch.float64, requires_grad=True)
        (gradient,) = torch.autograd.grad(pt_color.srgb_to_linear(clipped_x, clip=True).sum(), clipped_x)
        self.assertTrue(torch.all(torch.isfinite(gradient)).item())

        z_a = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
        z_b = torch.tensor([0.0, 2.0], dtype=torch.float64, requires_grad=True)
        grad_a, grad_b = torch.autograd.grad(pt_color.lab_hue_deg(z_a, z_b).sum(), (z_a, z_b))
        self.assertTrue(torch.all(torch.isfinite(grad_a)).item())
        self.assertTrue(torch.all(torch.isfinite(grad_b)).item())

        c_ident = torch.tensor([[50.0, 0.0, 0.0], [50.0, 12.0, -8.0]], dtype=torch.float64, requires_grad=True)
        c_ident2 = c_ident.detach().clone().requires_grad_(True)
        grad_c1, grad_c2 = torch.autograd.grad(pt_color.ciede2000(c_ident, c_ident2).sum(), (c_ident, c_ident2))
        self.assertTrue(torch.all(torch.isfinite(grad_c1)).item())
        self.assertTrue(torch.all(torch.isfinite(grad_c2)).item())

        c_tiny_b1 = torch.tensor([50.0, 10.0, -1e-20], dtype=torch.float64, requires_grad=True)
        c_tiny_b2 = torch.tensor([50.0, -10.0, 0.0], dtype=torch.float64, requires_grad=True)
        (grad_tb1, grad_tb2) = torch.autograd.grad(pt_color.ciede2000(c_tiny_b1, c_tiny_b2), (c_tiny_b1, c_tiny_b2))
        self.assertTrue(torch.all(torch.isfinite(grad_tb1)).item())
        self.assertTrue(torch.all(torch.isfinite(grad_tb2)).item())

    def test_color_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            pt_color.rgb_to_iso(torch.zeros((4, 2)))
        with self.assertRaises(ValueError):
            pt_color.iso_to_rgb(torch.zeros((4, 4)))
        with self.assertRaises(ValueError):
            pt_color.orthogonal_projections([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            pt_color.orthogonal_projections([1.0, 1.0, 0.0], normalize=False)
        with self.assertRaises(ValueError):
            pt_color.orthogonality_residual(torch.zeros((2, 3)), torch.zeros((3, 3)))
        with self.assertRaises(ValueError):
            pt_color.xyz_to_lab([0.1, 0.2, 0.3], white_point=[0.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            pt_color.ciede2000([50, 0, 0], [50, 0, 0], k_l=0.0)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchSpatialParity(unittest.TestCase):
    def test_taper_fourier_mtf_haar_structure_parity(self) -> None:
        np.testing.assert_allclose(_to_np(pt_spatial.HAAR_2X2_MATRIX), np_spatial.HAAR_2X2_MATRIX, atol=1e-15)

        d_np = np.linspace(-10.0, 60.0, 16)[:, None] * np.ones((1, 16))
        d_t = torch.tensor(d_np, dtype=torch.float64)
        np.testing.assert_allclose(_to_np(pt_spatial.raised_cosine_taper(d_t)), np_spatial.raised_cosine_taper(d_np), atol=1e-14)
        np.testing.assert_allclose(
            _to_np(pt_spatial.raised_cosine_taper_derivative(d_t)),
            np_spatial.raised_cosine_taper_derivative(d_np),
            atol=1e-14,
        )

        rng = np.random.default_rng(201)
        fld_np = rng.normal(size=(16, 16, 3))
        fld_t = torch.tensor(fld_np, dtype=torch.float64)
        oe_t = pt_spatial.outside_energy_fraction(d_t, fld_t, skirt_width=None)
        self.assertEqual(oe_t.ndim, 0)
        self.assertAlmostEqual(float(oe_t.item()), np_spatial.outside_energy_fraction(d_np, fld_np), places=14)
        self.assertEqual(float(pt_spatial.outside_energy_fraction(d_t, fld_t, skirt_width=48.0).item()), 0.0)

        # Fourier product convolution 1D & 2D
        m1 = rng.normal(size=16)
        z1 = rng.normal(size=16)
        np.testing.assert_allclose(
            _to_np(pt_spatial.dft_product_convolution(m1, z1)),
            np_spatial.dft_product_convolution(m1, z1),
            atol=1e-12,
        )
        m2 = rng.normal(size=(8, 10))
        z2 = rng.normal(size=(8, 10))
        np.testing.assert_allclose(
            _to_np(pt_spatial.dft_product_convolution(m2, z2)),
            np_spatial.dft_product_convolution(m2, z2),
            atol=1e-12,
        )

        mask = np.zeros((16, 16), dtype=bool)
        mask[:4, :4] = True
        sb_t = pt_spatial.spectral_band_energy_fraction(fld_t, mask, spatial_axes=(0, 1))
        self.assertEqual(sb_t.ndim, 0)
        self.assertAlmostEqual(
            float(sb_t.item()),
            np_spatial.spectral_band_energy_fraction(fld_np, mask, spatial_axes=(0, 1)),
            places=13,
        )

        # PSF, MTF, Nyquist
        pts = rng.normal(size=(5, 2))
        np.testing.assert_allclose(_to_np(pt_spatial.gaussian_psf_2d(pts, 1.5)), np_spatial.gaussian_psf_2d(pts, 1.5), atol=1e-14)
        np.testing.assert_allclose(
            _to_np(pt_spatial.gaussian_optical_mtf([0.1, 0.2], 1.2, vector=False)),
            np_spatial.gaussian_optical_mtf([0.1, 0.2], 1.2, vector=False),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            _to_np(pt_spatial.gaussian_optical_mtf([0.1, 0.2], 1.2, vector=True)),
            np_spatial.gaussian_optical_mtf([0.1, 0.2], 1.2, vector=True),
            atol=1e-14,
        )
        self.assertAlmostEqual(float(pt_spatial.downsampled_frequency(0.3, 0.5).item()), 0.6, places=15)
        self.assertFalse(bool(pt_spatial.is_alias_free(0.25, 0.5).item()))
        self.assertAlmostEqual(float(pt_spatial.alias_fold_frequency(0.6).item()), -0.4, places=15)

        # Haar DWT/IDWT Level 1 & Level 2
        x2 = rng.normal(size=(3, 16, 16))
        x2_t = torch.tensor(x2, dtype=torch.float64)
        np.testing.assert_allclose(_to_np(pt_spatial.haar_dwt2d_level1(x2_t)), np_spatial.haar_dwt2d_level1(x2), atol=1e-14)
        np.testing.assert_allclose(_to_np(pt_spatial.haar_idwt2d_level1(pt_spatial.haar_dwt2d_level1(x2_t))), x2, atol=1e-14)
        for mode in ("packet", "pyramid"):
            c2_t = pt_spatial.haar_dwt2d_level2(x2_t, mode=mode)
            c2_np = np_spatial.haar_dwt2d_level2(x2, mode=mode)
            np.testing.assert_allclose(_to_np(c2_t), c2_np, atol=1e-14)
            np.testing.assert_allclose(_to_np(pt_spatial.haar_idwt2d_level2(c2_t, mode=mode)), x2, atol=1e-14)

        # Smoothing (including small 3x3 with sigma=2.0 -> radius=8 >= 3) & structure tensor
        img2d = rng.normal(size=(16, 18))
        img2d_t = torch.tensor(img2d, dtype=torch.float64)
        np.testing.assert_allclose(_to_np(pt_spatial.gaussian_smooth_2d(img2d_t, 1.5)), np_spatial.gaussian_smooth_2d(img2d, 1.5), atol=1e-14)
        small = rng.normal(size=(3, 3))
        np.testing.assert_allclose(
            _to_np(pt_spatial.gaussian_smooth_2d(torch.tensor(small), 2.0)),
            np_spatial.gaussian_smooth_2d(small, 2.0),
            atol=1e-14,
        )

        j11_t, j12_t, j22_t = pt_spatial.structure_tensor(img2d_t, sigma=1.0, rho=2.0)
        j11_n, j12_n, j22_n = np_spatial.structure_tensor(img2d, sigma=1.0, rho=2.0)
        np.testing.assert_allclose(_to_np(j11_t), j11_n, atol=1e-13)
        np.testing.assert_allclose(_to_np(j12_t), j12_n, atol=1e-13)
        np.testing.assert_allclose(_to_np(j22_t), j22_n, atol=1e-13)
        lp_t, lm_t = pt_spatial.structure_tensor_eigenvalues(j11_t, j12_t, j22_t)
        lp_n, lm_n = np_spatial.structure_tensor_eigenvalues(j11_n, j12_n, j22_n)
        np.testing.assert_allclose(_to_np(lp_t), lp_n, atol=1e-13)
        np.testing.assert_allclose(_to_np(lm_t), lm_n, atol=1e-13)

        # float32 dtype preservation
        img_f32 = torch.tensor(img2d, dtype=torch.float32)
        self.assertEqual(pt_spatial.gaussian_smooth_2d(img_f32, 1.5).dtype, torch.float32)
        self.assertEqual(pt_spatial.haar_dwt2d_level2(torch.tensor(x2, dtype=torch.float32)).dtype, torch.float32)
        self.assertEqual(pt_spatial.structure_tensor(img_f32)[0].dtype, torch.float32)

    def test_spatial_autograd_and_singularities(self) -> None:
        d = torch.tensor([[5.0, 20.0], [30.0, 50.0]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda t: pt_spatial.raised_cosine_taper(t, 48.0), (d,), eps=1e-6, atol=1e-4))

        fld = torch.randn((4, 4, 2), dtype=torch.float64, requires_grad=True)
        d_grid = torch.linspace(-5.0, 40.0, 16, dtype=torch.float64).reshape(4, 4).requires_grad_(True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda dd, ff: pt_spatial.outside_energy_fraction(dd, ff, skirt_width=32.0),
                (d_grid, fld),
                eps=1e-6,
                atol=1e-4,
            )
        )

        mask = torch.zeros((6, 6), dtype=torch.bool)
        mask[:2, :2] = True
        fld6 = torch.randn((6, 6, 2), dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda ff: pt_spatial.spectral_band_energy_fraction(ff, mask, spatial_axes=(0, 1)),
                (fld6,),
                eps=1e-6,
                atol=1e-4,
            )
        )

        # Zero-energy bin backward in spectral_band_energy_fraction
        const_fld = torch.ones((4, 4), dtype=torch.float64, requires_grad=True)
        ac_mask = torch.zeros((4, 4), dtype=torch.bool)
        ac_mask[1, 1] = True
        (gradient,) = torch.autograd.grad(pt_spatial.spectral_band_energy_fraction(const_fld, ac_mask), const_fld)
        self.assertTrue(torch.all(torch.isfinite(gradient)).item())

        # Haar DWT/IDWT + Gaussian PSF/MTF/smooth (including small 3x3) + structure tensor gradchecks
        hw = torch.randn((2, 8, 8), dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda t: pt_spatial.haar_idwt2d_level1(pt_spatial.haar_dwt2d_level1(t)), (hw,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda t: pt_spatial.haar_idwt2d_level2(pt_spatial.haar_dwt2d_level2(t, mode="pyramid"), mode="pyramid"), (hw,), eps=1e-6, atol=1e-4))

        pts_g = torch.randn((3, 2), dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda p: pt_spatial.gaussian_psf_2d(p, 1.5), (pts_g,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda f: pt_spatial.gaussian_optical_mtf(f, 1.2, vector=True), (pts_g,), eps=1e-6, atol=1e-4))

        small = torch.randn((3, 3), dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda t: pt_spatial.gaussian_smooth_2d(t, 2.0), (small,), eps=1e-6, atol=1e-4))

        img = torch.randn((6, 6), dtype=torch.float64, requires_grad=True)

        def eigenvalue_sum(image: torch.Tensor) -> torch.Tensor:
            high, low = pt_spatial.structure_tensor_eigenvalues(*pt_spatial.structure_tensor(image, sigma=0.8, rho=1.2))
            return high + low

        self.assertTrue(torch.autograd.gradcheck(eigenvalue_sum, (img,), eps=1e-6, atol=1e-4))

        # Singularity backward: constant image -> J = 0 -> hypot(0, 0) must not NaN
        const_img = torch.full((6, 6), 0.5, dtype=torch.float64, requires_grad=True)
        lp, lm = pt_spatial.structure_tensor_eigenvalues(*pt_spatial.structure_tensor(const_img))
        (gradient,) = torch.autograd.grad(lp.sum() + lm.sum(), const_img)
        self.assertTrue(torch.all(torch.isfinite(gradient)).item())

    def test_spatial_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            pt_spatial.raised_cosine_taper(0.0, skirt_width=0.0)
        with self.assertRaises(ValueError):
            pt_spatial.outside_energy_fraction(torch.zeros((4, 4)), torch.zeros((4, 4, 3)))
        with self.assertRaises(ValueError):
            pt_spatial.spectral_band_energy_fraction(torch.zeros((4, 4)), torch.ones((4, 4), dtype=torch.bool))
        with self.assertRaises(ValueError):
            pt_spatial.haar_dwt2d_level2(torch.zeros((1, 8, 8)), mode="invalid")
        with self.assertRaises(ValueError):
            pt_spatial.structure_tensor(torch.zeros((4, 4, 3)))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchGeometryParity(unittest.TestCase):
    def test_geometry_value_parity(self) -> None:
        rng = np.random.default_rng(301)
        field = rng.normal(size=(3, 12, 14))
        coords = np.stack(
            [
                rng.uniform(-1.0, 12.0, size=(5, 6)),
                rng.uniform(-1.0, 14.0, size=(5, 6)),
            ],
            axis=0,
        )
        for mode in ("clamp", "zero"):
            np.testing.assert_allclose(
                _to_np(pt_geometry.sample_grid_bilinear(torch.tensor(field), torch.tensor(coords), border_mode=mode)),
                np_geometry.sample_grid_bilinear(field, coords, border_mode=mode),
                atol=1e-14,
            )

        # H=1, W=1 corner case in sample_grid_bilinear
        single = torch.tensor([[3.5]], dtype=torch.float64)
        self.assertAlmostEqual(
            float(pt_geometry.sample_grid_bilinear(single, torch.tensor([[0.0], [0.0]])).item()),
            3.5,
            places=15,
        )

        vel = 0.25 * rng.normal(size=(2, 10, 10))
        np.testing.assert_allclose(
            _to_np(pt_geometry.lie_flow_scaling_and_squaring(torch.tensor(vel), steps=5)),
            np_geometry.lie_flow_scaling_and_squaring(vel, steps=5),
            atol=1e-13,
        )
        img = rng.uniform(0.0, 1.0, size=(10, 10, 3))
        disp = np_geometry.lie_flow_scaling_and_squaring(vel, steps=5)
        np.testing.assert_allclose(
            _to_np(pt_geometry.warp_image_bilinear(torch.tensor(img), torch.tensor(disp), channels_last=True)),
            np_geometry.warp_image_bilinear(img, disp, channels_last=True),
            atol=1e-14,
        )

        # Cubic B-spline
        ctrl = rng.normal(size=(2, 6, 7))
        bcoords = np.stack([rng.uniform(0.0, 5.0, size=(8, 9)), rng.uniform(0.0, 6.0, size=(8, 9))], axis=0)
        np.testing.assert_allclose(
            _to_np(pt_geometry.cubic_bspline_eval_2d(torch.tensor(ctrl), torch.tensor(bcoords))),
            np_geometry.cubic_bspline_eval_2d(ctrl, bcoords),
            atol=1e-14,
        )

        # Brown-Conrady distort/undistort/eigenvalues (fp64 & fp32)
        params: _LensCoefficients = {"k1": -0.18, "k2": 0.04, "k3": -0.005, "p1": 0.0015, "p2": -0.002}
        xx, yy = np.meshgrid(np.linspace(-0.4, 0.4, 5), np.linspace(-0.3, 0.3, 5))
        xd, yd = np_geometry.brown_conrady_distort(xx, yy, **params)
        xd_t, yd_t = pt_geometry.brown_conrady_distort(torch.tensor(xx), torch.tensor(yy), **params)
        np.testing.assert_allclose(_to_np(xd_t), xd, atol=1e-15)
        np.testing.assert_allclose(_to_np(yd_t), yd, atol=1e-15)

        xu_t, yu_t = pt_geometry.brown_conrady_undistort(xd_t, yd_t, **params)
        np.testing.assert_allclose(_to_np(xu_t), xx, atol=1e-11)
        np.testing.assert_allclose(_to_np(yu_t), yy, atol=1e-11)

        # float32 undistortion keeps float32 output & converges via internal fp64 loop
        xd_32, yd_32 = pt_geometry.brown_conrady_distort(
            torch.tensor(xx, dtype=torch.float32),
            torch.tensor(yy, dtype=torch.float32),
            **params,
        )
        xu_32, yu_32 = pt_geometry.brown_conrady_undistort(xd_32, yd_32, **params)
        self.assertEqual(xu_32.dtype, torch.float32)
        self.assertEqual(yu_32.dtype, torch.float32)
        np.testing.assert_allclose(_to_np(xu_32), xx, atol=1e-5)

        # Jacobian, barrier, bending energy
        j_t, det_t = pt_geometry.jacobian_2d(torch.tensor(disp), is_displacement=True, spacing=1.5)
        j_n, det_n = np_geometry.jacobian_2d(disp, is_displacement=True, spacing=1.5)
        np.testing.assert_allclose(_to_np(j_t), j_n, atol=1e-14)
        np.testing.assert_allclose(_to_np(det_t), det_n, atol=1e-14)

        j_mat = np.array([[1.08, 0.04], [-0.03, 0.97]], dtype=np.float64)
        np.testing.assert_allclose(
            _to_np(pt_geometry.jacobian_barrier_grad_matrix(torch.tensor(j_mat), tau=0.91)),
            np_geometry.jacobian_barrier_grad_matrix(j_mat, tau=0.91),
            atol=1e-13,
        )

        bend_t = pt_geometry.thin_plate_bending_energy(torch.tensor(disp), hx=1.2, hy=0.8)
        self.assertEqual(bend_t.ndim, 0)
        self.assertAlmostEqual(
            float(bend_t.item()),
            np_geometry.thin_plate_bending_energy(disp, hx=1.2, hy=0.8),
            places=12,
        )

    def test_geometry_autograd_and_errors(self) -> None:
        field = torch.randn((2, 6, 6), dtype=torch.float64, requires_grad=True)
        # Non-integer coordinates so bilinear floor is strictly smooth
        coords = torch.tensor([[[1.3, 2.7], [3.2, 4.1]], [[0.6, 3.4], [2.2, 1.8]]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda f, c: pt_geometry.sample_grid_bilinear(f, c, border_mode="clamp"),
                (field, coords),
                eps=1e-6,
                atol=1e-4,
            )
        )

        vel = (0.05 * torch.randn((2, 6, 6), dtype=torch.float64)).requires_grad_(True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda v: pt_geometry.lie_flow_scaling_and_squaring(v, steps=3),
                (vel,),
                eps=1e-6,
                atol=1e-4,
            )
        )
        img_w = torch.rand((6, 6, 3), dtype=torch.float64, requires_grad=True)
        disp_w = torch.full((2, 6, 6), 0.35, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda im, dp: pt_geometry.warp_image_bilinear(im, dp, channels_last=True),
                (img_w, disp_w),
                eps=1e-6,
                atol=1e-4,
            )
        )

        ctrl = torch.randn((4, 4), dtype=torch.float64, requires_grad=True)
        bcoords = torch.tensor([[[0.4, 1.6], [2.3, 2.7]], [[0.7, 1.2], [1.8, 2.4]]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                pt_geometry.cubic_bspline_eval_2d,
                (ctrl, bcoords),
                eps=1e-6,
                atol=1e-4,
            )
        )

        xd = torch.tensor([0.1, -0.2], dtype=torch.float64, requires_grad=True)
        yd = torch.tensor([0.15, 0.05], dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda a, b: pt_geometry.brown_conrady_undistort(a, b, k1=-0.15, k2=0.03, p1=0.002, p2=-0.001),
                (xd, yd),
                eps=1e-6,
                atol=1e-4,
            )
        )
        j_mat_g = torch.tensor([[1.08, 0.04], [-0.03, 0.97]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda jm: pt_geometry.jacobian_barrier_grad_matrix(jm, tau=0.91),
                (j_mat_g,),
                eps=1e-6,
                atol=1e-4,
            )
        )

        disp_small = (0.02 * torch.randn((2, 5, 5), dtype=torch.float64)).requires_grad_(True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda d: pt_geometry.jacobian_determinant_barrier(pt_geometry.jacobian_2d(d)[1], tau=0.8) + 0.0 * pt_geometry.thin_plate_bending_energy(d),
                (disp_small,),
                eps=1e-6,
                atol=1e-4,
            )
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                pt_geometry.thin_plate_bending_energy,
                (disp_small,),
                eps=1e-6,
                atol=1e-4,
            )
        )

        with self.assertRaises(ValueError):
            pt_geometry.brown_conrady_undistort(0.6, 0.6, k1=-0.3, max_iter=5, tol=1e-12)
        with self.assertRaises(ValueError):
            pt_geometry.jacobian_determinant_barrier(0.91, tau=0.91)
        with self.assertRaises(ValueError):
            pt_geometry.thin_plate_bending_energy(torch.zeros((2, 2)))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchPsychophysicsParity(unittest.TestCase):
    def test_psychophysics_value_parity_and_dtypes(self) -> None:
        self.assertAlmostEqual(float(pt_psych.subtended_visual_angle_deg(20.0, 50.0).item()), float(np_psych.subtended_visual_angle_deg(20.0, 50.0)), places=13)
        self.assertAlmostEqual(float(pt_psych.angular_spatial_frequency_cpd(20.0, 20.0, 50.0).item()), float(np_psych.angular_spatial_frequency_cpd(20.0, 20.0, 50.0)), places=13)
        self.assertAlmostEqual(float(pt_psych.threshold_modulation(50.0).item()), 0.02, places=15)
        self.assertAlmostEqual(float(pt_psych.threshold_normalized_contrast(0.02, 50.0).item()), 1.0, places=15)
        self.assertAlmostEqual(float(pt_psych.weber_fechner_jnd(50.0, k=0.02, l0=1.5).item()), float(np_psych.weber_fechner_jnd(50.0, k=0.02, l0=1.5)), places=14)
        self.assertAlmostEqual(float(pt_psych.weber_fechner_perceptual_diff(55.0, 50.0, k=0.02, l0=1.5).item()), float(np_psych.weber_fechner_perceptual_diff(55.0, 50.0, k=0.02, l0=1.5)), places=14)
        self.assertAlmostEqual(float(pt_psych.weber_fechner_finite_jnd(50.0, k=0.02, l0=1.5).item()), float(np_psych.weber_fechner_finite_jnd(50.0, k=0.02, l0=1.5)), places=14)

        freqs = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
        np.testing.assert_allclose(
            _to_np(pt_psych.stelacsf_sensitivity(torch.tensor(freqs), 0.0, 100.0, 10.0, eccentricity=5.0, theta=-180.0)),
            np_psych.stelacsf_sensitivity(freqs, 0.0, 100.0, 10.0, eccentricity=5.0, theta=-180.0),
            atol=1e-12,
        )
        # theta=-180 == theta=180
        self.assertAlmostEqual(
            float(pt_psych.stelacsf_sensitivity(4.0, 0.0, 100.0, 10.0, eccentricity=20.0, theta=-180.0).item()),
            float(pt_psych.stelacsf_sensitivity(4.0, 0.0, 100.0, 10.0, eccentricity=20.0, theta=180.0).item()),
            places=12,
        )

        # High luminance L=1e8 stability in fp64 & fp32, and mixed fp32 + Python float stays fp32
        f32 = torch.tensor(freqs, dtype=torch.float32)
        s_f32 = pt_psych.stelacsf_sensitivity(f32, 0.0, 1e8, 10.0)
        self.assertEqual(s_f32.dtype, torch.float32)
        self.assertTrue(torch.all(torch.isfinite(s_f32) & (s_f32 > 0.0)).item())
        s_ref_bright = np_psych.stelacsf_sensitivity(freqs, 0.0, 1e8, 10.0)
        np.testing.assert_allclose(_to_np(s_f32), s_ref_bright, rtol=1e-4)

    def test_psychophysics_autograd_and_errors(self) -> None:
        w = torch.tensor(15.0, dtype=torch.float64, requires_grad=True)
        d = torch.tensor(50.0, dtype=torch.float64, requires_grad=True)
        k = torch.tensor(20.0, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(pt_psych.angular_spatial_frequency_cpd, (k, w, d), eps=1e-6, atol=1e-4))
        lum_wf = torch.tensor([10.0, 50.0], dtype=torch.float64, requires_grad=True)
        lref_wf = torch.tensor([12.0, 45.0], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: pt_psych.weber_fechner_jnd(x, k=0.02, l0=1.5), (lum_wf,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda x: pt_psych.weber_fechner_finite_jnd(x, k=0.02, l0=1.5), (lum_wf,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda x, y: pt_psych.weber_fechner_perceptual_diff(x, y, k=0.02, l0=1.5), (lum_wf, lref_wf), eps=1e-6, atol=1e-4))
        sens_t = torch.tensor([25.0, 60.0], dtype=torch.float64, requires_grad=True)
        mod_t = torch.tensor([0.02, 0.01], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(pt_psych.threshold_modulation, (sens_t,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(pt_psych.threshold_normalized_contrast, (mod_t, sens_t), eps=1e-6, atol=1e-4))

        f = torch.tensor([0.5, 4.0], dtype=torch.float64, requires_grad=True)
        nu = torch.tensor([1.0, 5.0], dtype=torch.float64, requires_grad=True)
        lum = torch.tensor([50.0, 100.0], dtype=torch.float64, requires_grad=True)
        area = torch.tensor([5.0, 10.0], dtype=torch.float64, requires_grad=True)
        # Gradcheck uses central differences, so eccentricity must be interior.
        ecc = torch.tensor([1.0, 10.0], dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda ff, nn, ll, aa, ee: pt_psych.stelacsf_sensitivity(ff, nn, ll, aa, eccentricity=ee),
                (f, nu, lum, area, ecc),
                eps=1e-6,
                atol=1e-4,
            )
        )

        # Critical nu == 0 backward check (must be finite, no NaN!)
        nu_zero = torch.tensor([0.0, 5.0], dtype=torch.float64, requires_grad=True)
        s_nu0 = pt_psych.stelacsf_sensitivity(torch.tensor([2.0, 4.0], dtype=torch.float64), nu_zero, 100.0, 10.0)
        (time_gradient,) = torch.autograd.grad(s_nu0.sum(), nu_zero)
        self.assertTrue(torch.all(torch.isfinite(time_gradient)).item())

        for bad_args in (
            (0.0, 0.0, 100.0, 10.0),
            (1.0, -0.1, 100.0, 10.0),
            (1.0, 0.0, 0.0, 10.0),
            (1.0, 0.0, 100.0, 0.0),
            (math.nan, 0.0, 100.0, 10.0),
        ):
            with self.assertRaises(ValueError):
                pt_psych.stelacsf_sensitivity(*bad_args)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchCryptoKeyingParity(unittest.TestCase):
    def test_hkdf_and_haar_parity(self) -> None:
        ikm1 = bytes.fromhex("0b" * 22)
        salt1 = bytes.fromhex("000102030405060708090a0b0c")
        info1 = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
        self.assertEqual(pt_crypto.hkdf_sha256(ikm1, 42, salt=salt1, info=info1), np_crypto.hkdf_sha256(ikm1, 42, salt=salt1, info=info1))
        self.assertEqual(pt_crypto.hkdf_expand(pt_crypto.hkdf_extract(None, ikm1), b"", 0), b"")
        with self.assertRaises(ValueError):
            pt_crypto.hkdf_expand(pt_crypto.hkdf_extract(None, ikm1), b"", pt_crypto.HKDF_MAX_OUTPUT_LEN + 1)

        # Keyed Haar exact parity with cloak.crypto_keying
        q_pt = pt_crypto.keyed_haar_orthogonal_matrix(16, b"test-secret", salt=b"s", context=b"ctx")
        q_np = np_crypto.keyed_haar_orthogonal_matrix(16, b"test-secret", salt=b"s", context=b"ctx")
        np.testing.assert_allclose(_to_np(q_pt), q_np, atol=1e-13)
        np.testing.assert_allclose(_to_np(q_pt.T @ q_pt), np.eye(16), atol=1e-13)

        q_f32 = pt_crypto.keyed_haar_orthogonal_matrix(16, b"test-secret", salt=b"s", context=b"ctx", dtype=torch.float32)
        self.assertEqual(q_f32.dtype, torch.float32)
        np.testing.assert_allclose(_to_np(q_f32.T @ q_f32), np.eye(16), atol=1e-5)

        # Zero matrix signed_qr -> orthogonal Q_H = I
        q_z, r_z = pt_crypto.signed_qr(torch.zeros((4, 4), dtype=torch.float64))
        np.testing.assert_allclose(_to_np(q_z.T @ q_z), np.eye(4), atol=1e-14)
        self.assertTrue(torch.all(torch.diagonal(r_z) >= 0.0).item())

        # Projected spherical moments
        w = torch.randn((5, 12), dtype=torch.float64, requires_grad=True)
        m_pt, v_pt = pt_crypto.projected_spherical_moments(w, r=2.3, s=1.7)
        m_np, v_np = np_crypto.projected_spherical_moments(w.detach().numpy(), r=2.3, s=1.7)
        self.assertEqual(m_pt, m_np)
        self.assertEqual(v_pt.ndim, 0)
        self.assertAlmostEqual(float(v_pt.item()), v_np, places=13)

        # Gradcheck on signed_qr (well-conditioned non-singular) and projected_spherical_moments
        g_reg = torch.tensor([[2.0, 0.3, -0.1], [0.1, 1.8, 0.4], [-0.2, 0.2, 2.2]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda g: pt_crypto.signed_qr(g)[0], (g_reg,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda wm: pt_crypto.projected_spherical_moments(wm, r=2.3, s=1.7)[1], (w,), eps=1e-6, atol=1e-4))

        with self.assertRaises(ValueError):
            pt_crypto.signed_qr(torch.zeros((2, 3)))
        with self.assertRaises(ValueError):
            pt_crypto.haar_orthogonal_matrix(0)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchMetricsParity(unittest.TestCase):
    def test_ssim_msssim_dists_cosine_biometric_parity(self) -> None:
        self.assertEqual(pt_metrics.MSSSIM_DEFAULT_WEIGHTS, np_metrics.MSSSIM_DEFAULT_WEIGHTS)
        rng = np.random.default_rng(401)
        im_a = rng.uniform(0.05, 0.95, size=(64, 64, 3))
        im_b = np.clip(im_a + 0.08 * rng.normal(size=im_a.shape), 0.0, 1.0)

        a_hwc = torch.tensor(im_a, dtype=torch.float64)
        b_hwc = torch.tensor(im_b, dtype=torch.float64)
        a_nchw = a_hwc.permute(2, 0, 1).unsqueeze(0)
        b_nchw = b_hwc.permute(2, 0, 1).unsqueeze(0)

        for pad in ("reflect", "valid"):
            s_pt = pt_metrics.ssim(a_hwc, b_hwc, padding=pad)
            s_2d = pt_metrics.ssim(a_hwc[..., 0], b_hwc[..., 0], padding=pad)
            s_nchw = pt_metrics.ssim(a_nchw, b_nchw, padding=pad)
            s_np = np_metrics.ssim(im_a, im_b, padding=pad)
            self.assertEqual(s_pt.ndim, 0)
            self.assertAlmostEqual(float(s_pt.item()), s_np, places=13)
            self.assertAlmostEqual(float(s_2d.item()), np_metrics.ssim(im_a[..., 0], im_b[..., 0], padding=pad), places=13)
            self.assertAlmostEqual(float(s_nchw.item()), s_np, places=13)

        # 64x64 5-scale MS-SSIM (exercises 4x4 coarsest scale where win_size=11 radius=5 >= 4)
        ms_pt = pt_metrics.ms_ssim(a_hwc, b_hwc)
        ms_2d = pt_metrics.ms_ssim(a_hwc[..., 0], b_hwc[..., 0])
        ms_nchw = pt_metrics.ms_ssim(a_nchw, b_nchw)
        ms_np = np_metrics.ms_ssim(im_a, im_b)
        self.assertEqual(ms_pt.ndim, 0)
        self.assertAlmostEqual(float(ms_pt.item()), ms_np, places=13)
        self.assertAlmostEqual(float(ms_2d.item()), np_metrics.ms_ssim(im_a[..., 0], im_b[..., 0]), places=13)
        self.assertAlmostEqual(float(ms_nchw.item()), ms_np, places=13)
        self.assertAlmostEqual(
            float(pt_metrics.ms_ssim(a_hwc, b_hwc, weights=(1.0,)).item()),
            float(pt_metrics.ssim(a_hwc, b_hwc).item()),
            places=14,
        )

        # Inverted contrast clamp_negative=True vs False
        inv_hwc = 1.0 - a_hwc
        ms_inv = pt_metrics.ms_ssim(a_hwc, inv_hwc, clamp_negative=True)
        self.assertTrue(torch.isfinite(ms_inv).item() and float(ms_inv.item()) >= 0.0)
        with self.assertRaises(ValueError):
            pt_metrics.ms_ssim(a_hwc, inv_hwc, clamp_negative=False)

        # float32 preservation
        s_f32 = pt_metrics.ms_ssim(a_nchw.float(), b_nchw.float())
        self.assertEqual(s_f32.dtype, torch.float32)
        self.assertAlmostEqual(float(s_f32.item()), ms_np, places=5)

        # DISTS (3D & 4D batch)
        f_ref = [rng.normal(size=(3, 12, 12)), rng.normal(size=(4, 6, 6))]
        f_dst = [f + 0.2 * rng.normal(size=f.shape) for f in f_ref]
        alpha = [np.full(3, 1.0 / 14.0), np.full(4, 1.0 / 14.0)]
        beta = [np.full(3, 1.0 / 14.0), np.full(4, 1.0 / 14.0)]
        d_np = np_metrics.dists_from_features(f_ref, f_dst, alpha, beta)
        d_pt3 = pt_metrics.dists_from_features([torch.tensor(f) for f in f_ref], [torch.tensor(f) for f in f_dst], alpha, beta)
        d_pt4 = pt_metrics.dists_from_features([torch.tensor(f).unsqueeze(0) for f in f_ref], [torch.tensor(f).unsqueeze(0) for f in f_dst], alpha, beta)
        self.assertAlmostEqual(float(d_pt3.item()), d_np, places=13)
        self.assertAlmostEqual(float(d_pt4.item()), d_np, places=13)

        # Cosine similarity & grad
        x = np.array([1.5, -2.0, 0.7, 3.1])
        y = np.array([-0.5, 1.2, 2.3, 0.4])
        np.testing.assert_allclose(_to_np(pt_metrics.cosine_similarity(x, y)), np_metrics.cosine_similarity(x, y), atol=1e-13)
        np.testing.assert_allclose(_to_np(pt_metrics.cosine_similarity_grad(x, y)), np_metrics.cosine_similarity_grad(x, y), atol=1e-13)

        # Biometrics & 2AFC
        mated = np.array([0.55, 0.72, 0.81, 0.45, 0.90])
        non_mated = np.array([0.12, 0.35, 0.62, 0.25, 0.48])
        taus = np.array([0.3, 0.5, 0.7])
        self.assertAlmostEqual(pt_metrics.biometric_fmr(torch.tensor(non_mated), 0.4), np_metrics.biometric_fmr(non_mated, 0.4), places=14)
        self.assertAlmostEqual(pt_metrics.biometric_fnmr(torch.tensor(mated), 0.6), np_metrics.biometric_fnmr(mated, 0.6), places=14)
        fmrs_pt, fnmrs_pt = pt_metrics.biometric_eval_curve(torch.tensor(mated), torch.tensor(non_mated), torch.tensor(taus))
        fmrs_np, fnmrs_np = np_metrics.biometric_eval_curve(mated, non_mated, taus)
        np.testing.assert_allclose(_to_np(fmrs_pt), fmrs_np, atol=1e-14)
        np.testing.assert_allclose(_to_np(fnmrs_pt), fnmrs_np, atol=1e-14)
        self.assertAlmostEqual(pt_metrics.transaction_far(1e-13, 10), np_metrics.transaction_far(1e-13, 10), places=20)
        self.assertAlmostEqual(pt_metrics.two_afc_accuracy([1, 0, 1, 1, 0]), np_metrics.two_afc_accuracy([1, 0, 1, 1, 0]), places=14)
        self.assertEqual(pt_metrics.two_afc_two_sided_pvalue(4, 4), 0.125)
        self.assertAlmostEqual(pt_metrics.two_afc_two_sided_pvalue(800, 1500), np_metrics.two_afc_two_sided_pvalue(800, 1500), places=14)

    def test_metrics_autograd_and_singularities(self) -> None:
        im1 = torch.rand((1, 2, 12, 12), dtype=torch.float64, requires_grad=True)
        im2 = torch.rand((1, 2, 12, 12), dtype=torch.float64)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: pt_metrics.ssim(x, im2, win_size=5),
                (im1,),
                eps=1e-6,
                atol=1e-4,
            )
        )
        im1_ms = torch.rand((1, 1, 16, 16), dtype=torch.float64, requires_grad=True)
        im2_ms = (im1_ms.detach() + 0.05 * torch.randn_like(im1_ms)).clamp(0.0, 1.0)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: pt_metrics.ms_ssim(x, im2_ms, weights=(0.3, 0.7), win_size=5),
                (im1_ms,),
                eps=1e-6,
                atol=1e-4,
            )
        )

        # Clamped MS-SSIM backward must stay finite (no NaN from 0 ** weight)
        im_base = torch.rand((1, 1, 24, 24), dtype=torch.float64, requires_grad=True)
        im_inv = (1.0 - im_base.detach()).clone()
        ms_clamped = pt_metrics.ms_ssim(im_base, im_inv, weights=(0.3, 0.7), win_size=5, clamp_negative=True)
        (gradient,) = torch.autograd.grad(ms_clamped, im_base)
        self.assertTrue(torch.all(torch.isfinite(gradient)).item())

        # DISTS gradcheck
        f_ref0 = torch.randn((1, 2, 6, 6), dtype=torch.float64, requires_grad=True)
        f_ref1 = torch.randn((1, 2, 4, 4), dtype=torch.float64, requires_grad=True)
        f_dst0 = torch.randn((1, 2, 6, 6), dtype=torch.float64)
        f_dst1 = torch.randn((1, 2, 4, 4), dtype=torch.float64)
        alpha_g = [torch.full((2,), 0.125, dtype=torch.float64), torch.full((2,), 0.125, dtype=torch.float64)]
        beta_g = [torch.full((2,), 0.125, dtype=torch.float64), torch.full((2,), 0.125, dtype=torch.float64)]
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda r0, r1: pt_metrics.dists_from_features([r0, r1], [f_dst0, f_dst1], alpha_g, beta_g),
                (f_ref0, f_ref1),
                eps=1e-6,
                atol=1e-4,
            )
        )

        # Cosine similarity gradcheck + zero-norm eps > 0 backward safety
        vx = torch.tensor([1.5, -2.0, 0.7, 3.1], dtype=torch.float64, requires_grad=True)
        vy = torch.tensor([-0.5, 1.2, 2.3, 0.4], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda a: pt_metrics.cosine_similarity(a, vy), (vx,), eps=1e-6, atol=1e-4))
        s = pt_metrics.cosine_similarity(vx, vy)
        (gradient,) = torch.autograd.grad(s, vx)
        np.testing.assert_allclose(_to_np(gradient), _to_np(pt_metrics.cosine_similarity_grad(vx.detach(), vy)), atol=1e-13)
        self.assertAlmostEqual(float(torch.dot(vx.detach(), gradient).item()), 0.0, places=13)

        vz = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        (gradient,) = torch.autograd.grad(pt_metrics.cosine_similarity(vz, vy, eps=1e-8), vz)
        self.assertTrue(torch.all(torch.isfinite(gradient)).item())

        with self.assertRaises(ValueError):
            pt_metrics.cosine_similarity([0.0, 0.0], [1.0, 0.0], eps=0.0)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchTier1Exports(unittest.TestCase):
    def test_package_exports_match_tier1_symbols(self) -> None:
        expected_neural = {
            "bounded_tanh",
            "bounded_tanh_grad",
            "bounded_tanh_hess",
            "bounded_tanh_lipschitz_bounds",
            "tucker_reconstruct",
            "tucker_parameter_counts",
            "TuckerFNO2dLayer",
            "film_modulate",
            "adain",
            "TOPIQScaleParams",
            "TOPIQParams",
            "init_topiq_params",
            "topiq_cross_scale_fusion",
            "TOPIQ",
        }
        expected_opt = {
            "SinkhornResult",
            "SinkhornOTFunction",
            "sinkhorn_ot",
            "sinkhorn_envelope_grad",
            "ddpm_schedule",
            "ddpm_forward_marginal",
            "ddpm_snr",
            "tweedie_denoise_score",
            "tweedie_denoise_noise",
            "relativistic_average_hinge_loss",
            "relativistic_average_hinge_grads",
            "lazy_r1_penalty",
            "one_step_fomaml",
            "CAGradResult",
            "cagrad_direction",
            "GARIPOAdam",
            "ema_update",
            "ema_unrolled",
            "moving_anchor_blend",
            "diagonal_gaussian_entropy",
            "diagonal_gaussian_entropy_grad",
        }
        expected = expected_neural | expected_opt
        self.assertTrue(expected.issubset(set(cloak_torch.__all__)))
        for sym in expected:
            self.assertTrue(hasattr(cloak_torch, sym), f"Missing Tier 1 export: {sym}")


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchNeuralOpsParity(unittest.TestCase):
    def test_bounded_tanh_parity_gradcheck_and_errors(self) -> None:
        zs = np.linspace(-10.0, 10.0, 51)
        r, s = 1.25, 4.0
        np.testing.assert_allclose(_to_np(pt_neural.bounded_tanh(zs, r=r, s=s)), np_neural.bounded_tanh(zs, r=r, s=s), atol=1e-14)
        np.testing.assert_allclose(_to_np(pt_neural.bounded_tanh_grad(zs, r=r, s=s)), np_neural.bounded_tanh_grad(zs, r=r, s=s), atol=1e-14)
        np.testing.assert_allclose(_to_np(pt_neural.bounded_tanh_hess(zs, r=r, s=s)), np_neural.bounded_tanh_hess(zs, r=r, s=s), atol=1e-14)
        self.assertEqual(pt_neural.bounded_tanh_lipschitz_bounds(s), np_neural.bounded_tanh_lipschitz_bounds(s))

        z32 = torch.tensor(zs, dtype=torch.float32)
        self.assertEqual(pt_neural.bounded_tanh(z32, r=r, s=s).dtype, torch.float32)

        zt = torch.tensor([-1.5, 0.2, 2.7], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: pt_neural.bounded_tanh(x, r=r, s=s), (zt,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda x: pt_neural.bounded_tanh_grad(x, r=r, s=s), (zt,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda x: pt_neural.bounded_tanh_hess(x, r=r, s=s), (zt,), eps=1e-6, atol=1e-4))

        with self.assertRaises(ValueError):
            pt_neural.bounded_tanh(zt, s=0.0)
        with self.assertRaises(ValueError):
            pt_neural.bounded_tanh_lipschitz_bounds(-1.0)

    def test_tucker_reconstruct_and_counts_parity(self) -> None:
        self.assertEqual(
            pt_neural.tucker_parameter_counts((96, 96, 32, 32), (16, 16, 16, 16)),
            np_neural.tucker_parameter_counts((96, 96, 32, 32), (16, 16, 16, 16)),
        )
        rng = np.random.default_rng(121)
        core = rng.normal(size=(3, 2, 4, 3)) + 1j * rng.normal(size=(3, 2, 4, 3))
        u1 = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
        u2 = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
        u3 = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
        u4 = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
        rec_np = np_neural.tucker_reconstruct(core, u1, u2, u3, u4)
        rec_pt = pt_neural.tucker_reconstruct(core, u1, u2, u3, u4)
        self.assertEqual(rec_pt.dtype, torch.complex128)
        np.testing.assert_allclose(_to_np(rec_pt), rec_np, atol=1e-13)

        # complex64 + float32 preserves complex64 (both numpy-only and mixed tensor+numpy)
        rec_c64 = pt_neural.tucker_reconstruct(
            core.astype(np.complex64),
            u1.real.astype(np.float32),
            u2.real.astype(np.float32),
            u3.real.astype(np.float32),
            u4.real.astype(np.float32),
        )
        self.assertEqual(rec_c64.dtype, torch.complex64)
        rec_c64_mix = pt_neural.tucker_reconstruct(
            core.astype(np.complex64),
            torch.tensor(u1.real, dtype=torch.float32),
            torch.tensor(u2.real, dtype=torch.float32),
            torch.tensor(u3.real, dtype=torch.float32),
            torch.tensor(u4.real, dtype=torch.float32),
        )
        self.assertEqual(rec_c64_mix.dtype, torch.complex64)
        np.testing.assert_allclose(_to_np(rec_c64_mix), _to_np(rec_c64), atol=1e-6)

        # complex128 gradcheck
        gc = torch.tensor(core, dtype=torch.complex128, requires_grad=True)
        gu1 = torch.tensor(u1, dtype=torch.complex128, requires_grad=True)
        gu2 = torch.tensor(u2, dtype=torch.complex128, requires_grad=True)
        gu3 = torch.tensor(u3, dtype=torch.complex128, requires_grad=True)
        gu4 = torch.tensor(u4, dtype=torch.complex128, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                pt_neural.tucker_reconstruct,
                (gc, gu1, gu2, gu3, gu4),
                eps=1e-6,
                atol=1e-4,
            )
        )

        with self.assertRaises(ValueError):
            pt_neural.tucker_reconstruct(torch.zeros((2, 2, 2), dtype=torch.complex128), u1, u2, u3, u4)
        with self.assertRaises(ValueError):
            pt_neural.tucker_reconstruct(gc, torch.zeros((4, 99), dtype=torch.complex128), gu2, gu3, gu4)

    def test_tucker_fno2d_parity_hermitian_amp_gradcheck(self) -> None:
        rng_np = np.random.default_rng(210)
        rng_pt = np.random.default_rng(210)
        np_layer = np_neural.TuckerFNO2dLayer(
            in_channels=3,
            out_channels=4,
            modes_h=4,
            modes_w=5,
            ranks=(2, 2, 2, 2),
            activation=lambda x: x,
            rng=rng_np,
        )
        pt_layer = pt_neural.TuckerFNO2dLayer(
            in_channels=3,
            out_channels=4,
            modes_h=4,
            modes_w=5,
            ranks=(2, 2, 2, 2),
            activation=lambda x: x,
            rng=rng_pt,
            dtype=torch.float64,
        )

        for grid_hw in ((16, 16), (15, 15)):
            u_np = rng_np.normal(size=(2, 3, *grid_hw))
            u_pt = torch.tensor(u_np, dtype=torch.float64)
            y_hat_np = np_layer.spectral_forward(u_np)
            y_hat_pt = pt_layer.spectral_forward(u_pt)
            np.testing.assert_allclose(_to_np(y_hat_pt), y_hat_np, atol=1e-12)
            # Hermitian round-trip
            round_trip = torch.fft.rfft2(torch.fft.irfft2(y_hat_pt, s=grid_hw, dim=(-2, -1)), dim=(-2, -1))
            np.testing.assert_allclose(_to_np(round_trip), _to_np(y_hat_pt), atol=1e-12)

            y_np = np_layer.forward(u_np)
            y_pt = pt_layer.forward(u_pt)
            np.testing.assert_allclose(_to_np(y_pt), y_np, atol=1e-12)

            # Dense Tucker reconstruction baseline check
            r_pos = pt_neural.tucker_reconstruct(
                pt_layer.core_pos, pt_layer.u1_pos, pt_layer.u2_pos, pt_layer.u3_pos, pt_layer.u4_pos
            )
            r_neg = pt_neural.tucker_reconstruct(
                pt_layer.core_neg, pt_layer.u1_neg, pt_layer.u2_neg, pt_layer.u3_neg, pt_layer.u4_neg
            )
            self.assertEqual(r_pos.dtype, torch.complex128)
            self.assertEqual(r_neg.dtype, torch.complex128)

        # Adaptive mode clamping & degenerate (1, 1) grid
        layer_clamp = pt_neural.TuckerFNO2dLayer(4, 3, modes_h=8, modes_w=8, ranks=(2, 2, 2, 2), dtype=torch.float32)
        y_clamp = layer_clamp(torch.randn((2, 4, 6, 7), dtype=torch.float32))
        self.assertEqual(y_clamp.shape, (2, 3, 6, 7))
        self.assertEqual(y_clamp.dtype, torch.float32)
        y_tiny = layer_clamp(torch.randn((2, 4, 1, 1), dtype=torch.float32))
        self.assertEqual(y_tiny.shape, (2, 3, 1, 1))
        self.assertTrue(torch.all(torch.isfinite(y_tiny)).item())

        # AMP bfloat16 island & float16 GradScaler & .double()/.to(bfloat16)
        layer_amp = pt_neural.TuckerFNO2dLayer(2, 2, modes_h=3, modes_w=3, ranks=(2, 2, 2, 2), dtype=torch.float32)
        x_bf16 = torch.randn((1, 2, 8, 8), dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            spec_bf = layer_amp.spectral_forward(x_bf16)
            out_bf = layer_amp(x_bf16)
        self.assertEqual(spec_bf.dtype, torch.complex64)
        self.assertEqual(out_bf.dtype, torch.float32)
        out_bf.sum().backward()
        self.assertIsNotNone(x_bf16.grad)
        self.assertTrue(torch.all(torch.isfinite(x_bf16.grad)).item())

        # float16 + GradScaler step succeeds
        layer_fp16 = pt_neural.TuckerFNO2dLayer(2, 2, modes_h=3, modes_w=3, ranks=(2, 2, 2, 2), dtype=torch.float32)
        opt = torch.optim.AdamW(layer_fp16.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=True)
        x_f16 = torch.randn((1, 2, 8, 8), dtype=torch.float16)
        opt.zero_grad()
        loss_f16 = layer_fp16(x_f16).pow(2).mean()
        scaler.scale(loss_f16).backward()
        scaler.step(opt)
        scaler.update()

        # .double() and .to(bfloat16) preserve complex weights cleanly
        layer_amp.double()
        self.assertEqual(layer_amp.core_pos.dtype, torch.complex128)
        layer_amp.to(torch.bfloat16)
        self.assertEqual(layer_amp.core_pos.dtype, torch.complex64)
        self.assertTrue(torch.all(torch.isfinite(layer_amp.core_pos.real)).item())

        # Gradcheck on both input u and all module parameters on even (6,6) and odd (7,5) grids
        for hw in ((6, 6), (7, 5)):
            gc_layer = pt_neural.TuckerFNO2dLayer(
                in_channels=2,
                out_channels=2,
                modes_h=2,
                modes_w=2,
                ranks=(2, 2, 2, 2),
                activation=lambda x: x,
                dtype=torch.float64,
            )
            u_gc = torch.randn((1, 2, *hw), dtype=torch.float64, requires_grad=True)
            params_gc = list(gc_layer.parameters())
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda inp, *_p, layer=gc_layer: layer(inp),
                    (u_gc, *params_gc),
                    eps=1e-6,
                    atol=1e-4,
                )
            )

    def test_film_and_adain_parity_autograd_and_errors(self) -> None:
        rng = np.random.default_rng(380)
        u = rng.normal(size=(2, 4, 6, 6))
        a = rng.normal(size=(2, 4))
        b = rng.normal(size=(2, 4))
        np.testing.assert_allclose(_to_np(pt_neural.film_modulate(u, a, b)), np_neural.film_modulate(u, a, b), atol=1e-14)
        ut = torch.tensor(u, dtype=torch.float64, requires_grad=True)
        at = torch.tensor(a, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(b, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(pt_neural.film_modulate, (ut, at, bt), eps=1e-6, atol=1e-4))

        # AdaIN parity (unregularized, eps > 0, weighted)
        x = rng.normal(loc=1.5, scale=2.0, size=(3, 8, 8))
        y = rng.normal(loc=-1.0, scale=0.8, size=(3, 6, 6))
        np.testing.assert_allclose(_to_np(pt_neural.adain(x, y, eps=0.0)), np_neural.adain(x, y, eps=0.0), atol=1e-13)
        np.testing.assert_allclose(_to_np(pt_neural.adain(x, y, eps=0.25)), np_neural.adain(x, y, eps=0.25), atol=1e-13)
        w = rng.uniform(0.1, 2.0, size=(6, 6))
        np.testing.assert_allclose(
            _to_np(pt_neural.adain(x[:, :6, :6], y, eps=0.1, weights=w)),
            np_neural.adain(x[:, :6, :6], y, eps=0.1, weights=w),
            atol=1e-13,
        )

        # Gradcheck unweighted & weighted
        xt = torch.tensor(x[:2, :4, :4], dtype=torch.float64, requires_grad=True)
        yt = torch.tensor(y[:2, :4, :4], dtype=torch.float64, requires_grad=True)
        wt = torch.tensor(w[:4, :4], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda a0, b0: pt_neural.adain(a0, b0, eps=1e-3), (xt, yt), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda a0, b0: pt_neural.adain(a0, b0, eps=1e-3, weights=wt), (xt, yt), eps=1e-6, atol=1e-4))

        # Constant y singularity backward (var_y == 0) must stay finite (no NaN)
        y_const = torch.full((2, 4, 4), 3.0, dtype=torch.float64, requires_grad=True)
        out_cy = pt_neural.adain(xt, y_const, eps=1e-4)
        (g_y,) = torch.autograd.grad(out_cy.sum(), y_const)
        self.assertTrue(torch.all(torch.isfinite(g_y)).item())

        # Constant x with eps > 0 finite
        x_const = torch.full((2, 4, 4), 2.0, dtype=torch.float64, requires_grad=True)
        out_cx = pt_neural.adain(x_const, yt, eps=1e-4)
        (g_x,) = torch.autograd.grad(out_cx.sum(), x_const)
        self.assertTrue(torch.all(torch.isfinite(g_x)).item())

        # Non-ascending spatial_axes=(-1, -2) must permute weights to match (-2, -1) with transposed weights
        x_ns = torch.tensor(rng.normal(size=(2, 3, 4, 6)), dtype=torch.float64)
        y_ns = torch.tensor(rng.normal(size=(2, 3, 4, 6)), dtype=torch.float64)
        w_ns = torch.tensor(rng.uniform(0.1, 2.0, size=(6, 4)), dtype=torch.float64)
        out_ns = pt_neural.adain(x_ns, y_ns, eps=1e-3, weights=w_ns, spatial_axes=(-1, -2))
        out_asc = pt_neural.adain(x_ns, y_ns, eps=1e-3, weights=w_ns.transpose(0, 1), spatial_axes=(-2, -1))
        np.testing.assert_allclose(_to_np(out_ns), _to_np(out_asc), atol=1e-13, rtol=1e-13)
        out_ns_3d = pt_neural.adain(x_ns, y_ns[0], eps=1e-3, weights=w_ns, spatial_axes=(-1, -2))
        out_asc_3d = pt_neural.adain(x_ns, y_ns[0], eps=1e-3, weights=w_ns.transpose(0, 1), spatial_axes=(-2, -1))
        np.testing.assert_allclose(_to_np(out_ns_3d), _to_np(out_asc_3d), atol=1e-13, rtol=1e-13)

        # ValueErrors
        with self.assertRaises(ValueError):
            pt_neural.adain(x_const.detach(), yt.detach(), eps=0.0)
        with self.assertRaises(ValueError):
            pt_neural.adain(xt.detach(), yt.detach(), weights=-torch.ones((4, 4)))
        with self.assertRaises(ValueError):
            pt_neural.adain(xt.detach(), yt.detach(), weights=torch.zeros((4, 4)))
        with self.assertRaises(ValueError):
            pt_neural.adain(xt.detach(), yt.detach(), spatial_axes=())

    def test_topiq_parity_batched_module_and_gradcheck(self) -> None:
        p_np = np_neural.init_topiq_params(
            scale_channels=(4, 8, 12),
            token_grid=(3, 3),
            d_model=10,
            d_k=6,
            d_hidden=8,
            rng=np.random.default_rng(41),
        )
        p_pt = pt_neural.init_topiq_params(
            scale_channels=(4, 8, 12),
            token_grid=(3, 3),
            d_model=10,
            d_k=6,
            d_hidden=8,
            rng=np.random.default_rng(41),
            dtype=torch.float64,
        )
        rng = np.random.default_rng(410)
        ref_np = [rng.normal(size=(4, 12, 12)), rng.normal(size=(8, 6, 6)), rng.normal(size=(12, 3, 3))]
        dst_np = [f + 0.2 * rng.normal(size=f.shape) for f in ref_np]
        s_np = np_neural.topiq_cross_scale_fusion(ref_np, dst_np, p_np)
        ref_t = [torch.tensor(f, dtype=torch.float64) for f in ref_np]
        dst_t = [torch.tensor(f, dtype=torch.float64) for f in dst_np]
        s_pt = pt_neural.topiq_cross_scale_fusion(ref_t, dst_t, p_pt)
        self.assertEqual(s_pt.ndim, 0)
        self.assertAlmostEqual(float(s_pt.item()), s_np, places=12)

        # 4D batched parity & TOPIQ nn.Module wrapper
        ref_b = [torch.stack([r, 0.5 * r], dim=0) for r in ref_t]
        dst_b = [torch.stack([d, r], dim=0) for r, d in zip(ref_t, dst_t, strict=True)]
        s_b = pt_neural.topiq_cross_scale_fusion(ref_b, dst_b, p_pt)
        self.assertEqual(s_b.shape, (2,))
        self.assertAlmostEqual(float(s_b[0].item()), s_np, places=12)
        self.assertAlmostEqual(
            float(s_b[1].item()),
            np_neural.topiq_cross_scale_fusion([0.5 * x for x in ref_np], ref_np, p_np),
            places=12,
        )

        topiq_mod = pt_neural.TOPIQ.from_params(p_pt)
        self.assertAlmostEqual(float(topiq_mod(ref_t, dst_t).item()), s_np, places=12)

        # Gradcheck on features and TOPIQ parameters
        p_small = pt_neural.init_topiq_params((2, 3), (2, 2), d_model=4, d_k=2, d_hidden=4, dtype=torch.float64)
        mod_small = pt_neural.TOPIQ.from_params(p_small)
        r0 = torch.randn((2, 4, 4), dtype=torch.float64, requires_grad=True)
        r1 = torch.randn((3, 2, 2), dtype=torch.float64, requires_grad=True)
        d0 = torch.randn((2, 4, 4), dtype=torch.float64, requires_grad=True)
        d1 = torch.randn((3, 2, 2), dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda a0, a1, b0, b1, *_p: mod_small([a0, a1], [b0, b1]),
                (r0, r1, d0, d1, *list(mod_small.parameters())),
                eps=1e-6,
                atol=1e-4,
            )
        )
        with self.assertRaises(ValueError):
            pt_neural.topiq_cross_scale_fusion([], [], p_small)

    def test_mixed_numpy_torch_dtype_promotion(self) -> None:
        rng = np.random.default_rng(701)

        # tucker_reconstruct: NumPy float32/float64/complex64 + Torch bfloat16/float16
        core_np32 = rng.normal(size=(2, 2, 2, 2)).astype(np.float32)
        u1_bf = torch.tensor(rng.normal(size=(3, 2)), dtype=torch.bfloat16)
        u2_bf = torch.tensor(rng.normal(size=(3, 2)), dtype=torch.bfloat16)
        u3_bf = torch.tensor(rng.normal(size=(3, 2)), dtype=torch.bfloat16)
        u4_bf = torch.tensor(rng.normal(size=(3, 2)), dtype=torch.bfloat16)
        rec32 = pt_neural.tucker_reconstruct(core_np32, u1_bf, u2_bf, u3_bf, u4_bf)
        self.assertEqual(rec32.dtype, torch.float32)
        ref32 = np_neural.tucker_reconstruct(
            core_np32.astype(np.float64),
            u1_bf.double().numpy(),
            u2_bf.double().numpy(),
            u3_bf.double().numpy(),
            u4_bf.double().numpy(),
        )
        np.testing.assert_allclose(_to_np(rec32), ref32, atol=1e-5, rtol=1e-5)

        core_np64 = rng.normal(size=(2, 2, 2, 2)).astype(np.float64)
        u1_f16 = u1_bf.to(torch.float16)
        rec64 = pt_neural.tucker_reconstruct(
            core_np64, u1_f16, u2_bf.to(torch.float16), u3_bf.to(torch.float16), u4_bf.to(torch.float16)
        )
        self.assertEqual(rec64.dtype, torch.float64)
        ref64 = np_neural.tucker_reconstruct(
            core_np64,
            u1_f16.double().numpy(),
            u2_bf.to(torch.float16).double().numpy(),
            u3_bf.to(torch.float16).double().numpy(),
            u4_bf.to(torch.float16).double().numpy(),
        )
        np.testing.assert_allclose(_to_np(rec64), ref64, atol=1e-12, rtol=1e-12)

        core_c64 = (rng.normal(size=(2, 2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2, 2))).astype(np.complex64)
        rec_c64 = pt_neural.tucker_reconstruct(core_c64, u1_bf, u2_bf, u3_bf, u4_bf)
        self.assertEqual(rec_c64.dtype, torch.complex64)

        # film_modulate: NumPy float32/float64 + Torch bfloat16/float16 and untyped Python literals
        u_np32 = rng.normal(size=(2, 3, 4, 4)).astype(np.float32)
        u_np64 = rng.normal(size=(2, 3, 4, 4)).astype(np.float64)
        a_bf = torch.tensor(rng.normal(size=(2, 3)), dtype=torch.bfloat16)
        b_bf = torch.tensor(rng.normal(size=(2, 3)), dtype=torch.bfloat16)
        a_f16 = a_bf.to(torch.float16)
        b_f16 = b_bf.to(torch.float16)

        fm32 = pt_neural.film_modulate(u_np32, a_bf, b_bf)
        self.assertEqual(fm32.dtype, torch.float32)
        np.testing.assert_allclose(
            _to_np(fm32),
            np_neural.film_modulate(u_np32.astype(np.float64), a_bf.double().numpy(), b_bf.double().numpy()),
            atol=1e-5,
            rtol=1e-5,
        )

        fm64 = pt_neural.film_modulate(u_np64, a_f16, b_f16)
        self.assertEqual(fm64.dtype, torch.float64)
        np.testing.assert_allclose(
            _to_np(fm64),
            np_neural.film_modulate(u_np64, a_f16.double().numpy(), b_f16.double().numpy()),
            atol=1e-13,
            rtol=1e-13,
        )

        fm_rev = pt_neural.film_modulate(torch.tensor(u_np32, dtype=torch.bfloat16), rng.normal(size=(2, 3)).astype(np.float32), [[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]])
        self.assertEqual(fm_rev.dtype, torch.float32)
        fm_lit = pt_neural.film_modulate(torch.tensor(u_np32, dtype=torch.bfloat16), [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertEqual(fm_lit.dtype, torch.bfloat16)

        # adain: NumPy float32/float64 + Torch bfloat16/float16 and weights promotion
        x_np32 = rng.normal(loc=1.2, scale=1.5, size=(3, 6, 6)).astype(np.float32)
        x_np64 = rng.normal(loc=1.2, scale=1.5, size=(3, 6, 6)).astype(np.float64)
        y_bf = torch.tensor(rng.normal(loc=-0.5, scale=0.9, size=(3, 6, 6)), dtype=torch.bfloat16)
        y_f16 = y_bf.to(torch.float16)

        ad32 = pt_neural.adain(x_np32, y_bf, eps=1e-3)
        self.assertEqual(ad32.dtype, torch.float32)
        np.testing.assert_allclose(
            _to_np(ad32),
            np_neural.adain(x_np32.astype(np.float64), y_bf.double().numpy(), eps=1e-3),
            atol=1e-5,
            rtol=1e-5,
        )

        ad64 = pt_neural.adain(x_np64, y_f16, eps=1e-3)
        self.assertEqual(ad64.dtype, torch.float64)
        np.testing.assert_allclose(
            _to_np(ad64),
            np_neural.adain(x_np64, y_f16.double().numpy(), eps=1e-3),
            atol=1e-12,
            rtol=1e-12,
        )

        w_np64 = rng.uniform(0.2, 1.8, size=(6, 6)).astype(np.float64)
        x_bf = torch.tensor(x_np32, dtype=torch.bfloat16)
        ad_w64 = pt_neural.adain(x_bf, y_bf, eps=1e-3, weights=w_np64)
        self.assertEqual(ad_w64.dtype, torch.float64)
        np.testing.assert_allclose(
            _to_np(ad_w64),
            np_neural.adain(x_bf.double().numpy(), y_bf.double().numpy(), eps=1e-3, weights=w_np64),
            atol=1e-12,
            rtol=1e-12,
        )


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchOptimizationParity(unittest.TestCase):
    def test_sinkhorn_ot_parity_envelope_gradcheck_and_dtypes(self) -> None:
        a = np.array([0.2, 0.5, 0.3])
        b = np.array([0.4, 0.6])
        for c_np, aa, bb, eps in (
            (np.zeros((3, 2)), a, b, 0.25),
            (np.array([[0.0, 50.0], [50.0, 0.0]]), np.array([0.5, 0.5]), np.array([0.5, 0.5]), 0.05),
            (np.array([[0.1, 2.3], [1.4, 0.2]]), np.array([0.5, 0.5]), np.array([0.5, 0.5]), 0.02),
            (np.array([[0.0, 1.5], [1.2, 0.1]]), np.array([0.5, 0.5]), np.array([0.5, 0.5]), 0.001),
        ):
            r_np = np_opt.sinkhorn_ot(c_np, aa, bb, eps)
            r_pt = pt_opt.sinkhorn_ot(c_np, aa, bb, eps)
            self.assertTrue(r_pt.converged)
            self.assertAlmostEqual(float(r_pt.value.item()), r_np.value, places=12)
            self.assertAlmostEqual(r_pt.raw_cost, r_np.raw_cost, places=12)
            self.assertAlmostEqual(r_pt.entropy, r_np.entropy, places=12)
            self.assertAlmostEqual(r_pt.kl_divergence, r_np.kl_divergence, places=12)
            np.testing.assert_allclose(_to_np(r_pt.plan), r_np.plan, atol=1e-12)

        # Direct gradcheck on SinkhornOTFunction.apply AND sinkhorn_ot(...).value
        rng = np.random.default_rng(220)
        c_mat = torch.tensor(rng.uniform(0.1, 2.0, size=(3, 3)), dtype=torch.float64, requires_grad=True)
        a3_fixed = torch.tensor([0.25, 0.35, 0.40], dtype=torch.float64)
        b3_fixed = torch.tensor([0.30, 0.20, 0.50], dtype=torch.float64)
        self.assertTrue(
            torch.autograd.gradcheck(
                pt_opt.SinkhornOTFunction.apply, (c_mat, a3_fixed, b3_fixed, 0.2), eps=1e-6, atol=1e-4
            )
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda c: pt_opt.sinkhorn_ot(c, a3_fixed, b3_fixed, 0.2).value,
                (c_mat,),
                eps=1e-6,
                atol=1e-4,
            )
        )

        # Fixed marginals receive None gradients; theta chain rule matches sinkhorn_envelope_grad
        a3 = a3_fixed.clone().requires_grad_(True)
        b3 = b3_fixed.clone().requires_grad_(True)
        theta = torch.tensor([0.3, -0.4], dtype=torch.float64, requires_grad=True)
        c_param = (
            c_mat.detach()
            + theta[0] * torch.eye(3, dtype=torch.float64)
            + theta[1] * torch.ones((3, 3), dtype=torch.float64)
        )
        v, p, g_theta_np = np_opt.sinkhorn_envelope_grad(
            c_param.detach().numpy(),
            a3_fixed.numpy(),
            b3_fixed.numpy(),
            0.2,
            dc_dtheta=np.stack([np.eye(3), np.ones((3, 3))], axis=-1),
        )
        res_p = pt_opt.sinkhorn_ot(c_param, a3, b3, 0.2)
        g_th, g_a, g_b = torch.autograd.grad(res_p.value, (theta, a3, b3), allow_unused=True)
        self.assertIsNone(g_a)
        self.assertIsNone(g_b)
        assert g_th is not None and g_theta_np is not None
        _, _, g_th_pt = pt_opt.sinkhorn_envelope_grad(
            c_param.detach(), a3_fixed, b3_fixed, 0.2, dc_dtheta=np.stack([np.eye(3), np.ones((3, 3))], axis=-1)
        )
        assert g_th_pt is not None
        np.testing.assert_allclose(_to_np(g_th), g_theta_np, atol=1e-12)
        np.testing.assert_allclose(_to_np(g_th_pt), g_theta_np, atol=1e-12)
        self.assertIsNotNone(v)
        self.assertIsNotNone(p)

        # float32 and bfloat16 dtype preservation with converged=True
        for dt in (torch.float32, torch.bfloat16):
            c_dt = c_mat.detach().to(dtype=dt).requires_grad_(True)
            a_dt = torch.full((3,), 1.0 / 3.0, dtype=dt)
            b_dt = torch.full((3,), 1.0 / 3.0, dtype=dt)
            r_dt = pt_opt.sinkhorn_ot(c_dt, a_dt, b_dt, 0.05)
            self.assertEqual(r_dt.value.dtype, dt)
            self.assertEqual(r_dt.plan.dtype, dt)
            self.assertTrue(r_dt.converged)
            r_dt.value.backward()
            self.assertIsNotNone(c_dt.grad)
            self.assertEqual(c_dt.grad.dtype, dt)

        with self.assertRaises(ValueError):
            pt_opt.sinkhorn_ot(c_mat.detach(), [0.5, 0.6], b3.detach(), 0.1)
        with self.assertRaises(ValueError):
            pt_opt.sinkhorn_ot(c_mat.detach(), a3.detach(), b3.detach(), 0.0)

    def test_sinkhorn_ot_float32_bfloat16_marginals_mixed_dtypes_and_cdist_gradcheck(self) -> None:
        # Rectangular (196, 100) float32 uniform marginals
        torch.manual_seed(11)
        a_rect = torch.full((196,), 1.0 / 196.0, dtype=torch.float32)
        b_rect = torch.full((100,), 1.0 / 100.0, dtype=torch.float32)
        r_rect = pt_opt.sinkhorn_ot(torch.rand((196, 100), dtype=torch.float32), a_rect, b_rect, 0.05)
        self.assertTrue(r_rect.converged)
        self.assertLess(r_rect.iterations, 200)

        # 20 trials of N=196 float32 F.softmax marginals
        torch.manual_seed(42)
        for _ in range(20):
            a_sm = torch.softmax(torch.randn(196, dtype=torch.float32), dim=0)
            b_sm = torch.softmax(torch.randn(196, dtype=torch.float32), dim=0)
            r_sm = pt_opt.sinkhorn_ot(torch.rand((196, 196), dtype=torch.float32), a_sm, b_sm, 0.05)
            self.assertTrue(r_sm.converged)
            self.assertLess(r_sm.iterations, 200)

        # Asymmetric (4, 6) in float32 and bfloat16
        for dt in (torch.float32, torch.bfloat16):
            torch.manual_seed(7)
            c46 = torch.rand((4, 6), dtype=dt) * 10.0
            a4 = torch.full((4,), 0.25, dtype=dt)
            b6 = torch.full((6,), 1.0 / 6.0, dtype=dt)
            r46 = pt_opt.sinkhorn_ot(c46, a4, b6, 0.05)
            self.assertEqual(r46.value.dtype, dt)
            self.assertTrue(r46.converged)
            self.assertLess(r46.iterations, 200)

        # bfloat16 uniform vs softmax
        torch.manual_seed(19)
        r_bf = pt_opt.sinkhorn_ot(
            torch.rand((16, 16), dtype=torch.bfloat16),
            torch.full((16,), 1.0 / 16.0, dtype=torch.bfloat16),
            torch.softmax(torch.randn(16, dtype=torch.bfloat16), dim=0),
            0.05,
        )
        self.assertEqual(r_bf.value.dtype, torch.bfloat16)
        self.assertTrue(r_bf.converged)
        self.assertLess(r_bf.iterations, 200)

        # Mixed (float64, float32, bfloat16) inputs directly to SinkhornOTFunction.apply
        c_f64 = torch.rand((3, 3), dtype=torch.float64, requires_grad=True)
        a_f32 = torch.full((3,), 1.0 / 3.0, dtype=torch.float32)
        b_bf16 = torch.full((3,), 1.0 / 3.0, dtype=torch.bfloat16)
        val_mix, plan_mix = pt_opt.SinkhornOTFunction.apply(c_f64, a_f32, b_bf16, 0.1)
        self.assertEqual(val_mix.dtype, torch.float64)
        self.assertEqual(plan_mix.dtype, torch.float64)
        val_mix.backward()
        assert c_f64.grad is not None
        self.assertTrue(torch.all(torch.isfinite(c_f64.grad)).item())

        # Nonlinear cdist^2 gradcheck at eps=0.05 and eps=0.2
        a3 = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
        b5 = torch.full((5,), 1.0 / 5.0, dtype=torch.float64)
        for eps_cd in (0.05, 0.2):
            torch.manual_seed(7)
            x_cd = torch.randn((3, 4), dtype=torch.float64, requires_grad=True)
            y_cd = torch.randn((5, 4), dtype=torch.float64, requires_grad=True)
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda xx, yy, e=eps_cd: pt_opt.sinkhorn_ot(
                        torch.cdist(xx, yy, p=2.0).pow(2), a3, b5, e
                    ).value,
                    (x_cd, y_cd),
                    eps=1e-6,
                    atol=1e-4,
                )
            )

    def test_sinkhorn_ot_mixed_dtype_marginals_regression(self) -> None:
        saw_f32_drift_over_f64_tol = False
        saw_bf16_drift_over_f32_tol = False

        for seed in (0, 2, 4, 8, 9):
            torch.manual_seed(seed)
            b_f32 = F.softmax(torch.randn(10, dtype=torch.float32), dim=0)
            c_f64 = (torch.rand((5, 10), dtype=torch.float64) * 5.0).requires_grad_(True)
            c_f32 = c_f64.detach().to(torch.float32).requires_grad_(True)
            a_f64 = F.softmax(torch.randn(5, dtype=torch.float64), dim=0)
            a_f32 = F.softmax(torch.randn(5, dtype=torch.float32), dim=0)
            b_bf16 = F.softmax(torch.randn(10, dtype=torch.float32), dim=0).to(torch.bfloat16)

            if abs(float(b_f32.double().sum().item()) - 1.0) > 1e-7:
                saw_f32_drift_over_f64_tol = True
            if abs(float(b_bf16.double().sum().item()) - 1.0) > 5e-5:
                saw_bf16_drift_over_f32_tol = True

            # (c_f64, a_f32, b_bf16) -> promoted dtype float64
            r1 = pt_opt.sinkhorn_ot(c_f64, a_f32, b_bf16, eps=0.1)
            self.assertIs(r1.converged, True)
            self.assertEqual(r1.plan.dtype, torch.float64)
            self.assertEqual(r1.value.dtype, torch.float64)
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda c, aa=a_f32, bb=b_bf16: pt_opt.sinkhorn_ot(c, aa, bb, eps=0.1).value,
                    (c_f64,),
                    eps=1e-6,
                    atol=1e-4,
                )
            )

            # (c_f32, a_f32, b_bf16) -> promoted dtype float32 + finite-difference gradient check
            r2 = pt_opt.sinkhorn_ot(c_f32, a_f32, b_bf16, eps=0.1)
            self.assertIs(r2.converged, True)
            self.assertEqual(r2.plan.dtype, torch.float32)
            self.assertEqual(r2.value.dtype, torch.float32)
            (g_f32,) = torch.autograd.grad(r2.value, c_f32)
            self.assertEqual(g_f32.dtype, torch.float32)
            fd_eps = 1e-3
            for row, col in ((0, 0), (2, 5), (4, 9)):
                delta = torch.zeros_like(c_f32)
                delta[row, col] = fd_eps
                v_plus = pt_opt.sinkhorn_ot(c_f32.detach() + delta, a_f32, b_bf16, eps=0.1).value
                v_minus = pt_opt.sinkhorn_ot(c_f32.detach() - delta, a_f32, b_bf16, eps=0.1).value
                fd_val = float((v_plus - v_minus) / (2.0 * fd_eps))
                self.assertAlmostEqual(float(g_f32[row, col].item()), fd_val, delta=5e-3)

            # (c_f64, a_f64, b_f32) -> promoted dtype float64
            r3 = pt_opt.sinkhorn_ot(c_f64, a_f64, b_f32, eps=0.1)
            self.assertIs(r3.converged, True)
            self.assertEqual(r3.plan.dtype, torch.float64)
            self.assertEqual(r3.value.dtype, torch.float64)
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda c, aa=a_f64, bb=b_f32: pt_opt.sinkhorn_ot(c, aa, bb, eps=0.1).value,
                    (c_f64,),
                    eps=1e-6,
                    atol=1e-4,
                )
            )

        self.assertTrue(saw_f32_drift_over_f64_tol)
        self.assertTrue(saw_bf16_drift_over_f32_tol)

        # Verify sinkhorn_envelope_grad automatically benefits from marginal dtype preservation
        torch.manual_seed(9)
        c_eg = torch.rand((4, 10), dtype=torch.float64) * 3.0
        a_eg = F.softmax(torch.randn(4, dtype=torch.float32), dim=0)
        b_eg = F.softmax(torch.randn(10, dtype=torch.float32), dim=0).to(torch.bfloat16)
        jac = torch.randn((4, 10, 2), dtype=torch.float64)
        v_eg, p_eg, g_eg = pt_opt.sinkhorn_envelope_grad(c_eg, a_eg, b_eg, eps=0.1, dc_dtheta=jac)
        self.assertEqual(v_eg.dtype, torch.float64)
        self.assertEqual(p_eg.dtype, torch.float64)
        assert g_eg is not None
        self.assertEqual(g_eg.dtype, torch.float64)
        self.assertTrue(torch.all(torch.isfinite(g_eg)).item())

    def test_ddpm_and_tweedie_parity_and_gradcheck(self) -> None:
        betas = np.linspace(1e-4, 0.02, 10)
        al_np, ab_np = np_opt.ddpm_schedule(betas)
        al_pt, ab_pt = pt_opt.ddpm_schedule(betas)
        np.testing.assert_allclose(_to_np(al_pt), al_np, atol=1e-14)
        np.testing.assert_allclose(_to_np(ab_pt), ab_np, atol=1e-14)
        self.assertAlmostEqual(float(pt_opt.ddpm_snr(ab_pt[4]).item()), float(np_opt.ddpm_snr(ab_np[4])), places=14)

        rng = np.random.default_rng(240)
        x0 = rng.normal(size=(4, 3))
        eps = rng.normal(size=(4, 3))
        xt_np, _ = np_opt.ddpm_forward_marginal(x0, float(ab_np[5]), eps=eps)
        xt_pt, _ = pt_opt.ddpm_forward_marginal(x0, float(ab_np[5]), eps=eps)
        np.testing.assert_allclose(_to_np(xt_pt), xt_np, atol=1e-14)

        y = rng.normal(size=(4, 3))
        sc = rng.normal(size=(4, 3))
        np.testing.assert_allclose(_to_np(pt_opt.tweedie_denoise_score(y, sc, a=0.8, sigma=0.6)), np_opt.tweedie_denoise_score(y, sc, a=0.8, sigma=0.6), atol=1e-14)
        np.testing.assert_allclose(_to_np(pt_opt.tweedie_denoise_noise(y, sc, a=0.8, sigma=0.6)), np_opt.tweedie_denoise_noise(y, sc, a=0.8, sigma=0.6), atol=1e-14)

        # float32 preservation with Python float scalars
        y32 = torch.tensor(y, dtype=torch.float32)
        sc32 = torch.tensor(sc, dtype=torch.float32)
        self.assertEqual(pt_opt.ddpm_forward_marginal(y32, 0.7)[0].dtype, torch.float32)
        self.assertEqual(pt_opt.tweedie_denoise_score(y32, sc32, a=0.8, sigma=0.6).dtype, torch.float32)
        self.assertEqual(pt_opt.tweedie_denoise_noise(y32, sc32, a=0.8, sigma=0.6).dtype, torch.float32)

        # Gradcheck on all 5
        bt = torch.tensor(betas, dtype=torch.float64, requires_grad=True)
        ab_t = torch.tensor(0.65, dtype=torch.float64, requires_grad=True)
        x0_t = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
        ep_t = torch.tensor(eps, dtype=torch.float64, requires_grad=True)
        yt = torch.tensor(y, dtype=torch.float64, requires_grad=True)
        st = torch.tensor(sc, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda b: pt_opt.ddpm_schedule(b)[1], (bt,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(pt_opt.ddpm_snr, (ab_t,), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda x, ab, e: pt_opt.ddpm_forward_marginal(x, ab, eps=e)[0], (x0_t, ab_t, ep_t), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda yy, ss: pt_opt.tweedie_denoise_score(yy, ss, a=0.8, sigma=0.6), (yt, st), eps=1e-6, atol=1e-4))
        self.assertTrue(torch.autograd.gradcheck(lambda yy, ee: pt_opt.tweedie_denoise_noise(yy, ee, a=0.8, sigma=0.6), (yt, st), eps=1e-6, atol=1e-4))

        with self.assertRaises(ValueError):
            pt_opt.ddpm_schedule([0.0, 0.5])
        with self.assertRaises(ValueError):
            pt_opt.ddpm_snr(1.0)
        with self.assertRaises(ValueError):
            pt_opt.tweedie_denoise_score(yt.detach(), st.detach(), a=0.0, sigma=0.6)

    def test_rahinge_and_lazy_r1_parity_and_second_order_autograd(self) -> None:
        r_np = np.array([0.3, -0.2, 0.9, 0.1])
        f_np = np.array([-0.1, 0.4, -0.5])
        ld_np, lg_np = np_opt.relativistic_average_hinge_loss(r_np, f_np)
        r_t = torch.tensor(r_np, dtype=torch.float64, requires_grad=True)
        f_t = torch.tensor(f_np, dtype=torch.float64, requires_grad=True)
        ld_t, lg_t = pt_opt.relativistic_average_hinge_loss(r_t, f_t)
        self.assertAlmostEqual(float(ld_t.item()), ld_np, places=14)
        self.assertAlmostEqual(float(lg_t.item()), lg_np, places=14)

        gr_d, gf_d = torch.autograd.grad(ld_t, (r_t, f_t), retain_graph=True)
        gr_g, gf_g = torch.autograd.grad(lg_t, (r_t, f_t))
        ana = pt_opt.relativistic_average_hinge_grads(r_t.detach(), f_t.detach())
        np.testing.assert_allclose(_to_np(gr_d), _to_np(ana[0]), atol=1e-13)
        np.testing.assert_allclose(_to_np(gf_d), _to_np(ana[1]), atol=1e-13)
        np.testing.assert_allclose(_to_np(gr_g), _to_np(ana[2]), atol=1e-13)
        np.testing.assert_allclose(_to_np(gf_g), _to_np(ana[3]), atol=1e-13)
        self.assertTrue(torch.autograd.gradcheck(lambda r, f: pt_opt.relativistic_average_hinge_loss(r, f)[0], (r_t, f_t), eps=1e-6, atol=1e-4))

        # Hinge kink finite backward safety (1 - cap_r == 0)
        rk = torch.tensor([1.0, 1.0], dtype=torch.float64, requires_grad=True)
        fk = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
        ld_k, lg_k = pt_opt.relativistic_average_hinge_loss(rk, fk)
        (ld_k + lg_k).backward()
        assert rk.grad is not None and fk.grad is not None
        self.assertTrue(torch.all(torch.isfinite(rk.grad)).item() and torch.all(torch.isfinite(fk.grad)).item())

        # Lazy R1 with nonlinear r_psi(x) and create_graph=True
        w = torch.tensor([[0.7, -0.4, 0.3], [0.2, 0.8, -0.5]], dtype=torch.float64, requires_grad=True)
        x = torch.tensor([[1.1, -0.6, 0.4], [-0.3, 0.9, 1.2]], dtype=torch.float64, requires_grad=True)

        def _r1_lazy_loss(w_p: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
            scores = torch.tanh(x @ w_p.transpose(0, 1)).sum()
            (gx,) = torch.autograd.grad(scores, x, create_graph=True)
            return pt_opt.lazy_r1_penalty(gx, gamma=10.0, step=step, interval=16)

        r1_0, lazy_0 = _r1_lazy_loss(w, step=0)
        _r1_1, lazy_1 = _r1_lazy_loss(w, step=1)
        self.assertAlmostEqual(float(lazy_0.item()), 16.0 * float(r1_0.item()), places=13)
        self.assertEqual(float(lazy_1.item()), 0.0)
        self.assertFalse(lazy_1.requires_grad)
        self.assertTrue(torch.autograd.gradcheck(lambda ww: _r1_lazy_loss(ww, step=0)[1], (w,), eps=1e-6, atol=1e-4))

        with self.assertRaises(ValueError):
            pt_opt.lazy_r1_penalty(x.detach(), gamma=-1.0, step=0)
        with self.assertRaises(ValueError):
            pt_opt.lazy_r1_penalty(x.detach(), gamma=1.0, step=-1)

    def test_fomaml_ema_and_gaussian_entropy_parity(self) -> None:
        theta_np = np.array([2.5, -1.0])
        sg_np = [3.0 * theta_np]
        g_np, ad_np = np_opt.one_step_fomaml(theta_np, sg_np, lambda _i, th: th, alpha=0.1)
        th_t = torch.tensor(theta_np, dtype=torch.float64, requires_grad=True)
        g_pt, ad_pt = pt_opt.one_step_fomaml(th_t, [3.0 * th_t], lambda _i, th: th, alpha=0.1)
        np.testing.assert_allclose(_to_np(g_pt), g_np, atol=1e-14)
        np.testing.assert_allclose(_to_np(ad_pt[0]), ad_np[0], atol=1e-14)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda th: pt_opt.one_step_fomaml(th, [3.0 * th], lambda _i, tp: tp, alpha=0.1)[0],
                (th_t,),
                eps=1e-6,
                atol=1e-4,
            )
        )

        # Multi-tensor Sequence[Tensor] and dict[str, Tensor]
        p1 = torch.tensor([1.0, 2.0], dtype=torch.float64)
        p2 = torch.tensor([-0.5], dtype=torch.float64)
        g_seq, ad_seq = pt_opt.one_step_fomaml([p1, p2], [[p1, p2], [2.0 * p1, 0.0 * p2]], lambda _i, tp: tp, alpha=0.2)
        self.assertEqual(len(ad_seq), 2)
        np.testing.assert_allclose(_to_np(g_seq[0]), np.array([0.7, 1.4]), atol=1e-14)
        g_dict, _ = pt_opt.one_step_fomaml({"a": p1, "b": p2}, [{"a": p1, "b": p2}], lambda _i, tp: tp, alpha=0.2)
        np.testing.assert_allclose(_to_np(g_dict["a"]), np.array([0.8, 1.6]), atol=1e-14)

        # EMA & moving anchor
        rng = np.random.default_rng(301)
        m0 = rng.normal(size=5)
        stream = [rng.normal(size=5) for _ in range(6)]
        np.testing.assert_allclose(_to_np(pt_opt.ema_update(m0, stream[0], rho=0.2)), np_opt.ema_update(m0, stream[0], rho=0.2), atol=1e-14)
        np.testing.assert_allclose(_to_np(pt_opt.ema_unrolled(m0, stream, rho=0.2)), np_opt.ema_unrolled(m0, stream, rho=0.2), atol=1e-14)
        p_t = rng.normal(size=5)
        z_pt, m_pt, gap_pt = pt_opt.moving_anchor_blend(p_t, m0, lam_t=0.35, rho=0.2)
        z_np, m_np, gap_np = np_opt.moving_anchor_blend(p_t, m0, lam_t=0.35, rho=0.2)
        np.testing.assert_allclose(_to_np(z_pt), z_np, atol=1e-14)
        np.testing.assert_allclose(_to_np(m_pt), m_np, atol=1e-14)
        np.testing.assert_allclose(_to_np(gap_pt), gap_np, atol=1e-14)

        # Diagonal Gaussian entropy
        lv = torch.tensor([-1.2, 0.4, 2.1], dtype=torch.float64, requires_grad=True)
        self.assertAlmostEqual(float(pt_opt.diagonal_gaussian_entropy(lv).item()), np_opt.diagonal_gaussian_entropy(lv.detach().numpy()), places=14)
        np.testing.assert_allclose(_to_np(pt_opt.diagonal_gaussian_entropy_grad(lv)), np_opt.diagonal_gaussian_entropy_grad(lv.detach().numpy()), atol=1e-14)
        self.assertTrue(torch.autograd.gradcheck(pt_opt.diagonal_gaussian_entropy, (lv,), eps=1e-6, atol=1e-4))
        with self.assertRaises(ValueError):
            pt_opt.diagonal_gaussian_entropy([])

    def test_cagrad_parity_and_adversarial_cases(self) -> None:
        rng = np.random.default_rng(290)
        cases = [
            (np.array([[2.0, 1.0], [-1.0, 3.0], [0.5, -2.0]]), 0.0),
            (np.array([[2.0, 0.0], [-1.0, 0.0]]), 0.5),
            (np.array([[3.0, -1.0, 2.0]]), 0.5),
            (np.array([[1.0, -1.0], [-1.0, 1.0]]), 0.5),  # g0 == 0
            (rng.normal(size=(5, 8)), 0.6),
            (np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 0.0]]), 0.5),  # 0 in conv{g_i}
            (np.array([[1e6, 0.0], [-1.0, 1e-1]]), 0.5),  # 1e6:1 scale disparity
            (np.array([[2e-8, 0.0], [-1e-8, 0.0]]), 0.5),  # tiny 1e-8 norms
            (np.array([[1.0, 0.0], [-1.0, 0.0], [0.1, 1.0]]), 0.5),  # rank-deficient
        ]
        for grads, c in cases:
            r_np = np_opt.cagrad_direction(grads, c=c)
            r_pt = pt_opt.cagrad_direction(grads, c=c)
            np.testing.assert_allclose(_to_np(r_pt.direction), r_np.direction, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(_to_np(r_pt.weights), r_np.weights, atol=1e-8, rtol=1e-8)
            self.assertAlmostEqual(r_pt.dual_value, r_np.dual_value, places=10)
            self.assertAlmostEqual(r_pt.primal_value, r_np.primal_value, places=10)

        # Gate 10 prioritized dual-layer projection simulation with cagrad_direction
        g_l2 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        l1_grads = torch.tensor([[-2.0, 1.0, 0.0, 0.0], [-1.5, -0.5, 0.5, 0.0]], dtype=torch.float64)
        g1 = pt_opt.cagrad_direction(l1_grads, c=0.5).direction
        dot12 = torch.dot(g1, g_l2)
        if float(dot12.item()) < 0.0:
            g1 = g1 - (dot12 / torch.dot(g_l2, g_l2)) * g_l2
        g_atk = g1 + 1.5 * g_l2
        self.assertGreaterEqual(float(torch.dot(g_atk, g_l2).item()), 1.5 * float(torch.dot(g_l2, g_l2).item()) - 1e-12)

        # float32 dtype preservation
        g32 = torch.tensor([[2.0, 0.0], [-1.0, 0.0]], dtype=torch.float32)
        r32 = pt_opt.cagrad_direction(g32, c=0.5)
        self.assertEqual(r32.direction.dtype, torch.float32)
        self.assertEqual(r32.weights.dtype, torch.float32)

        with self.assertRaises(ValueError):
            pt_opt.cagrad_direction(g32, c=1.0)
        with self.assertRaises(ValueError):
            pt_opt.cagrad_direction(torch.zeros((0, 4)))

    def test_garip_oadam_parity_gate6_nash_and_optimizer_ergonomics(self) -> None:
        # 50-step trajectory parity for beta1=0.0 and beta1=0.5
        rng = np.random.default_rng(6060)
        for beta1 in (0.0, 0.5):
            init = np.array([1.2, -0.7, 0.4], dtype=np.float64)
            np_opt_g = NpGARIPOAdam(init, lr=0.03, beta1=beta1, beta2=0.999, ema_rho=0.05)
            p_pt = torch.tensor(init, dtype=torch.float64, requires_grad=True)
            pt_opt_g = pt_opt.GARIPOAdam([p_pt], lr=0.03, betas=(beta1, 0.999), ema_rho=0.05)
            for _ in range(50):
                g_np = rng.normal(size=3)
                sn = np_opt_g.step(g_np)
                p_pt.grad = torch.tensor(g_np, dtype=torch.float64)
                pt_opt_g.step()
                np.testing.assert_allclose(_to_np(p_pt), sn.params, atol=1e-13)
                np.testing.assert_allclose(_to_np(pt_opt_g.ema_anchor(p_pt)), sn.ema_anchor, atol=1e-13)

        # Gate 6 moving-anchor identity < 1e-14 in float64
        p_chk = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
        opt_chk = pt_opt.GARIPOAdam([p_chk], lr=0.05, betas=(0.0, 0.999), ema_rho=0.1)
        m_before = opt_chk.ema_anchor(p_chk).clone()
        p_chk.grad = torch.tensor([0.5, -0.25], dtype=torch.float64)
        opt_chk.step()
        lam_t = float(opt_chk.last_step_info["lam_t"])
        m_after = opt_chk.ema_anchor(p_chk)
        p_t = (p_chk.detach() - lam_t * m_before) / (1.0 - lam_t)
        expected_gap = (1.0 - 0.1) * (1.0 - lam_t) * (p_t - m_before)
        np.testing.assert_allclose(_to_np(p_chk.detach() - m_after), _to_np(expected_gap), atol=1e-14, rtol=1e-14)
        self.assertLess(abs(float(opt_chk.last_step_info["max_anchor_gap"]) - float(torch.max(torch.abs(expected_gap)).item())), 1e-14)

        # Gate 6 2-player bilinear Nash convergence (< 0.01) on eye(2) and 3x3 game
        for a_np in (
            np.eye(2, dtype=np.float64),
            np.array([[1.2, -0.4, 0.2], [0.3, 0.9, -0.5], [-0.2, 0.6, 1.1]], dtype=np.float64),
        ):
            d = a_np.shape[0]
            a_t = torch.tensor(a_np, dtype=torch.float64)
            x_p = torch.ones(d, dtype=torch.float64, requires_grad=True)
            y_p = (-torch.ones(d, dtype=torch.float64)).detach().requires_grad_(True)
            ox = pt_opt.GARIPOAdam([x_p], lr=0.04, betas=(0.0, 0.999), ema_rho=0.05)
            oy = pt_opt.GARIPOAdam([y_p], lr=0.04, betas=(0.0, 0.999), ema_rho=0.05)
            for _ in range(800):
                x_p.grad = a_t @ y_p.detach()
                y_p.grad = -(a_t.transpose(0, 1) @ x_p.detach())
                ox.step()
                oy.step()
            nash_err = math.hypot(float(torch.linalg.vector_norm(x_p.detach()).item()), float(torch.linalg.vector_norm(y_p.detach()).item()))
            ema_err = math.hypot(
                float(torch.linalg.vector_norm(ox.ema_anchor(x_p)).item()),
                float(torch.linalg.vector_norm(oy.ema_anchor(y_p)).item()),
            )
            self.assertLess(nash_err, 0.01)
            self.assertLess(ema_err, 0.01)

        # Multi-param nn.Module + closure + state_dict() round-trip + float32/bfloat16
        mod_a = torch.nn.Linear(4, 2)
        mod_b = torch.nn.Linear(4, 2)
        mod_b.load_state_dict(mod_a.state_dict())
        opt_a = pt_opt.GARIPOAdam(mod_a.parameters(), lr=0.02, betas=(0.1, 0.999))
        opt_b = pt_opt.GARIPOAdam(mod_b.parameters(), lr=0.02, betas=(0.1, 0.999))
        inp = torch.randn((3, 4))
        for step_idx in range(4):
            def _closure() -> torch.Tensor:
                opt_a.zero_grad()
                loss = mod_a(inp).pow(2).mean()
                loss.backward()
                return loss

            loss_a = opt_a.step(_closure)
            self.assertIsNotNone(loss_a)
            opt_b.zero_grad()
            mod_b(inp).pow(2).mean().backward()
            opt_b.step()
            if step_idx == 1:
                sd_m = mod_a.state_dict()
                sd_o = opt_a.state_dict()
                mod_c = torch.nn.Linear(4, 2)
                mod_c.load_state_dict(sd_m)
                opt_c = pt_opt.GARIPOAdam(mod_c.parameters(), lr=0.02, betas=(0.1, 0.999))
                opt_c.load_state_dict(sd_o)
                for p1, p2 in zip(mod_a.parameters(), mod_c.parameters(), strict=True):
                    np.testing.assert_allclose(_to_np(p1), _to_np(p2), atol=1e-7)

        for p_a, p_b in zip(mod_a.parameters(), mod_b.parameters(), strict=True):
            self.assertEqual(p_a.dtype, torch.float32)
            np.testing.assert_allclose(_to_np(p_a), _to_np(p_b), atol=1e-7)

        p_bf = torch.ones((2, 2), dtype=torch.bfloat16, requires_grad=True)
        opt_bf = pt_opt.GARIPOAdam([p_bf], lr=0.02)
        p_bf.grad = torch.ones((2, 2), dtype=torch.bfloat16)
        opt_bf.step()
        self.assertEqual(p_bf.dtype, torch.bfloat16)
        self.assertEqual(opt_bf.ema_anchor(p_bf).dtype, torch.float32)

        with self.assertRaises(ValueError):
            pt_opt.GARIPOAdam([p_bf], lr=0.0)
        with self.assertRaises(ValueError):
            pt_opt.GARIPOAdam([p_bf], ema_rho=0.0)
        with self.assertRaises(ValueError):
            p_bf.grad = torch.tensor([[float("nan"), 0.0], [0.0, 0.0]], dtype=torch.bfloat16)
            opt_bf.step()

    def test_garip_oadam_load_state_dict_mixed_precision_exact_resume(self) -> None:
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            torch.manual_seed(123)
            p1 = torch.randn((4, 3), dtype=dt, requires_grad=True)
            opt1 = pt_opt.GARIPOAdam([p1], lr=0.02, betas=(0.1, 0.999))
            p2: torch.Tensor | None = None
            opt2: pt_opt.GARIPOAdam | None = None
            expected_work_dtype = torch.float32 if dt in (torch.float16, torch.bfloat16) else dt

            for step_idx in range(6):
                g = torch.randn_like(p1) * 0.1
                p1.grad = g.clone()
                opt1.step()
                if step_idx == 2:
                    sd = opt1.state_dict()
                    p2 = p1.detach().clone().requires_grad_(True)
                    opt2 = pt_opt.GARIPOAdam([p2], lr=0.02, betas=(0.1, 0.999))
                    opt2.load_state_dict(sd)
                    self.assertIs(type(opt2.state[p2]["step"]), int)
                    for key in ("exp_avg", "exp_avg_sq", "u_prev", "ema_anchor"):
                        self.assertEqual(opt2.state[p2][key].dtype, expected_work_dtype)
                    self.assertEqual(opt2.ema_anchor(p2).dtype, expected_work_dtype)
                elif step_idx > 2:
                    assert p2 is not None and opt2 is not None
                    p2.grad = g.clone()
                    opt2.step()

            assert p2 is not None and opt2 is not None
            self.assertEqual(float(torch.max(torch.abs(p1 - p2)).item()), 0.0)
            self.assertEqual(
                float(torch.max(torch.abs(opt1.ema_anchor(p1) - opt2.ema_anchor(p2))).item()),
                0.0,
            )

    def test_mixed_numpy_torch_dtypes_per_marginal_tol_and_envelope_grad(self) -> None:
        rng = np.random.default_rng(808)

        # 1. sinkhorn_ot with NumPy float32/float64 + Torch bfloat16/float16
        for seed in (0, 1, 2, 3, 4):
            torch.manual_seed(seed)
            c_np32 = (rng.random((5, 8)) * 4.0).astype(np.float32)
            c_np64 = c_np32.astype(np.float64) + 1e-4 * rng.random((5, 8))
            a_np32 = rng.dirichlet(np.ones(5)).astype(np.float32)
            a_np64 = rng.dirichlet(np.ones(5)).astype(np.float64)
            b_bf16 = F.softmax(torch.randn(8, dtype=torch.float32), dim=0).to(torch.bfloat16)
            b_f16 = F.softmax(torch.randn(8, dtype=torch.float32), dim=0).to(torch.float16)
            a_bf16 = F.softmax(torch.randn(5, dtype=torch.float32), dim=0).to(torch.bfloat16)

            b_bf16_norm = b_bf16.double() / b_bf16.double().sum()
            b_f16_norm = b_f16.double() / b_f16.double().sum()
            a_bf16_norm = a_bf16.double() / a_bf16.double().sum()
            a_np32_norm = a_np32.astype(np.float64) / float(a_np32.astype(np.float64).sum())

            r_32 = pt_opt.sinkhorn_ot(c_np32, a_np32, b_bf16, eps=0.1)
            ref_32 = pt_opt.sinkhorn_ot(
                torch.tensor(c_np32, dtype=torch.float64),
                a_np32_norm,
                b_bf16_norm,
                eps=0.1,
            )
            self.assertTrue(r_32.converged)
            self.assertEqual(r_32.plan.dtype, torch.float32)
            self.assertEqual(r_32.value.dtype, torch.float32)
            self.assertLess(abs(float(r_32.value.item()) - float(ref_32.value.item())), 1e-5)

            r_64 = pt_opt.sinkhorn_ot(c_np64, a_np32, b_bf16, eps=0.1)
            ref_64 = pt_opt.sinkhorn_ot(
                c_np64, a_np32_norm, b_bf16_norm, eps=0.1
            )
            self.assertTrue(r_64.converged)
            self.assertEqual(r_64.plan.dtype, torch.float64)
            self.assertEqual(r_64.value.dtype, torch.float64)
            self.assertLess(abs(float(r_64.value.item()) - float(ref_64.value.item())), 1e-11)

            r_32_16 = pt_opt.sinkhorn_ot(c_np32, a_bf16, b_f16, eps=0.1)
            ref_32_16 = pt_opt.sinkhorn_ot(
                torch.tensor(c_np32, dtype=torch.float64), a_bf16_norm, b_f16_norm, eps=0.1
            )
            self.assertTrue(r_32_16.converged)
            self.assertEqual(r_32_16.plan.dtype, torch.float32)
            self.assertEqual(r_32_16.value.dtype, torch.float32)
            self.assertLess(abs(float(r_32_16.value.item()) - float(ref_32_16.value.item())), 1e-5)

            r_64_full = pt_opt.sinkhorn_ot(c_np64, a_np64, b_bf16, eps=0.1)
            self.assertTrue(r_64_full.converged)
            self.assertEqual(r_64_full.plan.dtype, torch.float64)
            self.assertEqual(r_64_full.value.dtype, torch.float64)

            # Untyped Python lists must still respect bfloat16 tensor dtype
            r_list = pt_opt.sinkhorn_ot(c_np32.tolist(), a_np32.tolist(), b_bf16, eps=0.1)
            self.assertTrue(r_list.converged)
            self.assertEqual(r_list.plan.dtype, torch.bfloat16)
            self.assertEqual(r_list.value.dtype, torch.bfloat16)

        # 2. Per-marginal sum_tol enforcement (no cross-dtype masking)
        torch.manual_seed(0)
        c_f64 = torch.rand((5, 10), dtype=torch.float64) * 3.0
        a_f64_valid = F.softmax(torch.randn(5, dtype=torch.float64), dim=0)
        b_bf16_drift = F.softmax(torch.randn(10, dtype=torch.float32), dim=0).to(torch.bfloat16)
        self.assertGreater(abs(float(b_bf16_drift.double().sum().item()) - 1.0), 5e-5)
        r_valid_mix = pt_opt.sinkhorn_ot(c_f64, a_f64_valid, b_bf16_drift, eps=0.1)
        self.assertTrue(r_valid_mix.converged)
        self.assertEqual(r_valid_mix.plan.dtype, torch.float64)

        a_f32_bad = torch.full((5,), 0.998 / 5.0, dtype=torch.float32)
        a_f64_bad = torch.full((5,), 0.998 / 5.0, dtype=torch.float64)
        b_f32_bad = torch.full((10,), 1.002 / 10.0, dtype=torch.float32)
        with self.assertRaises(ValueError):
            pt_opt.sinkhorn_ot(c_f64, a_f32_bad, b_bf16_drift, eps=0.1)
        with self.assertRaises(ValueError):
            pt_opt.sinkhorn_ot(c_f64, a_f64_bad, b_bf16_drift, eps=0.1)
        with self.assertRaises(ValueError):
            pt_opt.sinkhorn_ot(
                c_f64, F.softmax(torch.randn(5, dtype=torch.float32), dim=0).to(torch.bfloat16), b_f32_bad, eps=0.1
            )

        # 3. sinkhorn_envelope_grad mixed-dtype dc_dtheta promotion (Challenge 3)
        torch.manual_seed(5)
        c_bf = torch.rand((4, 6), dtype=torch.bfloat16) * 2.0
        a_bf = F.softmax(torch.randn(4, dtype=torch.float32), dim=0).to(torch.bfloat16)
        b_bf = F.softmax(torch.randn(6, dtype=torch.float32), dim=0).to(torch.bfloat16)
        jac_f64 = torch.ones((4, 6, 2), dtype=torch.float64) + 1e-4 * torch.randn((4, 6, 2), dtype=torch.float64)
        jac_f32 = jac_f64.to(torch.float32)

        v64, p64, g64 = pt_opt.sinkhorn_envelope_grad(c_bf, a_bf, b_bf, eps=0.1, dc_dtheta=jac_f64)
        self.assertEqual(v64.dtype, torch.bfloat16)
        self.assertEqual(p64.dtype, torch.bfloat16)
        assert g64 is not None
        self.assertEqual(g64.dtype, torch.float64)
        expected_g64 = torch.tensordot(p64.to(torch.float64), jac_f64, dims=([0, 1], [0, 1]))
        np.testing.assert_allclose(_to_np(g64), _to_np(expected_g64), atol=1e-14, rtol=1e-14)

        v_np64, p_np64, g_np64 = pt_opt.sinkhorn_envelope_grad(
            c_bf, a_bf, b_bf, eps=0.1, dc_dtheta=jac_f64.numpy()
        )
        self.assertEqual(v_np64.dtype, torch.bfloat16)
        self.assertEqual(p_np64.dtype, torch.bfloat16)
        assert g_np64 is not None
        self.assertEqual(g_np64.dtype, torch.float64)
        np.testing.assert_allclose(_to_np(g_np64), _to_np(expected_g64), atol=1e-14, rtol=1e-14)

        v32, p32, g32 = pt_opt.sinkhorn_envelope_grad(c_bf, a_bf, b_bf, eps=0.1, dc_dtheta=jac_f32)
        self.assertEqual(v32.dtype, torch.bfloat16)
        self.assertEqual(p32.dtype, torch.bfloat16)
        assert g32 is not None
        self.assertEqual(g32.dtype, torch.float32)
        expected_g32 = torch.tensordot(p32.to(torch.float32), jac_f32, dims=([0, 1], [0, 1]))
        np.testing.assert_allclose(_to_np(g32), _to_np(expected_g32), atol=1e-6, rtol=1e-6)

        v_py, p_py, g_py = pt_opt.sinkhorn_envelope_grad(
            c_bf, a_bf, b_bf, eps=0.1, dc_dtheta=jac_f64.tolist()
        )
        self.assertEqual(v_py.dtype, torch.bfloat16)
        self.assertEqual(p_py.dtype, torch.bfloat16)
        assert g_py is not None
        self.assertEqual(g_py.dtype, torch.bfloat16)

        with self.assertRaises(ValueError):
            pt_opt.sinkhorn_envelope_grad(
                c_bf, a_bf, b_bf, eps=0.1, dc_dtheta=torch.ones((4, 6, 2), dtype=torch.float64, device="meta")
            )

        # 4. Other Tier 1 optimization operators with mixed NumPy + Torch inputs
        x_np32 = rng.normal(size=(3, 4)).astype(np.float32)
        x_np64 = rng.normal(size=(3, 4)).astype(np.float64)
        e_bf16 = torch.tensor(rng.normal(size=(3, 4)), dtype=torch.bfloat16)
        e_f16 = e_bf16.to(torch.float16)

        xt32, _ = pt_opt.ddpm_forward_marginal(x_np32, 0.5, eps=e_bf16)
        self.assertEqual(xt32.dtype, torch.float32)
        xt32_ref, _ = np_opt.ddpm_forward_marginal(x_np32.astype(np.float64), 0.5, eps=e_bf16.double().numpy())
        np.testing.assert_allclose(_to_np(xt32), xt32_ref, atol=1e-5, rtol=1e-5)

        xt64, _ = pt_opt.ddpm_forward_marginal(x_np64, 0.5, eps=e_f16)
        self.assertEqual(xt64.dtype, torch.float64)
        xt64_ref, _ = np_opt.ddpm_forward_marginal(x_np64, 0.5, eps=e_f16.double().numpy())
        np.testing.assert_allclose(_to_np(xt64), xt64_ref, atol=1e-13, rtol=1e-13)

        r_np64 = rng.normal(size=(8,)).astype(np.float64)
        r_np32 = r_np64.astype(np.float32)
        f_bf16 = torch.tensor(rng.normal(size=(8,)), dtype=torch.bfloat16)
        f_f16 = f_bf16.to(torch.float16)

        ld64, lg64 = pt_opt.relativistic_average_hinge_loss(r_np64, f_bf16)
        self.assertEqual(ld64.dtype, torch.float64)
        self.assertEqual(lg64.dtype, torch.float64)
        ld_ref64, lg_ref64 = np_opt.relativistic_average_hinge_loss(r_np64, f_bf16.double().numpy())
        self.assertAlmostEqual(float(ld64.item()), ld_ref64, places=12)
        self.assertAlmostEqual(float(lg64.item()), lg_ref64, places=12)

        ld32, lg32 = pt_opt.relativistic_average_hinge_loss(r_np32, f_f16)
        self.assertEqual(ld32.dtype, torch.float32)
        self.assertEqual(lg32.dtype, torch.float32)

        ema64 = pt_opt.ema_update(x_np64, e_bf16, rho=0.2)
        self.assertEqual(ema64.dtype, torch.float64)
        np.testing.assert_allclose(
            _to_np(ema64), np_opt.ema_update(x_np64, e_bf16.double().numpy(), rho=0.2), atol=1e-13
        )
        ema32 = pt_opt.ema_update(x_np32, e_f16, rho=0.2)
        self.assertEqual(ema32.dtype, torch.float32)

        z32, m32, g_ma32 = pt_opt.moving_anchor_blend(x_np32, e_bf16, lam_t=0.3, rho=0.1)
        self.assertEqual(z32.dtype, torch.float32)
        self.assertEqual(m32.dtype, torch.float32)
        self.assertEqual(g_ma32.dtype, torch.float32)
        z32_ref, m32_ref, g32_ref = np_opt.moving_anchor_blend(
            x_np32.astype(np.float64), e_bf16.double().numpy(), lam_t=0.3, rho=0.1
        )
        np.testing.assert_allclose(_to_np(z32), z32_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(_to_np(m32), m32_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(_to_np(g_ma32), g32_ref, atol=1e-5, rtol=1e-5)

        z64, m64, g_ma64 = pt_opt.moving_anchor_blend(x_np64, e_f16, lam_t=0.3, rho=0.1)
        self.assertEqual(z64.dtype, torch.float64)
        self.assertEqual(m64.dtype, torch.float64)
        self.assertEqual(g_ma64.dtype, torch.float64)
        z64_ref, m64_ref, g64_ref = np_opt.moving_anchor_blend(
            x_np64, e_f16.double().numpy(), lam_t=0.3, rho=0.1
        )
        np.testing.assert_allclose(_to_np(z64), z64_ref, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(_to_np(m64), m64_ref, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(_to_np(g_ma64), g64_ref, atol=1e-13, rtol=1e-13)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchTier2AutogradParity(unittest.TestCase):
    """Autograd & forward parity between Phase 1 NumPy and PyTorch Tier 2 modules."""

    def test_pre_ln_and_sinkhorn_ot_numpy_autograd_parity(self) -> None:
        np_enc = np_objectives.PreLNVisionEncoder(patch_size=16, embed_dim=24, mlp_dim=32, seed=42)
        pt_enc = pt_objectives.PreLNVisionEncoder(patch_size=16, embed_dim=24, mlp_dim=32, seed=42).double()
        with torch.no_grad():
            for name in ("w_patch", "b_patch", "w1", "b1", "w2", "b2"):
                getattr(pt_enc, name).copy_(torch.tensor(getattr(np_enc, name), dtype=torch.float64))

        rng = np.random.default_rng(77)
        img_hwc = rng.uniform(0.05, 0.95, size=(64, 64, 3))
        z_np, _, cache = np_enc.forward_with_cache(img_hwc)
        grad_z = rng.normal(size=z_np.shape)
        g_np = np_enc.backward_pre_ln(grad_z, cache)

        img_pt = torch.tensor(img_hwc, dtype=torch.float64).permute(2, 0, 1).unsqueeze(0).requires_grad_(True)
        z_pt = pt_enc.encode_pre_ln(img_pt).squeeze(0)
        np.testing.assert_allclose(_to_np(z_pt), z_np, atol=1e-11)
        (g_pt,) = torch.autograd.grad((z_pt * torch.tensor(grad_z, dtype=torch.float64)).sum(), img_pt)
        np.testing.assert_allclose(_to_np(g_pt.squeeze(0).permute(1, 2, 0)), g_np, atol=1e-10)

        np_ot = np_objectives.SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25)
        pt_ot = pt_objectives.SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25)
        z_tgt = rng.normal(size=z_np.shape)
        z_cln = rng.normal(size=z_np.shape)
        res_np = np_ot.compute_from_tokens(z_np, z_tgt, z_cln)
        z_a_t = torch.tensor(z_np, dtype=torch.float64, requires_grad=True)
        res_pt = pt_ot.compute_from_tokens(
            z_a_t,
            torch.tensor(z_tgt, dtype=torch.float64),
            torch.tensor(z_cln, dtype=torch.float64),
        )
        self.assertAlmostEqual(float(res_pt.total_loss.item()), res_np.total_loss, places=10)
        (g_ot_pt,) = torch.autograd.grad(res_pt.total_loss, z_a_t)
        np.testing.assert_allclose(_to_np(g_ot_pt), res_np.grad_tokens, atol=1e-9)

    def test_dual_vae_void_eua_and_cagrad_parity(self) -> None:
        rng = np.random.default_rng(44)
        mu4 = rng.normal(size=(4, 8, 8))
        lv4 = rng.uniform(-3.0, 3.0, size=(4, 8, 8))
        mu_t4 = rng.normal(size=(4, 8, 8))
        lv_c4 = rng.uniform(-3.0, 3.0, size=(4, 8, 8))
        mu16 = rng.normal(size=(16, 8, 8))
        lv16 = rng.uniform(-3.0, 3.0, size=(16, 8, 8))
        mu_t16 = rng.normal(size=(16, 8, 8))
        lv_c16 = rng.uniform(-3.0, 3.0, size=(16, 8, 8))
        mask = np.ones((8, 8), dtype=np.float64)

        np_vae = np_objectives.DualVAEVoidEUALoss()
        pt_vae = pt_objectives.DualVAEVoidEUALoss()
        res_np = np_vae.compute(
            (mu4, lv4, mu_t4, lv_c4), (mu16, lv16, mu_t16, lv_c16), mask_4ch=mask, mask_16ch=mask
        )
        lv4_t = torch.tensor(lv4, dtype=torch.float32, requires_grad=True)
        lv16_t = torch.tensor(lv16, dtype=torch.float32, requires_grad=True)
        res_pt = pt_vae.compute(
            (torch.tensor(mu4, dtype=torch.float32), lv4_t, torch.tensor(mu_t4, dtype=torch.float32), torch.tensor(lv_c4, dtype=torch.float32)),
            (torch.tensor(mu16, dtype=torch.float32), lv16_t, torch.tensor(mu_t16, dtype=torch.float32), torch.tensor(lv_c16, dtype=torch.float32)),
            mask_4ch=torch.tensor(mask, dtype=torch.float32),
            mask_16ch=torch.tensor(mask, dtype=torch.float32),
        )
        self.assertAlmostEqual(float(res_pt.total_loss.item()), res_np.total_loss, places=5)
        (g_lv4,) = torch.autograd.grad(res_pt.total_loss, lv4_t)
        self.assertLessEqual(float(torch.max(torch.abs(g_lv4)).item()), 0.25 + 1e-6)

        l1_g = rng.normal(size=(3, 16))
        g_l2 = rng.normal(size=(16,))
        c_np = np_objectives.prioritized_dual_layer_cagrad(l1_g, g_l2, c=0.5, w_l1=1.0, w_l2=1.5)
        c_pt = pt_objectives.prioritized_dual_layer_cagrad(l1_g, g_l2, c=0.5, w_l1=1.0, w_l2=1.5)
        np.testing.assert_allclose(_to_np(c_pt.g_atk), c_np.g_atk, atol=1e-10)

    def test_wavetfno_and_compositor_forward_autograd_parity(self) -> None:
        cfg_np = np_wavetfno.WaveTFNOConfig(hidden_channels=32, num_blocks=2, k_max=8, tucker_rank=4, embed_dim=16, seed=99)
        cfg_pt = pt_wavetfno.WaveTFNOConfig(hidden_channels=32, num_blocks=2, k_max=8, tucker_rank=4, embed_dim=16, seed=99)
        net_np = np_wavetfno.DualSubspaceWaveTFNO(cfg_np)
        net_pt = pt_wavetfno.DualSubspaceWaveTFNO(cfg_pt).double()

        # Sync WaveTFNO weights between NumPy and PyTorch for forward parity
        with torch.no_grad():
            net_pt.lift_w.copy_(torch.tensor(net_np.lift_w, dtype=torch.float64))
            net_pt.lift_b.copy_(torch.tensor(net_np.lift_b, dtype=torch.float64))
            for i, (b_np, b_pt) in enumerate(zip(net_np.blocks, net_pt.blocks, strict=True)):
                for tag in ("pos", "neg"):
                    for name in ("core", "u1", "u2", "u3", "u4"):
                        arr = getattr(b_np, f"{name}_{tag}")
                        ri = np.stack([arr.real, arr.imag], axis=-1)
                        getattr(b_pt, f"{name}_{tag}_ri").copy_(torch.tensor(ri, dtype=torch.float64))
                b_pt.b_mix.copy_(torch.tensor(b_np.b_mix, dtype=torch.float64))
                b_pt.bias.copy_(torch.tensor(b_np.bias, dtype=torch.float64))
                net_pt.film_l1_w[i].copy_(torch.tensor(net_np.film_l1_w[i], dtype=torch.float64))
                net_pt.film_l1_b[i].copy_(torch.tensor(net_np.film_l1_b[i], dtype=torch.float64))
                net_pt.film_l2_w[i].copy_(torch.tensor(net_np.film_l2_w[i], dtype=torch.float64))
                net_pt.film_l2_b[i].copy_(torch.tensor(net_np.film_l2_b[i], dtype=torch.float64))
            for attr in ("head_l1_w", "head_l1_b", "head_psi_w", "head_psi_b", "head_macro_w", "head_macro_b", "head_lens_w", "head_lens_b"):
                getattr(net_pt, attr).copy_(torch.tensor(getattr(net_np, attr), dtype=torch.float64))

        p = np_portraits.generate_fitzpatrick_portrait(3, 0, size=64)
        x0_np = np_wavetfno.build_wavetfno_input(p.srgb, p.signed_distance, w_stiff=p.w_stiff)
        rng = np.random.default_rng(123)
        et = rng.normal(size=(1, 16))
        ep = rng.normal(size=(1, 16))
        keys_np = np_wavetfno.derive_dual_stiefel_keys(b"parity-key", subspace_dim=16)
        keys_pt = pt_wavetfno.derive_dual_stiefel_keys(b"parity-key", subspace_dim=16, dtype=torch.float64)

        out_np = net_np.forward(x0_np, et, ep, keys_np)
        x0_pt = torch.tensor(x0_np, dtype=torch.float64, requires_grad=True)
        out_pt = net_pt(x0_pt, torch.tensor(et, dtype=torch.float64), torch.tensor(ep, dtype=torch.float64), keys_pt)
        np.testing.assert_allclose(_to_np(out_pt.u_spec_rg), out_np.u_spec_rg, atol=1e-10)
        np.testing.assert_allclose(_to_np(out_pt.u_macro), out_np.u_macro, atol=1e-10)
        np.testing.assert_allclose(_to_np(out_pt.k_raw), out_np.k_raw, atol=1e-10)
        np.testing.assert_allclose(_to_np(out_pt.psi_l2), out_np.psi_l2, atol=1e-10)
        (gx,) = torch.autograd.grad(out_pt.u_spec_rg.pow(2).sum() + out_pt.k_raw.pow(2).sum(), x0_pt)
        self.assertTrue(torch.all(torch.isfinite(gx)).item())

        # Compositor parity + FD gradient check
        comp_cfg_np = np_compositor.DualLayerConfig()
        comp_cfg_pt = pt_compositor.DualLayerConfig()
        c_np = np_compositor.compose_dual_layer_cloak(
            p.srgb,
            p.signed_distance,
            out_np.u_spec_rg[0],
            out_np.u_spec_by[0],
            out_np.u_macro[0],
            out_np.k_raw[0],
            out_np.psi_l2[0],
            w_stiff=p.w_stiff,
            config=comp_cfg_np,
            compute_perceptual_metrics=False,
        )
        pt_comp = pt_compositor.DualLayerCompositor(comp_cfg_pt).double()
        u_rg_t = out_pt.u_spec_rg.detach().clone().requires_grad_(True)
        c_pt = pt_comp(
            torch.tensor(p.srgb, dtype=torch.float64).permute(2, 0, 1).unsqueeze(0),
            torch.tensor(p.signed_distance, dtype=torch.float64).unsqueeze(0),
            u_spec_rg=u_rg_t,
            u_spec_by=out_pt.u_spec_by.detach(),
            u_macro=out_pt.u_macro.detach(),
            k_lens=out_pt.k_raw.detach(),
            psi_l2=out_pt.psi_l2.detach(),
            w_stiff=torch.tensor(p.w_stiff, dtype=torch.float64).unsqueeze(0),
        )
        np.testing.assert_allclose(_to_np(c_pt.cloaked_srgb[0].permute(1, 2, 0)), c_np.cloaked_srgb, atol=1e-5)

        loss_c = c_pt.cloaked_srgb.pow(2).sum()
        (g_rg,) = torch.autograd.grad(loss_c, u_rg_t)
        v = torch.randn_like(u_rg_t)
        v = v / torch.linalg.vector_norm(v)
        eps = 1e-6
        with torch.no_grad():
            lp = pt_comp(
                torch.tensor(p.srgb, dtype=torch.float64).permute(2, 0, 1).unsqueeze(0),
                torch.tensor(p.signed_distance, dtype=torch.float64).unsqueeze(0),
                u_spec_rg=u_rg_t.detach() + eps * v,
                u_spec_by=out_pt.u_spec_by.detach(),
                u_macro=out_pt.u_macro.detach(),
                k_lens=out_pt.k_raw.detach(),
                psi_l2=out_pt.psi_l2.detach(),
                w_stiff=torch.tensor(p.w_stiff, dtype=torch.float64).unsqueeze(0),
            ).cloaked_srgb.pow(2).sum()
            lm = pt_comp(
                torch.tensor(p.srgb, dtype=torch.float64).permute(2, 0, 1).unsqueeze(0),
                torch.tensor(p.signed_distance, dtype=torch.float64).unsqueeze(0),
                u_spec_rg=u_rg_t.detach() - eps * v,
                u_spec_by=out_pt.u_spec_by.detach(),
                u_macro=out_pt.u_macro.detach(),
                k_lens=out_pt.k_raw.detach(),
                psi_l2=out_pt.psi_l2.detach(),
                w_stiff=torch.tensor(p.w_stiff, dtype=torch.float64).unsqueeze(0),
            ).cloaked_srgb.pow(2).sum()
            fd = float((lp - lm).item()) / (2.0 * eps)
        self.assertAlmostEqual(float(torch.sum(g_rg * v).item()), fd, places=3)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this Python environment.")
class TestTorchTenMathGates(unittest.TestCase):
    """Verify all 10 Mathematical Sanity Gates in differentiable PyTorch."""

    def test_all_10_math_gates_in_pytorch(self) -> None:
        # Gate 1: M_iso orthonormality (< 1e-14) and zero Layer 1 luminance leak
        m_iso = pt_color.bt709_orthonormal_basis(dtype=torch.float64)
        self.assertLess(float(torch.max(torch.abs(m_iso @ m_iso.T - torch.eye(3, dtype=torch.float64))).item()), 1e-14)

        p = np_portraits.generate_fitzpatrick_portrait(4, 0, size=512)
        cfg_w = pt_wavetfno.WaveTFNOConfig(hidden_channels=96, num_blocks=4, k_max=32, tucker_rank=16, embed_dim=32)
        net = pt_wavetfno.DualSubspaceWaveTFNO(cfg_w).double()
        keys = pt_wavetfno.derive_dual_stiefel_keys(b"torch-10-gates", subspace_dim=48, dtype=torch.float64)

        srgb_t = torch.tensor(p.srgb, dtype=torch.float64).permute(2, 0, 1).unsqueeze(0)
        sd_t = torch.tensor(p.signed_distance, dtype=torch.float64).unsqueeze(0)
        ws_t = torch.tensor(p.w_stiff, dtype=torch.float64).unsqueeze(0)
        x0 = pt_wavetfno.build_wavetfno_input(srgb_t, sd_t, w_stiff=ws_t, dtype=torch.float64)

        rng = np.random.default_rng(777)
        et = torch.tensor(rng.normal(size=(1, 32)), dtype=torch.float64)
        ep = torch.tensor(rng.normal(size=(1, 32)), dtype=torch.float64)
        w_out = net(x0, et, ep, keys)
        comp = pt_compositor.DualLayerCompositor().double()
        c_out = comp(
            srgb_t,
            sd_t,
            u_spec_rg=w_out.u_spec_rg,
            u_spec_by=w_out.u_spec_by,
            u_macro=w_out.u_macro,
            k_lens=w_out.k_raw,
            psi_l2=w_out.psi_l2,
            w_stiff=ws_t,
        )
        tel = c_out.telemetry
        # Gate 1
        self.assertLess(tel.max_luminance_leak_l1, 1e-14)
        # Gate 2: cubic-branch hue shift < 0.001 deg
        self.assertLess(tel.cubic_branch_max_hue_shift_deg, 1e-3)
        # Gate 3: 48 px Post-IFFT outside leak = 0.0% & > 99.95% energy < 38 cyc/img & det(J) >= 0.91
        self.assertEqual(tel.outside_mask_leak_l1, 0.0)
        self.assertEqual(tel.outside_mask_leak_l2, 0.0)
        self.assertGreater(tel.l1_energy_below_38, 0.9995)
        self.assertGreater(tel.l2_energy_below_38, 0.9995)
        self.assertGreaterEqual(tel.min_jacobian_det, 0.91)
        # Gate 7: Pointwise orthogonality after F_geo * M_JND masking (< 1e-14)
        self.assertLess(tel.pointwise_orthogonality_residual, 1e-14)

        # Gate 4: Pre-LN VLM gradients > 1e-3, immune to final_ln_scale
        enc = pt_objectives.PreLNVisionEncoder(patch_size=16, embed_dim=48, mlp_dim=64)
        img_s = srgb_t[:, :, ::4, ::4].detach().clone().float().requires_grad_(True)
        z_pre_1 = enc.encode_pre_ln(img_s)
        enc.final_ln_scale = 1e4
        z_pre_2 = enc.encode_pre_ln(img_s)
        self.assertLess(float(torch.max(torch.abs(z_pre_1 - z_pre_2)).item()), 1e-6)
        t_tgt_g4 = np_portraits.generate_nonliving_targets(1, size=128)[0]
        z_tgt_g4 = enc.encode_pre_ln(
            torch.tensor(t_tgt_g4.srgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        ).squeeze(0)
        ot_g4 = pt_objectives.SingleTargetSinkhornOTLoss(eps=0.05)
        loss_g4 = ot_g4.compute_from_tokens(z_pre_2.squeeze(0), z_tgt_g4).total_loss
        (g_pre,) = torch.autograd.grad(loss_g4, img_s)
        self.assertGreater(float(torch.linalg.vector_norm(g_pre).item()), 1e-3)

        # Gate 5: fp32 Dual-VAE bounded tanh((logvar - logvar_clean)/4.0) zero-NaN & Lipschitz
        lv_ext = torch.tensor([-1e30, -4.0, 0.0, 4.0, 1e30], dtype=torch.float32, requires_grad=True)
        lvc_ext = torch.tensor([1e30, 0.0, 0.0, 0.0, -1e30], dtype=torch.float32)
        loss_e, g_e, _ = pt_objectives.bounded_fp32_logvar_entropy_loss(lv_ext, lvc_ext, scale=4.0)
        self.assertTrue(torch.isfinite(loss_e).item() and torch.all(torch.isfinite(g_e)).item())
        self.assertLessEqual(float(torch.max(torch.abs(g_e)).item()), 0.25 + 1e-6)

        # Gate 6: B >= 4 D_nat + GARIP-OAdam bilinear Nash convergence (< 0.01)
        d_nat = pt_objectives.NaturalnessDiscriminator(min_batch_size=4)
        d_res = d_nat(torch.rand((4, 3, 64, 64)), torch.rand((4, 3, 64, 64)), step=0)
        self.assertTrue(torch.isfinite(d_res.total_d_loss).item() and torch.isfinite(d_res.loss_g).item())
        px = torch.ones(2, dtype=torch.float64, requires_grad=True)
        py = (-torch.ones(2, dtype=torch.float64)).requires_grad_(True)
        ox = pt_opt.GARIPOAdam([px], lr=0.04, betas=(0.0, 0.999), ema_rho=0.05)
        oy = pt_opt.GARIPOAdam([py], lr=0.04, betas=(0.0, 0.999), ema_rho=0.05)
        for _ in range(600):
            ox.zero_grad()
            oy.zero_grad()
            with torch.no_grad():
                px.grad = py.detach().clone()
                py.grad = -px.detach().clone()
            ox.step()
            oy.step()
        nash_err = math.hypot(float(torch.linalg.vector_norm(px).item()), float(torch.linalg.vector_norm(py).item()))
        self.assertLess(nash_err, 0.01)

        # Gate 8: Dual-Subspace O(48)xO(48) key unlinkability & spatial locality
        feat = net.extract_backbone_features(x0[:, :, ::2, ::2], et, ep)
        fields = []
        for k in range(10):
            kk = pt_wavetfno.derive_dual_stiefel_keys(f"u-{k}".encode(), subspace_dim=48, dtype=torch.float64)
            r1, r2 = net.apply_dual_subspace_rotation(feat, kk)
            u_rg, u_by, _, _, _ = net.decode_heads(r1, r2)
            fields.append(torch.cat([u_rg.reshape(-1), u_by.reshape(-1)]))
        cos2 = [
            float(pt_metrics.cosine_similarity(fields[i], fields[j]).item()) ** 2
            for i in range(len(fields))
            for j in range(i + 1, len(fields))
        ]
        self.assertLess(sum(cos2) / len(cos2), 0.02)

        # Gate 9: Phone-Camera Recapture Chain L2 > 90%, L1 > 85%
        rec = pt_recapture.recapture_band_cosine_retention(
            srgb_t,
            c_out.cloaked_srgb,
            c_out.delta_l2_lum_lin,
            c_out.delta_l1_lin,
            x_l2_srgb=pt_color.linear_to_srgb(c_out.x_l2_lin, clip=True),
            params=pt_recapture.RecaptureParams.gate9_canonical(),
        )
        self.assertGreater(rec.l2_cosine_band, 0.90)
        self.assertGreater(rec.l1_cosine_band, 0.85)

        # Gate 10: Sinkhorn OT < 0.85 * Rigid_cost & Prioritized Dual-Layer CAGrad
        enc_g10 = pt_objectives.PreLNVisionEncoder(patch_size=64, embed_dim=48, mlp_dim=64, seed=1010)
        ot_loss = pt_objectives.SingleTargetSinkhornOTLoss(
            eps=0.02, repulsion_weight=0.2, sinkhorn_max_iter=800, sinkhorn_tol=1e-8
        )
        p_list = np_portraits.generate_fitzpatrick_portraits(n_per_type=1, size=256)
        t_list = np_portraits.generate_nonliving_targets(n_targets=6, size=256)
        ot_costs: list[float] = []
        rigid_costs: list[float] = []
        perm_ratios: list[float] = []
        perm_rng = np.random.default_rng(1010)
        for p_i, t_i in zip(p_list, t_list, strict=True):
            z_p = enc_g10.encode_pre_ln(
                torch.tensor(p_i.srgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            ).squeeze(0)
            z_t_raw = enc_g10.encode_pre_ln(
                torch.tensor(t_i.srgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            ).squeeze(0)
            res_raw = ot_loss.compute_from_tokens(z_p, z_t_raw, z_clean=z_p)
            ot_costs.append(res_raw.ot_raw_cost)
            rigid_costs.append(res_raw.rigid_cost)
            perm = torch.as_tensor(perm_rng.permutation(z_t_raw.shape[0]), dtype=torch.long)
            res_perm = ot_loss.compute_from_tokens(z_p, z_t_raw[perm], z_clean=z_p)
            perm_ratios.append(res_perm.ot_raw_cost / res_perm.rigid_cost)
        self.assertLess(sum(ot_costs) / len(ot_costs), 0.85 * (sum(rigid_costs) / len(rigid_costs)))
        self.assertLess(sum(perm_ratios) / len(perm_ratios), 0.85)

        g_l2 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        cag = pt_objectives.prioritized_dual_layer_cagrad(
            torch.tensor([[-2.0, 1.0, 0.0], [-1.5, -0.5, 0.5]], dtype=torch.float64), g_l2, w_l2=1.5
        )
        self.assertGreaterEqual(cag.inner_atk_l2, 1.5 - 1e-12)


if __name__ == "__main__":
    unittest.main()
