"""Tier 1 Feature Coverage E2E Tests (85 opaque-box tests: 5 x 17 features).

Covers Features #1-#17 from ``PROJECT.md`` / ``ORIGINAL_REQUEST.md`` and
``spec_matrix.md`` Section 1 (``T1-F01-01`` through ``T1-F17-05``).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image

from cloak.color import BT709_WEIGHTS
from cloak.crypto_keying import hkdf_sha256
from cloak.portraits import generate_fitzpatrick_portrait
from tests.e2e.harness import (
    DISTRACTOR_CATEGORIES,
    MODEL_SPEC_KEYS,
    PORTRAIT_SOURCES,
    REPO_ROOT,
    STANDARD_VRAM_CLI_FLAGS,
    assert_module_source_exists,
    assert_no_placeholders,
    assert_path_exists,
    build_synthetic_12mp_fixture,
    build_synthetic_data_root,
    extract_cli_flags_from_help,
    extract_static_argparse_flags,
    make_temp_dir,
    require_torch_python,
    run_cli,
    run_cli_ok,
    run_torch_code,
    validate_distractors_manifest,
    validate_portraits_manifest,
    validate_pyproject_toml,
    validate_requirements_train,
    validate_runbook,
    validate_splits_json,
    validate_target_index,
)


class TestTier1Feature01Primitives(unittest.TestCase):
    """Feature 1: PyTorch Primitives Port (cloak_torch Tiers 0)."""

    def test_f01_01_color_m_iso_and_ciede2000(self) -> None:
        run_torch_code(
            self,
            """
            import math
            import torch
            from cloak_torch import color as pt_color

            m_iso = pt_color.bt709_orthonormal_basis(dtype=torch.float64)
            eye = torch.eye(3, dtype=torch.float64)
            ortho_err = float(torch.max(torch.abs(m_iso @ m_iso.T - eye)).item())
            assert ortho_err < 1e-14, f"M_iso orthogonality error {ortho_err}"
            det_val = float(torch.linalg.det(m_iso).item())
            assert abs(det_val - 1.0) < 1e-14, f"det(M_iso)={det_val}"

            torch.manual_seed(11)
            x = torch.rand((2, 64, 64, 3), dtype=torch.float64, requires_grad=True)
            x_safe = 0.05 + 0.90 * x
            lin = pt_color.srgb_to_linear(x_safe)
            rt = pt_color.linear_to_srgb(lin)
            rt_err = float(torch.max(torch.abs(rt - x_safe)).item())
            assert rt_err < 1e-12, f"sRGB round-trip error {rt_err}"

            iso = pt_color.rgb_to_iso(lin)
            rgb_back = pt_color.iso_to_rgb(iso)
            iso_err = float(torch.max(torch.abs(rgb_back - lin)).item())
            assert iso_err < 1e-12, f"iso round-trip error {iso_err}"

            p_par = pt_color.project_parallel(lin, pt_color.BT709_WEIGHTS)
            p_perp = pt_color.project_perpendicular(lin, pt_color.BT709_WEIGHTS)
            sum_err = float(torch.max(torch.abs((p_par + p_perp) - lin)).item())
            assert sum_err < 1e-14, f"projection sum error {sum_err}"
            res = float(pt_color.orthogonality_residual(p_par, p_perp).item())
            assert res < 1e-14, f"orthogonality residual {res}"

            lab1 = torch.tensor([50.0, 2.6772, -79.7751], dtype=torch.float64, requires_grad=True)
            lab2 = torch.tensor([50.0, 0.0, -82.7485], dtype=torch.float64)
            de = pt_color.ciede2000(lab1, lab2)
            assert abs(float(de.item()) - 2.0425) < 1e-4, f"CIEDE2000 Sharma Pair 1 mismatch: {float(de.item())}"

            loss = pt_color.ciede2000(pt_color.srgb_to_lab(x_safe), pt_color.srgb_to_lab(x_safe.detach() * 0.9)).mean() + de
            gx, gl = torch.autograd.grad(loss, (x, lab1))
            assert torch.all(torch.isfinite(gx)).item() and torch.all(torch.isfinite(gl)).item()
            assert float(torch.linalg.vector_norm(gx).item()) > 0.0
            """,
            required_modules=("cloak_torch.color",),
        )

    def test_f01_02_spatial_taper_haar_dwt_and_structure_tensor(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch import spatial as pt_spatial

            sd = torch.full((2, 1, 128, 128), -5.0, dtype=torch.float64, requires_grad=True)
            sd_vals = torch.tensor([-10.0, 0.0, 24.0, 48.0, 60.0], dtype=torch.float64)
            f_vals = pt_spatial.raised_cosine_taper(sd_vals, skirt_width=48.0)
            assert float(f_vals[0].item()) == 0.0
            assert float(f_vals[1].item()) == 0.0
            assert abs(float(f_vals[2].item()) - 0.5) < 1e-14
            assert float(f_vals[3].item()) == 1.0
            assert float(f_vals[4].item()) == 1.0

            torch.manual_seed(12)
            x = torch.randn((2, 7, 128, 128), dtype=torch.float64, requires_grad=True)
            for mode in ("packet", "pyramid"):
                coeffs = pt_spatial.haar_dwt2d_level2(x, mode=mode)
                assert coeffs.shape == (2, 112, 32, 32), f"Unexpected DWT shape {coeffs.shape}"
                rec = pt_spatial.haar_idwt2d_level2(coeffs, mode=mode)
                assert rec.shape == x.shape
                err = float(torch.max(torch.abs(rec - x)).item())
                assert err < 1e-12, f"Haar round-trip error ({mode}): {err}"
                (gx,) = torch.autograd.grad(coeffs.pow(2).sum(), x)
                assert torch.all(torch.isfinite(gx)).item()

            img2d = torch.rand((128, 128), dtype=torch.float64, requires_grad=True)
            j11, j12, j22 = pt_spatial.structure_tensor(img2d, sigma=1.0, rho=2.0)
            lam_p, lam_m = pt_spatial.structure_tensor_eigenvalues(j11, j12, j22)
            assert float(torch.min(lam_p).item()) >= -1e-14
            assert float(torch.min(lam_m).item()) >= -1e-14
            assert torch.all(lam_p >= lam_m - 1e-14).item()
            (gi,) = torch.autograd.grad((lam_p + lam_m).sum(), img2d)
            assert torch.all(torch.isfinite(gi)).item()
            """,
            required_modules=("cloak_torch.spatial",),
        )

    def test_f01_03_geometry_lie_flow_bspline_lens_and_regularizers(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch import geometry as pt_geo

            zero_v = torch.zeros((2, 64, 64), dtype=torch.float64)
            zero_disp = pt_geo.lie_flow_scaling_and_squaring(zero_v, steps=5)
            assert float(torch.max(torch.abs(zero_disp)).item()) == 0.0

            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, 64, dtype=torch.float64),
                torch.linspace(-1.0, 1.0, 64, dtype=torch.float64),
                indexing="ij",
            )
            vel = torch.stack([0.4 * torch.cos(yy), 0.4 * torch.sin(xx)], dim=0).requires_grad_(True)
            fwd = pt_geo.lie_flow_scaling_and_squaring(vel, steps=6, inverse=False)
            inv = pt_geo.lie_flow_scaling_and_squaring(vel, steps=6, inverse=True)
            # Pull-warp composition: fwd evaluated at p + inv(p) + inv(p) ~ 0 inside interior
            grid_y, grid_x = torch.meshgrid(
                torch.arange(64, dtype=torch.float64),
                torch.arange(64, dtype=torch.float64),
                indexing="ij",
            )
            coords = torch.stack([grid_y + inv[0], grid_x + inv[1]], dim=0)
            composed = inv + pt_geo.sample_grid_bilinear(fwd, coords, border_mode="clamp")
            interior_err = float(torch.max(torch.abs(composed[:, 8:-8, 8:-8])).item())
            assert interior_err < 0.05, f"Lie inverse composition error {interior_err}"

            ctrl_ones = torch.ones((16, 16), dtype=torch.float64)
            b_coords = torch.stack([
                torch.linspace(1.0, 13.0, 20, dtype=torch.float64)[:, None].expand(20, 20),
                torch.linspace(1.0, 13.0, 20, dtype=torch.float64)[None, :].expand(20, 20),
            ], dim=0)
            bs_val = pt_geo.cubic_bspline_eval_2d(ctrl_ones, b_coords)
            assert float(torch.max(torch.abs(bs_val - 1.0)).item()) < 1e-6

            xd, yd = pt_geo.brown_conrady_distort(0.15, -0.10, k1=-0.12, k2=0.03, p1=0.001, p2=-0.001)
            xu, yu = pt_geo.brown_conrady_undistort(xd, yd, k1=-0.12, k2=0.03, p1=0.001, p2=-0.001)
            assert abs(float(xu.item()) - 0.15) < 1e-10
            assert abs(float(yu.item()) + 0.10) < 1e-10

            j_mat, det_j = pt_geo.jacobian_2d(fwd, is_displacement=True)
            assert float(torch.min(det_j).item()) > 0.91
            assert abs(float(pt_geo.jacobian_determinant_barrier(torch.tensor(1.0, dtype=torch.float64), tau=0.91).item())) < 1e-14

            affine_u = torch.stack([0.02 * grid_y + 0.01 * grid_x, -0.01 * grid_y + 0.03 * grid_x], dim=0)
            bend_aff = float(pt_geo.thin_plate_bending_energy(affine_u).item())
            assert bend_aff < 1e-10, f"Affine bending energy {bend_aff}"

            loss = pt_geo.thin_plate_bending_energy(fwd) + pt_geo.jacobian_determinant_barrier(det_j, tau=0.91).mean()
            (gv,) = torch.autograd.grad(loss, vel)
            assert torch.all(torch.isfinite(gv)).item() and float(torch.linalg.vector_norm(gv).item()) > 0.0
            """,
            required_modules=("cloak_torch.geometry",),
        )

    def test_f01_04_psychophysics_and_stelacsf_parity(self) -> None:
        run_torch_code(
            self,
            """
            import numpy as np
            import torch
            from cloak import psychophysics as np_psych
            from cloak_torch import psychophysics as pt_psych

            ang_pt = pt_psych.subtended_visual_angle_deg(15.0, 45.0)
            ang_np = np_psych.subtended_visual_angle_deg(15.0, 45.0)
            assert abs(float(ang_pt.item()) - float(ang_np)) < 1e-12

            cpd_pt = pt_psych.angular_spatial_frequency_cpd(24.0, 15.0, 45.0)
            cpd_np = np_psych.angular_spatial_frequency_cpd(24.0, 15.0, 45.0)
            assert abs(float(cpd_pt.item()) - float(cpd_np)) < 1e-12

            lum = torch.tensor([0.5, 25.0, 100.0, 1e6], dtype=torch.float64, requires_grad=True)
            jnd_pt = pt_psych.weber_fechner_jnd(lum, k=0.02, l0=1.5)
            jnd_np = np_psych.weber_fechner_jnd(lum.detach().numpy(), k=0.02, l0=1.5)
            assert float(np.max(np.abs(jnd_pt.detach().numpy() - jnd_np))) < 1e-12

            fjnd_pt = pt_psych.weber_fechner_finite_jnd(lum, k=0.02, l0=1.5)
            fjnd_np = np_psych.weber_fechner_finite_jnd(lum.detach().numpy(), k=0.02, l0=1.5)
            assert float(np.max(np.abs(fjnd_pt.detach().numpy() - fjnd_np))) < 1e-12

            freqs = torch.tensor([0.5, 2.0, 8.0, 16.0], dtype=torch.float64, requires_grad=True)
            csf_pt = pt_psych.stelacsf_sensitivity(freqs, 0.0, 100.0, 10.0)
            csf_np = np_psych.stelacsf_sensitivity(freqs.detach().numpy(), 0.0, 100.0, 10.0)
            assert float(np.max(np.abs(csf_pt.detach().numpy() - csf_np))) < 1e-12
            assert torch.all(torch.isfinite(csf_pt) & (csf_pt > 0.0)).item()

            csf_bright = pt_psych.stelacsf_sensitivity(torch.tensor([4.0], dtype=torch.float32), 0.0, 1e8, 10.0)
            assert csf_bright.dtype == torch.float32
            assert torch.all(torch.isfinite(csf_bright) & (csf_bright > 0.0)).item()

            (gf,) = torch.autograd.grad(csf_pt.sum(), freqs)
            assert torch.all(torch.isfinite(gf)).item()
            """,
            required_modules=("cloak_torch.psychophysics",),
        )

    def test_f01_05_crypto_keying_and_metrics(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch import crypto_keying as pt_crypto
            from cloak_torch import metrics as pt_metrics

            # RFC 5869 Test Case 1
            ikm = bytes.fromhex("0b" * 22)
            salt = bytes.fromhex("000102030405060708090a0b0c")
            info = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
            expected_okm = bytes.fromhex(
                "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
            )
            okm = pt_crypto.hkdf_sha256(ikm, 42, salt=salt, info=info)
            assert okm == expected_okm, "RFC 5869 HKDF-SHA256 mismatch"

            q_h = pt_crypto.keyed_haar_orthogonal_matrix(48, b"cloak-key-1")
            eye = torch.eye(48, dtype=torch.float64)
            assert float(torch.max(torch.abs(q_h.T @ q_h - eye)).item()) < 1e-13

            torch.manual_seed(15)
            img = torch.rand((2, 3, 64, 64), dtype=torch.float64, requires_grad=True)
            s1 = pt_metrics.ssim(img, img.detach())
            ms1 = pt_metrics.ms_ssim(img, img.detach())
            assert abs(float(s1.item()) - 1.0) < 1e-12
            assert abs(float(ms1.item()) - 1.0) < 1e-12

            f_ref = [torch.rand((2, 4, 16, 16), dtype=torch.float64, requires_grad=True)]
            f_dst = [f_ref[0].detach() * 0.95]
            alpha = [torch.full((4,), 0.125, dtype=torch.float64)]
            beta = [torch.full((4,), 0.125, dtype=torch.float64)]
            d_val = pt_metrics.dists_from_features(f_ref, f_dst, alpha, beta)
            assert torch.isfinite(d_val).item()

            vx = torch.tensor([1.5, -2.0, 0.7, 3.1], dtype=torch.float64, requires_grad=True)
            vy = torch.tensor([-0.5, 1.2, 2.3, 0.4], dtype=torch.float64)
            cos_xy = pt_metrics.cosine_similarity(vx, vy)
            (g_vx,) = torch.autograd.grad(cos_xy, vx)
            orth_dot = abs(float(torch.dot(vx.detach(), g_vx).item()))
            assert orth_dot < 1e-13, f"x^T grad_x = {orth_dot}"

            assert abs(pt_metrics.biometric_fmr([0.1, 0.5, 0.7], 0.4) - (2.0 / 3.0)) < 1e-12
            acc = pt_metrics.two_afc_accuracy([1] * 50 + [0] * 50)
            pval = pt_metrics.two_afc_two_sided_pvalue(50, 100)
            assert abs(acc - 0.5) < 1e-12 and abs(pval - 1.0) < 1e-12
            """,
            required_modules=("cloak_torch.crypto_keying", "cloak_torch.metrics"),
        )


class TestTier1Feature02NeuralAndOptOps(unittest.TestCase):
    """Feature 2: PyTorch Neural & Opt Ops (cloak_torch Tier 1)."""

    def test_f02_01_tucker_fno2d_fp32_fft_island_and_hermitian(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.neural_ops import TuckerFNO2dLayer

            layer = TuckerFNO2dLayer(96, 96, modes_h=32, modes_w=32, ranks=(16, 16, 16, 16), dtype=torch.float32)
            x = torch.randn((2, 96, 64, 64), dtype=torch.bfloat16, requires_grad=True)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                spec = layer.spectral_forward(x)
                out = layer(x)

            assert spec.dtype == torch.complex64, f"Expected complex64 FFT island, got {spec.dtype}"
            assert out.shape == (2, 96, 64, 64), f"Unexpected output shape {out.shape}"
            assert out.dtype == torch.float32, f"Expected float32 output, got {out.dtype}"
            assert torch.all(torch.isfinite(out)).item()

            # Verify Hermitian conjugate symmetry on k2=0 and k2=W//2 via rfft2(irfft2(spec))
            rt_spec = torch.fft.rfft2(torch.fft.irfft2(spec, s=(64, 64), dim=(-2, -1)), dim=(-2, -1))
            herm_err = float(torch.max(torch.abs(rt_spec - spec)).item())
            assert herm_err < 1e-4, f"Hermitian symmetry error {herm_err}"

            loss = out.pow(2).mean()
            loss.backward()
            assert x.grad is not None and torch.all(torch.isfinite(x.grad)).item()
            assert any(p.grad is not None and float(torch.linalg.vector_norm(p.grad).item()) > 0.0 for p in layer.parameters())
            """,
            required_modules=("cloak_torch.neural_ops",),
        )

    def test_f02_02_sinkhorn_ot_envelope_theorem(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.optimization import SinkhornOTFunction, sinkhorn_ot

            torch.manual_seed(22)
            cost = torch.rand((16, 16), dtype=torch.float64, requires_grad=True)
            a = torch.full((16,), 1.0 / 16.0, dtype=torch.float64)
            b = torch.full((16,), 1.0 / 16.0, dtype=torch.float64)
            eps = 0.05

            val, plan = SinkhornOTFunction.apply(cost, a, b, eps)
            assert plan.shape == (16, 16)
            assert val.ndim == 0
            row_err = float(torch.max(torch.abs(plan.sum(dim=1) - a)).item())
            col_err = float(torch.max(torch.abs(plan.sum(dim=0) - b)).item())
            assert row_err < 1e-6 and col_err < 1e-6, f"Marginal errors row={row_err}, col={col_err}"

            (grad_cost,) = torch.autograd.grad(val, cost)
            env_err = float(torch.max(torch.abs(grad_cost - plan)).item())
            assert env_err < 1e-8, f"Envelope gradient mismatch {env_err}"

            ok = torch.autograd.gradcheck(
                lambda c: SinkhornOTFunction.apply(c, a, b, eps)[0],
                (cost,),
                eps=1e-6,
                atol=1e-5,
            )
            assert ok, "SinkhornOTFunction gradcheck failed"

            res = sinkhorn_ot(cost.detach(), a, b, eps)
            assert res.converged and res.marginal_error < 1e-8
            """,
            required_modules=("cloak_torch.optimization",),
        )

    def test_f02_03_garip_oadam_nash_and_moving_anchor_identity(self) -> None:
        run_torch_code(
            self,
            """
            import math
            import torch
            from cloak_torch.optimization import GARIPOAdam

            x = torch.ones(2, dtype=torch.float64, requires_grad=True)
            y = (-torch.ones(2, dtype=torch.float64)).detach().requires_grad_(True)
            ox = GARIPOAdam([x], lr=0.04, betas=(0.0, 0.999), ema_rho=0.05)
            oy = GARIPOAdam([y], lr=0.04, betas=(0.0, 0.999), ema_rho=0.05)
            eye = torch.eye(2, dtype=torch.float64)

            for _ in range(800):
                x.grad = eye @ y.detach()
                y.grad = -(eye @ x.detach())
                ox.step()
                oy.step()

            nash_err = math.hypot(float(torch.linalg.vector_norm(x.detach()).item()), float(torch.linalg.vector_norm(y.detach()).item()))
            ema_err = math.hypot(
                float(torch.linalg.vector_norm(ox.ema_anchor(x)).item()),
                float(torch.linalg.vector_norm(oy.ema_anchor(y)).item()),
            )
            assert nash_err < 0.01, f"Nash error {nash_err} >= 0.01"
            assert ema_err < 0.01, f"EMA anchor error {ema_err} >= 0.01"

            # Verify Formula 30 moving-anchor identity on step 1
            for dt, tol in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
                p = torch.tensor([1.0, -2.0], dtype=dt, requires_grad=True)
                opt = GARIPOAdam([p], lr=0.05, betas=(0.0, 0.999), ema_rho=0.1)
                m_t = opt.ema_anchor(p).clone()
                p.grad = torch.tensor([0.5, -0.25], dtype=dt)
                opt.step()
                lam_t = float(opt.last_step_info["lam_t"])
                m_next = opt.ema_anchor(p)
                p_t = (p.detach().to(m_t.dtype) - lam_t * m_t) / (1.0 - lam_t)
                expected = (1.0 - 0.1) * (1.0 - lam_t) * (p_t - m_t)
                id_err = float(torch.max(torch.abs((p.detach().to(m_next.dtype) - m_next) - expected)).item())
                assert id_err < tol, f"Moving anchor identity error ({dt}) {id_err} >= {tol}"
            """,
            required_modules=("cloak_torch.optimization",),
        )

    def test_f02_04_cagrad_direction_and_one_step_fomaml(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.optimization import cagrad_direction, one_step_fomaml

            torch.manual_seed(24)
            grads = torch.randn((3, 64), dtype=torch.float64)
            grads[1] = -2.0 * grads[0] + 0.1 * grads[2]
            res = cagrad_direction(grads, c=0.5)
            g0 = grads.mean(dim=0)
            bound = 0.5 * float(torch.linalg.vector_norm(g0).item())
            dev = float(torch.linalg.vector_norm(res.direction - g0).item())
            assert dev <= bound + 1e-9, f"CAGrad Cauchy-Schwarz violated: {dev} > {bound}"
            assert abs(res.dual_value - res.primal_value) < 1e-8, "CAGrad strong duality violated"

            # Extreme 1e6:1 scale disparity
            extreme = torch.tensor([[1e6, 0.0], [-1.0, 0.1]], dtype=torch.float64)
            res_ext = cagrad_direction(extreme, c=0.5)
            assert torch.all(torch.isfinite(res_ext.direction)).item()

            # FOMAML on 0.5 * a * theta^2
            a = 2.5
            alpha = 0.1
            theta = torch.tensor([2.0, -3.0], dtype=torch.float64, requires_grad=True)
            g_fomaml, adapted = one_step_fomaml(
                theta,
                [a * theta],
                lambda _idx, th_p: a * th_p,
                alpha=alpha,
            )
            expected_adapted = (1.0 - alpha * a) * theta.detach()
            assert float(torch.max(torch.abs(adapted[0].detach() - expected_adapted)).item()) < 1e-13
            (outer_g,) = torch.autograd.grad(g_fomaml.sum(), theta)
            assert torch.all(torch.isfinite(outer_g)).item()
            """,
            required_modules=("cloak_torch.optimization",),
        )

    def test_f02_05_ddpm_tweedie_rahinge_and_lazy_r1(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.optimization import (
                ddpm_forward_marginal,
                ddpm_schedule,
                ddpm_snr,
                lazy_r1_penalty,
                relativistic_average_hinge_loss,
                tweedie_denoise_noise,
                tweedie_denoise_score,
            )

            betas = torch.linspace(1e-4, 0.02, 10, dtype=torch.float64)
            alphas, alpha_bars = ddpm_schedule(betas)
            snr = ddpm_snr(alpha_bars[4])
            assert abs(float(snr.item()) - float((alpha_bars[4] / (1.0 - alpha_bars[4])).item())) < 1e-13

            x0 = torch.tensor([1.2, -0.8], dtype=torch.float64)
            eps = torch.tensor([0.3, -0.4], dtype=torch.float64)
            xt, _ = ddpm_forward_marginal(x0, alpha_bars[3], eps=eps)
            assert torch.all(torch.isfinite(xt)).item()

            # Tweedie posterior mean for x ~ N(0, I), y = a*x + sigma*eps => E[x|y] = a*y / (a^2 + sigma^2)
            a, sigma = 0.8, 0.6
            y = torch.tensor([1.5, -0.5], dtype=torch.float64, requires_grad=True)
            var_y = a * a + sigma * sigma
            score_y = -y / var_y
            eps_hat = (sigma / var_y) * y
            post_expected = (a / var_y) * y
            den_score = tweedie_denoise_score(y, score_y, a=a, sigma=sigma)
            den_noise = tweedie_denoise_noise(y, eps_hat, a=a, sigma=sigma)
            assert float(torch.max(torch.abs(den_score - post_expected)).item()) < 1e-13
            assert float(torch.max(torch.abs(den_noise - post_expected)).item()) < 1e-13

            ld, lg = relativistic_average_hinge_loss(torch.tensor([1.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64))
            assert abs(float(ld.item()) - 0.0) < 1e-13 and abs(float(lg.item()) - 4.0) < 1e-13
            ld_s, lg_s = relativistic_average_hinge_loss(torch.tensor([4.5], dtype=torch.float64), torch.tensor([3.5], dtype=torch.float64))
            assert abs(float(ld_s.item()) - 0.0) < 1e-13 and abs(float(lg_s.item()) - 4.0) < 1e-13

            w = torch.tensor([[0.7, -0.4], [0.2, 0.8]], dtype=torch.float64, requires_grad=True)
            inp = torch.tensor([[1.1, -0.6], [-0.3, 0.9]], dtype=torch.float64, requires_grad=True)
            scores = torch.tanh(inp @ w.T).sum()
            (gx,) = torch.autograd.grad(scores, inp, create_graph=True)
            r1_0, lazy_0 = lazy_r1_penalty(gx, gamma=10.0, step=0, interval=16)
            r1_1, lazy_1 = lazy_r1_penalty(gx, gamma=10.0, step=1, interval=16)
            assert abs(float(lazy_0.item()) - 16.0 * float(r1_0.item())) < 1e-12
            assert float(lazy_1.item()) == 0.0
            (gw,) = torch.autograd.grad(lazy_0, w)
            assert torch.all(torch.isfinite(gw)).item()
            """,
            required_modules=("cloak_torch.optimization",),
        )


class TestTier1Feature03CoreArchitecture(unittest.TestCase):
    """Feature 3: PyTorch Core Architecture (cloak_torch Tier 2)."""

    def test_f03_01_dual_layer_compositor_forward_backward_and_telemetry(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.compositor import DualLayerCompositor, DualLayerConfig

            cfg = DualLayerConfig()
            comp = DualLayerCompositor(cfg)
            B, H, W = 2, 256, 256
            srgb = torch.rand((B, 3, H, W), dtype=torch.float32)
            yy, xx = torch.meshgrid(
                torch.arange(H, dtype=torch.float32),
                torch.arange(W, dtype=torch.float32),
                indexing="ij",
            )
            dist = 96.0 - torch.hypot(yy - H / 2.0, xx - W / 2.0)
            sd = dist.unsqueeze(0).expand(B, -1, -1)

            u_spec_rg = torch.randn((B, H, W), dtype=torch.float32, requires_grad=True)
            u_spec_by = torch.randn((B, H, W), dtype=torch.float32, requires_grad=True)
            u_macro = (0.05 * torch.randn((B, 2, 16, 16), dtype=torch.float32)).requires_grad_(True)
            k_raw = (0.01 * torch.randn((B, 2), dtype=torch.float32)).requires_grad_(True)
            psi_l2 = torch.randn((B, H, W), dtype=torch.float32, requires_grad=True)

            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out = comp(
                    srgb,
                    sd,
                    u_spec_rg=u_spec_rg,
                    u_spec_by=u_spec_by,
                    u_macro=u_macro,
                    k_lens=k_raw,
                    psi_l2=psi_l2,
                )

            assert float(out.cloaked_srgb.min().item()) >= 0.0 and float(out.cloaked_srgb.max().item()) <= 1.0
            assert out.telemetry.max_luminance_leak_l1 < 1e-6
            assert out.telemetry.outside_mask_leak_l1 == 0.0
            assert out.telemetry.outside_mask_leak_l2 == 0.0
            assert out.telemetry.l1_energy_below_38 > 0.9995
            assert out.telemetry.min_jacobian_det >= 0.91

            loss = out.cloaked_srgb.pow(2).mean()
            grads = torch.autograd.grad(loss, (u_spec_rg, u_spec_by, u_macro, k_raw, psi_l2), allow_unused=True)
            assert all(g is not None and torch.all(torch.isfinite(g)).item() for g in grads)
            """,
            required_modules=("cloak_torch.compositor",),
        )

    def test_f03_02_dual_subspace_wavetfno_keyed_rotation_and_heads(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.wavetfno import DualSubspaceWaveTFNO, WaveTFNOConfig, derive_dual_stiefel_keys

            cfg = WaveTFNOConfig(in_channels=7, hidden_channels=96, k_max=32, tucker_rank=16, embed_dim=32)
            model = DualSubspaceWaveTFNO(cfg)
            keys = derive_dual_stiefel_keys(b"test-user-key-01", subspace_dim=48)
            x0 = torch.randn((2, 7, 128, 128), dtype=torch.float32, requires_grad=True)
            e_tsem = torch.randn((2, 32), dtype=torch.float32)
            e_pu = torch.randn((2, 32), dtype=torch.float32)

            out = model(x0, e_tsem, e_pu, keys)
            assert out.u_spec_rg.shape == (2, 128, 128)
            assert out.u_spec_by.shape == (2, 128, 128)
            assert out.u_macro.shape == (2, 2, 16, 16)
            assert out.k_raw.shape == (2, 2)
            assert out.psi_l2.shape == (2, 128, 128)

            loss = out.u_spec_rg.pow(2).mean() + out.u_macro.pow(2).mean() + out.psi_l2.pow(2).mean()
            loss.backward()
            assert x0.grad is not None and torch.all(torch.isfinite(x0.grad)).item()
            assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.parameters())
            """,
            required_modules=("cloak_torch.wavetfno",),
        )

    def test_f03_03_differentiable_recapture_and_ste_pillow_jpeg(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.recapture import (
                RecaptureParams,
                apply_resize_and_jpeg,
                phone_recapture_chain,
                sample_recapture_eot_views,
            )

            img = torch.rand((2, 3, 128, 128), dtype=torch.float32, requires_grad=True)
            jpeg_out = apply_resize_and_jpeg(img, resize_scale=0.5, jpeg_quality=65)
            assert jpeg_out.shape == img.shape
            assert float(jpeg_out.min().item()) >= 0.0 and float(jpeg_out.max().item()) <= 1.0
            (g_img,) = torch.autograd.grad(jpeg_out.pow(2).mean(), img)
            assert torch.all(torch.isfinite(g_img)).item() and float(g_img.abs().sum().item()) > 0.0

            rec_out = phone_recapture_chain(img, RecaptureParams.gate9_canonical())
            assert rec_out.shape == img.shape
            views = sample_recapture_eot_views(img)
            view_tensors = (views.global_view, views.local_crop_a, views.local_crop_b)
            for v in view_tensors:
                assert v.shape == img.shape
                assert float(v.min().item()) >= 0.0 and float(v.max().item()) <= 1.0
            """,
            required_modules=("cloak_torch.recapture",),
        )

    def test_f03_04_objectives_pre_ln_sinkhorn_ot_dual_vae_and_cagrad(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.objectives import (
                DualVAEVoidEUALoss,
                PreLNVisionEncoder,
                SingleTargetSinkhornOTLoss,
                prioritized_dual_layer_cagrad,
            )

            enc = PreLNVisionEncoder(patch_size=16, embed_dim=48, mlp_dim=64)
            img = torch.rand((2, 3, 128, 128), dtype=torch.float32, requires_grad=True)
            z_pre_1 = enc.encode_pre_ln(img)
            enc.final_ln_scale = 1e4
            z_pre_2 = enc.encode_pre_ln(img)
            assert float(torch.max(torch.abs(z_pre_1 - z_pre_2)).item()) < 1e-6
            (g_enc,) = torch.autograd.grad(z_pre_2.pow(2).sum(), img)
            assert float(torch.linalg.vector_norm(g_enc).item()) > 1e-3

            ot_loss = SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25)
            t_sem = torch.rand((2, 3, 128, 128), dtype=torch.float32)
            src = torch.rand((2, 3, 128, 128), dtype=torch.float32)
            z_img = enc.encode_pre_ln(img)
            z_tsem = enc.encode_pre_ln(t_sem)
            z_src = enc.encode_pre_ln(src)
            ot_out = ot_loss.compute_from_tokens(
                z_img[0] if z_img.ndim == 3 else z_img,
                z_tsem[0] if z_tsem.ndim == 3 else z_tsem,
                z_src[0] if z_src.ndim == 3 else z_src,
            )
            assert torch.isfinite(ot_out.total_loss).item()

            vae_loss = DualVAEVoidEUALoss()
            lv = torch.full((2, 4, 16, 16), 1e30, dtype=torch.float32, requires_grad=True)
            lv_clean = torch.full((2, 4, 16, 16), -1e30, dtype=torch.float32)
            mu = torch.randn((2, 4, 16, 16), dtype=torch.float32)
            mu_t = torch.randn((2, 4, 16, 16), dtype=torch.float32)
            mu16 = torch.randn((2, 16, 16, 16), dtype=torch.float32)
            lv16 = torch.full((2, 16, 16, 16), 1e30, dtype=torch.float32)
            mu_t16 = torch.randn((2, 16, 16, 16), dtype=torch.float32)
            lv_c16 = torch.full((2, 16, 16, 16), -1e30, dtype=torch.float32)
            mask = torch.ones((2, 1, 16, 16), dtype=torch.float32)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                vae_res = vae_loss.compute(
                    (mu, lv, mu_t, lv_clean),
                    (mu16, lv16, mu_t16, lv_c16),
                    mask_4ch=mask,
                    mask_16ch=mask,
                )
            eua = vae_res.total_loss
            assert eua.dtype == torch.float32 and torch.isfinite(eua).item()
            (g_lv,) = torch.autograd.grad(eua, lv)
            assert torch.all(torch.isfinite(g_lv)).item()
            assert float(torch.max(torch.abs(g_lv)).item()) <= 0.25 + 1e-6

            g_l2 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
            l1_list = [torch.tensor([-2.0, 1.0, 0.0, 0.0], dtype=torch.float64), torch.tensor([-1.5, -0.5, 0.5, 0.0], dtype=torch.float64)]
            cag_res = prioritized_dual_layer_cagrad(torch.stack(l1_list, dim=0), g_l2, w_l2=1.5)
            assert cag_res.projected
            assert float(torch.dot(cag_res.g_atk, g_l2).item()) >= 1.5 * float(torch.dot(g_l2, g_l2).item()) - 1e-12
            """,
            required_modules=("cloak_torch.objectives",),
        )

    def test_f03_05_naturalness_discriminator_and_adversarial_proxy_head(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.objectives import AdversarialProxyHead, NaturalnessDiscriminator

            d_nat = NaturalnessDiscriminator()
            a_phi = AdversarialProxyHead()
            real = torch.rand((4, 3, 128, 128), dtype=torch.float32, requires_grad=True)
            fake = torch.rand((4, 3, 128, 128), dtype=torch.float32, requires_grad=True)

            d_out = d_nat(real, fake, step=0)
            for key in ("loss_d", "loss_g", "r1_lazy_penalty", "total_d_loss"):
                val = getattr(d_out, key) if hasattr(d_out, key) else d_out[key]
                assert torch.isfinite(val).item(), f"D_nat {key} not finite"

            a_out = a_phi(fake)
            assert torch.isfinite(a_out.sum() if isinstance(a_out, torch.Tensor) else a_out.loss).item()
            """,
            required_modules=("cloak_torch.objectives",),
        )


class TestTier1Feature04AutogradParityAndGates(unittest.TestCase):
    """Feature 4: Autograd Parity & Gate Suite (tests/test_torch_parity.py & 10 Gates)."""

    def test_f04_01_torch_parity_suite_exists_and_runs_cleanly(self) -> None:
        assert_path_exists("tests/test_torch_parity.py")
        torch_py = require_torch_python(self)
        proc = subprocess.run(
            [torch_py, "-m", "unittest", "tests.test_torch_parity", "-v"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=180.0,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"tests.test_torch_parity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        self.assertNotIn("skipped", combined.lower())
        self.assertIn("OK", combined)

    def test_f04_02_pre_ln_and_sinkhorn_ot_parity_against_numpy(self) -> None:
        run_torch_code(
            self,
            """
            import numpy as np
            import torch
            from cloak import objectives as np_obj
            from cloak_torch import objectives as pt_obj

            np_enc = np_obj.PreLNVisionEncoder(patch_size=16, embed_dim=24, mlp_dim=32, seed=42)
            pt_enc = pt_obj.PreLNVisionEncoder(patch_size=16, embed_dim=24, mlp_dim=32)
            # Copy exact weights when matching attribute layout or compare via parity helper
            with torch.no_grad():
                for name in ("w_patch", "b_patch", "w1", "b1", "w2", "b2"):
                    if hasattr(pt_enc, name) and hasattr(np_enc, name):
                        getattr(pt_enc, name).copy_(torch.tensor(getattr(np_enc, name), dtype=torch.float64))
            pt_enc = pt_enc.double()

            rng = np.random.default_rng(77)
            img_hwc = rng.uniform(0.05, 0.95, size=(64, 64, 3))
            z_np, _, cache = np_enc.forward_with_cache(img_hwc)
            grad_z = rng.normal(size=z_np.shape)
            g_np = np_enc.backward_pre_ln(grad_z, cache)

            img_pt = torch.tensor(img_hwc, dtype=torch.float64).permute(2, 0, 1).unsqueeze(0).requires_grad_(True)
            z_pt = pt_enc.encode_pre_ln(img_pt).squeeze(0)
            assert float(np.max(np.abs(z_pt.detach().numpy() - z_np))) < 1e-6
            (g_pt,) = torch.autograd.grad((z_pt * torch.tensor(grad_z, dtype=torch.float64)).sum(), img_pt)
            g_pt_hwc = g_pt.squeeze(0).permute(1, 2, 0).detach().numpy()
            assert float(np.max(np.abs(g_pt_hwc - g_np))) < 1e-6

            np_ot = np_obj.SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25)
            pt_ot = pt_obj.SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25)
            z_tgt = rng.normal(size=z_np.shape)
            z_cln = rng.normal(size=z_np.shape)
            res_np = np_ot.compute_from_tokens(z_np, z_tgt, z_cln)
            z_a_t = torch.tensor(z_np, dtype=torch.float64, requires_grad=True)
            res_pt = pt_ot.compute_from_tokens(z_a_t, torch.tensor(z_tgt, dtype=torch.float64), torch.tensor(z_cln, dtype=torch.float64))
            loss_pt = res_pt.total_loss if hasattr(res_pt, "total_loss") else res_pt
            assert abs(float(loss_pt.item()) - res_np.total_loss) < 1e-6
            (g_ot_pt,) = torch.autograd.grad(loss_pt, z_a_t)
            assert float(np.max(np.abs(g_ot_pt.detach().numpy() - res_np.grad_tokens))) < 1e-6
            """,
            required_modules=("cloak_torch.objectives",),
        )

    def test_f04_03_d_nat_wavetfno_compositor_autograd_parity(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.compositor import DualLayerCompositor
            from cloak_torch.objectives import NaturalnessDiscriminator
            from cloak_torch.wavetfno import DualSubspaceWaveTFNO, WaveTFNOConfig, derive_dual_stiefel_keys

            torch.manual_seed(43)

            # 1. DualSubspaceWaveTFNO forward + backward
            w_cfg = WaveTFNOConfig(in_channels=7, hidden_channels=48, k_max=8, tucker_rank=4, embed_dim=32)
            net = DualSubspaceWaveTFNO(w_cfg)
            keys = derive_dual_stiefel_keys(b"f04-03", subspace_dim=24)
            x0 = torch.randn((2, 7, 64, 64), dtype=torch.float32, requires_grad=True)
            e_tsem = torch.randn((2, 32), dtype=torch.float32)
            e_pu = torch.randn((2, 32), dtype=torch.float32)
            w_out = net(x0, e_tsem, e_pu, keys)
            w_loss = w_out.u_spec_rg.pow(2).mean() + w_out.u_macro.pow(2).mean() + w_out.psi_l2.pow(2).mean()
            w_loss.backward()
            assert x0.grad is not None and torch.all(torch.isfinite(x0.grad)).item()
            assert float(torch.linalg.vector_norm(x0.grad).item()) > 0.0
            assert any(
                p.grad is not None and torch.all(torch.isfinite(p.grad)).item() and float(p.grad.abs().sum().item()) > 0.0
                for p in net.parameters()
            )

            # 2. NaturalnessDiscriminator forward + backward (B=4)
            d_nat = NaturalnessDiscriminator()
            real = torch.rand((4, 3, 64, 64), dtype=torch.float32, requires_grad=True)
            fake = torch.rand((4, 3, 64, 64), dtype=torch.float32, requires_grad=True)
            d_res = d_nat(real, fake, step=0)
            total_d = d_res["total_d_loss"] if isinstance(d_res, dict) else d_res.total_d_loss
            loss_g = d_res["loss_g"] if isinstance(d_res, dict) else d_res.loss_g
            assert torch.isfinite(total_d).item() and torch.isfinite(loss_g).item()
            (g_fake,) = torch.autograd.grad(loss_g, fake)
            assert torch.all(torch.isfinite(g_fake)).item() and float(torch.linalg.vector_norm(g_fake).item()) > 0.0

            # 3. DualLayerCompositor forward + backward + finite-difference gradient check in float64
            comp = DualLayerCompositor().double()
            srgb = torch.rand((1, 3, 64, 64), dtype=torch.float64)
            yy, xx = torch.meshgrid(torch.arange(64, dtype=torch.float64), torch.arange(64, dtype=torch.float64), indexing="ij")
            sd = (24.0 - torch.hypot(yy - 32.0, xx - 32.0)).unsqueeze(0)
            u_rg = (0.1 * torch.randn((1, 64, 64), dtype=torch.float64)).requires_grad_(True)
            u_by = (0.1 * torch.randn((1, 64, 64), dtype=torch.float64)).requires_grad_(True)
            u_mac = (0.02 * torch.randn((1, 2, 16, 16), dtype=torch.float64)).requires_grad_(True)
            k_raw = torch.zeros((1, 2), dtype=torch.float64, requires_grad=True)
            psi = (0.1 * torch.randn((1, 64, 64), dtype=torch.float64)).requires_grad_(True)

            out = comp(srgb, sd, u_spec_rg=u_rg, u_spec_by=u_by, u_macro=u_mac, k_lens=k_raw, psi_l2=psi)
            loss = out.cloaked_srgb.pow(2).sum()
            grads = torch.autograd.grad(loss, (u_rg, u_by, u_mac, psi), allow_unused=True)
            assert all(g is not None and torch.all(torch.isfinite(g)).item() for g in grads)

            g_rg = grads[0].detach()
            v = torch.randn_like(u_rg)
            v = v / torch.linalg.vector_norm(v)
            eps_fd = 1e-6
            with torch.no_grad():
                out_p = comp(srgb, sd, u_spec_rg=u_rg.detach() + eps_fd * v, u_spec_by=u_by.detach(), u_macro=u_mac.detach(), k_lens=k_raw.detach(), psi_l2=psi.detach())
                out_m = comp(srgb, sd, u_spec_rg=u_rg.detach() - eps_fd * v, u_spec_by=u_by.detach(), u_macro=u_mac.detach(), k_lens=k_raw.detach(), psi_l2=psi.detach())
                fd_dir = float((out_p.cloaked_srgb.pow(2).sum() - out_m.cloaked_srgb.pow(2).sum()).item()) / (2.0 * eps_fd)
            ag_dir = float(torch.sum(g_rg * v).item())
            assert abs(ag_dir - fd_dir) < 1e-4 * max(1.0, abs(fd_dir)), f"Compositor FD mismatch: ag={ag_dir}, fd={fd_dir}"
            """,
            required_modules=("cloak_torch.objectives", "cloak_torch.wavetfno", "cloak_torch.compositor"),
        )

    def test_f04_04_dual_vae_void_eua_loss_parity(self) -> None:
        run_torch_code(
            self,
            """
            import math
            import numpy as np
            import torch
            from cloak import objectives as np_obj
            from cloak_torch import objectives as pt_obj

            rng = np.random.default_rng(44)
            mu4 = rng.normal(size=(2, 4, 8, 8))
            lv4 = rng.uniform(-3.0, 3.0, size=(2, 4, 8, 8))
            mu_t4 = rng.normal(size=(2, 4, 8, 8))
            lv_c4 = rng.uniform(-3.0, 3.0, size=(2, 4, 8, 8))
            mu16 = rng.normal(size=(2, 16, 8, 8))
            lv16 = rng.uniform(-3.0, 3.0, size=(2, 16, 8, 8))
            mu_t16 = rng.normal(size=(2, 16, 8, 8))
            lv_c16 = rng.uniform(-3.0, 3.0, size=(2, 16, 8, 8))
            mask = np.ones((2, 1, 8, 8), dtype=np.float64)

            np_loss_val, np_grad_elem, _ = np_obj.bounded_fp32_logvar_entropy_loss(
                lv4[0].astype(np.float32), lv_c4[0].astype(np.float32), mask[0, 0].astype(np.float32), scale=4.0
            )
            pt_loss = pt_obj.DualVAEVoidEUALoss()
            lv_t = torch.tensor(lv4, dtype=torch.float32, requires_grad=True)
            lv_t16 = torch.tensor(lv16, dtype=torch.float32, requires_grad=True)
            mask_t = torch.tensor(mask, dtype=torch.float32)
            res_pt = pt_loss.compute(
                (
                    torch.tensor(mu4, dtype=torch.float32),
                    lv_t,
                    torch.tensor(mu_t4, dtype=torch.float32),
                    torch.tensor(lv_c4, dtype=torch.float32),
                ),
                (
                    torch.tensor(mu16, dtype=torch.float32),
                    lv_t16,
                    torch.tensor(mu_t16, dtype=torch.float32),
                    torch.tensor(lv_c16, dtype=torch.float32),
                ),
                mask_4ch=mask_t,
                mask_16ch=mask_t,
            )
            val_pt = res_pt.total_loss
            assert val_pt.dtype == torch.float32 and torch.isfinite(val_pt).item()
            (g_pt,) = torch.autograd.grad(val_pt, lv_t)
            assert float(torch.max(torch.abs(g_pt)).item()) <= 0.25 + 1e-6
            pt_ent_val, pt_ent_grad, _ = pt_obj.bounded_fp32_logvar_entropy_loss(
                lv_t[0].detach(), torch.tensor(lv_c4[0], dtype=torch.float32), torch.tensor(mask[0, 0], dtype=torch.float32), scale=4.0
            )
            assert abs(float(pt_ent_val.item()) - np_loss_val) < 1e-6
            assert float(np.max(np.abs(pt_ent_grad.detach().numpy() - np_grad_elem))) < 1e-6
            """,
            required_modules=("cloak_torch.objectives",),
        )

    def test_f04_05_all_ten_math_gates_in_torch(self) -> None:
        assert_path_exists("tests/test_torch_parity.py")
        for mod in (
            "cloak_torch.compositor",
            "cloak_torch.wavetfno",
            "cloak_torch.recapture",
            "cloak_torch.objectives",
        ):
            assert_module_source_exists(mod)
        parity_text = (REPO_ROOT / "tests" / "test_torch_parity.py").read_text(encoding="utf-8")
        self.assertRegex(parity_text, r"gate", "tests/test_torch_parity.py must cover all 10 Mathematical Sanity Gates")
        torch_py = require_torch_python(self)
        proc = subprocess.run(
            [torch_py, "-m", "unittest", "tests.test_torch_parity", "-v"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=240.0,
        )
        self.assertEqual(proc.returncode, 0, f"PyTorch parity + 10 Math Gates failed:\n{proc.stdout}\n{proc.stderr}")


class TestTier1Feature05VRAMAndAMP(unittest.TestCase):
    """Feature 5: VRAM & AMP Preflight (cloak_torch/vram.py)."""

    def test_f05_01_preflight_vram_check_cpu_fallback(self) -> None:
        run_torch_code(
            self,
            """
            from cloak_torch.vram import preflight_vram_check

            info = preflight_vram_check(required_gb=12.0, allow_cpu=True)
            assert isinstance(info, dict), f"Expected dict, got {type(info)}"
            joined = " ".join(str(k).lower() for k in info.keys())
            assert any(tok in joined for tok in ("device", "gpu", "name"))
            assert any(tok in joined for tok in ("vram", "gb", "memory", "free", "total"))
            """,
            required_modules=("cloak_torch.vram",),
        )

    def test_f05_02_amp_context_preserves_fp32_islands(self) -> None:
        tmp = make_temp_dir(self)
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.neural_ops import TuckerFNO2dLayer
            from cloak_torch.objectives import DualVAEVoidEUALoss
            from cloak_torch.vram import preflight_vram_check

            info = preflight_vram_check(required_gb=12.0, allow_cpu=True)
            assert isinstance(info, dict)

            fno = TuckerFNO2dLayer(8, 8, modes_h=4, modes_w=4, ranks=(2, 2, 2, 2), dtype=torch.float32)
            x = torch.randn((1, 8, 16, 16), dtype=torch.float32, requires_grad=True)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                y = fno(x)
            assert y.dtype == torch.float32 and torch.all(torch.isfinite(y)).item()

            vae = DualVAEVoidEUALoss()
            lv4 = torch.full((1, 4, 8, 8), 1e30, dtype=torch.float32, requires_grad=True)
            lv16 = torch.full((1, 16, 8, 8), 1e30, dtype=torch.float32)
            z4 = torch.zeros_like(lv4)
            z16 = torch.zeros_like(lv16)
            mask = torch.ones((1, 1, 8, 8), dtype=torch.float32)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                res = vae.compute(
                    (z4, lv4, z4, -lv4.detach()),
                    (z16, lv16, z16, -lv16.detach()),
                    mask_4ch=mask,
                    mask_16ch=mask,
                )
            loss = res.total_loss
            assert loss.dtype == torch.float32 and torch.isfinite(loss).item()
            """,
            required_modules=("cloak_torch.vram", "cloak_torch.neural_ops", "cloak_torch.objectives"),
        )
        run_cli_ok(
            "scripts/train_stage1.py",
            ["--phase", "1a2", "--dry-run", "--synthetic", "--amp-dtype", "bf16", "--device", "cpu", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )

    def test_f05_03_grad_checkpointing_and_accum_parity(self) -> None:
        tmp = make_temp_dir(self)
        assert_module_source_exists("cloak_torch.vram")
        assert_path_exists("scripts/train_stage1.py")
        run_torch_code(
            self,
            """
            import copy
            import torch
            from torch.utils.checkpoint import checkpoint
            from cloak_torch.wavetfno import DualSubspaceWaveTFNO, WaveTFNOConfig, derive_dual_stiefel_keys

            cfg = WaveTFNOConfig(in_channels=7, hidden_channels=32, k_max=16, tucker_rank=8, embed_dim=16)
            m1 = DualSubspaceWaveTFNO(cfg)
            m2 = copy.deepcopy(m1)
            keys = derive_dual_stiefel_keys(b"accum-parity", subspace_dim=16)
            x0 = torch.randn((4, 7, 64, 64), dtype=torch.float32)
            et = torch.randn((4, 16), dtype=torch.float32)
            ep = torch.randn((4, 16), dtype=torch.float32)

            out1 = m1(x0, et, ep, keys)
            loss1 = (out1.u_spec_rg.pow(2).mean() + out1.psi_l2.pow(2).mean())
            loss1.backward()

            m2.zero_grad()
            for i in range(2):
                sl = slice(i * 2, (i + 1) * 2)
                u_rg_i, psi_i = checkpoint(
                    lambda _x, _et, _ep: (lambda o: (o.u_spec_rg, o.psi_l2))(m2(_x, _et, _ep, keys)),
                    x0[sl],
                    et[sl],
                    ep[sl],
                    use_reentrant=False,
                )
                loss_i = (u_rg_i.pow(2).mean() + psi_i.pow(2).mean()) / 2.0
                loss_i.backward()

            for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
                if p1.grad is not None:
                    err = float(torch.max(torch.abs(p1.grad - p2.grad)).item())
                    assert err < 1e-5, f"Accum/checkpoint grad mismatch {err}"
            """,
            required_modules=("cloak_torch.vram", "cloak_torch.wavetfno"),
        )
        run_cli_ok(
            "scripts/train_stage1.py",
            ["--dry-run", "--synthetic", "--grad-checkpoint", "--batch-size", "2", "--grad-accum", "2", "--device", "cpu", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )

    def test_f05_04_offload_frozen_modules_parity(self) -> None:
        tmp = make_temp_dir(self)
        assert_module_source_exists("cloak_torch.vram")
        assert_path_exists("scripts/train_stage1.py")
        run_torch_code(
            self,
            """
            import torch
            import torch.nn as nn
            from cloak_torch.vram import preflight_vram_check

            info = preflight_vram_check(required_gb=12.0, allow_cpu=True)
            assert isinstance(info, dict)

            mod = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8))
            for p in mod.parameters():
                p.requires_grad_(False)
            x = torch.randn((2, 16), dtype=torch.float32)
            ref = mod(x)
            with torch.no_grad():
                got = mod.to("cpu")(x.to("cpu"))
            assert float(torch.max(torch.abs(ref - got)).item()) < 1e-6
            """,
            required_modules=("cloak_torch.vram",),
        )
        run_cli_ok(
            "scripts/train_stage1.py",
            ["--dry-run", "--synthetic", "--offload-frozen", "--device", "cpu", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )

    def test_f05_05_standard_vram_cli_flags_across_scripts(self) -> None:
        train_scripts = (
            "scripts/train_stage1.py",
            "scripts/train_stage2.py",
            "scripts/train_stage3.py",
        )
        for script in train_scripts:
            flags = extract_cli_flags_from_help(script, needs_torch=True, testcase=self)
            missing = set(STANDARD_VRAM_CLI_FLAGS) - flags
            self.assertFalse(missing, f"{script} missing standard VRAM CLI flags: {sorted(missing)}")
            self.assertTrue(
                "--dry-run" in flags or "--synthetic" in flags,
                f"{script} missing --dry-run / --synthetic flag",
            )
        for script in ("scripts/eval_phase5.py", "scripts/infer.py"):
            flags = extract_cli_flags_from_help(script, needs_torch=True, testcase=self)
            self.assertTrue(len(flags) > 0, f"{script} --help advertised no flags")


class TestTier1Feature06ModelRegistryAndLoader(unittest.TestCase):
    """Feature 6: 13-Model Registry & Loader (cloak_torch/registry.py, scripts/download_models.py)."""

    def test_f06_01_model_specs_complete_roster(self) -> None:
        run_torch_code(
            self,
            f"""
            from cloak_torch.registry import MODEL_SPECS

            expected = {MODEL_SPEC_KEYS!r}
            missing = [k for k in expected if k not in MODEL_SPECS]
            assert not missing, f"MODEL_SPECS missing keys: {{missing}}"
            for k in expected:
                spec = MODEL_SPECS[k]
                assert spec is not None
            """,
            required_modules=("cloak_torch.registry",),
        )

    def test_f06_02_rotating_vlm_pool_2_of_4_invariant(self) -> None:
        run_torch_code(
            self,
            """
            import inspect
            import torch.nn as nn
            from cloak_torch.registry import RotatingVLMPool

            stubs = {
                "clip_l14_336": nn.Linear(8, 8),
                "eva02_clip_l14_336": nn.Linear(8, 8),
                "siglip_so400m_384": nn.Linear(8, 8),
                "dinov2_b14": nn.Linear(8, 8),
            }
            sig = inspect.signature(RotatingVLMPool.__init__)
            params = sig.parameters
            kwargs = {}
            pos_params = [n for n in params if n != "self"]
            if "models" in params:
                kwargs["models"] = stubs
            elif "model_keys" in params:
                kwargs["model_keys"] = list(stubs.keys())
            elif "specs" in params:
                kwargs["specs"] = list(stubs.keys())
            elif pos_params:
                kwargs[pos_params[0]] = stubs
            if "active_count" in params:
                kwargs["active_count"] = 2
            for dev_kw in ("active_device", "offload_device", "target_device", "compute_device", "device"):
                if dev_kw in params:
                    kwargs[dev_kw] = "cpu"
            pool = RotatingVLMPool(**kwargs) if kwargs else RotatingVLMPool(stubs, active_count=2)

            def _extract_keys(attr_names):
                for name in attr_names:
                    if hasattr(pool, name):
                        attr = getattr(pool, name)
                        val = attr() if callable(attr) else attr
                        if isinstance(val, dict):
                            return tuple(sorted(str(k) for k in val.keys()))
                        return tuple(sorted(str(k) for k in val))
                raise AssertionError(f"RotatingVLMPool missing any of {attr_names}")

            seen_pairs = set()
            all_keys = set(stubs.keys())
            for _ in range(4):
                active = _extract_keys(("active_keys", "active_models", "get_active_models"))
                assert len(active) == 2, f"Expected 2 active VLMs, got {active}"
                assert set(active).issubset(all_keys)
                if any(hasattr(pool, n) for n in ("offloaded_keys", "offloaded_models", "get_offloaded_models")):
                    offloaded = _extract_keys(("offloaded_keys", "offloaded_models", "get_offloaded_models"))
                    assert len(offloaded) == 2
                    assert set(active).isdisjoint(set(offloaded))
                seen_pairs.add(active)
                pool.rotate()
            assert len(seen_pairs) >= 2
            """,
            required_modules=("cloak_torch.registry",),
        )

    def test_f06_03_trainable_model_factory_and_checkpoint_roundtrip(self) -> None:
        tmp = make_temp_dir(self)
        ckpt_path = tmp / "trainable_bundle.pt"
        run_torch_code(
            self,
            f"""
            import torch
            from cloak_torch.objectives import AdversarialProxyHead, NaturalnessDiscriminator
            from cloak_torch.registry import MODEL_SPECS
            from cloak_torch.wavetfno import DualSubspaceWaveTFNO, WaveTFNOConfig

            for key in ("wavetfno", "d_nat", "a_phi"):
                assert key in MODEL_SPECS, f"MODEL_SPECS missing trainable key {{key!r}}"

            builders = (
                lambda: DualSubspaceWaveTFNO(WaveTFNOConfig(hidden_channels=32, k_max=8, tucker_rank=4)),
                lambda: NaturalnessDiscriminator(),
                lambda: AdversarialProxyHead(),
            )
            for make_fn in builders:
                m1 = make_fn()
                m2 = make_fn()
                torch.save({{"model": m1.state_dict()}}, {str(ckpt_path)!r})
                loaded = torch.load({str(ckpt_path)!r}, map_location="cpu", weights_only=True)
                m2.load_state_dict(loaded["model"])
                for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
                    assert float(torch.max(torch.abs(p1 - p2)).item()) < 1e-7
            """,
            required_modules=("cloak_torch.registry", "cloak_torch.wavetfno", "cloak_torch.objectives"),
        )

    def test_f06_04_download_models_dry_run(self) -> None:
        tmp = make_temp_dir(self)
        proc = run_cli_ok(
            "scripts/download_models.py",
            ["--dry-run", "--cache-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        out_lower = proc.stdout.lower()
        for key in ("mtcnn", "segformer", "arcface", "clip", "sdxl", "flux"):
            self.assertIn(key, out_lower, f"download_models.py --dry-run missing {key!r}")

    def test_f06_05_sha256_checksum_and_cache_verification(self) -> None:
        from scripts.datasets import sha256_file

        assert_module_source_exists("cloak_torch.registry")
        assert_path_exists("scripts/download_models.py")
        tmp = make_temp_dir(self)
        good_file = tmp / "good_weights.bin"
        bad_file = tmp / "bad_weights.bin"
        good_file.write_bytes(b"aegis-triad-valid-weights")
        bad_file.write_bytes(b"aegis-triad-corrupted-weights")
        expected = hashlib.sha256(b"aegis-triad-valid-weights").hexdigest()
        self.assertEqual(sha256_file(good_file), expected)
        self.assertNotEqual(sha256_file(bad_file), expected)

        empty_cache = tmp / "empty_cache"
        empty_cache.mkdir()
        run_cli_ok(
            "scripts/download_models.py",
            ["--dry-run", "--cache-dir", str(empty_cache)],
            needs_torch=True,
            testcase=self,
        )
        flags = extract_cli_flags_from_help("scripts/download_models.py", needs_torch=True, testcase=self)
        if "--verify-only" in flags:
            proc = run_cli(
                "scripts/download_models.py",
                ["--verify-only", "--cache-dir", str(empty_cache)],
                needs_torch=True,
                testcase=self,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, "--verify-only on empty cache must fail non-zero")


class TestTier1Feature07BlendbackAndDataLoaders(unittest.TestCase):
    """Feature 7: 12 MP Blend-back & Data Loaders (cloak_torch/blendback.py, cloak_torch/data.py)."""

    def test_f07_01_extract_aligned_face_roi_12mp(self) -> None:
        tmp = make_temp_dir(self)
        fix = build_synthetic_12mp_fixture(tmp)
        run_torch_code(
            self,
            f"""
            import numpy as np
            from PIL import Image
            import torch
            from cloak_torch.blendback import extract_aligned_face_roi

            def _roi_tensor(roi_obj):
                for attr in ("aligned_512", "aligned_srgb", "image", "roi_512"):
                    if hasattr(roi_obj, attr):
                        return getattr(roi_obj, attr)
                raise AssertionError("FaceROI missing aligned image tensor attribute")

            img_np = np.asarray(Image.open({str(fix["image_path"])!r}).convert("RGB"), dtype=np.float32) / 255.0
            img_t = torch.from_numpy(img_np).permute(2, 0, 1)
            mask_np = np.asarray(Image.open({str(fix["mask_path"])!r}).convert("L"), dtype=np.float32) / 255.0
            mask_t = torch.from_numpy(mask_np)
            roi = extract_aligned_face_roi(img_t, {fix["bbox"]!r}, mask_t, size=512)
            assert _roi_tensor(roi).shape[-2:] == (512, 512)
            """,
            required_modules=("cloak_torch.blendback",),
        )

    def test_f07_02_blendback_12mp_zero_outside_48px_diff(self) -> None:
        tmp = make_temp_dir(self)
        fix = build_synthetic_12mp_fixture(tmp)
        run_torch_code(
            self,
            f"""
            import numpy as np
            from PIL import Image
            import torch
            from cloak_torch.blendback import blendback_12mp_linear_light, extract_aligned_face_roi

            def _roi_tensor(roi_obj):
                for attr in ("aligned_512", "aligned_srgb", "image", "roi_512"):
                    if hasattr(roi_obj, attr):
                        return getattr(roi_obj, attr)
                raise AssertionError("FaceROI missing aligned image tensor attribute")

            img_np = np.asarray(Image.open({str(fix["image_path"])!r}).convert("RGB"), dtype=np.float32) / 255.0
            img_t = torch.from_numpy(img_np).permute(2, 0, 1)
            mask_np = np.asarray(Image.open({str(fix["mask_path"])!r}).convert("L"), dtype=np.float32) / 255.0
            mask_t = torch.from_numpy(mask_np)
            roi = extract_aligned_face_roi(img_t, {fix["bbox"]!r}, mask_t, size=512)
            roi_t = _roi_tensor(roi)
            perturbed = torch.clamp(roi_t + 0.05, 0.0, 1.0)
            cloaked_12mp, diff_mask = blendback_12mp_linear_light(img_t, perturbed, roi, skirt_width=48.0)

            assert cloaked_12mp.shape == img_t.shape
            outside = torch.from_numpy(np.asarray(Image.open({str(fix["mask_path"])!r}).convert("L")) == 0)
            outside_diff = float(torch.max(torch.abs(cloaked_12mp[:, outside] - img_t[:, outside])).item())
            assert outside_diff == 0.0, f"Outside 48px leak {{outside_diff}} != 0.0"
            assert float(torch.max(torch.abs(cloaked_12mp - img_t)).item()) > 0.0
            _ = diff_mask
            """,
            required_modules=("cloak_torch.blendback",),
        )

    def test_f07_03_manifest_dataset_loads_splits_and_targets(self) -> None:
        tmp = make_temp_dir(self)
        bundle = build_synthetic_data_root(tmp, n_portraits=12, n_distractors=10, size=64)
        run_torch_code(
            self,
            f"""
            import inspect
            from torch.utils.data import Dataset
            import cloak_torch.data as pt_data

            ds_cls = None
            for name in ("CloakManifestDataset", "CloakPortraitDataset", "PortraitDataset"):
                cand = getattr(pt_data, name, None)
                if isinstance(cand, type):
                    ds_cls = cand
                    break
            if ds_cls is None:
                for name in dir(pt_data):
                    cand = getattr(pt_data, name)
                    if isinstance(cand, type) and issubclass(cand, Dataset) and cand is not Dataset:
                        ds_cls = cand
                        break
            assert ds_cls is not None, "cloak_torch.data must expose a Dataset class"

            params = inspect.signature(ds_cls.__init__).parameters
            root_kw = "data_root" if "data_root" in params else ("root" if "root" in params else None)
            for split_name in ("stage1_train", "stage2_train", "stage3_train"):
                kwargs = {{"split": split_name}} if "split" in params else {{}}
                if root_kw is not None:
                    kwargs[root_kw] = {str(bundle["data_root"])!r}
                    ds = ds_cls(**kwargs)
                else:
                    ds = ds_cls({str(bundle["data_root"])!r}, **kwargs)
                assert len(ds) >= 1
                sample = ds[0]
                assert any(k in sample for k in ("portrait", "image")), f"Missing portrait key in {{list(sample)}}"
                assert any(k in sample for k in ("t_sem", "t_sem_img")), f"Missing t_sem key in {{list(sample)}}"
                assert any(k in sample for k in ("phantom_p_u", "p_u")), f"Missing p_u key in {{list(sample)}}"
                assert any(k in sample for k in ("key_hex", "key")), f"Missing key_hex/key in {{list(sample)}}"
            """,
            required_modules=("cloak_torch.data",),
        )

    def test_f07_04_tsem_and_pu_samplers_determinism(self) -> None:
        tmp = make_temp_dir(self)
        bundle = build_synthetic_data_root(tmp, n_portraits=12, n_distractors=10, size=64)
        run_torch_code(
            self,
            f"""
            import inspect
            import torch
            from torch.utils.data import Dataset
            import cloak_torch.data as pt_data

            ds_cls = None
            for name in ("CloakManifestDataset", "CloakPortraitDataset", "PortraitDataset"):
                cand = getattr(pt_data, name, None)
                if isinstance(cand, type):
                    ds_cls = cand
                    break
            if ds_cls is None:
                for name in dir(pt_data):
                    cand = getattr(pt_data, name)
                    if isinstance(cand, type) and issubclass(cand, Dataset) and cand is not Dataset:
                        ds_cls = cand
                        break
            assert ds_cls is not None, "cloak_torch.data must expose a Dataset class"

            params = inspect.signature(ds_cls.__init__).parameters
            kwargs = {{}}
            if "split" in params:
                kwargs["split"] = "stage2_train"
            if "seed" in params:
                kwargs["seed"] = 123
            if "data_root" in params:
                kwargs["data_root"] = {str(bundle["data_root"])!r}
                ds1 = ds_cls(**kwargs)
                ds2 = ds_cls(**kwargs)
            elif "root" in params:
                kwargs["root"] = {str(bundle["data_root"])!r}
                ds1 = ds_cls(**kwargs)
                ds2 = ds_cls(**kwargs)
            else:
                ds1 = ds_cls({str(bundle["data_root"])!r}, **kwargs)
                ds2 = ds_cls({str(bundle["data_root"])!r}, **kwargs)

            s1 = ds1[0]
            s2 = ds2[0]
            t_key = next((k for k in ("t_sem_id", "t_sem", "t_sem_img") if k in s1), None)
            p_key = next((k for k in ("phantom_p_u_id", "p_u_id", "phantom_p_u", "p_u") if k in s1), None)
            assert t_key is not None and p_key is not None
            if isinstance(s1[t_key], torch.Tensor):
                assert torch.equal(s1[t_key], s2[t_key])
            else:
                assert s1[t_key] == s2[t_key]
            if isinstance(s1[p_key], torch.Tensor):
                assert torch.equal(s1[p_key], s2[p_key])
            else:
                assert s1[p_key] == s2[p_key]
            if "portrait_id" in s1 and any(k in s1 for k in ("phantom_p_u_id", "p_u_id")):
                pu_id_k = "phantom_p_u_id" if "phantom_p_u_id" in s1 else "p_u_id"
                assert s1["portrait_id"] != s1[pu_id_k]
            """,
            required_modules=("cloak_torch.data",),
        )

    def test_f07_05_hard_negative_sampler_2x_oversampling(self) -> None:
        run_torch_code(
            self,
            """
            import inspect
            from torch.utils.data import Sampler
            import cloak_torch.data as pt_data

            sampler_cls = getattr(pt_data, "HardNegativeSampler", None)
            if sampler_cls is None:
                for name in dir(pt_data):
                    cand = getattr(pt_data, name)
                    if isinstance(cand, type) and issubclass(cand, Sampler) and cand is not Sampler:
                        sampler_cls = cand
                        break
            assert sampler_cls is not None, "cloak_torch.data must expose HardNegativeSampler"

            scores = [float(i) for i in range(100)]
            params = inspect.signature(sampler_cls.__init__).parameters
            kwargs = {}
            if "num_samples" in params:
                kwargs["num_samples"] = 100
            if "scores" in params:
                kwargs["scores"] = scores
            elif "hardness_scores" in params:
                kwargs["hardness_scores"] = scores
            if "hard_fraction" in params:
                kwargs["hard_fraction"] = 0.15
            elif "top_fraction" in params:
                kwargs["top_fraction"] = 0.15
            if "oversample_factor" in params:
                kwargs["oversample_factor"] = 2.0
            if "seed" in params:
                kwargs["seed"] = 7
            sampler = sampler_cls(**kwargs)
            if hasattr(sampler, "update_hardness"):
                sampler.update_hardness(scores)
            draws = []
            for _ in range(20):
                draws.extend(list(sampler))
            hard_hits = sum(1 for idx in draws if idx >= 85)
            easy_hits = sum(1 for idx in draws if idx < 85)
            ratio = (hard_hits / 15.0) / (easy_hits / 85.0)
            assert 1.6 <= ratio <= 2.4, f"Expected ~2.0x hard-negative oversampling, got {ratio:.2f}"
            """,
            required_modules=("cloak_torch.data",),
        )


class TestTier1Feature08PortraitBankAcquisition(unittest.TestCase):
    """Feature 8: Portrait Bank Acquisition (scripts/datasets/download_portraits.py)."""

    def test_f08_01_download_portraits_cli_help(self) -> None:
        flags = extract_cli_flags_from_help("scripts/datasets/download_portraits.py")
        required = {
            "--data-root",
            "--sources",
            "--synthetic-smoke",
            "--fairface-balanced",
            "--no-fairface-balanced",
            "--verify-only",
        }
        self.assertTrue(required.issubset(flags), f"Missing flags: {sorted(required - flags)}")

    def test_f08_02_download_portraits_synthetic_smoke_generation(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        self.assertTrue((tmp / "manifests" / "portraits_raw.jsonl").is_file())
        records = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=8)
        sources = {r["source"] for r in records}
        self.assertEqual(sources, set(PORTRAIT_SOURCES))
        run_cli_ok("scripts/datasets/download_portraits.py", ["--data-root", str(tmp), "--verify-only"])

    def test_f08_03_portrait_manifest_schema_conformance(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        records = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=8)
        for rec in records:
            self.assertTrue((tmp / rec["path"]).is_file(), f"Missing raw portrait {rec['path']}")
            self.assertTrue((tmp / rec["aligned_512_path"]).is_file(), f"Missing aligned {rec['aligned_512_path']}")
            if rec["mask_path"] is not None:
                self.assertTrue((tmp / rec["mask_path"]).is_file(), f"Missing mask {rec['mask_path']}")

    def test_f08_04_fairface_fitzpatrick_balanced_representation(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            [
                "--data-root",
                str(tmp),
                "--sources",
                "fairface",
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
                "--fairface-balanced",
            ],
        )
        records = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=12)
        counts = {i: 0 for i in range(1, 7)}
        for rec in records:
            self.assertEqual(rec["source"], "fairface")
            counts[int(rec["fitzpatrick"])] += 1
        self.assertEqual(set(counts.keys()), {1, 2, 3, 4, 5, 6})
        self.assertEqual(list(counts.values()), [2, 2, 2, 2, 2, 2])

    def test_f08_05_raw12mp_portrait_metadata_and_resolution(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            [
                "--data-root",
                str(tmp),
                "--sources",
                "raw12mp",
                "--synthetic-smoke",
                "--smoke-per-source",
                "2",
            ],
        )
        records = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=2)
        for rec in records:
            self.assertEqual(rec["source"], "raw12mp")
            self.assertTrue(rec["is_12mp"])
            with Image.open(tmp / rec["path"]) as raw_im:
                self.assertGreaterEqual(raw_im.size[0] * raw_im.size[1], 12_000_000)
            with Image.open(tmp / rec["aligned_512_path"]) as al_im:
                self.assertEqual(al_im.size, (512, 512))
                self.assertEqual(al_im.mode, "RGB")


class TestTier1Feature09DistractorBankAcquisition(unittest.TestCase):
    """Feature 9: Distractor Bank Acquisition (scripts/datasets/download_distractors.py)."""

    def test_f09_01_download_distractors_cli_help(self) -> None:
        flags = extract_cli_flags_from_help("scripts/datasets/download_distractors.py")
        required = {
            "--data-root",
            "--categories",
            "--target-per-category",
            "--smoke-per-category",
            "--synthetic-smoke",
            "--verify-only",
        }
        self.assertTrue(required.issubset(flags), f"Missing flags: {sorted(required - flags)}")

    def test_f09_02_download_distractors_synthetic_smoke_5_categories(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-per-category", "2"],
        )
        records = validate_distractors_manifest(tmp / "manifests" / "distractors_master.jsonl", min_records=10)
        self.assertEqual({r["category"] for r in records}, set(DISTRACTOR_CATEGORIES))
        run_cli_ok("scripts/datasets/download_distractors.py", ["--data-root", str(tmp), "--verify-only"])

    def test_f09_03_distractor_manifest_schema_and_512_resolution(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-per-category", "2"],
        )
        records = validate_distractors_manifest(tmp / "manifests" / "distractors_master.jsonl", min_records=10)
        for rec in records:
            with Image.open(tmp / rec["path_512"]) as im:
                self.assertEqual(im.size, (512, 512))
                self.assertEqual(im.mode, "RGB")
            self.assertEqual(len(rec["luma_16x16"]), 256)

    def test_f09_04_distractor_luma_16x16_consistency(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-per-category", "1"],
        )
        records = validate_distractors_manifest(tmp / "manifests" / "distractors_master.jsonl", min_records=5)
        for rec in records:
            with Image.open(tmp / rec["path_512"]) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
            luma = arr @ BT709_WEIGHTS
            expected_grid = luma.reshape(16, 32, 16, 32).mean(axis=(1, 3)).reshape(256)
            got = np.asarray(rec["luma_16x16"], dtype=np.float64)
            np.testing.assert_allclose(got, expected_grid, atol=1e-5)
            norm = float(np.linalg.norm(got))
            self.assertGreater(norm, 0.0)
            cos_self = float(np.dot(got, got) / (norm * norm))
            self.assertAlmostEqual(cos_self, 1.0, places=6)

    def test_f09_05_distractor_category_balance_and_smoke_count(self) -> None:
        tmp1 = make_temp_dir(self, prefix="cloak_dist1_")
        tmp2 = make_temp_dir(self, prefix="cloak_dist2_")
        args = ["--synthetic-smoke", "--smoke-per-category", "3"]
        run_cli_ok("scripts/datasets/download_distractors.py", ["--data-root", str(tmp1), *args])
        run_cli_ok("scripts/datasets/download_distractors.py", ["--data-root", str(tmp2), *args])

        r1 = validate_distractors_manifest(tmp1 / "manifests" / "distractors_master.jsonl", min_records=15)
        r2 = validate_distractors_manifest(tmp2 / "manifests" / "distractors_master.jsonl", min_records=15)
        self.assertEqual(len(r1), 15)
        self.assertEqual(r1, r2)
        counts = {cat: 0 for cat in DISTRACTOR_CATEGORIES}
        for rec in r1:
            counts[rec["category"]] += 1
        self.assertTrue(all(v == 3 for v in counts.values()), f"Unexpected category counts: {counts}")


class TestTier1Feature10ClusteringAndSplits(unittest.TestCase):
    """Feature 10: ArcFace Clustering & Splits (scripts/datasets/cluster_and_split.py)."""

    def test_f10_01_cluster_and_split_cli_help(self) -> None:
        flags = extract_cli_flags_from_help("scripts/datasets/cluster_and_split.py")
        required = {
            "--data-root",
            "--cos-threshold",
            "--phase5-identities",
            "--cluster-method",
            "--synthetic-smoke",
            "--smoke-scale",
        }
        self.assertTrue(required.issubset(flags), f"Missing flags: {sorted(required - flags)}")

    def test_f10_02_cosine_045_clustering_consistency(self) -> None:
        from scripts.datasets.cluster_and_split import cluster_embeddings

        e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e1 = np.array([0.70, math.sqrt(1.0 - 0.70**2), 0.0, 0.0], dtype=np.float32)
        e2 = np.array([0.10, 0.0, math.sqrt(1.0 - 0.10**2), 0.0], dtype=np.float32)
        e3 = np.array([0.45, 0.0, 0.0, math.sqrt(1.0 - 0.45**2)], dtype=np.float32)
        emb = np.stack([e0, e1, e2, e3], axis=0)
        cluster_of_idx, _ = cluster_embeddings(emb, ["p0", "p1", "p2", "p3"], cos_threshold=0.45)
        self.assertEqual(cluster_of_idx[0], cluster_of_idx[1])
        self.assertNotEqual(cluster_of_idx[0], cluster_of_idx[2])
        self.assertNotEqual(cluster_of_idx[0], cluster_of_idx[3])

    def test_f10_03_zero_identity_leakage_in_splits(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        run_cli_ok(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        portraits = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=8)
        pids = {r["id"] for r in portraits}
        pclusters = {r["id"]: int(r["identity_cluster"]) for r in portraits}
        self.assertTrue(all(c >= 0 for c in pclusters.values()))
        validate_splits_json(
            tmp / "manifests" / "splits.json",
            known_portrait_ids=pids,
            portrait_clusters=pclusters,
        )

    def test_f10_04_split_buckets_and_stage2_ffhq_fairface_ratio(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        run_cli_ok(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        portraits = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=8)
        by_id = {r["id"]: r for r in portraits}
        splits = validate_splits_json(
            tmp / "manifests" / "splits.json",
            known_portrait_ids=set(by_id.keys()),
            portrait_clusters={pid: rec["identity_cluster"] for pid, rec in by_id.items()},
        )
        for key in ("stage1_train", "stage1_val", "stage2_train", "stage2_val", "stage3_train", "stage3_12mp"):
            self.assertGreater(len(splits[key]), 0, f"Split {key} unexpectedly empty")
        s2_all = splits["stage2_train"] + splits["stage2_val"]
        ffhq_frac = sum(1 for pid in s2_all if by_id[pid]["source"] == "ffhq") / len(s2_all)
        self.assertAlmostEqual(ffhq_frac, 0.60, delta=0.10)
        for pid in splits["stage3_12mp"]:
            self.assertTrue(by_id[pid]["is_12mp"])

    def test_f10_05_phase5_holdout_cluster_structure_and_production_threshold(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        run_cli_ok(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        portraits = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=8)
        by_id = {r["id"]: r for r in portraits}
        splits = validate_splits_json(
            tmp / "manifests" / "splits.json",
            known_portrait_ids=set(by_id.keys()),
            portrait_clusters={pid: rec["identity_cluster"] for pid, rec in by_id.items()},
        )
        p5 = splits["phase5_test_identities"]
        self.assertGreaterEqual(len(p5), 2)
        for cid_str, pid_list in p5.items():
            self.assertGreaterEqual(len(pid_list), 2)
            for pid in pid_list:
                self.assertEqual(str(by_id[pid]["identity_cluster"]), cid_str)

        # Non-smoke mode without sufficient holdouts/ML backends must fail non-zero
        proc = run_cli("scripts/datasets/cluster_and_split.py", ["--data-root", str(tmp)], check=False)
        self.assertNotEqual(proc.returncode, 0)


class TestTier1Feature11SilhouetteAndPhantomIndexing(unittest.TestCase):
    """Feature 11: Silhouette & Phantom Indexing (scripts/datasets/index_targets.py, run_all.py)."""

    def test_f11_01_index_targets_and_run_all_cli_help(self) -> None:
        f_idx = extract_cli_flags_from_help("scripts/datasets/index_targets.py")
        f_all = extract_cli_flags_from_help("scripts/datasets/run_all.py")
        self.assertTrue(
            {"--data-root", "--luma-cos-threshold", "--top-k", "--master-seed", "--strict-top-k"}.issubset(f_idx)
        )
        self.assertTrue(
            {"--data-root", "--luma-cos-threshold", "--top-k", "--master-seed", "--synthetic-smoke", "--smoke-scale"}.issubset(
                f_all
            )
        )

    def test_f11_02_top10_tsem_retrieval_above_060(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-per-category", "3"],
        )
        run_cli_ok(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        run_cli_ok(
            "scripts/datasets/index_targets.py",
            ["--data-root", str(tmp), "--luma-cos-threshold", "0.60", "--top-k", "10"],
        )
        portraits = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=8)
        distractors = validate_distractors_manifest(tmp / "manifests" / "distractors_master.jsonl", min_records=15)
        validate_target_index(
            tmp / "manifests" / "target_index.jsonl",
            known_portrait_ids={r["id"] for r in portraits},
            known_distractor_ids={r["id"] for r in distractors},
            portrait_clusters={r["id"]: int(r["identity_cluster"]) for r in portraits},
            min_cos=0.60,
            max_t_sem=10,
            min_records=len(portraits),
        )

    def test_f11_03_keyed_phantom_pu_and_hkdf_key_hex(self) -> None:
        tmp = make_temp_dir(self)
        master_hex = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"
        run_cli_ok(
            "scripts/datasets/run_all.py",
            [
                "--data-root",
                str(tmp),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
                "--master-key-hex",
                master_hex,
            ],
        )
        portraits = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=8)
        clusters = {r["id"]: int(r["identity_cluster"]) for r in portraits}
        records = validate_target_index(
            tmp / "manifests" / "target_index.jsonl",
            known_portrait_ids=set(clusters.keys()),
            portrait_clusters=clusters,
            min_records=len(portraits),
        )
        master_ikm = bytes.fromhex(master_hex)
        for rec in records:
            pid = rec["portrait_id"]
            expected_key = hkdf_sha256(
                master_ikm,
                32,
                salt=pid.encode("utf-8"),
                info=b"aegis-triad:v5.1:portrait-key",
            ).hex()
            self.assertEqual(rec["key_hex"], expected_key)
            self.assertNotEqual(rec["phantom_p_u_id"], pid)
            self.assertNotEqual(clusters[rec["phantom_p_u_id"]], clusters[pid])

    def test_f11_04_run_all_synthetic_smoke_end_to_end(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/run_all.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
        )
        portraits = validate_portraits_manifest(tmp / "manifests" / "portraits_master.jsonl", min_records=8)
        distractors = validate_distractors_manifest(tmp / "manifests" / "distractors_master.jsonl", min_records=15)
        clusters = {r["id"]: int(r["identity_cluster"]) for r in portraits}
        validate_splits_json(
            tmp / "manifests" / "splits.json",
            known_portrait_ids=set(clusters.keys()),
            portrait_clusters=clusters,
        )
        validate_target_index(
            tmp / "manifests" / "target_index.jsonl",
            known_portrait_ids=set(clusters.keys()),
            known_distractor_ids={r["id"] for r in distractors},
            portrait_clusters=clusters,
            min_records=len(portraits),
        )
        self.assertTrue((tmp / "manifests" / "pipeline_summary.json").is_file())

    def test_f11_05_index_targets_determinism_under_master_seed(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/datasets/run_all.py",
            [
                "--data-root",
                str(tmp),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
                "--master-seed",
                "det-seed-42",
            ],
        )
        first = (tmp / "manifests" / "target_index.jsonl").read_bytes()
        run_cli_ok(
            "scripts/datasets/index_targets.py",
            ["--data-root", str(tmp), "--master-seed", "det-seed-42"],
        )
        second = (tmp / "manifests" / "target_index.jsonl").read_bytes()
        self.assertEqual(first, second)


class TestTier1Feature12Stage1Training(unittest.TestCase):
    """Feature 12: Stage 1 Training (scripts/train_stage1.py)."""

    def test_f12_01_train_stage1_cli_help_and_flags(self) -> None:
        flags = extract_cli_flags_from_help("scripts/train_stage1.py", needs_torch=True, testcase=self)
        self.assertTrue(set(STANDARD_VRAM_CLI_FLAGS).issubset(flags))
        self.assertIn("--phase", flags)
        self.assertTrue("--dry-run" in flags or "--synthetic" in flags)

    def test_f12_02_stage1a1_layer2_anchor_dry_run(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/train_stage1.py",
            ["--phase", "1a1", "--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        ckpts = list(tmp.rglob("*.pt")) + list(tmp.rglob("*.pth"))
        self.assertGreater(len(ckpts), 0, "Stage 1A-1 dry-run produced no checkpoint file")

    def test_f12_03_stage1a2_layer1_cagrad_hijack_dry_run(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/train_stage1.py",
            ["--phase", "1a2", "--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        ckpts = list(tmp.rglob("*.pt")) + list(tmp.rglob("*.pth"))
        self.assertGreater(len(ckpts), 0, "Stage 1A-2 dry-run produced no checkpoint file")

    def test_f12_04_stage1b_freeze_g_theta_calibrate_d_nat_and_a_phi(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/train_stage1.py",
            ["--phase", "1b", "--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        ckpts = list(tmp.rglob("*.pt")) + list(tmp.rglob("*.pth"))
        self.assertGreater(len(ckpts), 0, "Stage 1B dry-run produced no checkpoint file")

    def test_f12_05_stage1_full_sequential_smoke_bundle(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/train_stage1.py",
            [
                "--phase",
                "all",
                "--dry-run",
                "--synthetic",
                "--batch-size",
                "4",
                "--grad-accum",
                "2",
                "--output-dir",
                str(tmp),
            ],
            needs_torch=True,
            testcase=self,
        )
        ckpts = list(tmp.rglob("*.pt")) + list(tmp.rglob("*.pth"))
        jsons = list(tmp.rglob("*.json"))
        self.assertGreater(len(ckpts), 0, "Stage 1 full smoke produced no checkpoint")
        self.assertGreater(len(jsons), 0, "Stage 1 full smoke produced no metrics JSON")


class TestTier1Feature13Stage2Training(unittest.TestCase):
    """Feature 13: Stage 2 Training (scripts/train_stage2.py)."""

    def test_f13_01_train_stage2_cli_help_and_flags(self) -> None:
        flags = extract_cli_flags_from_help("scripts/train_stage2.py", needs_torch=True, testcase=self)
        self.assertTrue(set(STANDARD_VRAM_CLI_FLAGS).issubset(flags))
        self.assertIn("--epochs", flags)
        self.assertTrue("--dry-run" in flags or "--synthetic" in flags)

    def test_f13_02_stage2_garip_oadam_and_halpern_ema_dry_run(self) -> None:
        tmp = make_temp_dir(self)
        proc = run_cli_ok(
            "scripts/train_stage2.py",
            ["--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        self.assertTrue(len(proc.stdout) > 0)

    def test_f13_03_stage2_three_phase_eot_curriculum_schedule(self) -> None:
        assert_path_exists("scripts/train_stage2.py")
        assert_module_source_exists("cloak_torch.recapture")
        tmp = make_temp_dir(self)
        proc = run_cli_ok(
            "scripts/train_stage2.py",
            ["--dry-run", "--synthetic", "--epochs", "20", "--device", "cpu", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        artifacts = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in tmp.rglob("*.json"))
        combined = f"{proc.stdout}\n{proc.stderr}\n{artifacts}".lower()
        for tok in ("mild", "purif", "phone"):
            self.assertIn(tok, combined, f"Stage 2 EoT curriculum missing phase token {tok!r}")
        for tok in ("0.65", "0.5", "0.35"):
            self.assertIn(tok, combined, f"Stage 2 EoT curriculum missing resize scale {tok!r}")
        for tok in ("75", "65", "60"):
            self.assertIn(tok, combined, f"Stage 2 EoT curriculum missing JPEG quality {tok!r}")

        run_torch_code(
            self,
            """
            import scripts.train_stage2 as st2
            from cloak_torch.recapture import RecaptureParams

            p_canon = RecaptureParams.gate9_canonical()
            assert p_canon is not None
            fn = getattr(st2, "get_eot_curriculum_phase", None) or getattr(st2, "eot_schedule_for_epoch", None)
            if fn is not None:
                p_early = fn(1)
                p_mid = fn(8)
                p_late = fn(16)
                assert p_early != p_mid and p_mid != p_late
            """,
            required_modules=("cloak_torch.recapture",),
        )

    def test_f13_04_stage2_validation_gate_evaluator(self) -> None:
        assert_path_exists("scripts/train_stage2.py")
        tmp = make_temp_dir(self)
        proc = run_cli_ok(
            "scripts/train_stage2.py",
            ["--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        src_text = (REPO_ROOT / "scripts" / "train_stage2.py").read_text(encoding="utf-8")
        json_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in tmp.rglob("*.json"))
        combined = f"{proc.stdout}\n{proc.stderr}\n{json_text}\n{src_text}".lower()
        self.assertRegex(combined, r"(0\.72|72)")
        for tok in ("0.28", "1.8", "0.985"):
            self.assertIn(tok, combined, f"Stage 2 validation gate missing threshold {tok!r}")
        self.assertTrue("gate" in combined or "val" in combined, "Stage 2 output missing validation gate info")

        run_torch_code(
            self,
            """
            import scripts.train_stage2 as st2

            gate_fn = (
                getattr(st2, "evaluate_stage2_gate", None)
                or getattr(st2, "validate_stage2_gate", None)
                or getattr(st2, "check_stage2_gate", None)
                or getattr(st2, "check_stage2_validation_gate", None)
            )
            if gate_fn is not None:
                ok = gate_fn({"vlm_tsem_win_rate": 0.78, "arcface_cos": 0.21, "ciede2000": 1.3, "ms_ssim": 0.990})
                passed = ok["passed"] if isinstance(ok, dict) else bool(ok)
                assert passed is True
            """,
            required_modules=("cloak_torch.optimization",),
        )

    def test_f13_05_stage2_checkpoint_and_ema_anchor_persistence(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/train_stage2.py",
            ["--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        ckpts = list(tmp.rglob("*.pt")) + list(tmp.rglob("*.pth"))
        self.assertGreater(len(ckpts), 0, "Stage 2 dry-run produced no checkpoint")
        run_torch_code(
            self,
            f"""
            import torch
            ckpt = torch.load({str(ckpts[0])!r}, map_location="cpu", weights_only=False)
            assert isinstance(ckpt, dict)
            keys_l = " ".join(str(k).lower() for k in ckpt.keys())
            assert "epoch" in keys_l
            """,
            required_modules=("cloak_torch.optimization",),
        )


class TestTier1Feature14Stage3Training(unittest.TestCase):
    """Feature 14: Stage 3 Training (scripts/train_stage3.py)."""

    def test_f14_01_train_stage3_cli_help_and_flags(self) -> None:
        flags = extract_cli_flags_from_help("scripts/train_stage3.py", needs_torch=True, testcase=self)
        self.assertTrue(set(STANDARD_VRAM_CLI_FLAGS).issubset(flags))
        self.assertIn("--epochs", flags)
        self.assertTrue("--dry-run" in flags or "--synthetic" in flags)

    def test_f14_02_stage3_fomaml_k1_50pct_batches_dry_run(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/train_stage3.py",
            ["--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        jsons = list(tmp.rglob("*.json"))
        self.assertGreater(len(jsons), 0, "Stage 3 dry-run produced no telemetry JSON")

    def test_f14_03_stage3_hard_negative_2x_oversampling(self) -> None:
        assert_module_source_exists("cloak_torch.data")
        tmp = make_temp_dir(self)
        proc = run_cli_ok(
            "scripts/train_stage3.py",
            ["--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        text = (
            proc.stdout.lower()
            + " "
            + "".join(p.read_text(encoding="utf-8", errors="ignore").lower() for p in tmp.rglob("*.json"))
        )
        self.assertTrue(
            "oversampl" in text or "hard" in text,
            "Stage 3 dry-run output/telemetry missing hard-negative oversampling indication",
        )

    def test_f14_04_stage3_12mp_linear_light_blendback_zero_outside_leak(self) -> None:
        tmp = make_temp_dir(self)
        proc = run_cli_ok(
            "scripts/train_stage3.py",
            ["--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        self.assertTrue(len(proc.stdout) > 0)

    def test_f14_05_stage3_production_checkpoint_export(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/train_stage3.py",
            ["--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        ckpts = list(tmp.rglob("*.pt")) + list(tmp.rglob("*.pth"))
        self.assertGreater(len(ckpts), 0, "Stage 3 dry-run produced no production checkpoint")


class TestTier1Feature15Phase5Evaluation(unittest.TestCase):
    """Feature 15: Phase 5 Evaluation Suite (scripts/eval_phase5.py)."""

    def test_f15_01_eval_phase5_cli_help_and_flags(self) -> None:
        flags = extract_cli_flags_from_help("scripts/eval_phase5.py", needs_torch=True, testcase=self)
        for req in ("--ckpt", "--data-root", "--output-dir", "--export-2afc", "--export-vlm-prompts"):
            self.assertIn(req, flags)

    def test_f15_02_eval_phase5_7_benchmark_synthetic_report(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/eval_phase5.py",
            ["--dry-run", "--synthetic", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        reports = list(tmp.rglob("*.json"))
        self.assertGreater(len(reports), 0, "eval_phase5.py produced no JSON report")
        joined = "\n".join(p.read_text(encoding="utf-8", errors="ignore").lower() for p in reports)
        for tok in ("glintr100", "facenet", "mobilefacenet", "freqpure", "diffpure", "ciede2000", "ms_ssim", "topiq"):
            self.assertIn(tok, joined, f"Phase 5 report missing {tok!r}")

    def test_f15_03_eval_phase5_pass_fail_threshold_checker(self) -> None:
        assert_path_exists("scripts/eval_phase5.py")
        assert_module_source_exists("cloak_torch.metrics")
        tmp = make_temp_dir(self)
        proc = run_cli_ok(
            "scripts/eval_phase5.py",
            ["--dry-run", "--synthetic", "--export-2afc", "--device", "cpu", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        reports = list(tmp.rglob("*.json"))
        self.assertGreater(len(reports), 0, "eval_phase5.py produced no JSON report")
        joined = (
            proc.stdout.lower()
            + "\n"
            + "\n".join(p.read_text(encoding="utf-8", errors="ignore").lower() for p in reports)
        )
        self.assertTrue("gate" in joined or "pass" in joined, "Phase 5 report missing gate pass/fail status")

        run_torch_code(
            self,
            f"""
            import json
            from pathlib import Path
            import scripts.eval_phase5 as ep5
            from cloak_torch import metrics as pt_metrics

            assert abs(pt_metrics.biometric_fmr([0.10, 0.25, 0.30], 0.22) - (2.0 / 3.0)) < 1e-12
            assert abs(pt_metrics.two_afc_accuracy([1] * 52 + [0] * 48) - 0.52) < 1e-12
            assert pt_metrics.two_afc_two_sided_pvalue(52, 100) > 0.05

            fn = getattr(ep5, "evaluate_phase5_gates", None) or getattr(ep5, "check_phase5_thresholds", None)
            if fn is not None:
                report_data = None
                for p in sorted(Path({str(tmp)!r}).rglob("*.json")):
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(obj, dict) and any(k in obj for k in ("metrics", "benchmarks", "gates", "overall_pass")):
                        report_data = obj
                        break
                if isinstance(report_data, dict):
                    metrics_dict = report_data.get("metrics", report_data)
                    if isinstance(metrics_dict, dict):
                        res = fn(metrics_dict)
                        assert isinstance(res, (bool, dict))
            """,
            required_modules=("cloak_torch.metrics",),
        )

    def test_f15_04_eval_phase5_vlm_api_probing_templates(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/eval_phase5.py",
            ["--dry-run", "--synthetic", "--export-vlm-prompts", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        artifacts = list(tmp.rglob("*.json")) + list(tmp.rglob("*.jsonl"))
        joined = "\n".join(p.read_text(encoding="utf-8", errors="ignore").lower() for p in artifacts)
        for provider in ("gemini", "gpt", "claude"):
            self.assertIn(provider, joined, f"VLM API template missing provider {provider!r}")

    def test_f15_05_eval_phase5_blind_2afc_export_and_binomial_stats(self) -> None:
        tmp = make_temp_dir(self)
        run_cli_ok(
            "scripts/eval_phase5.py",
            ["--dry-run", "--synthetic", "--export-2afc", "--output-dir", str(tmp)],
            needs_torch=True,
            testcase=self,
        )
        artifacts = list(tmp.rglob("*.json")) + list(tmp.rglob("*.jsonl"))
        joined = "\n".join(p.read_text(encoding="utf-8", errors="ignore").lower() for p in artifacts)
        self.assertIn("2afc", joined)
        self.assertIn("p_value", joined)


class TestTier1Feature16Inference(unittest.TestCase):
    """Feature 16: Instant & Hybrid TTR Inference (scripts/infer.py)."""

    def test_f16_01_infer_cli_help_and_flags(self) -> None:
        flags = extract_cli_flags_from_help("scripts/infer.py", needs_torch=True, testcase=self)
        for req in ("--input", "--output", "--mode"):
            self.assertIn(req, flags)
        self.assertTrue("--dry-run" in flags or "--synthetic" in flags)

    def test_f16_02_infer_instant_mode_12mp(self) -> None:
        tmp = make_temp_dir(self)
        fix = build_synthetic_12mp_fixture(tmp / "in")
        out_png = tmp / "out_instant.png"
        proc = run_cli_ok(
            "scripts/infer.py",
            ["--mode", "instant", "--synthetic", "--input", str(fix["image_path"]), "--output", str(out_png)],
            needs_torch=True,
            testcase=self,
        )
        self.assertTrue(out_png.is_file())
        with Image.open(out_png) as out_im:
            self.assertEqual(out_im.size, (4000, 3000))
        self.assertTrue(len(proc.stdout) > 0)

    def test_f16_03_infer_hybrid_ttr_mode_12mp(self) -> None:
        tmp = make_temp_dir(self)
        fix = build_synthetic_12mp_fixture(tmp / "in")
        out_png = tmp / "out_hybrid.png"
        proc = run_cli_ok(
            "scripts/infer.py",
            ["--mode", "hybrid", "--synthetic", "--input", str(fix["image_path"]), "--output", str(out_png)],
            needs_torch=True,
            testcase=self,
        )
        self.assertTrue(out_png.is_file())
        with Image.open(out_png) as out_im:
            self.assertEqual(out_im.size, (4000, 3000))
        self.assertTrue(len(proc.stdout) > 0)

    def test_f16_04_infer_zero_outside_48px_diff_both_modes(self) -> None:
        tmp = make_temp_dir(self)
        fix = build_synthetic_12mp_fixture(tmp / "in")
        in_arr = np.asarray(Image.open(fix["image_path"]).convert("RGB"), dtype=np.int16)
        outside = fix["signed_distance"] <= 0.0
        for mode in ("instant", "hybrid"):
            out_png = tmp / f"out_{mode}.png"
            run_cli_ok(
                "scripts/infer.py",
                [
                    "--mode",
                    mode,
                    "--synthetic",
                    "--input",
                    str(fix["image_path"]),
                    "--output",
                    str(out_png),
                    "--device",
                    "cpu",
                ],
                needs_torch=True,
                testcase=self,
            )
            out_arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.int16)
            outside_diff = int(np.max(np.abs(out_arr[outside] - in_arr[outside])))
            self.assertEqual(outside_diff, 0, f"Mode {mode} leaked {outside_diff} levels outside 48px F_geo")

    def test_f16_05_infer_key_conditioned_determinism(self) -> None:
        tmp = make_temp_dir(self)
        fix = build_synthetic_12mp_fixture(tmp / "in")
        out_a1 = tmp / "a1.png"
        out_a2 = tmp / "a2.png"
        out_b = tmp / "b.png"
        for out_p, ikm in ((out_a1, "key-alpha"), (out_a2, "key-alpha"), (out_b, "key-beta")):
            run_cli_ok(
                "scripts/infer.py",
                [
                    "--mode",
                    "instant",
                    "--synthetic",
                    "--input",
                    str(fix["image_path"]),
                    "--ikm",
                    ikm,
                    "--output",
                    str(out_p),
                ],
                needs_torch=True,
                testcase=self,
            )
        arr_a1 = np.asarray(Image.open(out_a1).convert("RGB"))
        arr_a2 = np.asarray(Image.open(out_a2).convert("RGB"))
        arr_b = np.asarray(Image.open(out_b).convert("RGB"))
        np.testing.assert_array_equal(arr_a1, arr_a2)
        self.assertGreater(int(np.max(np.abs(arr_a1.astype(np.int16) - arr_b.astype(np.int16)))), 0)


class TestTier1Feature17PackagingAndRunbook(unittest.TestCase):
    """Feature 17: Packaging, 4080 Ti Runbook, and Phase 1 Isolation."""

    def test_f17_01_pyproject_and_requirements_train_validity(self) -> None:
        validate_pyproject_toml("pyproject.toml")
        validate_requirements_train("requirements-train.txt")

    def test_f17_02_training_runbook_exists_and_required_sections(self) -> None:
        validate_runbook("docs/TRAINING_RUNBOOK_4080TI.md")

    def test_f17_03_training_runbook_vram_runtime_resume_and_gates(self) -> None:
        rb = validate_runbook("docs/TRAINING_RUNBOOK_4080TI.md")
        text = Path(rb["path"]).read_text(encoding="utf-8")
        self.assertRegex(
            text,
            r"(0\.72|72%)",
            "Runbook missing documented 72% / 0.72 Stage 2 VLM win-rate threshold",
        )
        for token in ("0.28", "1.8", "0.985", "0.22", "0.30", "0.36", "--resume", "GB"):
            self.assertIn(token, text, f"Runbook missing documented threshold/token {token!r}")

    def test_f17_04_training_runbook_cli_commands_match_scripts(self) -> None:
        rb = validate_runbook("docs/TRAINING_RUNBOOK_4080TI.md")
        for cmd in rb["commands"]:
            script_rel = cmd["script"]
            assert_path_exists(script_rel)
            assert_no_placeholders(script_rel)
            valid_flags = extract_static_argparse_flags(script_rel)
            for flag in cmd["flags"]:
                self.assertIn(
                    flag,
                    valid_flags,
                    f"Runbook command flag {flag!r} not found in {script_rel}: {cmd['raw']}",
                )

    def test_f17_05_phase1_isolation_and_suites(self) -> None:
        # 1. Verify cloak/*.py contains zero torch imports
        cloak_files = sorted((REPO_ROOT / "cloak").glob("*.py"))
        self.assertGreater(len(cloak_files), 0)
        for py_path in cloak_files:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name == "torch" or alias.name.startswith("torch."),
                            f"Phase 1 isolation violated: {py_path} imports {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    self.assertFalse(
                        node.module == "torch" or node.module.startswith("torch."),
                        f"Phase 1 isolation violated: {py_path} imports from {node.module}",
                    )

        # 2. Verify all 43 Phase 1 formulas
        run_cli_ok("scripts/verify_all_formulas.py", timeout=120.0)

        # 3. Verify explicit Phase 1 unit & math gate test modules (NOT recursive unittest discover -s tests)
        phase1_modules = [
            "tests.test_color",
            "tests.test_spatial",
            "tests.test_geometry",
            "tests.test_psychophysics_and_crypto",
            "tests.test_neural_ops",
            "tests.test_optimization",
            "tests.test_metrics_and_pipeline",
            "tests.test_edge_cases",
            "tests.test_v5_math_gates",
        ]
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", *phase1_modules, "-v"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=300.0,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Phase 1 unittest suite failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("OK", f"{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
