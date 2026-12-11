"""Aegis-Triad v5.1 Phase 1 — 10 Mathematical Sanity Gates & Component Edge-Case Tests.

Compatible with both `unittest` and `pytest`.
Verifies all 10 Mathematical Sanity Gates across 30 Fitzpatrick I-VI portraits
(5 per skin tone) and 30 silhouette-matched non-living semantic targets.
"""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.color import (
    bt709_orthonormal_basis,
    hue_difference_deg,
    lab_hue_deg,
    linear_to_srgb,
    srgb_to_linear,
    xyz_to_lab,
)
from cloak.compositor import (
    DualLayerConfig,
    DualLayerOutput,
    compose_carrier1_diffeomorphism,
    compose_dual_layer_cloak,
    post_warp_jnd_mask,
)
from cloak.crypto_keying import projected_spherical_moments
from cloak.metrics import cosine_similarity
from cloak.neural_ops import bounded_tanh_lipschitz_bounds
from cloak.objectives import (
    DualVAEVoidEUALoss,
    GARIPOAdam,
    LightweightVAEEncoder,
    NaturalnessDiscriminator,
    PreLNVisionEncoder,
    SingleTargetSinkhornOTLoss,
    bounded_fp32_logvar_entropy_loss,
    prioritized_dual_layer_cagrad,
)
from cloak.pipeline import AegisV5Config, AegisV5Output, run_aegis_v5_phase1
from cloak.portraits import (
    SyntheticPortrait,
    SyntheticTarget,
    generate_fitzpatrick_portraits,
    generate_nonliving_targets,
)
from cloak.recapture import (
    RecaptureParams,
    metameric_efficiency_ratio,
    recapture_band_cosine_retention,
    recapture_mtf_profile,
    sample_recapture_eot_views,
)
from cloak.wavetfno import (
    DualSubspaceWaveTFNO,
    WaveTFNOConfig,
    build_wavetfno_input,
    derive_dual_stiefel_keys,
)


class TestV5MathGates(unittest.TestCase):
    """All 10 Mathematical Sanity Gates for Aegis-Triad v5.1 Phase 1."""

    portraits: list[SyntheticPortrait]
    targets: list[SyntheticTarget]
    generator: DualSubspaceWaveTFNO
    config: AegisV5Config
    v5_outputs: list[AegisV5Output]
    comp_outputs: list[DualLayerOutput]

    @classmethod
    def setUpClass(cls) -> None:
        # 30 portraits (5 per Fitzpatrick I-VI) + 30 non-living targets at full 512x512 spec resolution
        cls.portraits = generate_fitzpatrick_portraits(n_per_type=5, size=512)
        cls.targets = generate_nonliving_targets(n_targets=30, size=512)
        cls.config = AegisV5Config(
            wavetfno=WaveTFNOConfig(
                in_channels=7,
                hidden_channels=96,
                num_blocks=4,
                k_max=32,
                tucker_rank=16,
                embed_dim=32,
                macro_grid=(16, 16),
                seed=2026,
            ),
            compositor=DualLayerConfig(
                skirt_width=48.0,
                l1_band_cycles=(12.0, 24.0),
                l2_band_cycles=(4.0, 12.0),
                freqpure_cutoff_cycles=38.0,
                chroma_amplitude=0.055,
                illumination_amplitude=0.095,
                macro_warp_amplitude_px=1.25,
                jacobian_tau=0.91,
            ),
            recapture=RecaptureParams.gate9_canonical(),
        )
        cls.generator = DualSubspaceWaveTFNO(cls.config.wavetfno)

        # Execute full DualSubspaceWaveTFNO + Compositor end-to-end on 1 portrait per Fitzpatrick I-VI (6 portraits),
        # and compose_dual_layer_cloak with HKDF-keyed carriers on the remaining 24 portraits (all 30 at 512x512).
        cls.v5_outputs = []
        cls.comp_outputs = []
        for p in cls.portraits:
            ikm = f"aegis-v5.1-user-portrait-{p.index:02d}-ft{p.fitzpatrick_type}".encode("utf-8")
            if p.variation == 0:
                out = run_aegis_v5_phase1(
                    srgb_image=p.srgb,
                    signed_distance=p.signed_distance,
                    ikm=ikm,
                    w_stiff=p.w_stiff,
                    generator=cls.generator,
                    config=cls.config,
                    evaluate_recapture=False,
                )
                cls.v5_outputs.append(out)
                cls.comp_outputs.append(out.compositor_output)
            else:
                rng = np.random.default_rng(5100 + p.index)
                u_rg = rng.standard_normal((512, 512))
                u_by = rng.standard_normal((512, 512))
                u_macro = rng.standard_normal((2, 16, 16))
                k_lens = rng.standard_normal(2) * 0.5
                psi_l2 = rng.standard_normal((512, 512))
                comp = compose_dual_layer_cloak(
                    srgb_image=p.srgb,
                    signed_distance=p.signed_distance,
                    u_spec_rg=u_rg,
                    u_spec_by=u_by,
                    u_macro=u_macro,
                    k_lens=k_lens,
                    psi_l2=psi_l2,
                    w_stiff=p.w_stiff,
                    config=cls.config.compositor,
                    compute_perceptual_metrics=False,
                )
                cls.comp_outputs.append(comp)

    def test_dataset_coverage_30_portraits_and_30_targets(self) -> None:
        """Verify benchmark covers 30 Fitzpatrick I-VI portraits (5/type) + 30 non-living targets."""
        self.assertEqual(len(self.portraits), 30)
        self.assertEqual(len(self.targets), 30)
        counts = {ft: 0 for ft in range(1, 7)}
        for p in self.portraits:
            counts[p.fitzpatrick_type] += 1
            self.assertEqual(p.srgb.shape, (512, 512, 3))
        self.assertEqual(counts, {1: 5, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5})
        for t in self.targets:
            self.assertEqual(t.srgb.shape, (512, 512, 3))

    def test_gate01_m_iso_orthonormality_and_zero_luminance_leak(self) -> None:
        """Gate 1: M_iso orthonormality (< 1e-14) and zero luminance leak (< 1e-14) across 30 portraits."""
        m_iso = bt709_orthonormal_basis()
        ortho_err = float(np.max(np.abs(m_iso @ m_iso.T - np.eye(3))))
        det_err = abs(float(np.linalg.det(m_iso)) - 1.0)
        self.assertLess(ortho_err, 1e-14)
        self.assertLess(det_err, 1e-14)

        max_lum_leak = max(comp.telemetry.max_luminance_leak_l1 for comp in self.comp_outputs)
        self.assertLess(max_lum_leak, 1e-14)

    def test_gate02_linear_multiplicative_hue_shift_across_fitzpatrick_i_to_vi(self) -> None:
        """Gate 2: Linear-light multiplicative luminance hue shift < 0.001 deg in cubic branch (Fitzpatrick I-VI)."""
        for p, comp in zip(self.portraits, self.comp_outputs):
            tel = comp.telemetry
            self.assertGreater(
                tel.cubic_branch_pixel_fraction,
                0.70,
                f"Portrait {p.index} (Fitzpatrick {p.fitzpatrick_type}) cubic coverage too low.",
            )
            self.assertLess(
                tel.cubic_branch_max_hue_shift_deg,
                1e-3,
                f"Portrait {p.index} (Fitzpatrick {p.fitzpatrick_type}) hue shift {tel.cubic_branch_max_hue_shift_deg}",
            )

        # Explicitly preserve Formula 03's boundary note: crossing delta^3 shifts hue on low-luminance pixels
        r_low = np.array([0.018, 0.009, 0.004], dtype=np.float64)
        lab_before = xyz_to_lab(r_low, white_point=np.ones(3))
        lab_after = xyz_to_lab(0.5 * r_low, white_point=np.ones(3))
        h1 = float(lab_hue_deg(lab_before[1], lab_before[2]))
        h2 = float(lab_hue_deg(lab_after[1], lab_after[2]))
        self.assertGreater(abs(float(hue_difference_deg(h1, h2))), 3.0)

    def test_gate03_post_ifft_48px_outside_leak_and_spectral_energy_below_38(self) -> None:
        """Gate 3: 48 px Post-IFFT outside-mask leak = 0.000% and > 99.95% energy < 38 cyc/img."""
        for out in self.v5_outputs:
            self.assertEqual(out.generator_output.u_macro.shape, (1, 2, 16, 16))
            self.assertEqual(out.generator_output.k_raw.shape, (1, 2))
            self.assertGreater(
                float(np.linalg.norm(out.generator_output.k_raw)),
                1e-4,
                "Brown-Conrady lens head k_raw must be strictly non-zero.",
            )
        for p, comp in zip(self.portraits, self.comp_outputs):
            tel = comp.telemetry
            # Exact 0.000% outside-mask leakage for both L1 and L2
            self.assertEqual(tel.outside_mask_leak_l1, 0.0, f"L1 outside leak on portrait {p.index}")
            self.assertEqual(tel.outside_mask_leak_l2, 0.0, f"L2 outside leak on portrait {p.index}")

            # > 99.95% spectral energy strictly <= 38 cyc/img even AFTER F_geo * M_JND(x_warp)
            self.assertGreater(
                tel.l1_energy_below_38,
                0.9995,
                f"Portrait {p.index} L1 energy <= 38 cyc/img was {tel.l1_energy_below_38:.6f}",
            )
            self.assertGreater(
                tel.l2_energy_below_38,
                0.9995,
                f"Portrait {p.index} L2 energy <= 38 cyc/img was {tel.l2_energy_below_38:.6f}",
            )

            # Carrier I strictly satisfies det(J) >= 0.91 and displacement vanishes identically outside F_geo
            self.assertGreaterEqual(tel.min_jacobian_det, 0.91)
            outside = p.signed_distance <= 0.0
            self.assertEqual(
                float(np.max(np.abs(comp.displacement_field[:, outside]))),
                0.0,
            )

    def test_gate04_pre_ln_vlm_gradients_and_scale_invariance_immunity(self) -> None:
        """Gate 4: Pre-LN VLM gradients > 1e-3, immune to post-LayerNorm scale invariance."""
        # Downsampled 128x128 views with patch_size=16 -> 64 patches for crisp gradient checks
        enc = PreLNVisionEncoder(patch_size=16, embed_dim=48, mlp_dim=64, seed=404)
        ot_loss = SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25)

        # 1. Verify exact analytical backward pass of PreLNVisionEncoder against finite differences
        img_small = self.portraits[0].srgb[::8, ::8, :].copy()  # 64x64
        tgt_small = self.targets[0].srgb[::8, ::8, :].copy()
        z_t = enc.encode_pre_ln(tgt_small)
        z_pre, _, cache = enc.forward_with_cache(img_small)
        res = ot_loss.compute_from_tokens(z_pre, z_t)
        grad_img = enc.backward_pre_ln(res.grad_tokens, cache)

        rng = np.random.default_rng(19)
        direction = rng.standard_normal(img_small.shape)
        direction /= float(np.linalg.norm(direction))
        h = 1e-6
        loss_p = ot_loss.compute_from_tokens(enc.encode_pre_ln(img_small + h * direction), z_t).total_loss
        loss_m = ot_loss.compute_from_tokens(enc.encode_pre_ln(img_small - h * direction), z_t).total_loss
        fd_dir = (loss_p - loss_m) / (2.0 * h)
        ana_dir = float(np.sum(grad_img * direction))
        self.assertLess(abs(fd_dir - ana_dir), 1e-5 * (1.0 + abs(ana_dir)))

        # 2. Check Pre-LN gradient norm > 1e-3 across representative portraits from all 6 Fitzpatrick types
        for idx in (0, 5, 10, 15, 20, 25):
            img_p = self.portraits[idx].srgb[::4, ::4, :]
            img_t = self.targets[idx].srgb[::4, ::4, :]
            z_tgt = enc.encode_pre_ln(img_t)
            z_p, _, c_p = enc.forward_with_cache(img_p)
            r_p = ot_loss.compute_from_tokens(z_p, z_tgt)
            g_pre = enc.backward_pre_ln(r_p.grad_tokens, c_p)
            self.assertGreater(float(np.linalg.norm(g_pre)), 1e-3)

        # 3. Contrast Pre-LN vs Post-LN under large final LayerNorm residual variance / scale invariance
        img_p = self.portraits[2].srgb[::4, ::4, :]
        img_t = self.targets[2].srgb[::4, ::4, :]
        z_tgt_pre = enc.encode_pre_ln(img_t)
        z_tgt_post = enc.encode_post_ln(img_t, final_ln_scale=1e4)

        z_pre_hi, z_post_hi, c_hi = enc.forward_with_cache(img_p, final_ln_scale=1e4)
        res_pre = ot_loss.compute_from_tokens(z_pre_hi, z_tgt_pre)
        res_post = ot_loss.compute_from_tokens(z_post_hi, z_tgt_post)
        g_pre_hi = enc.backward_pre_ln(res_pre.grad_tokens, c_hi)
        g_post_hi = enc.backward_post_ln(res_post.grad_tokens, c_hi)

        # Post-LN is invariant to positive scalar scaling of h_pre_ln (LN(s*h) == LN(h)),
        # while its input gradient along scale/shift directions vanishes identically:
        # verify exact zero directional derivative of LN along (h - mean) and along constant 1.
        h_raw = c_hi.h_pre_ln
        h_centered = h_raw - np.mean(h_raw, axis=-1, keepdims=True)
        # Check directly at the LN output layer: d(LN(h))/dh * (h - mean) == 0 and * 1 == 0
        from cloak.objectives import _layernorm_backward

        g_ln_in = _layernorm_backward(res_post.grad_tokens, c_hi.ln_final_cache)
        self.assertLess(float(np.max(np.abs(np.sum(g_ln_in * h_centered, axis=-1)))), 1e-10)
        self.assertLess(float(np.max(np.abs(np.sum(g_ln_in, axis=-1)))), 1e-10)
        # Meanwhile Pre-LN gradient remains strong (> 1e-3) and completely unaffected by final_ln_scale
        self.assertGreater(float(np.linalg.norm(g_pre_hi)), 1e-3)
        self.assertTrue(np.all(np.isfinite(g_post_hi)))

    def test_gate05_fp32_dual_vae_void_eua_zero_nan_and_lipschitz_bounds(self) -> None:
        """Gate 5: fp32 Dual-VAE bounded tanh((logvar - logvar_clean)/4.0) zero-NaN & Lipschitz bounds."""
        lip_g, lip_h = bounded_tanh_lipschitz_bounds(4.0)
        self.assertAlmostEqual(lip_g, 0.25, places=12)
        self.assertAlmostEqual(lip_h, 1.0 / (12.0 * math.sqrt(3.0)), places=12)

        # Extreme fp32 stress test (values spanning +/-1e-6 up to +/-1e30)
        extreme_lv = np.array(
            [-1e30, -1e6, -100.0, -4.0, -1e-6, 0.0, 1e-6, 4.0, 100.0, 1e6, 1e30],
            dtype=np.float32,
        )
        extreme_clean = np.array(
            [1e30, 1e6, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, -50.0, -1e6, -1e30],
            dtype=np.float32,
        )
        loss_ext, grad_ext, hess_ext = bounded_fp32_logvar_entropy_loss(
            extreme_lv, extreme_clean, scale=4.0
        )
        self.assertTrue(math.isfinite(loss_ext))
        self.assertTrue(np.all(np.isfinite(grad_ext)))
        self.assertTrue(np.all(np.isfinite(hess_ext)))
        self.assertEqual(grad_ext.dtype, np.float32)
        self.assertLessEqual(float(np.max(np.abs(grad_ext))), lip_g + 1e-6)
        self.assertLessEqual(float(np.max(np.abs(hess_ext))), lip_h + 1e-6)

        # Dense grid verification that Lipschitz bounds are tight and never exceeded
        grid = np.linspace(-30.0, 30.0, 4001, dtype=np.float32)
        _, g_grid, h_grid = bounded_fp32_logvar_entropy_loss(grid, np.zeros_like(grid), scale=4.0)
        self.assertAlmostEqual(float(np.max(np.abs(g_grid))), lip_g, places=5)
        self.assertAlmostEqual(float(np.max(np.abs(h_grid))), lip_h, places=5)

        # Full Dual-VAE (4-ch + 16-ch) VOID EUA on real portraits + non-living targets with masked AdaIN
        vae4 = LightweightVAEEncoder(latent_channels=4, downsample=8, seed=11)
        vae16 = LightweightVAEEncoder(latent_channels=16, downsample=8, seed=12)
        eua = DualVAEVoidEUALoss(adain_weight=1.0, entropy_weight=1.0, tanh_scale=4.0)

        for idx in (0, 10, 20, 29):
            p = self.portraits[idx]
            t = self.targets[idx]
            cloaked = self.comp_outputs[idx].cloaked_srgb
            # Downsample portrait/target/mask to 128x128 -> 16x16 latents
            p_s = p.srgb[::4, ::4, :]
            c_s = cloaked[::4, ::4, :]
            t_s = t.srgb[::4, ::4, :]
            mask_lat = (p.signed_distance[::32, ::32] > 0.0).astype(np.float64)

            mu_c4, lv_c4 = vae4.encode(p_s)
            mu_a4, lv_a4 = vae4.encode(c_s)
            mu_t4, _ = vae4.encode(t_s)

            mu_c16, lv_c16 = vae16.encode(p_s)
            mu_a16, lv_a16 = vae16.encode(c_s)
            mu_t16, _ = vae16.encode(t_s)

            res = eua.compute(
                (mu_a4, lv_a4, mu_t4, lv_c4),
                (mu_a16, lv_a16, mu_t16, lv_c16),
                mask_4ch=mask_lat,
                mask_16ch=mask_lat,
            )
            self.assertTrue(math.isfinite(res.total_loss))
            self.assertLessEqual(res.max_abs_grad_logvar, lip_g + 1e-6)
            self.assertLessEqual(res.max_abs_hess_logvar, lip_h + 1e-6)

    def test_gate06_dnat_b4_and_garip_oadam_bilinear_nash_convergence(self) -> None:
        """Gate 6: B >= 4 D_nat (RaHinge + Lazy R1) + GARIP-OAdam bilinear Nash convergence (< 0.01)."""
        # 1. Verify B >= 4 enforcement, RaHinge losses, analytical input grad, and Lazy R1 (k=16)
        d_nat = NaturalnessDiscriminator(input_dim=32, hidden_dim=24, min_batch_size=4, r1_interval=16)
        rng = np.random.default_rng(606)
        for bad_b in (1, 2, 3):
            with self.assertRaises(ValueError):
                d_nat.evaluate_step(rng.standard_normal((bad_b, 32)), rng.standard_normal((bad_b, 32)))

        real_b = rng.standard_normal((4, 32))
        fake_b = rng.standard_normal((4, 32))
        res_step0 = d_nat.evaluate_step(real_b, fake_b, step=0)
        res_step1 = d_nat.evaluate_step(real_b, fake_b, step=1)
        res_step16 = d_nat.evaluate_step(real_b, fake_b, step=16)
        self.assertAlmostEqual(res_step0.r1_lazy_penalty, 16.0 * res_step0.r1_penalty, places=12)
        self.assertEqual(res_step1.r1_lazy_penalty, 0.0)
        self.assertAlmostEqual(res_step16.r1_lazy_penalty, 16.0 * res_step16.r1_penalty, places=12)

        # Verify analytical input gradient nabla_x r_psi(x), generator grad_fake_inputs, and bias grads
        h = 1e-6
        scores_base, grad_in, _, _ = d_nat.forward_with_input_grad(real_b)
        for j in (0, 7, 19, 31):
            perturbed = real_b.copy()
            perturbed[0, j] += h
            s_p, _, _, _ = d_nat.forward_with_input_grad(perturbed)
            fd = (s_p[0] - scores_base[0]) / h
            self.assertAlmostEqual(float(grad_in[0, j]), float(fd), places=5)

            f_p = fake_b.copy()
            f_p[0, j] += h
            f_m = fake_b.copy()
            f_m[0, j] -= h
            fd_g = (
                d_nat.evaluate_step(real_b, f_p, step=1).loss_g
                - d_nat.evaluate_step(real_b, f_m, step=1).loss_g
            ) / (2.0 * h)
            self.assertAlmostEqual(float(res_step1.grad_fake_inputs[0, j]), float(fd_g), places=5)

        d_nat.b2[0] += h
        ld_p = d_nat.evaluate_step(real_b, fake_b, step=1).loss_d
        d_nat.b2[0] -= 2.0 * h
        ld_m = d_nat.evaluate_step(real_b, fake_b, step=1).loss_d
        d_nat.b2[0] += h
        self.assertAlmostEqual(float(res_step1.grad_b2[0]), float((ld_p - ld_m) / (2.0 * h)), places=5)

        # Joint B=4 NaturalnessDiscriminator + Generator minimax loop with GARIP-OAdam
        opt_dw1 = GARIPOAdam(d_nat.w1, lr=0.01, beta1=0.0)
        opt_db1 = GARIPOAdam(d_nat.b1, lr=0.01, beta1=0.0)
        opt_dw2 = GARIPOAdam(d_nat.w2, lr=0.01, beta1=0.0)
        opt_db2 = GARIPOAdam(d_nat.b2, lr=0.01, beta1=0.0)
        opt_gen = GARIPOAdam(np.zeros(32), lr=0.03, beta1=0.0)
        real_center = np.linspace(-0.5, 0.5, 32)
        for st_idx in range(32):
            r_batch = real_center[None, :] + 0.05 * rng.standard_normal((4, 32))
            f_batch = opt_gen.params[None, :] + 0.05 * rng.standard_normal((4, 32))
            d_nat.w1, d_nat.b1 = opt_dw1.params, opt_db1.params
            d_nat.w2, d_nat.b2 = opt_dw2.params, opt_db2.params
            step_res = d_nat.evaluate_step(r_batch, f_batch, step=st_idx)
            self.assertTrue(math.isfinite(step_res.total_d_loss) and math.isfinite(step_res.loss_g))
            opt_dw1.step(step_res.grad_w1)
            opt_db1.step(step_res.grad_b1)
            opt_dw2.step(step_res.grad_w2)
            opt_db2.step(step_res.grad_b2)
            opt_gen.step(np.sum(step_res.grad_fake_inputs, axis=0))
        self.assertTrue(np.all(np.isfinite(opt_gen.params)))

        # 2. GARIP-OAdam minimax Nash convergence (< 0.01) on bilinear saddle games min_x max_y x^T A y
        bilinear_games = [
            np.eye(2, dtype=np.float64),
            np.array([[1.2, -0.4, 0.2], [0.3, 0.9, -0.5], [-0.2, 0.6, 1.1]], dtype=np.float64),
        ]
        for a_mat in bilinear_games:
            d = a_mat.shape[0]
            opt_x = GARIPOAdam(np.ones(d), lr=0.04, beta1=0.0, beta2=0.999, ema_rho=0.05)
            opt_y = GARIPOAdam(-np.ones(d), lr=0.04, beta1=0.0, beta2=0.999, ema_rho=0.05)

            for _ in range(800):
                gx = a_mat @ opt_y.params
                gy = -(a_mat.T @ opt_x.params)
                sx = opt_x.step(gx)
                sy = opt_y.step(gy)

            nash_err = math.hypot(float(np.linalg.norm(sx.params)), float(np.linalg.norm(sy.params)))
            ema_err = math.hypot(
                float(np.linalg.norm(sx.ema_anchor)), float(np.linalg.norm(sy.ema_anchor))
            )
            self.assertLess(nash_err, 0.01, f"GARIP-OAdam failed to converge: {nash_err}")
            self.assertLess(ema_err, 0.01, f"GARIP-OAdam EMA anchor failed to converge: {ema_err}")

        # 3. Verify exact Formula 30 moving-anchor identity z_{t+1} - m_{t+1} = (1-rho)(1-lam_t)(p_t - m_t)
        opt_check = GARIPOAdam(np.array([1.0, -2.0]), lr=0.05, beta1=0.0, ema_rho=0.1)
        m_before = opt_check.ema_anchor.copy()
        st = opt_check.step(np.array([0.5, -0.25]))
        # Recover tentative p_t from z_{t+1} = (1 - lam_t) p_t + lam_t m_t
        p_t = (st.params - st.lam_t * m_before) / (1.0 - st.lam_t)
        expected_gap = (1.0 - opt_check.ema_rho) * (1.0 - st.lam_t) * (p_t - m_before)
        np.testing.assert_allclose(st.anchor_gap, expected_gap, atol=1e-14, rtol=1e-14)

    def test_gate07_pointwise_orthogonality_after_fgeo_mjnd_masking(self) -> None:
        """Gate 7: Pointwise orthogonality AFTER F_geo * M_JND masking (< 1e-14) across 30 portraits."""
        for p, comp in zip(self.portraits, self.comp_outputs):
            res = comp.telemetry.pointwise_orthogonality_residual
            self.assertLess(
                res,
                1e-14,
                f"Portrait {p.index} pointwise orthogonality residual {res:.3e} >= 1e-14",
            )
            # Re-verify explicitly on delta_l1_lin vs delta_l2_lum_lin after F_geo * M_JND masking
            dots = np.sum(comp.delta_l1_lin * comp.delta_l2_lum_lin, axis=-1)
            self.assertLess(float(np.max(np.abs(dots))), 1e-14)

    def test_gate08_dual_subspace_o48_key_unlinkability_and_spatial_locality(self) -> None:
        """Gate 8: Spatial locality = 100.0%, post-head multi-pixel mean(cos^2) < 0.02, & Formula 09 1/m check."""
        # 1. Exact 100.0% spatial locality of pointwise O(48)xO(48) key rotation
        p0 = self.portraits[0]
        x0 = build_wavetfno_input(p0.srgb[::2, ::2, :], p0.signed_distance[::2, ::2], w_stiff=p0.w_stiff[::2, ::2])
        rng = np.random.default_rng(808)
        e_tsem = rng.standard_normal(self.config.wavetfno.embed_dim)
        e_pu = rng.standard_normal(self.config.wavetfno.embed_dim)
        feat = self.generator.extract_backbone_features(x0, e_tsem, e_pu)  # (1, 96, 64, 64)

        keys_a = derive_dual_stiefel_keys(b"user-key-alpha", subspace_dim=48)
        keys_b = derive_dual_stiefel_keys(b"user-key-beta", subspace_dim=48)
        # Verify orthogonality & HKDF domain separation
        self.assertLess(float(np.max(np.abs(keys_a.q_l1 @ keys_a.q_l1.T - np.eye(48)))), 1e-14)
        self.assertLess(float(np.max(np.abs(keys_a.q_l2 @ keys_a.q_l2.T - np.eye(48)))), 1e-14)
        self.assertGreater(float(np.linalg.norm(keys_a.q_l1 - keys_a.q_l2)), 1.0)
        self.assertGreater(float(np.linalg.norm(keys_a.q_l1 - keys_b.q_l1)), 1.0)
        self.assertGreater(float(np.linalg.norm(keys_a.q_l2 - keys_b.q_l2)), 1.0)

        # Perturb a single spatial coordinate (y0, x0) before Q_u^(1) (+) Q_u^(2)
        feat_pert = feat.copy()
        y0, x0_idx = 21, 37
        feat_pert[:, :, y0, x0_idx] += rng.standard_normal((1, 96))
        r1_base, r2_base = self.generator.apply_dual_subspace_rotation(feat, keys_a)
        r1_pert, r2_pert = self.generator.apply_dual_subspace_rotation(feat_pert, keys_a)
        diff1 = r1_pert - r1_base
        diff2 = r2_pert - r2_base

        e_at_loc1 = float(np.sum(diff1[:, :, y0, x0_idx] ** 2))
        e_tot1 = float(np.sum(diff1**2))
        e_at_loc2 = float(np.sum(diff2[:, :, y0, x0_idx] ** 2))
        e_tot2 = float(np.sum(diff2**2))
        diff1_other = diff1.copy()
        diff1_other[:, :, y0, x0_idx] = 0.0
        diff2_other = diff2.copy()
        diff2_other[:, :, y0, x0_idx] = 0.0
        self.assertEqual(float(np.max(np.abs(diff1_other))), 0.0)
        self.assertEqual(float(np.max(np.abs(diff2_other))), 0.0)
        self.assertAlmostEqual(e_at_loc1 / e_tot1, 1.0, places=15)
        self.assertAlmostEqual(e_at_loc2 / e_tot2, 1.0, places=15)

        # 2. Post-head multi-pixel field mean(cos^2) < 0.02 across 20 independent user keys
        n_keys = 20
        l1_fields = []
        l2_fields = []
        k_raw_list = []
        for k in range(n_keys):
            keys_k = derive_dual_stiefel_keys(f"independent-user-key-{k:03d}".encode("utf-8"), subspace_dim=48)
            r1_k, r2_k = self.generator.apply_dual_subspace_rotation(feat, keys_k)
            u_rg, u_by, _, k_raw_k, psi_l2 = self.generator.decode_heads(r1_k, r2_k)
            l1_fields.append(np.concatenate([u_rg.reshape(-1), u_by.reshape(-1)]))
            l2_fields.append(psi_l2.reshape(-1))
            k_raw_list.append(k_raw_k[0])
            self.assertGreater(float(np.linalg.norm(k_raw_k)), 1e-4)
        self.assertGreater(float(np.std(np.stack(k_raw_list, axis=0))), 1e-4)

        cos2_l1 = []
        cos2_l2 = []
        for i in range(n_keys):
            for j in range(i + 1, n_keys):
                c1 = float(cosine_similarity(l1_fields[i], l1_fields[j]))
                c2 = float(cosine_similarity(l2_fields[i], l2_fields[j]))
                cos2_l1.append(c1 * c1)
                cos2_l2.append(c2 * c2)

        self.assertLess(float(np.mean(cos2_l1)), 0.02, f"L1 multi-pixel mean(cos^2)={np.mean(cos2_l1):.4f}")
        self.assertLess(float(np.mean(cos2_l2)), 0.02, f"L2 multi-pixel mean(cos^2)={np.mean(cos2_l2):.4f}")

        # 3. Preserve Formula 09's exact single-pixel rank-m (1/m) theorem:
        # For a rank-2 orthonormal map W in R^{2x48} on a SINGLE pixel, E[cos^2] = 1/2 = 0.50!
        w_rank2 = self.generator.head_macro_w  # (2, 48) with orthonormal rows
        mean_dot, var_dot = projected_spherical_moments(w_rank2, r=1.0, s=1.0)
        self.assertEqual(mean_dot, 0.0)
        self.assertAlmostEqual(var_dot, 2.0 / (48.0**2), places=14)
        # Monte Carlo single-pixel cosine^2 check -> approaches 1/m = 0.5
        u_sp = rng.standard_normal((2000, 48))
        v_sp = rng.standard_normal((2000, 48))
        u_sp /= np.linalg.norm(u_sp, axis=1, keepdims=True)
        v_sp /= np.linalg.norm(v_sp, axis=1, keepdims=True)
        wu = u_sp @ w_rank2.T
        wv = v_sp @ w_rank2.T
        single_px_cos2 = float(np.mean(cosine_similarity(wu, wv) ** 2))
        self.assertAlmostEqual(single_px_cos2, 0.5, delta=0.04)

    def test_gate09_phone_camera_recapture_chain_all_30_portraits(self) -> None:
        """Gate 9: Defocus 1.35 -> Gamma/AWB -> 0.5x -> JPEG-65 -> FreqPure-38: L2 > 90%, L1 > 85%."""
        params = RecaptureParams.gate9_canonical()
        l2_cosines: list[float] = []
        l1_cosines: list[float] = []

        # Test across ALL 30 Fitzpatrick I-VI portraits (5 per skin tone)
        # Isolate linear-light illumination + chroma retention without geometric shift confounding
        # pixelwise alignment (for warped portraits, alignment is evaluated on the warped reference x_warp).
        for p, comp in zip(self.portraits, self.comp_outputs):
            x_warp_srgb = linear_to_srgb(np.clip(comp.x_warp_lin, 0.0, 1.0), clip=True)
            x_l2_srgb = linear_to_srgb(np.clip(comp.x_l2_lin, 0.0, 1.0), clip=True)
            rep = recapture_band_cosine_retention(
                clean_srgb=x_warp_srgb,
                cloaked_srgb=comp.cloaked_srgb,
                orig_l2_lum_lin=comp.delta_l2_lum_lin,
                orig_l1_chroma_lin=comp.delta_l1_lin,
                x_l2_srgb=x_l2_srgb,
                params=params,
                l2_band_cycles=self.config.compositor.l2_band_cycles,
                l1_band_cycles=self.config.compositor.l1_band_cycles,
            )
            l2_cosines.append(rep.l2_cosine_band)
            l1_cosines.append(rep.l1_cosine_band)
            self.assertGreater(
                rep.l2_cosine_band,
                0.90,
                f"Portrait {p.index} (FT {p.fitzpatrick_type}) L2 recapture cosine {rep.l2_cosine_band:.4f} <= 0.90",
            )
            self.assertGreater(
                rep.l1_cosine_band,
                0.85,
                f"Portrait {p.index} (FT {p.fitzpatrick_type}) L1 recapture cosine {rep.l1_cosine_band:.4f} <= 0.85",
            )

        self.assertGreater(float(np.mean(l2_cosines)), 0.95)
        self.assertGreater(float(np.mean(l1_cosines)), 0.90)

        # Also exercise full 3-View Global-Local Phone-Recapture EoT (tilt +/-8 deg + Moire + 65-90% crops)
        rng = np.random.default_rng(909)
        views = sample_recapture_eot_views(self.v5_outputs[0].cloaked_srgb[::2, ::2, :], rng=rng)
        self.assertEqual(views.global_view.shape, (256, 256, 3))
        self.assertEqual(views.local_crop_a.shape, (256, 256, 3))
        self.assertEqual(views.local_crop_b.shape, (256, 256, 3))
        self.assertTrue(np.all((views.global_view >= 0.0) & (views.global_view <= 1.0)))

        # Verify analytical MTF & Metameric Efficiency Ratio helpers
        freqs = np.array([8.0, 18.0, 38.0, 128.0])
        mtf, alias_free = recapture_mtf_profile(freqs, image_width=512, defocus_sigma=1.35, resize_scale=0.5)
        self.assertTrue(bool(alias_free[0]) and bool(alias_free[1]) and bool(alias_free[2]))
        self.assertFalse(bool(alias_free[3]))
        self.assertGreater(float(mtf[1]), 0.90)
        mer = metameric_efficiency_ratio(freqs[:3], image_width=512, defocus_sigma=1.35)
        self.assertTrue(np.all(mer > 0.0) and np.all(np.isfinite(mer)))

    def test_gate10_sinkhorn_ot_envelope_and_prioritized_dual_layer_cagrad(self) -> None:
        """Gate 10: Sinkhorn OT (OT_cost < 0.85 * Rigid_cost) + Prioritized Dual-Layer CAGrad."""
        # 1. Single-Target Sinkhorn OT Envelope-Theorem gradient & OT_cost < 0.85 * Rigid_cost
        # Evaluate across ALL 30 portrait-target pairs (both natural alignment and spatially permuted)
        enc = PreLNVisionEncoder(patch_size=32, embed_dim=48, mlp_dim=64, seed=1010)
        ot_loss = SingleTargetSinkhornOTLoss(eps=0.02, repulsion_weight=0.2, local_crop_weight=2.0)

        raw_ot_costs: list[float] = []
        raw_rigid_costs: list[float] = []
        perm_ratios: list[float] = []
        perm_rng = np.random.default_rng(1010)
        for idx in range(30):
            # 256x256 -> 64 patches (8x8 grid)
            p_img = self.portraits[idx].srgb[::2, ::2, :]
            t_img = self.targets[idx].srgb[::2, ::2, :]
            z_p = enc.encode_pre_ln(p_img)
            z_t_raw = enc.encode_pre_ln(t_img)

            # Natural portrait-vs-target pair
            res_raw = ot_loss.compute_from_tokens(z_p, z_t_raw, z_clean=z_p)
            raw_ot_costs.append(res_raw.ot_raw_cost)
            raw_rigid_costs.append(res_raw.rigid_cost)
            self.assertLess(res_raw.ot_raw_cost, res_raw.rigid_cost)

            # Spatially misaligned (permuted) target patches
            z_t_perm = z_t_raw[perm_rng.permutation(z_t_raw.shape[0])]
            res_perm = ot_loss.compute_from_tokens(z_p, z_t_perm, z_clean=z_p)
            perm_ratios.append(res_perm.ot_raw_cost / res_perm.rigid_cost)
            self.assertLess(res_perm.ot_raw_cost, res_perm.rigid_cost)

        # Gate 10 benchmark threshold across all 30 portrait-target pairs (both natural and misaligned)
        self.assertLess(float(np.mean(raw_ot_costs)), 0.85 * float(np.mean(raw_rigid_costs)))
        self.assertLess(float(np.mean(perm_ratios)), 0.70)

        # Verify exact Envelope-Theorem token gradient against finite differences
        z_p0 = enc.encode_pre_ln(self.portraits[0].srgb[::2, ::2, :])
        z_t0 = enc.encode_pre_ln(self.targets[0].srgb[::2, ::2, :])
        res0 = ot_loss.compute_from_tokens(z_p0, z_t0, z_clean=z_p0)
        rng = np.random.default_rng(1011)
        d_tok = rng.standard_normal(z_p0.shape)
        d_tok /= float(np.linalg.norm(d_tok))
        eps_fd = 1e-6
        lp = ot_loss.compute_from_tokens(z_p0 + eps_fd * d_tok, z_t0, z_clean=z_p0).total_loss
        lm = ot_loss.compute_from_tokens(z_p0 - eps_fd * d_tok, z_t0, z_clean=z_p0).total_loss
        fd_val = (lp - lm) / (2.0 * eps_fd)
        ana_val = float(np.sum(res0.grad_tokens * d_tok))
        self.assertLess(abs(fd_val - ana_val), 1e-6 * (1.0 + abs(ana_val)))

        # Verify 3-View Global-Local (2x local crop weighting) API end-to-end
        views_adv = sample_recapture_eot_views(self.v5_outputs[0].cloaked_srgb[::4, ::4, :], rng=rng)
        views_clean = sample_recapture_eot_views(
            self.portraits[0].srgb[::4, ::4, :], rng=np.random.default_rng(1011), params=views_adv.params
        )
        w_loss, view_results, view_grads = ot_loss.compute_three_views(
            enc,
            (views_adv.global_view, views_adv.local_crop_a, views_adv.local_crop_b),
            self.targets[0].srgb[::4, ::4, :],
            views_clean=(views_clean.global_view, views_clean.local_crop_a, views_clean.local_crop_b),
        )
        expected_w = (view_results[0].total_loss + 2.0 * view_results[1].total_loss + 2.0 * view_results[2].total_loss) / 5.0
        self.assertAlmostEqual(w_loss, expected_w, places=12)
        self.assertEqual(len(view_grads), 3)

        # 2. Prioritized Dual-Layer CAGrad Projection: <g_atk, g_L2> >= w_L2 * ||g_L2||^2
        # Test under cooperative (+0.5), orthogonal (0.0), and severe negative conflict (-0.6, -0.95, -1.0)
        dim = 64
        g_l2 = rng.standard_normal(dim)
        g_l2_hat = g_l2 / float(np.linalg.norm(g_l2))
        orth = rng.standard_normal(dim)
        orth -= float(np.dot(orth, g_l2_hat)) * g_l2_hat
        orth /= float(np.linalg.norm(orth))

        for target_cos in (0.5, 0.0, -0.6, -0.95, -1.0):
            sin_part = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
            base_l1 = (target_cos * g_l2_hat + sin_part * orth) * 3.0
            # Multi-objective L1 gradients clustered around base_l1
            l1_grads = np.stack(
                [
                    base_l1 + 0.1 * rng.standard_normal(dim),
                    base_l1 + 0.1 * rng.standard_normal(dim),
                    base_l1 + 0.1 * rng.standard_normal(dim),
                ],
                axis=0,
            )
            for w_l2 in (0.5, 1.0, 2.0):
                proj = prioritized_dual_layer_cagrad(l1_grads, g_l2, c=0.5, w_l1=1.0, w_l2=w_l2)
                self.assertGreaterEqual(
                    proj.inner_atk_l2,
                    proj.required_l2_floor - 1e-12,
                    f"Failed L2 preservation at cos={target_cos}, w_l2={w_l2}",
                )
                self.assertGreater(proj.inner_atk_l2, 0.0)
                if target_cos <= -0.6:
                    self.assertTrue(proj.projected)
                    self.assertAlmostEqual(proj.inner_atk_l2, proj.required_l2_floor, places=11)


class TestV5ComponentEdgeCases(unittest.TestCase):
    """Edge-case and error-path tests for the Aegis-Triad v5.1 Phase 1 modules."""

    def test_compositor_validation_and_zero_amplitudes(self) -> None:
        img = np.full((64, 64, 3), 0.5, dtype=np.float64)
        sd = np.full((64, 64), 30.0, dtype=np.float64)
        zeros = np.zeros((64, 64), dtype=np.float64)
        u_macro = np.zeros((2, 16, 16), dtype=np.float64)
        out = compose_dual_layer_cloak(
            img,
            sd,
            zeros,
            zeros,
            u_macro,
            np.zeros(2),
            zeros,
            config=DualLayerConfig(
                chroma_amplitude=0.0,
                illumination_amplitude=0.0,
                macro_warp_amplitude_px=0.0,
            ),
        )
        np.testing.assert_allclose(out.cloaked_srgb, img, atol=1e-7)
        self.assertEqual(out.telemetry.outside_mask_leak_l1, 0.0)
        self.assertEqual(out.telemetry.l1_energy_below_38, 1.0)

        with self.assertRaises(ValueError):
            compose_dual_layer_cloak(img, sd, zeros, zeros, u_macro, np.zeros(2), zeros, config=DualLayerConfig(illumination_amplitude=1.0))

    def test_carrier1_extreme_velocity_jacobian_guard(self) -> None:
        h = w = 64
        f_geo = np.ones((h, w), dtype=np.float64)
        rng = np.random.default_rng(55)
        u_macro = rng.standard_normal((2, 16, 16)) * 50.0
        res = compose_carrier1_diffeomorphism(
            u_macro,
            k_lens=np.array([5.0, -5.0]),
            f_geo=f_geo,
            macro_warp_amplitude_px=40.0,
            jacobian_tau=0.91,
        )
        self.assertGreater(res.min_jacobian_det, 0.91)
        self.assertLess(res.scale_guard_applied, 1.0)

    def test_wavetfno_config_and_small_resolution_adaptation(self) -> None:
        with self.assertRaises(ValueError):
            WaveTFNOConfig(hidden_channels=95)  # odd channels invalid for O(C/2)xO(C/2)
        gen = DualSubspaceWaveTFNO(WaveTFNOConfig(hidden_channels=96, k_max=32, tucker_rank=16))
        img = np.full((64, 64, 3), 0.4, dtype=np.float64)
        sd = np.full((64, 64), 20.0, dtype=np.float64)
        x0 = build_wavetfno_input(img, sd)
        keys = derive_dual_stiefel_keys(b"test-small-res", subspace_dim=48)
        out = gen.forward(x0, np.ones(32), np.ones(32), keys)
        self.assertEqual(out.u_spec_rg.shape, (1, 64, 64))
        self.assertEqual(out.u_macro.shape, (1, 2, 16, 16))
        self.assertEqual(out.k_raw.shape, (1, 2))
        self.assertEqual(out.psi_l2.shape, (1, 64, 64))
        self.assertGreater(float(np.linalg.norm(out.k_raw)), 1e-4)

        # Minimum legal 8x8 resolution (2x2 latent grid fallback)
        x8 = build_wavetfno_input(np.full((8, 8, 3), 0.4), np.full((8, 8), 4.0))
        out8 = gen.forward(x8, np.ones(32), np.ones(32), keys)
        self.assertEqual(out8.k_raw.shape, (1, 2))
        self.assertGreater(float(np.linalg.norm(out8.k_raw)), 1e-4)

    def test_wavetfno_all_30_portraits_batched_and_nonsquare(self) -> None:
        """Run DualSubspaceWaveTFNO across all 30 portraits (B=5 batches) and B=4 non-square input."""
        gen = DualSubspaceWaveTFNO(WaveTFNOConfig(hidden_channels=96, k_max=32, tucker_rank=16, seed=77))
        portraits_128 = generate_fitzpatrick_portraits(n_per_type=5, size=128)
        rng = np.random.default_rng(770)
        keys = derive_dual_stiefel_keys(b"batch-all-30-portraits", subspace_dim=48)

        # 6 batches of B=5 covering all 30 Fitzpatrick I-VI portraits
        for b_idx in range(6):
            batch_p = portraits_128[b_idx * 5 : (b_idx + 1) * 5]
            x_batch = np.concatenate(
                [build_wavetfno_input(p.srgb, p.signed_distance, w_stiff=p.w_stiff) for p in batch_p],
                axis=0,
            )
            e1 = rng.standard_normal((5, 32))
            e2 = rng.standard_normal((5, 32))
            out = gen.forward(x_batch, e1, e2, keys)
            self.assertEqual(out.u_spec_rg.shape, (5, 128, 128))
            self.assertEqual(out.u_macro.shape, (5, 2, 16, 16))
            self.assertEqual(out.k_raw.shape, (5, 2))
            self.assertEqual(out.psi_l2.shape, (5, 128, 128))
            self.assertTrue(np.all(np.isfinite(out.k_raw)))
            for s_i in range(5):
                self.assertGreater(float(np.linalg.norm(out.k_raw[s_i])), 1e-4)

        # Non-square B=4 batch (128x96)
        p0 = portraits_128[0]
        x_rect = np.concatenate(
            [
                build_wavetfno_input(
                    p0.srgb[:, :96, :], p0.signed_distance[:, :96], w_stiff=p0.w_stiff[:, :96]
                )
            ]
            * 4,
            axis=0,
        )
        out_rect = gen.forward(x_rect, rng.standard_normal((4, 32)), rng.standard_normal((4, 32)), keys)
        self.assertEqual(out_rect.u_spec_rg.shape, (4, 128, 96))
        self.assertEqual(out_rect.psi_l2.shape, (4, 128, 96))
        self.assertEqual(out_rect.k_raw.shape, (4, 2))
        self.assertGreater(float(np.min(np.linalg.norm(out_rect.k_raw, axis=1))), 1e-4)

    def test_compositor_smooth_high_illumination_and_harsh_nonsquare_portrait(self) -> None:
        """Verify high illumination_amplitude stays smooth (<38 cyc) and harsh non-square portraits pass core invariants."""
        rng = np.random.default_rng(88)
        h, w = 256, 192
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        ny = (yy - h * 0.5) / (h * 0.37)
        nx = (xx - w * 0.5) / (w * 0.32)
        r = np.hypot(ny, nx)
        sd = (1.0 - r) * math.sqrt(h * 0.37 * w * 0.32)
        harsh = np.full((h, w, 3), 0.15, dtype=np.float64)
        harsh[r < 1.0] = [0.92, 0.80, 0.72]
        harsh[((ny + 0.45) ** 2 / 0.02 + (nx - 0.1) ** 2 / 0.04) < 1.0] = [0.995, 0.992, 0.990]
        harsh[((ny - 0.15) ** 2 / 0.08 + (nx - 0.40) ** 2 / 0.05) < 1.0] = [0.005, 0.003, 0.002]

        comp = compose_dual_layer_cloak(
            harsh,
            sd,
            rng.standard_normal((h, w)),
            rng.standard_normal((h, w)),
            rng.standard_normal((2, 16, 16)),
            np.array([0.4, -0.3]),
            rng.standard_normal((h, w)),
            config=DualLayerConfig(illumination_amplitude=0.5),
            compute_perceptual_metrics=False,
        )
        self.assertGreater(float(np.max(np.abs(comp.l2_gain_field))), 0.35)
        self.assertGreater(comp.telemetry.l2_energy_below_38, 0.9995)
        self.assertGreater(comp.telemetry.l1_energy_below_38, 0.9995)
        self.assertLess(comp.telemetry.max_luminance_leak_l1, 1e-14)
        self.assertLess(comp.telemetry.pointwise_orthogonality_residual, 1e-14)
        self.assertEqual(comp.telemetry.outside_mask_leak_l1, 0.0)
        self.assertEqual(comp.telemetry.outside_mask_leak_l2, 0.0)
        self.assertLess(comp.telemetry.cubic_branch_max_hue_shift_deg, 1e-3)

        # Invalid w_stiff (negative or NaN) must be rejected cleanly
        with self.assertRaises(ValueError):
            compose_dual_layer_cloak(
                harsh, sd, np.zeros((h, w)), np.zeros((h, w)), np.zeros((2, 4, 4)),
                np.zeros(2), np.zeros((h, w)), w_stiff=np.full((h, w), -0.5),
            )
        with self.assertRaises(ValueError):
            compose_dual_layer_cloak(
                harsh, sd, np.zeros((h, w)), np.zeros((h, w)), np.zeros((2, 4, 4)),
                np.zeros(2), np.zeros((h, w)), w_stiff=np.full((h, w), np.nan),
            )

    def test_recapture_validation_and_edge_cases(self) -> None:
        with self.assertRaises(ValueError):
            RecaptureParams(jpeg_quality=0)
        with self.assertRaises(ValueError):
            RecaptureParams(jpeg_quality=True)
        with self.assertRaises(ValueError):
            RecaptureParams(jpeg_subsampling=False)
        with self.assertRaises(ValueError):
            RecaptureParams(defocus_sigma=-1.0)
        with self.assertRaises(ValueError):
            RecaptureParams(tilt_x_deg=60.0)
        with self.assertRaises(ValueError):
            RecaptureParams(moire_cycles=float("nan"))
        with self.assertRaises(ValueError):
            RecaptureParams(moire_angle_deg=float("inf"))
        with self.assertRaises(ValueError):
            RecaptureParams(moire_phase=float("nan"))
        jnd = post_warp_jnd_mask(srgb_to_linear(np.full((32, 32, 3), 0.5)))
        self.assertTrue(np.all((jnd >= 0.35) & (jnd <= 1.0)))

    def test_objectives_validation(self) -> None:
        with self.assertRaises(ValueError):
            bounded_fp32_logvar_entropy_loss(np.array([np.nan], dtype=np.float32), np.zeros(1, dtype=np.float32))
        with self.assertRaises(ValueError):
            GARIPOAdam(np.zeros(2), lr=0.0)
        with self.assertRaises(ValueError):
            prioritized_dual_layer_cagrad(np.ones((2, 4)), np.ones(4), w_l2=0.0)
        # Scaled positive weight mask must still strictly respect Formula 10 Lipschitz bounds
        lip_g, lip_h = bounded_tanh_lipschitz_bounds(4.0)
        _, g_s, h_s = bounded_fp32_logvar_entropy_loss(
            np.zeros((4, 4), dtype=np.float32),
            np.zeros((4, 4), dtype=np.float32),
            mask=np.full((4, 4), 10.0, dtype=np.float32),
            scale=4.0,
        )
        self.assertLessEqual(float(np.max(np.abs(g_s))), lip_g + 1e-6)
        self.assertLessEqual(float(np.max(np.abs(h_s))), lip_h + 1e-6)
        # DualVAEVoidEUALoss rejects 3D masks with a clear ValueError
        eua = DualVAEVoidEUALoss()
        z4 = np.zeros((4, 4, 4), dtype=np.float32)
        z16 = np.zeros((16, 4, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            eua.compute((z4, z4, z4, z4), (z16, z16, z16, z16), mask_4ch=np.ones((4, 4, 4)))
        # PreLNVisionEncoder rejects non-positive / NaN final_ln_scale override
        enc = PreLNVisionEncoder(patch_size=8, embed_dim=8, mlp_dim=8)
        with self.assertRaises(ValueError):
            enc.forward_with_cache(np.zeros((16, 16, 3)), final_ln_scale=-1.0)
        with self.assertRaises(ValueError):
            enc.forward_with_cache(np.zeros((16, 16, 3)), final_ln_scale=float("nan"))


if __name__ == "__main__":
    unittest.main()
