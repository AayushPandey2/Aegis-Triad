"""Tier 3: Cross-feature pairwise combination E2E tests (T3-01 .. T3-18).

Covers pairwise integration boundaries across Features #1-#17 in
``PROJECT.md`` using opaque-box inputs, public exports, manifest schemas,
CLI invocations, and verified Phase 1 mathematical invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

import numpy as np
from PIL import Image

from cloak.color import bt709_orthonormal_basis, ciede2000 as np_ciede2000
from cloak.metrics import ms_ssim as np_ms_ssim
from tests.e2e.harness import (
    DISTRACTOR_CATEGORIES,
    PORTRAIT_SOURCES,
    assert_module_source_exists,
    assert_path_exists,
    build_synthetic_12mp_fixture,
    build_synthetic_data_root,
    compute_luma_16x16,
    make_temp_dir,
    run_cli_ok,
    run_torch_code,
    validate_distractors_manifest,
    validate_portraits_manifest,
    validate_runbook,
    validate_splits_json,
    validate_target_index,
)


def _find_checkpoint_file(root: Path) -> Path:
    """Locate a saved checkpoint artifact (.pt/.pth/.ckpt/.safetensors) under ``root``."""
    candidates: list[Path] = []
    for ext in ("*.pt", "*.pth", "*.ckpt", "*.safetensors"):
        candidates.extend(sorted(root.rglob(ext)))
    if not candidates:
        raise AssertionError(f"Expected a checkpoint artifact under {root}, found none.")
    return candidates[0]


def _find_json_artifacts(root: Path) -> list[Path]:
    return sorted(root.rglob("*.json"))


class TestTier3Pairwise(unittest.TestCase):
    """Cross-feature pairwise integration tests T3-01 .. T3-18."""

    def test_t3_01_f01_f02_primitives_to_fno_sinkhorn(self) -> None:
        """T3-01 (#1 x #2): color/spatial/geometry -> 2-level Haar DWT -> TuckerFNO2d -> IDWT -> SinkhornOT."""
        run_torch_code(
            self,
            """
            import math
            import torch
            from cloak_torch.color import rgb_to_iso, srgb_to_linear
            from cloak_torch.geometry import (
                jacobian_2d,
                jacobian_determinant_barrier,
                lie_flow_scaling_and_squaring,
                thin_plate_bending_energy,
            )
            from cloak_torch.neural_ops import TuckerFNO2dLayer
            from cloak_torch.optimization import SinkhornOTFunction
            from cloak_torch.spatial import (
                haar_dwt2d_level2,
                haar_idwt2d_level2,
                raised_cosine_taper,
            )

            torch.manual_seed(42)
            b, h, w = 2, 64, 64

            # Channels-last (B, H, W, 3) required by cloak_torch.color
            srgb = torch.rand(b, h, w, 3, dtype=torch.float32, requires_grad=True)
            lin = srgb_to_linear(srgb)
            iso = rgb_to_iso(lin)  # (B, H, W, 3)

            # Signed distance & raised-cosine 48px taper F_geo (B, 1, H, W)
            yy = torch.linspace(-1.0, 1.0, h, dtype=torch.float32).view(1, 1, h, 1)
            xx = torch.linspace(-1.0, 1.0, w, dtype=torch.float32).view(1, 1, 1, w)
            dist = (0.75 - torch.sqrt(yy * yy + xx * xx)) * 24.0
            f_geo = raised_cosine_taper(dist, skirt_width=16.0).expand(b, 1, h, w)
            w_stiff = torch.full((b, 1, h, w), 0.5, dtype=torch.float32)

            # 3D (2, H, W) smooth velocity field required by cloak_torch.geometry
            yy_2d = yy.view(h, 1)
            xx_2d = xx.view(1, w)
            vy_grid = torch.sin(math.pi * yy_2d) * torch.cos(math.pi * xx_2d)
            vx_grid = torch.cos(math.pi * yy_2d) * torch.sin(math.pi * xx_2d)
            vel = (0.08 * torch.stack([vy_grid, vx_grid], dim=0) + 0.001 * torch.randn(2, h, w, dtype=torch.float32)).requires_grad_(True)
            disp = lie_flow_scaling_and_squaring(vel, steps=4)
            _, det_j = jacobian_2d(disp, is_displacement=True)
            jac_barrier = jacobian_determinant_barrier(det_j, tau=0.91).mean()
            bend_energy = thin_plate_bending_energy(disp, mean=True)
            disp_batch = disp.unsqueeze(0).expand(b, 2, h, w)

            # Assemble 7-channel WaveTFNO-like input (B, 7, H, W)
            iso_chw = iso.permute(0, 3, 1, 2).contiguous()
            x7 = torch.cat([iso_chw, f_geo, w_stiff, disp_batch], dim=1)
            assert x7.shape == (b, 7, h, w), f"Unexpected x7 shape: {x7.shape}"

            # 2-level Haar DWT -> TuckerFNO2dLayer -> 2-level Haar IDWT
            dwt = haar_dwt2d_level2(x7, mode="packet")
            assert dwt.shape == (b, 112, h // 4, w // 4), f"Unexpected DWT shape: {dwt.shape}"
            fno = TuckerFNO2dLayer(112, 112, modes_h=8, modes_w=8, ranks=(8, 8, 8, 8))
            y_spec = fno(dwt)
            assert y_spec.shape == dwt.shape
            idwt = haar_idwt2d_level2(y_spec, mode="packet")
            assert idwt.shape == (b, 7, h, w), f"Unexpected IDWT shape: {idwt.shape}"

            # Pool spatial tokens (N=16, 7) -> 2D cost matrix (16, 16) for SinkhornOTFunction
            src_tokens = idwt[0, :, 0::16, 0::16].reshape(7, 16).transpose(0, 1)  # (16, 7)
            tgt_tokens = torch.randn(16, 7, dtype=torch.float32)
            diff = src_tokens.unsqueeze(1) - tgt_tokens.unsqueeze(0)
            cost = torch.sum(diff * diff, dim=-1)  # (16, 16)
            a = torch.full((16,), 1.0 / 16.0, dtype=torch.float32)
            b_marg = torch.full((16,), 1.0 / 16.0, dtype=torch.float32)

            ot_val, plan = SinkhornOTFunction.apply(cost, a, b_marg, 0.1)
            assert plan.shape == (16, 16)
            assert torch.isfinite(ot_val) and torch.all(torch.isfinite(plan))
            row_err = torch.max(torch.abs(plan.sum(dim=1) - a)).item()
            col_err = torch.max(torch.abs(plan.sum(dim=0) - b_marg)).item()
            assert row_err < 1e-4, f"Sinkhorn row marginal error {row_err}"
            assert col_err < 1e-4, f"Sinkhorn col marginal error {col_err}"

            total_loss = ot_val + 0.01 * (jac_barrier + bend_energy)
            total_loss.backward()

            assert srgb.grad is not None and torch.all(torch.isfinite(srgb.grad))
            assert float(torch.linalg.vector_norm(srgb.grad).item()) > 0.0
            assert vel.grad is not None and torch.all(torch.isfinite(vel.grad))
            assert float(torch.linalg.vector_norm(vel.grad).item()) > 0.0
            fno_grad_norm = sum(
                float(torch.linalg.vector_norm(p.grad).item())
                for p in fno.parameters()
                if p.grad is not None
            )
            assert fno_grad_norm > 0.0, "Expected non-zero gradients in TuckerFNO2dLayer"
            """,
            required_modules=(
                "cloak_torch.color",
                "cloak_torch.spatial",
                "cloak_torch.geometry",
                "cloak_torch.neural_ops",
                "cloak_torch.optimization",
            ),
        )

    def test_t3_02_f02_f03_neural_ops_compositor_garip(self) -> None:
        """T3-02 (#2 x #3): DualSubspaceWaveTFNO -> DualLayerCompositor -> D_nat (B=4) via GARIPOAdam."""
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.compositor import DualLayerConfig, compose_dual_layer_cloak
            from cloak_torch.objectives import NaturalnessDiscriminator
            from cloak_torch.optimization import GARIPOAdam
            from cloak_torch.wavetfno import (
                DualSubspaceWaveTFNO,
                WaveTFNOConfig,
                build_wavetfno_input,
                derive_dual_stiefel_keys,
            )

            torch.manual_seed(7)
            b, h, w = 4, 128, 128
            srgb = torch.rand(b, 3, h, w, dtype=torch.float32) * 0.8 + 0.1
            yy = torch.linspace(-1.0, 1.0, h).view(1, h, 1)
            xx = torch.linspace(-1.0, 1.0, w).view(1, 1, w)
            dist = ((0.75 - torch.sqrt(yy * yy + xx * xx)) * 48.0).expand(b, h, w)
            w_stiff = torch.full((b, h, w), 0.5, dtype=torch.float32)

            gen = DualSubspaceWaveTFNO(WaveTFNOConfig(hidden_channels=32, k_max=16, tucker_rank=8, embed_dim=32))
            d_nat = NaturalnessDiscriminator()
            opt_g = GARIPOAdam(gen.parameters(), lr=1.5e-4, betas=(0.0, 0.999), ema_rho=0.05)
            opt_d = GARIPOAdam(d_nat.parameters(), lr=1.0e-4, betas=(0.0, 0.999), ema_rho=0.05)

            keys = derive_dual_stiefel_keys(b"tier3-t302-key", subspace_dim=16)
            e_tsem = torch.randn(b, 32)
            e_pu = torch.randn(b, 32)
            x0 = build_wavetfno_input(srgb, dist, w_stiff=w_stiff)

            init_p = next(gen.parameters()).detach().clone()
            for step in range(3):
                opt_g.zero_grad()
                opt_d.zero_grad()
                out_g = gen(x0, e_tsem, e_pu, keys)
                comp = compose_dual_layer_cloak(
                    srgb,
                    dist,
                    out_g.u_spec_rg,
                    out_g.u_spec_by,
                    out_g.u_macro,
                    out_g.k_raw,
                    out_g.psi_l2,
                    w_stiff=w_stiff,
                    config=DualLayerConfig(),
                )
                assert torch.all(torch.isfinite(comp.cloaked_srgb))
                assert float(comp.telemetry.min_jacobian_det) >= 0.91
                assert float(comp.telemetry.max_luminance_leak_l1) < 1e-6
                assert float(comp.telemetry.outside_mask_leak_l1) == 0.0
                assert float(comp.telemetry.outside_mask_leak_l2) == 0.0

                d_res = d_nat(srgb, comp.cloaked_srgb.detach(), step=step)
                d_res.total_d_loss.backward()
                opt_d.step()

                g_res = d_nat(srgb, comp.cloaked_srgb, step=step)
                g_res.loss_g.backward()
                opt_g.step()

            updated_p = next(gen.parameters()).detach()
            assert not torch.allclose(init_p, updated_p), "GARIPOAdam failed to update WaveTFNO weights"
            """,
            required_modules=(
                "cloak_torch.optimization",
                "cloak_torch.wavetfno",
                "cloak_torch.compositor",
                "cloak_torch.objectives",
            ),
        )

    def test_t3_03_f03_f04_core_arch_phase1_parity(self) -> None:
        """T3-03 (#3 x #4): Phase 1 pure-NumPy cloak vs cloak_torch forward/grad parity."""
        assert_path_exists("tests/test_torch_parity.py")
        run_torch_code(
            self,
            """
            import unittest
            import numpy as np
            import torch
            from cloak.compositor import DualLayerConfig as NpDualLayerConfig
            from cloak.compositor import compose_dual_layer_cloak as np_compose
            from cloak.portraits import generate_fitzpatrick_portrait
            from cloak_torch.compositor import DualLayerConfig as ThDualLayerConfig
            from cloak_torch.compositor import compose_dual_layer_cloak as th_compose
            from cloak_torch.wavetfno import (
                DualSubspaceWaveTFNO,
                WaveTFNOConfig,
                build_wavetfno_input,
                derive_dual_stiefel_keys,
            )

            # 1. Verify tests/test_torch_parity.py runs and covers Tier 2 / Math Gates
            suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_torch_parity")
            result = unittest.TextTestRunner(verbosity=0).run(suite)
            assert result.wasSuccessful(), f"test_torch_parity failed: {result.failures} {result.errors}"

            # 2. Opaque-box forward parity check on 64x64 Fitzpatrick portrait in float64
            syn = generate_fitzpatrick_portrait(3, 0, size=64, index=0)
            srgb_np = syn.srgb.astype(np.float64)
            dist_np = syn.signed_distance.astype(np.float64)
            w_stiff_np = np.full(dist_np.shape, 0.5, dtype=np.float64)

            srgb_th = torch.from_numpy(srgb_np).permute(2, 0, 1).unsqueeze(0).to(torch.float64)
            dist_th = torch.from_numpy(dist_np).unsqueeze(0).to(torch.float64)
            w_stiff_th = torch.from_numpy(w_stiff_np).unsqueeze(0).to(torch.float64)

            gen = DualSubspaceWaveTFNO(
                WaveTFNOConfig(hidden_channels=16, k_max=8, tucker_rank=4, embed_dim=32)
            ).double()
            keys = derive_dual_stiefel_keys(b"tier3-t303-parity", subspace_dim=8)
            x0 = build_wavetfno_input(srgb_th, dist_th, w_stiff=w_stiff_th)
            out_g = gen(
                x0,
                torch.zeros(1, 32, dtype=torch.float64),
                torch.zeros(1, 32, dtype=torch.float64),
                keys,
            )

            th_res = th_compose(
                srgb_th,
                dist_th,
                out_g.u_spec_rg,
                out_g.u_spec_by,
                out_g.u_macro,
                out_g.k_raw,
                out_g.psi_l2,
                w_stiff=w_stiff_th,
                config=ThDualLayerConfig(),
            )
            assert th_res.cloaked_srgb.shape == srgb_th.shape
            assert torch.all(torch.isfinite(th_res.cloaked_srgb))
            assert float(th_res.telemetry.outside_mask_leak_l1) == 0.0
            assert float(th_res.telemetry.outside_mask_leak_l2) == 0.0

            np_res = np_compose(
                srgb_np,
                dist_np,
                out_g.u_spec_rg.detach().cpu().numpy()[0],
                out_g.u_spec_by.detach().cpu().numpy()[0],
                out_g.u_macro.detach().cpu().numpy()[0],
                out_g.k_raw.detach().cpu().numpy()[0],
                out_g.psi_l2.detach().cpu().numpy()[0],
                w_stiff=w_stiff_np,
                config=NpDualLayerConfig(),
            )
            th_cloaked_np = th_res.cloaked_srgb[0].detach().cpu().permute(1, 2, 0).numpy()
            max_diff = float(np.max(np.abs(th_cloaked_np - np_res.cloaked_srgb)))
            assert max_diff < 1e-6, f"Phase 1 vs PyTorch compositor mismatch: {max_diff}"
            """,
            required_modules=(
                "cloak_torch.compositor",
                "cloak_torch.wavetfno",
                "cloak_torch.recapture",
                "cloak_torch.objectives",
            ),
        )

    def test_t3_04_f05_f03_vram_amp_bf16_dualvae_fno(self) -> None:
        """T3-04 (#5 x #3): VRAM bf16 AMP + grad checkpointing with float32 islands (TuckerFNO & DualVAE)."""
        run_torch_code(
            self,
            """
            import torch
            import torch.nn.functional as F
            from torch.utils.checkpoint import checkpoint
            from cloak_torch.compositor import DualLayerConfig, compose_dual_layer_cloak
            from cloak_torch.objectives import DualVAEVoidEUALoss, bounded_fp32_logvar_entropy_loss
            from cloak_torch.vram import preflight_vram_check
            from cloak_torch.wavetfno import (
                DualSubspaceWaveTFNO,
                WaveTFNOConfig,
                build_wavetfno_input,
                derive_dual_stiefel_keys,
            )

            info = preflight_vram_check(required_gb=12.0, allow_cpu=True)
            assert isinstance(info, dict)

            b, h, w = 2, 64, 64
            srgb = torch.rand(b, 3, h, w, dtype=torch.float32, requires_grad=True)
            yy = torch.linspace(-1.0, 1.0, h).view(1, h, 1)
            xx = torch.linspace(-1.0, 1.0, w).view(1, 1, w)
            dist = ((0.75 - torch.sqrt(yy * yy + xx * xx)) * 24.0).expand(b, h, w)
            w_stiff = torch.full((b, h, w), 0.5, dtype=torch.float32)

            gen = DualSubspaceWaveTFNO(WaveTFNOConfig(hidden_channels=24, k_max=8, tucker_rank=4, embed_dim=32))
            vae_loss = DualVAEVoidEUALoss()
            keys = derive_dual_stiefel_keys(b"tier3-t304-amp", subspace_dim=12)
            e_tsem = torch.randn(b, 32)
            e_pu = torch.randn(b, 32)
            x0 = build_wavetfno_input(srgb, dist, w_stiff=w_stiff)

            def _gen_fields(x_in, e1, e2):
                out = gen(x_in, e1, e2, keys)
                return out.u_spec_rg, out.u_spec_by, out.u_macro, out.k_raw, out.psi_l2

            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                u_rg, u_by, u_macro, k_raw, psi_l2 = checkpoint(
                    _gen_fields, x0, e_tsem, e_pu, use_reentrant=False
                )
                comp = compose_dual_layer_cloak(
                    srgb,
                    dist,
                    u_rg,
                    u_by,
                    u_macro,
                    k_raw,
                    psi_l2,
                    w_stiff=w_stiff,
                    config=DualLayerConfig(),
                )
                lv_extreme = torch.tensor([[1e30, -1e30, 0.5, -0.5]], dtype=torch.bfloat16, requires_grad=True)
                lv_clean = torch.zeros_like(lv_extreme)
                ent_loss, _, _ = bounded_fp32_logvar_entropy_loss(lv_extreme, lv_clean, scale=4.0)

                p4_adv = F.avg_pool2d(comp.cloaked_srgb, kernel_size=4)
                mu4 = torch.cat([p4_adv, p4_adv[:, :1]], dim=1)
                lv4 = 0.1 * mu4
                p4_t = F.avg_pool2d(srgb.detach(), kernel_size=4)
                mu4_t = torch.cat([p4_t, p4_t[:, :1]], dim=1)
                lv4_c = torch.zeros_like(lv4.detach())

                p16_adv = F.avg_pool2d(comp.cloaked_srgb, kernel_size=8)
                mu16 = p16_adv.repeat(1, 6, 1, 1)[:, :16]
                lv16 = 0.1 * mu16
                p16_t = F.avg_pool2d(srgb.detach(), kernel_size=8)
                mu16_t = p16_t.repeat(1, 6, 1, 1)[:, :16]
                lv16_c = torch.zeros_like(lv16.detach())

                vae_res = vae_loss.compute((mu4, lv4, mu4_t, lv4_c), (mu16, lv16, mu16_t, lv16_c))

            total = vae_res.total_loss + ent_loss
            assert torch.isfinite(total), f"Non-finite loss under bf16 AMP: {total}"
            total.backward()
            assert srgb.grad is not None and torch.all(torch.isfinite(srgb.grad))
            assert lv_extreme.grad is not None and torch.all(torch.isfinite(lv_extreme.grad))
            """,
            required_modules=(
                "cloak_torch.vram",
                "cloak_torch.neural_ops",
                "cloak_torch.compositor",
                "cloak_torch.wavetfno",
                "cloak_torch.objectives",
            ),
        )

    def test_t3_05_f05_f06_vram_offload_rotating_vlm_pool(self) -> None:
        """T3-05 (#5 x #6): VRAM preflight + offloading + RotatingVLMPool 2-of-4 rotation."""
        run_torch_code(
            self,
            """
            import inspect
            import torch
            from cloak_torch.registry import MODEL_SPECS, RotatingVLMPool
            from cloak_torch.vram import preflight_vram_check

            vram_info = preflight_vram_check(required_gb=12.0, allow_cpu=True)
            assert isinstance(vram_info, dict)

            vlm_keys = ("clip_l14_336", "eva02_clip_l14_336", "siglip_so400m_384", "dinov2_b14")
            for k in vlm_keys:
                assert k in MODEL_SPECS, f"Missing VLM spec: {k}"

            stubs = {k: torch.nn.Linear(8, 8) for k in vlm_keys}
            params = inspect.signature(RotatingVLMPool.__init__).parameters
            kwargs = {}
            if "models" in params:
                kwargs["models"] = stubs
            elif "model_keys" in params:
                kwargs["model_keys"] = vlm_keys
            else:
                first_args = [n for n in params if n != "self"]
                if first_args:
                    kwargs[first_args[0]] = stubs
            if "active_count" in params:
                kwargs["active_count"] = 2
            for dev_arg in ("active_device", "offload_device", "compute_device", "target_device", "device"):
                if dev_arg in params:
                    kwargs[dev_arg] = "cpu"
            if "offload_frozen" in params:
                kwargs["offload_frozen"] = True
            if "synthetic" in params:
                kwargs["synthetic"] = True

            pool = RotatingVLMPool(**kwargs)

            def _read_keys(attr_names):
                for name in attr_names:
                    if hasattr(pool, name):
                        val = getattr(pool, name)
                        res = val() if callable(val) else val
                        if isinstance(res, dict):
                            return list(res.keys())
                        return list(res)
                return None

            seen_active = set()
            for step in range(4):
                active = _read_keys(("active_keys", "active_models", "get_active_models"))
                assert active is not None, "RotatingVLMPool missing active_keys/active_models/get_active_models"
                assert len(active) == 2, f"Step {step}: expected 2 active VLMs, got {active}"
                assert set(active).issubset(set(vlm_keys))
                offloaded = _read_keys(("offloaded_keys", "offloaded_models", "get_offloaded_models"))
                if offloaded is not None:
                    assert len(offloaded) == 2, f"Step {step}: expected 2 offloaded VLMs, got {offloaded}"
                    assert set(active).isdisjoint(set(offloaded))
                    assert set(active) | set(offloaded) == set(vlm_keys)
                seen_active.update(active)
                pool.rotate()

            assert seen_active == set(vlm_keys), f"Not all 4 VLMs rotated: {seen_active}"
            """,
            required_modules=("cloak_torch.vram", "cloak_torch.registry"),
        )

    def test_t3_06_f06_f07_registry_roi_12mp_blendback(self) -> None:
        """T3-06 (#6 x #7): Registry mtcnn/segformer specs + 12 MP extract_aligned_face_roi & blend-back."""
        tmp = make_temp_dir(self, prefix="cloak_t306_")
        fix = build_synthetic_12mp_fixture(tmp, width=4000, height=3000, seed=106)
        sd_path = tmp / "signed_distance.npy"
        np.save(sd_path, fix["signed_distance"])
        run_torch_code(
            self,
            f"""
            import numpy as np
            import torch
            from PIL import Image
            from cloak_torch.blendback import blendback_12mp_linear_light, extract_aligned_face_roi
            from cloak_torch.registry import MODEL_SPECS

            assert "mtcnn" in MODEL_SPECS, "Missing mtcnn in MODEL_SPECS"
            assert "segformer" in MODEL_SPECS, "Missing segformer in MODEL_SPECS"

            img_np = np.asarray(Image.open({str(fix["image_path"])!r}).convert("RGB"), dtype=np.float32) / 255.0
            mask_np = np.asarray(Image.open({str(fix["mask_path"])!r}).convert("L"), dtype=np.float32) / 255.0
            img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 3000, 4000)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0)

            roi = extract_aligned_face_roi(
                img_t,
                {fix["bbox"]!r},
                mask_t,
                size=512,
            )
            roi_img = next(
                getattr(roi, attr)
                for attr in ("aligned_512", "aligned_srgb", "image", "roi_512")
                if hasattr(roi, attr)
            )
            perturbed = torch.clamp(roi_img + 0.04, 0.0, 1.0)
            cloaked_12mp, diff_mask = blendback_12mp_linear_light(
                img_t, perturbed, roi, skirt_width=48.0
            )
            assert cloaked_12mp.shape == img_t.shape
            if hasattr(roi, "signed_distance") and roi.signed_distance.shape[-2:] == img_t.shape[-2:]:
                outside = (roi.signed_distance <= 0.0).reshape(-1, *img_t.shape[-2:])[0]
            else:
                outside = torch.from_numpy(np.load({str(sd_path)!r}) <= 0.0)
            outside_diff = torch.max(torch.abs(cloaked_12mp - img_t)[:, :, outside]).item()
            assert outside_diff == 0.0, f"Expected 0.0 outside 48px F_geo, got {{outside_diff}}"
            """,
            required_modules=("cloak_torch.registry", "cloak_torch.blendback"),
        )

    def test_t3_07_f08_f09_portrait_and_distractor_banks(self) -> None:
        """T3-07 (#8 x #9): download_portraits + download_distractors coexist on shared data_root."""
        data_root = make_temp_dir(self, prefix="cloak_t307_")
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
            ],
            timeout=120.0,
        )
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-per-category",
                "2",
            ],
            timeout=120.0,
        )

        portraits_path = data_root / "manifests" / "portraits_master.jsonl"
        distractors_path = data_root / "manifests" / "distractors_master.jsonl"
        portraits = validate_portraits_manifest(portraits_path, min_records=10)
        distractors = validate_distractors_manifest(distractors_path, min_records=10)

        self.assertEqual({r["source"] for r in portraits}, set(PORTRAIT_SOURCES))
        self.assertEqual(
            {r["fitzpatrick"] for r in portraits if r["fitzpatrick"] is not None},
            {1, 2, 3, 4, 5, 6},
        )
        self.assertTrue(any(r["is_12mp"] for r in portraits), "Expected >= 1 native 12 MP portrait")
        for rec in portraits:
            self.assertTrue((data_root / rec["path"]).is_file(), f"Missing portrait {rec['path']}")
            self.assertTrue(
                (data_root / rec["aligned_512_path"]).is_file(),
                f"Missing aligned portrait {rec['aligned_512_path']}",
            )

        self.assertEqual({r["category"] for r in distractors}, set(DISTRACTOR_CATEGORIES))
        for rec in distractors:
            d_file = data_root / rec["path_512"]
            self.assertTrue(d_file.is_file(), f"Missing distractor {rec['path_512']}")
            with Image.open(d_file) as im:
                self.assertEqual(im.size, (512, 512), f"Distractor {d_file} must be 512x512")

    def test_t3_08_f08_f10_portraits_to_clustering_splits(self) -> None:
        """T3-08 (#8 x #10): download_portraits -> cluster_and_split produces disjoint identity splits."""
        data_root = make_temp_dir(self, prefix="cloak_t308_")
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
            ],
            timeout=120.0,
        )
        run_cli_ok(
            "scripts/datasets/cluster_and_split.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
                "--cos-threshold",
                "0.45",
            ],
            timeout=120.0,
        )

        portraits = validate_portraits_manifest(
            data_root / "manifests" / "portraits_master.jsonl", min_records=10
        )
        for rec in portraits:
            self.assertGreaterEqual(
                rec["identity_cluster"],
                0,
                f"Portrait {rec['id']} remained unclustered after cluster_and_split",
            )
            aligned_file = data_root / rec["aligned_512_path"]
            self.assertTrue(aligned_file.is_file(), f"Missing aligned file {aligned_file}")
            with Image.open(aligned_file) as im:
                self.assertEqual(im.size, (512, 512))

        portrait_ids = {r["id"] for r in portraits}
        portrait_clusters = {r["id"]: r["identity_cluster"] for r in portraits}
        splits = validate_splits_json(
            data_root / "manifests" / "splits.json",
            known_portrait_ids=portrait_ids,
            portrait_clusters=portrait_clusters,
        )
        self.assertGreater(len(splits["stage1_train"]), 0)
        self.assertGreater(len(splits["stage1_val"]), 0)
        self.assertGreater(len(splits["stage2_train"]), 0)
        self.assertGreater(len(splits["stage2_val"]), 0)
        self.assertGreater(len(splits["stage3_train"]), 0)
        self.assertGreater(len(splits["stage3_12mp"]), 0)
        self.assertGreater(len(splits["phase5_test_identities"]), 0)

    def test_t3_09_f09_f11_distractors_to_target_indexing(self) -> None:
        """T3-09 (#9 x #11): distractors + clustered portraits -> index_targets yields valid T_sem (cos > 0.60) & P_u."""
        data_root = make_temp_dir(self, prefix="cloak_t309_")
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
            ],
            timeout=120.0,
        )
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-per-category",
                "2",
            ],
            timeout=120.0,
        )
        run_cli_ok(
            "scripts/datasets/cluster_and_split.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
                "--cos-threshold",
                "0.45",
            ],
            timeout=120.0,
        )
        run_cli_ok(
            "scripts/datasets/index_targets.py",
            [
                "--data-root",
                str(data_root),
                "--luma-cos-threshold",
                "0.60",
                "--top-k",
                "10",
                "--master-seed",
                "tier3-t309-seed",
            ],
            timeout=120.0,
        )

        portraits = validate_portraits_manifest(
            data_root / "manifests" / "portraits_master.jsonl", min_records=10
        )
        distractors = validate_distractors_manifest(
            data_root / "manifests" / "distractors_master.jsonl", min_records=10
        )
        portrait_by_id = {r["id"]: r for r in portraits}
        distractor_by_id = {r["id"]: r for r in distractors}
        portrait_clusters = {r["id"]: r["identity_cluster"] for r in portraits}

        targets = validate_target_index(
            data_root / "manifests" / "target_index.jsonl",
            known_portrait_ids=set(portrait_by_id),
            known_distractor_ids=set(distractor_by_id),
            portrait_clusters=portrait_clusters,
            min_cos=0.60,
            max_t_sem=10,
            min_records=len(portraits),
        )

        # Independently verify 16x16 BT.709 luminance cosine against image files on disk
        bt709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

        def _block_luma_16x16(rgb_img: Image.Image) -> np.ndarray:
            arr = np.asarray(rgb_img.convert("RGB"), dtype=np.float64) / 255.0
            y = arr @ bt709
            vec = y.reshape(16, 32, 16, 32).mean(axis=(1, 3)).reshape(256)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-12 else vec

        sample = targets[0]
        p_rec = portrait_by_id[sample["portrait_id"]]
        with Image.open(data_root / p_rec["aligned_512_path"]) as pim:
            p_vec = _block_luma_16x16(pim)
            p_harness_cos_ready = np.asarray(
                compute_luma_16x16(np.asarray(pim.convert("RGB"))), dtype=np.float64
            )
        for did, reported_cos in zip(sample["t_sem_ids"], sample["t_sem_cosines"]):
            d_rec = distractor_by_id[did]
            with Image.open(data_root / d_rec["path_512"]) as dim:
                self.assertEqual(dim.size, (512, 512))
                d_vec = _block_luma_16x16(dim)
                d_harness = np.asarray(
                    compute_luma_16x16(np.asarray(dim.convert("RGB"))), dtype=np.float64
                )
            recomputed_cos = float(np.dot(p_vec, d_vec))
            self.assertGreater(recomputed_cos, 0.60)
            self.assertAlmostEqual(recomputed_cos, float(reported_cos), places=5)
            self.assertGreater(float(np.dot(p_harness_cos_ready, d_harness)), 0.60)

    def test_t3_10_f10_f11_curated_manifests_to_torch_loader(self) -> None:
        """T3-10 (#10 x #11): run_all.py curated manifests -> cloak_torch.data Stage 1/2/3 loaders."""
        assert_module_source_exists("cloak_torch.data")
        data_root = make_temp_dir(self, prefix="cloak_t310_")
        run_cli_ok(
            "scripts/datasets/run_all.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
            ],
            timeout=180.0,
        )
        run_torch_code(
            self,
            f"""
            import inspect
            from torch.utils.data import DataLoader, Dataset
            import cloak_torch.data as data_mod

            ds_cls = None
            for name in ("CloakManifestDataset", "CloakPortraitDataset", "PortraitDataset"):
                if hasattr(data_mod, name):
                    ds_cls = getattr(data_mod, name)
                    break
            if ds_cls is None:
                for _, obj in inspect.getmembers(data_mod, inspect.isclass):
                    if obj is not Dataset and issubclass(obj, Dataset):
                        ds_cls = obj
                        break
            assert ds_cls is not None, "No Dataset class found in cloak_torch.data"

            init_params = inspect.signature(ds_cls.__init__).parameters
            for split in ("stage1_train", "stage1_val", "stage2_train", "stage3_train"):
                if "data_root" in init_params:
                    ds = ds_cls(data_root={str(data_root)!r}, split=split)
                elif "root" in init_params:
                    ds = ds_cls(root={str(data_root)!r}, split=split)
                else:
                    ds = ds_cls({str(data_root)!r}, split=split)
                assert len(ds) > 0, f"Empty dataset for split {{split}}"
                sample = ds[0]
                img_key = next((k for k in ("portrait", "image") if k in sample), None)
                tsem_key = next((k for k in ("t_sem", "t_sem_img") if k in sample), None)
                pu_key = next((k for k in ("phantom_p_u", "p_u") if k in sample), None)
                key_field = next((k for k in ("key_hex", "key") if k in sample), None)
                assert img_key is not None, f"Missing portrait/image key in {{list(sample.keys())}}"
                assert tsem_key is not None, f"Missing t_sem/t_sem_img key in {{list(sample.keys())}}"
                assert pu_key is not None, f"Missing phantom_p_u/p_u key in {{list(sample.keys())}}"
                assert key_field is not None and len(sample[key_field]) >= 32, (
                    f"Missing or short key field in {{list(sample.keys())}}"
                )
                loader = DataLoader(ds, batch_size=min(2, len(ds)), shuffle=False)
                batch = next(iter(loader))
                assert batch[img_key].ndim == 4 and batch[img_key].shape[1] == 3
            """,
            required_modules=("cloak_torch.data",),
        )

    def test_t3_11_f11_f12_target_index_to_stage1_training(self) -> None:
        """T3-11 (#11 x #12): run_all.py manifests -> train_stage1.py --phase all --dry-run."""
        assert_path_exists("scripts/train_stage1.py")
        tmp = make_temp_dir(self, prefix="cloak_t311_")
        data_root = tmp / "data"
        out_dir = tmp / "stage1_out"
        run_cli_ok(
            "scripts/datasets/run_all.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
            ],
            timeout=180.0,
        )
        run_cli_ok(
            "scripts/train_stage1.py",
            [
                "--data-root",
                str(data_root),
                "--phase",
                "all",
                "--dry-run",
                "--synthetic",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(out_dir),
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        ckpt = _find_checkpoint_file(out_dir)
        self.assertTrue(ckpt.is_file())

    def test_t3_12_f12_f13_stage1_ckpt_to_stage2_garip_eot(self) -> None:
        """T3-12 (#12 x #13): Stage 1 dry-run checkpoint -> Stage 2 GARIP-OAdam + EoT curriculum."""
        assert_path_exists("scripts/train_stage1.py")
        assert_path_exists("scripts/train_stage2.py")
        tmp = make_temp_dir(self, prefix="cloak_t312_")
        s1_dir = tmp / "stage1"
        s2_dir = tmp / "stage2"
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
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(s1_dir),
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s1_ckpt = _find_checkpoint_file(s1_dir)
        proc = run_cli_ok(
            "scripts/train_stage2.py",
            [
                "--stage1-ckpt",
                str(s1_ckpt),
                "--dry-run",
                "--synthetic",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(s2_dir),
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s2_ckpt = _find_checkpoint_file(s2_dir)
        self.assertTrue(s2_ckpt.is_file())
        self.assertTrue(
            len(_find_json_artifacts(s2_dir)) > 0 or len(proc.stdout.strip()) > 0,
            "Stage 2 should emit training/gate telemetry",
        )

    def test_t3_13_f13_f14_stage2_ckpt_to_stage3_fomaml_12mp(self) -> None:
        """T3-13 (#13 x #14): Stage 2 dry-run checkpoint -> Stage 3 FOMAML + 2x hard-neg + 12 MP blend-back."""
        assert_path_exists("scripts/train_stage2.py")
        assert_path_exists("scripts/train_stage3.py")
        tmp = make_temp_dir(self, prefix="cloak_t313_")
        s2_dir = tmp / "stage2"
        s3_dir = tmp / "stage3"
        run_cli_ok(
            "scripts/train_stage2.py",
            [
                "--dry-run",
                "--synthetic",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(s2_dir),
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s2_ckpt = _find_checkpoint_file(s2_dir)
        run_cli_ok(
            "scripts/train_stage3.py",
            [
                "--stage2-ckpt",
                str(s2_ckpt),
                "--dry-run",
                "--synthetic",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(s3_dir),
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s3_ckpt = _find_checkpoint_file(s3_dir)
        self.assertTrue(s3_ckpt.is_file())

    def test_t3_14_f14_f15_stage3_ckpt_to_phase5_eval(self) -> None:
        """T3-14 (#14 x #15): Stage 3 dry-run checkpoint + splits holdout -> Phase 5 7-benchmark eval."""
        assert_path_exists("scripts/train_stage3.py")
        assert_path_exists("scripts/eval_phase5.py")
        tmp = make_temp_dir(self, prefix="cloak_t314_")
        data_bundle = build_synthetic_data_root(tmp / "data", include_12mp=True, size=64, seed=14)
        s3_dir = tmp / "stage3"
        p5_dir = tmp / "phase5"
        run_cli_ok(
            "scripts/train_stage3.py",
            [
                "--data-root",
                str(data_bundle["data_root"]),
                "--dry-run",
                "--synthetic",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(s3_dir),
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s3_ckpt = _find_checkpoint_file(s3_dir)
        run_cli_ok(
            "scripts/eval_phase5.py",
            [
                "--ckpt",
                str(s3_ckpt),
                "--data-root",
                str(data_bundle["data_root"]),
                "--dry-run",
                "--synthetic",
                "--export-2afc",
                "--export-vlm-prompts",
                "--device",
                "cpu",
                "--output-dir",
                str(p5_dir),
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        json_files = _find_json_artifacts(p5_dir)
        self.assertTrue(json_files, "eval_phase5.py must emit structured JSON benchmark/export artifacts")

    def test_t3_15_f14_f16_stage3_ckpt_to_12mp_inference(self) -> None:
        """T3-15 (#14 x #16): Stage 3 checkpoint -> infer.py --mode instant & --mode hybrid on 12 MP."""
        assert_path_exists("scripts/train_stage3.py")
        assert_path_exists("scripts/infer.py")
        tmp = make_temp_dir(self, prefix="cloak_t315_")
        fix = build_synthetic_12mp_fixture(tmp / "fix_12mp", width=4000, height=3000, seed=15)
        s3_dir = tmp / "stage3"
        run_cli_ok(
            "scripts/train_stage3.py",
            [
                "--dry-run",
                "--synthetic",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(s3_dir),
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s3_ckpt = _find_checkpoint_file(s3_dir)
        orig_u8 = np.asarray(Image.open(fix["image_path"]).convert("RGB"), dtype=np.uint8)
        outside = fix["signed_distance"] <= 0.0

        for mode in ("instant", "hybrid"):
            out_png = tmp / f"out_{mode}.png"
            run_cli_ok(
                "scripts/infer.py",
                [
                    "--ckpt",
                    str(s3_ckpt),
                    "--input",
                    str(fix["image_path"]),
                    "--output",
                    str(out_png),
                    "--mode",
                    mode,
                    "--ikm",
                    "tier3-t315-secret",
                    "--synthetic",
                    "--device",
                    "cpu",
                ],
                testcase=self,
                needs_torch=True,
                timeout=180.0,
            )
            self.assertTrue(out_png.is_file(), f"Missing inference output for mode={mode}")
            out_u8 = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.uint8)
            self.assertEqual(out_u8.shape, orig_u8.shape)
            outside_diff = int(np.max(np.abs(out_u8[outside].astype(np.int16) - orig_u8[outside].astype(np.int16))))
            self.assertEqual(outside_diff, 0, f"Mode {mode} modified pixels outside 48px F_geo")

    def test_t3_16_f07_f16_12mp_blendback_infer_iqa(self) -> None:
        """T3-16 (#7 x #16): 12 MP blend-back + infer.py outside-mask 0.0 diff & bounded ROI IQA."""
        assert_module_source_exists("cloak_torch.blendback")
        assert_path_exists("scripts/infer.py")
        tmp = make_temp_dir(self, prefix="cloak_t316_")
        fix = build_synthetic_12mp_fixture(tmp / "fix_12mp", width=4000, height=3000, seed=16)
        out_png = tmp / "cloaked_12mp.png"
        run_cli_ok(
            "scripts/infer.py",
            [
                "--input",
                str(fix["image_path"]),
                "--output",
                str(out_png),
                "--mode",
                "instant",
                "--ikm",
                "tier3-t316-secret",
                "--synthetic",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        orig = np.asarray(Image.open(fix["image_path"]).convert("RGB"), dtype=np.float64) / 255.0
        cloaked = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float64) / 255.0
        self.assertEqual(cloaked.shape, orig.shape)
        outside = fix["signed_distance"] <= 0.0
        self.assertEqual(float(np.max(np.abs(cloaked[outside] - orig[outside]))), 0.0)

        x1, y1, x2, y2 = [int(round(v)) for v in fix["bbox"]]
        roi_orig = orig[y1:y2:4, x1:x2:4, :]
        roi_cloak = cloaked[y1:y2:4, x1:x2:4, :]
        de = np_ciede2000(roi_orig, roi_cloak)
        ms = float(np_ms_ssim(roi_orig, roi_cloak, data_range=1.0))
        self.assertTrue(np.all(np.isfinite(de)))
        self.assertGreater(ms, 0.90)

    def test_t3_17_f15_f17_phase5_eval_runbook_gate_parity(self) -> None:
        """T3-17 (#15 x #17): Phase 5 eval thresholds match docs/TRAINING_RUNBOOK_4080TI.md 1:1."""
        eval_path = assert_path_exists("scripts/eval_phase5.py")
        runbook_info = validate_runbook("docs/TRAINING_RUNBOOK_4080TI.md")
        runbook_text = Path(runbook_info["path"]).read_text(encoding="utf-8")
        eval_text = eval_path.read_text(encoding="utf-8")

        required_thresholds = (
            ("70", r"(70%|0\.70)"),
            ("0.22", r"0\.22"),
            ("0.24", r"0\.24"),
            ("0.26", r"0\.26"),
            ("0.32", r"0\.32"),
            ("55", r"(55%|0\.55)"),
            ("0.30", r"0\.30"),
            ("0.36", r"0\.36"),
            ("48-56%", r"48.{0,5}56"),
            ("1.8", r"1\.8"),
            ("0.985", r"0\.985"),
        )
        for label, pattern in required_thresholds:
            self.assertRegex(
                runbook_text,
                pattern,
                f"Runbook missing Phase 5 threshold {label}",
            )
            self.assertRegex(
                eval_text,
                pattern,
                f"scripts/eval_phase5.py missing Phase 5 threshold {label}",
            )

    def test_t3_18_f01_f16_phase1_cloak_cross_check_infer(self) -> None:
        """T3-18 (#1 x #16): Independent Phase 1 cloak.color / cloak.metrics verifier on infer.py 12 MP output."""
        assert_module_source_exists("cloak_torch.blendback")
        assert_path_exists("scripts/infer.py")
        tmp = make_temp_dir(self, prefix="cloak_t318_")
        fix = build_synthetic_12mp_fixture(tmp / "fix_12mp", width=4000, height=3000, seed=18)
        out_png = tmp / "cloaked_12mp.png"
        run_cli_ok(
            "scripts/infer.py",
            [
                "--input",
                str(fix["image_path"]),
                "--output",
                str(out_png),
                "--mode",
                "instant",
                "--ikm",
                "tier3-t318-secret",
                "--synthetic",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )

        # Verify Phase 1 BT.709 basis orthogonality independently
        m_iso = bt709_orthonormal_basis()
        self.assertLess(float(np.max(np.abs(m_iso @ m_iso.T - np.eye(3)))), 1e-14)

        orig = np.asarray(Image.open(fix["image_path"]).convert("RGB"), dtype=np.float64) / 255.0
        cloaked = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float64) / 255.0
        outside = fix["signed_distance"] <= 0.0
        self.assertEqual(float(np.max(np.abs(cloaked[outside] - orig[outside]))), 0.0)

        x1, y1, x2, y2 = [int(round(v)) for v in fix["bbox"]]
        roi_orig = orig[y1:y2:4, x1:x2:4, :]
        roi_cloak = cloaked[y1:y2:4, x1:x2:4, :]
        mean_de = float(np.mean(np_ciede2000(roi_orig, roi_cloak)))
        msssim_val = float(np_ms_ssim(roi_orig, roi_cloak, data_range=1.0))
        self.assertTrue(np.isfinite(mean_de) and mean_de < 5.0, f"Unexpected ROI dE={mean_de}")
        self.assertTrue(np.isfinite(msssim_val) and msssim_val > 0.90, f"Unexpected MS-SSIM={msssim_val}")


if __name__ == "__main__":
    unittest.main()
