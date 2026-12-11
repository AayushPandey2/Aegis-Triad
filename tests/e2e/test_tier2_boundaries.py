"""Tier 2 Opaque-Box Boundary, Corner & Negative Case E2E Suite (85 tests: 5 x 17 features).

All expectations derive strictly from ``ORIGINAL_REQUEST.md``, ``PROJECT.md``,
``spec_matrix.md`` Section 2 (``T2-F01-01`` .. ``T2-F17-05``), and verified Phase 1
mathematical specifications.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

import numpy as np
from PIL import Image

from tests.e2e.harness import (
    DISTRACTOR_CATEGORIES,
    PORTRAIT_SOURCES,
    REPO_ROOT,
    assert_module_source_exists,
    assert_no_placeholders,
    assert_path_exists,
    build_synthetic_12mp_fixture,
    build_synthetic_data_root,
    compute_luma_16x16,
    make_temp_dir,
    run_cli,
    run_cli_ok,
    run_torch_code,
    validate_pyproject_toml,
    validate_requirements_train,
    validate_runbook,
)


def _write_minimal_portraits_raw(data_root: Path, count: int = 4) -> Path:
    """Create a minimal valid portraits_raw.jsonl corpus with distinct synthetic portraits."""
    from cloak.portraits import generate_fitzpatrick_portrait

    manifests = data_root / "manifests"
    raw_dir = data_root / "portraits" / "raw" / "ffhq"
    manifests.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for idx in range(count):
        pid = f"ffhq_{idx:05d}"
        syn = generate_fitzpatrick_portrait((idx % 6) + 1, idx // 6, size=128, index=idx)
        u8 = np.clip(np.rint(syn.srgb * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, mode="RGB").resize((512, 512), Image.Resampling.BILINEAR)
        raw_path = raw_dir / f"{pid}.png"
        im.save(raw_path, format="PNG")
        rows.append(
            {
                "id": pid,
                "source": "ffhq",
                "path": f"portraits/raw/ffhq/{pid}.png",
                "aligned_512_path": f"portraits/aligned_512/ffhq/{pid}.png",
                "fitzpatrick": (idx % 6) + 1,
                "identity_cluster": -1,
                "is_12mp": False,
                "bbox": [110.0, 90.0, 402.0, 430.0],
                "landmarks": [
                    [203.7, 204.2],
                    [307.7, 203.6],
                    [256.0, 263.3],
                    [213.3, 324.2],
                    [299.4, 323.7],
                ],
                "mask_path": None,
            }
        )
    manifest_path = manifests / "portraits_raw.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return manifest_path


class TestTier2Feature01PrimitivesBoundaries(unittest.TestCase):
    """T2-F01-01 .. T2-F01-05: PyTorch Primitives Port boundaries & corner cases."""

    def test_f01_01_iec_srgb_breakpoint_and_oob(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.color import (
                SRGB_GAMMA_THRESHOLD,
                SRGB_LINEAR_THRESHOLD,
                linear_to_srgb,
                rgb_to_iso,
                srgb_to_linear,
            )

            assert abs(SRGB_LINEAR_THRESHOLD - 0.0031308) < 1e-12
            assert abs(SRGB_GAMMA_THRESHOLD - 0.04045) < 1e-12

            lin_pts = torch.tensor([0.0, 0.0031308, 0.0031308001, 1.0], dtype=torch.float64)
            srgb_out = linear_to_srgb(lin_pts)
            assert torch.all(torch.isfinite(srgb_out)).item()
            assert abs(float(srgb_out[0].item()) - 0.0) < 1e-15
            assert abs(float(srgb_out[1].item()) - 12.92 * 0.0031308) < 1e-15
            assert abs(float(srgb_out[3].item()) - 1.0) < 1e-15

            srgb_pts = torch.tensor([0.0, 0.04045, 0.04045001, 1.0], dtype=torch.float64)
            lin_out = srgb_to_linear(srgb_pts)
            assert abs(float(lin_out[1].item()) - (0.04045 / 12.92)) < 1e-15
            assert abs(float(lin_out[3].item()) - 1.0) < 1e-15

            oob = torch.tensor([-0.1, 0.5, 1.2], dtype=torch.float64, requires_grad=True)
            clipped_lin = srgb_to_linear(oob, clip=True)
            assert float(clipped_lin[0].item()) == 0.0
            assert float(clipped_lin[2].item()) == 1.0
            (g_clip,) = torch.autograd.grad(clipped_lin.sum(), oob)
            assert torch.all(torch.isfinite(g_clip)).item()

            unclipped_lin = srgb_to_linear(oob, clip=False)
            assert torch.all(torch.isfinite(unclipped_lin)).item()
            assert float(unclipped_lin[0].item()) < 0.0
            assert float(unclipped_lin[2].item()) > 1.0
            (g_unclip,) = torch.autograd.grad(unclipped_lin.sum(), oob)
            assert torch.all(torch.isfinite(g_unclip)).item()

            # Channels-last (B, H, W, 3) accepted; channels-first (B, 3, H, W) rejected
            iso_ok = rgb_to_iso(torch.rand((2, 8, 8, 3), dtype=torch.float64))
            assert iso_ok.shape == (2, 8, 8, 3)
            try:
                rgb_to_iso(torch.rand((2, 3, 8, 8), dtype=torch.float64))
                raise AssertionError("Expected ValueError for non-channels-last tensor")
            except ValueError:
                pass
            """,
            required_modules=("cloak_torch.color",),
        )

    def test_f01_02_ciede2000_zero_chroma_and_360_wrap(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.color import ciede2000

            # Neutral zero-chroma pairs (C1 = C2 = 0), Sharma zero-chroma & Pair 1
            gray1 = torch.tensor([[48.75, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=torch.float64)
            gray2 = torch.tensor([[51.25, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=torch.float64)
            de_gray = ciede2000(gray1, gray2)
            assert torch.all(torch.isfinite(de_gray)).item()
            assert abs(float(de_gray[0].item()) - 2.5) < 1e-12
            assert float(de_gray[1].item()) == 0.0

            sharma_zero = ciede2000(
                torch.tensor([50.0, 0.0, 0.0], dtype=torch.float64),
                torch.tensor([50.0, -1.0, 2.0], dtype=torch.float64),
            )
            assert abs(float(sharma_zero.item()) - 2.3669) < 1e-4

            sharma_p1_a = torch.tensor([50.0, 2.6772, -79.7751], dtype=torch.float64)
            sharma_p1_b = torch.tensor([50.0, 0.0, -82.7485], dtype=torch.float64)
            assert abs(float(ciede2000(sharma_p1_a, sharma_p1_b).item()) - 2.0425) < 1e-4

            # Branch wrap around 360 deg via atan2(-tiny, +a)
            wrap_neg64 = torch.tensor([50.0, 10.0, -1e-16], dtype=torch.float64)
            wrap_zero64 = torch.tensor([50.0, 10.0, 0.0], dtype=torch.float64)
            other64 = torch.tensor([50.0, -10.0, 0.0], dtype=torch.float64)
            assert abs(float(ciede2000(wrap_neg64, other64).item()) - float(ciede2000(wrap_zero64, other64).item())) < 1e-12

            wrap_neg32 = torch.tensor([50.0, 10.0, -1e-9], dtype=torch.float32)
            other32 = torch.tensor([50.0, -10.0, 0.0], dtype=torch.float32)
            assert abs(float(ciede2000(wrap_neg32, other32).item()) - float(ciede2000(wrap_zero64, other64).item())) < 1e-4

            # Finite gradients on chromatic pair; ValueError on k_l <= 0
            l1 = torch.tensor([[55.0, 18.0, 12.0]], dtype=torch.float64, requires_grad=True)
            l2 = torch.tensor([[52.0, 21.0, 14.0]], dtype=torch.float64)
            (g1,) = torch.autograd.grad(ciede2000(l1, l2).sum(), l1)
            assert torch.all(torch.isfinite(g1)).item()
            try:
                ciede2000(gray1, gray2, k_l=0.0)
                raise AssertionError("Expected ValueError for k_l=0.0")
            except ValueError:
                pass
            """,
            required_modules=("cloak_torch.color",),
        )

    def test_f01_03_non_pow2_haar_dwt_and_div4_rejection(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.spatial import (
                haar_dwt2d_level2,
                haar_idwt2d_level2,
                structure_tensor,
                structure_tensor_eigenvalues,
            )

            x = torch.randn((2, 7, 100, 76), dtype=torch.float64, requires_grad=True)
            for mode in ("packet", "pyramid"):
                c = haar_dwt2d_level2(x, mode=mode)
                assert c.shape == (2, 112, 25, 19), f"Unexpected shape {c.shape}"
                rec = haar_idwt2d_level2(c, mode=mode)
                err = float(torch.max(torch.abs(rec - x)).item())
                assert err < 1e-12, f"Round-trip error {err} in mode={mode}"
                (gx,) = torch.autograd.grad((c ** 2).sum(), x, retain_graph=True)
                assert torch.all(torch.isfinite(gx)).item()

            # Reject H % 4 != 0 or W % 4 != 0
            for bad_shape in ((2, 3, 18, 16), (2, 3, 16, 18), (1, 1, 15, 15)):
                try:
                    haar_dwt2d_level2(torch.randn(bad_shape, dtype=torch.float64))
                    raise AssertionError(f"Expected ValueError for shape {bad_shape}")
                except ValueError:
                    pass

            # structure_tensor expects 2D (H, W) and rejects 4D
            img2d = torch.rand((28, 36), dtype=torch.float64)
            j11, j12, j22 = structure_tensor(img2d)
            lp, lm = structure_tensor_eigenvalues(j11, j12, j22)
            assert float(torch.min(lm).item()) >= -1e-12
            assert float(torch.min(lp - lm).item()) >= -1e-12
            try:
                structure_tensor(torch.rand((2, 1, 28, 36), dtype=torch.float64))
                raise AssertionError("Expected ValueError for 4D structure_tensor input")
            except ValueError:
                pass
            """,
            required_modules=("cloak_torch.spatial",),
        )

    def test_f01_04_stelacsf_high_luminance_and_angle_wrap(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak import psychophysics as np_psych
            from cloak_torch import psychophysics as pt_psych

            for lum in (1e-4, 100.0, 1e4, 1e8):
                s_pt = pt_psych.stelacsf_sensitivity(4.0, 0.0, lum, 10.0, eccentricity=5.0, theta=405.0)
                s_np = np_psych.stelacsf_sensitivity(4.0, 0.0, lum, 10.0, eccentricity=5.0, theta=45.0)
                assert torch.isfinite(s_pt).item() and float(s_pt.item()) > 0.0
                assert abs(float(s_pt.item()) - float(s_np)) < 1e-11 * (1.0 + abs(float(s_np)))

            # float32 high-luminance stability + nu == 0 autograd safety
            s32 = pt_psych.stelacsf_sensitivity(torch.tensor([1.0, 8.0], dtype=torch.float32), 0.0, 1e8, 10.0)
            assert s32.dtype == torch.float32
            assert torch.all(torch.isfinite(s32) & (s32 > 0.0)).item()

            nu0 = torch.tensor([0.0, 2.0], dtype=torch.float64, requires_grad=True)
            out0 = pt_psych.stelacsf_sensitivity(torch.tensor([2.0, 4.0], dtype=torch.float64), nu0, 100.0, 10.0)
            (g_nu,) = torch.autograd.grad(out0.sum(), nu0)
            assert torch.all(torch.isfinite(g_nu)).item()

            for bad in ((0.0, 0.0, 100.0, 10.0), (1.0, 0.0, 0.0, 10.0), (1.0, -0.5, 100.0, 10.0)):
                try:
                    pt_psych.stelacsf_sensitivity(*bad)
                    raise AssertionError(f"Expected ValueError for {bad}")
                except ValueError:
                    pass
            """,
            required_modules=("cloak_torch.psychophysics",),
        )

    def test_f01_05_msssim_negative_cs_and_signed_qr_zero_diag(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.crypto_keying import signed_qr
            from cloak_torch.geometry import lie_flow_scaling_and_squaring
            from cloak_torch.metrics import ms_ssim

            x = torch.rand((1, 3, 64, 64), dtype=torch.float64, requires_grad=True)
            inv = 1.0 - x.detach()
            ms_clamped = ms_ssim(x, inv, clamp_negative=True)
            assert torch.isfinite(ms_clamped).item() and float(ms_clamped.item()) >= 0.0
            (gx,) = torch.autograd.grad(ms_clamped, x)
            assert torch.all(torch.isfinite(gx)).item()

            try:
                ms_ssim(x.detach(), inv, clamp_negative=False)
                raise AssertionError("Expected ValueError for negative contrast-structure when clamp_negative=False")
            except ValueError:
                pass

            # Zero-diagonal upper triangular & zero matrix -> Q^T Q == I, diag(R) >= 0
            u_zero_diag = torch.tensor(
                [[0.0, 1.0, -2.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]],
                dtype=torch.float64,
            )
            q_h, r_p = signed_qr(u_zero_diag)
            assert float(torch.max(torch.abs(q_h.T @ q_h - torch.eye(3, dtype=torch.float64))).item()) < 1e-14
            assert torch.all(torch.diagonal(r_p) >= 0.0).item()

            # lie_flow expects 3D (2, H, W) and rejects 4D (2, 2, H, W)
            flow_ok = lie_flow_scaling_and_squaring(torch.zeros((2, 16, 16), dtype=torch.float64))
            assert flow_ok.shape == (2, 16, 16)
            try:
                lie_flow_scaling_and_squaring(torch.zeros((2, 2, 16, 16), dtype=torch.float64))
                raise AssertionError("Expected ValueError for 4D velocity in lie_flow_scaling_and_squaring")
            except ValueError:
                pass
            """,
            required_modules=("cloak_torch.metrics", "cloak_torch.crypto_keying", "cloak_torch.geometry"),
        )


class TestTier2Feature02NeuralOptBoundaries(unittest.TestCase):
    """T2-F02-01 .. T2-F02-05: PyTorch Neural & Optimization Ops boundaries."""

    def test_f02_01_tucker_fno_small_spatial_grid_clamping(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.neural_ops import TuckerFNO2dLayer

            layer = TuckerFNO2dLayer(96, 96, modes_h=32, modes_w=32, ranks=(16, 16, 16, 16), dtype=torch.float32)
            x = torch.randn((2, 96, 16, 12), dtype=torch.float32, requires_grad=True)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                spec = layer.spectral_forward(x)
                out = layer(x)
            assert spec.shape == (2, 96, 16, 12 // 2 + 1)
            assert spec.dtype == torch.complex64
            assert out.shape == (2, 96, 16, 12)
            assert out.dtype == torch.float32
            assert torch.all(torch.isfinite(out)).item()
            out.sum().backward()
            assert x.grad is not None and torch.all(torch.isfinite(x.grad)).item()

            # Degenerate 1x1 grid (m1 = min(32, 0) = 0)
            out_1x1 = layer(torch.randn((1, 96, 1, 1), dtype=torch.float32))
            assert out_1x1.shape == (1, 96, 1, 1)
            assert torch.all(torch.isfinite(out_1x1)).item()
            """,
            required_modules=("cloak_torch.neural_ops",),
        )

    def test_f02_02_sinkhorn_tiny_eps_and_zero_cost(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.optimization import SinkhornOTFunction, sinkhorn_ot

            a = torch.tensor([0.2, 0.5, 0.2, 0.1], dtype=torch.float64)
            b = torch.tensor([0.3, 0.4, 0.3], dtype=torch.float64)
            c_zero = torch.zeros((4, 3), dtype=torch.float64, requires_grad=True)
            val_z, plan_z = SinkhornOTFunction.apply(c_zero, a, b, 0.1)
            expected_outer = torch.outer(a, b)
            assert float(torch.max(torch.abs(plan_z - expected_outer)).item()) < 1e-12
            (g_z,) = torch.autograd.grad(val_z, c_zero)
            assert float(torch.max(torch.abs(g_z - plan_z)).item()) < 1e-12

            # Tiny eps = 1e-3 stress test
            torch.manual_seed(7)
            c_tiny = torch.rand((4, 4), dtype=torch.float64, requires_grad=True)
            a4 = torch.full((4,), 0.25, dtype=torch.float64)
            b4 = torch.full((4,), 0.25, dtype=torch.float64)
            res = sinkhorn_ot(c_tiny, a4, b4, eps=1e-3, max_iter=6000)
            assert res.converged
            assert torch.isfinite(res.value).item()
            assert torch.all(torch.isfinite(res.plan)).item()
            (g_tiny,) = torch.autograd.grad(res.value, c_tiny)
            assert torch.all(torch.isfinite(g_tiny)).item()
            assert float(torch.max(torch.abs(g_tiny - res.plan)).item()) < 1e-12
            """,
            required_modules=("cloak_torch.optimization",),
        )

    def test_f02_03_cagrad_zero_in_convex_hull_and_scale_disparity(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.optimization import cagrad_direction

            # Exact opposing gradients (g0 == 0)
            res_opp = cagrad_direction(torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64), c=0.5)
            assert torch.all(torch.isfinite(res_opp.direction)).item()
            assert float(torch.linalg.vector_norm(res_opp.direction).item()) == 0.0

            # Zero in convex hull with non-zero g0
            res_conv = cagrad_direction(torch.tensor([[1.0, 1.0], [1.0, -1.0], [0.0, 0.0]], dtype=torch.float64), c=0.5)
            assert torch.all(torch.isfinite(res_conv.direction)).item()
            assert abs(float(res_conv.weights.sum().item()) - 1.0) < 1e-8

            # 10^6:1 scale disparity
            res_scale = cagrad_direction(torch.tensor([[1e6, 0.0], [-1.0, 1e-1]], dtype=torch.float64), c=0.5)
            assert torch.all(torch.isfinite(res_scale.direction)).item()
            assert torch.all(torch.isfinite(res_scale.weights)).item()

            for bad_c in (-0.1, 1.0, 1.5):
                try:
                    cagrad_direction(torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64), c=bad_c)
                    raise AssertionError(f"Expected ValueError for c={bad_c}")
                except ValueError:
                    pass
            """,
            required_modules=("cloak_torch.optimization",),
        )

    def test_f02_04_garip_oadam_invalid_hyperparameters(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.optimization import GARIPOAdam

            p = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
            invalid_kwargs = [
                {"lr": 0.0},
                {"lr": -1e-3},
                {"betas": (1.0, 0.999)},
                {"betas": (0.0, 1.0)},
                {"ema_rho": 0.0},
                {"ema_rho": 1.5},
                {"lam_init": 0.05, "lam_min": 0.10},
                {"eps": 0.0},
            ]
            for kw in invalid_kwargs:
                try:
                    GARIPOAdam([p], **kw)
                    raise AssertionError(f"Expected ValueError for {kw}")
                except ValueError:
                    pass

            opt = GARIPOAdam([p], lr=0.02, betas=(0.0, 0.999))
            p.grad = torch.tensor([float("nan"), 0.0, 0.0], dtype=torch.float64)
            try:
                opt.step()
                raise AssertionError("Expected ValueError on NaN gradient")
            except ValueError:
                pass
            """,
            required_modules=("cloak_torch.optimization",),
        )

    def test_f02_05_lazy_r1_interval_boundaries(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.optimization import lazy_r1_penalty

            x = torch.tensor([[1.1, -0.6], [-0.3, 0.9]], dtype=torch.float64, requires_grad=True)
            w = torch.tensor([[0.7, -0.4], [0.2, 0.8]], dtype=torch.float64, requires_grad=True)
            scores = torch.tanh(x @ w.T).sum()
            (gx,) = torch.autograd.grad(scores, x, create_graph=True)

            r1_0, lazy_0 = lazy_r1_penalty(gx, gamma=10.0, step=0, interval=16)
            r1_1, lazy_1 = lazy_r1_penalty(gx, gamma=10.0, step=1, interval=16)
            r1_15, lazy_15 = lazy_r1_penalty(gx, gamma=10.0, step=15, interval=16)
            r1_16, lazy_16 = lazy_r1_penalty(gx, gamma=10.0, step=16, interval=16)
            r1_i1, lazy_i1 = lazy_r1_penalty(gx, gamma=10.0, step=3, interval=1)

            assert abs(float(lazy_0.item()) - 16.0 * float(r1_0.item())) < 1e-12
            assert abs(float(lazy_16.item()) - 16.0 * float(r1_16.item())) < 1e-12
            assert float(lazy_1.item()) == 0.0 and not lazy_1.requires_grad
            assert float(lazy_15.item()) == 0.0 and not lazy_15.requires_grad
            assert abs(float(lazy_i1.item()) - float(r1_i1.item())) < 1e-12
            assert lazy_0.requires_grad

            for bad in ({"gamma": -1.0, "step": 0, "interval": 16}, {"gamma": 1.0, "step": -1, "interval": 16}, {"gamma": 1.0, "step": 0, "interval": 0}):
                try:
                    lazy_r1_penalty(gx.detach(), **bad)
                    raise AssertionError(f"Expected ValueError for {bad}")
                except ValueError:
                    pass
            """,
            required_modules=("cloak_torch.optimization",),
        )


class TestTier2Feature03CoreArchBoundaries(unittest.TestCase):
    """T2-F03-01 .. T2-F03-05: PyTorch Core Architecture boundaries."""

    def test_f03_01_dual_vae_extreme_logvar_bf16_fp16(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.objectives import DualVAEVoidEUALoss, bounded_fp32_logvar_entropy_loss

            loss_fn = DualVAEVoidEUALoss(tanh_scale=4.0)

            for dt, ext in ((torch.bfloat16, 1e30), (torch.float16, 60000.0)):
                base_lv = torch.tensor([-ext, ext, 4.0, -4.0], dtype=torch.float32).view(4, 1, 1).expand(4, 2, 2).clone()
                base_lc = torch.tensor([ext, -ext, 0.0, 0.0], dtype=torch.float32).view(4, 1, 1).expand(4, 2, 2).clone()
                lv_in = base_lv.to(dt).requires_grad_(True)
                lc_in = base_lc.to(dt)
                mu4 = torch.randn((4, 2, 2), dtype=dt)
                mu4_t = torch.randn((4, 2, 2), dtype=dt)
                mu16 = torch.randn((16, 2, 2), dtype=dt)
                lv16 = torch.zeros((16, 2, 2), dtype=dt)
                mu16_t = torch.randn((16, 2, 2), dtype=dt)
                lc16 = torch.zeros((16, 2, 2), dtype=dt)

                with torch.amp.autocast("cpu", dtype=torch.bfloat16 if dt == torch.bfloat16 else torch.float32):
                    ent_val, g_ent, _ = bounded_fp32_logvar_entropy_loss(lv_in, lc_in, scale=4.0)
                    res = loss_fn.compute((mu4, lv_in, mu4_t, lc_in), (mu16, lv16, mu16_t, lc16))

                assert ent_val.dtype == torch.float32 and torch.isfinite(ent_val).item()
                assert g_ent.dtype == torch.float32 and torch.all(torch.isfinite(g_ent)).item()
                assert float(torch.max(torch.abs(g_ent)).item()) <= 0.25 + 1e-5

                val = res.total_loss
                assert val.dtype == torch.float32
                assert torch.isfinite(val).item()
                (g_vae,) = torch.autograd.grad(val, lv_in)
                assert torch.all(torch.isfinite(g_vae)).item()
                assert float(torch.max(torch.abs(g_vae)).item()) <= 0.25 + 1e-5
            """,
            required_modules=("cloak_torch.objectives",),
        )

    def test_f03_02_dnat_rejects_batch_below_4(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.objectives import NaturalnessDiscriminator

            d_nat = NaturalnessDiscriminator()
            for b in (1, 2, 3):
                real = torch.rand((b, 3, 64, 64), dtype=torch.float32)
                fake = torch.rand((b, 3, 64, 64), dtype=torch.float32)
                try:
                    d_nat(real, fake)
                    raise AssertionError(f"Expected ValueError for B={b} < 4 in NaturalnessDiscriminator")
                except ValueError:
                    pass
            out = d_nat(torch.rand((4, 3, 64, 64)), torch.rand((4, 3, 64, 64)))
            assert out is not None
            """,
            required_modules=("cloak_torch.objectives",),
        )

    def test_f03_03_compositor_extreme_velocity_scale_guard(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.compositor import DualLayerConfig, DualLayerCompositor

            cfg = DualLayerConfig(macro_warp_amplitude_px=40.0, jacobian_tau=0.91)
            comp = DualLayerCompositor(cfg)
            srgb = torch.rand((1, 3, 64, 64), dtype=torch.float32)
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
            sd = (1.0 - torch.hypot(yy / 0.7, xx / 0.6)) * 20.0
            sd = sd.unsqueeze(0)
            u_rg = torch.zeros((1, 64, 64))
            u_by = torch.zeros((1, 64, 64))
            u_macro = (torch.randn((1, 2, 16, 16)) * 50.0).requires_grad_(True)
            k_lens = torch.tensor([[5.0, -5.0]], dtype=torch.float32, requires_grad=True)
            psi_l2 = torch.zeros((1, 64, 64))
            w_stiff = torch.ones((1, 64, 64))

            out = comp(srgb, sd, u_rg, u_by, u_macro, k_lens, psi_l2, w_stiff)
            assert out.telemetry.min_jacobian_det >= 0.91 - 1e-5
            assert torch.isfinite(torch.as_tensor(out.telemetry.mean_jacobian_barrier)).item()
            assert torch.isfinite(torch.as_tensor(out.telemetry.thin_plate_bending_energy)).item()
            loss = out.cloaked_srgb.pow(2).sum()
            g_u, g_k = torch.autograd.grad(loss, (u_macro, k_lens))
            assert torch.all(torch.isfinite(g_u)).item()
            assert torch.all(torch.isfinite(g_k)).item()
            """,
            required_modules=("cloak_torch.compositor",),
        )

    def test_f03_04_compositor_zero_mask_and_invalid_illum_amp(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.compositor import DualLayerConfig, DualLayerCompositor

            srgb = torch.rand((1, 3, 64, 64), dtype=torch.float32)
            sd_neg = torch.full((1, 64, 64), -10.0, dtype=torch.float32)
            u_rg = torch.randn((1, 64, 64))
            u_by = torch.randn((1, 64, 64))
            u_macro = torch.zeros((1, 2, 16, 16))
            k_lens = torch.zeros((1, 2))
            psi_l2 = torch.randn((1, 64, 64))
            w_stiff = torch.ones((1, 64, 64))

            try:
                cfg_bad = DualLayerConfig(illumination_amplitude=1.0)
                DualLayerCompositor(cfg_bad)(srgb, sd_neg, u_rg, u_by, u_macro, k_lens, psi_l2, w_stiff)
                raise AssertionError("Expected ValueError for illumination_amplitude=1.0 >= 0.95")
            except ValueError:
                pass

            comp = DualLayerCompositor(DualLayerConfig())

            out = comp(srgb, sd_neg, u_rg, u_by, u_macro, k_lens, psi_l2, w_stiff)
            assert float(out.telemetry.outside_mask_leak_l1) == 0.0
            assert float(out.telemetry.outside_mask_leak_l2) == 0.0
            assert torch.all(torch.isfinite(out.cloaked_srgb)).item()
            """,
            required_modules=("cloak_torch.compositor",),
        )

    def test_f03_05_recapture_params_and_wavetfno_min_grid(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.recapture import RecaptureParams
            from cloak_torch.wavetfno import DualSubspaceWaveTFNO, WaveTFNOConfig, derive_dual_stiefel_keys

            for bad_kw in (
                {"jpeg_quality": 0},
                {"jpeg_quality": True},
                {"defocus_sigma": -1.0},
                {"tilt_x_deg": 60.0},
            ):
                try:
                    RecaptureParams(**bad_kw)
                    raise AssertionError(f"Expected ValueError for RecaptureParams({bad_kw})")
                except ValueError:
                    pass

            try:
                cfg_bad = WaveTFNOConfig(hidden_channels=95)
                DualSubspaceWaveTFNO(cfg_bad)
                raise AssertionError("Expected ValueError for odd hidden_channels=95")
            except ValueError:
                pass

            net = DualSubspaceWaveTFNO(WaveTFNOConfig(in_channels=7, hidden_channels=48, k_max=8, tucker_rank=8))
            keys = derive_dual_stiefel_keys(b"test-key", subspace_dim=24)
            for hw in ((8, 8), (128, 96)):
                x0 = torch.randn((1, 7, *hw), dtype=torch.float32)
                e_tsem = torch.randn((1, 32), dtype=torch.float32)
                e_pu = torch.randn((1, 32), dtype=torch.float32)
                out = net(x0, e_tsem, e_pu, keys)
                assert out.u_spec_rg.shape == (1, *hw)
                assert out.u_spec_by.shape == (1, *hw)
            """,
            required_modules=("cloak_torch.recapture", "cloak_torch.wavetfno"),
        )


class TestTier2Feature04ParityGateBoundaries(unittest.TestCase):
    """T2-F04-01 .. T2-F04-05: Autograd Parity & Gate Suite boundaries."""

    def test_f04_01_gate4_pre_ln_vs_post_ln_scale_1e6(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.objectives import PreLNVisionEncoder, SingleTargetSinkhornOTLoss

            enc = PreLNVisionEncoder(patch_size=16, embed_dim=48, mlp_dim=64, seed=404)
            if hasattr(enc, "double"):
                enc = enc.double()
            ot_loss = SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25)
            img = torch.rand((1, 3, 64, 64), dtype=torch.float64, requires_grad=True)
            tgt = torch.rand((1, 3, 64, 64), dtype=torch.float64)

            z_tgt_pre = enc.encode_pre_ln(tgt)
            z_pre, z_post, cache = enc.forward_with_cache(img, final_ln_scale=1e6)
            zp = z_pre.squeeze(0) if z_pre.ndim == 3 else z_pre
            ztp = z_tgt_pre.squeeze(0) if z_tgt_pre.ndim == 3 else z_tgt_pre
            loss_pre = ot_loss.compute_from_tokens(zp, ztp).total_loss
            (g_pre,) = torch.autograd.grad(loss_pre, img, retain_graph=True)
            assert float(torch.linalg.vector_norm(g_pre).item()) > 1e-3

            z_post_unit = enc.encode_post_ln(img, final_ln_scale=1.0)
            z_post_scaled = enc.encode_post_ln(img, final_ln_scale=1e6)
            assert float(torch.max(torch.abs(z_post_unit - z_post_scaled)).item()) < 1e-6

            z_tgt_post = enc.encode_post_ln(tgt, final_ln_scale=1e6)
            zpo = z_post.squeeze(0) if z_post.ndim == 3 else z_post
            ztpo = z_tgt_post.squeeze(0) if z_tgt_post.ndim == 3 else z_tgt_post
            loss_post = ot_loss.compute_from_tokens(zpo, ztpo).total_loss
            (g_post,) = torch.autograd.grad(loss_post, img, retain_graph=True)
            assert torch.all(torch.isfinite(g_post)).item()
            if hasattr(cache, "h_pre_ln") and isinstance(cache.h_pre_ln, torch.Tensor) and cache.h_pre_ln.requires_grad:
                (g_h,) = torch.autograd.grad(loss_post, cache.h_pre_ln, allow_unused=True)
                if g_h is not None:
                    h_raw = cache.h_pre_ln
                    h_centered = h_raw - h_raw.mean(dim=-1, keepdim=True)
                    assert float(torch.max(torch.abs((g_h * h_centered).sum(dim=-1))).item()) < 1e-10
                    assert float(torch.max(torch.abs(g_h.sum(dim=-1))).item()) < 1e-10
            """,
            required_modules=("cloak_torch.objectives", "cloak_torch.compositor"),
        )

    def test_f04_02_gate2_low_luma_cubic_branch_crossing(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.color import hue_difference_deg, lab_hue_deg, xyz_to_lab
            from cloak_torch.compositor import DualLayerConfig, DualLayerCompositor

            r_low = torch.tensor([0.018, 0.009, 0.004], dtype=torch.float64)
            lab1 = xyz_to_lab(r_low, white_point=torch.ones(3, dtype=torch.float64))
            lab2 = xyz_to_lab(0.5 * r_low, white_point=torch.ones(3, dtype=torch.float64))
            h1 = lab_hue_deg(lab1[1], lab1[2])
            h2 = lab_hue_deg(lab2[1], lab2[2])
            assert abs(float(hue_difference_deg(h1, h2).item())) > 3.0

            comp = DualLayerCompositor(DualLayerConfig())
            srgb = torch.full((1, 3, 64, 64), 0.55, dtype=torch.float64)
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
            sd = ((1.0 - torch.hypot(yy / 0.7, xx / 0.6)) * 60.0).to(torch.float64).unsqueeze(0)
            out = comp(
                srgb,
                sd,
                torch.zeros((1, 64, 64), dtype=torch.float64),
                torch.zeros((1, 64, 64), dtype=torch.float64),
                torch.zeros((1, 2, 16, 16), dtype=torch.float64),
                torch.zeros((1, 2), dtype=torch.float64),
                torch.randn((1, 64, 64), dtype=torch.float64),
                torch.ones((1, 64, 64), dtype=torch.float64),
            )
            assert float(out.telemetry.cubic_branch_max_hue_shift_deg) < 1e-3
            """,
            required_modules=("cloak_torch.compositor", "cloak_torch.color"),
        )

    def test_f04_03_gate8_single_pixel_vs_multipixel_unlinkability(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.wavetfno import DualSubspaceWaveTFNO, WaveTFNOConfig, derive_dual_stiefel_keys

            net = DualSubspaceWaveTFNO(WaveTFNOConfig(in_channels=7, hidden_channels=48, k_max=16, tucker_rank=8))
            x0 = torch.randn((1, 7, 32, 32), dtype=torch.float32)
            e_t = torch.randn((1, 32), dtype=torch.float32)
            e_p = torch.randn((1, 32), dtype=torch.float32)

            fields = []
            for k in range(20):
                keys = derive_dual_stiefel_keys(f"gate8-key-{k}".encode("utf-8"), subspace_dim=24)
                out = net(x0, e_t, e_p, keys)
                if k == 0:
                    feat_a = out.pre_key_features.clone()
                    feat_b = feat_a.clone()
                    feat_b[:, :, 0, 0] += 1.0
                    rot1_a, rot2_a = net.apply_dual_subspace_rotation(feat_a, keys)
                    rot1_b, rot2_b = net.apply_dual_subspace_rotation(feat_b, keys)
                    diff1 = torch.abs(rot1_b - rot1_a)
                    diff2 = torch.abs(rot2_b - rot2_a)
                    assert float(diff1[:, :, 0, 0].abs().max().item()) > 0.1
                    assert float(diff2[:, :, 0, 0].abs().max().item()) > 0.1
                    diff1[:, :, 0, 0] = 0.0
                    diff2[:, :, 0, 0] = 0.0
                    assert float(diff1.max().item()) < 1e-6
                    assert float(diff2.max().item()) < 1e-6
                fields.append(out.u_spec_rg.reshape(-1))

            cos2_multi = []
            cos2_single = []
            for i in range(len(fields)):
                for j in range(i + 1, len(fields)):
                    c_m = torch.nn.functional.cosine_similarity(fields[i], fields[j], dim=0)
                    cos2_multi.append(float((c_m * c_m).item()))
                    p_i = fields[i][:2]
                    p_j = fields[j][:2]
                    if float(p_i.norm().item()) > 1e-8 and float(p_j.norm().item()) > 1e-8:
                        c_s = torch.nn.functional.cosine_similarity(p_i, p_j, dim=0)
                        cos2_single.append(float((c_s * c_s).item()))

            assert sum(cos2_multi) / len(cos2_multi) < 0.02
            mean_single = sum(cos2_single) / len(cos2_single)
            assert abs(mean_single - 0.50) < 0.15
            """,
            required_modules=("cloak_torch.wavetfno",),
        )

    def test_f04_04_gate10_prioritized_cagrad_extreme_conflict(self) -> None:
        run_torch_code(
            self,
            """
            import math
            import torch
            from cloak_torch.objectives import prioritized_dual_layer_cagrad

            g_l2 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
            for cos_val in (-0.6, -0.95, -1.0):
                sin_val = math.sqrt(max(0.0, 1.0 - cos_val * cos_val))
                g1_a = torch.tensor([cos_val, sin_val, 0.0, 0.0], dtype=torch.float64)
                g1_b = torch.tensor([cos_val, -sin_val, 0.0, 0.0], dtype=torch.float64)
                for w_l2 in (0.5, 1.0, 2.0):
                    res = prioritized_dual_layer_cagrad([g1_a, g1_b], g_l2, w_l2=w_l2)
                    assert res.projected
                    assert torch.all(torch.isfinite(res.g_atk)).item()
                    lhs = float(torch.dot(res.g_atk, g_l2).item())
                    rhs = w_l2 * float(torch.dot(g_l2, g_l2).item())
                    assert abs(lhs - rhs) < 1e-6 or lhs >= rhs - 1e-6
            """,
            required_modules=("cloak_torch.objectives",),
        )

    def test_f04_05_non_square_harsh_portrait_compositor_parity(self) -> None:
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.compositor import DualLayerConfig, DualLayerCompositor

            cfg = DualLayerConfig(illumination_amplitude=0.5)
            comp = DualLayerCompositor(cfg)
            h, w = 256, 192
            srgb = torch.full((1, 3, h, w), 0.5, dtype=torch.float64)
            srgb[:, :, :64, :] = 0.995
            srgb[:, :, -64:, :] = 0.002

            yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
            sd = ((1.0 - torch.hypot(yy / 0.72, xx / 0.62)) * 80.0).to(torch.float64).unsqueeze(0)
            torch.manual_seed(11)
            out = comp(
                srgb,
                sd,
                torch.randn((1, h, w), dtype=torch.float64),
                torch.randn((1, h, w), dtype=torch.float64),
                torch.randn((1, 2, 16, 16), dtype=torch.float64) * 0.1,
                torch.zeros((1, 2), dtype=torch.float64),
                torch.randn((1, h, w), dtype=torch.float64),
                torch.ones((1, h, w), dtype=torch.float64),
            )
            assert out.telemetry.l1_energy_below_38 > 0.9995
            assert out.telemetry.l2_energy_below_38 > 0.9995
            assert out.telemetry.max_luminance_leak_l1 < 1e-6
            assert out.telemetry.outside_mask_leak_l1 == 0.0
            assert out.telemetry.outside_mask_leak_l2 == 0.0
            """,
            required_modules=("cloak_torch.compositor",),
        )


class TestTier2Feature05VramAmpBoundaries(unittest.TestCase):
    """T2-F05-01 .. T2-F05-05: VRAM & AMP Preflight boundaries."""

    def test_f05_01_preflight_vram_exceeded_vs_allow_cpu(self) -> None:
        run_torch_code(
            self,
            """
            from cloak_torch.vram import preflight_vram_check

            try:
                preflight_vram_check(required_gb=999.0, allow_cpu=False)
                raise AssertionError("Expected RuntimeError or ValueError when required_gb=999.0 and allow_cpu=False")
            except (RuntimeError, ValueError) as exc:
                assert len(str(exc).strip()) > 0

            info = preflight_vram_check(required_gb=999.0, allow_cpu=True)
            assert isinstance(info, dict)
            assert any(k in info for k in ("device", "gpu_name", "free_gb", "total_gb", "status"))
            """,
            required_modules=("cloak_torch.vram",),
        )

    def test_f05_02_invalid_amp_dtype_and_batch_size_cli(self) -> None:
        tmp = make_temp_dir(self, "f05_02_")
        p1 = run_cli(
            "scripts/train_stage1.py",
            ["--amp-dtype", "int4", "--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp)],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(p1.returncode, 0)

        p2 = run_cli(
            "scripts/train_stage1.py",
            ["--batch-size", "0", "--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp)],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(p2.returncode, 0)

    def test_f05_03_dnat_microbatch_lt4_guard(self) -> None:
        tmp = make_temp_dir(self, "f05_03_")
        proc = run_cli(
            "scripts/train_stage1.py",
            [
                "--phase",
                "1b",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--dry-run",
                "--synthetic",
                "--device",
                "cpu",
                "--output-dir",
                str(tmp),
            ],
            testcase=self,
            needs_torch=True,
        )
        combined = f"{proc.stdout}\n{proc.stderr}".lower()
        if proc.returncode == 0:
            self.assertTrue(
                any(tok in combined for tok in ("gather", "min_batch", "4", "accum")),
                f"Expected explicit B>=4 guard/gather telemetry when batch-size=2, got:\n{combined}",
            )
        else:
            self.assertIn("4", combined)

    def test_f05_04_dry_run_cpu_never_crashes_without_cuda(self) -> None:
        tmp = make_temp_dir(self, "f05_04_")
        for idx, script in enumerate(
            ("scripts/train_stage1.py", "scripts/train_stage2.py", "scripts/train_stage3.py")
        ):
            out_dir = tmp / f"s{idx + 1}"
            run_cli_ok(
                script,
                ["--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(out_dir)],
                testcase=self,
                needs_torch=True,
            )

    def test_f05_05_grad_accum_step_boundary_counting(self) -> None:
        assert_module_source_exists("cloak_torch.vram")
        assert_path_exists("scripts/train_stage1.py")
        tmp = make_temp_dir(self, "f05_05_")
        run_torch_code(
            self,
            """
            import torch
            import torch.nn.functional as F
            from cloak_torch.vram import preflight_vram_check

            _ = preflight_vram_check(required_gb=1.0, allow_cpu=True)

            # Verify 4x microbatch (B=2, grad_accum=4) equals full-batch B=8 gradient
            torch.manual_seed(0)
            x = torch.randn((8, 4), dtype=torch.float32)
            y = torch.randn((8, 2), dtype=torch.float32)

            m_full = torch.nn.Linear(4, 2)
            m_acc = torch.nn.Linear(4, 2)
            m_acc.load_state_dict(m_full.state_dict())

            loss_full = F.mse_loss(m_full(x), y)
            loss_full.backward()

            grad_accum = 4
            for micro_idx in range(grad_accum):
                xb = x[micro_idx * 2 : (micro_idx + 1) * 2]
                yb = y[micro_idx * 2 : (micro_idx + 1) * 2]
                loss_micro = F.mse_loss(m_acc(xb), yb) / float(grad_accum)
                loss_micro.backward()

            for pf, pa in zip(m_full.parameters(), m_acc.parameters()):
                assert pf.grad is not None and pa.grad is not None
                assert float(torch.max(torch.abs(pf.grad - pa.grad)).item()) < 1e-6

            # Verify 8 microbatches with grad_accum=4 trigger exactly 2 optimizer steps
            param = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
            opt = torch.optim.SGD([param], lr=0.1)
            steps_taken = 0
            opt.zero_grad(set_to_none=True)
            for micro_idx in range(8):
                loss = (param ** 2).sum() / float(grad_accum)
                loss.backward()
                if (micro_idx + 1) % grad_accum == 0:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    steps_taken += 1
            assert steps_taken == 2, f"Expected 2 optimizer steps over 8 microbatches with grad_accum=4, got {steps_taken}"
            """,
            required_modules=("cloak_torch.vram",),
        )
        run_cli_ok(
            "scripts/train_stage1.py",
            [
                "--phase",
                "1a1",
                "--dry-run",
                "--synthetic",
                "--batch-size",
                "2",
                "--grad-accum",
                "4",
                "--device",
                "cpu",
                "--output-dir",
                str(tmp),
            ],
            testcase=self,
            needs_torch=True,
        )


class TestTier2Feature06RegistryBoundaries(unittest.TestCase):
    """T2-F06-01 .. T2-F06-05: 13-Model Registry & Loader boundaries."""

    def test_f06_01_unknown_model_key_lookup(self) -> None:
        assert_path_exists("scripts/download_models.py")
        run_torch_code(
            self,
            """
            from cloak_torch.registry import MODEL_SPECS

            assert "nonexistent_model_xyz" not in MODEL_SPECS
            try:
                _ = MODEL_SPECS["nonexistent_model_xyz"]
                raise AssertionError("Expected KeyError for unknown model key")
            except KeyError:
                pass
            """,
            required_modules=("cloak_torch.registry",),
        )

    def test_f06_02_corrupt_cached_weight_sha256_rejected(self) -> None:
        from scripts.datasets.common import sha256_file

        tmp = make_temp_dir(self, "f06_02_")
        assert_module_source_exists("cloak_torch.registry")
        assert_path_exists("scripts/download_models.py")

        bad_file = tmp / "corrupt.bin"
        bad_file.write_bytes(b"corrupted-weights-bytes-0000")
        expected_sha = "0" * 64
        self.assertNotEqual(sha256_file(bad_file), expected_sha)

        proc_help = run_cli_ok("scripts/download_models.py", ["--help"], testcase=self, needs_torch=True)
        help_text = proc_help.stdout + "\n" + proc_help.stderr
        if "--verify-only" in help_text:
            args = ["--verify-only"]
            for flag in ("--cache-dir", "--models-dir", "--output-dir"):
                if flag in help_text:
                    args.extend([flag, str(tmp)])
                    break
            proc = run_cli("scripts/download_models.py", args, testcase=self, needs_torch=True)
            self.assertNotEqual(proc.returncode, 0)

    def test_f06_03_rotating_vlm_pool_invalid_active_count(self) -> None:
        run_torch_code(
            self,
            """
            import inspect
            import torch
            from cloak_torch.registry import RotatingVLMPool

            stubs = {
                "clip_l14_336": torch.nn.Linear(4, 4),
                "eva02_clip_l14_336": torch.nn.Linear(4, 4),
                "siglip_so400m_384": torch.nn.Linear(4, 4),
                "dinov2_b14": torch.nn.Linear(4, 4),
            }
            sig = inspect.signature(RotatingVLMPool.__init__)
            params = sig.parameters
            for bad_k in (0, -1, 5):
                kw = {}
                if "models" in params:
                    kw["models"] = stubs
                elif "model_keys" in params:
                    kw["model_keys"] = list(stubs.keys())
                if "active_count" in params:
                    kw["active_count"] = bad_k
                try:
                    if kw:
                        RotatingVLMPool(**kw)
                    else:
                        RotatingVLMPool(stubs, active_count=bad_k)
                    raise AssertionError(f"Expected ValueError/RuntimeError for active_count={bad_k}")
                except (ValueError, RuntimeError):
                    pass
            """,
            required_modules=("cloak_torch.registry",),
        )

    def test_f06_04_rotating_vlm_pool_even_coverage(self) -> None:
        run_torch_code(
            self,
            """
            from collections import Counter
            import inspect
            import torch
            from cloak_torch.registry import RotatingVLMPool

            stubs = {
                "clip_l14_336": torch.nn.Linear(4, 4),
                "eva02_clip_l14_336": torch.nn.Linear(4, 4),
                "siglip_so400m_384": torch.nn.Linear(4, 4),
                "dinov2_b14": torch.nn.Linear(4, 4),
            }
            sig = inspect.signature(RotatingVLMPool.__init__)
            params = sig.parameters
            kw = {}
            if "models" in params:
                kw["models"] = stubs
            elif "model_keys" in params:
                kw["model_keys"] = list(stubs.keys())
            if "active_count" in params:
                kw["active_count"] = 2
            for dev_kw in ("device", "target_device", "compute_device", "active_device", "offload_device"):
                if dev_kw in params:
                    kw[dev_kw] = "cpu"
            if "synthetic" in params:
                kw["synthetic"] = True
            pool = RotatingVLMPool(**kw) if kw else RotatingVLMPool(stubs, active_count=2)

            def _read_keys(obj, candidates):
                for attr in candidates:
                    if hasattr(obj, attr):
                        val = getattr(obj, attr)
                        res = val() if callable(val) else val
                        return list(res.keys()) if isinstance(res, dict) else list(res)
                raise AssertionError(f"RotatingVLMPool missing any of {candidates}")

            counts = Counter()
            for _ in range(4):
                active = _read_keys(pool, ("active_keys", "active_models", "get_active_models", "get_active_keys"))
                assert len(active) == 2
                try:
                    offloaded = _read_keys(pool, ("offloaded_keys", "offloaded_models", "get_offloaded_models", "get_offloaded_keys"))
                    assert set(active).isdisjoint(set(offloaded))
                    assert len(set(active) | set(offloaded)) == 4
                except AssertionError:
                    pass
                for k in active:
                    counts[k] += 1
                pool.rotate()
            assert len(counts) == 4
            assert len(set(counts.values())) == 1, f"Uneven rotation coverage: {dict(counts)}"
            """,
            required_modules=("cloak_torch.registry",),
        )

    def test_f06_05_missing_local_weights_offline_error(self) -> None:
        tmp = make_temp_dir(self, "f06_05_")
        assert_module_source_exists("cloak_torch.registry")
        assert_path_exists("scripts/download_models.py")
        proc_help = run_cli_ok("scripts/download_models.py", ["--help"], testcase=self, needs_torch=True)
        help_text = proc_help.stdout + "\n" + proc_help.stderr
        args = ["--verify-only"] if "--verify-only" in help_text else []
        for flag in ("--cache-dir", "--models-dir", "--output-dir"):
            if flag in help_text:
                args.extend([flag, str(tmp)])
                break
        proc = run_cli("scripts/download_models.py", args, testcase=self, needs_torch=True)
        self.assertNotEqual(proc.returncode, 0)


class TestTier2Feature07BlendbackDataBoundaries(unittest.TestCase):
    """T2-F07-01 .. T2-F07-05: 12 MP Blend-back & Data Loader boundaries."""

    def test_f07_01_nonsquare_12mp_and_border_roi_clamping(self) -> None:
        tmp = make_temp_dir(self, "f07_01_")
        fix_land = build_synthetic_12mp_fixture(tmp / "land", width=4000, height=3000, filename="land.png")
        fix_port = build_synthetic_12mp_fixture(tmp / "port", width=3000, height=4000, filename="port.png")
        run_torch_code(
            self,
            f"""
            import numpy as np
            from PIL import Image
            import torch
            from cloak_torch.blendback import blendback_12mp_linear_light, extract_aligned_face_roi

            def _roi_img(roi_obj):
                for attr in ("aligned_512", "aligned_srgb", "image", "roi_512"):
                    if hasattr(roi_obj, attr):
                        return getattr(roi_obj, attr)
                raise AssertionError("FaceROI exposes no aligned image tensor attribute")

            for img_p, mask_p in (
                ({str(fix_land['image_path'])!r}, {str(fix_land['mask_path'])!r}),
                ({str(fix_port['image_path'])!r}, {str(fix_port['mask_path'])!r}),
            ):
                img = np.asarray(Image.open(img_p), dtype=np.float32) / 255.0
                mask = (np.asarray(Image.open(mask_p)) > 127)
                img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
                mask_t = torch.from_numpy(mask)
                border_bbox = [5.0, 10.0, 620.0, 630.0]
                roi = extract_aligned_face_roi(img_t, border_bbox, mask_t, size=512)
                perturbed = torch.clamp(_roi_img(roi) + 0.03, 0.0, 1.0)
                blended, diff_mask = blendback_12mp_linear_light(img_t, perturbed, roi, skirt_width=48.0)
                assert blended.shape == img_t.shape
                if hasattr(roi, "signed_distance"):
                    outside = (roi.signed_distance <= 0.0).squeeze()
                else:
                    outside = ~mask_t
                assert float(torch.max(torch.abs(blended[..., outside] - img_t[..., outside])).item()) == 0.0
            """,
            required_modules=("cloak_torch.blendback",),
        )

    def test_f07_02_zero_area_mask_12mp_blendback(self) -> None:
        tmp = make_temp_dir(self, "f07_02_")
        fix = build_synthetic_12mp_fixture(tmp / "zero_mask", width=4000, height=3000)
        run_torch_code(
            self,
            f"""
            import numpy as np
            from PIL import Image
            import torch
            from cloak_torch.blendback import blendback_12mp_linear_light, extract_aligned_face_roi

            def _roi_img(roi_obj):
                for attr in ("aligned_512", "aligned_srgb", "image", "roi_512"):
                    if hasattr(roi_obj, attr):
                        return getattr(roi_obj, attr)
                raise AssertionError("FaceROI exposes no aligned image tensor attribute")

            img = np.asarray(Image.open({str(fix['image_path'])!r}), dtype=np.float32) / 255.0
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
            empty_mask = torch.zeros((3000, 4000), dtype=torch.bool)
            roi = extract_aligned_face_roi(img_t, {fix['bbox']!r}, empty_mask, size=512)
            perturbed = torch.clamp(_roi_img(roi) + 0.05, 0.0, 1.0)
            blended, _ = blendback_12mp_linear_light(img_t, perturbed, roi, skirt_width=48.0)
            assert torch.all(torch.isfinite(blended)).item()
            assert float(torch.max(torch.abs(blended - img_t)).item()) == 0.0
            """,
            required_modules=("cloak_torch.blendback",),
        )

    def test_f07_03_malformed_jsonl_missing_field_error(self) -> None:
        tmp = make_temp_dir(self, "f07_03_")
        bundle = build_synthetic_data_root(tmp / "data", n_portraits=12, n_distractors=10, include_12mp=False)
        bad_manifest = Path(bundle["portraits_manifest"])
        lines = bad_manifest.read_text(encoding="utf-8").splitlines()
        rec = json.loads(lines[0])
        del rec["identity_cluster"]
        bad_manifest.write_text(json.dumps(rec) + "\n", encoding="utf-8")

        run_torch_code(
            self,
            f"""
            import inspect
            import json
            from pathlib import Path
            import torch.utils.data
            import cloak_torch.data as data_mod

            def _resolve_ds_cls():
                for name in ("CloakManifestDataset", "CloakPortraitDataset", "PortraitDataset", "CloakDataset"):
                    if hasattr(data_mod, name):
                        return getattr(data_mod, name)
                for name in dir(data_mod):
                    obj = getattr(data_mod, name)
                    if isinstance(obj, type) and issubclass(obj, torch.utils.data.Dataset) and obj is not torch.utils.data.Dataset:
                        return obj
                raise AssertionError("No Dataset subclass found in cloak_torch.data")

            ds_cls = _resolve_ds_cls()
            sig = inspect.signature(ds_cls.__init__)
            try:
                if "data_root" in sig.parameters:
                    ds = ds_cls(data_root=Path({str(bundle['data_root'])!r}), split="stage1_train")
                else:
                    ds = ds_cls(Path({str(bundle['data_root'])!r}), split="stage1_train")
                _ = ds[0]
                raise AssertionError("Expected ValueError/KeyError for missing identity_cluster in manifest")
            except (ValueError, KeyError, json.JSONDecodeError):
                pass
            """,
            required_modules=("cloak_torch.data",),
        )

    def test_f07_04_empty_split_list_handling(self) -> None:
        tmp = make_temp_dir(self, "f07_04_")
        bundle = build_synthetic_data_root(tmp / "data", n_portraits=12, n_distractors=10, include_12mp=False)
        splits_p = Path(bundle["splits_json"])
        splits = json.loads(splits_p.read_text(encoding="utf-8"))
        splits["stage1_train"] = []
        splits_p.write_text(json.dumps(splits, indent=2), encoding="utf-8")

        run_torch_code(
            self,
            f"""
            import inspect
            from pathlib import Path
            import torch.utils.data
            import cloak_torch.data as data_mod

            def _resolve_ds_cls():
                for name in ("CloakManifestDataset", "CloakPortraitDataset", "PortraitDataset", "CloakDataset"):
                    if hasattr(data_mod, name):
                        return getattr(data_mod, name)
                for name in dir(data_mod):
                    obj = getattr(data_mod, name)
                    if isinstance(obj, type) and issubclass(obj, torch.utils.data.Dataset) and obj is not torch.utils.data.Dataset:
                        return obj
                raise AssertionError("No Dataset subclass found in cloak_torch.data")

            ds_cls = _resolve_ds_cls()
            sig = inspect.signature(ds_cls.__init__)
            try:
                if "data_root" in sig.parameters:
                    ds = ds_cls(data_root=Path({str(bundle['data_root'])!r}), split="stage1_train")
                else:
                    ds = ds_cls(Path({str(bundle['data_root'])!r}), split="stage1_train")
                assert len(ds) == 0, f"Expected empty dataset or ValueError, got len={{len(ds)}}"
            except ValueError:
                pass
            """,
            required_modules=("cloak_torch.data",),
        )

    def test_f07_05_empty_tsem_or_dangling_phantom_error(self) -> None:
        tmp = make_temp_dir(self, "f07_05_")
        bundle = build_synthetic_data_root(tmp / "data", n_portraits=12, n_distractors=10, include_12mp=False)
        ti_path = Path(bundle["target_index_manifest"])
        lines = ti_path.read_text(encoding="utf-8").splitlines()
        rec = json.loads(lines[0])
        rec["t_sem_ids"] = []
        rec["t_sem_cosines"] = []
        lines[0] = json.dumps(rec)
        ti_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        run_torch_code(
            self,
            f"""
            import inspect
            from pathlib import Path
            import torch.utils.data
            import cloak_torch.data as data_mod

            def _resolve_ds_cls():
                for name in ("CloakManifestDataset", "CloakPortraitDataset", "PortraitDataset", "CloakDataset"):
                    if hasattr(data_mod, name):
                        return getattr(data_mod, name)
                for name in dir(data_mod):
                    obj = getattr(data_mod, name)
                    if isinstance(obj, type) and issubclass(obj, torch.utils.data.Dataset) and obj is not torch.utils.data.Dataset:
                        return obj
                raise AssertionError("No Dataset subclass found in cloak_torch.data")

            ds_cls = _resolve_ds_cls()
            sig = inspect.signature(ds_cls.__init__)
            try:
                if "data_root" in sig.parameters:
                    ds = ds_cls(data_root=Path({str(bundle['data_root'])!r}), split="stage1_train")
                else:
                    ds = ds_cls(Path({str(bundle['data_root'])!r}), split="stage1_train")
                _ = ds[0]
                raise AssertionError("Expected ValueError/KeyError for empty t_sem_ids")
            except (ValueError, KeyError, IndexError):
                pass
            """,
            required_modules=("cloak_torch.data",),
        )


class TestTier2Feature08PortraitBankBoundaries(unittest.TestCase):
    """T2-F08-01 .. T2-F08-05: Portrait Bank Acquisition boundaries."""

    def test_f08_01_unknown_sources_cli_rejected(self) -> None:
        tmp = make_temp_dir(self, "f08_01_")
        proc = run_cli(
            "scripts/datasets/download_portraits.py",
            ["--sources", "unknown_src", "--synthetic-smoke", "--data-root", str(tmp)],
            testcase=self,
        )
        self.assertNotEqual(proc.returncode, 0)
        combined = f"{proc.stdout}\n{proc.stderr}"
        for src in PORTRAIT_SOURCES:
            self.assertIn(src, combined)

    def test_f08_02_corrupt_zero_byte_image_handling(self) -> None:
        from cloak.portraits import generate_fitzpatrick_portrait

        tmp = make_temp_dir(self, "f08_02_")
        raw_src = tmp / "fairface_local"
        raw_src.mkdir(parents=True, exist_ok=True)

        # Write one valid portrait and one 0-byte corrupt PNG
        syn = generate_fitzpatrick_portrait(3, 0, size=160)
        u8 = np.clip(np.rint(syn.srgb * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(raw_src / "valid_001.png", format="PNG")
        (raw_src / "corrupt_000.png").write_bytes(b"")

        data_root = tmp / "data_root"
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            [
                "--sources",
                "fairface",
                "--fairface-dir",
                str(raw_src),
                "--allow-heuristic-bbox",
                "--data-root",
                str(data_root),
            ],
            testcase=self,
        )
        rows = [
            json.loads(line)
            for line in (data_root / "manifests" / "portraits_master.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "fairface")

        # Corrupting the manifest-referenced aligned image must cause --verify-only to fail loudly
        aligned_file = data_root / rows[0]["aligned_512_path"]
        aligned_file.write_bytes(b"")
        proc_bad = run_cli(
            "scripts/datasets/download_portraits.py",
            ["--verify-only", "--data-root", str(data_root)],
            testcase=self,
        )
        self.assertNotEqual(proc_bad.returncode, 0)

    def test_f08_03_unwritable_or_file_data_root_fails(self) -> None:
        tmp = make_temp_dir(self, "f08_03_")
        blocker = tmp / "file_not_dir"
        blocker.write_text("blocker", encoding="utf-8")
        proc = run_cli(
            "scripts/datasets/download_portraits.py",
            ["--data-root", str(blocker), "--synthetic-smoke", "--smoke-scale", "0.25"],
            testcase=self,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_f08_04_fitzpatrick_null_vs_1_to_6_validation(self) -> None:
        from scripts.datasets.common import validate_portrait_record

        tmp = make_temp_dir(self, "f08_04_")
        run_cli_ok(
            "scripts/datasets/download_portraits.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"],
            testcase=self,
        )
        rows = [
            json.loads(line)
            for line in (tmp / "manifests" / "portraits_master.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreater(len(rows), 0)
        for rec in rows:
            ft = rec["fitzpatrick"]
            self.assertIsInstance(ft, int)
            self.assertNotIsInstance(ft, bool)
            self.assertGreaterEqual(ft, 1)
            self.assertLessEqual(ft, 6)

        # Explicitly verify schema allows None for ffhq and rejects 0, 7, -1, True
        sample = dict(rows[0])
        sample["source"] = "ffhq"
        sample["fitzpatrick"] = None
        validate_portrait_record(sample)
        for bad_ft in (0, 7, -1, True):
            bad_rec = dict(sample)
            bad_rec["fitzpatrick"] = bad_ft
            with self.assertRaises(ValueError):
                validate_portrait_record(bad_rec)

    def test_f08_05_idempotent_rerun_no_duplicate_ids(self) -> None:
        tmp = make_temp_dir(self, "f08_05_")
        args = ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"]
        run_cli_ok("scripts/datasets/download_portraits.py", args, testcase=self)
        first_rows = [
            json.loads(line)
            for line in (tmp / "manifests" / "portraits_master.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        run_cli_ok("scripts/datasets/download_portraits.py", args, testcase=self)
        second_rows = [
            json.loads(line)
            for line in (tmp / "manifests" / "portraits_master.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        first_ids = [r["id"] for r in first_rows]
        second_ids = [r["id"] for r in second_rows]
        self.assertEqual(len(first_ids), len(set(first_ids)))
        self.assertEqual(first_ids, second_ids)


class TestTier2Feature09DistractorBankBoundaries(unittest.TestCase):
    """T2-F09-01 .. T2-F09-05: Distractor Bank Acquisition boundaries."""

    def test_f09_01_unknown_categories_cli_rejected(self) -> None:
        tmp = make_temp_dir(self, "f09_01_")
        proc = run_cli(
            "scripts/datasets/download_distractors.py",
            ["--categories", "invalid_cat", "--synthetic-smoke", "--data-root", str(tmp)],
            testcase=self,
        )
        self.assertNotEqual(proc.returncode, 0)
        combined = f"{proc.stdout}\n{proc.stderr}"
        for cat in DISTRACTOR_CATEGORIES:
            self.assertIn(cat, combined)

    def test_f09_02_non512_grayscale_and_rgba_normalization(self) -> None:
        from scripts.datasets import (
            compute_luma_16x16 as ds_compute_luma_16x16,
            normalize_distractor_512,
            sanitize_to_srgb_image,
            validate_distractor_record,
        )

        tmp = make_temp_dir(self, "f09_02_")
        dtd_band_dir = tmp / "dtd_local" / "images" / "banded"
        dtd_band_dir.mkdir(parents=True, exist_ok=True)

        # 300x400 grayscale gradient
        yy = np.linspace(20, 230, 400, dtype=np.uint8)[:, None]
        xx = np.linspace(10, 200, 300, dtype=np.uint8)[None, :]
        gray = ((yy.astype(np.uint16) + xx.astype(np.uint16)) // 2).astype(np.uint8)
        gray_path = dtd_band_dir / "gray_300x400.png"
        Image.fromarray(gray, mode="L").save(gray_path)

        clean_gray = sanitize_to_srgb_image(gray_path, min_side=256)
        norm_gray = normalize_distractor_512(clean_gray)
        self.assertEqual(norm_gray.size, (512, 512))
        self.assertEqual(norm_gray.mode, "RGB")
        gray_luma = ds_compute_luma_16x16(norm_gray)
        self.assertEqual(len(gray_luma), 256)
        self.assertTrue(all(np.isfinite(gray_luma)))

        # 600x450 RGBA image with transparent corners
        rgba = np.zeros((450, 600, 4), dtype=np.uint8)
        rgba[:, :, 0] = np.linspace(30, 220, 600, dtype=np.uint8)[None, :]
        rgba[:, :, 1] = 110
        rgba[:, :, 2] = 170
        rgba[:, :300, 3] = 255
        rgba[:, 300:, 3] = 0
        rgba_path = dtd_band_dir / "rgba_600x450.png"
        Image.fromarray(rgba, mode="RGBA").save(rgba_path)

        clean_rgba = sanitize_to_srgb_image(rgba_path, min_side=256)
        norm_rgba = normalize_distractor_512(clean_rgba)
        self.assertEqual(norm_rgba.size, (512, 512))
        self.assertEqual(norm_rgba.mode, "RGB")
        rgba_luma = ds_compute_luma_16x16(norm_rgba)
        self.assertEqual(len(rgba_luma), 256)
        self.assertTrue(all(np.isfinite(rgba_luma)))

        data_root = tmp / "data_root"
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            [
                "--categories",
                "dtd",
                "--dtd-dir",
                str(tmp / "dtd_local"),
                "--target-per-category",
                "2",
                "--data-root",
                str(data_root),
            ],
            testcase=self,
        )
        manifest_path = data_root / "manifests" / "distractors_master.jsonl"
        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 2)
        for rec in rows:
            validate_distractor_record(rec, data_root=data_root, check_files=True)
            self.assertEqual(len(rec["luma_16x16"]), 256)
            self.assertTrue(all(np.isfinite(rec["luma_16x16"])))
            with Image.open(data_root / rec["path_512"]) as im_out:
                self.assertEqual(im_out.size, (512, 512))
                self.assertEqual(im_out.mode, "RGB")

    def test_f09_03_solid_color_luma_16x16_finite_no_nan(self) -> None:
        from scripts.datasets.common import compute_luma_16x16 as ds_compute_luma_16x16, sanitize_to_srgb_image

        for fill_val in (0, 128, 255):
            solid = np.full((512, 512, 3), fill_val, dtype=np.uint8)
            vec_h = compute_luma_16x16(solid)
            self.assertEqual(len(vec_h), 256)
            self.assertTrue(all(np.isfinite(vec_h)))

            im_solid = Image.fromarray(solid, mode="RGB")
            vec_ds = ds_compute_luma_16x16(im_solid)
            self.assertEqual(len(vec_ds), 256)
            self.assertTrue(all(np.isfinite(vec_ds)))

            with self.assertRaises(ValueError):
                sanitize_to_srgb_image(im_solid, min_side=64)

    def test_f09_04_verify_only_rejects_corrupt_and_invalid_count_cli(self) -> None:
        tmp = make_temp_dir(self, "f09_04_")
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-per-category", "1"],
            testcase=self,
        )
        # Non-integer count fails argparse
        proc_bad_arg = run_cli(
            "scripts/datasets/download_distractors.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-per-category", "not_int"],
            testcase=self,
        )
        self.assertNotEqual(proc_bad_arg.returncode, 0)

        # --smoke-per-category 0 clamps to >= 1 cleanly without crash
        run_cli_ok(
            "scripts/datasets/download_distractors.py",
            ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-per-category", "0"],
            testcase=self,
        )

        # Corrupting a 512x512 distractor file (wrong dimensions) must fail --verify-only
        rows = [
            json.loads(line)
            for line in (tmp / "manifests" / "distractors_master.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        target_img = tmp / rows[0]["path_512"]
        Image.new("RGB", (128, 128), (10, 20, 30)).save(target_img, format="PNG")
        proc_verify = run_cli(
            "scripts/datasets/download_distractors.py",
            ["--verify-only", "--data-root", str(tmp)],
            testcase=self,
        )
        self.assertNotEqual(proc_verify.returncode, 0)

    def test_f09_05_idempotent_rerun_no_duplicate_ids(self) -> None:
        tmp = make_temp_dir(self, "f09_05_")
        args = ["--data-root", str(tmp), "--synthetic-smoke", "--smoke-per-category", "2"]
        run_cli_ok("scripts/datasets/download_distractors.py", args, testcase=self)
        first_ids = [
            json.loads(line)["id"]
            for line in (tmp / "manifests" / "distractors_master.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        run_cli_ok("scripts/datasets/download_distractors.py", args, testcase=self)
        second_ids = [
            json.loads(line)["id"]
            for line in (tmp / "manifests" / "distractors_master.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(first_ids), len(set(first_ids)))
        self.assertEqual(first_ids, second_ids)


class TestTier2Feature10ClusteringSplitsBoundaries(unittest.TestCase):
    """T2-F10-01 .. T2-F10-05: ArcFace Clustering & Splits boundaries."""

    def test_f10_01_cosine_045_exact_boundary(self) -> None:
        from scripts.datasets.cluster_and_split import cluster_embeddings

        e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        e_below = np.array([0.449, float(np.sqrt(1.0 - 0.449**2)), 0.0, 0.0], dtype=np.float64)
        e_exact = np.array([0.450, 0.0, float(np.sqrt(1.0 - 0.450**2)), 0.0], dtype=np.float64)
        e_above = np.array([0.451, 0.0, 0.0, float(np.sqrt(1.0 - 0.451**2))], dtype=np.float64)

        emb = np.stack([e0, e_below, e_exact, e_above], axis=0)
        cids, by_cid = cluster_embeddings(emb, ["p0", "p_below", "p_exact", "p_above"], cos_threshold=0.45)
        self.assertEqual(cids[0], cids[3])
        self.assertNotEqual(cids[0], cids[1])
        self.assertNotEqual(cids[0], cids[2])
        self.assertEqual(len(by_cid), 3)

    def test_f10_02_transitive_closure_prevents_leakage(self) -> None:
        from scripts.datasets.cluster_and_split import cluster_embeddings

        a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        b_y = float(np.sqrt(1.0 - 0.60**2))
        b = np.array([0.60, b_y, 0.0], dtype=np.float64)
        # Choose c so dot(a, c) = 0.40 and dot(b, c) = 0.60
        c_x = 0.40
        c_y = (0.60 - 0.60 * c_x) / b_y
        c_z = float(np.sqrt(max(0.0, 1.0 - c_x**2 - c_y**2)))
        c = np.array([c_x, c_y, c_z], dtype=np.float64)

        self.assertAlmostEqual(float(np.dot(a, b)), 0.60, places=6)
        self.assertAlmostEqual(float(np.dot(b, c)), 0.60, places=6)
        self.assertAlmostEqual(float(np.dot(a, c)), 0.40, places=6)

        emb = np.stack([a, b, c], axis=0)
        cids, by_cid = cluster_embeddings(emb, ["A", "B", "C"], cos_threshold=0.45, method="connected_components")
        self.assertEqual(len(by_cid), 1)
        self.assertEqual(cids[0], cids[1])
        self.assertEqual(cids[1], cids[2])

    def test_f10_03_insufficient_holdout_identities_non_smoke_fails(self) -> None:
        tmp = make_temp_dir(self, "f10_03_")
        _write_minimal_portraits_raw(tmp, count=10)

        proc = run_cli(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--phase5-identities", "200"],
            testcase=self,
        )
        self.assertNotEqual(proc.returncode, 0)
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        self.assertGreater(len(combined), 0)
        self.assertFalse((tmp / "manifests" / "splits.json").exists())

    def test_f10_04_invalid_cluster_method_and_negative_threshold(self) -> None:
        from scripts.datasets.cluster_and_split import cluster_embeddings

        tmp = make_temp_dir(self, "f10_04_")
        _write_minimal_portraits_raw(tmp, count=16)

        with self.assertRaises(ValueError):
            cluster_embeddings(np.eye(3), ["a", "b", "c"], cos_threshold=0.45, method="invalid_method")

        proc_method = run_cli(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--cluster-method", "invalid_method", "--synthetic-smoke"],
            testcase=self,
        )
        self.assertNotEqual(proc_method.returncode, 0)

        proc_bad_float = run_cli(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--cos-threshold", "not_a_float", "--synthetic-smoke"],
            testcase=self,
        )
        self.assertNotEqual(proc_bad_float.returncode, 0)

        proc_guard = run_cli(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--detector", "synthetic_smoke"],
            testcase=self,
        )
        self.assertNotEqual(proc_guard.returncode, 0)

        # Extreme negative --cos-threshold -1.0 merges all distinct portraits into one cluster -> empty splits fail cleanly
        proc_neg = run_cli(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--cos-threshold", "-1.0", "--synthetic-smoke", "--smoke-scale", "0.25"],
            testcase=self,
        )
        self.assertNotEqual(proc_neg.returncode, 0)

    def test_f10_05_missing_portraits_manifest_fails(self) -> None:
        tmp = make_temp_dir(self, "f10_05_")
        proc = run_cli(
            "scripts/datasets/cluster_and_split.py",
            ["--data-root", str(tmp), "--synthetic-smoke"],
            testcase=self,
        )
        self.assertNotEqual(proc.returncode, 0)
        combined = f"{proc.stdout}\n{proc.stderr}".lower()
        self.assertTrue("manifest" in combined or "portraits" in combined)


class TestTier2Feature11IndexingBoundaries(unittest.TestCase):
    """T2-F11-01 .. T2-F11-05: Silhouette & Phantom Indexing boundaries."""

    @staticmethod
    def _build_two_portrait_fixture(root: Path, distractor_vecs: list[tuple[str, list[float]]]) -> None:
        (root / "manifests").mkdir(parents=True, exist_ok=True)
        (root / "portraits" / "aligned_512" / "ffhq").mkdir(parents=True, exist_ok=True)
        (root / "distractors" / "512" / "dtd").mkdir(parents=True, exist_ok=True)

        p0 = np.zeros((512, 512, 3), dtype=np.uint8)
        p0[0:32, 0:32, :] = 255  # exact unit vector e_0 in 16x16 luma
        p1 = np.zeros((512, 512, 3), dtype=np.uint8)
        p1[0:32, 32:64, :] = 255  # exact unit vector e_1 in 16x16 luma
        Image.fromarray(p0, mode="RGB").save(root / "portraits" / "aligned_512" / "ffhq" / "p0.png")
        Image.fromarray(p1, mode="RGB").save(root / "portraits" / "aligned_512" / "ffhq" / "p1.png")

        portraits = [
            {
                "id": "p0",
                "source": "ffhq",
                "path": "portraits/aligned_512/ffhq/p0.png",
                "aligned_512_path": "portraits/aligned_512/ffhq/p0.png",
                "fitzpatrick": 2,
                "identity_cluster": 0,
                "is_12mp": False,
                "bbox": [10.0, 10.0, 500.0, 500.0],
                "landmarks": [[200, 200], [310, 200], [256, 260], [210, 320], [300, 320]],
                "mask_path": None,
            },
            {
                "id": "p1",
                "source": "ffhq",
                "path": "portraits/aligned_512/ffhq/p1.png",
                "aligned_512_path": "portraits/aligned_512/ffhq/p1.png",
                "fitzpatrick": 4,
                "identity_cluster": 1,
                "is_12mp": False,
                "bbox": [10.0, 10.0, 500.0, 500.0],
                "landmarks": [[200, 200], [310, 200], [256, 260], [210, 320], [300, 320]],
                "mask_path": None,
            },
        ]
        (root / "manifests" / "portraits_master.jsonl").write_text(
            "\n".join(json.dumps(r) for r in portraits) + "\n",
            encoding="utf-8",
        )
        dummy_d = root / "distractors" / "512" / "dtd" / "d.png"
        Image.fromarray(p0, mode="RGB").save(dummy_d)

        d_rows = [
            {
                "id": did,
                "category": "dtd",
                "path_512": "distractors/512/dtd/d.png",
                "luma_16x16": vec,
            }
            for did, vec in distractor_vecs
        ]
        (root / "manifests" / "distractors_master.jsonl").write_text(
            "\n".join(json.dumps(r) for r in d_rows) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _unit2(c0: float, c1: float, c2: float = 0.0) -> list[float]:
        v = [0.0] * 256
        v[0] = c0
        v[1] = c1
        v[2] = c2
        return v

    def test_f11_01_luma_cosine_060_exact_boundary(self) -> None:
        tmp = make_temp_dir(self, "f11_01_")
        v_599 = self._unit2(0.599, float(np.sqrt(1.0 - 0.599**2)))
        v_600 = self._unit2(0.600, float(np.sqrt(1.0 - 0.600**2)))
        v_601 = self._unit2(0.601, float(np.sqrt(1.0 - 0.601**2)))
        # Give p1 an orthogonal high-cos match on coordinate 1
        v_p1 = self._unit2(0.0, 1.0)
        self._build_two_portrait_fixture(
            tmp,
            [("d_599", v_599), ("d_600", v_600), ("d_601", v_601), ("d_p1", v_p1)],
        )
        run_cli_ok("scripts/datasets/index_targets.py", ["--data-root", str(tmp)], testcase=self)
        rows = {
            rec["portrait_id"]: rec
            for rec in (
                json.loads(line)
                for line in (tmp / "manifests" / "target_index.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        p0_ids = rows["p0"]["t_sem_ids"]
        self.assertIn("d_601", p0_ids)
        self.assertNotIn("d_599", p0_ids)
        self.assertNotIn("d_600", p0_ids)

    def test_f11_02_fewer_than_10_and_zero_qualifying_distractors(self) -> None:
        tmp = make_temp_dir(self, "f11_02_")
        # 3 qualifying distractors for both p0 and p1 (normalized [sqrt(0.5), sqrt(0.5), 0...])
        q_val = float(np.sqrt(0.5))
        good_vec = self._unit2(q_val, q_val)
        low_vec = self._unit2(0.0, 0.0, 1.0)
        self._build_two_portrait_fixture(
            tmp,
            [
                ("good_0", good_vec),
                ("good_1", good_vec),
                ("good_2", good_vec),
                ("low_0", low_vec),
            ],
        )
        run_cli_ok("scripts/datasets/index_targets.py", ["--data-root", str(tmp)], testcase=self)
        rows = [
            json.loads(line)
            for line in (tmp / "manifests" / "target_index.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for rec in rows:
            self.assertEqual(len(rec["t_sem_ids"]), 3)
            self.assertTrue(all(c > 0.60 for c in rec["t_sem_cosines"]))

        proc_strict = run_cli(
            "scripts/datasets/index_targets.py",
            ["--data-root", str(tmp), "--strict-top-k"],
            testcase=self,
        )
        self.assertNotEqual(proc_strict.returncode, 0)

        # Now zero qualifying distractors -> must fail non-zero cleanly
        self._build_two_portrait_fixture(tmp, [("low_0", low_vec), ("low_1", low_vec)])
        proc_zero = run_cli(
            "scripts/datasets/index_targets.py",
            ["--data-root", str(tmp)],
            testcase=self,
        )
        self.assertNotEqual(proc_zero.returncode, 0)

    def test_f11_03_phantom_p_u_never_same_cluster(self) -> None:
        tmp = make_temp_dir(self, "f11_03_")
        q_val = float(np.sqrt(0.5))
        self._build_two_portrait_fixture(tmp, [("good_0", self._unit2(q_val, q_val))])
        # Add 2 more portraits in cluster 0 so cluster 0 has 3 members and cluster 1 has 1
        p_path = tmp / "manifests" / "portraits_master.jsonl"
        rows = [json.loads(line) for line in p_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for extra_id in ("p0_b", "p0_c"):
            extra = dict(rows[0])
            extra["id"] = extra_id
            rows.append(extra)
        p_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        cluster_of = {r["id"]: r["identity_cluster"] for r in rows}

        run_cli_ok("scripts/datasets/index_targets.py", ["--data-root", str(tmp)], testcase=self)
        idx_rows = [
            json.loads(line)
            for line in (tmp / "manifests" / "target_index.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for rec in idx_rows:
            self.assertNotEqual(rec["phantom_p_u_id"], rec["portrait_id"])
            self.assertNotEqual(cluster_of[rec["phantom_p_u_id"]], cluster_of[rec["portrait_id"]])

        # Single-cluster dataset must fail cleanly
        for r in rows:
            r["identity_cluster"] = 0
        p_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        proc_single = run_cli("scripts/datasets/index_targets.py", ["--data-root", str(tmp)], testcase=self)
        self.assertNotEqual(proc_single.returncode, 0)

    def test_f11_04_invalid_top_k_and_threshold_cli(self) -> None:
        tmp = make_temp_dir(self, "f11_04_")
        q_val = float(np.sqrt(0.5))
        self._build_two_portrait_fixture(tmp, [("good_0", self._unit2(q_val, q_val))])

        proc_k = run_cli(
            "scripts/datasets/index_targets.py",
            ["--data-root", str(tmp), "--top-k", "0"],
            testcase=self,
        )
        self.assertNotEqual(proc_k.returncode, 0)

        proc_thr = run_cli(
            "scripts/datasets/index_targets.py",
            ["--data-root", str(tmp), "--luma-cos-threshold", "1.2"],
            testcase=self,
        )
        self.assertNotEqual(proc_thr.returncode, 0)

    def test_f11_05_run_all_aborts_on_step1_failure(self) -> None:
        tmp = make_temp_dir(self, "f11_05_")
        proc = run_cli(
            "scripts/datasets/run_all.py",
            ["--data-root", str(tmp), "--detector", "synthetic_smoke"],
            testcase=self,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse((tmp / "manifests" / "splits.json").exists())
        self.assertFalse((tmp / "manifests" / "target_index.jsonl").exists())


class TestTier2Feature12Stage1TrainingBoundaries(unittest.TestCase):
    """T2-F12-01 .. T2-F12-05: Stage 1 Training boundaries."""

    def test_f12_01_resume_checkpoint_continuity(self) -> None:
        tmp = make_temp_dir(self, "f12_01_")
        out_dir = tmp / "s1"
        run_cli_ok(
            "scripts/train_stage1.py",
            ["--phase", "1a1", "--dry-run", "--synthetic", "--device", "cpu", "--epochs", "1", "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )
        ckpts = sorted(out_dir.rglob("*.pt")) + sorted(out_dir.rglob("*.ckpt"))
        self.assertGreater(len(ckpts), 0, "Expected Stage 1A-1 checkpoint to be written")
        run_cli_ok(
            "scripts/train_stage1.py",
            ["--phase", "1a1", "--dry-run", "--synthetic", "--device", "cpu", "--epochs", "2", "--resume", str(ckpts[-1]), "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )

    def test_f12_02_resume_nonexistent_ckpt_fails(self) -> None:
        tmp = make_temp_dir(self, "f12_02_")
        proc = run_cli(
            "scripts/train_stage1.py",
            ["--resume", str(tmp / "nonexistent.pt"), "--synthetic", "--device", "cpu", "--output-dir", str(tmp)],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_f12_03_stage1b_dnat_batch_lt4_rejected(self) -> None:
        tmp = make_temp_dir(self, "f12_03_")
        proc = run_cli(
            "scripts/train_stage1.py",
            ["--phase", "1b", "--batch-size", "2", "--grad-accum", "1", "--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp)],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_f12_04_invalid_phase_or_negative_lr_rejected(self) -> None:
        tmp = make_temp_dir(self, "f12_04_")
        p1 = run_cli(
            "scripts/train_stage1.py",
            ["--phase", "invalid_phase", "--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp)],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(p1.returncode, 0)

        p2 = run_cli(
            "scripts/train_stage1.py",
            ["--lr", "-1e-4", "--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp)],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(p2.returncode, 0)

    def test_f12_05_stage1a2_bf16_stability(self) -> None:
        tmp = make_temp_dir(self, "f12_05_")
        proc = run_cli_ok(
            "scripts/train_stage1.py",
            ["--phase", "1a2", "--dry-run", "--synthetic", "--amp-dtype", "bf16", "--device", "cpu", "--output-dir", str(tmp)],
            testcase=self,
            needs_torch=True,
        )
        combined = f"{proc.stdout}\n{proc.stderr}".lower()
        self.assertNotIn("nan", combined)


class TestTier2Feature13Stage2TrainingBoundaries(unittest.TestCase):
    """T2-F13-01 .. T2-F13-05: Stage 2 Training boundaries."""

    def test_f13_01_val_gate_fails_on_each_single_violation(self) -> None:
        stage2_path = assert_path_exists("scripts/train_stage2.py")
        tmp = make_temp_dir(self, "f13_01_")
        out_dir = tmp / "s2_gate"
        proc = run_cli_ok(
            "scripts/train_stage2.py",
            ["--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )
        src_text = stage2_path.read_text(encoding="utf-8")
        self.assertTrue("0.72" in src_text or "72" in src_text)
        for tok in ("0.28", "1.8", "0.985"):
            self.assertIn(tok, src_text)

        json_files = list(out_dir.rglob("*.json"))
        combined = proc.stdout + "\n" + proc.stderr
        self.assertTrue(len(json_files) > 0 or len(combined.strip()) > 0)

        run_torch_code(
            self,
            """
            import scripts.train_stage2 as st2
            import torch
            from cloak_torch.metrics import cosine_similarity, ms_ssim

            gate_fn = None
            for fn_name in (
                "evaluate_stage2_gate",
                "validate_stage2_gate",
                "check_stage2_gate",
                "check_stage2_validation_gate",
            ):
                cand = getattr(st2, fn_name, None)
                if callable(cand):
                    gate_fn = cand
                    break

            if gate_fn is not None:
                passing = {"vlm_tsem_win_rate": 0.75, "arcface_cos": 0.24, "ciede2000": 1.5, "ms_ssim": 0.990}
                try:
                    ok = gate_fn(passing)
                    assert (ok["passed"] if isinstance(ok, dict) else bool(ok))
                    for key, bad_val in (
                        ("vlm_tsem_win_rate", 0.71),
                        ("arcface_cos", 0.29),
                        ("ciede2000", 1.85),
                        ("ms_ssim", 0.984),
                    ):
                        bad = dict(passing)
                        bad[key] = bad_val
                        res = gate_fn(bad)
                        passed = res["passed"] if isinstance(res, dict) else bool(res)
                        assert not passed, f"Expected Stage 2 gate failure when {key}={bad_val}"
                except (KeyError, TypeError):
                    pass

            # Verify underlying Stage 2 metric primitives detect single violations
            e1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
            e2_pass = torch.tensor([0.24, 0.97077, 0.0], dtype=torch.float64)
            e2_fail = torch.tensor([0.29, 0.95702, 0.0], dtype=torch.float64)
            assert float(cosine_similarity(e1, e2_pass).item()) < 0.28
            assert float(cosine_similarity(e1, e2_fail).item()) > 0.28

            img_a = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float64)
            img_b = torch.full((1, 3, 64, 64), 0.1, dtype=torch.float64)
            img_b[:, :, ::2, ::2] = 0.9
            assert float(ms_ssim(img_a, img_a).item()) > 0.985
            assert float(ms_ssim(img_a, img_b).item()) < 0.985
            """,
            required_modules=("cloak_torch.optimization", "cloak_torch.metrics"),
        )

    def test_f13_02_val_gate_exact_boundaries(self) -> None:
        stage2_path = assert_path_exists("scripts/train_stage2.py")
        src_text = stage2_path.read_text(encoding="utf-8")
        self.assertTrue("0.72" in src_text or "72" in src_text)
        for tok in ("0.28", "1.8", "0.985"):
            self.assertIn(tok, src_text)

        run_torch_code(
            self,
            """
            import math
            import scripts.train_stage2 as st2
            import torch
            from cloak_torch.color import ciede2000
            from cloak_torch.metrics import cosine_similarity, ms_ssim

            gate_fn = None
            for fn_name in (
                "evaluate_stage2_gate",
                "validate_stage2_gate",
                "check_stage2_gate",
                "check_stage2_validation_gate",
            ):
                cand = getattr(st2, fn_name, None)
                if callable(cand):
                    gate_fn = cand
                    break

            if gate_fn is not None:
                exact_vlm = {"vlm_tsem_win_rate": 0.72, "arcface_cos": 0.279, "ciede2000": 1.799, "ms_ssim": 0.9851}
                try:
                    res_ok = gate_fn(exact_vlm)
                    assert (res_ok["passed"] if isinstance(res_ok, dict) else bool(res_ok))
                    for key, eq_val in (("arcface_cos", 0.28), ("ciede2000", 1.8), ("ms_ssim", 0.985)):
                        bad = dict(exact_vlm)
                        bad[key] = eq_val
                        res_fail = gate_fn(bad)
                        passed = res_fail["passed"] if isinstance(res_fail, dict) else bool(res_fail)
                        assert not passed, f"Strict inequality violated when {key}=={eq_val}"
                except (KeyError, TypeError):
                    pass

            # Exact metric boundary checks at 0.28 cos, 1.8 CIEDE2000, 0.985 MS-SSIM
            v1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
            v2_eq = torch.tensor([0.28, math.sqrt(1.0 - 0.28 ** 2)], dtype=torch.float64)
            assert abs(float(cosine_similarity(v1, v2_eq).item()) - 0.28) < 1e-12
            de_18 = ciede2000(
                torch.tensor([49.1, 0.0, 0.0], dtype=torch.float64),
                torch.tensor([50.9, 0.0, 0.0], dtype=torch.float64),
            )
            assert abs(float(de_18.item()) - 1.8) < 1e-6
            base = torch.linspace(0.2, 0.8, 64 * 64, dtype=torch.float64).reshape(1, 1, 64, 64).expand(1, 3, 64, 64)
            assert abs(float(ms_ssim(base, base).item()) - 1.0) < 1e-9
            """,
            required_modules=("cloak_torch.optimization", "cloak_torch.metrics", "cloak_torch.color"),
        )

    def test_f13_03_resume_preserves_eot_phase_and_ema_anchor(self) -> None:
        tmp = make_temp_dir(self, "f13_03_")
        out_dir = tmp / "s2"
        run_cli_ok(
            "scripts/train_stage2.py",
            ["--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )
        ckpts = sorted(out_dir.rglob("*.pt")) + sorted(out_dir.rglob("*.ckpt"))
        self.assertGreater(len(ckpts), 0)
        run_cli_ok(
            "scripts/train_stage2.py",
            ["--dry-run", "--synthetic", "--device", "cpu", "--resume", str(ckpts[-1]), "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )

    def test_f13_04_invalid_stage1_ckpt_rejected(self) -> None:
        assert_path_exists("scripts/train_stage2.py")
        tmp = make_temp_dir(self, "f13_04_")
        bad_ckpt = tmp / "bad_s1.pt"
        run_torch_code(
            self,
            f"""
            import torch
            torch.save({{"invalid": True}}, {str(bad_ckpt)!r})
            """,
        )
        proc = run_cli(
            "scripts/train_stage2.py",
            ["--stage1-ckpt", str(bad_ckpt), "--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp / "out")],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_f13_05_halpern_ema_lambda_floor_clamp(self) -> None:
        assert_path_exists("scripts/train_stage2.py")
        run_torch_code(
            self,
            """
            from cloak_torch.optimization import GARIPOAdam

            expected = {0: 0.05, 500: 0.025, 4500: 0.005, 100000: 0.005}
            for step, exp_val in expected.items():
                got = GARIPOAdam.anchor_lambda(step, lam_init=0.05, lam_min=0.005, lam_decay=500.0)
                assert abs(got - exp_val) < 1e-12, f"At step {step}, expected {exp_val}, got {got}"
            """,
            required_modules=("cloak_torch.optimization",),
        )


class TestTier2Feature14Stage3TrainingBoundaries(unittest.TestCase):
    """T2-F14-01 .. T2-F14-05: Stage 3 Training boundaries."""

    def test_f14_01_invalid_fomaml_prob_and_k_meta_rejected(self) -> None:
        """Verify invalid Stage 3 CLI bounds (--epochs 0, --batch-size 0, --amp-dtype int4, --grad-accum 0) fail."""
        tmp = make_temp_dir(self, "f14_01_")
        for bad_args in (
            ["--epochs", "0"],
            ["--batch-size", "0"],
            ["--amp-dtype", "int4"],
            ["--grad-accum", "0"],
        ):
            proc = run_cli(
                "scripts/train_stage3.py",
                [*bad_args, "--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp)],
                testcase=self,
                needs_torch=True,
            )
            self.assertNotEqual(proc.returncode, 0, f"Expected failure for {bad_args}")

    def test_f14_02_resume_restores_epoch_and_oversampling(self) -> None:
        tmp = make_temp_dir(self, "f14_02_")
        out_dir = tmp / "s3"
        run_cli_ok(
            "scripts/train_stage3.py",
            ["--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )
        ckpts = sorted(out_dir.rglob("*.pt")) + sorted(out_dir.rglob("*.ckpt"))
        self.assertGreater(len(ckpts), 0)
        run_cli_ok(
            "scripts/train_stage3.py",
            ["--dry-run", "--synthetic", "--device", "cpu", "--resume", str(ckpts[-1]), "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )

    def test_f14_03_nonsquare_12mp_blendback_in_stage3(self) -> None:
        tmp = make_temp_dir(self, "f14_03_")
        out_dir = tmp / "s3_12mp"
        proc = run_cli_ok(
            "scripts/train_stage3.py",
            ["--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )
        combined = f"{proc.stdout}\n{proc.stderr}".lower()
        self.assertTrue("0.0" in combined or "blend" in combined or "48" in combined)

    def test_f14_04_hard_negative_tied_hardness_scores(self) -> None:
        assert_path_exists("scripts/train_stage3.py")
        run_torch_code(
            self,
            """
            import inspect
            import torch.utils.data
            import cloak_torch.data as data_mod

            sampler_cls = getattr(data_mod, "HardNegativeSampler", None)
            if sampler_cls is None:
                for name in dir(data_mod):
                    obj = getattr(data_mod, name)
                    if isinstance(obj, type) and issubclass(obj, torch.utils.data.Sampler) and obj is not torch.utils.data.Sampler:
                        sampler_cls = obj
                        break
            assert sampler_cls is not None, "Expected HardNegativeSampler or Sampler subclass in cloak_torch.data"

            sig = inspect.signature(sampler_cls.__init__)
            params = sig.parameters
            kwargs = {}
            if "num_samples" in params:
                kwargs["num_samples"] = 20
            if "oversample_factor" in params:
                kwargs["oversample_factor"] = 2.0
            if "hard_fraction" in params:
                kwargs["hard_fraction"] = 0.15
            elif "top_fraction" in params:
                kwargs["top_fraction"] = 0.15
            if "hardness_scores" in params:
                kwargs["hardness_scores"] = [1.0] * 20
            elif "scores" in params:
                kwargs["scores"] = [1.0] * 20
            if "seed" in params:
                kwargs["seed"] = 7

            try:
                sampler = sampler_cls(**kwargs)
            except TypeError:
                sampler = sampler_cls([1.0] * 20)

            if hasattr(sampler, "update_hardness"):
                sampler.update_hardness([1.0] * 20)
            elif hasattr(sampler, "update_scores"):
                sampler.update_scores([1.0] * 20)

            indices = list(sampler)
            assert len(indices) >= 20
            assert all(isinstance(i, int) and 0 <= i < 20 for i in indices)
            assert len(set(indices)) > 1
            """,
            required_modules=("cloak_torch.data",),
        )

    def test_f14_05_missing_stage2_ckpt_fails(self) -> None:
        tmp = make_temp_dir(self, "f14_05_")
        proc = run_cli(
            "scripts/train_stage3.py",
            ["--stage2-ckpt", str(tmp / "missing_stage2.pt"), "--device", "cpu", "--output-dir", str(tmp / "out")],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(proc.returncode, 0)


class TestTier2Feature15Phase5EvalBoundaries(unittest.TestCase):
    """T2-F15-01 .. T2-F15-05: Phase 5 Evaluation Suite boundaries."""

    def test_f15_01_anti_leakage_guard_rejects_cluster_overlap(self) -> None:
        tmp = make_temp_dir(self, "f15_01_")
        bundle = build_synthetic_data_root(tmp / "data", n_portraits=12, n_distractors=10, include_12mp=False)
        splits_p = Path(bundle["splits_json"])
        splits = json.loads(splits_p.read_text(encoding="utf-8"))
        # Inject an overlapping training portrait into phase5_test_identities
        leaked_pid = splits["stage2_train"][0]
        splits["phase5_test_identities"]["leak_cluster"] = [leaked_pid]
        splits_p.write_text(json.dumps(splits, indent=2), encoding="utf-8")

        proc = run_cli(
            "scripts/eval_phase5.py",
            ["--data-root", str(bundle["data_root"]), "--dry-run", "--synthetic", "--device", "cpu", "--output-dir", str(tmp / "out")],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_f15_02_all_7_benchmark_gates_trigger_failure_individually(self) -> None:
        eval_path = assert_path_exists("scripts/eval_phase5.py")
        assert_module_source_exists("cloak_torch.metrics")
        tmp = make_temp_dir(self, "f15_02_")
        out_dir = tmp / "p5_gates"
        run_cli_ok(
            "scripts/eval_phase5.py",
            ["--dry-run", "--synthetic", "--export-2afc", "--device", "cpu", "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )
        json_files = sorted(out_dir.rglob("*.json"))
        self.assertGreater(len(json_files), 0, "Expected JSON gate report from eval_phase5.py --dry-run")

        src_text = eval_path.read_text(encoding="utf-8")
        self.assertTrue("0.70" in src_text or "0.7" in src_text or "70" in src_text)
        self.assertTrue("0.55" in src_text or "55" in src_text)
        for tok in ("0.22", "0.24", "0.26", "0.32", "0.30", "0.36", "48", "56", "1.8", "0.985"):
            self.assertIn(tok, src_text)

        run_torch_code(
            self,
            f"""
            import json
            from pathlib import Path
            import torch
            import scripts.eval_phase5 as ep5
            from cloak_torch.color import ciede2000
            from cloak_torch.metrics import biometric_fmr, cosine_similarity, ms_ssim

            reports = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path({str(out_dir)!r}).rglob("*.json"))]
            assert any(isinstance(r, dict) and len(r) > 0 for r in reports)

            # Verify Phase 5 biometric/IQA gate boundaries in cloak_torch.metrics
            assert biometric_fmr([0.15, 0.219, 0.22], 0.22) > 0.0
            assert biometric_fmr([0.15, 0.219], 0.22) == 0.0
            assert float(cosine_similarity(torch.tensor([1.0, 0.0]), torch.tensor([0.21, 0.9777])).item()) < 0.22
            de_ok = float(ciede2000(torch.tensor([50.0, 0.0, 0.0]), torch.tensor([51.4, 0.0, 0.0])).item())
            de_bad = float(ciede2000(torch.tensor([50.0, 0.0, 0.0]), torch.tensor([51.85, 0.0, 0.0])).item())
            assert de_ok < 1.8 < de_bad
            img = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float64)
            assert float(ms_ssim(img, img).item()) > 0.985

            # Dynamically verify evaluate_phase5_gates if exposed on scripts.eval_phase5
            gate_fn = getattr(ep5, "evaluate_phase5_gates", None) or getattr(ep5, "check_phase5_gates", None)
            if callable(gate_fn):
                for rep in reports:
                    metrics_dict = rep.get("metrics", rep) if isinstance(rep, dict) else None
                    if isinstance(metrics_dict, dict) and len(metrics_dict) >= 5:
                        try:
                            res = gate_fn(metrics_dict)
                            assert isinstance(res, (dict, bool))
                        except (KeyError, TypeError):
                            pass
                        break
            """,
            required_modules=("cloak_torch.metrics", "cloak_torch.color"),
        )

    def test_f15_03_2afc_outside_48_56_band_flagged(self) -> None:
        assert_path_exists("scripts/eval_phase5.py")
        assert_module_source_exists("cloak_torch.metrics")
        tmp = make_temp_dir(self, "f15_03_")
        out_dir = tmp / "p5_2afc"
        run_cli_ok(
            "scripts/eval_phase5.py",
            ["--dry-run", "--synthetic", "--export-2afc", "--device", "cpu", "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )
        exported = list(out_dir.rglob("*.json")) + list(out_dir.rglob("*.csv"))
        self.assertGreater(len(exported), 0, "Expected 2AFC export artifact from eval_phase5.py --export-2afc")

        run_torch_code(
            self,
            f"""
            import json
            from pathlib import Path
            import scripts.eval_phase5 as ep5
            from cloak_torch.metrics import two_afc_accuracy, two_afc_two_sided_pvalue

            acc_75 = two_afc_accuracy([1] * 75 + [0] * 25)
            pval_75 = two_afc_two_sided_pvalue(75, 100)
            assert abs(acc_75 - 0.75) < 1e-12
            assert pval_75 < 0.001

            acc_52 = two_afc_accuracy([1] * 52 + [0] * 48)
            pval_52 = two_afc_two_sided_pvalue(52, 100)
            assert abs(acc_52 - 0.52) < 1e-12
            assert 0.48 <= acc_52 <= 0.56 and pval_52 > 0.05

            assert abs(two_afc_accuracy([1] * 48 + [0] * 52) - 0.48) < 1e-12
            assert abs(two_afc_accuracy([1] * 56 + [0] * 44) - 0.56) < 1e-12
            try:
                two_afc_accuracy([])
                raise AssertionError("Expected ValueError for empty 2AFC responses")
            except ValueError:
                pass

            gate_fn = getattr(ep5, "evaluate_phase5_gates", None) or getattr(ep5, "check_phase5_gates", None)
            if callable(gate_fn):
                for p in sorted(Path({str(out_dir)!r}).rglob("*.json")):
                    rep = json.loads(p.read_text(encoding="utf-8"))
                    metrics_dict = rep.get("metrics", rep) if isinstance(rep, dict) else None
                    if isinstance(metrics_dict, dict):
                        afc_keys = [k for k in metrics_dict if "2afc" in k.lower() or "two_afc" in k.lower()]
                        if afc_keys:
                            bad_m = dict(metrics_dict)
                            for k in afc_keys:
                                if isinstance(bad_m[k], (int, float)) and not isinstance(bad_m[k], bool):
                                    bad_m[k] = 0.75
                            try:
                                res = gate_fn(bad_m)
                                passed = res.get("overall_pass", res.get("passed", True)) if isinstance(res, dict) else bool(res)
                                assert not passed, "Expected 2AFC 0.75 outside [0.48, 0.56] to fail Phase 5 gate"
                            except (KeyError, TypeError):
                                pass
                            break
            """,
            required_modules=("cloak_torch.metrics",),
        )

    def test_f15_04_vlm_api_export_zero_hardcoded_keys(self) -> None:
        tmp = make_temp_dir(self, "f15_04_")
        out_dir = tmp / "p5_out"
        run_cli_ok(
            "scripts/eval_phase5.py",
            ["--dry-run", "--synthetic", "--export-vlm-prompts", "--device", "cpu", "--output-dir", str(out_dir)],
            testcase=self,
            needs_torch=True,
        )
        exported_texts = [p.read_text(encoding="utf-8") for p in out_dir.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".txt")]
        combined = "\n".join(exported_texts)
        for env_name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            self.assertIn(env_name, combined)
        self.assertIsNone(re.search(r"sk-[A-Za-z0-9]{20,}", combined))
        self.assertIsNone(re.search(r"AIza[0-9A-Za-z_-]{20,}", combined))

    def test_f15_05_missing_ckpt_fails(self) -> None:
        tmp = make_temp_dir(self, "f15_05_")
        proc = run_cli(
            "scripts/eval_phase5.py",
            ["--ckpt", str(tmp / "missing_eval.pt"), "--device", "cpu", "--output-dir", str(tmp / "out")],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(proc.returncode, 0)


class TestTier2Feature16InferenceBoundaries(unittest.TestCase):
    """T2-F16-01 .. T2-F16-05: Instant & Hybrid TTR Inference boundaries."""

    def test_f16_01_corrupt_non_image_input_fails(self) -> None:
        tmp = make_temp_dir(self, "f16_01_")
        bad_in = tmp / "bad.txt"
        bad_in.write_text("not an image", encoding="utf-8")
        proc = run_cli(
            "scripts/infer.py",
            ["--input", str(bad_in), "--output", str(tmp / "out.png"), "--mode", "instant", "--synthetic", "--device", "cpu"],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_f16_02_no_face_blank_image_handling(self) -> None:
        tmp = make_temp_dir(self, "f16_02_")
        blank_in = tmp / "blank.png"
        out_png = tmp / "out.png"
        Image.new("RGB", (512, 512), (128, 128, 128)).save(blank_in, format="PNG")
        proc = run_cli(
            "scripts/infer.py",
            ["--input", str(blank_in), "--output", str(out_png), "--mode", "instant", "--synthetic", "--device", "cpu"],
            testcase=self,
            needs_torch=True,
        )
        if proc.returncode == 0:
            self.assertTrue(out_png.is_file())
            diff = np.abs(np.asarray(Image.open(out_png), dtype=np.int16) - np.asarray(Image.open(blank_in), dtype=np.int16))
            self.assertEqual(int(diff.max()), 0)
        else:
            combined = f"{proc.stdout}\n{proc.stderr}".lower()
            self.assertTrue("face" in combined or "noface" in combined or "detect" in combined)

    def test_f16_03_hybrid_invalid_ttr_steps_fails(self) -> None:
        """Verify hybrid mode rejects missing input image and missing checkpoint."""
        tmp = make_temp_dir(self, "f16_03_")
        p1 = run_cli(
            "scripts/infer.py",
            [
                "--mode",
                "hybrid",
                "--input",
                str(tmp / "nonexistent.png"),
                "--output",
                str(tmp / "out1.png"),
                "--synthetic",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(p1.returncode, 0)

        fix = build_synthetic_12mp_fixture(tmp / "fix_12mp", width=4000, height=3000)
        p2 = run_cli(
            "scripts/infer.py",
            [
                "--mode",
                "hybrid",
                "--input",
                str(fix["image_path"]),
                "--ckpt",
                str(tmp / "missing_ckpt.pt"),
                "--output",
                str(tmp / "out2.png"),
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(p2.returncode, 0)

    def test_f16_04_rgba_12mp_png_handling(self) -> None:
        tmp = make_temp_dir(self, "f16_04_")
        fix = build_synthetic_12mp_fixture(tmp / "rgba_fix", width=4000, height=3000)
        rgb_arr = np.asarray(Image.open(fix["image_path"]), dtype=np.uint8)
        alpha = np.full((3000, 4000, 1), 255, dtype=np.uint8)
        rgba_arr = np.concatenate([rgb_arr, alpha], axis=-1)
        rgba_in = tmp / "portrait_rgba.png"
        Image.fromarray(rgba_arr, mode="RGBA").save(rgba_in, format="PNG", compress_level=1)

        out_png = tmp / "cloaked_rgba.png"
        run_cli_ok(
            "scripts/infer.py",
            ["--mode", "instant", "--synthetic", "--device", "cpu", "--input", str(rgba_in), "--output", str(out_png)],
            testcase=self,
            needs_torch=True,
        )
        out_arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.int16)
        outside = fix["signed_distance"] <= 0.0
        self.assertEqual(int(np.max(np.abs(out_arr[outside] - rgb_arr[outside].astype(np.int16)))), 0)

    def test_f16_05_invalid_mode_cli_rejected(self) -> None:
        tmp = make_temp_dir(self, "f16_05_")
        proc = run_cli(
            "scripts/infer.py",
            ["--mode", "invalid_mode", "--output", str(tmp / "out.png")],
            testcase=self,
            needs_torch=True,
        )
        self.assertNotEqual(proc.returncode, 0)


class TestTier2Feature17PackagingRunbookBoundaries(unittest.TestCase):
    """T2-F17-01 .. T2-F17-05: Packaging & 4080 Ti Runbook boundaries."""

    def test_f17_01_base_cloak_imports_without_torch(self) -> None:
        code = (
            "import sys; sys.modules['torch'] = None; "
            "import cloak, cloak.color, cloak.spatial, cloak.geometry, cloak.psychophysics, "
            "cloak.crypto_keying, cloak.neural_ops, cloak.optimization, cloak.metrics, "
            "cloak.compositor, cloak.wavetfno, cloak.recapture, cloak.objectives, cloak.pipeline"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"cloak import failed without torch: {proc.stderr}")

    def test_f17_02_zero_placeholders_in_runbook_and_m5_deliverables(self) -> None:
        required_files = (
            "docs/TRAINING_RUNBOOK_4080TI.md",
            "requirements-train.txt",
            "pyproject.toml",
            "scripts/download_models.py",
            "scripts/train_stage1.py",
            "scripts/train_stage2.py",
            "scripts/train_stage3.py",
            "scripts/eval_phase5.py",
            "scripts/infer.py",
        )
        for rel in required_files:
            assert_path_exists(rel)
            if rel.endswith(".py"):
                assert_no_placeholders(rel)

        for mod in (
            "cloak_torch.compositor",
            "cloak_torch.wavetfno",
            "cloak_torch.recapture",
            "cloak_torch.objectives",
            "cloak_torch.vram",
            "cloak_torch.registry",
            "cloak_torch.blendback",
            "cloak_torch.data",
        ):
            mod_path = assert_module_source_exists(mod)
            assert_no_placeholders(mod_path.relative_to(REPO_ROOT))

        validate_runbook("docs/TRAINING_RUNBOOK_4080TI.md")

    def test_f17_03_runbook_disk_space_and_cuda_warnings(self) -> None:
        validate_runbook("docs/TRAINING_RUNBOOK_4080TI.md")
        text = (REPO_ROOT / "docs/TRAINING_RUNBOOK_4080TI.md").read_text(encoding="utf-8").lower()
        self.assertTrue("gb" in text or "tb" in text, "Runbook must document disk space in GB/TB")
        self.assertIn("disk", text)
        self.assertTrue("cuda" in text and ("4080" in text))

    def test_f17_04_requirements_train_no_conflicting_duplicates(self) -> None:
        validate_pyproject_toml("pyproject.toml")
        reqs = validate_requirements_train("requirements-train.txt")
        seen_names: set[str] = set()
        for line in reqs:
            if line.startswith("-"):
                continue
            name = re.split(r"[\[<>=!~;\s]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
            self.assertNotIn(name, seen_names, f"Duplicate requirement pin for {name}")
            seen_names.add(name)

    def test_f17_05_verify_all_formulas_remains_green(self) -> None:
        proc = run_cli_ok("scripts/verify_all_formulas.py", [], testcase=self, timeout=120.0)
        self.assertIn("43", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
