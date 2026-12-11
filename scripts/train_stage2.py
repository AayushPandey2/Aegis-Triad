#!/usr/bin/env python3
"""Stage 2 Mid-Scale 3-Player GARIP-OAdam Co-Evolution with Phone-Recapture EoT Curriculum."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloak_torch.compositor import DualLayerCompositor, DualLayerConfig
from cloak_torch.data import CloakManifestDataset, SyntheticCloakDataset
from cloak_torch.objectives import (
    DualVAEVoidEUALoss,
    SingleTargetSinkhornOTLoss,
    prioritized_dual_layer_cagrad,
)
from cloak_torch.optimization import GARIPOAdam
from cloak_torch.recapture import RecaptureParams, sample_recapture_eot_views
from cloak_torch.registry import ModelRegistry
from cloak_torch.vram import (
    OffloadContext,
    add_vram_cli_args,
    amp_autocast,
    preflight_vram_check,
    resolve_device,
)
from cloak_torch.wavetfno import (
    WaveTFNOConfig,
    build_wavetfno_input,
    derive_dual_stiefel_keys,
)


def get_eot_curriculum_phase(epoch: int) -> dict[str, Any]:
    """Return Stage 2 Phone-Recapture EoT curriculum specification for `epoch` (1-indexed)."""
    if epoch <= 5:
        return {
            "name": "mild",
            "curriculum_key": "mild",
            "resize_scale": 0.65,
            "jpeg_quality": 75,
            "freqpure_cutoff": None,
            "diffpure_p": 0.0,
        }
    if epoch <= 12:
        return {
            "name": "purification",
            "curriculum_key": "purification",
            "resize_scale": 0.50,
            "jpeg_quality": 65,
            "freqpure_cutoff": 42.0,
            "diffpure_p": 0.15,
        }
    return {
        "name": "full_phone_of_screen",
        "curriculum_key": "full",
        "tilt_deg": 8.0,
        "defocus_sigma": [0.8, 1.8],
        "moire": True,
        "awb_gamma": [0.85, 1.15],
        "resize_scale": 0.35,
        "jpeg_quality": 60,
        "freqpure_cutoff": 38.0,
        "diffpure_p": 0.25,
    }


def evaluate_stage2_gate(metrics: dict[str, Any]) -> dict[str, Any]:
    """Check Stage 2 production promotion gate thresholds."""
    vlm_win = float(metrics.get("vlm_tsem_win_rate", 0.0))
    arc_cos = float(metrics.get("arcface_cos", 1.0))
    de00 = float(metrics.get("ciede2000", 99.0))
    ms_ssim_val = float(metrics.get("ms_ssim", 0.0))

    checks = {
        "vlm_tsem_win_rate>=0.72": vlm_win >= 0.72,
        "arcface_cos<0.28": arc_cos < 0.28,
        "ciede2000<1.8": de00 < 1.8,
        "ms_ssim>0.985": ms_ssim_val > 0.985,
    }
    return {
        "passed": all(checks.values()),
        "thresholds": {
            "vlm_tsem_win_rate_min": 0.72,
            "arcface_cos_max": 0.28,
            "ciede2000_max": 1.8,
            "ms_ssim_min": 0.985,
        },
        "checks": checks,
        "metrics": metrics,
    }


def _embed_target_vector(img_bchw: torch.Tensor, embed_dim: int) -> torch.Tensor:
    pooled = F.adaptive_avg_pool2d(img_bchw.float(), (4, 4)).reshape(img_bchw.shape[0], -1)
    if pooled.shape[1] >= embed_dim:
        vec = pooled[:, :embed_dim]
    else:
        reps = (embed_dim + pooled.shape[1] - 1) // pooled.shape[1]
        vec = pooled.repeat(1, reps)[:, :embed_dim]
    return F.normalize(vec, p=2, dim=-1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aegis-Triad v5.1 Stage 2 3-Player GARIP-OAdam Co-Evolution.")
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size per step (default: 2).")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (default: 8).")
    parser.add_argument("--amp-dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"), help="AMP precision.")
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True, help="Activation gradient checkpointing.")
    parser.add_argument("--offload-frozen", action=argparse.BooleanOptionalAction, default=True, help="Offload frozen surrogates to CPU.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cuda', or 'cpu').")
    parser.add_argument("--dry-run", action="store_true", help="Run fast validation/smoke pass.")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic data.")
    _ = add_vram_cli_args
    parser.add_argument("--data-root", type=str, default="./data", help="Curated dataset root.")
    parser.add_argument("--output-dir", type=str, default="./outputs/stage2", help="Stage 2 checkpoints and logs directory.")
    parser.add_argument("--cache-dir", type=str, default="./models_cache", help="Pretrained surrogate cache directory.")
    parser.add_argument("--stage1-ckpt", type=str, default=None, help="Optional Stage 1 checkpoint path to initialize from.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of Stage 2 co-evolution epochs (default: 20).")
    parser.add_argument("--lr-g", type=float, default=1.5e-4, help="GARIP-OAdam learning rate for WaveTFNO generator.")
    parser.add_argument("--lr-d", type=float, default=1.0e-4, help="GARIP-OAdam learning rate for D_nat.")
    parser.add_argument("--lr-a", type=float, default=1.0e-4, help="GARIP-OAdam learning rate for A_phi.")
    parser.add_argument("--ema-rho", type=float, default=0.05, help="Halpern EMA anchor coefficient rho.")
    parser.add_argument("--image-size", type=int, default=512, help="Training ROI resolution.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)

    dev = resolve_device(args.device, allow_cpu=True)
    vram_info = preflight_vram_check(
        required_gb=12.0,
        allow_cpu=(dev.type == "cpu" or args.dry_run or args.synthetic),
        device=dev,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_size = min(args.image_size, 128) if args.dry_run else args.image_size

    use_synthetic = args.synthetic or (not (Path(args.data_root) / "manifests" / "splits.json").is_file() and args.dry_run)
    if use_synthetic:
        train_ds = SyntheticCloakDataset(num_samples=16 if args.dry_run else 8500, size=img_size, seed=args.seed)
    else:
        train_ds = CloakManifestDataset(args.data_root, split="stage2_train", seed=args.seed, image_size=img_size)

    eff_bs = max(4, args.batch_size)
    loader = DataLoader(train_ds, batch_size=eff_bs, shuffle=True, drop_last=False)

    w_cfg = WaveTFNOConfig(
        hidden_channels=48 if args.dry_run else 96,
        num_blocks=2 if args.dry_run else 4,
        k_max=16 if args.dry_run else 32,
        tucker_rank=8 if args.dry_run else 16,
        embed_dim=32,
        grad_checkpoint=bool(args.grad_checkpoint),
    )
    registry = ModelRegistry(args.cache_dir)
    g_theta, d_nat, a_phi = registry.build_trainable_models(wavetfno_config=w_cfg, device=dev)
    surrogates = registry.build_surrogate_bundle(device=dev, offload_frozen=args.offload_frozen, synthetic=use_synthetic)
    compositor = DualLayerCompositor(DualLayerConfig()).to(dev)
    ot_loss_fn = SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25, local_crop_weight=2.0)
    vae_eua_fn = DualVAEVoidEUALoss()

    opt_g = GARIPOAdam(g_theta.parameters(), lr=args.lr_g, betas=(0.0, 0.999), ema_rho=args.ema_rho)
    opt_d = GARIPOAdam(d_nat.parameters(), lr=args.lr_d, betas=(0.0, 0.999), ema_rho=args.ema_rho)
    opt_a = GARIPOAdam(a_phi.parameters(), lr=args.lr_a, betas=(0.0, 0.999), ema_rho=args.ema_rho)

    start_epoch = 1
    if args.stage1_ckpt and Path(args.stage1_ckpt).is_file():
        s1 = torch.load(args.stage1_ckpt, map_location=dev, weights_only=False)
        if "g_state" in s1:
            g_theta.load_state_dict(s1["g_state"])
        if "d_state" in s1:
            d_nat.load_state_dict(s1["d_state"])
        if "a_state" in s1:
            a_phi.load_state_dict(s1["a_state"])
    if args.resume and Path(args.resume).is_file():
        rk = torch.load(args.resume, map_location=dev, weights_only=False)
        g_theta.load_state_dict(rk["g_state"])
        d_nat.load_state_dict(rk["d_state"])
        a_phi.load_state_dict(rk["a_state"])
        opt_g.load_state_dict(rk["opt_g"])
        opt_d.load_state_dict(rk["opt_d"])
        opt_a.load_state_dict(rk["opt_a"])
        start_epoch = int(rk.get("epoch", 0)) + 1

    curriculum_schedule = {
        "ep_1_5": get_eot_curriculum_phase(1),
        "ep_6_12": get_eot_curriculum_phase(8),
        "ep_13_20": get_eot_curriculum_phase(16),
    }

    epochs_to_run = [1, 8, 16] if args.dry_run else list(range(start_epoch, args.epochs + 1))
    max_steps = 1 if args.dry_run else 10**9
    subspace_dim = w_cfg.hidden_channels // 2
    g_params = [p for p in g_theta.parameters() if p.requires_grad]

    last_metrics: dict[str, float] = {"vlm_tsem_win_rate": 0.0, "arcface_cos": 1.0, "ciede2000": 0.0, "ms_ssim": 1.0}
    t0 = time.time()

    for ep in epochs_to_run:
        phase_cfg = get_eot_curriculum_phase(ep)
        for step_i, batch in enumerate(loader):
            if step_i >= max_steps:
                break
            img = batch["portrait"].to(dev)
            if img.shape[0] < 4:
                reps = (4 + img.shape[0] - 1) // img.shape[0]
                img = img.repeat(reps, 1, 1, 1)[:4]
                pu = batch["phantom_p_u"].to(dev).repeat(reps, 1, 1, 1)[:4]
                t_sem = batch["t_sem"].to(dev).repeat(reps, 1, 1, 1)[:4]
                sd = batch["signed_distance"].to(dev).repeat(reps, 1, 1)[:4]
                ws = batch["w_stiff"].to(dev).repeat(reps, 1, 1)[:4]
            else:
                pu = batch["phantom_p_u"].to(dev)
                t_sem = batch["t_sem"].to(dev)
                sd = batch["signed_distance"].to(dev)
                ws = batch["w_stiff"].to(dev)

            keys = derive_dual_stiefel_keys(
                bytes.fromhex(batch["key_hex"][0]), subspace_dim=subspace_dim, device=dev, dtype=torch.float32
            )
            x0 = build_wavetfno_input(img, sd, w_stiff=ws, dtype=torch.float32, device=dev)
            e_tsem = _embed_target_vector(t_sem, w_cfg.embed_dim)
            e_pu = _embed_target_vector(pu, w_cfg.embed_dim)

            rec_params = RecaptureParams.sample_random(np_rng, curriculum_phase=phase_cfg["curriculum_key"])

            with amp_autocast(dev, args.amp_dtype):
                w_out = g_theta(x0, e_tsem, e_pu, keys)
                c_out = compositor(
                    img,
                    sd,
                    u_spec_rg=w_out.u_spec_rg,
                    u_spec_by=w_out.u_spec_by,
                    u_macro=w_out.u_macro,
                    k_lens=w_out.k_raw,
                    psi_l2=w_out.psi_l2,
                    w_stiff=ws,
                    compute_perceptual_metrics=(step_i == 0),
                )
                views = sample_recapture_eot_views(c_out.cloaked_srgb, rng=np_rng, params=rec_params)
                with torch.no_grad():
                    views_clean = sample_recapture_eot_views(img, rng=np_rng, params=rec_params)

                # Outer Tweedie DiffPure proxy when enabled in curriculum
                if phase_cfg["diffpure_p"] > 0.0:
                    with OffloadContext(surrogates.purifier_proxy, dev, enabled=args.offload_frozen):
                        pur_g = surrogates.purifier_proxy(views.global_view, strength=phase_cfg["diffpure_p"])
                else:
                    pur_g = views.global_view

                # Player 1 (G_theta): Layer 2 Face-ID vs Layer 1 3-view OT + Dual-VAE + RaHinge G
                l2_terms = []
                arc_cos_val = 1.0
                for name, fid in surrogates.faceid_models.items():
                    with OffloadContext(fid, dev, enabled=args.offload_frozen):
                        ea = fid(pur_g)
                        with torch.no_grad():
                            es = fid(img)
                            epu = fid(pu)
                        cs = F.cosine_similarity(ea, es, dim=-1).mean()
                        l2_terms.append(cs - 0.5 * F.cosine_similarity(ea, epu, dim=-1).mean())
                        if name == "arcface_r100":
                            arc_cos_val = float(cs.detach().item())
                loss_l2 = torch.stack(l2_terms).mean()

                vlm_losses = []
                vlm_wins = []
                for _vk, vlm in surrogates.vlm_pool.active_models().items():
                    loss_3v, _ = ot_loss_fn.compute_three_views(
                        vlm,
                        (pur_g, views.local_crop_a, views.local_crop_b),
                        t_sem,
                        views_clean=(views_clean.global_view, views_clean.local_crop_a, views_clean.local_crop_b),
                    )
                    vlm_losses.append(loss_3v)
                    with torch.no_grad():
                        za = vlm.encode_pre_ln(pur_g)
                        zt = vlm.encode_pre_ln(t_sem)
                        zs = vlm.encode_pre_ln(img)
                        sim_t = F.cosine_similarity(za.mean(dim=1), zt.mean(dim=1), dim=-1)
                        sim_s = F.cosine_similarity(za.mean(dim=1), zs.mean(dim=1), dim=-1)
                        vlm_wins.append(float((sim_t > sim_s).float().mean().item()))
                loss_vlm = torch.stack(vlm_losses).mean()
                surrogates.vlm_pool.rotate()

                with OffloadContext(surrogates.vae_4ch, dev, enabled=args.offload_frozen):
                    mu_a4, lv_a4 = surrogates.vae_4ch.encode(c_out.cloaked_srgb)
                    with torch.no_grad():
                        mu_t4, _ = surrogates.vae_4ch.encode(t_sem)
                        _, lv_c4 = surrogates.vae_4ch.encode(img)
                with OffloadContext(surrogates.vae_16ch, dev, enabled=args.offload_frozen):
                    mu_a16, lv_a16 = surrogates.vae_16ch.encode(c_out.cloaked_srgb)
                    with torch.no_grad():
                        mu_t16, _ = surrogates.vae_16ch.encode(t_sem)
                        _, lv_c16 = surrogates.vae_16ch.encode(img)
                mask_lat = F.interpolate(
                    (sd > 0.0).float().unsqueeze(1), size=mu_a4.shape[-2:], mode="bilinear", align_corners=False
                ).clamp(min=1e-3)
                loss_vae = vae_eua_fn.compute(
                    (mu_a4, lv_a4, mu_t4, lv_c4),
                    (mu_a16, lv_a16, mu_t16, lv_c16),
                    mask_4ch=mask_lat,
                    mask_16ch=mask_lat,
                ).total_loss

                d_for_g = d_nat(img, c_out.cloaked_srgb, step=step_i + 1).loss_g
                loss_l1_tot = loss_vlm + 0.5 * loss_vae + 0.1 * d_for_g

            opt_g.zero_grad(set_to_none=True)
            loss_l2.backward(retain_graph=True)
            g_l2_vec = torch.cat([(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)).float() for p in g_params])
            opt_g.zero_grad(set_to_none=True)
            loss_l1_tot.backward()
            g_l1_vec = torch.cat([(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)).float() for p in g_params])

            cag = prioritized_dual_layer_cagrad(g_l1_vec.unsqueeze(0), g_l2_vec, c=0.5, w_l1=1.0, w_l2=1.0)
            offset = 0
            for p in g_params:
                n = p.numel()
                p.grad = cag.g_atk[offset : offset + n].reshape(p.shape).to(dtype=p.dtype, device=p.device).clone()
                offset += n
            opt_g.step()
            opt_g.zero_grad(set_to_none=True)

            # Player 2 (D_nat) + Player 3 (A_phi) GARIP-OAdam updates
            fake_det = c_out.cloaked_srgb.detach()
            opt_d.zero_grad(set_to_none=True)
            d_step = d_nat(img, fake_det, step=ep * 10 + step_i)
            d_step.total_d_loss.backward()
            opt_d.step()

            opt_a.zero_grad(set_to_none=True)
            a_step = a_phi(fake_det, img)
            a_step.loss.backward()
            opt_a.step()

            if step_i == 0:
                last_metrics = {
                    "vlm_tsem_win_rate": sum(vlm_wins) / max(1, len(vlm_wins)),
                    "arcface_cos": arc_cos_val,
                    "ciede2000": float(c_out.telemetry.mean_ciede2000),
                    "ms_ssim": float(c_out.telemetry.ms_ssim_score),
                    "eot_phase": phase_cfg["name"],
                }

    gate_report = evaluate_stage2_gate(last_metrics)
    ema_anchor_state = {
        f"p_{i}": opt_g.ema_anchor(p).detach().cpu() for i, p in enumerate(g_params)
    }
    ckpt_payload = {
        "epoch": epochs_to_run[-1],
        "wavetfno_config": w_cfg.__dict__,
        "g_state": g_theta.state_dict(),
        "d_state": d_nat.state_dict(),
        "a_state": a_phi.state_dict(),
        "ema_anchor": ema_anchor_state,
        "opt_g": opt_g.state_dict(),
        "opt_d": opt_d.state_dict(),
        "opt_a": opt_a.state_dict(),
        "gate_report": gate_report,
    }
    ckpt_path = out_dir / "stage2_checkpoint.pt"
    tmp_ckpt = ckpt_path.with_suffix(".tmp")
    torch.save(ckpt_payload, tmp_ckpt)
    os.replace(tmp_ckpt, ckpt_path)

    summary = {
        "vram_preflight": vram_info,
        "curriculum_schedule": curriculum_schedule,
        "last_step_info": opt_g.last_step_info,
        "gate_report": gate_report,
        "elapsed_s": round(time.time() - t0, 3),
    }
    metrics_path = out_dir / "stage2_metrics.json"
    tmp_m = metrics_path.with_suffix(".tmp")
    tmp_m.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_m, metrics_path)

    print(
        f"Stage 2 complete | phases={list(curriculum_schedule.values())} | "
        f"gate_passed={gate_report['passed']} -> {ckpt_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
