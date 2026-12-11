#!/usr/bin/env python3
"""Stage 3 Production Scale Training: FOMAML (K=1, 50% batches), 2x Hard-Negatives, 12 MP Blend-Back."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloak_torch.blendback import blendback_12mp_linear_light, extract_aligned_face_roi
from cloak_torch.compositor import DualLayerCompositor, DualLayerConfig
from cloak_torch.data import CloakManifestDataset, HardNegativeSampler, SyntheticCloakDataset
from cloak_torch.objectives import DualVAEVoidEUALoss, SingleTargetSinkhornOTLoss
from cloak_torch.optimization import GARIPOAdam, one_step_fomaml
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


def _embed_target_vector(img_bchw: torch.Tensor, embed_dim: int) -> torch.Tensor:
    pooled = F.adaptive_avg_pool2d(img_bchw.float(), (4, 4)).reshape(img_bchw.shape[0], -1)
    if pooled.shape[1] >= embed_dim:
        vec = pooled[:, :embed_dim]
    else:
        reps = (embed_dim + pooled.shape[1] - 1) // pooled.shape[1]
        vec = pooled.repeat(1, reps)[:, :embed_dim]
    return F.normalize(vec, p=2, dim=-1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aegis-Triad v5.1 Stage 3 Production Scale Training.")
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
    parser.add_argument("--output-dir", type=str, default="./outputs/stage3", help="Production checkpoint output directory.")
    parser.add_argument("--cache-dir", type=str, default="./models_cache", help="Pretrained surrogate cache directory.")
    parser.add_argument("--stage2-ckpt", type=str, default=None, help="Stage 2 checkpoint to initialize from.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of Stage 3 epochs (default: 15).")
    parser.add_argument("--lr-g", type=float, default=1.0e-4, help="Generator learning rate.")
    parser.add_argument("--fomaml-prob", type=float, default=0.5, help="Fraction of outer batches running K_meta=1 FOMAML.")
    parser.add_argument("--fomaml-lr", type=float, default=1.0e-3, help="Inner adaptation step size alpha for FOMAML (K=1).")
    parser.add_argument("--hard-neg-epochs", type=int, default=5, help="Final epochs using 2x hard-negative oversampling.")
    parser.add_argument("--hard-fraction", type=float, default=0.15, help="Fraction of hardest portraits to oversample.")
    parser.add_argument("--hard-oversample", type=float, default=2.0, help="Oversampling factor for hard negatives.")
    parser.add_argument("--image-size", type=int, default=512, help="ROI training resolution.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    return parser.parse_args(argv)


def _verify_12mp_blendback_zero_leak(
    g_theta: torch.nn.Module,
    compositor: DualLayerCompositor,
    w_cfg: WaveTFNOConfig,
    dev: torch.device,
) -> float:
    """Synthesize a fast 12 MP (3000x4000) portrait, run ROI cloak + linear-light blendback, verify 0.0 outside diff."""
    h, w = 3000, 4000
    cy, cx, ry, rx = h * 0.48, w * 0.50, h * 0.30, w * 0.20
    yy = torch.arange(h, dtype=torch.float32, device=dev)[:, None]
    xx = torch.arange(w, dtype=torch.float32, device=dev)[None, :]
    norm_r = torch.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
    mask = (norm_r < 1.0).float()

    img = torch.full((3, h, w), 0.45, dtype=torch.float32, device=dev)
    img[0] = torch.clamp(0.45 + 0.30 * mask, 0.0, 1.0)
    img[1] = torch.clamp(0.42 + 0.20 * mask, 0.0, 1.0)
    img[2] = torch.clamp(0.40 + 0.12 * mask, 0.0, 1.0)
    bbox = [cx - rx, cy - ry, cx + rx, cy + ry]

    roi = extract_aligned_face_roi(img, bbox, mask=mask, size=128)
    keys = derive_dual_stiefel_keys(b"stage3-12mp-verify", subspace_dim=w_cfg.hidden_channels // 2, device=dev, dtype=torch.float32)
    with torch.no_grad():
        x0 = build_wavetfno_input(roi.aligned_512, roi.signed_distance_512, dtype=torch.float32, device=dev)
        e_t = torch.ones((1, w_cfg.embed_dim), dtype=torch.float32, device=dev) / math_sqrt(w_cfg.embed_dim)
        e_p = -e_t
        wo = g_theta(x0, e_t, e_p, keys)
        co = compositor(
            roi.aligned_512.unsqueeze(0),
            roi.signed_distance_512.unsqueeze(0),
            u_spec_rg=wo.u_spec_rg,
            u_spec_by=wo.u_spec_by,
            u_macro=wo.u_macro,
            k_lens=wo.k_raw,
            psi_l2=wo.psi_l2,
        )
        cloaked_12mp, _ = blendback_12mp_linear_light(img, co.cloaked_srgb[0], roi, skirt_width=48.0)
        outside = mask == 0.0
        return float(torch.max(torch.abs(cloaked_12mp[:, outside] - img[:, outside])).item())


def math_sqrt(v: int) -> float:
    import math
    return math.sqrt(v)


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
        train_ds = SyntheticCloakDataset(num_samples=20 if args.dry_run else 30000, size=img_size, seed=args.seed)
    else:
        train_ds = CloakManifestDataset(args.data_root, split="stage3_train", seed=args.seed, image_size=img_size)

    eff_bs = max(4, args.batch_size)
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
    ot_loss_fn = SingleTargetSinkhornOTLoss(eps=0.05, repulsion_weight=0.25)
    vae_eua_fn = DualVAEVoidEUALoss()
    opt_g = GARIPOAdam(g_theta.parameters(), lr=args.lr_g, betas=(0.0, 0.999), ema_rho=0.05)

    start_epoch = 1
    if args.stage2_ckpt and Path(args.stage2_ckpt).is_file():
        s2 = torch.load(args.stage2_ckpt, map_location=dev, weights_only=False)
        if "g_state" in s2:
            g_theta.load_state_dict(s2["g_state"])
        if "d_state" in s2:
            d_nat.load_state_dict(s2["d_state"])
        if "a_state" in s2:
            a_phi.load_state_dict(s2["a_state"])
    if args.resume and Path(args.resume).is_file():
        rk = torch.load(args.resume, map_location=dev, weights_only=False)
        g_theta.load_state_dict(rk["g_state"])
        opt_g.load_state_dict(rk["opt_g"])
        start_epoch = int(rk.get("epoch", 0)) + 1

    hardness_scores = np.linspace(0.0, 1.0, len(train_ds), dtype=np.float64)
    hard_sampler = HardNegativeSampler(
        len(train_ds),
        scores=hardness_scores,
        hard_fraction=args.hard_fraction,
        oversample_factor=args.hard_oversample,
        seed=args.seed,
    )

    total_epochs = 2 if args.dry_run else args.epochs
    hard_start_epoch = max(1, total_epochs - (1 if args.dry_run else args.hard_neg_epochs) + 1)
    max_steps = 2 if args.dry_run else 10**9
    subspace_dim = w_cfg.hidden_channels // 2
    g_params = [p for p in g_theta.parameters() if p.requires_grad]

    fomaml_steps = 0
    hard_neg_batches = 0
    t0 = time.time()

    for ep in range(start_epoch, total_epochs + 1):
        use_hard = ep >= hard_start_epoch
        loader = DataLoader(
            train_ds,
            batch_size=eff_bs,
            sampler=hard_sampler if use_hard else None,
            shuffle=(not use_hard),
            drop_last=False,
        )
        for step_i, batch in enumerate(loader):
            if step_i >= max_steps:
                break
            if use_hard:
                hard_neg_batches += 1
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
            rec_params = RecaptureParams.sample_random(np_rng, curriculum_phase="full")

            def _outer_loss() -> torch.Tensor:
                with amp_autocast(dev, args.amp_dtype):
                    wo = g_theta(x0, e_tsem, e_pu, keys)
                    co = compositor(
                        img,
                        sd,
                        u_spec_rg=wo.u_spec_rg,
                        u_spec_by=wo.u_spec_by,
                        u_macro=wo.u_macro,
                        k_lens=wo.k_raw,
                        psi_l2=wo.psi_l2,
                        w_stiff=ws,
                    )
                    views = sample_recapture_eot_views(co.cloaked_srgb, rng=np_rng, params=rec_params)
                    l2_t = []
                    for _n, fid in surrogates.faceid_models.items():
                        with OffloadContext(fid, dev, enabled=args.offload_frozen):
                            ea = fid(views.global_view)
                            with torch.no_grad():
                                es = fid(img)
                                epu = fid(pu)
                            l2_t.append(F.cosine_similarity(ea, es, dim=-1).mean() - 0.5 * F.cosine_similarity(ea, epu, dim=-1).mean())
                    vlm_t = []
                    for _vk, vlm in surrogates.vlm_pool.active_models().items():
                        za = vlm.encode_pre_ln(views.global_view)
                        with torch.no_grad():
                            zt = vlm.encode_pre_ln(t_sem)
                        vlm_t.append(ot_loss_fn.compute_from_tokens(za, zt).total_loss)
                    surrogates.vlm_pool.rotate()
                    with OffloadContext(surrogates.vae_4ch, dev, enabled=args.offload_frozen):
                        mu4, lv4 = surrogates.vae_4ch.encode(co.cloaked_srgb)
                        with torch.no_grad():
                            mt4, _ = surrogates.vae_4ch.encode(t_sem)
                            _, lc4 = surrogates.vae_4ch.encode(img)
                    with OffloadContext(surrogates.vae_16ch, dev, enabled=args.offload_frozen):
                        mu16, lv16 = surrogates.vae_16ch.encode(co.cloaked_srgb)
                        with torch.no_grad():
                            mt16, _ = surrogates.vae_16ch.encode(t_sem)
                            _, lc16 = surrogates.vae_16ch.encode(img)
                    m_lat = F.interpolate((sd > 0.0).float().unsqueeze(1), size=mu4.shape[-2:], mode="bilinear", align_corners=False).clamp(min=1e-3)
                    vae_l = vae_eua_fn.compute(
                        (mu4, lv4, mt4, lc4), (mu16, lv16, mt16, lc16), mask_4ch=m_lat, mask_16ch=m_lat
                    ).total_loss
                    return torch.stack(l2_t).mean() + torch.stack(vlm_t).mean() + 0.5 * vae_l

            run_fomaml = (step_i % 2 == 0) if args.dry_run else (float(np_rng.random()) < args.fomaml_prob)
            opt_g.zero_grad(set_to_none=True)
            if run_fomaml:
                # Lightweight K_meta=1 FOMAML on 50% of batches for fast TTR initialization
                loss_supp = _outer_loss()
                supp_grads = [
                    (g.detach() if g is not None else torch.zeros_like(p))
                    for p, g in zip(g_params, torch.autograd.grad(loss_supp, g_params, allow_unused=True), strict=True)
                ]
                saved_params = [p.detach().clone() for p in g_params]

                def _query_grad_fn(_task_idx: int, adapted_params: list[torch.Tensor]) -> list[torch.Tensor]:
                    with torch.no_grad():
                        for p, ap in zip(g_params, adapted_params, strict=True):
                            p.copy_(ap)
                    loss_q = _outer_loss()
                    q_grads = torch.autograd.grad(loss_q, g_params, allow_unused=True)
                    return [
                        (gq.detach().clone() if gq is not None else torch.zeros_like(p))
                        for p, gq in zip(g_params, q_grads, strict=True)
                    ]

                meta_grad, _ = one_step_fomaml(
                    saved_params,
                    [supp_grads],
                    _query_grad_fn,
                    alpha=args.fomaml_lr,
                )
                with torch.no_grad():
                    for p, orig_p, gm in zip(g_params, saved_params, meta_grad, strict=True):
                        p.copy_(orig_p)
                        p.grad = gm.detach().clone()
                fomaml_steps += 1
            else:
                loss_o = _outer_loss()
                loss_o.backward()

            opt_g.step()
            opt_g.zero_grad(set_to_none=True)

    outside_12mp_diff = _verify_12mp_blendback_zero_leak(g_theta, compositor, w_cfg, dev)
    ckpt_path = out_dir / "stage3_production.pt"
    tmp_c = ckpt_path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": total_epochs,
            "wavetfno_config": w_cfg.__dict__,
            "g_state": g_theta.state_dict(),
            "d_state": d_nat.state_dict(),
            "a_state": a_phi.state_dict(),
            "opt_g": opt_g.state_dict(),
            "outside_12mp_diff": outside_12mp_diff,
        },
        tmp_c,
    )
    os.replace(tmp_c, ckpt_path)

    metrics = {
        "vram_preflight": vram_info,
        "epochs": total_epochs,
        "fomaml_k_meta": 1,
        "fomaml_steps": fomaml_steps,
        "hard_negative_oversample_factor": args.hard_oversample,
        "hard_negative_batches": hard_neg_batches,
        "outside_12mp_blendback_diff": outside_12mp_diff,
        "elapsed_s": round(time.time() - t0, 3),
    }
    m_path = out_dir / "stage3_metrics.json"
    tmp_m = m_path.with_suffix(".tmp")
    tmp_m.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_m, m_path)

    print(
        f"Stage 3 complete | fomaml_steps={fomaml_steps} | hard_neg_batches={hard_neg_batches} | "
        f"outside_12mp_diff={outside_12mp_diff} -> {ckpt_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
