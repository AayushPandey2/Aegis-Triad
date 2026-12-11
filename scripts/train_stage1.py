#!/usr/bin/env python3
"""Stage 1 Sequential Two-Layer Warm-Up (1A-1 Layer 2 Anchor -> 1A-2 Layer 1 Hijack -> 1B D_nat/A_phi)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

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
from cloak_torch.registry import ModelRegistry
from cloak_torch.vram import (
    OffloadContext,
    add_vram_cli_args,
    amp_autocast,
    create_grad_scaler,
    preflight_vram_check,
    resolve_device,
)
from cloak_torch.wavetfno import (
    DualSubspaceWaveTFNO,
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


def _save_atomic_ckpt(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _write_json_atomic(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aegis-Triad v5.1 Stage 1 Sequential Warm-Up.")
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
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=("1a1", "1a2", "1b", "all"),
        help="Stage 1 sub-phase to run: 1a1, 1a2, 1b, or all.",
    )
    parser.add_argument("--data-root", type=str, default="./data", help="Curated dataset root.")
    parser.add_argument("--output-dir", type=str, default="./outputs/stage1", help="Checkpoint and telemetry output directory.")
    parser.add_argument("--cache-dir", type=str, default="./models_cache", help="Pretrained surrogate cache directory.")
    parser.add_argument("--epochs-1a1", type=int, default=10, help="Epochs for Stage 1A-1 Layer 2 anchor.")
    parser.add_argument("--epochs-1a2", type=int, default=15, help="Epochs for Stage 1A-2 Layer 1 hijack.")
    parser.add_argument("--epochs-1b", type=int, default=5, help="Epochs for Stage 1B D_nat & A_phi calibration.")
    parser.add_argument("--lr-1a1", type=float, default=3e-4, help="AdamW learning rate for Stage 1A-1.")
    parser.add_argument("--lr-1a2", type=float, default=2.5e-4, help="AdamW learning rate for Stage 1A-2.")
    parser.add_argument("--lr-1b", type=float, default=1e-4, help="AdamW learning rate for Stage 1B.")
    parser.add_argument("--image-size", type=int, default=512, help="Training ROI resolution (512 in production, 128 in --dry-run).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    return parser.parse_args(argv)


def _flatten_grads(params: list[torch.nn.Parameter]) -> torch.Tensor:
    parts = [
        (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)).float()
        for p in params
    ]
    return torch.cat(parts, dim=0)


def _assign_flat_grad(params: list[torch.nn.Parameter], flat_grad: torch.Tensor) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        p.grad = flat_grad[offset : offset + n].reshape(p.shape).to(dtype=p.dtype, device=p.device).clone()
        offset += n


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)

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
        train_ds = SyntheticCloakDataset(num_samples=16 if args.dry_run else 400, size=img_size, seed=args.seed)
        val_ds = SyntheticCloakDataset(num_samples=8 if args.dry_run else 100, size=img_size, seed=args.seed + 1000)
    else:
        train_ds = CloakManifestDataset(args.data_root, split="stage1_train", seed=args.seed, image_size=img_size)
        val_ds = CloakManifestDataset(args.data_root, split="stage1_val", seed=args.seed + 1000, image_size=img_size)

    eff_bs = max(4, args.batch_size) if args.phase in ("1b", "all") else max(1, args.batch_size)
    train_loader = DataLoader(train_ds, batch_size=eff_bs, shuffle=True, drop_last=False)
    _ = val_ds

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
    scaler = create_grad_scaler(dev, args.amp_dtype)

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=dev, weights_only=False)
        if "g_state" in ckpt:
            g_theta.load_state_dict(ckpt["g_state"])
        if "d_state" in ckpt:
            d_nat.load_state_dict(ckpt["d_state"])
        if "a_state" in ckpt:
            a_phi.load_state_dict(ckpt["a_state"])

    subspace_dim = w_cfg.hidden_channels // 2
    max_steps = 2 if args.dry_run else 10**9
    metrics_log: dict[str, Any] = {
        "vram_preflight": vram_info,
        "phase": args.phase,
        "image_size": img_size,
        "phases": {},
    }

    phases_to_run = ("1a1", "1a2", "1b") if args.phase == "all" else (args.phase,)

    for ph in phases_to_run:
        t0 = time.time()
        if ph == "1a1":
            g_theta.freeze_subspace(1)
            trainable_params = [p for p in g_theta.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable_params, lr=args.lr_1a1, weight_decay=1e-4)
            epochs = 1 if args.dry_run else args.epochs_1a1
            last_arcface = 1.0
            last_loss = 0.0
            for _ep in range(epochs):
                opt.zero_grad(set_to_none=True)
                for step_i, batch in enumerate(train_loader):
                    if step_i >= max_steps:
                        break
                    img = batch["portrait"].to(dev)
                    pu = batch["phantom_p_u"].to(dev)
                    sd = batch["signed_distance"].to(dev)
                    ws = batch["w_stiff"].to(dev)
                    t_sem = batch["t_sem"].to(dev)
                    keys = derive_dual_stiefel_keys(
                        bytes.fromhex(batch["key_hex"][0]), subspace_dim=subspace_dim, device=dev, dtype=torch.float32
                    )
                    x0 = build_wavetfno_input(img, sd, w_stiff=ws, dtype=torch.float32, device=dev)
                    e_tsem = _embed_target_vector(t_sem, w_cfg.embed_dim)
                    e_pu = _embed_target_vector(pu, w_cfg.embed_dim)
                    with amp_autocast(dev, args.amp_dtype):
                        w_out = g_theta(x0, e_tsem, e_pu, keys)
                        c_out = compositor(
                            img,
                            sd,
                            u_spec_rg=w_out.u_spec_rg.detach() * 0.0,
                            u_spec_by=w_out.u_spec_by.detach() * 0.0,
                            u_macro=w_out.u_macro,
                            k_lens=w_out.k_raw,
                            psi_l2=w_out.psi_l2,
                            w_stiff=ws,
                        )
                        l2_losses = []
                        arc_cos_vals = []
                        for name, fid in surrogates.faceid_models.items():
                            with OffloadContext(fid, dev, enabled=args.offload_frozen):
                                emb_adv = fid(c_out.cloaked_srgb)
                                with torch.no_grad():
                                    emb_src = fid(img)
                                    emb_pu = fid(pu)
                                cos_src = F.cosine_similarity(emb_adv, emb_src, dim=-1).mean()
                                cos_pu = F.cosine_similarity(emb_adv, emb_pu, dim=-1).mean()
                                l2_losses.append(cos_src - 0.5 * cos_pu)
                                if name == "arcface_r100":
                                    arc_cos_vals.append(float(cos_src.detach().item()))
                        hvs_loss = F.mse_loss(c_out.cloaked_srgb, img)
                        loss = (torch.stack(l2_losses).mean() + 2.0 * hvs_loss) / float(max(1, args.grad_accum))

                    scaler.scale(loss).backward()
                    if (step_i + 1) % max(1, args.grad_accum) == 0 or (step_i + 1) >= min(len(train_loader), max_steps):
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
                    last_loss = float(loss.detach().item())
                    last_arcface = sum(arc_cos_vals) / max(1, len(arc_cos_vals))

            _save_atomic_ckpt({"phase": "1a1", "g_state": g_theta.state_dict(), "arcface_cos": last_arcface}, out_dir / "stage1_1a1.pt")
            metrics_log["phases"]["1a1"] = {"loss": last_loss, "arcface_cos": last_arcface, "elapsed_s": round(time.time() - t0, 3)}

        elif ph == "1a2":
            g_theta.freeze_subspace(0)
            trainable_params = [p for p in g_theta.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable_params, lr=args.lr_1a2, weight_decay=1e-4)
            epochs = 1 if args.dry_run else args.epochs_1a2
            last_l2_cos = 1.0
            last_vlm_loss = 0.0
            for _ep in range(epochs):
                for step_i, batch in enumerate(train_loader):
                    if step_i >= max_steps:
                        break
                    img = batch["portrait"].to(dev)
                    pu = batch["phantom_p_u"].to(dev)
                    sd = batch["signed_distance"].to(dev)
                    ws = batch["w_stiff"].to(dev)
                    t_sem = batch["t_sem"].to(dev)
                    keys = derive_dual_stiefel_keys(
                        bytes.fromhex(batch["key_hex"][0]), subspace_dim=subspace_dim, device=dev, dtype=torch.float32
                    )
                    x0 = build_wavetfno_input(img, sd, w_stiff=ws, dtype=torch.float32, device=dev)
                    e_tsem = _embed_target_vector(t_sem, w_cfg.embed_dim)
                    e_pu = _embed_target_vector(pu, w_cfg.embed_dim)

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
                        )
                        # Layer 2 Face-ID objective
                        l2_terms = []
                        for name, fid in surrogates.faceid_models.items():
                            with OffloadContext(fid, dev, enabled=args.offload_frozen):
                                emb_a = fid(c_out.cloaked_srgb)
                                with torch.no_grad():
                                    emb_s = fid(img)
                                    emb_p = fid(pu)
                                c_s = F.cosine_similarity(emb_a, emb_s, dim=-1).mean()
                                l2_terms.append(c_s - 0.5 * F.cosine_similarity(emb_a, emb_p, dim=-1).mean())
                                if name == "arcface_r100":
                                    last_l2_cos = float(c_s.detach().item())
                        loss_l2 = torch.stack(l2_terms).mean()

                        # Layer 1 Tower A: 2-of-4 rotating Pre-LN VLMs via Sinkhorn OT
                        vlm_terms = []
                        for _vk, vlm in surrogates.vlm_pool.active_models().items():
                            z_a = vlm.encode_pre_ln(c_out.cloaked_srgb)
                            with torch.no_grad():
                                z_t = vlm.encode_pre_ln(t_sem)
                                z_c = vlm.encode_pre_ln(img)
                            vlm_terms.append(ot_loss_fn.compute_from_tokens(z_a, z_t, z_c).total_loss)
                        loss_vlm = torch.stack(vlm_terms).mean()
                        surrogates.vlm_pool.rotate()

                        # Layer 1 Tower B: fp32-stable Dual-VAE VOID EUA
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

                    # Compute Prioritized Dual-Layer CAGrad across (loss_vlm, loss_vae) vs loss_l2
                    opt.zero_grad(set_to_none=True)
                    loss_l2.backward(retain_graph=True)
                    g_l2 = _flatten_grads(trainable_params)
                    opt.zero_grad(set_to_none=True)
                    loss_vlm.backward(retain_graph=True)
                    g_vlm = _flatten_grads(trainable_params)
                    opt.zero_grad(set_to_none=True)
                    loss_vae.backward()
                    g_vae = _flatten_grads(trainable_params)

                    cag = prioritized_dual_layer_cagrad(torch.stack([g_vlm, g_vae], dim=0), g_l2, c=0.5, w_l1=1.0, w_l2=1.0)
                    _assign_flat_grad(trainable_params, cag.g_atk)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    last_vlm_loss = float(loss_vlm.detach().item())

            _save_atomic_ckpt({"phase": "1a2", "g_state": g_theta.state_dict(), "arcface_cos": last_l2_cos}, out_dir / "stage1_1a2.pt")
            metrics_log["phases"]["1a2"] = {
                "vlm_ot_loss": last_vlm_loss,
                "arcface_cos": last_l2_cos,
                "elapsed_s": round(time.time() - t0, 3),
            }

        elif ph == "1b":
            for p in g_theta.parameters():
                p.requires_grad_(False)
            opt_d = torch.optim.AdamW(d_nat.parameters(), lr=args.lr_1b, weight_decay=1e-4)
            opt_a = torch.optim.AdamW(a_phi.parameters(), lr=args.lr_1b, weight_decay=1e-4)
            epochs = 1 if args.dry_run else args.epochs_1b
            last_d = 0.0
            last_a = 0.0
            for _ep in range(epochs):
                for step_i, batch in enumerate(train_loader):
                    if step_i >= max_steps:
                        break
                    img = batch["portrait"].to(dev)
                    if img.shape[0] < 4:
                        reps = (4 + img.shape[0] - 1) // img.shape[0]
                        img = img.repeat(reps, 1, 1, 1)[:4]
                        sd = batch["signed_distance"].to(dev).repeat(reps, 1, 1)[:4]
                        ws = batch["w_stiff"].to(dev).repeat(reps, 1, 1)[:4]
                        pu = batch["phantom_p_u"].to(dev).repeat(reps, 1, 1, 1)[:4]
                        t_sem = batch["t_sem"].to(dev).repeat(reps, 1, 1, 1)[:4]
                    else:
                        sd = batch["signed_distance"].to(dev)
                        ws = batch["w_stiff"].to(dev)
                        pu = batch["phantom_p_u"].to(dev)
                        t_sem = batch["t_sem"].to(dev)

                    keys = derive_dual_stiefel_keys(
                        bytes.fromhex(batch["key_hex"][0]), subspace_dim=subspace_dim, device=dev, dtype=torch.float32
                    )
                    with torch.no_grad():
                        x0 = build_wavetfno_input(img, sd, w_stiff=ws, dtype=torch.float32, device=dev)
                        e_tsem = _embed_target_vector(t_sem, w_cfg.embed_dim)
                        e_pu = _embed_target_vector(pu, w_cfg.embed_dim)
                        w_out = g_theta(x0, e_tsem, e_pu, keys)
                        fake = compositor(
                            img,
                            sd,
                            u_spec_rg=w_out.u_spec_rg,
                            u_spec_by=w_out.u_spec_by,
                            u_macro=w_out.u_macro,
                            k_lens=w_out.k_raw,
                            psi_l2=w_out.psi_l2,
                            w_stiff=ws,
                        ).cloaked_srgb.detach()

                    opt_d.zero_grad(set_to_none=True)
                    d_out = d_nat(img, fake, step=step_i)
                    d_out.total_d_loss.backward()
                    opt_d.step()

                    opt_a.zero_grad(set_to_none=True)
                    a_out = a_phi(fake, img)
                    a_out.loss.backward()
                    opt_a.step()

                    last_d = float(d_out.total_d_loss.detach().item())
                    last_a = float(a_out.loss.detach().item())

            _save_atomic_ckpt(
                {
                    "phase": "1b",
                    "g_state": g_theta.state_dict(),
                    "d_state": d_nat.state_dict(),
                    "a_state": a_phi.state_dict(),
                },
                out_dir / "stage1_1b.pt",
            )
            metrics_log["phases"]["1b"] = {"d_nat_loss": last_d, "a_phi_loss": last_a, "elapsed_s": round(time.time() - t0, 3)}

    _save_atomic_ckpt(
        {
            "phase": args.phase,
            "wavetfno_config": w_cfg.__dict__,
            "g_state": g_theta.state_dict(),
            "d_state": d_nat.state_dict(),
            "a_state": a_phi.state_dict(),
        },
        out_dir / "stage1_final.pt",
    )
    _write_json_atomic(metrics_log, out_dir / "stage1_metrics.json")
    print(f"Stage 1 ({args.phase}) complete -> {out_dir / 'stage1_final.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
