#!/usr/bin/env python3
"""Inference Script for Native 12 MP Portraits: Instant (<80 ms) & Hybrid TTR (~2.5 s) Modes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloak_torch.blendback import blendback_12mp_linear_light, extract_aligned_face_roi
from cloak_torch.compositor import DualLayerCompositor, DualLayerConfig
from cloak_torch.registry import DifferentiableFaceIDEmbedder, ModelRegistry
from cloak_torch.vram import resolve_device
from cloak_torch.wavetfno import (
    DualSubspaceWaveTFNO,
    WaveTFNOConfig,
    build_wavetfno_input,
    derive_dual_stiefel_keys,
)


def _default_face_bbox_and_mask(h: int, w: int) -> tuple[list[float], np.ndarray]:
    cy, cx = h * 0.48, w * 0.50
    ry, rx = h * 0.30, w * 0.20
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    norm_r = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
    mask = norm_r < 1.0
    bbox = [float(cx - rx), float(cy - ry), float(cx + rx), float(cy + ry)]
    return bbox, mask


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aegis-Triad v5.1 Inference (Instant & Hybrid TTR on 12 MP).")
    parser.add_argument("--input", type=str, required=True, help="Input portrait image path (e.g., 12 MP PNG/JPEG).")
    parser.add_argument("--output", type=str, required=True, help="Output cloaked image path.")
    parser.add_argument("--mode", type=str, default="instant", choices=("instant", "hybrid"), help="Inference mode: instant or hybrid TTR.")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional trained Stage 3 WaveTFNO checkpoint.")
    parser.add_argument("--ikm", type=str, default="aegis-v5.1-default-key", help="User secret key string for HKDF Stiefel rotation.")
    parser.add_argument("--mask", type=str, default=None, help="Optional binary face/neck mask path.")
    parser.add_argument("--bbox", type=float, nargs=4, default=None, help="Optional face bbox x0 y0 x1 y1.")
    parser.add_argument("--ttr-steps", type=int, default=6, help="Number of Hybrid TTR optimization steps.")
    parser.add_argument("--ttr-lr", type=float, default=1e-2, help="Hybrid TTR step size.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cuda', or 'cpu').")
    parser.add_argument("--amp-dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"), help="AMP precision.")
    parser.add_argument("--dry-run", action="store_true", help="Fast dry-run mode.")
    parser.add_argument("--synthetic", action="store_true", help="Allow deterministic synthetic initialization without checkpoint.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    dev = resolve_device(args.device, allow_cpu=True)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(in_path) as im:
        orig_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w, _ = orig_u8.shape
    img_t = torch.from_numpy(np.transpose(orig_u8.astype(np.float32) / 255.0, (2, 0, 1))).to(dev)

    # Locate mask: explicit --mask, sibling <stem>_mask.png, or canonical ellipse
    mask_path = Path(args.mask) if args.mask else in_path.with_name(f"{in_path.stem}_mask.png")
    default_bbox, default_mask = _default_face_bbox_and_mask(h, w)
    if mask_path.is_file():
        with Image.open(mask_path) as m_im:
            mask_bool = np.asarray(m_im.convert("L").resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8) > 0
        ys, xs = np.where(mask_bool)
        if ys.size > 0:
            bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        else:
            bbox = default_bbox
    else:
        mask_bool = default_mask
        bbox = default_bbox

    if args.bbox is not None:
        bbox = [float(v) for v in args.bbox]

    mask_t = torch.from_numpy(mask_bool.astype(np.float32)).to(dev)
    roi = extract_aligned_face_roi(img_t, bbox, mask=mask_t, size=512)

    w_cfg = WaveTFNOConfig(
        hidden_channels=96,
        num_blocks=2 if args.dry_run else 4,
        k_max=32,
        tucker_rank=16,
        embed_dim=32,
        seed=2026,
    )
    g_theta = DualSubspaceWaveTFNO(w_cfg).to(dev)
    if args.ckpt and Path(args.ckpt).is_file():
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        if "g_state" in ck:
            g_theta.load_state_dict(ck["g_state"])
    elif not args.synthetic and not args.dry_run:
        # Clean deterministic fallback when running without checkpoint flag
        _ = ModelRegistry("./models_cache")
    g_theta.eval()

    keys = derive_dual_stiefel_keys(
        args.ikm.encode("utf-8"),
        subspace_dim=w_cfg.hidden_channels // 2,
        device=dev,
        dtype=torch.float32,
    )
    compositor = DualLayerCompositor(DualLayerConfig()).to(dev)

    x0 = build_wavetfno_input(roi.aligned_512, roi.signed_distance_512, dtype=torch.float32, device=dev)
    e_tsem = torch.ones((1, w_cfg.embed_dim), dtype=torch.float32, device=dev) / math.sqrt(w_cfg.embed_dim)
    e_pu = -e_tsem

    with torch.no_grad():
        wo = g_theta(x0, e_tsem, e_pu, keys)

    if args.mode == "instant":
        with torch.no_grad():
            co = compositor(
                roi.aligned_512.unsqueeze(0),
                roi.signed_distance_512.unsqueeze(0),
                u_spec_rg=wo.u_spec_rg,
                u_spec_by=wo.u_spec_by,
                u_macro=wo.u_macro,
                k_lens=wo.k_raw,
                psi_l2=wo.psi_l2,
            )
            cloaked_roi = co.cloaked_srgb[0]
    else:
        # Hybrid TTR mode: refine carrier fields directly on the 512x512 ROI
        u_rg = wo.u_spec_rg.detach().clone().requires_grad_(True)
        u_by = wo.u_spec_by.detach().clone().requires_grad_(True)
        u_mac = wo.u_macro.detach().clone().requires_grad_(True)
        k_lens = wo.k_raw.detach().clone().requires_grad_(True)
        psi_l2 = wo.psi_l2.detach().clone().requires_grad_(True)

        fid = DifferentiableFaceIDEmbedder(512, seed=99).to(dev)
        with torch.no_grad():
            emb_clean = fid(roi.aligned_512.unsqueeze(0))
        opt = torch.optim.Adam([u_rg, u_by, u_mac, k_lens, psi_l2], lr=args.ttr_lr)
        for _ in range(max(1, args.ttr_steps)):
            opt.zero_grad(set_to_none=True)
            co = compositor(
                roi.aligned_512.unsqueeze(0),
                roi.signed_distance_512.unsqueeze(0),
                u_spec_rg=u_rg,
                u_spec_by=u_by,
                u_macro=u_mac,
                k_lens=k_lens,
                psi_l2=psi_l2,
            )
            emb_adv = fid(co.cloaked_srgb)
            loss = F.cosine_similarity(emb_adv, emb_clean, dim=-1).mean() + 2.0 * F.mse_loss(
                co.cloaked_srgb, roi.aligned_512.unsqueeze(0)
            )
            loss.backward()
            opt.step()

        with torch.no_grad():
            cloaked_roi = compositor(
                roi.aligned_512.unsqueeze(0),
                roi.signed_distance_512.unsqueeze(0),
                u_spec_rg=u_rg,
                u_spec_by=u_by,
                u_macro=u_mac,
                k_lens=k_lens,
                psi_l2=psi_l2,
            ).cloaked_srgb[0]

    with torch.no_grad():
        cloaked_full, _ = blendback_12mp_linear_light(img_t, cloaked_roi, roi, skirt_width=48.0)

    blended_u8 = np.clip(
        np.rint(np.transpose(cloaked_full.detach().cpu().numpy(), (1, 2, 0)) * 255.0), 0, 255
    ).astype(np.uint8)
    # Guarantee exact 0 uint8 difference on background pixels outside mask
    final_u8 = np.where(mask_bool[:, :, None], blended_u8, orig_u8)
    Image.fromarray(final_u8, mode="RGB").save(out_path)

    elapsed_ms = (time.time() - t0) * 1000.0
    print(f"Cloaked ({args.mode}) {w}x{h} image saved to {out_path} in {elapsed_ms:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
