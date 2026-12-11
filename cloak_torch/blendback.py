"""Native 12 MP linear-light ROI extraction and zero-outside-leak blend-back."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F

from cloak_torch.color import linear_to_srgb, srgb_to_linear
from cloak_torch.spatial import raised_cosine_taper


@dataclass(frozen=True)
class FaceROI:
    """Aligned 512x512 face ROI and metadata for exact 12 MP linear-light blend-back."""

    aligned_512: Tensor  # (3, size, size)
    mask_512: Tensor  # (size, size) in [0, 1]
    signed_distance_512: Tensor  # (size, size) in pixels
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    crop_box: tuple[int, int, int, int]  # (y0, x0, y1, x1) in native full image
    orig_hw: tuple[int, int]
    full_mask: Tensor  # (H, W) in [0, 1]


def _fast_inward_distance_2d(mask: Tensor, *, max_dist_px: float) -> Tensor:
    """Compute approximate Euclidean inward distance (positive inside mask, <= 0 outside)."""
    h, w = mask.shape
    ds = max(1, int(math.ceil(max(h, w) / 256.0)))
    if ds > 1:
        small = F.interpolate(
            mask.unsqueeze(0).unsqueeze(0).float(),
            size=(max(8, h // ds), max(8, w // ds)),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    else:
        small = mask.float()

    inside = small > 0.5
    if not bool(torch.any(inside).item()):
        return torch.full((h, w), -1.0, dtype=torch.float32, device=mask.device)

    # Multi-pass 2D Chamfer distance transform inside small mask
    inf_val = float(small.shape[0] + small.shape[1]) * 2.0
    dist = torch.where(inside, torch.full_like(small, inf_val), torch.zeros_like(small))
    # Initialize boundary pixels adjacent to outside
    outside_f = (~inside).float().unsqueeze(0).unsqueeze(0)
    nbr4 = F.max_pool2d(outside_f, kernel_size=3, stride=1, padding=1)[0, 0] > 0.0
    dist = torch.where(inside & nbr4, torch.ones_like(dist), dist)

    n_iters = max(4, min(48, int(math.ceil(max_dist_px / float(ds))) + 2))
    diag = math.sqrt(2.0)
    for _ in range(n_iters):
        p = F.pad(dist.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0)[0, 0]
        orth = torch.minimum(
            torch.minimum(p[:-2, 1:-1], p[2:, 1:-1]),
            torch.minimum(p[1:-1, :-2], p[1:-1, 2:]),
        ) + 1.0
        diag_min = torch.minimum(
            torch.minimum(p[:-2, :-2], p[:-2, 2:]),
            torch.minimum(p[2:, :-2], p[2:, 2:]),
        ) + diag
        cand = torch.minimum(orth, diag_min)
        dist = torch.where(inside, torch.minimum(dist, cand), torch.zeros_like(dist))

    dist = dist * float(ds)
    if ds > 1:
        dist = F.interpolate(
            dist.unsqueeze(0).unsqueeze(0),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    return torch.where(mask > 0.5, torch.clamp(dist, min=1e-3), torch.full_like(dist, -1.0))


def extract_aligned_face_roi(
    image: Any,
    bbox: Sequence[float],
    mask: Any | None = None,
    *,
    size: int = 512,
    margin_ratio: float = 0.25,
) -> FaceROI:
    """Extract an aligned square face ROI from a native (e.g., 12 MP) portrait tensor."""
    img_t = image if isinstance(image, Tensor) else torch.as_tensor(image, dtype=torch.float32)
    if img_t.ndim == 3 and img_t.shape[-1] == 3 and img_t.shape[0] != 3:
        img_chw = img_t.permute(2, 0, 1).float()
    elif img_t.ndim == 3 and img_t.shape[0] == 3:
        img_chw = img_t.float()
    else:
        raise ValueError(f"Expected image shape (3, H, W) or (H, W, 3), got {tuple(img_t.shape)}")

    _, h, w = img_chw.shape
    if len(bbox) != 4:
        raise ValueError(f"Expected bbox=(x0, y0, x1, y1), got {bbox}")
    bx0, by0, bx1, by1 = (float(v) for v in bbox)
    bw = max(8.0, bx1 - bx0)
    bh = max(8.0, by1 - by0)
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    half_side = 0.5 * max(bw, bh) * (1.0 + 2.0 * margin_ratio)

    cy0 = max(0, int(math.floor(cy - half_side)))
    cx0 = max(0, int(math.floor(cx - half_side)))
    cy1 = min(h, int(math.ceil(cy + half_side)))
    cx1 = min(w, int(math.ceil(cx + half_side)))
    if cy1 <= cy0 + 4 or cx1 <= cx0 + 4:
        cy0, cx0, cy1, cx1 = 0, 0, h, w

    if mask is None:
        yy, xx = torch.meshgrid(
            torch.arange(h, dtype=torch.float32, device=img_chw.device),
            torch.arange(w, dtype=torch.float32, device=img_chw.device),
            indexing="ij",
        )
        full_mask = (((yy - cy) / (0.5 * bh)) ** 2 + ((xx - cx) / (0.5 * bw)) ** 2 <= 1.0).float()
    else:
        m_t = mask if isinstance(mask, Tensor) else torch.as_tensor(mask, dtype=torch.float32, device=img_chw.device)
        if m_t.ndim == 3 and m_t.shape[0] == 1:
            m_t = m_t[0]
        if m_t.shape != (h, w):
            raise ValueError(f"mask shape {tuple(m_t.shape)} must match image spatial shape {(h, w)}")
        full_mask = (m_t.float() > 0.5).float()

    crop_img = img_chw[:, cy0:cy1, cx0:cx1].unsqueeze(0)
    aligned = F.interpolate(crop_img, size=(size, size), mode="bicubic", align_corners=False, antialias=True)[0]
    aligned = torch.clamp(aligned, 0.0, 1.0)

    crop_mask = full_mask[cy0:cy1, cx0:cx1].unsqueeze(0).unsqueeze(0)
    mask_512 = F.interpolate(crop_mask, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    sd_512 = _fast_inward_distance_2d(mask_512 > 0.5, max_dist_px=48.0)

    return FaceROI(
        aligned_512=aligned,
        mask_512=mask_512,
        signed_distance_512=sd_512,
        bbox=(bx0, by0, bx1, by1),
        crop_box=(cy0, cx0, cy1, cx1),
        orig_hw=(h, w),
        full_mask=full_mask,
    )


def blendback_12mp_linear_light(
    full_image: Any,
    cloaked_roi: Any,
    roi: FaceROI,
    *,
    skirt_width: float = 48.0,
) -> tuple[Tensor, Tensor]:
    """Blend cloaked 512x512 ROI perturbation back into native 12 MP portrait in linear light.

    Guarantees exact ``0.0`` difference everywhere ``roi.full_mask == 0`` (outside the
    48 px raised-cosine face/neck mask).
    """
    full_t = full_image if isinstance(full_image, Tensor) else torch.as_tensor(full_image, dtype=torch.float32)
    is_hwc = full_t.ndim == 3 and full_t.shape[-1] == 3 and full_t.shape[0] != 3
    full_chw = full_t.permute(2, 0, 1).float() if is_hwc else full_t.float()
    h, w = full_chw.shape[-2:]

    cloak_t = cloaked_roi if isinstance(cloaked_roi, Tensor) else torch.as_tensor(cloaked_roi, dtype=torch.float32, device=full_chw.device)
    if cloak_t.ndim == 4:
        cloak_t = cloak_t[0]
    if cloak_t.ndim == 3 and cloak_t.shape[-1] == 3 and cloak_t.shape[0] != 3:
        cloak_chw = cloak_t.permute(2, 0, 1).float()
    else:
        cloak_chw = cloak_t.float()

    orig_roi_chw = roi.aligned_512.to(device=full_chw.device, dtype=torch.float32)
    if cloak_chw.shape != orig_roi_chw.shape:
        cloak_chw = F.interpolate(
            cloak_chw.unsqueeze(0), size=orig_roi_chw.shape[-2:], mode="bicubic", align_corners=False
        )[0]

    with torch.amp.autocast(device_type=full_chw.device.type, enabled=False):
        delta_roi_lin = srgb_to_linear(torch.clamp(cloak_chw, 0.0, 1.0).permute(1, 2, 0)) - srgb_to_linear(
            torch.clamp(orig_roi_chw, 0.0, 1.0).permute(1, 2, 0)
        )  # (S, S, 3)

        cy0, cx0, cy1, cx1 = roi.crop_box
        ch, cw = cy1 - cy0, cx1 - cx0
        delta_crop_chw = F.interpolate(
            delta_roi_lin.permute(2, 0, 1).unsqueeze(0),
            size=(ch, cw),
            mode="bilinear",
            align_corners=False,
        )[0]  # (3, ch, cw)

        crop_mask = roi.full_mask[cy0:cy1, cx0:cx1].to(device=full_chw.device, dtype=torch.float32)
        sd_crop = _fast_inward_distance_2d(crop_mask > 0.5, max_dist_px=skirt_width)
        taper_crop = raised_cosine_taper(sd_crop, skirt_width=skirt_width).float()
        taper_crop = torch.where(crop_mask > 0.5, taper_crop, torch.zeros_like(taper_crop))

        full_crop_lin = srgb_to_linear(torch.clamp(full_chw[:, cy0:cy1, cx0:cx1], 0.0, 1.0).permute(1, 2, 0))
        blended_crop_lin = torch.clamp(
            full_crop_lin + taper_crop.unsqueeze(-1) * delta_crop_chw.permute(1, 2, 0), 0.0, 1.0
        )
        blended_crop_srgb = linear_to_srgb(blended_crop_lin, clip=True).permute(2, 0, 1)

        # Preserve exact original pixels outside strict mask support (0.0 diff outside 48 px F_geo)
        strict_crop_srgb = torch.where(
            taper_crop.unsqueeze(0) > 0.0,
            blended_crop_srgb,
            full_chw[:, cy0:cy1, cx0:cx1],
        )

        out_chw = full_chw.clone()
        out_chw[:, cy0:cy1, cx0:cx1] = strict_crop_srgb

        alpha_mask = torch.zeros((h, w), dtype=torch.float32, device=full_chw.device)
        alpha_mask[cy0:cy1, cx0:cx1] = taper_crop

    out = out_chw.permute(1, 2, 0) if is_hwc else out_chw
    return out.to(dtype=full_t.dtype), alpha_mask
