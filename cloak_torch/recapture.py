"""Differentiable PyTorch Phone-Camera-of-Screen Recapture EoT (3 Global-Local Views) & MTF Analysis.

Ports ``cloak.recapture`` into differentiable PyTorch:
  Perspective Tilt (+/-8 deg)
    -> Defocus PSF (sigma in [0.8, 1.8], Formula 06)
    -> Screen Moire Interference
    -> AWB / Gamma (in [0.85, 1.15])
    -> Differentiable Bicubic Resize (scale in [0.35, 1.0], Formula 07)
    -> Real Pillow JPEG Compression (Q in [55, 95]) via Straight-Through Estimator (STE)
    -> FreqPure-38 Low-Pass Purifier (cutoff = 38 cyc/img)

Supports `(B, 3, H, W)`, `(3, H, W)`, and `(H, W, 3)` tensors with finite autograd
gradients across the entire chain.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import Tensor
import torch.nn.functional as F

from cloak_torch.color import rgb_to_iso, srgb_to_linear
from cloak_torch.compositor import bandpass_filter_cycles, frequency_radius_cycles
from cloak_torch.metrics import cosine_similarity
from cloak_torch.psychophysics import (
    angular_spatial_frequency_cpd,
    stelacsf_sensitivity,
    subtended_visual_angle_deg,
)
from cloak_torch.spatial import gaussian_optical_mtf, gaussian_smooth_2d, is_alias_free


@dataclass(frozen=True)
class RecaptureParams:
    """Parameters for a single deterministic pass of the phone-recapture channel."""

    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0
    defocus_sigma: float = 1.35
    moire_amplitude: float = 0.0
    moire_cycles: float = 42.0
    moire_angle_deg: float = 18.0
    moire_phase: float = 0.0
    awb_gains: tuple[float, float, float] = (1.04, 1.00, 0.96)
    gamma: float = 1.05
    resize_scale: float = 0.5
    jpeg_quality: int = 65
    jpeg_subsampling: int = 2
    freqpure_cutoff: float = 38.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tilt_x_deg) and math.isfinite(self.tilt_y_deg)):
            raise ValueError("tilt_x_deg and tilt_y_deg must be finite.")
        if abs(self.tilt_x_deg) > 45.0 or abs(self.tilt_y_deg) > 45.0:
            raise ValueError("Perspective tilt angles must lie within [-45, 45] deg.")
        if not math.isfinite(self.defocus_sigma) or self.defocus_sigma < 0.0:
            raise ValueError(f"defocus_sigma must be finite and >= 0, got {self.defocus_sigma}")
        if not math.isfinite(self.moire_amplitude) or self.moire_amplitude < 0.0:
            raise ValueError(f"moire_amplitude must be finite and >= 0, got {self.moire_amplitude}")
        if not math.isfinite(self.moire_cycles) or self.moire_cycles <= 0.0:
            raise ValueError(f"moire_cycles must be finite and > 0, got {self.moire_cycles}")
        if not (math.isfinite(self.moire_angle_deg) and math.isfinite(self.moire_phase)):
            raise ValueError("moire_angle_deg and moire_phase must be finite.")
        if len(self.awb_gains) != 3 or any(
            (not math.isfinite(g) or g <= 0.0) for g in self.awb_gains
        ):
            raise ValueError(f"awb_gains must be 3 finite positive floats, got {self.awb_gains}")
        if not math.isfinite(self.gamma) or self.gamma <= 0.0:
            raise ValueError(f"gamma must be finite and > 0, got {self.gamma}")
        if not math.isfinite(self.resize_scale) or not (0.05 <= self.resize_scale <= 2.0):
            raise ValueError(f"resize_scale must lie in [0.05, 2.0], got {self.resize_scale}")
        if (
            isinstance(self.jpeg_quality, bool)
            or not isinstance(self.jpeg_quality, int)
            or not (1 <= self.jpeg_quality <= 100)
        ):
            raise ValueError(f"jpeg_quality must be an int in [1, 100], got {self.jpeg_quality}")
        if isinstance(self.jpeg_subsampling, bool) or self.jpeg_subsampling not in (0, 1, 2):
            raise ValueError(f"jpeg_subsampling must be 0, 1, or 2, got {self.jpeg_subsampling}")
        if not math.isfinite(self.freqpure_cutoff) or self.freqpure_cutoff <= 0.0:
            raise ValueError(f"freqpure_cutoff must be finite and > 0, got {self.freqpure_cutoff}")

    @classmethod
    def gate9_canonical(cls) -> RecaptureParams:
        """Canonical Gate 9 recapture test chain: Defocus 1.35 -> Gamma/AWB -> 0.5x -> JPEG-65 -> FreqPure-38."""
        return cls(
            tilt_x_deg=0.0,
            tilt_y_deg=0.0,
            defocus_sigma=1.35,
            moire_amplitude=0.0,
            awb_gains=(1.04, 1.00, 0.96),
            gamma=1.05,
            resize_scale=0.5,
            jpeg_quality=65,
            jpeg_subsampling=2,
            freqpure_cutoff=38.0,
        )

    @classmethod
    def sample_random(
        cls,
        rng: np.random.Generator | None = None,
        *,
        curriculum_phase: str = "full",
    ) -> RecaptureParams:
        """Sample phone-camera-of-screen recapture EoT parameters for Stage 2/3 curricula."""
        gen = rng if rng is not None else np.random.default_rng()
        if curriculum_phase == "mild":
            return cls(
                tilt_x_deg=float(gen.uniform(-2.0, 2.0)),
                tilt_y_deg=float(gen.uniform(-2.0, 2.0)),
                defocus_sigma=float(gen.uniform(0.0, 0.5)),
                moire_amplitude=0.0,
                awb_gains=(1.0, 1.0, 1.0),
                gamma=float(gen.uniform(0.95, 1.05)),
                resize_scale=float(gen.uniform(0.65, 1.0)),
                jpeg_quality=int(gen.integers(75, 96)),
                jpeg_subsampling=2,
                freqpure_cutoff=64.0,
            )
        if curriculum_phase == "purification":
            return cls(
                tilt_x_deg=float(gen.uniform(-4.0, 4.0)),
                tilt_y_deg=float(gen.uniform(-4.0, 4.0)),
                defocus_sigma=float(gen.uniform(0.5, 1.2)),
                moire_amplitude=float(gen.uniform(0.0, 0.005)),
                awb_gains=(
                    float(gen.uniform(0.92, 1.08)),
                    float(gen.uniform(0.95, 1.05)),
                    float(gen.uniform(0.92, 1.08)),
                ),
                gamma=float(gen.uniform(0.90, 1.10)),
                resize_scale=float(gen.uniform(0.50, 0.85)),
                jpeg_quality=int(gen.integers(65, 86)),
                jpeg_subsampling=2,
                freqpure_cutoff=42.0,
            )
        return cls(
            tilt_x_deg=float(gen.uniform(-8.0, 8.0)),
            tilt_y_deg=float(gen.uniform(-8.0, 8.0)),
            defocus_sigma=float(gen.uniform(0.8, 1.8)),
            moire_amplitude=float(gen.uniform(0.002, 0.012)),
            moire_cycles=float(gen.uniform(36.0, 64.0)),
            moire_angle_deg=float(gen.uniform(0.0, 180.0)),
            moire_phase=float(gen.uniform(0.0, 2.0 * math.pi)),
            awb_gains=(
                float(gen.uniform(0.85, 1.15)),
                float(gen.uniform(0.92, 1.08)),
                float(gen.uniform(0.85, 1.15)),
            ),
            gamma=float(gen.uniform(0.85, 1.15)),
            resize_scale=float(gen.uniform(0.35, 1.0)),
            jpeg_quality=int(gen.integers(55, 96)),
            jpeg_subsampling=2,
            freqpure_cutoff=38.0,
        )


@dataclass(frozen=True)
class RecaptureViews:
    """3-View Global-Local Phone-Recapture EoT bundle (Global + 2 Local Crops 65-90%)."""

    global_view: Tensor
    local_crop_a: Tensor
    local_crop_b: Tensor
    crop_boxes: tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
    params: RecaptureParams


@dataclass(frozen=True)
class RecaptureRetentionReport:
    """Gate 9 recapture cosine retention telemetry for L2 [4..12] and L1 [12..24]."""

    l2_cosine_band: float
    l1_cosine_band: float
    l2_cosine_full_iso: float
    l1_cosine_full_iso: float


def _to_bchw(img: Any) -> tuple[Tensor, str]:
    t = img if isinstance(img, Tensor) else torch.as_tensor(img, dtype=torch.float32)
    if not t.is_floating_point():
        t = t.to(dtype=torch.float32)
    if t.ndim == 4 and t.shape[1] == 3:
        return t, "bchw"
    if t.ndim == 4 and t.shape[-1] == 3:
        return t.permute(0, 3, 1, 2), "bhwc"
    if t.ndim == 3 and t.shape[0] == 3 and t.shape[2] != 3:
        return t.unsqueeze(0), "chw"
    if t.ndim == 3 and t.shape[-1] == 3:
        return t.permute(2, 0, 1).unsqueeze(0), "hwc"
    raise ValueError(f"Expected image shape (B,3,H,W), (3,H,W), or (H,W,3), got {tuple(t.shape)}")


def _from_bchw(bchw: Tensor, layout: str) -> Tensor:
    if layout == "bchw":
        return bchw
    if layout == "bhwc":
        return bchw.permute(0, 2, 3, 1)
    if layout == "chw":
        return bchw[0]
    if layout == "hwc":
        return bchw[0].permute(1, 2, 0)
    return bchw


def apply_perspective_tilt(
    srgb_image: Any,
    tilt_x_deg: float,
    tilt_y_deg: float,
    *,
    focal_length: float = 2.5,
) -> Tensor:
    """Apply differentiable 3D planar camera perspective tilt (pitch/yaw in degrees)."""
    if focal_length <= 0.0 or not math.isfinite(focal_length):
        raise ValueError(f"focal_length must be finite and > 0, got {focal_length}")
    img_bchw, layout = _to_bchw(srgb_image)
    if tilt_x_deg == 0.0 and tilt_y_deg == 0.0:
        return _from_bchw(img_bchw.clone(), layout)

    bs, _, h, w = img_bchw.shape
    work_dtype = torch.float64 if img_bchw.dtype == torch.float64 else torch.float32
    dev = img_bchw.device

    yn = torch.linspace(-1.0, 1.0, h, dtype=work_dtype, device=dev)
    xn = torch.linspace(-1.0, 1.0, w, dtype=work_dtype, device=dev)
    yy, xx = torch.meshgrid(yn, xn, indexing="ij")

    rx = math.radians(tilt_x_deg)
    ry = math.radians(tilt_y_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    r_mat = torch.tensor(
        [
            [cx, sx * sy, sx * cy],
            [0.0, cy, -sy],
            [-sx, cx * sy, cx * cy],
        ],
        dtype=work_dtype,
        device=dev,
    )
    denom = r_mat[2, 0] * xx + r_mat[2, 1] * yy + focal_length * r_mat[2, 2]
    denom = torch.where(torch.abs(denom) < 1e-6, torch.full_like(denom, 1e-6), denom)
    src_xn = focal_length * (r_mat[0, 0] * xx + r_mat[0, 1] * yy) / denom
    src_yn = focal_length * (r_mat[1, 0] * xx + r_mat[1, 1] * yy) / denom

    grid = torch.stack([src_xn, src_yn], dim=-1).unsqueeze(0).expand(bs, -1, -1, -1)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        warped = F.grid_sample(
            img_bchw.to(dtype=work_dtype),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
    out = torch.clamp(warped, 0.0, 1.0).to(dtype=img_bchw.dtype)
    return _from_bchw(out, layout)


perspective_tilt = apply_perspective_tilt


def apply_defocus_psf(srgb_image: Any, defocus_sigma: float) -> Tensor:
    """Apply differentiable 2D Gaussian defocus PSF (Formula 06)."""
    if defocus_sigma < 0.0 or not math.isfinite(defocus_sigma):
        raise ValueError(f"defocus_sigma must be finite and >= 0, got {defocus_sigma}")
    img_bchw, layout = _to_bchw(srgb_image)
    if defocus_sigma == 0.0:
        return _from_bchw(img_bchw.clone(), layout)
    work_dtype = torch.float64 if img_bchw.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=img_bchw.device.type, enabled=False):
        smoothed = gaussian_smooth_2d(img_bchw.to(dtype=work_dtype), defocus_sigma)
    out = torch.clamp(smoothed, 0.0, 1.0).to(dtype=img_bchw.dtype)
    return _from_bchw(out, layout)


def apply_screen_moire(
    srgb_image: Any,
    *,
    amplitude: float = 0.008,
    freq_cycles: float = 42.0,
    angle_deg: float = 18.0,
    phase: float = 0.0,
) -> Tensor:
    """Add synthetic display-sensor beat Moire interference pattern."""
    img_bchw, layout = _to_bchw(srgb_image)
    if amplitude == 0.0:
        return _from_bchw(img_bchw.clone(), layout)
    _, _, h, w = img_bchw.shape
    dtype = img_bchw.dtype if img_bchw.dtype in (torch.float32, torch.float64) else torch.float32
    dev = img_bchw.device
    y = torch.arange(h, dtype=dtype, device=dev) / float(h)
    x = torch.arange(w, dtype=dtype, device=dev) / float(w)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    th = math.radians(angle_deg)
    u = xx * math.cos(th) + yy * math.sin(th)
    v = -xx * math.sin(th) + yy * math.cos(th)
    offsets = torch.tensor([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=dtype, device=dev)
    wave = torch.cos(2.0 * math.pi * freq_cycles * u.unsqueeze(0) + phase + offsets.reshape(3, 1, 1))
    beat = 0.5 * (1.0 + torch.cos(2.0 * math.pi * (0.25 * freq_cycles) * v)).unsqueeze(0)
    out = torch.clamp(img_bchw.to(dtype=dtype) + amplitude * (wave * beat).unsqueeze(0), 0.0, 1.0).to(
        dtype=img_bchw.dtype
    )
    return _from_bchw(out, layout)


def apply_awb_gamma(
    srgb_image: Any,
    *,
    awb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
    gamma: float = 1.0,
) -> Tensor:
    """Apply camera Auto-White-Balance gains and power-law gamma tone curve in [0, 1]."""
    img_bchw, layout = _to_bchw(srgb_image)
    gains = torch.tensor(awb_gains, dtype=img_bchw.dtype, device=img_bchw.device).reshape(1, 3, 1, 1)
    safe = torch.clamp(img_bchw, 1e-6, 1.0)
    out = torch.clamp(torch.pow(safe, gamma) * gains, 0.0, 1.0)
    return _from_bchw(out, layout)


def apply_resize_and_jpeg(
    srgb_image: Any,
    *,
    resize_scale: float = 0.5,
    jpeg_quality: int = 65,
    subsampling: int = 2,
    restore_size: bool = True,
) -> Tensor:
    """Differentiable bicubic resize + real Pillow JPEG round-trip via Straight-Through Estimator."""
    img_bchw, layout = _to_bchw(srgb_image)
    bs, _, h, w = img_bchw.shape
    new_h = max(8, int(round(h * resize_scale)))
    new_w = max(8, int(round(w * resize_scale)))

    work_dtype = torch.float64 if img_bchw.dtype == torch.float64 else torch.float32
    dev = img_bchw.device
    x_clamped = torch.clamp(img_bchw.to(dtype=work_dtype), 0.0, 1.0)

    if (new_h, new_w) != (h, w):
        x_down = torch.clamp(
            F.interpolate(x_clamped, size=(new_h, new_w), mode="bicubic", align_corners=False, antialias=True),
            0.0,
            1.0,
        )
    else:
        x_down = x_clamped

    # Real Pillow JPEG round-trip (non-differentiable codec)
    with torch.no_grad():
        jpeg_list: list[Tensor] = []
        down_np = np.round(x_down.detach().cpu().numpy() * 255.0).astype(np.uint8)
        for b in range(bs):
            hwc_u8 = np.transpose(down_np[b], (1, 2, 0))
            pil_img = Image.fromarray(hwc_u8, mode="RGB")
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=int(jpeg_quality), subsampling=int(subsampling))
            buf.seek(0)
            with Image.open(buf) as decoded:
                arr = np.asarray(decoded.convert("RGB"), dtype=np.float32) / 255.0
            t_b = torch.from_numpy(np.transpose(arr, (2, 0, 1))).to(device=dev, dtype=work_dtype)
            jpeg_list.append(t_b)
        jpeg_down = torch.stack(jpeg_list, dim=0)

    # Straight-Through Estimator preserves exact JPEG forward output and continuous bicubic backward grads
    x_down_ste = x_down + (jpeg_down - x_down).detach()
    if restore_size and (new_h, new_w) != (h, w):
        out = torch.clamp(
            F.interpolate(x_down_ste, size=(h, w), mode="bicubic", align_corners=False, antialias=True),
            0.0,
            1.0,
        )
    else:
        out = x_down_ste
    return _from_bchw(out.to(dtype=img_bchw.dtype), layout)


def apply_freqpure(
    srgb_image: Any,
    *,
    cutoff_cycles: float = 38.0,
) -> Tensor:
    """Apply differentiable FreqPure spectral low-pass purifier retaining <= cutoff_cycles."""
    if cutoff_cycles <= 0.0 or not math.isfinite(cutoff_cycles):
        raise ValueError(f"cutoff_cycles must be finite and > 0, got {cutoff_cycles}")
    img_bchw, layout = _to_bchw(srgb_image)
    _, _, h, w = img_bchw.shape
    work_dtype = torch.float64 if img_bchw.dtype == torch.float64 else torch.float32
    dev = img_bchw.device

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        fr = frequency_radius_cycles(h, w, dtype=work_dtype, device=dev)
        mask = (fr <= cutoff_cycles).reshape(1, 1, h, w)
        spec = torch.fft.fft2(img_bchw.to(dtype=work_dtype), dim=(-2, -1)) * mask
        out = torch.clamp(torch.fft.ifft2(spec, dim=(-2, -1)).real, 0.0, 1.0)
    return _from_bchw(out.to(dtype=img_bchw.dtype), layout)


def phone_recapture_chain(
    srgb_image: Any,
    params: RecaptureParams = RecaptureParams.gate9_canonical(),
) -> Tensor:
    """Run the full differentiable Phone-Camera-of-Screen Recapture Chain."""
    img_bchw, layout = _to_bchw(srgb_image)
    if not bool(torch.all(torch.isfinite(img_bchw)).item()):
        raise ValueError("srgb_image must contain finite values.")
    out = torch.clamp(img_bchw, 0.0, 1.0)
    out = apply_perspective_tilt(out, params.tilt_x_deg, params.tilt_y_deg)
    if params.defocus_sigma > 0.0:
        out = apply_defocus_psf(out, params.defocus_sigma)
    if params.moire_amplitude > 0.0:
        out = apply_screen_moire(
            out,
            amplitude=params.moire_amplitude,
            freq_cycles=params.moire_cycles,
            angle_deg=params.moire_angle_deg,
            phase=params.moire_phase,
        )
    out = apply_awb_gamma(out, awb_gains=params.awb_gains, gamma=params.gamma)
    out = apply_resize_and_jpeg(
        out,
        resize_scale=params.resize_scale,
        jpeg_quality=params.jpeg_quality,
        subsampling=params.jpeg_subsampling,
        restore_size=True,
    )
    out = apply_freqpure(out, cutoff_cycles=params.freqpure_cutoff)
    return _from_bchw(out, layout)


def sample_recapture_eot_views(
    srgb_image: Any,
    *,
    rng: np.random.Generator | None = None,
    params: RecaptureParams | None = None,
    crop_scale_range: tuple[float, float] = (0.65, 0.90),
) -> RecaptureViews:
    """Generate 3 Global-Local Phone-Recapture EoT views (Global + Local Crop A & B in 65-90%)."""
    img_bchw, layout = _to_bchw(srgb_image)
    gen = rng if rng is not None else np.random.default_rng()
    rec_params = params if params is not None else RecaptureParams.sample_random(gen)
    global_bchw = phone_recapture_chain(img_bchw, rec_params)

    _, _, h, w = global_bchw.shape
    lo, hi = crop_scale_range
    if not (0.1 <= lo <= hi <= 1.0):
        raise ValueError(f"Invalid crop_scale_range {crop_scale_range}")

    boxes: list[tuple[int, int, int, int]] = []
    crops: list[Tensor] = []
    work_dtype = torch.float64 if global_bchw.dtype == torch.float64 else torch.float32
    for _ in range(2):
        scale = float(gen.uniform(lo, hi))
        ch = max(4, min(h, int(round(h * scale))))
        cw = max(4, min(w, int(round(w * scale))))
        y0 = int(gen.integers(0, h - ch + 1)) if h > ch else 0
        x0 = int(gen.integers(0, w - cw + 1)) if w > cw else 0
        box = (y0, x0, y0 + ch, x0 + cw)
        boxes.append(box)
        sub = global_bchw[:, :, y0 : y0 + ch, x0 : x0 + cw].to(dtype=work_dtype)
        resized = torch.clamp(
            F.interpolate(sub, size=(h, w), mode="bicubic", align_corners=False, antialias=True),
            0.0,
            1.0,
        ).to(dtype=global_bchw.dtype)
        crops.append(_from_bchw(resized, layout))

    return RecaptureViews(
        global_view=_from_bchw(global_bchw, layout),
        local_crop_a=crops[0],
        local_crop_b=crops[1],
        crop_boxes=(boxes[0], boxes[1]),
        params=rec_params,
    )


def recapture_band_cosine_retention(
    clean_srgb: Any,
    cloaked_srgb: Any,
    orig_l2_lum_lin: Any,
    orig_l1_chroma_lin: Any,
    *,
    x_l2_srgb: Any | None = None,
    params: RecaptureParams = RecaptureParams.gate9_canonical(),
    l2_band_cycles: tuple[float, float] = (4.0, 12.0),
    l1_band_cycles: tuple[float, float] = (12.0, 24.0),
) -> RecaptureRetentionReport:
    """Measure L2 [4..12] luminance and L1 [12..24] chroma cosine retention through recapture."""
    with torch.no_grad():
        c_bchw, _ = _to_bchw(clean_srgb)
        k_bchw, _ = _to_bchw(cloaked_srgb)
        rec_clean = phone_recapture_chain(c_bchw[0], params).permute(1, 2, 0)
        rec_cloak = phone_recapture_chain(k_bchw[0], params).permute(1, 2, 0)

        diff_l2_lin = srgb_to_linear(rec_cloak) - srgb_to_linear(rec_clean)
        diff_l2_iso = rgb_to_iso(diff_l2_lin)
        if x_l2_srgb is not None:
            l2_bchw, _ = _to_bchw(x_l2_srgb)
            rec_l2_ref = phone_recapture_chain(l2_bchw[0], params).permute(1, 2, 0)
            diff_l1_lin = srgb_to_linear(rec_cloak) - srgb_to_linear(rec_l2_ref)
            diff_l1_iso = rgb_to_iso(diff_l1_lin)
        else:
            diff_l1_iso = diff_l2_iso

        def _hwc_lin(t: Any) -> Tensor:
            arr, _ = _to_bchw(t)
            return arr[0].permute(1, 2, 0).to(dtype=diff_l2_iso.dtype, device=diff_l2_iso.device)

        orig_l2_iso = rgb_to_iso(_hwc_lin(orig_l2_lum_lin))[..., 0]
        orig_l1_iso = rgb_to_iso(_hwc_lin(orig_l1_chroma_lin))[..., 1:]

        rec_l2_full = diff_l2_iso[..., 0]
        rec_l1_full = diff_l1_iso[..., 1:]

        rec_l2_bp = bandpass_filter_cycles(
            rec_l2_full, l2_band_cycles[0], l2_band_cycles[1], normalize_std=False, spatial_dims=(0, 1)
        )
        orig_l2_bp = bandpass_filter_cycles(
            orig_l2_iso, l2_band_cycles[0], l2_band_cycles[1], normalize_std=False, spatial_dims=(0, 1)
        )
        rec_l1_bp = bandpass_filter_cycles(
            rec_l1_full, l1_band_cycles[0], l1_band_cycles[1], normalize_std=False, spatial_dims=(0, 1)
        )
        orig_l1_bp = bandpass_filter_cycles(
            orig_l1_iso, l1_band_cycles[0], l1_band_cycles[1], normalize_std=False, spatial_dims=(0, 1)
        )

        return RecaptureRetentionReport(
            l2_cosine_band=float(cosine_similarity(rec_l2_bp.reshape(-1), orig_l2_bp.reshape(-1), eps=1e-12).item()),
            l1_cosine_band=float(cosine_similarity(rec_l1_bp.reshape(-1), orig_l1_bp.reshape(-1), eps=1e-12).item()),
            l2_cosine_full_iso=float(cosine_similarity(rec_l2_full.reshape(-1), orig_l2_iso.reshape(-1), eps=1e-12).item()),
            l1_cosine_full_iso=float(cosine_similarity(rec_l1_full.reshape(-1), orig_l1_iso.reshape(-1), eps=1e-12).item()),
        )


def recapture_mtf_profile(
    freq_cycles: Any,
    image_width: int,
    *,
    defocus_sigma: float = 1.35,
    resize_scale: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Compute analytical linear optical Gaussian MTF and Nyquist alias-free indicator (Formulas 06, 07)."""
    if image_width <= 0:
        raise ValueError(f"image_width must be positive, got {image_width}")
    f_t = freq_cycles if isinstance(freq_cycles, Tensor) else torch.as_tensor(freq_cycles, dtype=torch.float64)
    f_in = f_t / float(image_width)
    mtf = gaussian_optical_mtf(f_in, defocus_sigma, vector=False)
    alias_free = is_alias_free(f_in, resize_scale)
    return mtf, alias_free


def metameric_efficiency_ratio(
    freq_cycles: Any,
    image_width: int,
    *,
    defocus_sigma: float = 1.35,
    display_width_cm: float = 15.0,
    viewing_distance_cm: float = 45.0,
    adapting_luminance_cd_m2: float = 100.0,
    chromatic_attenuation: float = 0.25,
) -> Tensor:
    """Compute Metameric Efficiency Ratio: recapture optical MTF / HVS sensitivity."""
    if chromatic_attenuation <= 0.0 or not math.isfinite(chromatic_attenuation):
        raise ValueError("chromatic_attenuation must be finite and positive.")
    k = freq_cycles if isinstance(freq_cycles, Tensor) else torch.as_tensor(freq_cycles, dtype=torch.float64)
    mtf = gaussian_optical_mtf(k / float(image_width), defocus_sigma, vector=False)
    theta_deg = float(subtended_visual_angle_deg(display_width_cm, viewing_distance_cm).item())
    f_cpd = torch.clamp(angular_spatial_frequency_cpd(k, display_width_cm, viewing_distance_cm), min=0.05)
    area_deg2 = theta_deg * theta_deg
    s_lum = stelacsf_sensitivity(
        f_cpd, 0.0, adapting_luminance_cd_m2, area_deg2, eccentricity=0.0, theta=0.0
    )
    s_chroma = chromatic_attenuation * s_lum * torch.exp(-0.18 * f_cpd)
    return mtf / torch.clamp(s_chroma, min=1e-12)
