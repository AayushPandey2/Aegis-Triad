"""Aegis-Triad v5.1 Phone-Camera-of-Screen Recapture EoT (3 Global-Local Views) & MTF Analysis.

Implements the physical phone-camera-of-screen recapture channel:
  Perspective Tilt (+/-8 deg)
    -> Defocus PSF (sigma in [0.8, 1.8], Formula 06)
    -> Screen Moire Interference
    -> AWB / Gamma (in [0.85, 1.15])
    -> Antialiased Resize (scale in [0.35, 1.0], Formula 07)
    -> Real Pillow JPEG Compression (Q in [55, 95])
    -> FreqPure-38 Low-Pass Purifier (cutoff = 38 cyc/img)

Plus 3-View Global-Local EoT (Global + Local Crop A [65-90%] + Local Crop B [65-90%]),
band-specific recapture cosine retention telemetry (Gate 9), and analytical MTF /
Metameric Efficiency Ratio (Formulas 06, 07, 18, 43).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import numpy as np
from numpy.typing import ArrayLike, NDArray
from PIL import Image

from cloak.color import rgb_to_iso, srgb_to_linear
from cloak.compositor import bandpass_filter_cycles, frequency_radius_cycles
from cloak.geometry import sample_grid_bilinear
from cloak.metrics import cosine_similarity
from cloak.psychophysics import (
    angular_spatial_frequency_cpd,
    stelacsf_sensitivity,
    subtended_visual_angle_deg,
)
from cloak.spatial import gaussian_optical_mtf, gaussian_smooth_2d, is_alias_free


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
    def sample_random(cls, rng: np.random.Generator | None = None) -> RecaptureParams:
        """Sample realistic phone-camera-of-screen recapture EoT parameters."""
        gen = rng if rng is not None else np.random.default_rng()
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

    global_view: NDArray[np.float64]  # (H, W, 3)
    local_crop_a: NDArray[np.float64]  # (H, W, 3)
    local_crop_b: NDArray[np.float64]  # (H, W, 3)
    crop_boxes: tuple[tuple[int, int, int, int], tuple[int, int, int, int]]  # (y0, x0, y1, x1)
    params: RecaptureParams


@dataclass(frozen=True)
class RecaptureRetentionReport:
    """Gate 9 recapture cosine retention telemetry for L2 [4..12] and L1 [12..24]."""

    l2_cosine_band: float
    l1_cosine_band: float
    l2_cosine_full_iso: float
    l1_cosine_full_iso: float


def perspective_tilt(
    srgb_image: ArrayLike,
    tilt_x_deg: float,
    tilt_y_deg: float,
    *,
    focal_length: float = 2.5,
) -> NDArray[np.float64]:
    """Apply a 3D planar camera perspective tilt (pitch/yaw in degrees) via bilinear sampling."""
    img = np.asarray(srgb_image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {img.shape}")
    if focal_length <= 0.0 or not math.isfinite(focal_length):
        raise ValueError(f"focal_length must be finite and > 0, got {focal_length}")
    if tilt_x_deg == 0.0 and tilt_y_deg == 0.0:
        return img.copy()

    h, w, _ = img.shape
    yn = np.linspace(-1.0, 1.0, h, dtype=np.float64)
    xn = np.linspace(-1.0, 1.0, w, dtype=np.float64)
    yy, xx = np.meshgrid(yn, xn, indexing="ij")

    rx = math.radians(tilt_x_deg)
    ry = math.radians(tilt_y_deg)
    # 3D rotation of image plane: R = R_y(rx) @ R_x(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    r_mat = np.array(
        [
            [cx, sx * sy, sx * cy],
            [0.0, cy, -sy],
            [-sx, cx * sy, cx * cy],
        ],
        dtype=np.float64,
    )
    # Inverse planar homography mapping destination normalized (x, y) back to source plane
    denom = r_mat[2, 0] * xx + r_mat[2, 1] * yy + focal_length * r_mat[2, 2]
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    src_xn = focal_length * (r_mat[0, 0] * xx + r_mat[0, 1] * yy) / denom
    src_yn = focal_length * (r_mat[1, 0] * xx + r_mat[1, 1] * yy) / denom

    src_y = (src_yn + 1.0) * (0.5 * (h - 1))
    src_x = (src_xn + 1.0) * (0.5 * (w - 1))
    ch_first = np.moveaxis(img, -1, 0)
    sampled = sample_grid_bilinear(ch_first, np.stack([src_y, src_x], axis=0), border_mode="clamp")
    return np.clip(np.moveaxis(sampled, 0, -1), 0.0, 1.0)


def apply_screen_moire(
    srgb_image: ArrayLike,
    *,
    amplitude: float = 0.008,
    freq_cycles: float = 42.0,
    angle_deg: float = 18.0,
    phase: float = 0.0,
) -> NDArray[np.float64]:
    """Add synthetic display-sensor beat Moire interference pattern."""
    img = np.asarray(srgb_image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {img.shape}")
    if amplitude == 0.0:
        return img.copy()
    h, w, _ = img.shape
    y = np.arange(h, dtype=np.float64) / float(h)
    x = np.arange(w, dtype=np.float64) / float(w)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    th = math.radians(angle_deg)
    u = xx * math.cos(th) + yy * math.sin(th)
    v = -xx * math.sin(th) + yy * math.cos(th)
    # RGB subpixel phase-shifted sinusoidal beat pattern
    offsets = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=np.float64)
    wave = np.cos(2.0 * math.pi * freq_cycles * u[:, :, None] + phase + offsets[None, None, :])
    beat = 0.5 * (1.0 + np.cos(2.0 * math.pi * (0.25 * freq_cycles) * v))[:, :, None]
    return np.clip(img + amplitude * wave * beat, 0.0, 1.0)


def apply_awb_gamma(
    srgb_image: ArrayLike,
    *,
    awb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
    gamma: float = 1.0,
) -> NDArray[np.float64]:
    """Apply camera Auto-White-Balance gains and power-law gamma tone curve in [0, 1]."""
    img = np.clip(np.asarray(srgb_image, dtype=np.float64), 0.0, 1.0)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {img.shape}")
    gains = np.asarray(awb_gains, dtype=np.float64).reshape(1, 1, 3)
    return np.clip(np.power(img, gamma) * gains, 0.0, 1.0)


def apply_resize_and_jpeg(
    srgb_image: ArrayLike,
    *,
    resize_scale: float = 0.5,
    jpeg_quality: int = 65,
    subsampling: int = 2,
    restore_size: bool = True,
) -> NDArray[np.float64]:
    """Apply real Pillow antialiased resize and genuine JPEG encode/decode round-trip."""
    img = np.clip(np.asarray(srgb_image, dtype=np.float64), 0.0, 1.0)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {img.shape}")
    h, w, _ = img.shape
    new_h = max(8, int(round(h * resize_scale)))
    new_w = max(8, int(round(w * resize_scale)))

    u8 = np.round(img * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(u8, mode="RGB")
    if (new_h, new_w) != (h, w):
        pil_img = pil_img.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=jpeg_quality, subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as decoded:
        pil_rec = decoded.convert("RGB")
        if restore_size and pil_rec.size != (w, h):
            pil_rec = pil_rec.resize((w, h), resample=Image.Resampling.BICUBIC)
        out = np.asarray(pil_rec, dtype=np.float64) / 255.0
    return np.clip(out, 0.0, 1.0)


def apply_freqpure(
    srgb_image: ArrayLike,
    *,
    cutoff_cycles: float = 38.0,
) -> NDArray[np.float64]:
    """Apply FreqPure spectral low-pass purifier retaining radial frequencies <= cutoff_cycles."""
    img = np.asarray(srgb_image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {img.shape}")
    if cutoff_cycles <= 0.0 or not math.isfinite(cutoff_cycles):
        raise ValueError(f"cutoff_cycles must be finite and > 0, got {cutoff_cycles}")
    h, w, _ = img.shape
    fr = frequency_radius_cycles(h, w)
    mask = fr <= cutoff_cycles
    spec = np.fft.fft2(img, axes=(0, 1))
    spec *= mask[:, :, None]
    out = np.real(np.fft.ifft2(spec, axes=(0, 1)))
    return np.clip(out, 0.0, 1.0)


def phone_recapture_chain(
    srgb_image: ArrayLike,
    params: RecaptureParams = RecaptureParams.gate9_canonical(),
) -> NDArray[np.float64]:
    """Run the full Phone-Camera-of-Screen Recapture Chain on an sRGB [0, 1] image."""
    img = np.asarray(srgb_image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {img.shape}")
    if np.any((img < 0.0) | (img > 1.0)) or not np.all(np.isfinite(img)):
        raise ValueError("srgb_image must contain finite values in [0, 1].")

    out = perspective_tilt(img, params.tilt_x_deg, params.tilt_y_deg)
    if params.defocus_sigma > 0.0:
        out = np.stack(
            [gaussian_smooth_2d(out[..., c], params.defocus_sigma) for c in range(3)],
            axis=-1,
        )
        out = np.clip(out, 0.0, 1.0)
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
    return out


def _crop_and_resize(
    img: NDArray[np.float64], box: tuple[int, int, int, int]
) -> NDArray[np.float64]:
    h, w, _ = img.shape
    y0, x0, y1, x1 = box
    crop = img[y0:y1, x0:x1, :]
    u8 = np.round(np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_crop = Image.fromarray(u8, mode="RGB").resize((w, h), resample=Image.Resampling.BICUBIC)
    return np.asarray(pil_crop, dtype=np.float64) / 255.0


def sample_recapture_eot_views(
    srgb_image: ArrayLike,
    *,
    rng: np.random.Generator | None = None,
    params: RecaptureParams | None = None,
    crop_scale_range: tuple[float, float] = (0.65, 0.90),
) -> RecaptureViews:
    """Generate 3 Global-Local Phone-Recapture EoT views (Global + Local Crop A & B in 65-90%)."""
    gen = rng if rng is not None else np.random.default_rng()
    rec_params = params if params is not None else RecaptureParams.sample_random(gen)
    global_view = phone_recapture_chain(srgb_image, rec_params)

    h, w, _ = global_view.shape
    lo, hi = crop_scale_range
    if not (0.1 <= lo <= hi <= 1.0):
        raise ValueError(f"Invalid crop_scale_range {crop_scale_range}")

    boxes: list[tuple[int, int, int, int]] = []
    crops: list[NDArray[np.float64]] = []
    for _ in range(2):
        scale = float(gen.uniform(lo, hi))
        ch = max(4, min(h, int(round(h * scale))))
        cw = max(4, min(w, int(round(w * scale))))
        y0 = int(gen.integers(0, h - ch + 1)) if h > ch else 0
        x0 = int(gen.integers(0, w - cw + 1)) if w > cw else 0
        box = (y0, x0, y0 + ch, x0 + cw)
        boxes.append(box)
        crops.append(_crop_and_resize(global_view, box))

    return RecaptureViews(
        global_view=global_view,
        local_crop_a=crops[0],
        local_crop_b=crops[1],
        crop_boxes=(boxes[0], boxes[1]),
        params=rec_params,
    )


def recapture_band_cosine_retention(
    clean_srgb: ArrayLike,
    cloaked_srgb: ArrayLike,
    orig_l2_lum_lin: ArrayLike,
    orig_l1_chroma_lin: ArrayLike,
    *,
    x_l2_srgb: ArrayLike | None = None,
    params: RecaptureParams = RecaptureParams.gate9_canonical(),
    l2_band_cycles: tuple[float, float] = (4.0, 12.0),
    l1_band_cycles: tuple[float, float] = (12.0, 24.0),
) -> RecaptureRetentionReport:
    """Measure L2 [4..12] luminance and L1 [12..24] chroma cosine retention through recapture.

    When `x_l2_srgb` (the intermediate Carrier I+II image before adding delta_L1) is provided,
    L1 retention evaluates `R(cloaked_srgb) - R(x_l2_srgb)` against `orig_l1_chroma_lin` so
    multiplicative-illumination chroma modulation `s_L2 * P_perp(x_warp)` on bright colored
    skin does not confound the isoluminant Layer 1 carrier measurement.
    """
    rec_clean = phone_recapture_chain(clean_srgb, params)
    rec_cloak = phone_recapture_chain(cloaked_srgb, params)

    diff_l2_lin = srgb_to_linear(rec_cloak) - srgb_to_linear(rec_clean)
    diff_l2_iso = rgb_to_iso(diff_l2_lin)
    if x_l2_srgb is not None:
        rec_l2_ref = phone_recapture_chain(x_l2_srgb, params)
        diff_l1_lin = srgb_to_linear(rec_cloak) - srgb_to_linear(rec_l2_ref)
        diff_l1_iso = rgb_to_iso(diff_l1_lin)
    else:
        diff_l1_iso = diff_l2_iso

    orig_l2_iso = rgb_to_iso(np.asarray(orig_l2_lum_lin, dtype=np.float64))[..., 0]
    orig_l1_iso = rgb_to_iso(np.asarray(orig_l1_chroma_lin, dtype=np.float64))[..., 1:]

    rec_l2_full = diff_l2_iso[..., 0]
    rec_l1_full = diff_l1_iso[..., 1:]

    rec_l2_bp = bandpass_filter_cycles(
        rec_l2_full, l2_band_cycles[0], l2_band_cycles[1], normalize_std=False
    )
    orig_l2_bp = bandpass_filter_cycles(
        orig_l2_iso, l2_band_cycles[0], l2_band_cycles[1], normalize_std=False
    )
    rec_l1_bp = bandpass_filter_cycles(
        rec_l1_full, l1_band_cycles[0], l1_band_cycles[1], normalize_std=False
    )
    orig_l1_bp = bandpass_filter_cycles(
        orig_l1_iso, l1_band_cycles[0], l1_band_cycles[1], normalize_std=False
    )

    cos_l2_band = float(cosine_similarity(rec_l2_bp.reshape(-1), orig_l2_bp.reshape(-1), eps=1e-12))
    cos_l1_band = float(cosine_similarity(rec_l1_bp.reshape(-1), orig_l1_bp.reshape(-1), eps=1e-12))
    cos_l2_full = float(
        cosine_similarity(rec_l2_full.reshape(-1), orig_l2_iso.reshape(-1), eps=1e-12)
    )
    cos_l1_full = float(
        cosine_similarity(rec_l1_full.reshape(-1), orig_l1_iso.reshape(-1), eps=1e-12)
    )
    return RecaptureRetentionReport(
        l2_cosine_band=cos_l2_band,
        l1_cosine_band=cos_l1_band,
        l2_cosine_full_iso=cos_l2_full,
        l1_cosine_full_iso=cos_l1_full,
    )


def recapture_mtf_profile(
    freq_cycles: ArrayLike,
    image_width: int,
    *,
    defocus_sigma: float = 1.35,
    resize_scale: float = 0.5,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Compute analytical linear optical Gaussian MTF and Nyquist alias-free indicator (Formulas 06, 07)."""
    if image_width <= 0:
        raise ValueError(f"image_width must be positive, got {image_width}")
    f_in = np.asarray(freq_cycles, dtype=np.float64) / float(image_width)
    mtf = gaussian_optical_mtf(f_in, defocus_sigma, vector=False)
    alias_free = is_alias_free(f_in, resize_scale)
    return mtf, alias_free


def metameric_efficiency_ratio(
    freq_cycles: ArrayLike,
    image_width: int,
    *,
    defocus_sigma: float = 1.35,
    display_width_cm: float = 15.0,
    viewing_distance_cm: float = 45.0,
    adapting_luminance_cd_m2: float = 100.0,
    chromatic_attenuation: float = 0.25,
) -> NDArray[np.float64]:
    """Compute Metameric Efficiency Ratio: recapture optical MTF / HVS sensitivity (Formulas 06, 18, 43).

    Higher values indicate spatial frequencies that survive phone-camera recapture
    strongly while sitting where human visual contrast sensitivity is lower
    (especially for isoluminant chromatic carriers attenuated relative to luminance).
    """
    if chromatic_attenuation <= 0.0 or not math.isfinite(chromatic_attenuation):
        raise ValueError("chromatic_attenuation must be finite and positive.")
    k = np.asarray(freq_cycles, dtype=np.float64)
    mtf = gaussian_optical_mtf(k / float(image_width), defocus_sigma, vector=False)
    theta_deg = float(subtended_visual_angle_deg(display_width_cm, viewing_distance_cm))
    f_cpd = np.maximum(0.05, angular_spatial_frequency_cpd(k, display_width_cm, viewing_distance_cm))
    area_deg2 = theta_deg * theta_deg
    s_lum = stelacsf_sensitivity(
        f_cpd, 0.0, adapting_luminance_cd_m2, area_deg2, eccentricity=0.0, theta=0.0
    )
    # Approximate chromatic CSF roll-off (steeper high-frequency falloff than luminance)
    s_chroma = chromatic_attenuation * s_lum * np.exp(-0.18 * f_cpd)
    return mtf / np.maximum(s_chroma, 1e-12)
