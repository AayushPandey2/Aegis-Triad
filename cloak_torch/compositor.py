"""Differentiable PyTorch Dual-Layer Pointwise-Orthogonal Linear-Light Compositor.

Ports ``cloak.compositor`` into an ``nn.Module`` / autograd-verified PyTorch core
with AMP safety (FFT, color-basis, and coordinate-warp paths run inside
``autocast(enabled=False)`` in float32/float64):
- Carrier I (Layer 2 Geometry): 16x16 Uniform Cubic B-Spline Lie-group
  diffeomorphism exp(v) + Brown-Conrady radial lens distortion (zero u_micro),
  weighted by W_stiff and 48 px C^1 F_geo, with Jacobian guard det(J) >= 0.91.
- Carrier II (Layer 2 Illumination): Post-Warp linear-light multiplicative
  illumination in [4..12] cyc/img luminance e_1, giving zero CIELAB hue shift
  in the cubic branch and luminance-axis delta_L2_lum = P_||(x_L2 - x_warp).
- Carrier III (Layer 1 Isoluminant Chroma): Mid-band [12..24] cyc/img
  isoluminant opponent chroma in span(e_2, e_3), multiplied Post-IFFT by
  48 px F_geo and stop-gradient Post-Warp M_JND(x_warp).
- Final composition: x_lin_out = clip(x_L2 + delta_L1, 0, 1) -> IEC sRGB.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from cloak_torch.color import (
    BT709_WEIGHTS,
    CIELAB_DELTA3,
    D65_WHITE,
    ciede2000,
    hue_difference_deg,
    iso_to_rgb,
    lab_hue_deg,
    linear_rgb_to_xyz,
    linear_to_srgb,
    orthogonality_residual,
    project_parallel,
    srgb_to_lab,
    srgb_to_linear,
    xyz_to_lab,
)
from cloak_torch.geometry import (
    brown_conrady_distort,
    cubic_bspline_eval_2d,
    jacobian_2d,
    jacobian_determinant_barrier,
    lie_flow_scaling_and_squaring,
    thin_plate_bending_energy,
    warp_image_bilinear,
)
from cloak_torch.metrics import MSSSIM_DEFAULT_WEIGHTS, ms_ssim, ssim
from cloak_torch.neural_ops import bounded_tanh
from cloak_torch.psychophysics import (
    angular_spatial_frequency_cpd,
    stelacsf_sensitivity,
    subtended_visual_angle_deg,
    threshold_modulation,
    weber_fechner_jnd,
)
from cloak_torch.spatial import (
    gaussian_smooth_2d,
    outside_energy_fraction,
    raised_cosine_taper,
    spectral_band_energy_fraction,
    structure_tensor,
    structure_tensor_eigenvalues,
)


@dataclass(frozen=True)
class DualLayerConfig:
    """Configuration for the Aegis-Triad v5.1 Dual-Layer Linear-Light Compositor."""

    skirt_width: float = 48.0
    l1_band_cycles: tuple[float, float] = (12.0, 24.0)
    l2_band_cycles: tuple[float, float] = (4.0, 12.0)
    freqpure_cutoff_cycles: float = 38.0
    chroma_amplitude: float = 0.055
    illumination_amplitude: float = 0.095
    macro_warp_amplitude_px: float = 1.25
    lens_max_k1: float = 0.015
    lens_max_k2: float = 0.005
    lie_steps: int = 6
    jacobian_tau: float = 0.91
    weber_k: float = 0.02
    weber_l0: float = 0.05
    jnd_structure_sigma: float = 1.5
    jnd_structure_rho: float = 4.0
    jnd_envelope_sigma: float = 10.0
    jnd_floor: float = 0.35
    display_width_cm: float = 15.0
    viewing_distance_cm: float = 45.0
    adapting_luminance_cd_m2: float = 100.0


@dataclass(frozen=True)
class Carrier1Result:
    """Carrier I macro Lie-group diffeomorphism + Brown-Conrady lens result."""

    displacement: Tensor  # (B, 2, H, W) or (2, H, W)
    velocity: Tensor
    det_jacobian: Tensor  # (B, H, W) or (H, W)
    min_jacobian_det: float
    mean_jacobian_barrier: float
    thin_plate_bending_energy: float
    scale_guard_applied: float


@dataclass(frozen=True)
class DualLayerTelemetry:
    """Quantitative verification telemetry for Aegis-Triad v5.1 dual-layer composition."""

    max_luminance_leak_l1: float
    pointwise_orthogonality_residual: float
    cubic_branch_max_hue_shift_deg: float
    cubic_branch_pixel_fraction: float
    outside_mask_leak_l1: float
    outside_mask_leak_l2: float
    l1_energy_below_38: float
    l2_energy_below_38: float
    min_jacobian_det: float
    mean_jacobian_barrier: float
    thin_plate_bending_energy: float
    mean_ciede2000: float
    p95_ciede2000: float
    ssim_score: float
    ms_ssim_score: float
    stelacsf_reference_threshold: float


@dataclass(frozen=True)
class DualLayerOutput:
    """Full output bundle from the PyTorch Aegis-Triad v5.1 Dual-Layer Compositor."""

    cloaked_srgb: Tensor
    x_lin_out: Tensor
    x_warp_lin: Tensor
    x_l2_lin: Tensor
    delta_l1_lin: Tensor
    delta_l2_lum_lin: Tensor
    l2_gain_field: Tensor
    displacement_field: Tensor
    taper_mask: Tensor
    jnd_mask: Tensor
    telemetry: DualLayerTelemetry


def _as_tensor(x: Any, *, dtype: torch.dtype | None = None, device: torch.device | None = None) -> Tensor:
    if isinstance(x, Tensor):
        t_dtype = dtype if dtype is not None else (x.dtype if x.is_floating_point() else torch.float32)
        t_dev = device if device is not None else x.device
        return x.to(dtype=t_dtype, device=t_dev)
    t_dtype = dtype if dtype is not None else (
        torch.float32 if isinstance(x, np.ndarray) and x.dtype == np.float32 else torch.float64
    )
    t_dev = device if device is not None else torch.device("cpu")
    return torch.as_tensor(x, dtype=t_dtype, device=t_dev)


def frequency_radius_cycles(
    height: int, width: int, *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None
) -> Tensor:
    """Return 2D radial DFT frequency grid in cycles per image."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    dev = torch.device(device) if device is not None else torch.device("cpu")
    fy = torch.fft.fftfreq(height, dtype=dtype, device=dev) * float(height)
    fx = torch.fft.fftfreq(width, dtype=dtype, device=dev) * float(width)
    return torch.hypot(fy[:, None], fx[None, :])


def bandpass_filter_cycles(
    field: Any,
    low_cycles: float,
    high_cycles: float,
    *,
    normalize_std: bool = True,
    spatial_dims: tuple[int, int] = (-2, -1),
) -> Tensor:
    """Differentiably band-pass filter a spatial tensor in cycles/image."""
    arr = _as_tensor(field)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D field, got shape {tuple(arr.shape)}")
    if not (math.isfinite(low_cycles) and math.isfinite(high_cycles)):
        raise ValueError("Bandpass frequencies must be finite.")
    if low_cycles < 0.0 or high_cycles < low_cycles:
        raise ValueError(f"Invalid frequency band [{low_cycles}, {high_cycles}]")

    d0 = spatial_dims[0] % arr.ndim
    d1 = spatial_dims[1] % arr.ndim
    h, w = arr.shape[d0], arr.shape[d1]
    work_dtype = torch.float64 if arr.dtype == torch.float64 else torch.float32

    with torch.amp.autocast(device_type=arr.device.type, enabled=False):
        arr_w = arr.to(dtype=work_dtype)
        fr = frequency_radius_cycles(h, w, dtype=work_dtype, device=arr.device)
        mask = (fr >= low_cycles) & (fr <= high_cycles)
        mask_shape = [1] * arr_w.ndim
        mask_shape[d0] = h
        mask_shape[d1] = w
        spec = torch.fft.fft2(arr_w, dim=(d0, d1))
        spec = spec * mask.reshape(mask_shape)
        filtered = torch.fft.ifft2(spec, dim=(d0, d1)).real

        if normalize_std:
            if arr_w.ndim <= 3:
                std = torch.std(filtered, unbiased=False)
                if float(std.detach().item()) > 1e-12:
                    filtered = filtered / std
            else:
                reduce_dims = tuple(i for i in range(1, arr_w.ndim))
                std = torch.std(filtered, dim=reduce_dims, unbiased=False, keepdim=True)
                filtered = torch.where(std > 1e-12, filtered / torch.clamp(std, min=1e-12), filtered)
        return filtered.to(dtype=arr.dtype if arr.dtype.is_floating_point else work_dtype)


def facial_stiffness_map(
    height: int,
    width: int,
    *,
    center_yx: tuple[float, float] | None = None,
    radii_yx: tuple[float, float] | None = None,
    landmark_stiffness: float = 0.35,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Build smooth facial warp stiffness weight map W_stiff in [landmark_stiffness, 1.0]."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive.")
    if not (0.0 < landmark_stiffness <= 1.0):
        raise ValueError(f"landmark_stiffness must lie in (0, 1], got {landmark_stiffness}")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    cy, cx = center_yx if center_yx is not None else ((height - 1) / 2.0, (width - 1) / 2.0)
    ry, rx = radii_yx if radii_yx is not None else (0.375 * height, 0.32 * width)
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=dev),
        torch.arange(width, dtype=dtype, device=dev),
        indexing="ij",
    )
    ny = (yy - cy) / ry
    nx = (xx - cx) / rx
    left_eye = torch.exp(-((ny + 0.16) ** 2 / 0.03 + (nx + 0.30) ** 2 / 0.04))
    right_eye = torch.exp(-((ny + 0.16) ** 2 / 0.03 + (nx - 0.30) ** 2 / 0.04))
    nose = torch.exp(-((ny - 0.05) ** 2 / 0.05 + (nx) ** 2 / 0.025))
    mouth = torch.exp(-((ny - 0.34) ** 2 / 0.025 + (nx) ** 2 / 0.07))
    landmark_field = torch.clamp(left_eye + right_eye + 0.7 * nose + 0.85 * mouth, 0.0, 1.0)
    return 1.0 - (1.0 - landmark_stiffness) * landmark_field


def post_warp_jnd_mask(
    x_warp_lin: Any,
    *,
    weber_k: float = 0.02,
    weber_l0: float = 0.05,
    structure_sigma: float = 1.5,
    structure_rho: float = 4.0,
    envelope_sigma: float = 10.0,
    jnd_floor: float = 0.35,
    channels_first: bool = True,
) -> Tensor:
    """Compute Post-Warp Perceptual JND Mask M_JND(x_warp) in [jnd_floor, 1.0].

    Supports `(B, 3, H, W)` when `channels_first=True` or `(H, W, 3)` when `channels_first=False`.
    """
    arr = _as_tensor(x_warp_lin)
    if not (0.0 < jnd_floor <= 1.0):
        raise ValueError(f"jnd_floor must lie in (0, 1], got {jnd_floor}")

    work_dtype = torch.float64 if arr.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=arr.device.type, enabled=False):
        arr_w = arr.to(dtype=work_dtype)
        w_bt = BT709_WEIGHTS.to(dtype=work_dtype, device=arr_w.device)

        if arr_w.ndim == 3 and not channels_first:
            arr_bchw = arr_w.permute(2, 0, 1).unsqueeze(0)
            squeeze_out = True
        elif arr_w.ndim == 3 and channels_first:
            arr_bchw = arr_w.unsqueeze(0)
            squeeze_out = True
        elif arr_w.ndim == 4:
            arr_bchw = arr_w if channels_first else arr_w.permute(0, 3, 1, 2)
            squeeze_out = False
        else:
            raise ValueError(f"Expected 3D or 4D RGB tensor, got shape {tuple(arr_w.shape)}")

        bs, c, h, w = arr_bchw.shape
        if c != 3:
            raise ValueError(f"Expected 3 RGB channels, got {c}")

        lum_all = torch.clamp(torch.einsum("bchw,c->bhw", arr_bchw, w_bt), min=0.0)
        sigma_eff = min(envelope_sigma, max(1.0, min(h, w) / 24.0))

        masks: list[Tensor] = []
        for idx in range(bs):
            lum = lum_all[idx]
            wf = weber_fechner_jnd(lum, k=weber_k, l0=weber_l0)
            wf_max = float(torch.max(wf.detach()).item())
            wf_norm = wf / wf_max if wf_max > 0.0 else torch.ones_like(wf)

            j11, j12, j22 = structure_tensor(lum, sigma=structure_sigma, rho=structure_rho)
            lam_plus, lam_minus = structure_tensor_eigenvalues(j11, j12, j22)
            tex_energy = torch.clamp(lam_plus + lam_minus, min=0.0)
            tex_scale = float(torch.median(tex_energy.detach()).item()) + 1e-6
            tex_mask = 0.5 + 0.5 * bounded_tanh(tex_energy / tex_scale, r=1.0, s=4.0)

            combined = jnd_floor + (1.0 - jnd_floor) * (0.55 * wf_norm + 0.45 * tex_mask)
            smooth_jnd = gaussian_smooth_2d(combined, sigma=sigma_eff)
            max_val = float(torch.max(smooth_jnd.detach()).item())
            if max_val > 0.0:
                smooth_jnd = smooth_jnd / max_val
            masks.append(torch.clamp(smooth_jnd, min=jnd_floor, max=1.0))

        out = torch.stack(masks, dim=0)
        return out[0] if squeeze_out else out


def _compose_carrier1_single(
    ctrl: Tensor,
    lens: Tensor,
    taper: Tensor,
    stiff: Tensor,
    *,
    macro_warp_amplitude_px: float,
    lens_max_k1: float,
    lens_max_k2: float,
    lie_steps: int,
    jacobian_tau: float,
) -> tuple[Tensor, Tensor, Tensor, float, float, float, float]:
    h, w = taper.shape
    dtype = ctrl.dtype
    device = ctrl.device

    gh, gw = ctrl.shape[1], ctrl.shape[2]
    # Zero boundary knots smoothly via mask so gradients on interior knots remain intact
    border_mask = torch.ones((gh, gw), dtype=dtype, device=device)
    if gh >= 3 and gw >= 3:
        border_mask[0, :] = 0.0
        border_mask[-1, :] = 0.0
        border_mask[:, 0] = 0.0
        border_mask[:, -1] = 0.0
    ctrl_clean = ctrl * border_mask.unsqueeze(0)
    c_max = torch.max(torch.abs(ctrl_clean)).detach()
    if float(c_max.item()) > 1.0:
        ctrl_clean = ctrl_clean / c_max

    yy_ctrl = torch.linspace(0.0, float(gh - 1), h, dtype=dtype, device=device)
    xx_ctrl = torch.linspace(0.0, float(gw - 1), w, dtype=dtype, device=device)
    gy_c, gx_c = torch.meshgrid(yy_ctrl, xx_ctrl, indexing="ij")
    v_macro = macro_warp_amplitude_px * cubic_bspline_eval_2d(
        ctrl_clean, torch.stack([gy_c, gx_c], dim=0)
    )

    k1 = lens_max_k1 * torch.tanh(lens[0])
    k2 = lens_max_k2 * torch.tanh(lens[1])
    yn = torch.linspace(-1.0, 1.0, h, dtype=dtype, device=device)
    xn = torch.linspace(-1.0, 1.0, w, dtype=dtype, device=device)
    ny, nx = torch.meshgrid(yn, xn, indexing="ij")
    r2 = nx * nx + ny * ny
    r4 = r2 * r2
    d_rad = 1.0 + k1 * r2 + k2 * r4
    xd = nx * d_rad
    yd = ny * d_rad
    v_lens_y = (yd - ny) * (0.5 * (h - 1))
    v_lens_x = (xd - nx) * (0.5 * (w - 1))
    v_lens = torch.stack([v_lens_y, v_lens_x], dim=0)
    _ = brown_conrady_distort  # mathematical equivalence verified in cloak_torch.geometry

    vel = (v_macro + v_lens) * (stiff * taper).unsqueeze(0)
    support_mask = (taper > 0.0).to(dtype=dtype).unsqueeze(0)

    scale_guard = 1.0
    disp = lie_flow_scaling_and_squaring(vel, steps=lie_steps, border_mode="clamp") * support_mask
    _, det_j = jacobian_2d(disp, is_displacement=True)
    min_det = float(torch.min(det_j.detach()).item())
    while min_det <= jacobian_tau + 1e-4 and scale_guard > 1e-12:
        scale_guard *= 0.5
        disp = (
            lie_flow_scaling_and_squaring(vel * scale_guard, steps=lie_steps, border_mode="clamp")
            * support_mask
        )
        _, det_j = jacobian_2d(disp, is_displacement=True)
        min_det = float(torch.min(det_j.detach()).item())

    if min_det <= jacobian_tau:
        scale_guard = 0.0
        disp = vel * 0.0
        _, det_j = jacobian_2d(disp, is_displacement=True)
        min_det = float(torch.min(det_j.detach()).item())

    mean_barrier = float(torch.mean(jacobian_determinant_barrier(det_j, tau=jacobian_tau).detach()).item())
    bend = float(thin_plate_bending_energy(disp, mean=True).detach().item())
    return disp, vel * scale_guard, det_j, min_det, mean_barrier, bend, scale_guard


def compose_carrier1_diffeomorphism(
    u_macro: Any,
    k_lens: Any,
    f_geo: Any,
    w_stiff: Any | None = None,
    *,
    macro_warp_amplitude_px: float = 1.25,
    lens_max_k1: float = 0.015,
    lens_max_k2: float = 0.005,
    lie_steps: int = 6,
    jacobian_tau: float = 0.91,
) -> Carrier1Result:
    """Build differentiable Carrier I: 16x16 Macro B-Spline Lie flow + Brown-Conrady lens."""
    ctrl = _as_tensor(u_macro)
    lens = _as_tensor(k_lens, dtype=ctrl.dtype, device=ctrl.device)
    taper = _as_tensor(f_geo, dtype=ctrl.dtype, device=ctrl.device)

    batched = ctrl.ndim == 4
    if ctrl.ndim == 3:
        ctrl_b = ctrl.unsqueeze(0)
        lens_b = lens.reshape(1, -1)
        taper_b = taper.unsqueeze(0) if taper.ndim == 2 else taper
    elif ctrl.ndim == 4:
        ctrl_b = ctrl
        lens_b = lens.reshape(ctrl.shape[0], -1) if lens.ndim >= 2 else lens.reshape(1, -1).expand(ctrl.shape[0], -1)
        taper_b = taper.unsqueeze(0).expand(ctrl.shape[0], -1, -1) if taper.ndim == 2 else taper
    else:
        raise ValueError(f"Expected u_macro shape (2, Gh, Gw) or (B, 2, Gh, Gw), got {tuple(ctrl.shape)}")

    bs, _, gh, gw = ctrl_b.shape
    if ctrl_b.shape[1] != 2 or gh < 2 or gw < 2:
        raise ValueError(f"Expected u_macro channels=2 and grid >= (2, 2), got {tuple(ctrl_b.shape)}")
    if lens_b.shape[1] < 2 or not bool(torch.all(torch.isfinite(lens_b[:, :2])).item()):
        raise ValueError("k_lens must contain at least 2 finite entries (k1, k2).")

    h, w = taper_b.shape[-2], taper_b.shape[-1]
    if w_stiff is None:
        stiff_b = torch.ones((bs, h, w), dtype=ctrl_b.dtype, device=ctrl_b.device)
    else:
        stiff_t = _as_tensor(w_stiff, dtype=ctrl_b.dtype, device=ctrl_b.device)
        if stiff_t.ndim == 2:
            stiff_b = stiff_t.unsqueeze(0).expand(bs, -1, -1)
        elif stiff_t.ndim == 3:
            stiff_b = stiff_t
        else:
            raise ValueError(f"w_stiff must be 2D or 3D, got shape {tuple(stiff_t.shape)}")
        if stiff_b.shape != (bs, h, w) or not bool(torch.all(torch.isfinite(stiff_b)).item()) or bool(torch.any(stiff_b < 0.0).item()):
            raise ValueError(f"w_stiff must be finite, non-negative, and match {(bs, h, w)}.")

    disps: list[Tensor] = []
    vels: list[Tensor] = []
    dets: list[Tensor] = []
    min_dets: list[float] = []
    barriers: list[float] = []
    bends: list[float] = []
    guards: list[float] = []

    for b in range(bs):
        d_i, v_i, j_i, md_i, bar_i, bnd_i, sg_i = _compose_carrier1_single(
            ctrl_b[b],
            lens_b[b],
            taper_b[b],
            stiff_b[b],
            macro_warp_amplitude_px=macro_warp_amplitude_px,
            lens_max_k1=lens_max_k1,
            lens_max_k2=lens_max_k2,
            lie_steps=lie_steps,
            jacobian_tau=jacobian_tau,
        )
        disps.append(d_i)
        vels.append(v_i)
        dets.append(j_i)
        min_dets.append(md_i)
        barriers.append(bar_i)
        bends.append(bnd_i)
        guards.append(sg_i)

    disp_t = torch.stack(disps, dim=0)
    vel_t = torch.stack(vels, dim=0)
    det_t = torch.stack(dets, dim=0)
    if not batched:
        disp_t = disp_t[0]
        vel_t = vel_t[0]
        det_t = det_t[0]

    return Carrier1Result(
        displacement=disp_t,
        velocity=vel_t,
        det_jacobian=det_t,
        min_jacobian_det=min(min_dets),
        mean_jacobian_barrier=sum(barriers) / len(barriers),
        thin_plate_bending_energy=sum(bends) / len(bends),
        scale_guard_applied=min(guards),
    )


def _measure_cubic_branch_hue_shift(
    x_before_lin: Tensor,
    x_after_lin: Tensor,
    active_mask: Tensor,
) -> tuple[float, float]:
    """Measure max |Delta h| (deg) on non-neutral cubic-branch pixels (Formula 03)."""
    with torch.no_grad():
        xyz1 = linear_rgb_to_xyz(x_before_lin)
        xyz2 = linear_rgb_to_xyz(x_after_lin)
        wp = D65_WHITE.to(dtype=xyz1.dtype, device=xyz1.device)
        r1 = xyz1 / wp
        r2 = xyz2 / wp
        in_cubic = torch.all(r1 > CIELAB_DELTA3, dim=-1) & torch.all(r2 > CIELAB_DELTA3, dim=-1)

        lab1 = xyz_to_lab(xyz1)
        lab2 = xyz_to_lab(xyz2)
        chroma1 = torch.hypot(lab1[..., 1], lab1[..., 2])
        chroma2 = torch.hypot(lab2[..., 1], lab2[..., 2])
        valid = active_mask & in_cubic & (chroma1 > 1.0) & (chroma2 > 1.0)

        active_count = int(torch.sum(active_mask).item())
        valid_count = int(torch.sum(valid).item())
        frac = float(valid_count / active_count) if active_count > 0 else 0.0
        if valid_count == 0:
            return 0.0, 0.0

        h1 = lab_hue_deg(lab1[..., 1][valid], lab1[..., 2][valid])
        h2 = lab_hue_deg(lab2[..., 1][valid], lab2[..., 2][valid])
        dh = torch.abs(hue_difference_deg(h1, h2))
        return float(torch.max(dh).item()), frac


def _validate_dual_layer_config(config: DualLayerConfig) -> None:
    if not math.isfinite(config.skirt_width) or config.skirt_width <= 0.0:
        raise ValueError(f"skirt_width must be finite and > 0, got {config.skirt_width}")
    if config.l1_band_cycles[0] < 0.0 or config.l1_band_cycles[1] < config.l1_band_cycles[0]:
        raise ValueError(f"Invalid l1_band_cycles: {config.l1_band_cycles}")
    if config.l2_band_cycles[0] < 0.0 or config.l2_band_cycles[1] < config.l2_band_cycles[0]:
        raise ValueError(f"Invalid l2_band_cycles: {config.l2_band_cycles}")
    if config.freqpure_cutoff_cycles <= 0.0:
        raise ValueError(f"freqpure_cutoff_cycles must be > 0, got {config.freqpure_cutoff_cycles}")
    if config.chroma_amplitude < 0.0 or not math.isfinite(config.chroma_amplitude):
        raise ValueError(f"chroma_amplitude must be finite and >= 0, got {config.chroma_amplitude}")
    if not (0.0 <= config.illumination_amplitude < 0.95):
        raise ValueError(
            f"illumination_amplitude must lie in [0, 0.95), got {config.illumination_amplitude}"
        )
    if config.macro_warp_amplitude_px < 0.0 or not math.isfinite(config.macro_warp_amplitude_px):
        raise ValueError("macro_warp_amplitude_px must be finite and >= 0.")
    if config.lie_steps < 0:
        raise ValueError(f"lie_steps must be >= 0, got {config.lie_steps}")
    if not math.isfinite(config.jacobian_tau) or config.jacobian_tau >= 1.0:
        raise ValueError(f"jacobian_tau must be finite and < 1, got {config.jacobian_tau}")


def _normalize_image_layout(srgb: Tensor) -> tuple[Tensor, str]:
    """Return (B, H, W, 3) tensor and original layout tag ('bchw', 'chw', 'hwc')."""
    if srgb.ndim == 4 and srgb.shape[1] == 3:
        return srgb.permute(0, 2, 3, 1), "bchw"
    if srgb.ndim == 4 and srgb.shape[-1] == 3:
        return srgb, "bhwc"
    if srgb.ndim == 3 and srgb.shape[0] == 3 and srgb.shape[2] != 3:
        return srgb.permute(1, 2, 0).unsqueeze(0), "chw"
    if srgb.ndim == 3 and srgb.shape[-1] == 3:
        return srgb.unsqueeze(0), "hwc"
    raise ValueError(f"Expected sRGB image shape (B,3,H,W), (3,H,W), or (H,W,3), got {tuple(srgb.shape)}")


def _normalize_spatial_field(field: Any, batch_size: int, h: int, w: int, name: str, dtype: torch.dtype, device: torch.device) -> Tensor:
    t = _as_tensor(field, dtype=dtype, device=device)
    if t.ndim == 2 and t.shape == (h, w):
        t = t.unsqueeze(0).expand(batch_size, -1, -1)
    elif t.ndim == 3 and t.shape == (batch_size, h, w):
        pass
    elif t.ndim == 3 and t.shape[0] == 1 and t.shape[1:] == (h, w):
        t = t.expand(batch_size, -1, -1)
    elif t.ndim == 4 and t.shape == (batch_size, 1, h, w):
        t = t[:, 0, :, :]
    else:
        raise ValueError(f"{name} shape {tuple(t.shape)} incompatible with {(batch_size, h, w)}")
    if not bool(torch.all(torch.isfinite(t)).item()):
        raise ValueError(f"{name} must contain only finite values.")
    return t


class DualLayerCompositor(nn.Module):
    """Differentiable PyTorch Aegis-Triad v5.1 Dual-Layer Pointwise-Orthogonal Compositor."""

    def __init__(self, config: DualLayerConfig = DualLayerConfig()) -> None:
        super().__init__()
        _validate_dual_layer_config(config)
        self.config = config

    def forward(
        self,
        srgb_image: Any,
        signed_distance: Any,
        *,
        u_spec_rg: Any,
        u_spec_by: Any,
        u_macro: Any,
        k_lens: Any,
        psi_l2: Any,
        w_stiff: Any | None = None,
        compute_perceptual_metrics: bool = False,
    ) -> DualLayerOutput:
        cfg = self.config
        srgb_in = _as_tensor(srgb_image)
        img_bhwc, layout = _normalize_image_layout(srgb_in)
        bs, h, w, _ = img_bhwc.shape
        if h < 8 or w < 8:
            raise ValueError(f"Expected image dimensions at least (8, 8), got {(h, w)}")
        if not bool(torch.all(torch.isfinite(img_bhwc)).item()) or bool(
            torch.any((img_bhwc < -1e-6) | (img_bhwc > 1.0 + 1e-6)).item()
        ):
            raise ValueError("srgb_image must contain finite values in [0, 1].")
        img_bhwc = torch.clamp(img_bhwc, 0.0, 1.0)

        work_dtype = torch.float64 if img_bhwc.dtype == torch.float64 else torch.float32
        dev = img_bhwc.device

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            img_w = img_bhwc.to(dtype=work_dtype)
            dist_b = _normalize_spatial_field(signed_distance, bs, h, w, "signed_distance", work_dtype, dev)
            rg_b = _normalize_spatial_field(u_spec_rg, bs, h, w, "u_spec_rg", work_dtype, dev)
            by_b = _normalize_spatial_field(u_spec_by, bs, h, w, "u_spec_by", work_dtype, dev)
            psi_b = _normalize_spatial_field(psi_l2, bs, h, w, "psi_l2", work_dtype, dev)

            ctrl_t = _as_tensor(u_macro, dtype=work_dtype, device=dev)
            if ctrl_t.ndim == 3:
                ctrl_b = ctrl_t.unsqueeze(0).expand(bs, -1, -1, -1)
            elif ctrl_t.ndim == 4 and ctrl_t.shape[0] == bs:
                ctrl_b = ctrl_t
            elif ctrl_t.ndim == 4 and ctrl_t.shape[0] == 1:
                ctrl_b = ctrl_t.expand(bs, -1, -1, -1)
            else:
                raise ValueError(f"u_macro shape {tuple(ctrl_t.shape)} incompatible with batch size {bs}")

            lens_t = _as_tensor(k_lens, dtype=work_dtype, device=dev)
            if lens_t.ndim == 1:
                lens_b = lens_t.unsqueeze(0).expand(bs, -1)
            elif lens_t.ndim == 2 and lens_t.shape[0] == bs:
                lens_b = lens_t
            elif lens_t.ndim == 2 and lens_t.shape[0] == 1:
                lens_b = lens_t.expand(bs, -1)
            else:
                raise ValueError(f"k_lens shape {tuple(lens_t.shape)} incompatible with batch size {bs}")

            if w_stiff is None:
                stiff_b = facial_stiffness_map(h, w, dtype=work_dtype, device=dev).unsqueeze(0).expand(bs, -1, -1)
            else:
                stiff_b = _normalize_spatial_field(w_stiff, bs, h, w, "w_stiff", work_dtype, dev)
                if bool(torch.any(stiff_b < 0.0).item()):
                    raise ValueError("w_stiff must be non-negative.")

            # 1. Decode sRGB -> Linear Light + 48 px C^1 F_geo
            x_lin = srgb_to_linear(img_w)
            f_geo = raised_cosine_taper(dist_b, skirt_width=cfg.skirt_width)

            # 2. Carrier I: Macro Lie Diffeomorphism + Brown-Conrady Lens
            c1 = compose_carrier1_diffeomorphism(
                u_macro=ctrl_b,
                k_lens=lens_b,
                f_geo=f_geo,
                w_stiff=stiff_b,
                macro_warp_amplitude_px=cfg.macro_warp_amplitude_px,
                lens_max_k1=cfg.lens_max_k1,
                lens_max_k2=cfg.lens_max_k2,
                lie_steps=cfg.lie_steps,
                jacobian_tau=cfg.jacobian_tau,
            )
            x_warp_list = [
                warp_image_bilinear(x_lin[b], c1.displacement[b], channels_last=True, border_mode="clamp")
                for b in range(bs)
            ]
            x_warp_lin = torch.stack(x_warp_list, dim=0)

            # 3. Stop-gradient Post-Warp Perceptual JND Mask M_JND(x_warp)
            with torch.no_grad():
                m_jnd = post_warp_jnd_mask(
                    x_warp_lin.detach(),
                    weber_k=cfg.weber_k,
                    weber_l0=cfg.weber_l0,
                    structure_sigma=cfg.jnd_structure_sigma,
                    structure_rho=cfg.jnd_structure_rho,
                    envelope_sigma=cfg.jnd_envelope_sigma,
                    jnd_floor=cfg.jnd_floor,
                    channels_first=False,
                )

            # 4. Carrier II: Linear-Light Multiplicative Illumination in [4..12] cyc/img e_1
            psi_std = torch.std(psi_b.reshape(bs, -1), dim=-1, unbiased=False).reshape(bs, 1, 1)
            psi_pre = torch.where(psi_std > 1e-12, torch.tanh(psi_b / torch.clamp(psi_std, min=1e-12)), psi_b)
            psi_bp = bandpass_filter_cycles(
                psi_pre, cfg.l2_band_cycles[0], cfg.l2_band_cycles[1], normalize_std=True, spatial_dims=(-2, -1)
            )
            sigma_hi = min(cfg.jnd_envelope_sigma, max(1.0, min(h, w) / 24.0))
            with torch.no_grad():
                hi_raw = torch.clamp((1.0 - torch.amax(x_warp_lin.detach(), dim=-1)) / 0.15, 0.05, 1.0)
                hi_guard = torch.stack([gaussian_smooth_2d(hi_raw[b], sigma=sigma_hi) for b in range(bs)], dim=0)

            s_raw = cfg.illumination_amplitude * f_geo * hi_guard * psi_bp
            s_cap = 0.90
            s_l2 = s_cap * torch.tanh(s_raw / s_cap)
            x_l2_lin = x_warp_lin * (1.0 + s_l2.unsqueeze(-1))
            w_bt = BT709_WEIGHTS.to(dtype=work_dtype, device=dev)
            delta_l2_lum_lin = project_parallel(x_l2_lin - x_warp_lin, w_bt)

            # 5. Carrier III: Mid-Band [12..24] cyc/img Isoluminant Opponent Chroma (e_2, e_3)
            opp_raw = torch.stack([rg_b, by_b], dim=-1)  # (B, H, W, 2)
            opp_std = torch.std(opp_raw.reshape(bs, -1), dim=-1, unbiased=False).reshape(bs, 1, 1, 1)
            opp_pre = torch.where(opp_std > 1e-12, torch.tanh(opp_raw / torch.clamp(opp_std, min=1e-12)), opp_raw)
            opp_bp = bandpass_filter_cycles(
                opp_pre, cfg.l1_band_cycles[0], cfg.l1_band_cycles[1], normalize_std=True, spatial_dims=(1, 2)
            )
            iso_delta_l1 = torch.zeros_like(x_warp_lin)
            iso_delta_l1[..., 1:] = cfg.chroma_amplitude * (f_geo * m_jnd).unsqueeze(-1) * opp_bp
            delta_l1_lin = iso_to_rgb(iso_delta_l1)

            # 6. Final linear-light composition -> IEC sRGB
            x_lin_out = torch.clamp(x_l2_lin + delta_l1_lin, 0.0, 1.0)
            cloaked_bhwc = linear_to_srgb(x_lin_out, clip=True)

            # 7. Telemetry (no grad)
            with torch.no_grad():
                max_lum_leak = float(torch.max(torch.abs(delta_l1_lin @ w_bt)).item())
                ortho_res = float(orthogonality_residual(delta_l2_lum_lin, delta_l1_lin).item())
                hue_shift_cubic, cubic_frac = _measure_cubic_branch_hue_shift(
                    x_warp_lin, x_l2_lin, active_mask=(f_geo > 0.0)
                )

                out_l1_list: list[float] = []
                out_l2_list: list[float] = []
                e38_l1_list: list[float] = []
                e38_l2_list: list[float] = []
                fr = frequency_radius_cycles(h, w, dtype=work_dtype, device=dev)
                mask_38 = fr <= cfg.freqpure_cutoff_cycles
                for b in range(bs):
                    has_l1 = float(torch.sum(delta_l1_lin[b] * delta_l1_lin[b]).item()) > 0.0
                    has_l2 = float(torch.sum(s_l2[b] * s_l2[b]).item()) > 0.0
                    out_l1_list.append(
                        float(outside_energy_fraction(dist_b[b], delta_l1_lin[b]).item()) if has_l1 else 0.0
                    )
                    out_l2_list.append(
                        float(outside_energy_fraction(dist_b[b], s_l2[b]).item()) if has_l2 else 0.0
                    )
                    e38_l1_list.append(
                        float(spectral_band_energy_fraction(delta_l1_lin[b], mask_38, spatial_axes=(0, 1)).item())
                        if has_l1
                        else 1.0
                    )
                    e38_l2_list.append(
                        float(spectral_band_energy_fraction(s_l2[b], mask_38, spatial_axes=(0, 1)).item())
                        if has_l2
                        else 1.0
                    )

                if compute_perceptual_metrics:
                    lab_orig = srgb_to_lab(img_w)
                    lab_cloak = srgb_to_lab(cloaked_bhwc)
                    de00 = ciede2000(lab_orig, lab_cloak)
                    mean_de00 = float(torch.mean(de00).item())
                    p95_de00 = float(torch.quantile(de00.reshape(-1), 0.95).item())
                    win_s = max(3, min(11, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1))
                    img_bchw = img_w.permute(0, 3, 1, 2)
                    cloak_bchw = cloaked_bhwc.permute(0, 3, 1, 2)
                    ssim_val = float(
                        ssim(img_bchw, cloak_bchw, data_range=1.0, win_size=win_s, padding="reflect").item()
                    )
                    max_scales = max(1, min(5, int(math.floor(math.log2(min(h, w)))) - 1))
                    raw_w = MSSSIM_DEFAULT_WEIGHTS[:max_scales]
                    ms_weights = (
                        MSSSIM_DEFAULT_WEIGHTS
                        if max_scales == len(MSSSIM_DEFAULT_WEIGHTS)
                        else tuple(wi / sum(raw_w) for wi in raw_w)
                    )
                    ms_ssim_val = float(
                        ms_ssim(
                            img_bchw,
                            cloak_bchw,
                            data_range=1.0,
                            weights=ms_weights,
                            win_size=win_s,
                            padding="reflect",
                        ).item()
                    )
                else:
                    mean_de00 = math.nan
                    p95_de00 = math.nan
                    ssim_val = math.nan
                    ms_ssim_val = math.nan

                theta_deg = float(subtended_visual_angle_deg(cfg.display_width_cm, cfg.viewing_distance_cm).item())
                mid_cyc = 0.5 * (cfg.l1_band_cycles[0] + cfg.l1_band_cycles[1])
                f_cpd = max(
                    0.1,
                    float(
                        angular_spatial_frequency_cpd(
                            mid_cyc, cfg.display_width_cm, cfg.viewing_distance_cm
                        ).item()
                    ),
                )
                area_deg2 = theta_deg * (theta_deg * h / w)
                csf_s = float(
                    stelacsf_sensitivity(
                        f_cpd,
                        0.0,
                        cfg.adapting_luminance_cd_m2,
                        area_deg2,
                        eccentricity=0.0,
                        theta=0.0,
                    ).item()
                )
                csf_thresh = float(threshold_modulation(csf_s).item())

            telemetry = DualLayerTelemetry(
                max_luminance_leak_l1=max_lum_leak,
                pointwise_orthogonality_residual=ortho_res,
                cubic_branch_max_hue_shift_deg=hue_shift_cubic,
                cubic_branch_pixel_fraction=cubic_frac,
                outside_mask_leak_l1=max(out_l1_list),
                outside_mask_leak_l2=max(out_l2_list),
                l1_energy_below_38=min(e38_l1_list),
                l2_energy_below_38=min(e38_l2_list),
                min_jacobian_det=c1.min_jacobian_det,
                mean_jacobian_barrier=c1.mean_jacobian_barrier,
                thin_plate_bending_energy=c1.thin_plate_bending_energy,
                mean_ciede2000=mean_de00,
                p95_ciede2000=p95_de00,
                ssim_score=ssim_val,
                ms_ssim_score=ms_ssim_val,
                stelacsf_reference_threshold=csf_thresh,
            )

            def _restore_layout(t_bhwc: Tensor) -> Tensor:
                if layout == "bchw":
                    return t_bhwc.permute(0, 3, 1, 2)
                if layout == "chw":
                    return t_bhwc[0].permute(2, 0, 1)
                if layout == "hwc":
                    return t_bhwc[0]
                return t_bhwc

            single = layout in ("chw", "hwc")
            return DualLayerOutput(
                cloaked_srgb=_restore_layout(cloaked_bhwc),
                x_lin_out=_restore_layout(x_lin_out),
                x_warp_lin=_restore_layout(x_warp_lin),
                x_l2_lin=_restore_layout(x_l2_lin),
                delta_l1_lin=_restore_layout(delta_l1_lin),
                delta_l2_lum_lin=_restore_layout(delta_l2_lum_lin),
                l2_gain_field=s_l2[0] if single else s_l2,
                displacement_field=c1.displacement[0] if single else c1.displacement,
                taper_mask=f_geo[0] if single else f_geo,
                jnd_mask=m_jnd[0] if single else m_jnd,
                telemetry=telemetry,
            )


def compose_dual_layer_cloak(
    srgb_image: Any,
    signed_distance: Any,
    u_spec_rg: Any,
    u_spec_by: Any,
    u_macro: Any,
    k_lens: Any,
    psi_l2: Any,
    *,
    w_stiff: Any | None = None,
    config: DualLayerConfig = DualLayerConfig(),
    compute_perceptual_metrics: bool = True,
) -> DualLayerOutput:
    """Functional wrapper around ``DualLayerCompositor``."""
    return DualLayerCompositor(config)(
        srgb_image,
        signed_distance,
        u_spec_rg=u_spec_rg,
        u_spec_by=u_spec_by,
        u_macro=u_macro,
        k_lens=k_lens,
        psi_l2=psi_l2,
        w_stiff=w_stiff,
        compute_perceptual_metrics=compute_perceptual_metrics,
    )
