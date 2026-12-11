"""Aegis-Triad v5.1 Dual-Layer Pointwise-Orthogonal Linear-Light Compositor.

Composes both adversarial defense layers strictly in linear light before final
IEC 61966-2-1 sRGB encoding:
- Carrier I (Layer 2 Geometry): Smooth Macro Lie-Group Diffeomorphism exp(v)
  from a 16x16 Uniform Cubic B-Spline control lattice (strictly zero u_micro)
  plus Brown-Conrady radial lens distortion, weighted by facial stiffness
  W_stiff and the 48 px C^1 raised-cosine taper F_geo, guarded by det(J) >= 0.91
  and thin-plate bending energy (Formulas 04, 11, 12, 13, 14, 15).
- Carrier II (Layer 2 Illumination): Linear-light multiplicative illumination
  in [4..12] cyc/img luminance e_1, producing exact zero CIELAB hue shift
  within the cubic branch (Formula 03) and a luminance-axis perturbation
  delta_L2_lum = P_||(x_L2 - x_warp) strictly parallel to e_1.
- Carrier III (Layer 1 Isoluminant Chroma): Mid-band [12..24] cyc/img
  isoluminant opponent chroma in span(e_2, e_3) (Formula 01), multiplied
  Post-IFFT by 48 px F_geo and Post-Warp M_JND(x_warp) (Formulas 04, 05, 10,
  19, 39), guaranteeing:
    * 0.000% spatial leakage outside F_geo,
    * > 99.95% spectral energy below 38 cyc/img,
    * zero luminance leak w_BT709^T delta_L1 == 0 (< 1e-14),
    * exact pointwise orthogonality delta_L1(p)^T delta_L2_lum(p) == 0 (< 1e-14)
      per Formula 02's exact projected-term scope.
- Final composition: x_lin_out = clip(x_L2 + delta_L1, 0, 1) -> IEC sRGB (Formula 16).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike, NDArray

from cloak.color import (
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
from cloak.geometry import (
    brown_conrady_distort,
    cubic_bspline_eval_2d,
    jacobian_2d,
    jacobian_determinant_barrier,
    lie_flow_scaling_and_squaring,
    thin_plate_bending_energy,
    warp_image_bilinear,
)
from cloak.metrics import MSSSIM_DEFAULT_WEIGHTS, ms_ssim, ssim
from cloak.neural_ops import bounded_tanh
from cloak.psychophysics import (
    angular_spatial_frequency_cpd,
    stelacsf_sensitivity,
    subtended_visual_angle_deg,
    threshold_modulation,
    weber_fechner_jnd,
)
from cloak.spatial import (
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

    displacement: NDArray[np.float64]  # (2, H, W)
    velocity: NDArray[np.float64]  # (2, H, W)
    det_jacobian: NDArray[np.float64]  # (H, W)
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
    """Full output bundle from the Aegis-Triad v5.1 Dual-Layer Compositor."""

    cloaked_srgb: NDArray[np.float64]
    x_lin_out: NDArray[np.float64]
    x_warp_lin: NDArray[np.float64]
    x_l2_lin: NDArray[np.float64]
    delta_l1_lin: NDArray[np.float64]
    delta_l2_lum_lin: NDArray[np.float64]
    l2_gain_field: NDArray[np.float64]
    displacement_field: NDArray[np.float64]
    taper_mask: NDArray[np.float64]
    jnd_mask: NDArray[np.float64]
    telemetry: DualLayerTelemetry


def frequency_radius_cycles(height: int, width: int) -> NDArray[np.float64]:
    """Return 2D radial DFT frequency grid in cycles per image."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    fy = np.fft.fftfreq(height) * float(height)
    fx = np.fft.fftfreq(width) * float(width)
    return np.hypot(fy[:, None], fx[None, :])


def bandpass_filter_cycles(
    field: ArrayLike,
    low_cycles: float,
    high_cycles: float,
    *,
    normalize_std: bool = True,
) -> NDArray[np.float64]:
    """Strictly band-pass filter a 2D (H, W) or (H, W, C) field in cycles/image."""
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D field, got shape {arr.shape}")
    if not (math.isfinite(low_cycles) and math.isfinite(high_cycles)):
        raise ValueError("Bandpass frequencies must be finite.")
    if low_cycles < 0.0 or high_cycles < low_cycles:
        raise ValueError(f"Invalid frequency band [{low_cycles}, {high_cycles}]")

    h, w = arr.shape[0], arr.shape[1]
    fr = frequency_radius_cycles(h, w)
    mask = (fr >= low_cycles) & (fr <= high_cycles)
    spec = np.fft.fft2(arr, axes=(0, 1))
    if arr.ndim == 3:
        spec *= mask[:, :, None]
    else:
        spec *= mask
    filtered = np.real(np.fft.ifft2(spec, axes=(0, 1)))
    if normalize_std:
        std = float(np.std(filtered))
        if std > 1e-12:
            filtered = filtered / std
    return filtered


def facial_stiffness_map(
    height: int,
    width: int,
    *,
    center_yx: tuple[float, float] | None = None,
    radii_yx: tuple[float, float] | None = None,
    landmark_stiffness: float = 0.35,
) -> NDArray[np.float64]:
    """Build smooth facial warp stiffness weight map W_stiff in [landmark_stiffness, 1.0].

    Applies lower warp mobility (higher stiffness) over central eye/nose/mouth
    landmarks so macro diffeomorphisms remain anatomically natural while still
    permitting smooth peripheral contour deformation.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive.")
    if not (0.0 < landmark_stiffness <= 1.0):
        raise ValueError(f"landmark_stiffness must lie in (0, 1], got {landmark_stiffness}")

    cy, cx = center_yx if center_yx is not None else ((height - 1) / 2.0, (width - 1) / 2.0)
    ry, rx = radii_yx if radii_yx is not None else (0.375 * height, 0.32 * width)
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    ny = (yy - cy) / ry
    nx = (xx - cx) / rx

    # Smooth Gaussian dips at eye pair, nose bridge, and mouth region
    left_eye = np.exp(-((ny + 0.16) ** 2 / 0.03 + (nx + 0.30) ** 2 / 0.04))
    right_eye = np.exp(-((ny + 0.16) ** 2 / 0.03 + (nx - 0.30) ** 2 / 0.04))
    nose = np.exp(-((ny - 0.05) ** 2 / 0.05 + (nx) ** 2 / 0.025))
    mouth = np.exp(-((ny - 0.34) ** 2 / 0.025 + (nx) ** 2 / 0.07))
    landmark_field = np.clip(left_eye + right_eye + 0.7 * nose + 0.85 * mouth, 0.0, 1.0)
    return 1.0 - (1.0 - landmark_stiffness) * landmark_field


def post_warp_jnd_mask(
    x_warp_lin: ArrayLike,
    *,
    weber_k: float = 0.02,
    weber_l0: float = 0.05,
    structure_sigma: float = 1.5,
    structure_rho: float = 4.0,
    envelope_sigma: float = 10.0,
    jnd_floor: float = 0.35,
) -> NDArray[np.float64]:
    """Compute Post-Warp Perceptual JND Mask M_JND(x_warp) in [jnd_floor, 1.0].

    Combines regularized Weber-Fechner luminance threshold (Formula 19) with
    structure-tensor texture contrast masking (Formula 39) shaped via bounded
    tanh (Formula 10) and pooled with a smooth Gaussian CSF envelope so that
    Post-IFFT multiplication by F_geo * M_JND(x_warp) preserves > 99.95%
    spectral energy below 38 cyc/img (Formula 05).
    """
    arr = np.asarray(x_warp_lin, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected linear RGB image (H, W, 3), got {arr.shape}")
    if not (0.0 < jnd_floor <= 1.0):
        raise ValueError(f"jnd_floor must lie in (0, 1], got {jnd_floor}")

    lum = np.maximum(0.0, arr @ BT709_WEIGHTS)
    wf = weber_fechner_jnd(lum, k=weber_k, l0=weber_l0)
    wf_max = float(np.max(wf))
    wf_norm = wf / wf_max if wf_max > 0.0 else np.ones_like(wf)

    j11, j12, j22 = structure_tensor(lum, sigma=structure_sigma, rho=structure_rho)
    lam_plus, lam_minus = structure_tensor_eigenvalues(j11, j12, j22)
    tex_energy = np.maximum(0.0, lam_plus + lam_minus)
    tex_scale = float(np.median(tex_energy)) + 1e-6
    tex_mask = 0.5 + 0.5 * bounded_tanh(tex_energy / tex_scale, r=1.0, s=4.0)

    combined = jnd_floor + (1.0 - jnd_floor) * (0.55 * wf_norm + 0.45 * tex_mask)
    # Smooth pooling envelope limits mask bandwidth to < ~10 cyc/img
    sigma_eff = min(envelope_sigma, max(1.0, min(arr.shape[0], arr.shape[1]) / 24.0))
    smooth_jnd = gaussian_smooth_2d(combined, sigma=sigma_eff)
    max_val = float(np.max(smooth_jnd))
    if max_val > 0.0:
        smooth_jnd = smooth_jnd / max_val
    return np.clip(smooth_jnd, jnd_floor, 1.0)


def compose_carrier1_diffeomorphism(
    u_macro: ArrayLike,
    k_lens: ArrayLike,
    f_geo: ArrayLike,
    w_stiff: ArrayLike | None = None,
    *,
    macro_warp_amplitude_px: float = 1.25,
    lens_max_k1: float = 0.015,
    lens_max_k2: float = 0.005,
    lie_steps: int = 6,
    jacobian_tau: float = 0.91,
) -> Carrier1Result:
    """Build Carrier I: 16x16 Macro Cubic B-Spline Lie flow + Brown-Conrady Lens (zero u_micro).

    Args:
        u_macro: Macro B-spline control lattice of shape (2, Gh, Gw) (typically (2, 16, 16)).
        k_lens: Radial Brown-Conrady parameters (k1, k2) (unbounded raw or pre-bounded).
        f_geo: 48 px C^1 spatial taper mask of shape (H, W) in [0, 1].
        w_stiff: Optional facial stiffness weight map of shape (H, W) in (0, 1].
        macro_warp_amplitude_px: Maximum macro velocity amplitude in pixels.
        lens_max_k1, lens_max_k2: Soft tanh bounds on radial lens coefficients.
        lie_steps: Scaling-and-squaring steps for exp(v).
        jacobian_tau: Strict lower bound for det(J) > tau (default 0.91).
    """
    ctrl = np.asarray(u_macro, dtype=np.float64)
    lens = np.asarray(k_lens, dtype=np.float64).reshape(-1)
    taper = np.asarray(f_geo, dtype=np.float64)
    if ctrl.ndim != 3 or ctrl.shape[0] != 2:
        raise ValueError(f"Expected u_macro shape (2, Gh, Gw), got {ctrl.shape}")
    if lens.size < 2 or not np.all(np.isfinite(lens[:2])):
        raise ValueError(f"Expected k_lens with at least 2 finite entries (k1, k2), got {lens.shape}")
    if taper.ndim != 2:
        raise ValueError(f"Expected 2D f_geo mask, got shape {taper.shape}")

    h, w = taper.shape
    if w_stiff is None:
        stiff = np.ones((h, w), dtype=np.float64)
    else:
        stiff = np.asarray(w_stiff, dtype=np.float64)
        if stiff.shape != (h, w) or not np.all(np.isfinite(stiff)) or np.any(stiff < 0.0):
            raise ValueError(
                f"w_stiff must be finite, non-negative, and match f_geo shape {(h, w)}, got {stiff.shape}"
            )

    # Zero border knots so cubic B-spline field vanishes cleanly at lattice boundary
    ctrl_clean = ctrl.copy()
    gh, gw = ctrl_clean.shape[1], ctrl_clean.shape[2]
    if gh >= 3 and gw >= 3:
        ctrl_clean[:, 0, :] = 0.0
        ctrl_clean[:, -1, :] = 0.0
        ctrl_clean[:, :, 0] = 0.0
        ctrl_clean[:, :, -1] = 0.0
    c_max = float(np.max(np.abs(ctrl_clean)))
    if c_max > 1.0:
        ctrl_clean = ctrl_clean / c_max

    yy_ctrl = np.linspace(0.0, float(gh - 1), h, dtype=np.float64)
    xx_ctrl = np.linspace(0.0, float(gw - 1), w, dtype=np.float64)
    gy_c, gx_c = np.meshgrid(yy_ctrl, xx_ctrl, indexing="ij")
    v_macro = macro_warp_amplitude_px * cubic_bspline_eval_2d(
        ctrl_clean, np.stack([gy_c, gx_c], axis=0)
    )

    # Brown-Conrady radial lens velocity component in normalized centered coords [-1, 1]
    k1 = lens_max_k1 * math.tanh(float(lens[0]))
    k2 = lens_max_k2 * math.tanh(float(lens[1]))
    yn = np.linspace(-1.0, 1.0, h, dtype=np.float64)
    xn = np.linspace(-1.0, 1.0, w, dtype=np.float64)
    ny, nx = np.meshgrid(yn, xn, indexing="ij")
    xd, yd = brown_conrady_distort(nx, ny, k1=k1, k2=k2)
    v_lens_y = (yd - ny) * (0.5 * (h - 1))
    v_lens_x = (xd - nx) * (0.5 * (w - 1))
    v_lens = np.stack([v_lens_y, v_lens_x], axis=0)

    # Weight combined macro + lens velocity by W_stiff and 48 px F_geo (zero outside d <= 0)
    vel = (v_macro + v_lens) * (stiff * taper)[None, :, :]

    # Integrate stationary Lie flow exp(v) with strict Jacobian feasibility guard det(J) >= tau
    disp = lie_flow_scaling_and_squaring(vel, steps=lie_steps, border_mode="clamp")
    # Zero any floating-point residual outside strict support of F_geo
    support_mask = (taper > 0.0).astype(np.float64)
    disp = disp * support_mask[None, :, :]
    _, det_j = jacobian_2d(disp, is_displacement=True)
    min_det = float(np.min(det_j))
    scale_guard = 1.0
    while min_det <= jacobian_tau + 1e-4 and scale_guard > 1e-12:
        scale_guard *= 0.5
        disp = lie_flow_scaling_and_squaring(
            vel * scale_guard, steps=lie_steps, border_mode="clamp"
        )
        disp = disp * support_mask[None, :, :]
        _, det_j = jacobian_2d(disp, is_displacement=True)
        min_det = float(np.min(det_j))
    if min_det <= jacobian_tau:
        scale_guard = 0.0
        disp = np.zeros_like(vel)
        _, det_j = jacobian_2d(disp, is_displacement=True)
        min_det = float(np.min(det_j))

    mean_barrier = float(np.mean(jacobian_determinant_barrier(det_j, tau=jacobian_tau)))
    bend = thin_plate_bending_energy(disp, mean=True)
    return Carrier1Result(
        displacement=disp,
        velocity=vel * scale_guard,
        det_jacobian=det_j,
        min_jacobian_det=min_det,
        mean_jacobian_barrier=mean_barrier,
        thin_plate_bending_energy=bend,
        scale_guard_applied=scale_guard,
    )


def _measure_cubic_branch_hue_shift(
    x_before_lin: NDArray[np.float64],
    x_after_lin: NDArray[np.float64],
    active_mask: NDArray[np.bool_],
) -> tuple[float, float]:
    """Measure max |Delta h| (deg) on non-neutral cubic-branch pixels (Formula 03)."""
    xyz1 = linear_rgb_to_xyz(x_before_lin)
    xyz2 = linear_rgb_to_xyz(x_after_lin)
    r1 = xyz1 / D65_WHITE[None, None, :]
    r2 = xyz2 / D65_WHITE[None, None, :]
    in_cubic = np.all(r1 > CIELAB_DELTA3, axis=-1) & np.all(r2 > CIELAB_DELTA3, axis=-1)

    lab1 = xyz_to_lab(xyz1)
    lab2 = xyz_to_lab(xyz2)
    chroma1 = np.hypot(lab1[..., 1], lab1[..., 2])
    chroma2 = np.hypot(lab2[..., 1], lab2[..., 2])
    valid = active_mask & in_cubic & (chroma1 > 1.0) & (chroma2 > 1.0)

    active_count = int(np.sum(active_mask))
    valid_count = int(np.sum(valid))
    frac = float(valid_count / active_count) if active_count > 0 else 0.0
    if valid_count == 0:
        return 0.0, 0.0

    h1 = lab_hue_deg(lab1[..., 1][valid], lab1[..., 2][valid])
    h2 = lab_hue_deg(lab2[..., 1][valid], lab2[..., 2][valid])
    dh = np.abs(hue_difference_deg(h1, h2))
    return float(np.max(dh)), frac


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


def compose_dual_layer_cloak(
    srgb_image: ArrayLike,
    signed_distance: ArrayLike,
    u_spec_rg: ArrayLike,
    u_spec_by: ArrayLike,
    u_macro: ArrayLike,
    k_lens: ArrayLike,
    psi_l2: ArrayLike,
    *,
    w_stiff: ArrayLike | None = None,
    config: DualLayerConfig = DualLayerConfig(),
    compute_perceptual_metrics: bool = True,
) -> DualLayerOutput:
    """Execute the complete Aegis-Triad v5.1 Dual-Layer Pointwise-Orthogonal Compositor.

    Args:
        srgb_image: Clean portrait in IEC sRGB [0, 1], shape (H, W, 3).
        signed_distance: Pixel signed distance d(p) (> 0 inside portrait ROI), shape (H, W).
        u_spec_rg, u_spec_by: Raw Layer 1 opponent chroma carrier fields, each (H, W).
        u_macro: Layer 2 macro cubic B-spline control lattice, shape (2, 16, 16) (or (2, Gh, Gw)).
        k_lens: Layer 2 Brown-Conrady radial lens parameters (k1, k2).
        psi_l2: Raw Layer 2 luminance illumination carrier field, shape (H, W).
        w_stiff: Optional facial stiffness weight map W_stiff, shape (H, W).
        config: DualLayerConfig.

    Returns:
        DualLayerOutput containing cloaked sRGB, intermediate linear fields, and DualLayerTelemetry.
    """
    _validate_dual_layer_config(config)

    img = np.asarray(srgb_image, dtype=np.float64)
    dist = np.asarray(signed_distance, dtype=np.float64)
    rg_raw = np.asarray(u_spec_rg, dtype=np.float64)
    by_raw = np.asarray(u_spec_by, dtype=np.float64)
    psi_raw = np.asarray(psi_l2, dtype=np.float64)

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected srgb_image shape (H, W, 3), got {img.shape}")
    h, w, _ = img.shape
    if h < 8 or w < 8:
        raise ValueError(f"Expected image dimensions at least (8, 8), got {(h, w)}")
    if np.any((img < 0.0) | (img > 1.0)) or not np.all(np.isfinite(img)):
        raise ValueError("srgb_image must contain finite values in [0, 1].")
    for name, field in (
        ("signed_distance", dist),
        ("u_spec_rg", rg_raw),
        ("u_spec_by", by_raw),
        ("psi_l2", psi_raw),
    ):
        if field.shape != (h, w) or not np.all(np.isfinite(field)):
            raise ValueError(f"{name} must be finite with shape {(h, w)}, got {field.shape}")

    # 1. Decode sRGB -> Linear Light (Formula 16) and build 48 px C^1 F_geo (Formula 04)
    x_lin = srgb_to_linear(img)
    f_geo = raised_cosine_taper(dist, skirt_width=config.skirt_width)
    if w_stiff is None:
        stiff = facial_stiffness_map(h, w)
    else:
        stiff = np.asarray(w_stiff, dtype=np.float64)
        if stiff.shape != (h, w) or not np.all(np.isfinite(stiff)) or np.any(stiff < 0.0):
            raise ValueError(
                f"w_stiff must be finite, non-negative, and match image shape {(h, w)}, got {stiff.shape}"
            )

    # 2. Carrier I: Smooth Macro Lie Diffeomorphism + Brown-Conrady Lens (zero u_micro)
    c1 = compose_carrier1_diffeomorphism(
        u_macro=u_macro,
        k_lens=k_lens,
        f_geo=f_geo,
        w_stiff=stiff,
        macro_warp_amplitude_px=config.macro_warp_amplitude_px,
        lens_max_k1=config.lens_max_k1,
        lens_max_k2=config.lens_max_k2,
        lie_steps=config.lie_steps,
        jacobian_tau=config.jacobian_tau,
    )
    x_warp_lin = warp_image_bilinear(x_lin, c1.displacement, channels_last=True, border_mode="clamp")

    # 3. Post-Warp Perceptual JND Mask M_JND(x_warp)
    m_jnd = post_warp_jnd_mask(
        x_warp_lin,
        weber_k=config.weber_k,
        weber_l0=config.weber_l0,
        structure_sigma=config.jnd_structure_sigma,
        structure_rho=config.jnd_structure_rho,
        envelope_sigma=config.jnd_envelope_sigma,
        jnd_floor=config.jnd_floor,
    )

    # 4. Carrier II: Linear-Light Multiplicative Illumination in [4..12] cyc/img Luminance e_1
    # Soft-compress raw spikes BEFORE bandpass so spectrum stays strictly in-band.
    psi_std = float(np.std(psi_raw))
    psi_pre = np.tanh(psi_raw / psi_std) if psi_std > 1e-12 else psi_raw
    psi_bp = bandpass_filter_cycles(
        psi_pre, config.l2_band_cycles[0], config.l2_band_cycles[1], normalize_std=True
    )
    # Smooth highlight headroom guard prevents bright specular regions from clipping > 1.0
    sigma_hi = min(config.jnd_envelope_sigma, max(1.0, min(h, w) / 24.0))
    hi_guard = gaussian_smooth_2d(
        np.clip((1.0 - np.max(x_warp_lin, axis=-1)) / 0.15, 0.05, 1.0), sigma=sigma_hi
    )
    # Smooth C^inf saturation preserves strict positivity (1 + s_l2 > 0.10) without hard-clip kinks
    s_raw = config.illumination_amplitude * f_geo * hi_guard * psi_bp
    s_cap = 0.90
    s_l2 = s_cap * np.tanh(s_raw / s_cap)
    x_l2_lin = x_warp_lin * (1.0 + s_l2[:, :, None])
    # Exact e_1 luminance-axis projection of Carrier II (Formula 02)
    delta_l2_lum_lin = project_parallel(x_l2_lin - x_warp_lin, BT709_WEIGHTS)

    # Measure CIELAB hue shift under linear-light multiplicative gain on cubic-branch pixels (Formula 03)
    hue_shift_cubic, cubic_frac = _measure_cubic_branch_hue_shift(
        x_warp_lin, x_l2_lin, active_mask=(f_geo > 0.0)
    )

    # 5. Carrier III: Mid-Band [12..24] cyc/img Isoluminant Opponent Chroma (e_2, e_3)
    # Soft-compress raw spikes BEFORE bandpass, then multiply Post-IFFT by 48 px F_geo * M_JND(x_warp)
    opp_raw = np.stack([rg_raw, by_raw], axis=-1)
    opp_std = float(np.std(opp_raw))
    opp_pre = np.tanh(opp_raw / opp_std) if opp_std > 1e-12 else opp_raw
    opp_bp = bandpass_filter_cycles(
        opp_pre,
        config.l1_band_cycles[0],
        config.l1_band_cycles[1],
        normalize_std=True,
    )
    iso_delta_l1 = np.zeros_like(x_warp_lin)
    iso_delta_l1[..., 1:] = config.chroma_amplitude * (f_geo * m_jnd)[:, :, None] * opp_bp
    delta_l1_lin = iso_to_rgb(iso_delta_l1)

    # 6. Final linear-light composition -> IEC sRGB (Formula 16)
    x_lin_out = np.clip(x_l2_lin + delta_l1_lin, 0.0, 1.0)
    cloaked_srgb = linear_to_srgb(x_lin_out, clip=True)

    # 7. Verification telemetry
    max_lum_leak = float(np.max(np.abs(delta_l1_lin @ BT709_WEIGHTS)))
    ortho_res = orthogonality_residual(delta_l2_lum_lin, delta_l1_lin)

    has_l1 = float(np.sum(delta_l1_lin * delta_l1_lin)) > 0.0
    has_l2 = float(np.sum(s_l2 * s_l2)) > 0.0
    outside_l1 = outside_energy_fraction(dist, delta_l1_lin) if has_l1 else 0.0
    outside_l2 = outside_energy_fraction(dist, s_l2) if has_l2 else 0.0

    fr = frequency_radius_cycles(h, w)
    mask_38 = fr <= config.freqpure_cutoff_cycles
    e38_l1 = (
        spectral_band_energy_fraction(delta_l1_lin, mask_38, spatial_axes=(0, 1)) if has_l1 else 1.0
    )
    # Measure Carrier II spectral confinement on the emitted [4..12] illumination gain field s_l2
    e38_l2 = (
        spectral_band_energy_fraction(s_l2, mask_38, spatial_axes=(0, 1))
        if has_l2
        else 1.0
    )

    # Perceptual quality telemetry
    if compute_perceptual_metrics:
        lab_orig = srgb_to_lab(img)
        lab_cloak = srgb_to_lab(cloaked_srgb)
        de00_map = ciede2000(lab_orig, lab_cloak)
        mean_de00 = float(np.mean(de00_map))
        p95_de00 = float(np.percentile(de00_map, 95.0))

        win_s = max(3, min(11, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1))
        ssim_val = ssim(img, cloaked_srgb, data_range=1.0, win_size=win_s, padding="reflect")
        max_scales = max(1, min(5, int(math.floor(math.log2(min(h, w)))) - 1))
        raw_w = MSSSIM_DEFAULT_WEIGHTS[:max_scales]
        ms_weights = (
            MSSSIM_DEFAULT_WEIGHTS
            if max_scales == len(MSSSIM_DEFAULT_WEIGHTS)
            else tuple(wi / sum(raw_w) for wi in raw_w)
        )
        ms_ssim_val = ms_ssim(
            img,
            cloaked_srgb,
            data_range=1.0,
            weights=ms_weights,
            win_size=win_s,
            padding="reflect",
        )
    else:
        mean_de00 = math.nan
        p95_de00 = math.nan
        ssim_val = math.nan
        ms_ssim_val = math.nan

    theta_deg = float(subtended_visual_angle_deg(config.display_width_cm, config.viewing_distance_cm))
    mid_cyc = 0.5 * (config.l1_band_cycles[0] + config.l1_band_cycles[1])
    f_cpd = max(
        0.1,
        float(angular_spatial_frequency_cpd(mid_cyc, config.display_width_cm, config.viewing_distance_cm)),
    )
    area_deg2 = theta_deg * (theta_deg * h / w)
    csf_s = float(
        stelacsf_sensitivity(
            f_cpd,
            0.0,
            config.adapting_luminance_cd_m2,
            area_deg2,
            eccentricity=0.0,
            theta=0.0,
        )
    )
    csf_thresh = float(threshold_modulation(csf_s))

    telemetry = DualLayerTelemetry(
        max_luminance_leak_l1=max_lum_leak,
        pointwise_orthogonality_residual=ortho_res,
        cubic_branch_max_hue_shift_deg=hue_shift_cubic,
        cubic_branch_pixel_fraction=cubic_frac,
        outside_mask_leak_l1=outside_l1,
        outside_mask_leak_l2=outside_l2,
        l1_energy_below_38=e38_l1,
        l2_energy_below_38=e38_l2,
        min_jacobian_det=c1.min_jacobian_det,
        mean_jacobian_barrier=c1.mean_jacobian_barrier,
        thin_plate_bending_energy=c1.thin_plate_bending_energy,
        mean_ciede2000=mean_de00,
        p95_ciede2000=p95_de00,
        ssim_score=ssim_val,
        ms_ssim_score=ms_ssim_val,
        stelacsf_reference_threshold=csf_thresh,
    )
    return DualLayerOutput(
        cloaked_srgb=cloaked_srgb,
        x_lin_out=x_lin_out,
        x_warp_lin=x_warp_lin,
        x_l2_lin=x_l2_lin,
        delta_l1_lin=delta_l1_lin,
        delta_l2_lum_lin=delta_l2_lum_lin,
        l2_gain_field=s_l2,
        displacement_field=c1.displacement,
        taper_mask=f_geo,
        jnd_mask=m_jnd,
        telemetry=telemetry,
    )
