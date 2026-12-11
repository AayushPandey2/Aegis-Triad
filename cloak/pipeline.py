"""Phase 1 deterministic Cloak engine composing the verified mathematical primitives.

Wires together the core formulas end-to-end on sRGB images:
- Key derivation & keyed orthogonal mixing (Formulas 08, 40)
- Color space, BT.709 orthonormal basis & isoluminant projection (Formulas 01, 02, 03, 16, 17)
- Spatial raised-cosine taper, Fourier band energy, Haar DWT & structure tensor (Formulas 04, 05, 20, 39)
- Cubic B-spline control lattice, stationary Lie flow, Jacobian barrier & bending energy (Formulas 11, 12, 14, 15)
- Bounded tanh shaping, SSIM/MS-SSIM & stelaCSF viewing calibration (Formulas 10, 18, 32, 33, 43)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike, NDArray

from cloak.color import (
    BT709_WEIGHTS,
    ciede2000,
    iso_to_rgb,
    linear_to_srgb,
    orthogonality_residual,
    project_parallel,
    rgb_to_iso,
    srgb_to_lab,
    srgb_to_linear,
)
from cloak.compositor import (
    DualLayerConfig,
    DualLayerOutput,
    compose_dual_layer_cloak,
)
from cloak.crypto_keying import hkdf_sha256, keyed_haar_orthogonal_matrix
from cloak.geometry import (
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
)
from cloak.recapture import (
    RecaptureParams,
    RecaptureRetentionReport,
    recapture_band_cosine_retention,
)
from cloak.spatial import (
    haar_dwt2d_level2,
    haar_idwt2d_level2,
    outside_energy_fraction,
    raised_cosine_taper,
    spectral_band_energy_fraction,
    structure_tensor,
    structure_tensor_eigenvalues,
)
from cloak.wavetfno import (
    DualStiefelKeys,
    DualSubspaceWaveTFNO,
    WaveTFNOConfig,
    WaveTFNOOutput,
    build_wavetfno_input,
    derive_dual_stiefel_keys,
)


@dataclass(frozen=True)
class CloakConfig:
    """Configuration for the Phase 1 deterministic Cloak pipeline."""

    skirt_width: float = 48.0
    chroma_amplitude: float = 0.015
    warp_amplitude_px: float = 0.75
    bspline_grid: tuple[int, int] = (8, 8)
    lie_steps: int = 6
    jacobian_tau: float = 0.91
    structure_sigma: float = 1.0
    structure_rho: float = 2.0
    tanh_scale: float = 4.0
    band_low_frac: float = 0.04
    band_high_frac: float = 0.35
    display_width_cm: float = 15.0
    viewing_distance_cm: float = 45.0
    adapting_luminance_cd_m2: float = 100.0


@dataclass(frozen=True)
class CloakReport:
    """Quantitative verification telemetry produced by a Phase 1 cloak pass."""

    pre_clip_orthogonality_residual: float
    outside_mask_energy_fraction: float
    spectral_band_energy_fraction: float
    min_jacobian_det: float
    mean_jacobian_barrier: float
    thin_plate_bending_energy: float
    mean_ciede2000: float
    p95_ciede2000: float
    ssim_score: float
    ms_ssim_score: float
    stelacsf_reference_threshold: float
    haar_level2_roundtrip_error: float


@dataclass(frozen=True)
class CloakOutput:
    """Result of the Phase 1 deterministic Cloak pipeline."""

    cloaked_srgb: NDArray[np.float64]
    isoluminant_delta_linear: NDArray[np.float64]
    displacement_field: NDArray[np.float64]
    taper_mask: NDArray[np.float64]
    report: CloakReport


def elliptical_signed_distance(
    height: int,
    width: int,
    *,
    center_yx: tuple[float, float] | None = None,
    radii_yx: tuple[float, float] | None = None,
) -> NDArray[np.float64]:
    """Build a smooth approximate signed distance field (positive inside ellipse, in pixels)."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive integers.")
    cy, cx = center_yx if center_yx is not None else ((height - 1) / 2.0, (width - 1) / 2.0)
    ry, rx = radii_yx if radii_yx is not None else (0.38 * height, 0.32 * width)
    if ry <= 0.0 or rx <= 0.0:
        raise ValueError("Ellipse radii must be strictly positive.")

    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    ny = (yy - cy) / ry
    nx = (xx - cx) / rx
    norm_r = np.hypot(ny, nx)
    mean_r = math.sqrt(ry * rx)
    return (1.0 - norm_r) * mean_r


def _frequency_band_mask(height: int, width: int, low_frac: float, high_frac: float) -> NDArray[np.bool_]:
    fy = np.fft.fftfreq(height)
    fx = np.fft.fftfreq(width)
    fr = np.hypot(fy[:, None], fx[None, :])
    return (fr >= low_frac) & (fr <= high_frac)


def _seed_from_hkdf(ikm: bytes, salt: bytes | None, info: bytes) -> np.random.Generator:
    okm = hkdf_sha256(ikm, 32, salt=salt, info=info)
    return np.random.Generator(np.random.PCG64(int.from_bytes(okm, "big")))


def _validate_config(config: CloakConfig) -> None:
    if not math.isfinite(config.skirt_width) or config.skirt_width <= 0.0:
        raise ValueError(f"config.skirt_width must be finite and > 0, got {config.skirt_width}")
    if not math.isfinite(config.chroma_amplitude) or config.chroma_amplitude < 0.0:
        raise ValueError(f"config.chroma_amplitude must be finite and >= 0, got {config.chroma_amplitude}")
    if not math.isfinite(config.warp_amplitude_px) or config.warp_amplitude_px < 0.0:
        raise ValueError(f"config.warp_amplitude_px must be finite and >= 0, got {config.warp_amplitude_px}")
    gh, gw = config.bspline_grid
    if gh < 1 or gw < 1:
        raise ValueError(f"config.bspline_grid dimensions must be >= 1, got {config.bspline_grid}")
    if config.lie_steps < 0:
        raise ValueError(f"config.lie_steps must be >= 0, got {config.lie_steps}")
    if not math.isfinite(config.jacobian_tau) or config.jacobian_tau >= 1.0:
        raise ValueError(f"config.jacobian_tau must be finite and < 1, got {config.jacobian_tau}")
    if not (0.0 <= config.band_low_frac <= config.band_high_frac):
        raise ValueError(
            f"Frequency band fractions must satisfy 0 <= low <= high, got ({config.band_low_frac}, {config.band_high_frac})"
        )


def apply_phase1_cloak(
    srgb_image: ArrayLike,
    signed_distance: ArrayLike,
    ikm: bytes,
    *,
    salt: bytes | None = None,
    context: bytes = b"cloak:phase1:v1",
    config: CloakConfig = CloakConfig(),
) -> CloakOutput:
    """Run the complete Phase 1 deterministic cloaking and telemetry pipeline.

    Args:
        srgb_image: Input sRGB image of shape (H, W, 3) with values in [0, 1].
        signed_distance: Signed distance field d(p) of shape (H, W) in pixels (> 0 inside ROI).
        ikm: Secret input key material bytes for HKDF-SHA256.
        salt: Optional salt bytes for HKDF-SHA256.
        context: Domain-separation context bytes.
        config: CloakConfig controlling geometry, chromatic perturbation, and viewing model.

    Returns:
        CloakOutput containing the cloaked sRGB image, intermediate fields, and CloakReport.
    """
    _validate_config(config)
    img = np.asarray(srgb_image, dtype=np.float64)
    dist = np.asarray(signed_distance, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected sRGB image of shape (H, W, 3), got {img.shape}")
    h, w, _ = img.shape
    if h < 3 or w < 3:
        raise ValueError(f"Expected sRGB image spatial dimensions at least (3, 3), got {(h, w)}")
    if dist.shape != (h, w):
        raise ValueError(f"signed_distance shape {dist.shape} must match image spatial shape {(h, w)}")
    if not np.all(np.isfinite(dist)):
        raise ValueError("signed_distance must contain only finite values.")
    if np.any((img < 0.0) | (img > 1.0)) or not np.all(np.isfinite(img)):
        raise ValueError("srgb_image must contain finite values in [0, 1].")

    # 1. sRGB -> linear RGB (Formula 16) -> BT.709 orthonormal coordinates (Formula 01)
    lin_rgb = srgb_to_linear(img)
    iso = rgb_to_iso(lin_rgb)
    luminance_ch = iso[..., 0]

    # 2. Spatial C^1 raised-cosine taper (Formula 04)
    taper = raised_cosine_taper(dist, skirt_width=config.skirt_width)

    # 3. Structure-tensor texture guidance (Formula 39) + bounded tanh shaping (Formula 10)
    j11, j12, j22 = structure_tensor(
        luminance_ch, sigma=config.structure_sigma, rho=config.structure_rho
    )
    lam_plus, lam_minus = structure_tensor_eigenvalues(j11, j12, j22)
    texture_energy = np.maximum(0.0, lam_plus + lam_minus)
    med_tex = float(np.median(texture_energy))
    norm_tex = texture_energy / (med_tex + 1e-6)
    texture_weight = 0.5 + 0.5 * bounded_tanh(norm_tex, r=1.0, s=config.tanh_scale)

    # 4. Keyed band-limited isoluminant opponent perturbation (Formulas 01, 02, 05, 08, 40)
    band_mask = _frequency_band_mask(h, w, config.band_low_frac, config.band_high_frac)
    rng_chroma = _seed_from_hkdf(ikm, salt, context + b":chroma")
    raw_noise = rng_chroma.standard_normal((h, w, 2))
    # Band-pass filter in Fourier domain so energy concentrates in target band B
    spec_noise = np.fft.fft2(raw_noise, axes=(0, 1))
    spec_noise *= band_mask[:, :, None]
    carrier = np.real(np.fft.ifft2(spec_noise, axes=(0, 1)))
    carrier_std = float(np.std(carrier))
    if carrier_std > 0.0:
        carrier = carrier / carrier_std

    # Mix opponent channels with a keyed Haar-uniform 2x2 orthogonal matrix Q_H (Formula 08)
    q_opp = keyed_haar_orthogonal_matrix(2, ikm, salt=salt, context=context + b":haar-opp")
    mixed_opp = carrier @ q_opp.T

    # Assemble purely isoluminant perturbation in BT.709 basis (zero luminance coordinate)
    iso_delta = np.zeros_like(iso)
    iso_delta[..., 1:] = (
        config.chroma_amplitude * taper[:, :, None] * texture_weight[:, :, None] * mixed_opp
    )
    delta_lin = iso_to_rgb(iso_delta)

    # Verify exact pre-clip orthogonality against BT.709 luminance normal (Formula 02)
    lum_part = project_parallel(lin_rgb, BT709_WEIGHTS)
    ortho_res = orthogonality_residual(lum_part, delta_lin)

    # Measure outside-mask energy fraction (Formula 04) and spectral band energy (Formula 05)
    has_delta_energy = float(np.sum(delta_lin * delta_lin)) > 0.0
    outside_frac = outside_energy_fraction(dist, delta_lin) if has_delta_energy else 0.0
    band_frac = (
        spectral_band_energy_fraction(delta_lin, band_mask, spatial_axes=(0, 1))
        if has_delta_energy
        else 1.0
    )

    # 5. Keyed smooth cubic B-spline velocity + stationary Lie flow warp (Formulas 11, 12, 14, 15)
    rng_warp = _seed_from_hkdf(ikm, salt, context + b":warp")
    gh, gw = config.bspline_grid
    ctrl = rng_warp.standard_normal((2, gh, gw))
    # Zero boundary controls so velocity vanishes smoothly near borders
    if gh >= 3 and gw >= 3:
        ctrl[:, 0, :] = 0.0
        ctrl[:, -1, :] = 0.0
        ctrl[:, :, 0] = 0.0
        ctrl[:, :, -1] = 0.0
    ctrl_max = float(np.max(np.abs(ctrl)))
    if ctrl_max > 0.0:
        ctrl = ctrl / ctrl_max

    yy = np.linspace(0.0, float(gh - 1), h, dtype=np.float64)
    xx = np.linspace(0.0, float(gw - 1), w, dtype=np.float64)
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    raw_vel = cubic_bspline_eval_2d(ctrl, np.stack([grid_y, grid_x], axis=0))
    vel = config.warp_amplitude_px * raw_vel * taper[None, :, :]

    # Integrate stationary Lie flow exp(v) and enforce strict Jacobian feasibility det(J) > tau
    disp = lie_flow_scaling_and_squaring(vel, steps=config.lie_steps, border_mode="clamp")
    _, det_j = jacobian_2d(disp, is_displacement=True)
    min_det = float(np.min(det_j))
    scale_guard = 1.0
    while min_det <= config.jacobian_tau + 1e-4 and scale_guard > 1e-12:
        scale_guard *= 0.5
        disp = lie_flow_scaling_and_squaring(
            vel * scale_guard, steps=config.lie_steps, border_mode="clamp"
        )
        _, det_j = jacobian_2d(disp, is_displacement=True)
        min_det = float(np.min(det_j))
    if min_det <= config.jacobian_tau:
        disp = np.zeros_like(vel)
        _, det_j = jacobian_2d(disp, is_displacement=True)
        min_det = float(np.min(det_j))

    barrier_vals = jacobian_determinant_barrier(det_j, tau=config.jacobian_tau)
    mean_barrier = float(np.mean(barrier_vals))
    bend_energy = thin_plate_bending_energy(disp, mean=True)

    # 6. Apply isoluminant perturbation + diffeomorphic warp in linear RGB, then encode sRGB
    perturbed_lin = lin_rgb + delta_lin
    warped_lin = warp_image_bilinear(perturbed_lin, disp, channels_last=True, border_mode="clamp")
    cloaked_srgb = linear_to_srgb(warped_lin, clip=True)

    # 7. Perceptual & wavelet verification telemetry (Formulas 03, 17, 18, 20, 32, 33, 43)
    lab_orig = srgb_to_lab(img)
    lab_cloak = srgb_to_lab(cloaked_srgb)
    de00_map = ciede2000(lab_orig, lab_cloak)
    mean_de00 = float(np.mean(de00_map))
    p95_de00 = float(np.percentile(de00_map, 95.0))

    win_s = min(11, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1)
    win_s = max(3, win_s)
    ssim_val = ssim(img, cloaked_srgb, data_range=1.0, win_size=win_s, padding="reflect")

    # Select feasible number of MS-SSIM scales for image resolution
    max_scales = min(5, int(math.floor(math.log2(min(h, w)))) - 1)
    max_scales = max(1, max_scales)
    if max_scales == len(MSSSIM_DEFAULT_WEIGHTS):
        base_weights: tuple[float, ...] = MSSSIM_DEFAULT_WEIGHTS
    else:
        raw_w = MSSSIM_DEFAULT_WEIGHTS[:max_scales]
        w_sum = sum(raw_w)
        base_weights = tuple(w_i / w_sum for w_i in raw_w)
    ms_ssim_val = ms_ssim(
        img,
        cloaked_srgb,
        data_range=1.0,
        weights=base_weights,
        win_size=win_s,
        padding="reflect",
    )

    # Viewing-calibrated stelaCSF reference threshold at mid-band spatial frequency (Formulas 18, 43)
    theta_deg = float(subtended_visual_angle_deg(config.display_width_cm, config.viewing_distance_cm))
    mid_cycles = 0.5 * (config.band_low_frac + config.band_high_frac) * w
    f_cpd = max(0.1, float(angular_spatial_frequency_cpd(mid_cycles, config.display_width_cm, config.viewing_distance_cm)))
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

    # 2-level Haar DWT round-trip check on divisible-by-4 crop (Formula 20)
    h4 = (h // 4) * 4
    w4 = (w // 4) * 4
    if h4 >= 4 and w4 >= 4:
        ch_first = np.moveaxis(cloaked_srgb[:h4, :w4, :], -1, 0)
        dwt2 = haar_dwt2d_level2(ch_first, mode="packet")
        recon = haar_idwt2d_level2(dwt2, mode="packet")
        haar_err = float(np.max(np.abs(recon - ch_first)))
    else:
        haar_err = 0.0

    report = CloakReport(
        pre_clip_orthogonality_residual=ortho_res,
        outside_mask_energy_fraction=outside_frac,
        spectral_band_energy_fraction=band_frac,
        min_jacobian_det=min_det,
        mean_jacobian_barrier=mean_barrier,
        thin_plate_bending_energy=bend_energy,
        mean_ciede2000=mean_de00,
        p95_ciede2000=p95_de00,
        ssim_score=ssim_val,
        ms_ssim_score=ms_ssim_val,
        stelacsf_reference_threshold=csf_thresh,
        haar_level2_roundtrip_error=haar_err,
    )
    return CloakOutput(
        cloaked_srgb=cloaked_srgb,
        isoluminant_delta_linear=delta_lin,
        displacement_field=disp,
        taper_mask=taper,
        report=report,
    )


@dataclass(frozen=True)
class AegisV5Config:
    """End-to-end configuration for the Aegis-Triad v5.1 Phase 1 pipeline."""

    wavetfno: WaveTFNOConfig = WaveTFNOConfig()
    compositor: DualLayerConfig = DualLayerConfig()
    recapture: RecaptureParams = RecaptureParams.gate9_canonical()


@dataclass(frozen=True)
class AegisV5Output:
    """Complete result from an Aegis-Triad v5.1 Phase 1 end-to-end pass."""

    compositor_output: DualLayerOutput
    generator_output: WaveTFNOOutput
    stiefel_keys: DualStiefelKeys
    recapture_retention: RecaptureRetentionReport | None

    @property
    def cloaked_srgb(self) -> NDArray[np.float64]:
        return self.compositor_output.cloaked_srgb


def run_aegis_v5_phase1(
    srgb_image: ArrayLike,
    signed_distance: ArrayLike,
    ikm: bytes,
    *,
    e_tsem: ArrayLike | None = None,
    e_pu: ArrayLike | None = None,
    w_stiff: ArrayLike | None = None,
    salt: bytes | None = None,
    context: bytes = b"aegis-triad:v5.1",
    generator: DualSubspaceWaveTFNO | None = None,
    config: AegisV5Config = AegisV5Config(),
    evaluate_recapture: bool = False,
) -> AegisV5Output:
    """Run the full Aegis-Triad v5.1 Phase 1 Dual-Subspace WaveTFNO + Compositor pipeline.

    Args:
        srgb_image: Input portrait in IEC sRGB [0, 1] of shape (H, W, 3) with H, W divisible by 4.
        signed_distance: Signed distance field d(p) of shape (H, W) in pixels (> 0 inside ROI).
        ikm: Secret input key material bytes for HKDF-SHA256 dual Stiefel keys.
        e_tsem: Optional Layer 1 non-living semantic target embedding of shape (embed_dim,).
        e_pu: Optional Layer 2 cryptographic phantom identity embedding of shape (embed_dim,).
        w_stiff: Optional facial warp stiffness weight map W_stiff of shape (H, W).
        salt: Optional HKDF salt bytes.
        context: HKDF domain-separation context bytes.
        generator: Optional pre-instantiated DualSubspaceWaveTFNO (reused across portraits).
        config: AegisV5Config bundling WaveTFNO, DualLayerCompositor, and Recapture configs.
        evaluate_recapture: If True, also measure Gate 9 recapture band cosine retention.

    Returns:
        AegisV5Output bundling DualLayerOutput, WaveTFNOOutput, DualStiefelKeys, and optional recapture report.
    """
    gen = generator if generator is not None else DualSubspaceWaveTFNO(config.wavetfno)
    subspace_dim = gen.config.hidden_channels // 2
    keys = derive_dual_stiefel_keys(
        ikm, subspace_dim=subspace_dim, salt=salt, context=context + b":stiefel"
    )

    # Derive deterministic target embeddings if not explicitly supplied
    embed_dim = gen.config.embed_dim
    if e_tsem is None:
        rng_t = _seed_from_hkdf(ikm, salt, context + b":e_tsem")
        tsem_vec = rng_t.standard_normal(embed_dim)
        tsem_vec /= float(np.linalg.norm(tsem_vec))
    else:
        tsem_vec = np.asarray(e_tsem, dtype=np.float64)

    if e_pu is None:
        rng_p = _seed_from_hkdf(ikm, salt, context + b":e_pu")
        pu_vec = rng_p.standard_normal(embed_dim)
        pu_vec /= float(np.linalg.norm(pu_vec))
    else:
        pu_vec = np.asarray(e_pu, dtype=np.float64)

    x0 = build_wavetfno_input(
        srgb_image,
        signed_distance,
        w_stiff=w_stiff,
        skirt_width=config.compositor.skirt_width,
    )
    gen_out = gen.forward(x0, tsem_vec, pu_vec, keys)

    comp_out = compose_dual_layer_cloak(
        srgb_image=srgb_image,
        signed_distance=signed_distance,
        u_spec_rg=gen_out.u_spec_rg[0],
        u_spec_by=gen_out.u_spec_by[0],
        u_macro=gen_out.u_macro[0],
        k_lens=gen_out.k_raw[0],
        psi_l2=gen_out.psi_l2[0],
        w_stiff=w_stiff,
        config=config.compositor,
    )

    retention: RecaptureRetentionReport | None = None
    if evaluate_recapture:
        x_warp_srgb = linear_to_srgb(np.clip(comp_out.x_warp_lin, 0.0, 1.0), clip=True)
        x_l2_srgb = linear_to_srgb(np.clip(comp_out.x_l2_lin, 0.0, 1.0), clip=True)
        retention = recapture_band_cosine_retention(
            clean_srgb=x_warp_srgb,
            cloaked_srgb=comp_out.cloaked_srgb,
            orig_l2_lum_lin=comp_out.delta_l2_lum_lin,
            orig_l1_chroma_lin=comp_out.delta_l1_lin,
            x_l2_srgb=x_l2_srgb,
            params=config.recapture,
            l2_band_cycles=config.compositor.l2_band_cycles,
            l1_band_cycles=config.compositor.l1_band_cycles,
        )

    return AegisV5Output(
        compositor_output=comp_out,
        generator_output=gen_out,
        stiefel_keys=keys,
        recapture_retention=retention,
    )
