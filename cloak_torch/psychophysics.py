"""Differentiable PyTorch human visual system psychophysics: viewing geometry, Weber-Fechner, and stelaCSF.

Ports verified Phase 1 formulas from ``cloak.psychophysics``:
- 18: Contrast sensitivity, subtended visual angle, and angular spatial frequency (cpd)
- 19: Regularized Weber-Fechner luminance threshold and integrated perceptual scale
- 43: stelaCSF achromatic contrast-sensitivity model (Mantiuk, Ashraf & Chapiro 2022)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor


def _infer_dtype_device(*items: Any) -> tuple[torch.dtype, torch.device]:
    tensor_dtypes: list[torch.dtype] = []
    devices: list[torch.device] = []
    for item in items:
        if isinstance(item, Tensor):
            devices.append(item.device)
            if item.is_floating_point():
                tensor_dtypes.append(item.dtype)
    if devices:
        dev = devices[0]
        for other in devices[1:]:
            if other != dev:
                raise ValueError(f"All input tensors must reside on the same device, got {dev} and {other}.")
    else:
        dev = torch.device("cpu")

    if tensor_dtypes:
        dtype = tensor_dtypes[0]
        for other_dt in tensor_dtypes[1:]:
            dtype = torch.promote_types(dtype, other_dt)
        return dtype, dev

    for item in items:
        if isinstance(item, np.ndarray) and item.dtype == np.float32:
            return torch.float32, dev
    return torch.float64, dev


def _as_float_tensor(
    x: Any,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> Tensor:
    if isinstance(x, Tensor):
        target_dtype = dtype if dtype is not None else (x.dtype if x.is_floating_point() else torch.float64)
        target_device = device if device is not None else x.device
        return x.to(dtype=target_dtype, device=target_device)
    if dtype is None:
        if isinstance(x, np.ndarray) and x.dtype == np.float32:
            target_dtype = torch.float32
        else:
            target_dtype = torch.float64
    else:
        target_dtype = dtype
    target_device = device if device is not None else torch.device("cpu")
    return torch.as_tensor(x, dtype=target_dtype, device=target_device)


def subtended_visual_angle_deg(width: Any, distance: Any) -> Tensor:
    """Compute full horizontal subtended visual angle Theta in degrees (Formula 18)."""
    dtype, device = _infer_dtype_device(width, distance)
    w = _as_float_tensor(width, dtype=dtype, device=device)
    d = _as_float_tensor(distance, dtype=dtype, device=device)
    if (
        not (bool(torch.all(torch.isfinite(w)).item()) and bool(torch.all(torch.isfinite(d)).item()))
        or bool(torch.any(w <= 0.0).item())
        or bool(torch.any(d <= 0.0).item())
    ):
        raise ValueError("Display width and viewing distance must be finite and strictly positive.")
    return (360.0 / math.pi) * torch.atan(w / (2.0 * d))


def angular_spatial_frequency_cpd(cycles: Any, width: Any, distance: Any) -> Tensor:
    """Compute mean angular spatial frequency f_cpd = k / Theta in cycles/degree (Formula 18)."""
    dtype, device = _infer_dtype_device(cycles, width, distance)
    k = _as_float_tensor(cycles, dtype=dtype, device=device)
    w = _as_float_tensor(width, dtype=dtype, device=device)
    d = _as_float_tensor(distance, dtype=dtype, device=device)
    if not bool(torch.all(torch.isfinite(k)).item()) or bool(torch.any(k < 0.0).item()):
        raise ValueError("Cycle count k must be finite and non-negative.")
    theta = subtended_visual_angle_deg(w, d)
    return k / theta


def threshold_modulation(sensitivity: Any) -> Tensor:
    """Compute threshold modulation m_th = 1 / S_c (Formula 18)."""
    s = _as_float_tensor(sensitivity)
    if not bool(torch.all(torch.isfinite(s)).item()) or bool(torch.any(s <= 0.0).item()):
        raise ValueError("Contrast sensitivity S_c must be finite and strictly positive.")
    return 1.0 / s


def threshold_normalized_contrast(modulation: Any, sensitivity: Any) -> Tensor:
    """Compute threshold-normalized contrast amplitude m * S_c = m / m_th (Formula 18)."""
    dtype, device = _infer_dtype_device(modulation, sensitivity)
    m = _as_float_tensor(modulation, dtype=dtype, device=device)
    s = _as_float_tensor(sensitivity, dtype=dtype, device=device)
    if not bool(torch.all(torch.isfinite(s)).item()) or bool(torch.any(s <= 0.0).item()):
        raise ValueError("Contrast sensitivity S_c must be finite and strictly positive.")
    return m * s


def weber_fechner_jnd(luminance: Any, *, k: float, l0: float) -> Tensor:
    """Evaluate regularized local Weber threshold Delta L_JND = k (L + L_0) (Formula 19)."""
    if k <= 0.0 or not math.isfinite(k):
        raise ValueError(f"Weber fraction k must be finite and positive, got {k}")
    if l0 <= 0.0 or not math.isfinite(l0):
        raise ValueError(f"Offset luminance L_0 must be finite and positive, got {l0}")
    lum = _as_float_tensor(luminance)
    if not bool(torch.all(torch.isfinite(lum)).item()) or bool(torch.any(lum < 0.0).item()):
        raise ValueError("Physical luminance L must be finite and non-negative.")
    return k * (lum + l0)


def weber_fechner_perceptual_diff(
    luminance: Any, l_ref: Any, *, k: float, l0: float
) -> Tensor:
    """Evaluate integrated perceptual difference P(L) - P(L_ref) (Formula 19)."""
    if k <= 0.0 or not math.isfinite(k):
        raise ValueError(f"Weber fraction k must be finite and positive, got {k}")
    if l0 <= 0.0 or not math.isfinite(l0):
        raise ValueError(f"Offset luminance L_0 must be finite and positive, got {l0}")
    dtype, device = _infer_dtype_device(luminance, l_ref)
    lum = _as_float_tensor(luminance, dtype=dtype, device=device)
    ref = _as_float_tensor(l_ref, dtype=dtype, device=device)
    if (
        not (bool(torch.all(torch.isfinite(lum)).item()) and bool(torch.all(torch.isfinite(ref)).item()))
        or bool(torch.any(lum < 0.0).item())
        or bool(torch.any(ref < 0.0).item())
    ):
        raise ValueError("Physical luminance values L and L_ref must be finite and non-negative.")
    return torch.log((lum + l0) / (ref + l0)) / k


def weber_fechner_finite_jnd(luminance: Any, *, k: float, l0: float) -> Tensor:
    """Compute exact finite 1-JND luminance increment (L + L_0)(e^k - 1) (Formula 19)."""
    if k <= 0.0 or not math.isfinite(k):
        raise ValueError(f"Weber fraction k must be finite and positive, got {k}")
    if l0 <= 0.0 or not math.isfinite(l0):
        raise ValueError(f"Offset luminance L_0 must be finite and positive, got {l0}")
    lum = _as_float_tensor(luminance)
    if not bool(torch.all(torch.isfinite(lum)).item()) or bool(torch.any(lum < 0.0).item()):
        raise ValueError("Physical luminance L must be finite and non-negative.")
    return (lum + l0) * math.expm1(k)


def stelacsf_sensitivity(
    f: Any,
    nu: Any,
    luminance: Any,
    area: Any,
    *,
    eccentricity: Any = 0.0,
    theta: Any = 0.0,
) -> Tensor:
    """Evaluate the default achromatic stelaCSF reference model S (Formula 43)."""
    dtype, device = _infer_dtype_device(f, nu, luminance, area, eccentricity, theta)
    fa = _as_float_tensor(f, dtype=dtype, device=device)
    nua = _as_float_tensor(nu, dtype=dtype, device=device)
    la = _as_float_tensor(luminance, dtype=dtype, device=device)
    aa = _as_float_tensor(area, dtype=dtype, device=device)
    ea = _as_float_tensor(eccentricity, dtype=dtype, device=device)
    theta_raw = _as_float_tensor(theta, dtype=dtype, device=device)

    if not bool(torch.all(torch.isfinite(theta_raw)).item()):
        raise ValueError("Visual-field angle theta must be finite.")
    ta = torch.remainder(theta_raw, 360.0)

    if not bool(torch.all(torch.isfinite(fa)).item()) or bool(torch.any(fa <= 0.0).item()):
        raise ValueError("Spatial frequency f must be finite and strictly positive.")
    if not bool(torch.all(torch.isfinite(nua)).item()) or bool(torch.any(nua < 0.0).item()):
        raise ValueError("Temporal frequency nu must be finite and non-negative.")
    if not bool(torch.all(torch.isfinite(la)).item()) or bool(torch.any(la <= 0.0).item()):
        raise ValueError("Adapting luminance L must be finite and strictly positive.")
    if not bool(torch.all(torch.isfinite(aa)).item()) or bool(torch.any(aa <= 0.0).item()):
        raise ValueError("Stimulus area A must be finite and strictly positive.")
    if not bool(torch.all(torch.isfinite(ea)).item()) or bool(torch.any(ea < 0.0).item()):
        raise ValueError("Eccentricity e must be finite and non-negative.")

    # Step 1: Sustained and transient temporal responses (mask nu==0 before fractional powers for finite grad)
    nu_pos = nua > 0.0
    nu_safe = torch.where(nu_pos, nua, torch.ones_like(nua))
    nu_p1 = torch.where(nu_pos, torch.pow(nu_safe, 1.3314), torch.zeros_like(nua))
    nu_p2 = torch.where(nu_pos, torch.pow(nu_safe, 0.1898), torch.zeros_like(nua))
    r_s = torch.exp(-nu_p1 / 5.79336)
    r_t = torch.exp(-((nu_p2 - (5.0**0.1898)) ** 2) / 0.12314)

    # Step 2: Spatial area integration term
    a_c = 270.0 / (1.0 + (fa / 0.65) ** 2)
    area_term = fa * torch.sqrt(a_c / (1.0 + a_c / aa))

    # Step 3: Luminance-dependent heights and center frequencies
    high_lum_factor = -torch.expm1(-7.77268e9 * torch.log1p(7.54866e-7 / la))
    s_s = 68.9501 * torch.pow(1.0 + 59.5023 / la, -0.164274) * high_lum_factor
    f_s = 1.62144 * torch.pow(1.0 + 36.6565 / la, -0.255823)
    s_t = 57.3469 * torch.pow(la, 0.500846)
    f_t = 0.0267489

    # Log-parabola responses with low-frequency floor
    p_s_raw = torch.pow(10.0, -(torch.log10(fa / f_s) ** 2) / (2.0**0.000219263))
    p_t_raw = torch.pow(10.0, -(torch.log10(fa / f_t) ** 2) / (2.0**1.75147))
    p_s = torch.where(fa < f_s, torch.clamp(p_s_raw, min=1.0 - 0.103686), p_s_raw)
    p_t = torch.where(fa < f_t, torch.clamp(p_t_raw, min=1.0 - 0.000273289), p_t_raw)

    # Step 4: Eccentricity attenuation
    alpha = torch.clamp(torch.abs(ta - 180.0) / 90.0, max=1.0)
    d_ecc = alpha * 0.0296662 + (1.0 - alpha) * 0.0113638
    d_f = alpha * 0.0190062 + (1.0 - alpha) * 0.0193858
    ecc_factor = torch.pow(10.0, -ea * (d_ecc + fa * d_f))

    return ecc_factor * area_term * (r_s * s_s * p_s + r_t * s_t * p_t)
