"""Human visual system psychophysics: viewing geometry, Weber-Fechner, and stelaCSF.

Implements verified formulas:
- 18: Contrast sensitivity, subtended visual angle, and angular spatial frequency (cpd)
- 19: Regularized Weber-Fechner luminance threshold and integrated perceptual scale
- 43: stelaCSF achromatic contrast-sensitivity model (Mantiuk, Ashraf & Chapiro 2022)
"""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike, NDArray


def subtended_visual_angle_deg(width: ArrayLike, distance: ArrayLike) -> NDArray[np.float64]:
    """Compute full horizontal subtended visual angle Theta in degrees (Formula 18)."""
    w = np.asarray(width, dtype=np.float64)
    d = np.asarray(distance, dtype=np.float64)
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(d))) or np.any(w <= 0.0) or np.any(d <= 0.0):
        raise ValueError("Display width and viewing distance must be finite and strictly positive.")
    return (360.0 / math.pi) * np.arctan(w / (2.0 * d))


def angular_spatial_frequency_cpd(
    cycles: ArrayLike, width: ArrayLike, distance: ArrayLike
) -> NDArray[np.float64]:
    """Compute mean angular spatial frequency f_cpd = k / Theta in cycles/degree (Formula 18)."""
    k = np.asarray(cycles, dtype=np.float64)
    if not np.all(np.isfinite(k)) or np.any(k < 0.0):
        raise ValueError("Cycle count k must be finite and non-negative.")
    theta = subtended_visual_angle_deg(width, distance)
    return k / theta


def threshold_modulation(sensitivity: ArrayLike) -> NDArray[np.float64]:
    """Compute threshold modulation m_th = 1 / S_c (Formula 18)."""
    s = np.asarray(sensitivity, dtype=np.float64)
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError("Contrast sensitivity S_c must be finite and strictly positive.")
    return 1.0 / s


def threshold_normalized_contrast(
    modulation: ArrayLike, sensitivity: ArrayLike
) -> NDArray[np.float64]:
    """Compute threshold-normalized contrast amplitude m * S_c = m / m_th (Formula 18)."""
    m = np.asarray(modulation, dtype=np.float64)
    s = np.asarray(sensitivity, dtype=np.float64)
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError("Contrast sensitivity S_c must be finite and strictly positive.")
    return m * s


def weber_fechner_jnd(
    luminance: ArrayLike, *, k: float, l0: float
) -> NDArray[np.float64]:
    """Evaluate regularized local Weber threshold Delta L_JND = k (L + L_0) (Formula 19)."""
    if k <= 0.0 or not math.isfinite(k):
        raise ValueError(f"Weber fraction k must be finite and positive, got {k}")
    if l0 <= 0.0 or not math.isfinite(l0):
        raise ValueError(f"Offset luminance L_0 must be finite and positive, got {l0}")
    lum = np.asarray(luminance, dtype=np.float64)
    if not np.all(np.isfinite(lum)) or np.any(lum < 0.0):
        raise ValueError("Physical luminance L must be finite and non-negative.")
    return k * (lum + l0)


def weber_fechner_perceptual_diff(
    luminance: ArrayLike, l_ref: ArrayLike, *, k: float, l0: float
) -> NDArray[np.float64]:
    """Evaluate integrated perceptual difference P(L) - P(L_ref) (Formula 19)."""
    if k <= 0.0 or not math.isfinite(k):
        raise ValueError(f"Weber fraction k must be finite and positive, got {k}")
    if l0 <= 0.0 or not math.isfinite(l0):
        raise ValueError(f"Offset luminance L_0 must be finite and positive, got {l0}")
    lum = np.asarray(luminance, dtype=np.float64)
    ref = np.asarray(l_ref, dtype=np.float64)
    if not (np.all(np.isfinite(lum)) and np.all(np.isfinite(ref))) or np.any(lum < 0.0) or np.any(ref < 0.0):
        raise ValueError("Physical luminance values L and L_ref must be finite and non-negative.")
    return np.log((lum + l0) / (ref + l0)) / k


def weber_fechner_finite_jnd(
    luminance: ArrayLike, *, k: float, l0: float
) -> NDArray[np.float64]:
    """Compute exact finite 1-JND luminance increment (L + L_0)(e^k - 1) (Formula 19)."""
    if k <= 0.0 or not math.isfinite(k):
        raise ValueError(f"Weber fraction k must be finite and positive, got {k}")
    if l0 <= 0.0 or not math.isfinite(l0):
        raise ValueError(f"Offset luminance L_0 must be finite and positive, got {l0}")
    lum = np.asarray(luminance, dtype=np.float64)
    if not np.all(np.isfinite(lum)) or np.any(lum < 0.0):
        raise ValueError("Physical luminance L must be finite and non-negative.")
    return (lum + l0) * math.expm1(k)


def stelacsf_sensitivity(
    f: ArrayLike,
    nu: ArrayLike,
    luminance: ArrayLike,
    area: ArrayLike,
    *,
    eccentricity: ArrayLike = 0.0,
    theta: ArrayLike = 0.0,
) -> NDArray[np.float64]:
    """Evaluate the default achromatic stelaCSF reference model S (Formula 43).

    Args:
        f: Spatial frequency (> 0) in cycles per degree (cpd).
        nu: Temporal frequency (>= 0) in Hz.
        luminance: Adapting luminance L (> 0) in cd/m^2.
        area: Stimulus area A (> 0) in deg^2.
        eccentricity: Retinal eccentricity e (>= 0) in degrees.
        theta: Visual-field angle in degrees (normalized mod 360; 180 deg = nasal).

    Returns:
        Achromatic contrast sensitivity S > 0.
    """
    fa = np.asarray(f, dtype=np.float64)
    nua = np.asarray(nu, dtype=np.float64)
    la = np.asarray(luminance, dtype=np.float64)
    aa = np.asarray(area, dtype=np.float64)
    ea = np.asarray(eccentricity, dtype=np.float64)
    theta_raw = np.asarray(theta, dtype=np.float64)
    if not np.all(np.isfinite(theta_raw)):
        raise ValueError("Visual-field angle theta must be finite.")
    ta = np.mod(theta_raw, 360.0)

    if not np.all(np.isfinite(fa)) or np.any(fa <= 0.0):
        raise ValueError("Spatial frequency f must be finite and strictly positive.")
    if not np.all(np.isfinite(nua)) or np.any(nua < 0.0):
        raise ValueError("Temporal frequency nu must be finite and non-negative.")
    if not np.all(np.isfinite(la)) or np.any(la <= 0.0):
        raise ValueError("Adapting luminance L must be finite and strictly positive.")
    if not np.all(np.isfinite(aa)) or np.any(aa <= 0.0):
        raise ValueError("Stimulus area A must be finite and strictly positive.")
    if not np.all(np.isfinite(ea)) or np.any(ea < 0.0):
        raise ValueError("Eccentricity e must be finite and non-negative.")

    # Step 1: Sustained and transient temporal responses
    r_s = np.exp(-np.power(nua, 1.3314) / 5.79336)
    r_t = np.exp(-((np.power(nua, 0.1898) - (5.0**0.1898)) ** 2) / 0.12314)

    # Step 2: Spatial area integration term
    a_c = 270.0 / (1.0 + (fa / 0.65) ** 2)
    area_term = fa * np.sqrt(a_c / (1.0 + a_c / aa))

    # Step 3: Luminance-dependent heights and center frequencies
    # Use log1p/expm1 for high-luminance accuracy in [1 - (1 + 7.54866e-7/L)^(-7.77268e9)]
    high_lum_factor = -np.expm1(-7.77268e9 * np.log1p(7.54866e-7 / la))
    s_s = 68.9501 * np.power(1.0 + 59.5023 / la, -0.164274) * high_lum_factor
    f_s = 1.62144 * np.power(1.0 + 36.6565 / la, -0.255823)
    s_t = 57.3469 * np.power(la, 0.500846)
    f_t = 0.0267489

    # Log-parabola responses with low-frequency floor
    p_s_raw = np.power(10.0, -(np.log10(fa / f_s) ** 2) / (2.0**0.000219263))
    p_t_raw = np.power(10.0, -(np.log10(fa / f_t) ** 2) / (2.0**1.75147))
    p_s = np.where(fa < f_s, np.maximum(p_s_raw, 1.0 - 0.103686), p_s_raw)
    p_t = np.where(fa < f_t, np.maximum(p_t_raw, 1.0 - 0.000273289), p_t_raw)

    # Step 4: Eccentricity attenuation
    alpha = np.minimum(1.0, np.abs(ta - 180.0) / 90.0)
    d_ecc = alpha * 0.0296662 + (1.0 - alpha) * 0.0113638
    d_f = alpha * 0.0190062 + (1.0 - alpha) * 0.0193858
    ecc_factor = np.power(10.0, -ea * (d_ecc + fa * d_f))

    return ecc_factor * area_term * (r_s * s_s * p_s + r_t * s_t * p_t)
