"""Color-space transformations, orthogonal projections, and CIEDE2000.

Implements verified formulas:
- 01: BT.709 orthonormal color basis (M_iso)
- 02: Pointwise orthogonal color projections (P_parallel, P_perp)
- 03: CIELAB transform and hue under linear-light gain
- 16: IEC 61966-2-1 sRGB <-> linear RGB transfer functions
- 17: CIEDE2000 color difference (Sharma, Wu & Dalal 2005)
"""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike, NDArray

# Formula 01: Exact BT.709 luminance weights w = (2126, 7152, 722)^T / 10000
BT709_A = 2126.0
BT709_B = 7152.0
BT709_C = 722.0
BT709_WEIGHTS: NDArray[np.float64] = (
    np.array([BT709_A, BT709_B, BT709_C], dtype=np.float64) / 10000.0
)

# IEC 61966-2-1 sRGB linear RGB -> CIE XYZ (D65) matrix and reference white
SRGB_TO_XYZ_D65: NDArray[np.float64] = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
D65_WHITE: NDArray[np.float64] = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# Formula 03: CIELAB piecewise threshold constant delta = 6/29
CIELAB_DELTA = 6.0 / 29.0
CIELAB_DELTA3 = CIELAB_DELTA**3
CIELAB_LINEAR_SLOPE = 1.0 / (3.0 * CIELAB_DELTA**2)
CIELAB_LINEAR_OFFSET = 4.0 / 29.0

# Formula 16: Published IEC 61966-2-1 rounded thresholds
SRGB_LINEAR_THRESHOLD = 0.0031308
SRGB_GAMMA_THRESHOLD = 0.04045


def bt709_orthonormal_basis() -> NDArray[np.float64]:
    """Return the right-handed 3x3 BT.709 orthonormal basis M_iso (Formula 01).

    Rows are:
      e1 = (a, b, c) / B                   (luminance unit normal)
      e2 = (b, -a, 0) / A                  (isoluminant red-green opponent)
      e3 = (a*c, b*c, -A^2) / (A*B)        (isoluminant yellow-blue opponent)
    satisfying M_iso @ M_iso.T = I and det(M_iso) = +1.
    """
    a, b, c = BT709_A, BT709_B, BT709_C
    cap_a = math.hypot(a, b)
    cap_b = math.sqrt(a * a + b * b + c * c)
    return np.array(
        [
            [a / cap_b, b / cap_b, c / cap_b],
            [b / cap_a, -a / cap_a, 0.0],
            [(a * c) / (cap_a * cap_b), (b * c) / (cap_a * cap_b), -cap_a / cap_b],
        ],
        dtype=np.float64,
    )


def rgb_to_iso(rgb: ArrayLike) -> NDArray[np.float64]:
    """Transform linear RGB (..., 3) into BT.709 orthonormal basis coordinates."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got shape {arr.shape}")
    m_iso = bt709_orthonormal_basis()
    return arr @ m_iso.T


def iso_to_rgb(iso: ArrayLike) -> NDArray[np.float64]:
    """Transform BT.709 orthonormal coordinates (..., 3) back to linear RGB."""
    arr = np.asarray(iso, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got shape {arr.shape}")
    m_iso = bt709_orthonormal_basis()
    return arr @ m_iso


def orthogonal_projections(
    e: ArrayLike, *, normalize: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct orthogonal projection matrices P_parallel and P_perp (Formula 02).

    Args:
        e: 1D direction vector in R^d (e.g. R^3 luminance normal).
        normalize: If True, normalize e to unit length; if False, require unit norm.

    Returns:
        (P_parallel, P_perp) where P_parallel = e e^T and P_perp = I - e e^T.
    """
    vec = np.asarray(e, dtype=np.float64).reshape(-1)
    if vec.size == 0:
        raise ValueError("Direction vector e must be non-empty.")
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("Direction vector e must be finite and nonzero.")
    if normalize:
        unit = vec / norm
    else:
        if not math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Expected unit vector e, got ||e||_2 = {norm}")
        unit = vec
    p_par = np.outer(unit, unit)
    p_perp = np.eye(unit.size, dtype=np.float64) - p_par
    return p_par, p_perp


def project_parallel(x: ArrayLike, e: ArrayLike) -> NDArray[np.float64]:
    """Project vectors (..., d) onto span(e) via P_parallel = e e^T."""
    arr = np.asarray(x, dtype=np.float64)
    p_par, _ = orthogonal_projections(e, normalize=True)
    if arr.shape[-1] != p_par.shape[0]:
        raise ValueError(f"Dimension mismatch: x last axis {arr.shape[-1]} vs e dim {p_par.shape[0]}")
    return arr @ p_par.T


def project_perpendicular(x: ArrayLike, e: ArrayLike) -> NDArray[np.float64]:
    """Project vectors (..., d) onto e^perp via P_perp = I - e e^T."""
    arr = np.asarray(x, dtype=np.float64)
    _, p_perp = orthogonal_projections(e, normalize=True)
    if arr.shape[-1] != p_perp.shape[0]:
        raise ValueError(f"Dimension mismatch: x last axis {arr.shape[-1]} vs e dim {p_perp.shape[0]}")
    return arr @ p_perp.T


def orthogonality_residual(a_par: ArrayLike, b_perp: ArrayLike) -> float:
    """Compute max_p |a_par(p)^T b_perp(p)| across all spatial positions (Formula 02)."""
    a = np.asarray(a_par, dtype=np.float64)
    b = np.asarray(b_perp, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    dots = np.sum(a * b, axis=-1)
    return float(np.max(np.abs(dots))) if dots.size > 0 else 0.0


def linear_to_srgb(linear: ArrayLike, *, clip: bool = False) -> NDArray[np.float64]:
    """Encode linear-light values in [0, 1] to IEC sRGB (Formula 16)."""
    arr = np.asarray(linear, dtype=np.float64)
    if clip:
        arr = np.clip(arr, 0.0, 1.0)
    mask = arr <= SRGB_LINEAR_THRESHOLD
    safe_pos = np.where(mask, 1.0, arr)
    out = np.where(
        mask,
        12.92 * arr,
        1.055 * np.power(safe_pos, 1.0 / 2.4) - 0.055,
    )
    return out


def srgb_to_linear(srgb: ArrayLike, *, clip: bool = False) -> NDArray[np.float64]:
    """Decode IEC sRGB values in [0, 1] to linear-light RGB (Formula 16)."""
    arr = np.asarray(srgb, dtype=np.float64)
    if clip:
        arr = np.clip(arr, 0.0, 1.0)
    mask = arr <= SRGB_GAMMA_THRESHOLD
    safe_pos = np.where(mask, 1.0, (arr + 0.055) / 1.055)
    out = np.where(
        mask,
        arr / 12.92,
        np.power(safe_pos, 2.4),
    )
    return out


def cielab_f(q: ArrayLike) -> NDArray[np.float64]:
    """Evaluate the CIE 1976 piecewise transfer function f(q) (Formula 03)."""
    arr = np.asarray(q, dtype=np.float64)
    cubic_mask = arr > CIELAB_DELTA3
    safe_pos = np.where(cubic_mask, arr, 1.0)
    return np.where(
        cubic_mask,
        np.cbrt(safe_pos),
        arr * CIELAB_LINEAR_SLOPE + CIELAB_LINEAR_OFFSET,
    )


def linear_rgb_to_xyz(rgb: ArrayLike) -> NDArray[np.float64]:
    """Convert linear sRGB (..., 3) to CIE XYZ using the D65 matrix."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got shape {arr.shape}")
    return arr @ SRGB_TO_XYZ_D65.T


def xyz_to_lab(
    xyz: ArrayLike, white_point: ArrayLike = D65_WHITE
) -> NDArray[np.float64]:
    """Convert CIE XYZ (..., 3) to CIELAB (L*, a*, b*) (Formula 03)."""
    arr = np.asarray(xyz, dtype=np.float64)
    wp = np.asarray(white_point, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got shape {arr.shape}")
    if wp.shape != (3,) or not np.all(np.isfinite(wp)) or np.any(wp <= 0.0):
        raise ValueError("Reference white point must be a finite strictly positive 3-vector.")
    r = arr / wp
    f_r = cielab_f(r)
    l_star = 116.0 * f_r[..., 1] - 16.0
    a_star = 500.0 * (f_r[..., 0] - f_r[..., 1])
    b_star = 200.0 * (f_r[..., 1] - f_r[..., 2])
    return np.stack([l_star, a_star, b_star], axis=-1)


def srgb_to_lab(
    srgb: ArrayLike, white_point: ArrayLike = D65_WHITE, *, clip: bool = False
) -> NDArray[np.float64]:
    """Convert sRGB (..., 3) directly to CIELAB via Formulas 16 and 03."""
    return xyz_to_lab(linear_rgb_to_xyz(srgb_to_linear(srgb, clip=clip)), white_point=white_point)


def lab_hue_deg(a_star: ArrayLike, b_star: ArrayLike) -> NDArray[np.float64]:
    """Compute CIELAB hue angle in degrees via atan2(b*, a*) (Formula 03)."""
    return np.degrees(np.arctan2(np.asarray(b_star, dtype=np.float64), np.asarray(a_star, dtype=np.float64)))


def hue_difference_deg(h1_deg: ArrayLike, h2_deg: ArrayLike) -> NDArray[np.float64]:
    """Compute signed shortest angular difference h2 - h1 in (-180, 180] degrees (Formula 03)."""
    diff_rad = np.radians(np.asarray(h2_deg, dtype=np.float64) - np.asarray(h1_deg, dtype=np.float64))
    return np.degrees(np.arctan2(np.sin(diff_rad), np.cos(diff_rad)))


def ciede2000(
    lab1: ArrayLike,
    lab2: ArrayLike,
    *,
    k_l: float = 1.0,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> NDArray[np.float64]:
    """Compute CIEDE2000 color difference Delta E_00 (Formula 17).

    Matches Sharma, Wu & Dalal (2005), including zero-chroma and near-180 deg
    hue-wrapping branches.

    Args:
        lab1: Reference CIELAB colors of shape (..., 3).
        lab2: Sample CIELAB colors of shape (..., 3), broadcast-compatible with lab1.
        k_l, k_c, k_h: Parametric weighting factors (default 1.0).

    Returns:
        Delta E_00 values of broadcasted leading shape (...).
    """
    if not (
        math.isfinite(k_l) and k_l > 0.0
        and math.isfinite(k_c) and k_c > 0.0
        and math.isfinite(k_h) and k_h > 0.0
    ):
        raise ValueError("Parametric weights k_l, k_c, k_h must be finite and strictly positive.")

    c1_lab = np.asarray(lab1, dtype=np.float64)
    c2_lab = np.asarray(lab2, dtype=np.float64)
    if c1_lab.shape[-1] != 3 or c2_lab.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got {c1_lab.shape} and {c2_lab.shape}")

    l1, a1, b1 = c1_lab[..., 0], c1_lab[..., 1], c1_lab[..., 2]
    l2, a2, b2 = c2_lab[..., 0], c2_lab[..., 1], c2_lab[..., 2]

    # Step 1: Neutral-chroma correction G and primed coordinates
    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar**7
    twenty_five7 = 25.0**7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + twenty_five7)))

    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)

    h1p_raw = np.mod(np.degrees(np.arctan2(b1, a1p)), 360.0)
    h2p_raw = np.mod(np.degrees(np.arctan2(b2, a2p)), 360.0)
    # Guard IEEE-754 float64 edge case where np.mod(-tiny, 360.0) == 360.0
    h1p = np.where((c1p == 0.0) | (h1p_raw >= 360.0), 0.0, h1p_raw)
    h2p = np.where((c2p == 0.0) | (h2p_raw >= 360.0), 0.0, h2p_raw)

    # Step 2: Primed differences Delta L', Delta C', Delta h', Delta H'
    d_lp = l2 - l1
    d_cp = c2p - c1p

    c_prod = c1p * c2p
    dh_raw = h2p - h1p
    d_hp_nonzero = np.where(
        dh_raw > 180.0,
        dh_raw - 360.0,
        np.where(dh_raw < -180.0, dh_raw + 360.0, dh_raw),
    )
    d_hp = np.where(c_prod == 0.0, 0.0, d_hp_nonzero)
    d_cap_hp = 2.0 * np.sqrt(c_prod) * np.sin(np.radians(0.5 * d_hp))

    # Step 3: Primed averages L'_bar, C'_bar, h'_bar
    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1p + c2p)

    h_sum = h1p + h2p
    h_abs_diff = np.abs(h1p - h2p)
    h_bar_p_nonzero = np.where(
        h_abs_diff <= 180.0,
        0.5 * h_sum,
        np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
    )
    h_bar_p = np.where(c_prod == 0.0, h_sum, h_bar_p_nonzero)

    # Step 4: Fitted corrections T, S_L, S_C, S_H, Delta theta, R_T
    t_factor = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    l_diff_sq = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_diff_sq) / np.sqrt(20.0 + l_diff_sq)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t_factor

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + twenty_five7))
    r_t = -r_c * np.sin(np.radians(2.0 * d_theta))

    # Step 5: Combine normalized terms
    d_l = d_lp / (k_l * s_l)
    d_c = d_cp / (k_c * s_c)
    d_h = d_cap_hp / (k_h * s_h)

    sq = d_l * d_l + d_c * d_c + d_h * d_h + r_t * d_c * d_h
    return np.sqrt(np.maximum(0.0, sq))
