"""Differentiable PyTorch color-space transformations, orthogonal projections, and CIEDE2000.

Ports verified Phase 1 formulas from ``cloak.color``:
- 01: BT.709 orthonormal color basis (M_iso)
- 02: Pointwise orthogonal color projections (P_parallel, P_perp)
- 03: CIELAB transform and hue under linear-light gain
- 16: IEC 61966-2-1 sRGB <-> linear RGB transfer functions
- 17: CIEDE2000 color difference (Sharma, Wu & Dalal 2005)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

# Formula 01: Exact BT.709 luminance weights w = (2126, 7152, 722)^T / 10000
BT709_A = 2126.0
BT709_B = 7152.0
BT709_C = 722.0
BT709_WEIGHTS: Tensor = (
    torch.tensor([BT709_A, BT709_B, BT709_C], dtype=torch.float64) / 10000.0
)

# IEC 61966-2-1 sRGB linear RGB -> CIE XYZ (D65) matrix and reference white
SRGB_TO_XYZ_D65: Tensor = torch.tensor(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=torch.float64,
)
D65_WHITE: Tensor = torch.tensor([0.95047, 1.00000, 1.08883], dtype=torch.float64)

# Formula 03: CIELAB piecewise threshold constant delta = 6/29
CIELAB_DELTA = 6.0 / 29.0
CIELAB_DELTA3 = CIELAB_DELTA**3
CIELAB_LINEAR_SLOPE = 1.0 / (3.0 * CIELAB_DELTA**2)
CIELAB_LINEAR_OFFSET = 4.0 / 29.0

# Formula 16: Published IEC 61966-2-1 rounded thresholds
SRGB_LINEAR_THRESHOLD = 0.0031308
SRGB_GAMMA_THRESHOLD = 0.04045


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


def _safe_hypot(x: Tensor, y: Tensor) -> Tensor:
    zero = (x == 0.0) & (y == 0.0)
    sx = torch.where(zero, torch.ones_like(x), x)
    sy = torch.where(zero, torch.zeros_like(y), y)
    return torch.where(zero, torch.zeros_like(sx), torch.hypot(sx, sy))


def _safe_atan2(y: Tensor, x: Tensor) -> Tensor:
    zero = (x == 0.0) & (y == 0.0)
    sx = torch.where(zero, torch.ones_like(x), x)
    sy = torch.where(zero, torch.zeros_like(y), y)
    return torch.where(zero, torch.zeros_like(sx), torch.atan2(sy, sx))


def _safe_sqrt(u: Tensor) -> Tensor:
    pos = u > 0.0
    su = torch.where(pos, u, torch.ones_like(u))
    return torch.where(pos, torch.sqrt(su), torch.zeros_like(u))


def bt709_orthonormal_basis(
    *, dtype: torch.dtype = torch.float64, device: torch.device | str | None = None
) -> Tensor:
    """Return the right-handed 3x3 BT.709 orthonormal basis M_iso (Formula 01)."""
    a, b, c = BT709_A, BT709_B, BT709_C
    cap_a = math.hypot(a, b)
    cap_b = math.sqrt(a * a + b * b + c * c)
    return torch.tensor(
        [
            [a / cap_b, b / cap_b, c / cap_b],
            [b / cap_a, -a / cap_a, 0.0],
            [(a * c) / (cap_a * cap_b), (b * c) / (cap_a * cap_b), -cap_a / cap_b],
        ],
        dtype=dtype,
        device=device,
    )


def rgb_to_iso(rgb: Any) -> Tensor:
    """Transform linear RGB (..., 3) into BT.709 orthonormal basis coordinates."""
    arr = _as_float_tensor(rgb)
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got shape {tuple(arr.shape)}")
    m_iso = bt709_orthonormal_basis(dtype=arr.dtype, device=arr.device)
    return arr @ m_iso.T


def iso_to_rgb(iso: Any) -> Tensor:
    """Transform BT.709 orthonormal coordinates (..., 3) back to linear RGB."""
    arr = _as_float_tensor(iso)
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got shape {tuple(arr.shape)}")
    m_iso = bt709_orthonormal_basis(dtype=arr.dtype, device=arr.device)
    return arr @ m_iso


def orthogonal_projections(e: Any, *, normalize: bool = True) -> tuple[Tensor, Tensor]:
    """Construct orthogonal projection matrices P_parallel and P_perp (Formula 02)."""
    vec = _as_float_tensor(e).reshape(-1)
    if vec.numel() == 0:
        raise ValueError("Direction vector e must be non-empty.")
    norm = torch.linalg.vector_norm(vec)
    norm_val = float(norm.detach().item())
    if not math.isfinite(norm_val) or norm_val == 0.0:
        raise ValueError("Direction vector e must be finite and nonzero.")
    if normalize:
        unit = vec / norm
    else:
        if not math.isclose(norm_val, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Expected unit vector e, got ||e||_2 = {norm_val}")
        unit = vec
    p_par = torch.outer(unit, unit)
    p_perp = torch.eye(vec.numel(), dtype=vec.dtype, device=vec.device) - p_par
    return p_par, p_perp


def project_parallel(x: Any, e: Any) -> Tensor:
    """Project vectors (..., d) onto span(e) via P_parallel = e e^T."""
    if e is BT709_WEIGHTS:
        arr = _as_float_tensor(x)
        e_t = BT709_WEIGHTS.to(dtype=arr.dtype, device=arr.device)
    else:
        dtype, device = _infer_dtype_device(x, e)
        arr = _as_float_tensor(x, dtype=dtype, device=device)
        e_t = _as_float_tensor(e, dtype=dtype, device=device)
    if arr.ndim == 0:
        raise ValueError(f"Expected at least 1D tensor x, got shape {tuple(arr.shape)}")
    p_par, _ = orthogonal_projections(e_t, normalize=True)
    if arr.shape[-1] != p_par.shape[0]:
        raise ValueError(f"Dimension mismatch: x last axis {arr.shape[-1]} vs e dim {p_par.shape[0]}")
    return arr @ p_par.T


def project_perpendicular(x: Any, e: Any) -> Tensor:
    """Project vectors (..., d) onto e^perp via P_perp = I - e e^T."""
    if e is BT709_WEIGHTS:
        arr = _as_float_tensor(x)
        e_t = BT709_WEIGHTS.to(dtype=arr.dtype, device=arr.device)
    else:
        dtype, device = _infer_dtype_device(x, e)
        arr = _as_float_tensor(x, dtype=dtype, device=device)
        e_t = _as_float_tensor(e, dtype=dtype, device=device)
    if arr.ndim == 0:
        raise ValueError(f"Expected at least 1D tensor x, got shape {tuple(arr.shape)}")
    _, p_perp = orthogonal_projections(e_t, normalize=True)
    if arr.shape[-1] != p_perp.shape[0]:
        raise ValueError(f"Dimension mismatch: x last axis {arr.shape[-1]} vs e dim {p_perp.shape[0]}")
    return arr @ p_perp.T


def orthogonality_residual(a_par: Any, b_perp: Any) -> Tensor:
    """Compute max_p |a_par(p)^T b_perp(p)| across all spatial positions (Formula 02)."""
    dtype, device = _infer_dtype_device(a_par, b_perp)
    a = _as_float_tensor(a_par, dtype=dtype, device=device)
    b = _as_float_tensor(b_perp, dtype=dtype, device=device)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.ndim == 0:
        return torch.abs(a * b)
    dots = torch.sum(a * b, dim=-1)
    if dots.numel() == 0:
        return torch.zeros((), dtype=a.dtype, device=a.device)
    return torch.max(torch.abs(dots))


def linear_to_srgb(linear: Any, *, clip: bool = False) -> Tensor:
    """Encode linear-light values in [0, 1] to IEC sRGB (Formula 16)."""
    arr = _as_float_tensor(linear)
    if clip:
        arr = torch.clamp(arr, 0.0, 1.0)
    mask = arr <= SRGB_LINEAR_THRESHOLD
    safe_pos = torch.where(mask, torch.ones_like(arr), arr)
    return torch.where(
        mask,
        12.92 * arr,
        1.055 * torch.pow(safe_pos, 1.0 / 2.4) - 0.055,
    )


def srgb_to_linear(srgb: Any, *, clip: bool = False) -> Tensor:
    """Decode IEC sRGB values in [0, 1] to linear-light RGB (Formula 16)."""
    arr = _as_float_tensor(srgb)
    if clip:
        arr = torch.clamp(arr, 0.0, 1.0)
    mask = arr <= SRGB_GAMMA_THRESHOLD
    safe_pos = torch.where(mask, torch.ones_like(arr), (arr + 0.055) / 1.055)
    return torch.where(
        mask,
        arr / 12.92,
        torch.pow(safe_pos, 2.4),
    )


def cielab_f(q: Any) -> Tensor:
    """Evaluate the CIE 1976 piecewise transfer function f(q) (Formula 03)."""
    arr = _as_float_tensor(q)
    cubic_mask = arr > CIELAB_DELTA3
    safe_pos = torch.where(cubic_mask, arr, torch.ones_like(arr))
    return torch.where(
        cubic_mask,
        safe_pos.pow(1.0 / 3.0),
        arr * CIELAB_LINEAR_SLOPE + CIELAB_LINEAR_OFFSET,
    )


def linear_rgb_to_xyz(rgb: Any) -> Tensor:
    """Convert linear sRGB (..., 3) to CIE XYZ using the D65 matrix."""
    arr = _as_float_tensor(rgb)
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got shape {tuple(arr.shape)}")
    return arr @ SRGB_TO_XYZ_D65.to(dtype=arr.dtype, device=arr.device).T


def xyz_to_lab(xyz: Any, white_point: Any = D65_WHITE) -> Tensor:
    """Convert CIE XYZ (..., 3) to CIELAB (L*, a*, b*) (Formula 03)."""
    if white_point is D65_WHITE:
        arr = _as_float_tensor(xyz)
        wp = D65_WHITE.to(dtype=arr.dtype, device=arr.device)
    else:
        dtype, device = _infer_dtype_device(xyz, white_point)
        arr = _as_float_tensor(xyz, dtype=dtype, device=device)
        wp = _as_float_tensor(white_point, dtype=dtype, device=device)
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got shape {tuple(arr.shape)}")
    if wp.shape != (3,) or not bool(torch.all(torch.isfinite(wp)).item()) or bool(torch.any(wp <= 0.0).item()):
        raise ValueError("Reference white point must be a finite strictly positive 3-vector.")
    r = arr / wp
    f_r = cielab_f(r)
    l_star = 116.0 * f_r[..., 1] - 16.0
    a_star = 500.0 * (f_r[..., 0] - f_r[..., 1])
    b_star = 200.0 * (f_r[..., 1] - f_r[..., 2])
    return torch.stack([l_star, a_star, b_star], dim=-1)


def srgb_to_lab(srgb: Any, white_point: Any = D65_WHITE, *, clip: bool = False) -> Tensor:
    """Convert sRGB (..., 3) directly to CIELAB via Formulas 16 and 03."""
    return xyz_to_lab(linear_rgb_to_xyz(srgb_to_linear(srgb, clip=clip)), white_point=white_point)


def lab_hue_deg(a_star: Any, b_star: Any) -> Tensor:
    """Compute CIELAB hue angle in degrees via atan2(b*, a*) (Formula 03)."""
    dtype, device = _infer_dtype_device(a_star, b_star)
    a = _as_float_tensor(a_star, dtype=dtype, device=device)
    b = _as_float_tensor(b_star, dtype=dtype, device=device)
    b_bc, a_bc = torch.broadcast_tensors(b, a)
    return torch.rad2deg(_safe_atan2(b_bc, a_bc))


def hue_difference_deg(h1_deg: Any, h2_deg: Any) -> Tensor:
    """Compute signed shortest angular difference h2 - h1 in (-180, 180] degrees (Formula 03)."""
    dtype, device = _infer_dtype_device(h1_deg, h2_deg)
    h1 = _as_float_tensor(h1_deg, dtype=dtype, device=device)
    h2 = _as_float_tensor(h2_deg, dtype=dtype, device=device)
    diff_rad = torch.deg2rad(h2 - h1)
    return torch.rad2deg(_safe_atan2(torch.sin(diff_rad), torch.cos(diff_rad)))


def ciede2000(
    lab1: Any,
    lab2: Any,
    *,
    k_l: float = 1.0,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> Tensor:
    """Compute CIEDE2000 color difference Delta E_00 (Formula 17)."""
    if not (
        math.isfinite(k_l) and k_l > 0.0
        and math.isfinite(k_c) and k_c > 0.0
        and math.isfinite(k_h) and k_h > 0.0
    ):
        raise ValueError("Parametric weights k_l, k_c, k_h must be finite and strictly positive.")

    dtype, device = _infer_dtype_device(lab1, lab2)
    c1_lab = _as_float_tensor(lab1, dtype=dtype, device=device)
    c2_lab = _as_float_tensor(lab2, dtype=dtype, device=device)
    if c1_lab.ndim == 0 or c2_lab.ndim == 0 or c1_lab.shape[-1] != 3 or c2_lab.shape[-1] != 3:
        raise ValueError(f"Expected last axis of length 3, got {tuple(c1_lab.shape)} and {tuple(c2_lab.shape)}")

    c1_lab, c2_lab = torch.broadcast_tensors(c1_lab, c2_lab)
    l1, a1, b1 = c1_lab[..., 0], c1_lab[..., 1], c1_lab[..., 2]
    l2, a2, b2 = c2_lab[..., 0], c2_lab[..., 1], c2_lab[..., 2]

    # Step 1: Neutral-chroma correction G and primed coordinates
    c1 = _safe_hypot(a1, b1)
    c2 = _safe_hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = torch.pow(c_bar, 7)
    twenty_five7 = 25.0**7
    g = 0.5 * (1.0 - _safe_sqrt(c_bar7 / (c_bar7 + twenty_five7)))

    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = _safe_hypot(a1p, b1)
    c2p = _safe_hypot(a2p, b2)

    h1p_raw = torch.remainder(torch.rad2deg(_safe_atan2(b1, a1p)), 360.0)
    h2p_raw = torch.remainder(torch.rad2deg(_safe_atan2(b2, a2p)), 360.0)
    zeros = torch.zeros_like(h1p_raw)
    h1p = torch.where((c1p == 0.0) | (h1p_raw >= 360.0), zeros, h1p_raw)
    h2p = torch.where((c2p == 0.0) | (h2p_raw >= 360.0), zeros, h2p_raw)

    # Step 2: Primed differences Delta L', Delta C', Delta h', Delta H'
    d_lp = l2 - l1
    d_cp = c2p - c1p

    c_prod = c1p * c2p
    dh_raw = h2p - h1p
    d_hp_nonzero = torch.where(
        dh_raw > 180.0,
        dh_raw - 360.0,
        torch.where(dh_raw < -180.0, dh_raw + 360.0, dh_raw),
    )
    d_hp = torch.where(c_prod == 0.0, zeros, d_hp_nonzero)
    d_cap_hp = 2.0 * _safe_sqrt(c_prod) * torch.sin(torch.deg2rad(0.5 * d_hp))

    # Step 3: Primed averages L'_bar, C'_bar, h'_bar
    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1p + c2p)

    h_sum = h1p + h2p
    h_abs_diff = torch.abs(h1p - h2p)
    h_bar_p_nonzero = torch.where(
        h_abs_diff <= 180.0,
        0.5 * h_sum,
        torch.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
    )
    h_bar_p = torch.where(c_prod == 0.0, h_sum, h_bar_p_nonzero)

    # Step 4: Fitted corrections T, S_L, S_C, S_H, Delta theta, R_T
    t_factor = (
        1.0
        - 0.17 * torch.cos(torch.deg2rad(h_bar_p - 30.0))
        + 0.24 * torch.cos(torch.deg2rad(2.0 * h_bar_p))
        + 0.32 * torch.cos(torch.deg2rad(3.0 * h_bar_p + 6.0))
        - 0.20 * torch.cos(torch.deg2rad(4.0 * h_bar_p - 63.0))
    )
    l_diff_sq = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_diff_sq) / torch.sqrt(20.0 + l_diff_sq)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t_factor

    d_theta = 30.0 * torch.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = torch.pow(c_bar_p, 7)
    r_c = 2.0 * _safe_sqrt(c_bar_p7 / (c_bar_p7 + twenty_five7))
    r_t = -r_c * torch.sin(torch.deg2rad(2.0 * d_theta))

    # Step 5: Combine normalized terms
    d_l = d_lp / (k_l * s_l)
    d_c = d_cp / (k_c * s_c)
    d_h = d_cap_hp / (k_h * s_h)

    sq = d_l * d_l + d_c * d_c + d_h * d_h + r_t * d_c * d_h
    return _safe_sqrt(torch.clamp(sq, min=0.0))
