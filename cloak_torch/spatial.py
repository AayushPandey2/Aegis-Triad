"""Differentiable PyTorch spatial tapers, Fourier energy, optical MTF, Haar DWT, and structure tensor.

Ports verified Phase 1 formulas from ``cloak.spatial``:
- 04: Raised-cosine spatial taper F(d)
- 05: Fourier transform of a spatial product and spectral band energy E_B
- 06: Gaussian optical point spread function and modulation transfer function (MTF)
- 07: Downsampling frequency mapping and Nyquist alias-free criterion
- 20: Two-level orthogonal Haar wavelet transform (packet & pyramid packings)
- 39: Image structure tensor J_rho and eigenvalues lambda_pm
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

# Formula 20: 4x4 orthogonal Haar block matrix (row-major [a, b, c, d] -> [LL, LH, HL, HH])
HAAR_2X2_MATRIX: Tensor = 0.5 * torch.tensor(
    [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
    ],
    dtype=torch.float64,
)


def _infer_dtype_device(*items: Any) -> tuple[torch.dtype, torch.device]:
    tensor_dtypes: list[torch.dtype] = []
    devices: list[torch.device] = []
    for item in items:
        if isinstance(item, Tensor):
            devices.append(item.device)
            if item.is_floating_point() or item.is_complex():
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


def _as_complex_tensor(
    x: Any,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> Tensor:
    if isinstance(x, Tensor):
        if dtype is None:
            if x.is_complex():
                target_dtype = x.dtype
            elif x.dtype in (torch.float16, torch.bfloat16, torch.float32):
                target_dtype = torch.complex64
            else:
                target_dtype = torch.complex128
        else:
            target_dtype = dtype
        target_device = device if device is not None else x.device
        return x.to(dtype=target_dtype, device=target_device)
    if dtype is None:
        if isinstance(x, np.ndarray) and x.dtype in (np.float32, np.complex64):
            target_dtype = torch.complex64
        else:
            target_dtype = torch.complex128
    else:
        target_dtype = dtype
    target_device = device if device is not None else torch.device("cpu")
    return torch.as_tensor(x, dtype=target_dtype, device=target_device)


def _safe_hypot(x: Tensor, y: Tensor) -> Tensor:
    zero = (x == 0.0) & (y == 0.0)
    sx = torch.where(zero, torch.ones_like(x), x)
    sy = torch.where(zero, torch.zeros_like(y), y)
    return torch.where(zero, torch.zeros_like(sx), torch.hypot(sx, sy))


def _gradient_2d(f: Tensor, spacing: float = 1.0) -> tuple[Tensor, Tensor]:
    """Compute central/one-sided finite differences matching ``np.gradient(f, spacing)``."""
    if f.ndim != 2 or f.shape[0] < 2 or f.shape[1] < 2:
        raise ValueError(f"Expected 2D tensor with shape >= (2, 2), got {tuple(f.shape)}")
    top = (f[1:2, :] - f[0:1, :]) / spacing
    mid_y = (f[2:, :] - f[:-2, :]) / (2.0 * spacing)
    bot = (f[-1:, :] - f[-2:-1, :]) / spacing
    gy = torch.cat([top, mid_y, bot], dim=0)

    left = (f[:, 1:2] - f[:, 0:1]) / spacing
    mid_x = (f[:, 2:] - f[:, :-2]) / (2.0 * spacing)
    right = (f[:, -1:] - f[:, -2:-1]) / spacing
    gx = torch.cat([left, mid_x, right], dim=1)
    return gy, gx


def raised_cosine_taper(d: Any, skirt_width: float = 48.0) -> Tensor:
    """Evaluate C^1 raised-cosine spatial taper F(d) (Formula 04)."""
    if skirt_width <= 0.0 or not math.isfinite(skirt_width):
        raise ValueError(f"skirt_width must be finite and positive, got {skirt_width}")
    dist = _as_float_tensor(d)
    zeros = torch.zeros_like(dist)
    ones = torch.ones_like(dist)
    return torch.where(
        dist <= 0.0,
        zeros,
        torch.where(
            dist >= skirt_width,
            ones,
            0.5 * (1.0 - torch.cos(math.pi * dist / skirt_width)),
        ),
    )


def raised_cosine_taper_derivative(d: Any, skirt_width: float = 48.0) -> Tensor:
    """Evaluate analytical derivative F'(d) of the raised-cosine taper (Formula 04)."""
    if skirt_width <= 0.0 or not math.isfinite(skirt_width):
        raise ValueError(f"skirt_width must be finite and positive, got {skirt_width}")
    dist = _as_float_tensor(d)
    inside = (dist > 0.0) & (dist < skirt_width)
    return torch.where(
        inside,
        (math.pi / (2.0 * skirt_width)) * torch.sin(math.pi * dist / skirt_width),
        torch.zeros_like(dist),
    )


def outside_energy_fraction(
    d: Any, field: Any, *, skirt_width: float | None = None
) -> Tensor:
    """Compute outside energy fraction sum_{d<=0} ||z||_2^2 / sum_p ||z||_2^2 (Formula 04)."""
    dtype, device = _infer_dtype_device(d, field)
    dist = _as_float_tensor(d, dtype=dtype, device=device)
    arr = _as_float_tensor(field, dtype=dtype, device=device)
    if arr.ndim < dist.ndim or arr.shape[: dist.ndim] != dist.shape:
        raise ValueError(f"Leading spatial shape of field {tuple(arr.shape)} must match d {tuple(dist.shape)}")

    if skirt_width is not None:
        taper = raised_cosine_taper(dist, skirt_width=skirt_width)
        extra_axes = (1,) * (arr.ndim - dist.ndim)
        arr = arr * taper.reshape(dist.shape + extra_axes)

    channel_axes = tuple(range(dist.ndim, arr.ndim))
    sq_norm = torch.sum(arr * arr, dim=channel_axes) if channel_axes else arr * arr
    total = torch.sum(sq_norm)
    if float(total.detach().item()) == 0.0:
        raise ValueError("Total field energy is zero; outside energy fraction is undefined.")
    outside_mask = dist <= 0.0
    outside = torch.sum(torch.where(outside_mask, sq_norm, torch.zeros_like(sq_norm)))
    return outside / total


def dft_product_convolution(m: Any, z: Any) -> Tensor:
    """Compute DFT of spatial product m*z via circular spectral convolution (Formula 05)."""
    dtype, device = _infer_dtype_device(m, z)
    if dtype.is_complex:
        c_dtype = dtype
    elif dtype in (torch.float16, torch.bfloat16, torch.float32):
        c_dtype = torch.complex64
    else:
        c_dtype = torch.complex128
    m_arr = _as_complex_tensor(m, dtype=c_dtype, device=device)
    z_arr = _as_complex_tensor(z, dtype=c_dtype, device=device)
    if m_arr.shape != z_arr.shape:
        raise ValueError(f"Shape mismatch: {tuple(m_arr.shape)} vs {tuple(z_arr.shape)}")
    if m_arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D arrays, got ndim={m_arr.ndim}")

    m_hat = torch.fft.fftn(m_arr)
    z_hat = torch.fft.fftn(z_arr)
    n_total = m_arr.numel()

    if m_arr.ndim == 1:
        n = m_arr.shape[0]
        k = torch.arange(n, device=device)[:, None]
        j = torch.arange(n, device=device)[None, :]
        return torch.sum(m_hat[(k - j) % n] * z_hat[None, :], dim=1) / n_total

    h, w = m_arr.shape
    ih = torch.arange(h, device=device)
    iw = torch.arange(w, device=device)
    c_idx = (iw[:, None] - iw[None, :]) % w  # (W_k2, W_j2)
    rows: list[Tensor] = []
    for k1 in range(h):
        r_idx = (k1 - ih) % h
        m_row = m_hat[r_idx, :]  # (H_j1, W_j2)
        m_shifted = m_row[:, c_idx]  # (H_j1, W_k2, W_j2)
        rows.append(torch.sum(m_shifted * z_hat[:, None, :], dim=(0, 2)))
    return torch.stack(rows, dim=0) / n_total


def spectral_band_energy_fraction(
    field: Any, band_mask: Any, *, spatial_axes: tuple[int, ...] = (0, 1)
) -> Tensor:
    """Compute spectral energy fraction E_B over frequency bin mask B (Formula 05)."""
    arr = _as_complex_tensor(field)
    mask = torch.as_tensor(band_mask, dtype=torch.bool, device=arr.device)
    spatial_shape = tuple(arr.shape[ax] for ax in spatial_axes)
    if mask.shape != spatial_shape:
        raise ValueError(f"band_mask shape {tuple(mask.shape)} must match spatial shape {spatial_shape}")

    spec = torch.fft.fftn(arr, dim=spatial_axes)
    power = spec.real * spec.real + spec.imag * spec.imag

    norm_axes = tuple(ax % arr.ndim for ax in spatial_axes)
    other_axes = tuple(i for i in range(arr.ndim) if i not in norm_axes)
    power_spatial = torch.sum(power, dim=other_axes) if other_axes else power

    total_energy = torch.sum(power_spatial)
    if float(total_energy.detach().item()) == 0.0:
        raise ValueError("Total spectral energy is zero; band energy fraction is undefined.")
    band_energy = torch.sum(torch.where(mask, power_spatial, torch.zeros_like(power_spatial)))
    return band_energy / total_energy


def gaussian_psf_2d(p: Any, sigma: float) -> Tensor:
    """Evaluate normalized 2D Gaussian PSF g_sigma(p) (Formula 06)."""
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    coords = _as_float_tensor(p)
    if coords.ndim == 0 or coords.shape[-1] != 2:
        raise ValueError(f"Expected last axis of length 2 for 2D position p, got {tuple(coords.shape)}")
    r_sq = torch.sum(coords * coords, dim=-1)
    return torch.exp(-r_sq / (2.0 * sigma * sigma)) / (2.0 * math.pi * sigma * sigma)


def gaussian_optical_mtf(
    freq: Any, sigma: float, *, vector: bool | None = None
) -> Tensor:
    """Evaluate 2D Gaussian optical MTF exp(-2 pi^2 sigma^2 ||f||_2^2) (Formula 06)."""
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    f = _as_float_tensor(freq)
    if vector is True:
        if f.ndim == 0 or f.shape[-1] != 2:
            raise ValueError(f"vector=True requires trailing axis of length 2, got shape {tuple(f.shape)}")
        f_sq = torch.sum(f * f, dim=-1)
    elif vector is False:
        f_sq = f * f
    elif f.ndim > 0 and f.shape[-1] == 2:
        f_sq = torch.sum(f * f, dim=-1)
    else:
        f_sq = f * f
    return torch.exp(-2.0 * (math.pi**2) * (sigma**2) * f_sq)


def downsampled_frequency(f_in: Any, rho: float) -> Tensor:
    """Compute output-grid frequency f_out = f_in / rho (Formula 07)."""
    if rho <= 0.0 or not math.isfinite(rho):
        raise ValueError(f"Sampling-rate ratio rho must be finite and positive, got {rho}")
    return _as_float_tensor(f_in) / rho


def is_alias_free(f_in: Any, rho: float) -> Tensor:
    """Test strict Nyquist alias-free condition |f_in| < rho / 2 (Formula 07)."""
    if rho <= 0.0 or not math.isfinite(rho):
        raise ValueError(f"Sampling-rate ratio rho must be finite and positive, got {rho}")
    return torch.abs(_as_float_tensor(f_in)) < (0.5 * rho)


def alias_fold_frequency(f_out: Any) -> Tensor:
    """Fold discrete frequency f_out modulo 1 into the principal interval [-0.5, 0.5) (Formula 07)."""
    f = _as_float_tensor(f_out)
    return torch.remainder(f + 0.5, 1.0) - 0.5


def haar_dwt2d_level1(x: Any) -> Tensor:
    """Apply 1-level orthogonal 2D Haar DWT (Formula 20)."""
    arr = _as_float_tensor(x)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D array (..., H, W), got shape {tuple(arr.shape)}")
    h, w = arr.shape[-2], arr.shape[-1]
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"Spatial dimensions must be divisible by 2, got ({h}, {w})")

    a = arr[..., 0::2, 0::2]
    b = arr[..., 0::2, 1::2]
    c = arr[..., 1::2, 0::2]
    d = arr[..., 1::2, 1::2]

    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * (a - b + c - d)
    hl = 0.5 * (a + b - c - d)
    hh = 0.5 * (a - b - c + d)
    return torch.stack([ll, lh, hl, hh], dim=-3)


def _interleave_2x2(p00: Tensor, p01: Tensor, p10: Tensor, p11: Tensor) -> Tensor:
    lead = p00.shape[:-2]
    h2, w2 = p00.shape[-2], p00.shape[-1]
    row0 = torch.stack([p00, p01], dim=-1).reshape(*lead, h2, 2 * w2)
    row1 = torch.stack([p10, p11], dim=-1).reshape(*lead, h2, 2 * w2)
    return torch.stack([row0, row1], dim=-2).reshape(*lead, 2 * h2, 2 * w2)


def haar_idwt2d_level1(coeffs: Any) -> Tensor:
    """Invert 1-level orthogonal 2D Haar DWT (Formula 20)."""
    arr = _as_float_tensor(coeffs)
    if arr.ndim < 3 or arr.shape[-3] != 4:
        raise ValueError(f"Expected shape (..., 4, H2, W2), got {tuple(arr.shape)}")
    ll, lh, hl, hh = arr[..., 0, :, :], arr[..., 1, :, :], arr[..., 2, :, :], arr[..., 3, :, :]
    p00 = 0.5 * (ll + lh + hl + hh)
    p01 = 0.5 * (ll - lh + hl - hh)
    p10 = 0.5 * (ll + lh - hl - hh)
    p11 = 0.5 * (ll - lh - hl + hh)
    return _interleave_2x2(p00, p01, p10, p11)


def _pixel_unshuffle_2x2(x: Tensor) -> Tensor:
    """Rearrange (..., H, W) into (..., 4, H//2, W//2) without mixing values."""
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    return torch.stack([a, b, c, d], dim=-3)


def _pixel_shuffle_2x2(y: Tensor) -> Tensor:
    """Invert _pixel_unshuffle_2x2: (..., 4, H2, W2) -> (..., 2*H2, 2*W2)."""
    return _interleave_2x2(y[..., 0, :, :], y[..., 1, :, :], y[..., 2, :, :], y[..., 3, :, :])


def haar_dwt2d_level2(x: Any, *, mode: str = "packet") -> Tensor:
    """Apply 2-level orthogonal Haar DWT packing (..., C, H, W) -> (..., 16*C, H//4, W//4) (Formula 20)."""
    arr = _as_float_tensor(x)
    if arr.ndim < 3:
        raise ValueError(f"Expected shape (..., C, H, W), got {tuple(arr.shape)}")
    h, w = arr.shape[-2], arr.shape[-1]
    if h % 4 != 0 or w % 4 != 0:
        raise ValueError(f"Spatial dimensions must be divisible by 4, got ({h}, {w})")
    if mode not in ("packet", "pyramid"):
        raise ValueError(f"mode must be 'packet' or 'pyramid', got {mode!r}")

    lvl1 = haar_dwt2d_level1(arr)  # (..., C, 4, H//2, W//2)
    if mode == "packet":
        lvl2 = haar_dwt2d_level1(lvl1)  # (..., C, 4, 4, H//4, W//4)
        return lvl2.reshape(*arr.shape[:-3], arr.shape[-3] * 16, h // 4, w // 4)

    ll2 = haar_dwt2d_level1(lvl1[..., 0, :, :])
    lh_pack = _pixel_unshuffle_2x2(lvl1[..., 1, :, :])
    hl_pack = _pixel_unshuffle_2x2(lvl1[..., 2, :, :])
    hh_pack = _pixel_unshuffle_2x2(lvl1[..., 3, :, :])
    packed = torch.cat([ll2, lh_pack, hl_pack, hh_pack], dim=-3)
    return packed.reshape(*arr.shape[:-3], arr.shape[-3] * 16, h // 4, w // 4)


def haar_idwt2d_level2(coeffs: Any, *, mode: str = "packet") -> Tensor:
    """Invert 2-level orthogonal Haar DWT (..., 16*C, H4, W4) -> (..., C, 4*H4, 4*W4) (Formula 20)."""
    arr = _as_float_tensor(coeffs)
    if arr.ndim < 3 or arr.shape[-3] % 16 != 0:
        raise ValueError(f"Expected shape (..., 16*C, H4, W4), got {tuple(arr.shape)}")
    if mode not in ("packet", "pyramid"):
        raise ValueError(f"mode must be 'packet' or 'pyramid', got {mode!r}")

    c = arr.shape[-3] // 16
    h4, w4 = arr.shape[-2], arr.shape[-1]
    lead = arr.shape[:-3]

    if mode == "packet":
        lvl2 = arr.reshape(*lead, c, 4, 4, h4, w4)
        lvl1 = haar_idwt2d_level1(lvl2)
        return haar_idwt2d_level1(lvl1)

    packed = arr.reshape(*lead, c, 16, h4, w4)
    ll = haar_idwt2d_level1(packed[..., 0:4, :, :])
    lh = _pixel_shuffle_2x2(packed[..., 4:8, :, :])
    hl = _pixel_shuffle_2x2(packed[..., 8:12, :, :])
    hh = _pixel_shuffle_2x2(packed[..., 12:16, :, :])
    lvl1 = torch.stack([ll, lh, hl, hh], dim=-3)
    return haar_idwt2d_level1(lvl1)


def gaussian_kernel_1d(
    sigma: float,
    *,
    truncate: float = 4.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Build normalized 1D discrete Gaussian kernel with standard deviation sigma."""
    if sigma < 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and non-negative, got {sigma}")
    if sigma == 0.0:
        return torch.tensor([1.0], dtype=dtype, device=device)
    radius = max(1, math.ceil(truncate * sigma))
    x = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / torch.sum(kernel)


def _convolve_1d_axis(arr: Tensor, kernel: Tensor, axis: int) -> Tensor:
    """Differentiable reflect-padded 1D convolution along a specified axis matching np.pad(mode='reflect')."""
    k_len = kernel.numel()
    radius = k_len // 2
    if radius == 0:
        return arr.clone()
    ax = axis % arr.ndim
    n = arr.shape[ax]
    if n == 1:
        idx = torch.zeros(1 + 2 * radius, dtype=torch.long, device=arr.device)
    else:
        period = 2 * (n - 1)
        idx = torch.arange(-radius, n + radius, dtype=torch.long, device=arr.device) % period
        idx = torch.where(idx >= n, period - idx, idx)
    padded = torch.index_select(arr, ax, idx)
    windows = padded.unfold(ax, k_len, 1)
    k = kernel.to(dtype=arr.dtype, device=arr.device)
    return torch.matmul(windows, k)


def gaussian_smooth_2d(image: Any, sigma: float, *, truncate: float = 4.0) -> Tensor:
    """Apply separable 2D reflect-padded Gaussian smoothing along the last two axes."""
    arr = _as_float_tensor(image)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D image, got shape {tuple(arr.shape)}")
    k = gaussian_kernel_1d(sigma, truncate=truncate, dtype=arr.dtype, device=arr.device)
    tmp = _convolve_1d_axis(arr, k, axis=-2)
    return _convolve_1d_axis(tmp, k, axis=-1)


def structure_tensor(
    image: Any, *, sigma: float = 1.0, rho: float = 2.0
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute the 2D image structure tensor J_rho = G_rho * (g g^T) (Formula 39)."""
    img = _as_float_tensor(image)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {tuple(img.shape)}")
    if sigma < 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and >= 0, got {sigma}")
    if rho <= 0.0 or not math.isfinite(rho):
        raise ValueError(f"rho must be finite and > 0, got {rho}")

    smoothed = gaussian_smooth_2d(img, sigma) if sigma > 0.0 else img
    gy, gx = _gradient_2d(smoothed)
    j11 = gaussian_smooth_2d(gx * gx, rho)
    j12 = gaussian_smooth_2d(gx * gy, rho)
    j22 = gaussian_smooth_2d(gy * gy, rho)
    return j11, j12, j22


def structure_tensor_eigenvalues(j11: Any, j12: Any, j22: Any) -> tuple[Tensor, Tensor]:
    """Compute closed-form eigenvalues (lambda_plus, lambda_minus) of J_rho (Formula 39)."""
    dtype, device = _infer_dtype_device(j11, j12, j22)
    a = _as_float_tensor(j11, dtype=dtype, device=device)
    b = _as_float_tensor(j12, dtype=dtype, device=device)
    c = _as_float_tensor(j22, dtype=dtype, device=device)
    trace = a + c
    disc = _safe_hypot(a - c, 2.0 * b)
    lam_plus = 0.5 * (trace + disc)
    lam_minus = 0.5 * (trace - disc)
    return lam_plus, lam_minus
