"""Spatial tapers, Fourier product energy, optical MTF, Nyquist, Haar DWT, and structure tensor.

Implements verified formulas:
- 04: Raised-cosine spatial taper F(d)
- 05: Fourier transform of a spatial product and spectral band energy E_B
- 06: Gaussian optical point spread function and modulation transfer function (MTF)
- 07: Downsampling frequency mapping and Nyquist alias-free criterion
- 20: Two-level orthogonal Haar wavelet transform (packet & pyramid packings)
- 39: Image structure tensor J_rho and eigenvalues lambda_pm
"""

from __future__ import annotations

import math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray


def raised_cosine_taper(d: ArrayLike, skirt_width: float = 48.0) -> NDArray[np.float64]:
    """Evaluate C^1 raised-cosine spatial taper F(d) (Formula 04)."""
    if skirt_width <= 0.0 or not math.isfinite(skirt_width):
        raise ValueError(f"skirt_width must be finite and positive, got {skirt_width}")
    dist = np.asarray(d, dtype=np.float64)
    out = np.empty_like(dist, dtype=np.float64)
    out = np.where(
        dist <= 0.0,
        0.0,
        np.where(
            dist >= skirt_width,
            1.0,
            0.5 * (1.0 - np.cos(math.pi * dist / skirt_width)),
        ),
    )
    return out


def raised_cosine_taper_derivative(d: ArrayLike, skirt_width: float = 48.0) -> NDArray[np.float64]:
    """Evaluate analytical derivative F'(d) of the raised-cosine taper (Formula 04)."""
    if skirt_width <= 0.0 or not math.isfinite(skirt_width):
        raise ValueError(f"skirt_width must be finite and positive, got {skirt_width}")
    dist = np.asarray(d, dtype=np.float64)
    inside = (dist > 0.0) & (dist < skirt_width)
    return np.where(
        inside,
        (math.pi / (2.0 * skirt_width)) * np.sin(math.pi * dist / skirt_width),
        0.0,
    )


def outside_energy_fraction(
    d: ArrayLike, field: ArrayLike, *, skirt_width: float | None = None
) -> float:
    """Compute outside energy fraction sum_{d<=0} ||z||_2^2 / sum_p ||z||_2^2 (Formula 04).

    If skirt_width is provided, applies the taper F(d) to field first.
    """
    dist = np.asarray(d, dtype=np.float64)
    arr = np.asarray(field, dtype=np.float64)
    if arr.shape[: dist.ndim] != dist.shape:
        raise ValueError(f"Leading spatial shape of field {arr.shape} must match d {dist.shape}")

    if skirt_width is not None:
        taper = raised_cosine_taper(dist, skirt_width=skirt_width)
        extra_axes = (1,) * (arr.ndim - dist.ndim)
        arr = arr * taper.reshape(dist.shape + extra_axes)

    channel_axes = tuple(range(dist.ndim, arr.ndim))
    sq_norm = np.sum(arr * arr, axis=channel_axes) if channel_axes else arr * arr
    total = float(np.sum(sq_norm))
    if total == 0.0:
        raise ValueError("Total field energy is zero; outside energy fraction is undefined.")
    outside = float(np.sum(sq_norm[dist <= 0.0]))
    return outside / total


def dft_product_convolution(m: ArrayLike, z: ArrayLike) -> NDArray[np.complex128]:
    """Compute DFT of spatial product m*z via circular spectral convolution (Formula 05).

    Supports 1D (N,) or 2D (H, W) scalar arrays.
    Using forward DFT without 1/N and inverse DFT with 1/N:
      DFT(m * z)[k] = (1/N) * sum_j DFT(m)[k - j mod grid] * DFT(z)[j].
    """
    m_arr = np.asarray(m, dtype=np.complex128)
    z_arr = np.asarray(z, dtype=np.complex128)
    if m_arr.shape != z_arr.shape:
        raise ValueError(f"Shape mismatch: {m_arr.shape} vs {z_arr.shape}")
    if m_arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D arrays, got ndim={m_arr.ndim}")

    m_hat = np.fft.fftn(m_arr)
    z_hat = np.fft.fftn(z_arr)
    n_total = m_arr.size

    if m_arr.ndim == 1:
        n = m_arr.shape[0]
        idx = np.arange(n)
        # M_hat[(k - j) % n]
        conv = np.empty(n, dtype=np.complex128)
        for k in range(n):
            conv[k] = np.sum(m_hat[(k - idx) % n] * z_hat)
        return conv / n_total

    h, w = m_arr.shape
    ih = np.arange(h)[:, None]
    iw = np.arange(w)[None, :]
    conv2 = np.empty((h, w), dtype=np.complex128)
    for k1 in range(h):
        r_idx = (k1 - ih) % h
        for k2 in range(w):
            c_idx = (k2 - iw) % w
            conv2[k1, k2] = np.sum(m_hat[r_idx, c_idx] * z_hat)
    return conv2 / n_total


def spectral_band_energy_fraction(
    field: ArrayLike, band_mask: ArrayLike, *, spatial_axes: tuple[int, ...] = (0, 1)
) -> float:
    """Compute spectral energy fraction E_B over frequency bin mask B (Formula 05).

    Args:
        field: Real or complex spatial field, e.g. (H, W) or (H, W, C).
        band_mask: Boolean mask matching the spatial axes shape.
        spatial_axes: Axes over which to compute the unnormalized DFT.
    """
    arr = np.asarray(field, dtype=np.complex128)
    mask = np.asarray(band_mask, dtype=bool)
    spatial_shape = tuple(arr.shape[ax] for ax in spatial_axes)
    if mask.shape != spatial_shape:
        raise ValueError(f"band_mask shape {mask.shape} must match spatial shape {spatial_shape}")

    spec = np.fft.fftn(arr, axes=spatial_axes)
    power = np.abs(spec) ** 2
    # Move spatial axes to front, sum over remaining channel axes
    other_axes = tuple(i for i in range(arr.ndim) if i not in spatial_axes)
    if other_axes:
        power_spatial = np.sum(power, axis=other_axes)
    else:
        power_spatial = power

    total_energy = float(np.sum(power_spatial))
    if total_energy == 0.0:
        raise ValueError("Total spectral energy is zero; band energy fraction is undefined.")
    band_energy = float(np.sum(power_spatial[mask]))
    return band_energy / total_energy


def gaussian_psf_2d(p: ArrayLike, sigma: float) -> NDArray[np.float64]:
    """Evaluate normalized 2D Gaussian PSF g_sigma(p) (Formula 06)."""
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    coords = np.asarray(p, dtype=np.float64)
    if coords.shape[-1] != 2:
        raise ValueError(f"Expected last axis of length 2 for 2D position p, got {coords.shape}")
    r_sq = np.sum(coords * coords, axis=-1)
    return np.exp(-r_sq / (2.0 * sigma * sigma)) / (2.0 * math.pi * sigma * sigma)


def gaussian_optical_mtf(
    freq: ArrayLike, sigma: float, *, vector: bool | None = None
) -> NDArray[np.float64]:
    """Evaluate 2D Gaussian optical MTF exp(-2 pi^2 sigma^2 ||f||_2^2) (Formula 06).

    Args:
        freq: Scalar frequency magnitudes or 2D frequency vectors (..., 2).
        sigma: Optical blur standard deviation (> 0).
        vector: Explicit disambiguation when trailing axis has length 2.
            - True: treat last axis as 2D frequency vector (fx, fy) (requires shape[-1] == 2).
            - False: treat every element independently as a scalar frequency magnitude.
            - None (default): auto-detect (trailing axis of length 2 treated as 2D vector).
    """
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    f = np.asarray(freq, dtype=np.float64)
    if vector is True:
        if f.ndim == 0 or f.shape[-1] != 2:
            raise ValueError(f"vector=True requires trailing axis of length 2, got shape {f.shape}")
        f_sq = np.sum(f * f, axis=-1)
    elif vector is False:
        f_sq = f * f
    elif f.ndim > 0 and f.shape[-1] == 2:
        f_sq = np.sum(f * f, axis=-1)
    else:
        f_sq = f * f
    return np.exp(-2.0 * (math.pi**2) * (sigma**2) * f_sq)


def downsampled_frequency(f_in: ArrayLike, rho: float) -> NDArray[np.float64]:
    """Compute output-grid frequency f_out = f_in / rho (Formula 07)."""
    if rho <= 0.0 or not math.isfinite(rho):
        raise ValueError(f"Sampling-rate ratio rho must be finite and positive, got {rho}")
    return np.asarray(f_in, dtype=np.float64) / rho


def is_alias_free(f_in: ArrayLike, rho: float) -> NDArray[np.bool_]:
    """Test strict Nyquist alias-free condition |f_in| < rho / 2 (Formula 07)."""
    if rho <= 0.0 or not math.isfinite(rho):
        raise ValueError(f"Sampling-rate ratio rho must be finite and positive, got {rho}")
    return np.abs(np.asarray(f_in, dtype=np.float64)) < (0.5 * rho)


def alias_fold_frequency(f_out: ArrayLike) -> NDArray[np.float64]:
    """Fold discrete frequency f_out modulo 1 into the principal interval [-0.5, 0.5) (Formula 07)."""
    f = np.asarray(f_out, dtype=np.float64)
    return ((f + 0.5) % 1.0) - 0.5


# Formula 20: 4x4 orthogonal Haar block matrix (row-major [a, b, c, d] -> [LL, LH, HL, HH])
HAAR_2X2_MATRIX: NDArray[np.float64] = 0.5 * np.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
)


def haar_dwt2d_level1(x: ArrayLike) -> NDArray[np.float64]:
    """Apply 1-level orthogonal 2D Haar DWT (Formula 20).

    Input shape: (..., H, W) with even H and W.
    Output shape: (..., 4, H//2, W//2) ordered [LL, LH, HL, HH] where LH is
    horizontal difference (a - b + c - d)/2 and HL is vertical difference (a + b - c - d)/2.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D array (..., H, W), got shape {arr.shape}")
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
    return np.stack([ll, lh, hl, hh], axis=-3)


def haar_idwt2d_level1(coeffs: ArrayLike) -> NDArray[np.float64]:
    """Invert 1-level orthogonal 2D Haar DWT (Formula 20).

    Input shape: (..., 4, H2, W2) ordered [LL, LH, HL, HH].
    Output shape: (..., 2*H2, 2*W2).
    """
    arr = np.asarray(coeffs, dtype=np.float64)
    if arr.ndim < 3 or arr.shape[-3] != 4:
        raise ValueError(f"Expected shape (..., 4, H2, W2), got {arr.shape}")
    ll, lh, hl, hh = arr[..., 0, :, :], arr[..., 1, :, :], arr[..., 2, :, :], arr[..., 3, :, :]
    out = np.empty(arr.shape[:-3] + (2 * arr.shape[-2], 2 * arr.shape[-1]), dtype=np.float64)
    out[..., 0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
    out[..., 0::2, 1::2] = 0.5 * (ll - lh + hl - hh)
    out[..., 1::2, 0::2] = 0.5 * (ll + lh - hl - hh)
    out[..., 1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
    return out


def _pixel_unshuffle_2x2(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rearrange (..., H, W) into (..., 4, H//2, W//2) without mixing values."""
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    return np.stack([a, b, c, d], axis=-3)


def _pixel_shuffle_2x2(y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Invert _pixel_unshuffle_2x2: (..., 4, H2, W2) -> (..., 2*H2, 2*W2)."""
    out = np.empty(y.shape[:-3] + (2 * y.shape[-2], 2 * y.shape[-1]), dtype=np.float64)
    out[..., 0::2, 0::2] = y[..., 0, :, :]
    out[..., 0::2, 1::2] = y[..., 1, :, :]
    out[..., 1::2, 0::2] = y[..., 2, :, :]
    out[..., 1::2, 1::2] = y[..., 3, :, :]
    return out


def haar_dwt2d_level2(x: ArrayLike, *, mode: str = "packet") -> NDArray[np.float64]:
    """Apply 2-level orthogonal Haar DWT packing (..., C, H, W) -> (..., 16*C, H//4, W//4) (Formula 20).

    Args:
        x: Array of shape (..., C, H, W) with H, W divisible by 4.
        mode:
          - "packet": Transform all 4 first-level bands a second time (wavelet packet).
          - "pyramid": Transform first-level LL a second time and rearrange LH, HL, HH
            by 2x2 pixel-unshuffle into 4 channels each.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 3:
        raise ValueError(f"Expected shape (..., C, H, W), got {arr.shape}")
    h, w = arr.shape[-2], arr.shape[-1]
    if h % 4 != 0 or w % 4 != 0:
        raise ValueError(f"Spatial dimensions must be divisible by 4, got ({h}, {w})")
    if mode not in ("packet", "pyramid"):
        raise ValueError(f"mode must be 'packet' or 'pyramid', got {mode!r}")

    lvl1 = haar_dwt2d_level1(arr)  # (..., C, 4, H//2, W//2)
    if mode == "packet":
        lvl2 = haar_dwt2d_level1(lvl1)  # (..., C, 4, 4, H//4, W//4)
        return lvl2.reshape(arr.shape[:-3] + (arr.shape[-3] * 16, h // 4, w // 4))

    ll2 = haar_dwt2d_level1(lvl1[..., 0, :, :])  # (..., C, 4, H//4, W//4)
    lh_pack = _pixel_unshuffle_2x2(lvl1[..., 1, :, :])
    hl_pack = _pixel_unshuffle_2x2(lvl1[..., 2, :, :])
    hh_pack = _pixel_unshuffle_2x2(lvl1[..., 3, :, :])
    packed = np.concatenate([ll2, lh_pack, hl_pack, hh_pack], axis=-3)  # (..., C, 16, H//4, W//4)
    return packed.reshape(arr.shape[:-3] + (arr.shape[-3] * 16, h // 4, w // 4))


def haar_idwt2d_level2(coeffs: ArrayLike, *, mode: str = "packet") -> NDArray[np.float64]:
    """Invert 2-level orthogonal Haar DWT (..., 16*C, H4, W4) -> (..., C, 4*H4, 4*W4) (Formula 20)."""
    arr = np.asarray(coeffs, dtype=np.float64)
    if arr.ndim < 3 or arr.shape[-3] % 16 != 0:
        raise ValueError(f"Expected shape (..., 16*C, H4, W4), got {arr.shape}")
    if mode not in ("packet", "pyramid"):
        raise ValueError(f"mode must be 'packet' or 'pyramid', got {mode!r}")

    c = arr.shape[-3] // 16
    h4, w4 = arr.shape[-2], arr.shape[-1]
    lead = arr.shape[:-3]

    if mode == "packet":
        lvl2 = arr.reshape(lead + (c, 4, 4, h4, w4))
        lvl1 = haar_idwt2d_level1(lvl2)
        return haar_idwt2d_level1(lvl1)

    packed = arr.reshape(lead + (c, 16, h4, w4))
    ll = haar_idwt2d_level1(packed[..., 0:4, :, :])
    lh = _pixel_shuffle_2x2(packed[..., 4:8, :, :])
    hl = _pixel_shuffle_2x2(packed[..., 8:12, :, :])
    hh = _pixel_shuffle_2x2(packed[..., 12:16, :, :])
    lvl1 = np.stack([ll, lh, hl, hh], axis=-3)
    return haar_idwt2d_level1(lvl1)


def gaussian_kernel_1d(sigma: float, *, truncate: float = 4.0) -> NDArray[np.float64]:
    """Build normalized 1D discrete Gaussian kernel with standard deviation sigma."""
    if sigma < 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and non-negative, got {sigma}")
    if sigma == 0.0:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(math.ceil(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= np.sum(kernel)
    return kernel


def _convolve_1d_axis(
    arr: NDArray[np.float64], kernel: NDArray[np.float64], axis: int
) -> NDArray[np.float64]:
    """Reflect-padded 1D convolution along a specified axis using vectorized sliding windows."""
    radius = kernel.size // 2
    if radius == 0:
        return arr.copy()
    ax = axis % arr.ndim
    pad_width = [(0, 0)] * arr.ndim
    pad_width[ax] = (radius, radius)
    padded = np.pad(arr, pad_width, mode="reflect")
    windows = sliding_window_view(padded, kernel.size, axis=ax)
    return windows @ kernel


def gaussian_smooth_2d(
    image: ArrayLike, sigma: float, *, truncate: float = 4.0
) -> NDArray[np.float64]:
    """Apply separable 2D reflect-padded Gaussian smoothing along the last two axes."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D image, got shape {arr.shape}")
    k = gaussian_kernel_1d(sigma, truncate=truncate)
    tmp = _convolve_1d_axis(arr, k, axis=-2)
    return _convolve_1d_axis(tmp, k, axis=-1)


def structure_tensor(
    image: ArrayLike, *, sigma: float = 1.0, rho: float = 2.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute the 2D image structure tensor J_rho = G_rho * (g g^T) (Formula 39).

    Args:
        image: Grayscale 2D image of shape (H, W).
        sigma: Pre-smoothing Gaussian scale (>= 0).
        rho: Integration Gaussian scale (> 0).

    Returns:
        (J11, J12, J22) matching (H, W), where axis 1 is x (columns) and axis 2 is y (rows),
        so g = (dI/dx, dI/dy).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {img.shape}")
    if sigma < 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and >= 0, got {sigma}")
    if rho <= 0.0 or not math.isfinite(rho):
        raise ValueError(f"rho must be finite and > 0, got {rho}")

    smoothed = gaussian_smooth_2d(img, sigma) if sigma > 0.0 else img
    gy, gx = np.gradient(smoothed)
    j11 = gaussian_smooth_2d(gx * gx, rho)
    j12 = gaussian_smooth_2d(gx * gy, rho)
    j22 = gaussian_smooth_2d(gy * gy, rho)
    return j11, j12, j22


def structure_tensor_eigenvalues(
    j11: ArrayLike, j12: ArrayLike, j22: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute closed-form eigenvalues (lambda_plus, lambda_minus) of J_rho (Formula 39)."""
    a = np.asarray(j11, dtype=np.float64)
    b = np.asarray(j12, dtype=np.float64)
    c = np.asarray(j22, dtype=np.float64)
    trace = a + c
    disc = np.hypot(a - c, 2.0 * b)
    lam_plus = 0.5 * (trace + disc)
    lam_minus = 0.5 * (trace - disc)
    return lam_plus, lam_minus
