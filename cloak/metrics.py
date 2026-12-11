"""Perceptual image quality, biometric error rates, cosine similarity, and 2AFC statistics.

Implements verified formulas:
- 32: Structural Similarity Index (SSIM, Wang et al. 2004)
- 33: Multiscale Structural Similarity (MS-SSIM, Wang, Simoncelli & Bovik 2003)
- 34: Deep Image Structure and Texture Similarity (DISTS, Ding et al. 2020)
- 35: Cosine similarity and analytical gradient
- 36: Biometric comparison error rates (FMR, FNMR, transaction FAR)
- 37: Two-alternative forced-choice (2AFC) accuracy and exact two-sided binomial p-value
"""

from __future__ import annotations

import math
from typing import Sequence
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from cloak.spatial import _convolve_1d_axis

# Wang, Simoncelli & Bovik (2003) published 5-scale MS-SSIM weights (sum = 1.0001)
MSSSIM_DEFAULT_WEIGHTS: tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _ssim_gaussian_1d(win_size: int, sigma: float) -> NDArray[np.float64]:
    if win_size <= 0 or win_size % 2 == 0:
        raise ValueError(f"win_size must be a positive odd integer, got {win_size}")
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and > 0, got {sigma}")
    coords = np.arange(win_size, dtype=np.float64) - (win_size - 1) / 2.0
    g = np.exp(-0.5 * (coords / sigma) ** 2)
    return g / np.sum(g)


def _filter_2d(
    img: NDArray[np.float64], kernel_1d: NDArray[np.float64], padding: str
) -> NDArray[np.float64]:
    if padding == "reflect":
        tmp = _convolve_1d_axis(img, kernel_1d, axis=0)
        return _convolve_1d_axis(tmp, kernel_1d, axis=1)
    if padding == "valid":
        h, w = img.shape[:2]
        k = kernel_1d.size
        if h < k or w < k:
            raise ValueError(f"Image size {(h, w)} smaller than win_size={k} for 'valid' padding.")
        tmp = sliding_window_view(img, k, axis=0) @ kernel_1d
        return sliding_window_view(tmp, k, axis=1) @ kernel_1d
    raise ValueError(f"padding must be 'reflect' or 'valid', got {padding!r}")


def ssim_components(
    x: ArrayLike,
    y: ArrayLike,
    *,
    data_range: float = 1.0,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    padding: str = "reflect",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute local SSIM luminance l, contrast*structure cs, and full SSIM map (Formula 32).

    Supports grayscale (H, W) or multichannel (H, W, C) images.
    """
    if data_range <= 0.0 or not math.isfinite(data_range):
        raise ValueError(f"data_range L must be finite and positive, got {data_range}")
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim not in (2, 3):
        raise ValueError(f"Expected matching (H, W) or (H, W, C) images, got {xa.shape} vs {ya.shape}")

    kernel = _ssim_gaussian_1d(win_size, sigma)
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    mu_x = _filter_2d(xa, kernel, padding)
    mu_y = _filter_2d(ya, kernel, padding)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(0.0, _filter_2d(xa * xa, kernel, padding) - mu_x2)
    sigma_y2 = np.maximum(0.0, _filter_2d(ya * ya, kernel, padding) - mu_y2)
    sigma_xy = _filter_2d(xa * ya, kernel, padding) - mu_xy

    l_map = (2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1)
    cs_map = (2.0 * sigma_xy + c2) / (sigma_x2 + sigma_y2 + c2)
    ssim_map = l_map * cs_map
    return l_map, cs_map, ssim_map


def ssim(
    x: ArrayLike,
    y: ArrayLike,
    *,
    data_range: float = 1.0,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    padding: str = "reflect",
) -> float:
    """Compute global mean Structural Similarity Index SSIM(x, y) (Formula 32)."""
    _, _, ssim_map = ssim_components(
        x,
        y,
        data_range=data_range,
        win_size=win_size,
        sigma=sigma,
        k1=k1,
        k2=k2,
        padding=padding,
    )
    return float(np.mean(ssim_map))


def _downsample_2x_box(img: NDArray[np.float64]) -> NDArray[np.float64]:
    """Low-pass 2x2 average and downsample by 2 along axes 0 and 1."""
    h = (img.shape[0] // 2) * 2
    w = (img.shape[1] // 2) * 2
    if h == 0 or w == 0:
        raise ValueError(f"Image shape {img.shape} is too small to downsample further.")
    cropped = img[:h, :w]
    return 0.25 * (
        cropped[0::2, 0::2]
        + cropped[0::2, 1::2]
        + cropped[1::2, 0::2]
        + cropped[1::2, 1::2]
    )


def ms_ssim(
    x: ArrayLike,
    y: ArrayLike,
    *,
    data_range: float = 1.0,
    weights: Sequence[float] = MSSSIM_DEFAULT_WEIGHTS,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    padding: str = "reflect",
    clamp_negative: bool = True,
) -> float:
    """Compute Multiscale SSIM with scale-pooled factors before exponentiation (Formula 33).

    Uses the standard equal-exponent form:
      MS-SSIM = l_M^{w_M} * prod_{j=1}^M (c_j s_j)^{w_j}
              = (l_M * c_M s_M)^{w_M} * prod_{j<M} (c_j s_j)^{w_j}.
    """
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w_arr.size == 0 or np.any(w_arr < 0.0):
        raise ValueError("weights must be a non-empty sequence of non-negative exponents.")

    curr_x = np.asarray(x, dtype=np.float64)
    curr_y = np.asarray(y, dtype=np.float64)
    if curr_x.shape != curr_y.shape or curr_x.ndim not in (2, 3):
        raise ValueError(f"Expected matching (H, W) or (H, W, C) images, got {curr_x.shape} vs {curr_y.shape}")

    n_scales = w_arr.size
    prod = 1.0
    for idx in range(n_scales):
        l_map, cs_map, ssim_map = ssim_components(
            curr_x,
            curr_y,
            data_range=data_range,
            win_size=win_size,
            sigma=sigma,
            k1=k1,
            k2=k2,
            padding=padding,
        )
        weight = float(w_arr[idx])
        if idx < n_scales - 1:
            cs_val = float(np.mean(cs_map))
            if clamp_negative:
                cs_val = max(0.0, cs_val)
            elif cs_val < 0.0:
                raise ValueError(f"Negative pooled contrast-structure {cs_val} at scale {idx + 1}.")
            prod *= cs_val**weight
            curr_x = _downsample_2x_box(curr_x)
            curr_y = _downsample_2x_box(curr_y)
        else:
            # Coarsest level M: evaluate pooled SSIM_M^{w_M} continuously (Formula 33),
            # recovering exact SSIM(x, y) when M=1 and w_1=1.
            ssim_val = float(np.mean(ssim_map))
            if not math.isclose(weight, 1.0):
                if clamp_negative:
                    ssim_val = max(0.0, ssim_val)
                elif ssim_val < 0.0:
                    raise ValueError(f"Negative pooled coarsest-scale SSIM {ssim_val}.")
                prod *= ssim_val**weight
            else:
                prod *= ssim_val
    return float(prod)


def dists_from_features(
    ref_levels: Sequence[ArrayLike],
    dist_levels: Sequence[ArrayLike],
    alpha_weights: Sequence[ArrayLike],
    beta_weights: Sequence[ArrayLike],
    *,
    c1: float = 1e-6,
    c2: float = 1e-6,
) -> float:
    """Compute DISTS dissimilarity from aligned multiscale feature maps (Formula 34).

    Args:
        ref_levels: Sequence of feature tensors of shape (C_i, H_i, W_i).
        dist_levels: Sequence of matching distorted feature tensors.
        alpha_weights: Nonnegative texture weights alpha_{ij} per level, shape (C_i,).
        beta_weights: Nonnegative structure weights beta_{ij} per level, shape (C_i,).
        c1, c2: Positive stabilizers.
    """
    if c1 <= 0.0 or c2 <= 0.0:
        raise ValueError(f"Stabilizers c1, c2 must be strictly positive, got ({c1}, {c2})")
    n_levels = len(ref_levels)
    if not (n_levels > 0 and len(dist_levels) == n_levels
            and len(alpha_weights) == n_levels and len(beta_weights) == n_levels):
        raise ValueError("All level sequences must be non-empty and have the same length.")

    weight_sum = 0.0
    similarity = 0.0
    for x_raw, y_raw, a_raw, b_raw in zip(ref_levels, dist_levels, alpha_weights, beta_weights):
        x_lvl = np.asarray(x_raw, dtype=np.float64)
        y_lvl = np.asarray(y_raw, dtype=np.float64)
        a_w = np.asarray(a_raw, dtype=np.float64).reshape(-1)
        b_w = np.asarray(b_raw, dtype=np.float64).reshape(-1)

        if x_lvl.shape != y_lvl.shape or x_lvl.ndim != 3:
            raise ValueError(f"Expected matching 3D (C, H, W) maps, got {x_lvl.shape} vs {y_lvl.shape}")
        c = x_lvl.shape[0]
        if a_w.size != c or b_w.size != c:
            raise ValueError(f"Weight lengths ({a_w.size}, {b_w.size}) must match channels C={c}")
        if np.any(a_w < 0.0) or np.any(b_w < 0.0):
            raise ValueError("DISTS weights alpha and beta must be non-negative.")

        weight_sum += float(np.sum(a_w) + np.sum(b_w))

        mu_x = np.mean(x_lvl, axis=(1, 2))
        mu_y = np.mean(y_lvl, axis=(1, 2))
        xc = x_lvl - mu_x[:, None, None]
        yc = y_lvl - mu_y[:, None, None]
        var_x = np.mean(xc * xc, axis=(1, 2))
        var_y = np.mean(yc * yc, axis=(1, 2))
        cov_xy = np.mean(xc * yc, axis=(1, 2))

        l_ij = (2.0 * mu_x * mu_y + c1) / (mu_x * mu_x + mu_y * mu_y + c1)
        s_ij = (2.0 * cov_xy + c2) / (var_x + var_y + c2)
        similarity += float(np.sum(a_w * l_ij + b_w * s_ij))

    if not math.isclose(weight_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Sum of DISTS weights sum(alpha + beta) must equal 1, got {weight_sum}")
    return 1.0 - similarity


def cosine_similarity(x: ArrayLike, y: ArrayLike, *, eps: float = 0.0) -> NDArray[np.float64]:
    """Compute cosine similarity s(x, y) = (x^T y) / (||x||_2 ||y||_2) (Formula 35)."""
    if eps < 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be finite and non-negative, got {eps}")
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.shape[-1] == 0:
        raise ValueError(f"Expected matching non-empty trailing vector shapes, got {xa.shape} vs {ya.shape}")
    nx = np.linalg.norm(xa, axis=-1)
    ny = np.linalg.norm(ya, axis=-1)
    denom = np.maximum(nx * ny, eps)
    if np.any(denom == 0.0):
        raise ValueError("Zero-norm vector encountered in cosine_similarity with eps=0.")
    return np.sum(xa * ya, axis=-1) / denom


def cosine_similarity_grad(x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
    """Compute analytical derivative nabla_x s(x, y) = (y_hat - s x_hat) / ||x||_2 (Formula 35)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.shape[-1] == 0:
        raise ValueError(f"Expected matching non-empty trailing vector shapes, got {xa.shape} vs {ya.shape}")
    nx = np.linalg.norm(xa, axis=-1, keepdims=True)
    ny = np.linalg.norm(ya, axis=-1, keepdims=True)
    if np.any(nx == 0.0) or np.any(ny == 0.0):
        raise ValueError("Zero-norm vector encountered in cosine_similarity_grad.")
    x_hat = xa / nx
    y_hat = ya / ny
    s = np.sum(x_hat * y_hat, axis=-1, keepdims=True)
    return (y_hat - s * x_hat) / nx


def biometric_fmr(non_mated_scores: ArrayLike, threshold: float) -> float:
    """Compute False Match Rate FMR(tau) = (1/|I|) sum 1_{s_i >= tau} (Formula 36)."""
    scores = np.asarray(non_mated_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("non_mated_scores must be non-empty.")
    return float(np.mean(scores >= threshold))


def biometric_fnmr(mated_scores: ArrayLike, threshold: float) -> float:
    """Compute False Non-Match Rate FNMR(tau) = (1/|G|) sum 1_{s_i < tau} (Formula 36)."""
    scores = np.asarray(mated_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("mated_scores must be non-empty.")
    return float(np.mean(scores < threshold))


def transaction_far(attempt_fmr: float, k_attempts: int) -> float:
    """Compute k-attempt independent any-match transaction FAR = 1 - (1 - p)^k (Formula 36)."""
    if not math.isfinite(attempt_fmr) or not (0.0 <= attempt_fmr <= 1.0):
        raise ValueError(f"attempt_fmr p must be finite and lie in [0, 1], got {attempt_fmr}")
    if not isinstance(k_attempts, int) or isinstance(k_attempts, bool) or k_attempts < 1:
        raise ValueError(f"k_attempts must be an integer >= 1, got {k_attempts}")
    if attempt_fmr == 1.0:
        return 1.0
    if attempt_fmr == 0.0:
        return 0.0
    return float(-math.expm1(k_attempts * math.log1p(-attempt_fmr)))


def biometric_eval_curve(
    mated_scores: ArrayLike,
    non_mated_scores: ArrayLike,
    thresholds: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate (FMR(tau), FNMR(tau)) arrays over a vector of thresholds (Formula 36)."""
    taus = np.asarray(thresholds, dtype=np.float64).reshape(-1)
    fmrs = np.array([biometric_fmr(non_mated_scores, float(t)) for t in taus], dtype=np.float64)
    fnmrs = np.array([biometric_fnmr(mated_scores, float(t)) for t in taus], dtype=np.float64)
    return fmrs, fnmrs


def two_afc_accuracy(responses: ArrayLike) -> float:
    """Compute 2AFC sample accuracy p_hat = (1/n) sum X_i for binary responses in {0, 1} (Formula 37)."""
    arr = np.asarray(responses, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("responses must be non-empty.")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("responses must contain only binary values 0 or 1.")
    return float(np.mean(arr))


def two_afc_two_sided_pvalue(k_correct: int, n_trials: int) -> float:
    """Compute exact two-sided Binomial(n, 1/2) p-value about chance (Formula 37).

    Sums P(K = k) = C(n, k) * 2^{-n} over all k with |k - n/2| >= |k_correct - n/2|.
    Uses log-gamma for numerical stability at large n while remaining exact for small n.
    """
    if not isinstance(n_trials, int) or isinstance(n_trials, bool) or n_trials < 1:
        raise ValueError(f"n_trials must be a positive integer, got {n_trials}")
    if not isinstance(k_correct, int) or isinstance(k_correct, bool) or not (0 <= k_correct <= n_trials):
        raise ValueError(f"k_correct must satisfy 0 <= k <= {n_trials}, got {k_correct}")

    dist = abs(2 * k_correct - n_trials)
    if dist == 0:
        return 1.0

    # Symmetric tails: k <= k_low and k >= n - k_low
    k_low = (n_trials - dist) // 2
    if n_trials <= 1000:
        tail_count = sum(math.comb(n_trials, k) for k in range(0, k_low + 1))
        total_count = 2 * tail_count
        # Avoid double-counting middle if n is even and k_low == n // 2 (handled by dist == 0 above)
        return min(1.0, math.ldexp(float(total_count), -n_trials))

    # Log-space summation for very large n_trials
    log_2n = n_trials * math.log(2.0)
    log_n_fact = math.lgamma(n_trials + 1)
    log_terms = [
        log_n_fact - math.lgamma(k + 1) - math.lgamma(n_trials - k + 1) - log_2n
        for k in range(0, k_low + 1)
    ]
    m = max(log_terms)
    tail_prob = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * tail_prob)
