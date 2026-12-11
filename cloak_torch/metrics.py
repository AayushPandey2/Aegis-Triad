"""Differentiable PyTorch perceptual image quality, cosine similarity, and biometric/2AFC metrics.

Ports verified Phase 1 formulas from ``cloak.metrics``:
- 32: Structural Similarity Index (SSIM, Wang et al. 2004)
- 33: Multiscale Structural Similarity (MS-SSIM, Wang, Simoncelli & Bovik 2003)
- 34: Deep Image Structure and Texture Similarity (DISTS, Ding et al. 2020)
- 35: Cosine similarity and analytical gradient
- 36: Biometric comparison error rates (FMR, FNMR, transaction FAR)
- 37: Two-alternative forced-choice (2AFC) accuracy and exact two-sided binomial p-value
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor

from cloak_torch.spatial import _convolve_1d_axis

# Wang, Simoncelli & Bovik (2003) published 5-scale MS-SSIM weights (sum = 1.0001)
MSSSIM_DEFAULT_WEIGHTS: tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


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


def _safe_sqrt(u: Tensor) -> Tensor:
    pos = u > 0.0
    su = torch.where(pos, u, torch.ones_like(u))
    return torch.where(pos, torch.sqrt(su), torch.zeros_like(u))


def _safe_pow(val: Tensor, exp: float) -> Tensor:
    if exp == 0.0:
        return torch.ones_like(val)
    pos = val > 0.0
    safe_v = torch.where(pos, val, torch.ones_like(val))
    return torch.where(pos, torch.pow(safe_v, exp), torch.zeros_like(val))


def _ssim_gaussian_1d(
    win_size: int,
    sigma: float,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> Tensor:
    if win_size <= 0 or win_size % 2 == 0:
        raise ValueError(f"win_size must be a positive odd integer, got {win_size}")
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be finite and > 0, got {sigma}")
    coords = torch.arange(win_size, dtype=dtype, device=device) - (win_size - 1) / 2.0
    g = torch.exp(-0.5 * (coords / sigma) ** 2)
    return g / torch.sum(g)


def _to_4d_nchw(x: Tensor, *, channels_last: bool | None = None) -> tuple[Tensor, str]:
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0), "2d"
    if x.ndim == 3:
        if channels_last is True:
            return x.permute(2, 0, 1).unsqueeze(0), "hwc"
        if channels_last is False:
            return x.unsqueeze(0), "chw"
        if x.shape[-1] <= 4 and x.shape[0] > 4 and x.shape[1] > 4:
            return x.permute(2, 0, 1).unsqueeze(0), "hwc"
        if x.shape[0] <= 4 and x.shape[1] > 4 and x.shape[2] > 4:
            return x.unsqueeze(0), "chw"
        return x.permute(2, 0, 1).unsqueeze(0), "hwc"
    if x.ndim == 4:
        return x, "bchw"
    raise ValueError(f"Expected 2D (H, W), 3D (H, W, C)/(C, H, W), or 4D (B, C, H, W) tensor, got {tuple(x.shape)}")


def _from_4d_nchw(x4: Tensor, layout: str) -> Tensor:
    if layout == "2d":
        return x4[0, 0]
    if layout == "hwc":
        return x4[0].permute(1, 2, 0)
    if layout == "chw":
        return x4[0]
    return x4


def _filter_2d_nchw(img_4d: Tensor, kernel_1d: Tensor, padding: str) -> Tensor:
    if padding == "reflect":
        tmp = _convolve_1d_axis(img_4d, kernel_1d, axis=-2)
        return _convolve_1d_axis(tmp, kernel_1d, axis=-1)
    if padding == "valid":
        h, w = img_4d.shape[-2], img_4d.shape[-1]
        k = kernel_1d.numel()
        if h < k or w < k:
            raise ValueError(f"Image size {(h, w)} smaller than win_size={k} for 'valid' padding.")
        tmp = torch.matmul(img_4d.unfold(-2, k, 1), kernel_1d)
        return torch.matmul(tmp.unfold(-1, k, 1), kernel_1d)
    raise ValueError(f"padding must be 'reflect' or 'valid', got {padding!r}")


def _downsample_2x_box_nchw(img_4d: Tensor) -> Tensor:
    h = (img_4d.shape[-2] // 2) * 2
    w = (img_4d.shape[-1] // 2) * 2
    if h == 0 or w == 0:
        raise ValueError(f"Image shape {tuple(img_4d.shape)} is too small to downsample further.")
    cropped = img_4d[..., :h, :w]
    return 0.25 * (
        cropped[..., 0::2, 0::2]
        + cropped[..., 0::2, 1::2]
        + cropped[..., 1::2, 0::2]
        + cropped[..., 1::2, 1::2]
    )


def _ssim_components_nchw(
    x4: Tensor,
    y4: Tensor,
    *,
    data_range: float,
    win_size: int,
    sigma: float,
    k1: float,
    k2: float,
    padding: str,
) -> tuple[Tensor, Tensor, Tensor]:
    if data_range <= 0.0 or not math.isfinite(data_range):
        raise ValueError(f"data_range L must be finite and positive, got {data_range}")
    kernel = _ssim_gaussian_1d(win_size, sigma, dtype=x4.dtype, device=x4.device)
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    mu_x = _filter_2d_nchw(x4, kernel, padding)
    mu_y = _filter_2d_nchw(y4, kernel, padding)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = torch.clamp(_filter_2d_nchw(x4 * x4, kernel, padding) - mu_x2, min=0.0)
    sigma_y2 = torch.clamp(_filter_2d_nchw(y4 * y4, kernel, padding) - mu_y2, min=0.0)
    sigma_xy = _filter_2d_nchw(x4 * y4, kernel, padding) - mu_xy

    l_map = (2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1)
    cs_map = (2.0 * sigma_xy + c2) / (sigma_x2 + sigma_y2 + c2)
    ssim_map = l_map * cs_map
    return l_map, cs_map, ssim_map


def ssim_components(
    x: Any,
    y: Any,
    *,
    data_range: float = 1.0,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    padding: str = "reflect",
    channels_last: bool | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute local SSIM luminance l, contrast*structure cs, and full SSIM map (Formula 32)."""
    if data_range <= 0.0 or not math.isfinite(data_range):
        raise ValueError(f"data_range L must be finite and positive, got {data_range}")
    dtype, device = _infer_dtype_device(x, y)
    xa = _as_float_tensor(x, dtype=dtype, device=device)
    ya = _as_float_tensor(y, dtype=dtype, device=device)
    if xa.shape != ya.shape or xa.ndim not in (2, 3, 4):
        raise ValueError(
            f"Expected matching (H, W), (H, W, C)/(C, H, W), or (B, C, H, W) images, got {tuple(xa.shape)} vs {tuple(ya.shape)}"
        )

    x4, layout = _to_4d_nchw(xa, channels_last=channels_last)
    y4, _ = _to_4d_nchw(ya, channels_last=channels_last)
    l_map, cs_map, ssim_map = _ssim_components_nchw(
        x4,
        y4,
        data_range=data_range,
        win_size=win_size,
        sigma=sigma,
        k1=k1,
        k2=k2,
        padding=padding,
    )
    return _from_4d_nchw(l_map, layout), _from_4d_nchw(cs_map, layout), _from_4d_nchw(ssim_map, layout)


def ssim(
    x: Any,
    y: Any,
    *,
    data_range: float = 1.0,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    padding: str = "reflect",
    channels_last: bool | None = None,
) -> Tensor:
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
        channels_last=channels_last,
    )
    return torch.mean(ssim_map)


def ms_ssim(
    x: Any,
    y: Any,
    *,
    data_range: float = 1.0,
    weights: Sequence[float] = MSSSIM_DEFAULT_WEIGHTS,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    padding: str = "reflect",
    clamp_negative: bool = True,
    channels_last: bool | None = None,
) -> Tensor:
    """Compute Multiscale SSIM with scale-pooled factors before exponentiation (Formula 33)."""
    w_list = [float(w) for w in weights]
    if len(w_list) == 0 or any(w < 0.0 or not math.isfinite(w) for w in w_list):
        raise ValueError("weights must be a non-empty sequence of non-negative exponents.")

    dtype, device = _infer_dtype_device(x, y)
    xa = _as_float_tensor(x, dtype=dtype, device=device)
    ya = _as_float_tensor(y, dtype=dtype, device=device)
    if xa.shape != ya.shape or xa.ndim not in (2, 3, 4):
        raise ValueError(
            f"Expected matching (H, W), (H, W, C)/(C, H, W), or (B, C, H, W) images, got {tuple(xa.shape)} vs {tuple(ya.shape)}"
        )

    curr_x, _ = _to_4d_nchw(xa, channels_last=channels_last)
    curr_y, _ = _to_4d_nchw(ya, channels_last=channels_last)
    batch_size = curr_x.shape[0]
    n_scales = len(w_list)
    prod = torch.ones((batch_size,), dtype=dtype, device=device)

    for idx, weight in enumerate(w_list):
        _, cs_map, ssim_map = _ssim_components_nchw(
            curr_x,
            curr_y,
            data_range=data_range,
            win_size=win_size,
            sigma=sigma,
            k1=k1,
            k2=k2,
            padding=padding,
        )
        if idx < n_scales - 1:
            cs_val = torch.mean(cs_map, dim=(1, 2, 3))
            if clamp_negative:
                cs_val = torch.clamp(cs_val, min=0.0)
            elif bool(torch.any(cs_val < 0.0).item()):
                neg_v = float(torch.min(cs_val).detach().item())
                raise ValueError(f"Negative pooled contrast-structure {neg_v} at scale {idx + 1}.")
            prod = prod * _safe_pow(cs_val, weight)
            curr_x = _downsample_2x_box_nchw(curr_x)
            curr_y = _downsample_2x_box_nchw(curr_y)
        else:
            ssim_val = torch.mean(ssim_map, dim=(1, 2, 3))
            if not math.isclose(weight, 1.0):
                if clamp_negative:
                    ssim_val = torch.clamp(ssim_val, min=0.0)
                elif bool(torch.any(ssim_val < 0.0).item()):
                    neg_v = float(torch.min(ssim_val).detach().item())
                    raise ValueError(f"Negative pooled coarsest-scale SSIM {neg_v}.")
                prod = prod * _safe_pow(ssim_val, weight)
            else:
                prod = prod * ssim_val
    return torch.mean(prod)


def dists_from_features(
    ref_levels: Sequence[Any],
    dist_levels: Sequence[Any],
    alpha_weights: Sequence[Any],
    beta_weights: Sequence[Any],
    *,
    c1: float = 1e-6,
    c2: float = 1e-6,
) -> Tensor:
    """Compute DISTS dissimilarity from aligned multiscale feature maps (Formula 34)."""
    if c1 <= 0.0 or c2 <= 0.0:
        raise ValueError(f"Stabilizers c1, c2 must be strictly positive, got ({c1}, {c2})")
    n_levels = len(ref_levels)
    if not (
        n_levels > 0
        and len(dist_levels) == n_levels
        and len(alpha_weights) == n_levels
        and len(beta_weights) == n_levels
    ):
        raise ValueError("All level sequences must be non-empty and have the same length.")

    dtype, device = _infer_dtype_device(*ref_levels, *dist_levels, *alpha_weights, *beta_weights)
    weight_sum = 0.0
    similarity: Tensor | None = None
    expected_ndim: int | None = None
    expected_batch: int | None = None

    for x_raw, y_raw, a_raw, b_raw in zip(ref_levels, dist_levels, alpha_weights, beta_weights):
        x_lvl = _as_float_tensor(x_raw, dtype=dtype, device=device)
        y_lvl = _as_float_tensor(y_raw, dtype=dtype, device=device)
        a_w = _as_float_tensor(a_raw, dtype=dtype, device=device).reshape(-1)
        b_w = _as_float_tensor(b_raw, dtype=dtype, device=device).reshape(-1)

        if x_lvl.shape != y_lvl.shape or x_lvl.ndim not in (3, 4):
            raise ValueError(
                f"Expected matching 3D (C, H, W) or 4D (B, C, H, W) maps, got {tuple(x_lvl.shape)} vs {tuple(y_lvl.shape)}"
            )
        if expected_ndim is None:
            expected_ndim = x_lvl.ndim
        elif x_lvl.ndim != expected_ndim:
            raise ValueError(f"All feature levels must share ndim={expected_ndim}, got {x_lvl.ndim}")

        if x_lvl.ndim == 3:
            x_lvl = x_lvl.unsqueeze(0)
            y_lvl = y_lvl.unsqueeze(0)

        if expected_batch is None:
            expected_batch = x_lvl.shape[0]
            similarity = torch.zeros((expected_batch,), dtype=dtype, device=device)
        elif x_lvl.shape[0] != expected_batch:
            raise ValueError(f"Batch size mismatch across levels: {x_lvl.shape[0]} vs {expected_batch}")

        c = x_lvl.shape[1]
        if a_w.numel() != c or b_w.numel() != c:
            raise ValueError(f"Weight lengths ({a_w.numel()}, {b_w.numel()}) must match channels C={c}")
        if bool(torch.any(a_w < 0.0).item()) or bool(torch.any(b_w < 0.0).item()):
            raise ValueError("DISTS weights alpha and beta must be non-negative.")

        weight_sum += float((torch.sum(a_w.detach()) + torch.sum(b_w.detach())).item())

        mu_x = torch.mean(x_lvl, dim=(-2, -1))
        mu_y = torch.mean(y_lvl, dim=(-2, -1))
        xc = x_lvl - mu_x.unsqueeze(-1).unsqueeze(-1)
        yc = y_lvl - mu_y.unsqueeze(-1).unsqueeze(-1)
        var_x = torch.mean(xc * xc, dim=(-2, -1))
        var_y = torch.mean(yc * yc, dim=(-2, -1))
        cov_xy = torch.mean(xc * yc, dim=(-2, -1))

        l_ij = (2.0 * mu_x * mu_y + c1) / (mu_x * mu_x + mu_y * mu_y + c1)
        s_ij = (2.0 * cov_xy + c2) / (var_x + var_y + c2)
        level_sim = torch.sum(a_w.unsqueeze(0) * l_ij + b_w.unsqueeze(0) * s_ij, dim=1)
        similarity = similarity + level_sim  # type: ignore[operator]

    if not math.isclose(weight_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Sum of DISTS weights sum(alpha + beta) must equal 1, got {weight_sum}")
    return 1.0 - torch.mean(similarity)  # type: ignore[arg-type]


def cosine_similarity(x: Any, y: Any, *, eps: float = 0.0) -> Tensor:
    """Compute cosine similarity s(x, y) = (x^T y) / (||x||_2 ||y||_2) (Formula 35)."""
    if eps < 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be finite and non-negative, got {eps}")
    dtype, device = _infer_dtype_device(x, y)
    xa = _as_float_tensor(x, dtype=dtype, device=device)
    ya = _as_float_tensor(y, dtype=dtype, device=device)
    if xa.shape != ya.shape or xa.ndim == 0 or xa.shape[-1] == 0:
        raise ValueError(
            f"Expected matching non-empty trailing vector shapes, got {tuple(xa.shape)} vs {tuple(ya.shape)}"
        )
    nx_sq = torch.sum(xa * xa, dim=-1)
    ny_sq = torch.sum(ya * ya, dim=-1)
    if eps == 0.0 and (bool(torch.any(nx_sq == 0.0).item()) or bool(torch.any(ny_sq == 0.0).item())):
        raise ValueError("Zero-norm vector encountered in cosine_similarity with eps=0.")
    nx = _safe_sqrt(nx_sq)
    ny = _safe_sqrt(ny_sq)
    denom = torch.clamp(nx * ny, min=eps)
    return torch.sum(xa * ya, dim=-1) / denom


def cosine_similarity_grad(x: Any, y: Any) -> Tensor:
    """Compute analytical derivative nabla_x s(x, y) = (y_hat - s x_hat) / ||x||_2 (Formula 35)."""
    dtype, device = _infer_dtype_device(x, y)
    xa = _as_float_tensor(x, dtype=dtype, device=device)
    ya = _as_float_tensor(y, dtype=dtype, device=device)
    if xa.shape != ya.shape or xa.ndim == 0 or xa.shape[-1] == 0:
        raise ValueError(
            f"Expected matching non-empty trailing vector shapes, got {tuple(xa.shape)} vs {tuple(ya.shape)}"
        )
    nx_sq = torch.sum(xa * xa, dim=-1, keepdim=True)
    ny_sq = torch.sum(ya * ya, dim=-1, keepdim=True)
    if bool(torch.any(nx_sq == 0.0).item()) or bool(torch.any(ny_sq == 0.0).item()):
        raise ValueError("Zero-norm vector encountered in cosine_similarity_grad.")
    nx = torch.sqrt(nx_sq)
    ny = torch.sqrt(ny_sq)
    x_hat = xa / nx
    y_hat = ya / ny
    s = torch.sum(x_hat * y_hat, dim=-1, keepdim=True)
    return (y_hat - s * x_hat) / nx


def biometric_fmr(non_mated_scores: Any, threshold: float) -> float:
    """Compute False Match Rate FMR(tau) = (1/|I|) sum 1_{s_i >= tau} (Formula 36)."""
    scores = _as_float_tensor(non_mated_scores).reshape(-1)
    if scores.numel() == 0:
        raise ValueError("non_mated_scores must be non-empty.")
    return float(torch.mean((scores >= threshold).to(torch.float64)).item())


def biometric_fnmr(mated_scores: Any, threshold: float) -> float:
    """Compute False Non-Match Rate FNMR(tau) = (1/|G|) sum 1_{s_i < tau} (Formula 36)."""
    scores = _as_float_tensor(mated_scores).reshape(-1)
    if scores.numel() == 0:
        raise ValueError("mated_scores must be non-empty.")
    return float(torch.mean((scores < threshold).to(torch.float64)).item())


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
    mated_scores: Any,
    non_mated_scores: Any,
    thresholds: Any,
) -> tuple[Tensor, Tensor]:
    """Evaluate (FMR(tau), FNMR(tau)) 1D tensors over a vector of thresholds (Formula 36)."""
    taus = _as_float_tensor(thresholds).reshape(-1)
    fmrs = torch.tensor(
        [biometric_fmr(non_mated_scores, float(t.item())) for t in taus],
        dtype=torch.float64,
        device=taus.device,
    )
    fnmrs = torch.tensor(
        [biometric_fnmr(mated_scores, float(t.item())) for t in taus],
        dtype=torch.float64,
        device=taus.device,
    )
    return fmrs, fnmrs


def two_afc_accuracy(responses: Any) -> float:
    """Compute 2AFC sample accuracy p_hat = (1/n) sum X_i for binary responses in {0, 1} (Formula 37)."""
    arr = _as_float_tensor(responses).reshape(-1)
    if arr.numel() == 0:
        raise ValueError("responses must be non-empty.")
    if not bool(torch.all((arr == 0.0) | (arr == 1.0)).item()):
        raise ValueError("responses must contain only binary values 0 or 1.")
    return float(torch.mean(arr.to(torch.float64)).item())


def two_afc_two_sided_pvalue(k_correct: int, n_trials: int) -> float:
    """Compute exact two-sided Binomial(n, 1/2) p-value about chance (Formula 37)."""
    if not isinstance(n_trials, int) or isinstance(n_trials, bool) or n_trials < 1:
        raise ValueError(f"n_trials must be a positive integer, got {n_trials}")
    if not isinstance(k_correct, int) or isinstance(k_correct, bool) or not (0 <= k_correct <= n_trials):
        raise ValueError(f"k_correct must satisfy 0 <= k <= {n_trials}, got {k_correct}")

    dist = abs(2 * k_correct - n_trials)
    if dist == 0:
        return 1.0

    k_low = (n_trials - dist) // 2
    if n_trials <= 1000:
        tail_count = sum(math.comb(n_trials, k) for k in range(k_low + 1))
        total_count = 2 * tail_count
        return min(1.0, math.ldexp(float(total_count), -n_trials))

    log_2n = n_trials * math.log(2.0)
    log_n_fact = math.lgamma(n_trials + 1)
    log_terms = [
        log_n_fact - math.lgamma(k + 1) - math.lgamma(n_trials - k + 1) - log_2n
        for k in range(k_low + 1)
    ]
    m = max(log_terms)
    tail_prob = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, 2.0 * tail_prob)
