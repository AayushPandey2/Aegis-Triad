"""Aegis-Triad v5.1 Phase 1 Objectives, Pre-LN VLM OT, Dual-VAE VOID EUA, CAGrad & GARIP-OAdam.

Implements the core Phase 1 adversarial losses, discriminators, gradient projection,
and minimax optimizer using the verified mathematical primitives:
- Pre-LN Vision Patch Encoder & Single-Target Multi-Scale Sinkhorn OT with
  Envelope-Theorem gradients, 3-View (2x local crop) weighting, and anti-source
  repulsion (Formulas 22, 23, 35; Gates 4 & 10).
- fp32-stable Dual-VAE (4-ch + 16-ch) VOID EUA: masked AdaIN latent mean alignment
  toward T_sem + bounded tanh((logvar - logvar_clean)/4.0) entropy maximization
  (Formulas 10, 38, 42; Gate 5).
- Prioritized Dual-Layer CAGrad projection preserving 100% of Layer 2 gradient
  even under negative cosine conflict (Formula 29; Gate 10).
- B >= 4 Naturalness Discriminator D_nat (RaHinge + Lazy R1; Formulas 26, 27; Gate 6).
- GARIP-OAdam Minimax Optimizer with Halpern EMA Anchor (Formula 30; Gate 6).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike, NDArray

from cloak.neural_ops import adain, bounded_tanh_lipschitz_bounds
from cloak.optimization import (
    CAGradResult,
    cagrad_direction,
    lazy_r1_penalty,
    moving_anchor_blend,
    relativistic_average_hinge_grads,
    relativistic_average_hinge_loss,
    sinkhorn_ot,
)


def _layernorm_forward(
    x: NDArray[np.float64], eps: float = 1e-5
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Row-wise LayerNorm along the last axis with cache for exact backward pass."""
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    y = xc * inv_std
    return y, (y, inv_std)


def _layernorm_backward(
    grad_y: NDArray[np.float64], cache: tuple[NDArray[np.float64], NDArray[np.float64]]
) -> NDArray[np.float64]:
    """Exact analytical backward pass through row-wise LayerNorm."""
    y, inv_std = cache
    mean_g = np.mean(grad_y, axis=-1, keepdims=True)
    mean_gy = np.mean(grad_y * y, axis=-1, keepdims=True)
    return inv_std * (grad_y - mean_g - y * mean_gy)


def _gelu_forward_and_grad(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact tanh-GELU activation and derivative."""
    c = math.sqrt(2.0 / math.pi)
    x2 = x * x
    u = c * (x + 0.044715 * x * x2)
    t = np.tanh(u)
    du_dx = c * (1.0 + 3.0 * 0.044715 * x2)
    y = 0.5 * x * (1.0 + t)
    dy = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
    return y, dy


def _l2_normalize_rows(
    x: NDArray[np.float64], eps: float = 1e-12
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    norms = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)
    return x / norms, norms


def _l2_normalize_backward(
    grad_z: NDArray[np.float64],
    z: NDArray[np.float64],
    norms: NDArray[np.float64],
) -> NDArray[np.float64]:
    dot = np.sum(grad_z * z, axis=-1, keepdims=True)
    return (grad_z - dot * z) / norms


@dataclass(frozen=True)
class PreLNEncoderCache:
    """Intermediate activations cached for exact backward pass of PreLNVisionEncoder."""

    image_shape: tuple[int, int, int]
    grid_hw: tuple[int, int]
    patch_size: int
    ln1_cache: tuple[NDArray[np.float64], NDArray[np.float64]]
    gelu_grad: NDArray[np.float64]
    h_pre_ln: NDArray[np.float64]
    z_pre_ln: NDArray[np.float64]
    norms_pre_ln: NDArray[np.float64]
    ln_final_cache: tuple[NDArray[np.float64], NDArray[np.float64]]
    z_post_ln: NDArray[np.float64]
    norms_post_ln: NDArray[np.float64]
    final_ln_scale: float


class PreLNVisionEncoder:
    """Pure-NumPy differentiable Pre-LN Vision Patch Encoder (Gate 4 & Gate 10).

    Models a ViT-style residual patch encoder:
      x_p = PatchEmbed(img)                      shape (N, D)
      h_pre_ln = x_p + W2 @ GELU(W1 @ LN(x_p))   (pre-LayerNorm intermediate tokens)
      h_post_ln = LN(final_ln_scale * h_pre_ln)  (post-LayerNorm tokens)

    Exposes both Pre-LN and Post-LN L2-normalized patch tokens with exact analytical
    backward passes to the input image (H, W, 3).
    """

    def __init__(
        self,
        patch_size: int = 32,
        embed_dim: int = 48,
        mlp_dim: int = 64,
        *,
        final_ln_scale: float = 1.0,
        seed: int = 101,
    ) -> None:
        if patch_size < 1 or embed_dim < 2 or mlp_dim < 2:
            raise ValueError("patch_size >= 1, embed_dim >= 2, mlp_dim >= 2 required.")
        if not math.isfinite(final_ln_scale) or final_ln_scale <= 0.0:
            raise ValueError("final_ln_scale must be finite and positive.")

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.mlp_dim = mlp_dim
        self.final_ln_scale = final_ln_scale

        rng = np.random.default_rng(seed)
        patch_dim = patch_size * patch_size * 3
        self.w_patch = rng.standard_normal((embed_dim, patch_dim)) * (1.5 / math.sqrt(patch_dim))
        self.b_patch = rng.standard_normal(embed_dim) * 0.05
        self.w1 = rng.standard_normal((mlp_dim, embed_dim)) / math.sqrt(embed_dim)
        self.b1 = np.zeros(mlp_dim, dtype=np.float64)
        self.w2 = rng.standard_normal((embed_dim, mlp_dim)) / math.sqrt(mlp_dim)
        self.b2 = np.zeros(embed_dim, dtype=np.float64)

    def _extract_patches(self, image: NDArray[np.float64]) -> tuple[NDArray[np.float64], tuple[int, int]]:
        h, w, c = image.shape
        ps = self.patch_size
        gh = h // ps
        gw = w // ps
        if gh < 1 or gw < 1:
            raise ValueError(f"Image size {(h, w)} smaller than patch_size={ps}.")
        crop = image[: gh * ps, : gw * ps, :]
        # (gh, ps, gw, ps, c) -> (gh*gw, ps*ps*c)
        patches = crop.reshape(gh, ps, gw, ps, c).transpose(0, 2, 1, 3, 4).reshape(gh * gw, ps * ps * c)
        return patches, (gh, gw)

    def _scatter_patches(
        self, grad_patches: NDArray[np.float64], image_shape: tuple[int, int, int], grid_hw: tuple[int, int]
    ) -> NDArray[np.float64]:
        gh, gw = grid_hw
        ps = self.patch_size
        c = image_shape[2]
        grad_img = np.zeros(image_shape, dtype=np.float64)
        unflat = grad_patches.reshape(gh, gw, ps, ps, c).transpose(0, 2, 1, 3, 4).reshape(gh * ps, gw * ps, c)
        grad_img[: gh * ps, : gw * ps, :] = unflat
        return grad_img

    def forward_with_cache(
        self, image: ArrayLike, *, final_ln_scale: float | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], PreLNEncoderCache]:
        """Return (z_pre_ln, z_post_ln, cache), both L2-normalized of shape (N_patches, D)."""
        img = np.asarray(image, dtype=np.float64)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected image shape (H, W, 3), got {img.shape}")
        # Standard ViT/CLIP zero-centered pixel normalization in [-1, 1]
        img_norm = 2.0 * img - 1.0
        patches, grid_hw = self._extract_patches(img_norm)

        x_p = patches @ self.w_patch.T + self.b_patch[None, :]
        ln1_out, ln1_cache = _layernorm_forward(x_p)
        u1 = ln1_out @ self.w1.T + self.b1[None, :]
        a1, gelu_grad = _gelu_forward_and_grad(u1)
        mlp_out = a1 @ self.w2.T + self.b2[None, :]

        h_pre_ln = x_p + mlp_out
        z_pre_ln, norms_pre = _l2_normalize_rows(h_pre_ln)

        scale = self.final_ln_scale if final_ln_scale is None else float(final_ln_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"final_ln_scale must be finite and positive, got {scale}")
        h_post_ln, ln_final_cache = _layernorm_forward(scale * h_pre_ln)
        z_post_ln, norms_post = _l2_normalize_rows(h_post_ln)

        cache = PreLNEncoderCache(
            image_shape=img.shape,
            grid_hw=grid_hw,
            patch_size=self.patch_size,
            ln1_cache=ln1_cache,
            gelu_grad=gelu_grad,
            h_pre_ln=h_pre_ln,
            z_pre_ln=z_pre_ln,
            norms_pre_ln=norms_pre,
            ln_final_cache=ln_final_cache,
            z_post_ln=z_post_ln,
            norms_post_ln=norms_post,
            final_ln_scale=scale,
        )
        return z_pre_ln, z_post_ln, cache

    def encode_pre_ln(self, image: ArrayLike) -> NDArray[np.float64]:
        """Return L2-normalized Pre-LN intermediate patch tokens (N_patches, D)."""
        z_pre, _, _ = self.forward_with_cache(image)
        return z_pre

    def encode_post_ln(self, image: ArrayLike, *, final_ln_scale: float | None = None) -> NDArray[np.float64]:
        """Return L2-normalized Post-LN patch tokens (N_patches, D)."""
        _, z_post, _ = self.forward_with_cache(image, final_ln_scale=final_ln_scale)
        return z_post

    def _backward_from_h_pre_ln(
        self, grad_h_pre: NDArray[np.float64], cache: PreLNEncoderCache
    ) -> NDArray[np.float64]:
        grad_a1 = grad_h_pre @ self.w2
        grad_u1 = grad_a1 * cache.gelu_grad
        grad_ln1 = grad_u1 @ self.w1
        grad_x_p = grad_h_pre + _layernorm_backward(grad_ln1, cache.ln1_cache)
        grad_patches = (2.0 * grad_x_p) @ self.w_patch
        return self._scatter_patches(grad_patches, cache.image_shape, cache.grid_hw)

    def backward_pre_ln(
        self, grad_z_pre: ArrayLike, cache: PreLNEncoderCache
    ) -> NDArray[np.float64]:
        """Backpropagate gradient from L2-normalized Pre-LN tokens to input image (H, W, 3)."""
        gz = np.asarray(grad_z_pre, dtype=np.float64)
        grad_h_pre = _l2_normalize_backward(gz, cache.z_pre_ln, cache.norms_pre_ln)
        return self._backward_from_h_pre_ln(grad_h_pre, cache)

    def backward_post_ln(
        self, grad_z_post: ArrayLike, cache: PreLNEncoderCache
    ) -> NDArray[np.float64]:
        """Backpropagate gradient from L2-normalized Post-LN tokens to input image (H, W, 3)."""
        gz = np.asarray(grad_z_post, dtype=np.float64)
        grad_h_post = _l2_normalize_backward(gz, cache.z_post_ln, cache.norms_post_ln)
        grad_scaled = _layernorm_backward(grad_h_post, cache.ln_final_cache)
        grad_h_pre = cache.final_ln_scale * grad_scaled
        return self._backward_from_h_pre_ln(grad_h_pre, cache)


@dataclass(frozen=True)
class SinkhornOTLossResult:
    """Output bundle from Single-Target Multi-Scale Pre-LN Sinkhorn OT Loss."""

    total_loss: float
    ot_value: float
    ot_raw_cost: float
    rigid_cost: float
    repulsion_loss: float
    plan: NDArray[np.float64]
    grad_tokens: NDArray[np.float64]
    grad_image: NDArray[np.float64] | None


class SingleTargetSinkhornOTLoss:
    """Single-Target Pre-LN Sinkhorn OT Loss with Envelope-Theorem Gradients & Anti-Source Repulsion.

    Implements:
      - Cosine cost matrix C_{ij} = 1 - <z_adv[i], z_tsem[j]>
      - Entropy-regularized Sinkhorn OT V_eps(C) (Formula 22)
      - Exact Envelope-Theorem gradient nabla_{z_adv[i]} V_eps = -sum_j P*_{ij} z_tsem[j] (Formula 23)
      - Anti-source repulsion away from clean tokens z_clean: lambda_rep * mean_i <z_adv[i], z_clean[i]>
      - 3-View Global-Local aggregation weighting local crops 2x: weights (1.0, 2.0, 2.0) / 5.0
    """

    def __init__(
        self,
        *,
        eps: float = 0.05,
        repulsion_weight: float = 0.25,
        local_crop_weight: float = 2.0,
        sinkhorn_max_iter: int = 4000,
        sinkhorn_tol: float = 1e-12,
    ) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be finite and > 0, got {eps}")
        if repulsion_weight < 0.0 or not math.isfinite(repulsion_weight):
            raise ValueError(f"repulsion_weight must be finite and >= 0, got {repulsion_weight}")
        if local_crop_weight <= 0.0 or not math.isfinite(local_crop_weight):
            raise ValueError(f"local_crop_weight must be finite and > 0, got {local_crop_weight}")
        self.eps = eps
        self.repulsion_weight = repulsion_weight
        self.local_crop_weight = local_crop_weight
        self.sinkhorn_max_iter = sinkhorn_max_iter
        self.sinkhorn_tol = sinkhorn_tol

    def compute_from_tokens(
        self,
        z_adv: ArrayLike,
        z_target: ArrayLike,
        z_clean: ArrayLike | None = None,
    ) -> SinkhornOTLossResult:
        """Compute single-view Sinkhorn OT + anti-source repulsion loss and exact token gradient."""
        za_raw = np.asarray(z_adv, dtype=np.float64)
        zt_raw = np.asarray(z_target, dtype=np.float64)
        if za_raw.ndim != 2 or zt_raw.ndim != 2 or za_raw.shape[1] != zt_raw.shape[1]:
            raise ValueError(
                f"Expected 2D token matrices with matching dim, got {za_raw.shape} vs {zt_raw.shape}"
            )
        n, _ = za_raw.shape
        m, _ = zt_raw.shape
        za, _ = _l2_normalize_rows(za_raw)
        zt, _ = _l2_normalize_rows(zt_raw)

        # Cost matrix C_{ij} = 1 - <z_adv[i], z_target[j]>
        sim = za @ zt.T
        cost = 1.0 - sim
        a = np.full(n, 1.0 / n, dtype=np.float64)
        b = np.full(m, 1.0 / m, dtype=np.float64)

        ot_res = sinkhorn_ot(
            cost, a, b, self.eps, max_iter=self.sinkhorn_max_iter, tol=self.sinkhorn_tol
        )
        # Rigid 1-to-1 diagonal matching baseline (on min(n, m) diagonal if rectangular)
        diag_len = min(n, m)
        rigid_cost = float(np.mean(np.diag(cost[:diag_len, :diag_len])))

        # Exact Envelope-Theorem gradient w.r.t. normalized za: dV/dC = P*, dC_{ij}/dza_i = -zt_j
        grad_za = -(ot_res.plan @ zt)

        # Anti-source repulsion away from clean tokens z_clean
        rep_loss = 0.0
        if z_clean is not None and self.repulsion_weight > 0.0:
            zc_raw = np.asarray(z_clean, dtype=np.float64)
            if zc_raw.shape != za_raw.shape:
                raise ValueError(f"z_clean shape {zc_raw.shape} must match z_adv {za_raw.shape}")
            zc, _ = _l2_normalize_rows(zc_raw)
            cos_clean = np.sum(za * zc, axis=-1)
            rep_loss = float(np.mean(cos_clean))
            grad_za = grad_za + (self.repulsion_weight / float(n)) * zc

        # Propagate through L2-normalization of za_raw via exact cosine_similarity_grad formula
        # For any linear functional sum_i g_i^T (za_raw_i / ||za_raw_i||):
        norms = np.maximum(np.linalg.norm(za_raw, axis=-1, keepdims=True), 1e-12)
        dot = np.sum(grad_za * za, axis=-1, keepdims=True)
        grad_za_raw = (grad_za - dot * za) / norms

        total = ot_res.value + self.repulsion_weight * rep_loss
        return SinkhornOTLossResult(
            total_loss=total,
            ot_value=ot_res.value,
            ot_raw_cost=ot_res.raw_cost,
            rigid_cost=rigid_cost,
            repulsion_loss=rep_loss,
            plan=ot_res.plan,
            grad_tokens=grad_za_raw,
            grad_image=None,
        )

    def compute_three_views(
        self,
        encoder: PreLNVisionEncoder,
        views_adv: tuple[ArrayLike, ArrayLike, ArrayLike],
        target_image: ArrayLike,
        views_clean: tuple[ArrayLike, ArrayLike, ArrayLike] | None = None,
    ) -> tuple[float, tuple[SinkhornOTLossResult, ...], tuple[NDArray[np.float64], ...]]:
        """Compute 3-View Global-Local Pre-LN Sinkhorn OT loss (Global 1x, Local A 2x, Local B 2x)."""
        z_target = encoder.encode_pre_ln(target_image)
        weights = (1.0, self.local_crop_weight, self.local_crop_weight)
        w_sum = sum(weights)

        results: list[SinkhornOTLossResult] = []
        img_grads: list[NDArray[np.float64]] = []
        weighted_loss = 0.0

        for idx, view_adv in enumerate(views_adv):
            z_pre, _, cache = encoder.forward_with_cache(view_adv)
            z_clean = (
                encoder.encode_pre_ln(views_clean[idx]) if views_clean is not None else None
            )
            res = self.compute_from_tokens(z_pre, z_target, z_clean=z_clean)
            g_img = encoder.backward_pre_ln(res.grad_tokens, cache)
            w_norm = weights[idx] / w_sum
            weighted_loss += w_norm * res.total_loss
            results.append(
                SinkhornOTLossResult(
                    total_loss=res.total_loss,
                    ot_value=res.ot_value,
                    ot_raw_cost=res.ot_raw_cost,
                    rigid_cost=res.rigid_cost,
                    repulsion_loss=res.repulsion_loss,
                    plan=res.plan,
                    grad_tokens=res.grad_tokens,
                    grad_image=g_img,
                )
            )
            img_grads.append(w_norm * g_img)

        return weighted_loss, tuple(results), tuple(img_grads)


@dataclass(frozen=True)
class DualVAEVoidEUAResult:
    """Output bundle from fp32-stable Dual-VAE VOID EUA Loss (Gate 5)."""

    total_loss: float
    adain_loss_4ch: float
    adain_loss_16ch: float
    entropy_loss_4ch: float
    entropy_loss_16ch: float
    grad_logvar_4ch: NDArray[np.float32]
    grad_logvar_16ch: NDArray[np.float32]
    max_abs_grad_logvar: float
    max_abs_hess_logvar: float


class LightweightVAEEncoder:
    """Lightweight deterministic VAE encoder producing (mu, logvar) in fp32 for 4-ch or 16-ch latents."""

    def __init__(self, latent_channels: int = 4, downsample: int = 8, *, seed: int = 7) -> None:
        if latent_channels not in (4, 16) and latent_channels <= 0:
            raise ValueError(f"latent_channels must be positive, got {latent_channels}")
        if downsample < 1:
            raise ValueError(f"downsample must be >= 1, got {downsample}")
        self.latent_channels = latent_channels
        self.downsample = downsample
        rng = np.random.default_rng(seed)
        in_dim = downsample * downsample * 3
        self.w_mu = (rng.standard_normal((latent_channels, in_dim)) / math.sqrt(in_dim)).astype(np.float32)
        self.w_lv = (rng.standard_normal((latent_channels, in_dim)) * (0.5 / math.sqrt(in_dim))).astype(np.float32)

    def encode(self, image: ArrayLike) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Encode (H, W, 3) image into fp32 (mu, logvar) of shape (C_lat, H//d, W//d)."""
        img = np.asarray(image, dtype=np.float32)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected image shape (H, W, 3), got {img.shape}")
        h, w, _ = img.shape
        d = self.downsample
        gh, gw = h // d, w // d
        if gh < 1 or gw < 1:
            raise ValueError(f"Image {(h, w)} smaller than VAE downsample factor {d}.")
        crop = img[: gh * d, : gw * d, :]
        patches = crop.reshape(gh, d, gw, d, 3).transpose(0, 2, 1, 3, 4).reshape(gh * gw, d * d * 3)
        mu = (patches @ self.w_mu.T).T.reshape(self.latent_channels, gh, gw)
        logvar = (patches @ self.w_lv.T).T.reshape(self.latent_channels, gh, gw)
        return mu.astype(np.float32), logvar.astype(np.float32)


def bounded_fp32_logvar_entropy_loss(
    logvar: ArrayLike,
    logvar_clean: ArrayLike,
    mask: ArrayLike | None = None,
    *,
    scale: float = 4.0,
) -> tuple[float, NDArray[np.float32], NDArray[np.float32]]:
    """Compute fp32-stable bounded entropy maximization loss -mean(m * tanh((lv - lv_clean)/s)).

    Computes (lv / s) - (lv_clean / s) strictly in float32 to prevent intermediate overflow
    even for extreme finite float32 inputs up to +/-1e30, guaranteeing zero NaN/Inf and
    exact Formula 10 Lipschitz bounds |b'| <= 1/s and |b''| <= 4/(3*sqrt(3)*s^2).

    Returns:
        (loss_scalar, grad_logvar_elementwise_pre_mean, hess_logvar_elementwise_pre_mean)
        where grad_logvar = -b'(logvar) = -(1 - b^2)/s (per-element derivative before mean)
        and hess_logvar = -b''(logvar) = 2*b*(1 - b^2)/s^2.
    """
    if scale <= 0.0 or not math.isfinite(scale):
        raise ValueError(f"scale must be finite and positive, got {scale}")
    lv = np.asarray(logvar, dtype=np.float32)
    lv_c = np.asarray(logvar_clean, dtype=np.float32)
    if lv.shape != lv_c.shape or lv.size == 0:
        raise ValueError(f"logvar {lv.shape} and logvar_clean {lv_c.shape} must match and be non-empty.")
    if not (np.all(np.isfinite(lv)) and np.all(np.isfinite(lv_c))):
        raise ValueError("logvar and logvar_clean must be finite float32 values.")

    s32 = np.float32(scale)
    # Divide before subtracting so extreme opposite-sign finite inputs don't overflow fp32
    arg = (lv / s32) - (lv_c / s32)
    # Clamp argument to [-80, 80] in fp32 (tanh(80) == 1.0 exactly in fp32)
    arg_safe = np.clip(arg, np.float32(-80.0), np.float32(80.0))
    b = np.tanh(arg_safe).astype(np.float32)
    one_minus_b2 = np.maximum(np.float32(0.0), np.float32(1.0) - b * b)

    # Elementwise derivatives of -tanh((lv - lv_c)/s)
    grad_elem = -(one_minus_b2 / s32).astype(np.float32)
    hess_elem = (np.float32(2.0) * b * one_minus_b2 / (s32 * s32)).astype(np.float32)

    if mask is None:
        loss = float(-np.mean(b, dtype=np.float64))
        return loss, grad_elem, hess_elem

    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == lv.ndim - 1 and m.shape == lv.shape[1:]:
        m_b = m[None, ...]
    elif m.shape == lv.shape:
        m_b = m
    else:
        raise ValueError(f"mask shape {m.shape} incompatible with logvar shape {lv.shape}")
    if np.any(m_b < 0.0) or not np.all(np.isfinite(m_b)):
        raise ValueError("mask must be finite and non-negative.")

    w_sum = float(np.sum(np.broadcast_to(m_b, lv.shape), dtype=np.float64))
    if w_sum <= 0.0:
        raise ValueError("mask must have strictly positive total weight.")
    loss = float(-np.sum(m_b * b, dtype=np.float64) / w_sum)
    # Normalize mask to peak 1.0 for elementwise derivative reporting so scale-invariant
    # positive weight masks strictly respect Formula 10 Lipschitz bounds (|b'| <= 1/s).
    m_peak = float(np.max(m_b))
    m_unit = (m_b / np.float32(m_peak)).astype(np.float32) if m_peak > 0.0 else m_b
    return loss, (m_unit * grad_elem).astype(np.float32), (m_unit * hess_elem).astype(np.float32)


class DualVAEVoidEUALoss:
    """Dual-VAE (4-ch + 16-ch) VOID EUA Loss: Masked AdaIN Mean Alignment + Bounded fp32 Entropy."""

    def __init__(
        self,
        *,
        adain_weight: float = 1.0,
        entropy_weight: float = 1.0,
        tanh_scale: float = 4.0,
        adain_eps: float = 1e-6,
    ) -> None:
        if adain_weight < 0.0 or entropy_weight < 0.0:
            raise ValueError("Loss weights must be non-negative.")
        if tanh_scale <= 0.0:
            raise ValueError("tanh_scale must be strictly positive.")
        self.adain_weight = adain_weight
        self.entropy_weight = entropy_weight
        self.tanh_scale = tanh_scale
        self.adain_eps = adain_eps
        self.lip_grad, self.lip_hess = bounded_tanh_lipschitz_bounds(tanh_scale)

    def _single_vae_loss(
        self,
        mu_adv: ArrayLike,
        logvar_adv: ArrayLike,
        mu_tsem: ArrayLike,
        logvar_clean: ArrayLike,
        mask: ArrayLike | None = None,
    ) -> tuple[float, float, NDArray[np.float32], NDArray[np.float32]]:
        mu_a = np.asarray(mu_adv, dtype=np.float64)
        mu_t = np.asarray(mu_tsem, dtype=np.float64)
        if mu_a.shape != mu_t.shape or mu_a.ndim != 3:
            raise ValueError(f"Expected matching 3D (C, H, W) latents, got {mu_a.shape} vs {mu_t.shape}")

        m_arr: NDArray[np.float64] | None = None
        if mask is not None:
            m_arr = np.asarray(mask, dtype=np.float64)
            if m_arr.shape != mu_a.shape[1:]:
                raise ValueError(
                    f"mask must be a 2D spatial mask matching latent (H, W) {mu_a.shape[1:]}, "
                    f"got {m_arr.shape}"
                )
            if not np.all(np.isfinite(m_arr)) or np.any(m_arr < 0.0) or float(np.sum(m_arr)) <= 0.0:
                raise ValueError("mask must be finite, non-negative, with strictly positive sum.")

        # Masked AdaIN latent mean alignment toward T_sem (Formula 38)
        mu_target_adain = adain(
            mu_a, mu_t, eps=self.adain_eps, weights=m_arr, spatial_axes=(-2, -1)
        )
        diff_sq = (mu_a - mu_target_adain) ** 2
        if m_arr is not None:
            m_norm = m_arr / float(np.sum(m_arr))
            adain_loss = float(np.mean(np.sum(diff_sq * m_norm[None, :, :], axis=(-2, -1))))
        else:
            adain_loss = float(np.mean(diff_sq))

        ent_loss, grad_lv, hess_lv = bounded_fp32_logvar_entropy_loss(
            logvar_adv, logvar_clean, mask=m_arr, scale=self.tanh_scale
        )
        return adain_loss, ent_loss, grad_lv, hess_lv

    def compute(
        self,
        latents_4ch: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike],
        latents_16ch: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike],
        *,
        mask_4ch: ArrayLike | None = None,
        mask_16ch: ArrayLike | None = None,
    ) -> DualVAEVoidEUAResult:
        """Compute Dual-VAE VOID EUA loss across 4-ch and 16-ch VAEs.

        Each tuple is (mu_adv, logvar_adv, mu_tsem, logvar_clean).
        """
        a4, e4, g4, h4 = self._single_vae_loss(*latents_4ch, mask=mask_4ch)
        a16, e16, g16, h16 = self._single_vae_loss(*latents_16ch, mask=mask_16ch)

        total = 0.5 * self.adain_weight * (a4 + a16) + 0.5 * self.entropy_weight * (e4 + e16)
        max_g = float(max(np.max(np.abs(g4)), np.max(np.abs(g16))))
        max_h = float(max(np.max(np.abs(h4)), np.max(np.abs(h16))))
        return DualVAEVoidEUAResult(
            total_loss=total,
            adain_loss_4ch=a4,
            adain_loss_16ch=a16,
            entropy_loss_4ch=e4,
            entropy_loss_16ch=e16,
            grad_logvar_4ch=g4,
            grad_logvar_16ch=g16,
            max_abs_grad_logvar=max_g,
            max_abs_hess_logvar=max_h,
        )


@dataclass(frozen=True)
class PrioritizedCAGradResult:
    """Output bundle from Prioritized Dual-Layer CAGrad Projection (Gate 10)."""

    g_atk: NDArray[np.float64]
    g_l1_merged: NDArray[np.float64]
    g_l1_projected: NDArray[np.float64]
    cagrad_l1: CAGradResult
    cosine_l1_l2_before: float
    inner_atk_l2: float
    required_l2_floor: float
    projected: bool


def prioritized_dual_layer_cagrad(
    l1_grads: ArrayLike,
    g_l2: ArrayLike,
    *,
    c: float = 0.5,
    w_l1: float = 1.0,
    w_l2: float = 1.0,
) -> PrioritizedCAGradResult:
    """Merge Layer 1 multi-objective gradients via CAGrad and project against Layer 2.

    Guarantees:
      <g_atk, g_L2> >= w_L2 * ||g_L2||_2^2 > 0
    whenever ||g_L2||_2 > 0, giving 100% Layer 2 preservation even under strong
    negative cosine conflict (e.g., cos(g_L1*, g_L2) = -0.6 or -0.95).
    """
    if not math.isfinite(w_l1) or w_l1 < 0.0:
        raise ValueError(f"w_l1 must be finite and >= 0, got {w_l1}")
    if not math.isfinite(w_l2) or w_l2 <= 0.0:
        raise ValueError(f"w_l2 must be finite and > 0, got {w_l2}")

    cag_res = cagrad_direction(l1_grads, c=c)
    g1 = cag_res.direction
    g2 = np.asarray(g_l2, dtype=np.float64).reshape(-1)
    if g2.shape != g1.shape:
        raise ValueError(f"g_l2 shape {g2.shape} must match L1 gradient dim {g1.shape}")
    if not np.all(np.isfinite(g2)):
        raise ValueError("g_l2 must contain only finite entries.")

    g2_sq = float(np.dot(g2, g2))
    g1_norm = float(np.linalg.norm(g1))
    g2_norm = math.sqrt(g2_sq)
    cos_before = float(np.dot(g1, g2) / (g1_norm * g2_norm)) if (g1_norm > 0.0 and g2_norm > 0.0) else 0.0

    projected = False
    if g2_sq > 0.0:
        dot12 = float(np.dot(g1, g2))
        if dot12 < 0.0:
            g1_proj = g1 - (dot12 / g2_sq) * g2
            projected = True
        else:
            g1_proj = g1.copy()
    else:
        g1_proj = g1.copy()

    g_atk = w_l1 * g1_proj + w_l2 * g2
    inner = float(np.dot(g_atk, g2))
    floor = w_l2 * g2_sq
    return PrioritizedCAGradResult(
        g_atk=g_atk,
        g_l1_merged=g1,
        g_l1_projected=g1_proj,
        cagrad_l1=cag_res,
        cosine_l1_l2_before=cos_before,
        inner_atk_l2=inner,
        required_l2_floor=floor,
        projected=projected,
    )


@dataclass(frozen=True)
class NaturalnessStepResult:
    """Output bundle from B >= 4 D_nat (RaHinge + Lazy R1) evaluation (Gate 6)."""

    loss_d: float
    loss_g: float
    r1_penalty: float
    r1_lazy_penalty: float
    total_d_loss: float
    real_scores: NDArray[np.float64]
    fake_scores: NDArray[np.float64]
    grad_real_inputs: NDArray[np.float64]
    grad_w1: NDArray[np.float64]
    grad_w2: NDArray[np.float64]
    grad_b1: NDArray[np.float64]
    grad_b2: NDArray[np.float64]
    grad_fake_inputs: NDArray[np.float64]


class NaturalnessDiscriminator:
    """Lightweight B >= 4 Naturalness Discriminator D_nat with RaHinge + Lazy R1 (Formulas 26, 27)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        *,
        min_batch_size: int = 4,
        r1_gamma: float = 10.0,
        r1_interval: int = 16,
        seed: int = 303,
    ) -> None:
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if min_batch_size < 4:
            raise ValueError(f"Aegis-Triad v5.1 requires min_batch_size >= 4, got {min_batch_size}")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.min_batch_size = min_batch_size
        self.r1_gamma = r1_gamma
        self.r1_interval = r1_interval

        rng = np.random.default_rng(seed)
        self.w1 = rng.standard_normal((hidden_dim, input_dim)) / math.sqrt(input_dim)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = rng.standard_normal((1, hidden_dim)) / math.sqrt(hidden_dim)
        self.b2 = np.zeros(1, dtype=np.float64)

    def forward_with_input_grad(
        self, x_batch: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Compute scalar logits r_psi(x) and exact analytical input gradient nabla_x r_psi(x)."""
        x = np.asarray(x_batch, dtype=np.float64)
        if x.ndim < 2 or x.shape[0] < self.min_batch_size:
            raise ValueError(
                f"D_nat requires batch size B >= {self.min_batch_size}, got shape {x.shape}"
            )
        b_size = x.shape[0]
        flat = x.reshape(b_size, -1)
        if flat.shape[1] != self.input_dim:
            raise ValueError(f"Expected flattened input_dim {self.input_dim}, got {flat.shape[1]}")

        pre = flat @ self.w1.T + self.b1[None, :]
        act, d_act = _gelu_forward_and_grad(pre)
        scores = (act @ self.w2.T + self.b2[None, :]).reshape(b_size)
        # Analytical nabla_x r_psi(x): (B, hidden) * (1, hidden) -> (B, input_dim)
        grad_pre = d_act * self.w2  # (B, hidden)
        grad_x_flat = grad_pre @ self.w1
        return scores, grad_x_flat.reshape(x.shape), act, d_act

    def evaluate_step(
        self,
        real_batch: ArrayLike,
        fake_batch: ArrayLike,
        *,
        step: int = 0,
    ) -> NaturalnessStepResult:
        """Evaluate RaHinge D/G losses, lazy R1 penalty, and analytical parameter gradients."""
        r_arr = np.asarray(real_batch, dtype=np.float64)
        f_arr = np.asarray(fake_batch, dtype=np.float64)
        if r_arr.shape[0] < self.min_batch_size or f_arr.shape[0] < self.min_batch_size:
            raise ValueError(
                f"D_nat requires B >= {self.min_batch_size} for both real and fake batches, "
                f"got {r_arr.shape[0]} and {f_arr.shape[0]}."
            )

        r_scores, grad_r_in, r_act, r_dact = self.forward_with_input_grad(r_arr)
        f_scores, grad_f_in, f_act, f_dact = self.forward_with_input_grad(f_arr)

        loss_d, loss_g = relativistic_average_hinge_loss(r_scores, f_scores)
        dld_dr, dld_df, _, dlg_df = relativistic_average_hinge_grads(r_scores, f_scores)

        r1, r1_lazy = lazy_r1_penalty(
            grad_r_in, gamma=self.r1_gamma, step=step, interval=self.r1_interval
        )

        # Backprop RaHinge D loss to weights (w1, b1, w2, b2) and RaHinge G loss to fake inputs
        r_flat = r_arr.reshape(r_arr.shape[0], -1)
        f_flat = f_arr.reshape(f_arr.shape[0], -1)
        grad_w2 = (dld_dr[:, None] * r_act).sum(axis=0, keepdims=True) + (
            dld_df[:, None] * f_act
        ).sum(axis=0, keepdims=True)
        grad_b2 = np.array([float(np.sum(dld_dr) + np.sum(dld_df))], dtype=np.float64)
        grad_pre_r = (dld_dr[:, None] * r_dact) * self.w2
        grad_pre_f = (dld_df[:, None] * f_dact) * self.w2
        grad_w1 = grad_pre_r.T @ r_flat + grad_pre_f.T @ f_flat
        grad_b1 = np.sum(grad_pre_r, axis=0) + np.sum(grad_pre_f, axis=0)

        dlg_df_b = dlg_df.reshape((f_arr.shape[0],) + (1,) * (f_arr.ndim - 1))
        grad_fake_inputs = dlg_df_b * grad_f_in

        return NaturalnessStepResult(
            loss_d=loss_d,
            loss_g=loss_g,
            r1_penalty=r1,
            r1_lazy_penalty=r1_lazy,
            total_d_loss=loss_d + r1_lazy,
            real_scores=r_scores,
            fake_scores=f_scores,
            grad_real_inputs=grad_r_in,
            grad_w1=grad_w1,
            grad_w2=grad_w2,
            grad_b1=grad_b1,
            grad_b2=grad_b2,
            grad_fake_inputs=grad_fake_inputs,
        )


@dataclass(frozen=True)
class GARIPStepResult:
    """State snapshot returned after one GARIP-OAdam step."""

    params: NDArray[np.float64]
    ema_anchor: NDArray[np.float64]
    anchor_gap: NDArray[np.float64]
    lam_t: float
    step: int


class GARIPOAdam:
    """Stage-1B GARIP-OAdam Minimax Optimizer (Optimistic Adam + Halpern EMA Anchor, Formula 30).

    Update at step t >= 1:
      1. Adam moment estimates m_t, v_t -> bias-corrected step u_t = m_hat_t / (sqrt(v_hat_t) + eps)
      2. Optimistic Adam tentative point: p_t = theta_t - 2*lr*u_t + lr*u_{t-1}
      3. Halpern EMA anchor blend (Formula 30):
           lam_t = max(lam_min, lam_init / (1 + t / lam_decay))
           theta_{t+1} = (1 - lam_t) * p_t + lam_t * ema_t
           ema_{t+1}   = (1 - rho) * ema_t + rho * theta_{t+1}
         satisfying exact identity theta_{t+1} - ema_{t+1} = (1 - rho)(1 - lam_t)(p_t - ema_t).

    Note (Formula 30 scope):
      Empirical convergence is verified on two-player bilinear saddle games; the moving-anchor
      algebraic identity alone does not prove a global O(1/t) rate for arbitrary nonconvex
      three-player Adam variants.
    """

    def __init__(
        self,
        init_params: ArrayLike,
        *,
        lr: float = 0.03,
        beta1: float = 0.0,
        beta2: float = 0.999,
        eps: float = 1e-8,
        ema_rho: float = 0.05,
        lam_init: float = 0.05,
        lam_min: float = 0.005,
        lam_decay: float = 500.0,
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be finite and > 0, got {lr}")
        if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
            raise ValueError(f"beta1, beta2 must lie in [0, 1), got ({beta1}, {beta2})")
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be finite and > 0, got {eps}")
        if not (0.0 < ema_rho <= 1.0):
            raise ValueError(f"ema_rho must lie in (0, 1], got {ema_rho}")
        if not (0.0 <= lam_min <= lam_init <= 1.0):
            raise ValueError(
                f"Expected 0 <= lam_min <= lam_init <= 1, got ({lam_min}, {lam_init})"
            )
        if lam_decay <= 0.0 or not math.isfinite(lam_decay):
            raise ValueError(f"lam_decay must be finite and > 0, got {lam_decay}")

        self.params = np.asarray(init_params, dtype=np.float64).copy()
        self.ema_anchor = self.params.copy()
        self.m1 = np.zeros_like(self.params)
        self.v2 = np.zeros_like(self.params)
        self.u_prev = np.zeros_like(self.params)
        self.step_count = 0

        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.ema_rho = ema_rho
        self.lam_init = lam_init
        self.lam_min = lam_min
        self.lam_decay = lam_decay

    def anchor_lambda(self, step: int) -> float:
        """Evaluate Halpern EMA anchor schedule lam_t = max(lam_min, lam_init / (1 + t / lam_decay))."""
        return max(self.lam_min, self.lam_init / (1.0 + float(step) / self.lam_decay))

    def step(self, grad: ArrayLike) -> GARIPStepResult:
        """Apply one GARIP-OAdam update given descent gradient `grad`."""
        g = np.asarray(grad, dtype=np.float64)
        if g.shape != self.params.shape:
            raise ValueError(f"grad shape {g.shape} must match params shape {self.params.shape}")
        if not np.all(np.isfinite(g)):
            raise ValueError("grad must contain only finite entries.")

        self.step_count += 1
        t = self.step_count

        self.m1 = self.beta1 * self.m1 + (1.0 - self.beta1) * g
        self.v2 = self.beta2 * self.v2 + (1.0 - self.beta2) * (g * g)

        m_hat = self.m1 / (1.0 - self.beta1**t)
        v_hat = self.v2 / (1.0 - self.beta2**t)
        u_t = m_hat / (np.sqrt(v_hat) + self.eps)

        # Optimistic Adam tentative point (standard -lr*u_1 on step 1, then -2*lr*u_t + lr*u_{t-1})
        if t == 1:
            p_t = self.params - self.lr * u_t
        else:
            p_t = self.params - 2.0 * self.lr * u_t + self.lr * self.u_prev
        self.u_prev = u_t

        # Halpern EMA anchor blend (Formula 30)
        lam_t = self.anchor_lambda(t)
        z_next, m_next, gap_next = moving_anchor_blend(
            p_t, self.ema_anchor, lam_t=lam_t, rho=self.ema_rho
        )
        self.params = z_next
        self.ema_anchor = m_next
        return GARIPStepResult(
            params=self.params.copy(),
            ema_anchor=self.ema_anchor.copy(),
            anchor_gap=gap_next,
            lam_t=lam_t,
            step=t,
        )
