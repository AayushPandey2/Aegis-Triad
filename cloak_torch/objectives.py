"""Differentiable PyTorch Aegis-Triad v5.1 Objectives, Pre-LN OT, Dual-VAE EUA, CAGrad, D_nat, and A_phi.

Ports verified Phase 1 components from ``cloak.objectives`` into differentiable
``nn.Module`` / autograd-enabled PyTorch implementations:
- ``PreLNVisionEncoder`` (exact patch/MLP/Pre-LN/Post-LN layout matching NumPy parity)
- ``SingleTargetSinkhornOTLoss`` (Envelope-Theorem autograd via ``SinkhornOTFunction``,
  3-view global-local 2x crop weighting, anti-source repulsion)
- ``bounded_fp32_logvar_entropy_loss`` & ``DualVAEVoidEUALoss`` (strictly fp32
  autocast-disabled stability across extreme +/-1e30 inputs + masked AdaIN)
- ``prioritized_dual_layer_cagrad`` (100% Layer 2 preservation under negative cosine conflict)
- ``NaturalnessDiscriminator`` (3-branch D_nat with B >= 4 RaHinge + Lazy R1)
- ``AdversarialProxyHead`` (3-head A_phi purifier proxy: SSIM + DISTS + clean idempotence)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from cloak_torch.metrics import dists_from_features, ssim
from cloak_torch.neural_ops import adain, bounded_tanh_lipschitz_bounds
from cloak_torch.optimization import (
    CAGradResult,
    cagrad_direction,
    lazy_r1_penalty,
    relativistic_average_hinge_loss,
    sinkhorn_ot,
)


def _layernorm_rows(x: Tensor, eps: float = 1e-5) -> Tensor:
    mean = torch.mean(x, dim=-1, keepdim=True)
    xc = x - mean
    var = torch.mean(xc * xc, dim=-1, keepdim=True)
    return xc / torch.sqrt(var + eps)


def _l2_normalize_rows(x: Tensor, eps: float = 1e-12) -> Tensor:
    norms = torch.clamp(torch.linalg.vector_norm(x, dim=-1, keepdim=True), min=eps)
    return x / norms


class PreLNVisionEncoder(nn.Module):
    """Differentiable Pre-LN Vision Patch Encoder (Gate 4 & Gate 10).

    Exact parameter parity with ``cloak.objectives.PreLNVisionEncoder``:
      x_p = PatchEmbed(img)
      h_pre_ln = x_p + W2 @ GELU(W1 @ LN(x_p))
      h_post_ln = LN(final_ln_scale * h_pre_ln)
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
        super().__init__()
        if patch_size < 1 or embed_dim < 2 or mlp_dim < 2:
            raise ValueError("patch_size >= 1, embed_dim >= 2, mlp_dim >= 2 required.")
        if not math.isfinite(final_ln_scale) or final_ln_scale <= 0.0:
            raise ValueError("final_ln_scale must be finite and positive.")

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.mlp_dim = mlp_dim
        self.final_ln_scale = float(final_ln_scale)

        rng = np.random.default_rng(seed)
        patch_dim = patch_size * patch_size * 3
        self.w_patch = nn.Parameter(
            torch.as_tensor(rng.standard_normal((embed_dim, patch_dim)) * (1.5 / math.sqrt(patch_dim)), dtype=torch.float32)
        )
        self.b_patch = nn.Parameter(
            torch.as_tensor(rng.standard_normal(embed_dim) * 0.05, dtype=torch.float32)
        )
        self.w1 = nn.Parameter(
            torch.as_tensor(rng.standard_normal((mlp_dim, embed_dim)) / math.sqrt(embed_dim), dtype=torch.float32)
        )
        self.b1 = nn.Parameter(torch.zeros(mlp_dim, dtype=torch.float32))
        self.w2 = nn.Parameter(
            torch.as_tensor(rng.standard_normal((embed_dim, mlp_dim)) / math.sqrt(mlp_dim), dtype=torch.float32)
        )
        self.b2 = nn.Parameter(torch.zeros(embed_dim, dtype=torch.float32))

    def _to_bhwc(self, image: Any) -> tuple[Tensor, bool]:
        t = image if isinstance(image, Tensor) else torch.as_tensor(image, dtype=self.w_patch.dtype, device=self.w_patch.device)
        if not t.is_floating_point():
            t = t.to(dtype=self.w_patch.dtype)
        if t.ndim == 4 and t.shape[1] == 3:
            return t.permute(0, 2, 3, 1), False
        if t.ndim == 4 and t.shape[-1] == 3:
            return t, False
        if t.ndim == 3 and t.shape[0] == 3 and t.shape[2] != 3:
            return t.permute(1, 2, 0).unsqueeze(0), True
        if t.ndim == 3 and t.shape[-1] == 3:
            return t.unsqueeze(0), True
        raise ValueError(f"Expected image shape (B,3,H,W), (3,H,W), or (H,W,3), got {tuple(t.shape)}")

    def _extract_patches(self, img_bhwc: Tensor) -> Tensor:
        bs, h, w, c = img_bhwc.shape
        ps = self.patch_size
        gh = h // ps
        gw = w // ps
        if gh < 1 or gw < 1:
            raise ValueError(f"Image size {(h, w)} smaller than patch_size={ps}.")
        crop = img_bhwc[:, : gh * ps, : gw * ps, :]
        # Match NumPy ordering: (B, gh, ps, gw, ps, c) -> (B, gh*gw, ps*ps*c)
        return (
            crop.reshape(bs, gh, ps, gw, ps, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(bs, gh * gw, ps * ps * c)
        )

    def forward_tokens(
        self, image: Any, *, final_ln_scale: float | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return (z_pre_ln, z_post_ln), each L2-normalized of shape (B, N_patches, D) or (N_patches, D)."""
        img_bhwc, squeeze = self._to_bhwc(image)
        img_norm = 2.0 * img_bhwc - 1.0
        patches = self._extract_patches(img_norm)

        dt = patches.dtype
        dev = patches.device
        x_p = torch.matmul(patches, self.w_patch.to(dtype=dt, device=dev).T) + self.b_patch.to(dtype=dt, device=dev)
        ln1 = _layernorm_rows(x_p)
        u1 = torch.matmul(ln1, self.w1.to(dtype=dt, device=dev).T) + self.b1.to(dtype=dt, device=dev)
        a1 = F.gelu(u1, approximate="tanh")
        mlp_out = torch.matmul(a1, self.w2.to(dtype=dt, device=dev).T) + self.b2.to(dtype=dt, device=dev)

        h_pre = x_p + mlp_out
        z_pre = _l2_normalize_rows(h_pre)

        scale = self.final_ln_scale if final_ln_scale is None else float(final_ln_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"final_ln_scale must be finite and positive, got {scale}")
        h_post = _layernorm_rows(scale * h_pre)
        z_post = _l2_normalize_rows(h_post)

        if squeeze:
            return z_pre[0], z_post[0]
        return z_pre, z_post

    def encode_pre_ln(self, image: Any) -> Tensor:
        z_pre, _ = self.forward_tokens(image)
        return z_pre

    def encode_post_ln(self, image: Any, *, final_ln_scale: float | None = None) -> Tensor:
        _, z_post = self.forward_tokens(image, final_ln_scale=final_ln_scale)
        return z_post

    def forward(self, image: Any) -> Tensor:
        return self.encode_pre_ln(image)


@dataclass(frozen=True)
class SinkhornOTLossResult:
    """Output bundle from Single-Target Pre-LN Sinkhorn OT Loss."""

    total_loss: Tensor
    ot_value: Tensor
    ot_raw_cost: float
    rigid_cost: float
    repulsion_loss: Tensor
    plan: Tensor


class SingleTargetSinkhornOTLoss(nn.Module):
    """Differentiable Single-Target Pre-LN Sinkhorn OT Loss with Envelope-Theorem Gradients."""

    def __init__(
        self,
        *,
        eps: float = 0.05,
        repulsion_weight: float = 0.25,
        local_crop_weight: float = 2.0,
        sinkhorn_max_iter: int = 4000,
        sinkhorn_tol: float = 1e-12,
    ) -> None:
        super().__init__()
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

    def _compute_single(
        self, za_raw: Tensor, zt_raw: Tensor, zc_raw: Tensor | None
    ) -> SinkhornOTLossResult:
        n, _ = za_raw.shape
        m, _ = zt_raw.shape
        za = _l2_normalize_rows(za_raw)
        zt = _l2_normalize_rows(zt_raw)

        sim = torch.matmul(za, zt.transpose(-2, -1))
        cost = 1.0 - sim
        a = torch.full((n,), 1.0 / n, dtype=cost.dtype, device=cost.device)
        b = torch.full((m,), 1.0 / m, dtype=cost.dtype, device=cost.device)

        ot_res = sinkhorn_ot(
            cost, a, b, self.eps, max_iter=self.sinkhorn_max_iter, tol=self.sinkhorn_tol
        )
        diag_len = min(n, m)
        rigid_cost = float(torch.mean(torch.diag(cost[:diag_len, :diag_len]).detach()).item())

        if zc_raw is not None and self.repulsion_weight > 0.0:
            if zc_raw.shape != za_raw.shape:
                raise ValueError(f"z_clean shape {tuple(zc_raw.shape)} must match z_adv {tuple(za_raw.shape)}")
            zc = _l2_normalize_rows(zc_raw)
            rep_loss = torch.mean(torch.sum(za * zc, dim=-1))
        else:
            rep_loss = torch.zeros((), dtype=cost.dtype, device=cost.device)

        total = ot_res.value + self.repulsion_weight * rep_loss
        return SinkhornOTLossResult(
            total_loss=total,
            ot_value=ot_res.value,
            ot_raw_cost=ot_res.raw_cost,
            rigid_cost=rigid_cost,
            repulsion_loss=rep_loss,
            plan=ot_res.plan,
        )

    def compute_from_tokens(
        self,
        z_adv: Any,
        z_target: Any,
        z_clean: Any | None = None,
    ) -> SinkhornOTLossResult:
        """Compute single-view or batched Sinkhorn OT + anti-source repulsion loss."""
        za_t = z_adv if isinstance(z_adv, Tensor) else torch.as_tensor(z_adv, dtype=torch.float64)
        zt_t = (
            z_target.to(dtype=za_t.dtype, device=za_t.device)
            if isinstance(z_target, Tensor)
            else torch.as_tensor(z_target, dtype=za_t.dtype, device=za_t.device)
        )
        zc_t = (
            None
            if z_clean is None
            else (
                z_clean.to(dtype=za_t.dtype, device=za_t.device)
                if isinstance(z_clean, Tensor)
                else torch.as_tensor(z_clean, dtype=za_t.dtype, device=za_t.device)
            )
        )

        if za_t.ndim == 2 and zt_t.ndim == 2:
            if za_t.shape[1] != zt_t.shape[1]:
                raise ValueError(f"Token dim mismatch: {tuple(za_t.shape)} vs {tuple(zt_t.shape)}")
            return self._compute_single(za_t, zt_t, zc_t)

        if za_t.ndim == 3:
            bs = za_t.shape[0]
            if zt_t.ndim == 2:
                zt_b = zt_t.unsqueeze(0).expand(bs, -1, -1)
            elif zt_t.ndim == 3 and zt_t.shape[0] == bs:
                zt_b = zt_t
            else:
                raise ValueError(f"z_target shape {tuple(zt_t.shape)} incompatible with {tuple(za_t.shape)}")

            items = [
                self._compute_single(
                    za_t[i],
                    zt_b[i],
                    None if zc_t is None else (zc_t[i] if zc_t.ndim == 3 else zc_t),
                )
                for i in range(bs)
            ]
            return SinkhornOTLossResult(
                total_loss=torch.stack([r.total_loss for r in items]).mean(),
                ot_value=torch.stack([r.ot_value for r in items]).mean(),
                ot_raw_cost=sum(r.ot_raw_cost for r in items) / bs,
                rigid_cost=sum(r.rigid_cost for r in items) / bs,
                repulsion_loss=torch.stack([r.repulsion_loss for r in items]).mean(),
                plan=torch.stack([r.plan for r in items], dim=0),
            )

        raise ValueError(f"Expected 2D or 3D token tensors, got {tuple(za_t.shape)} and {tuple(zt_t.shape)}")

    def compute_three_views(
        self,
        encoder: nn.Module,
        views_adv: tuple[Any, Any, Any],
        target_image: Any,
        views_clean: tuple[Any, Any, Any] | None = None,
    ) -> tuple[Tensor, tuple[SinkhornOTLossResult, ...]]:
        """Compute 3-View Global-Local Pre-LN Sinkhorn OT loss (Global 1x, Local A 2x, Local B 2x)."""
        with torch.no_grad():
            z_target = encoder.encode_pre_ln(target_image) if hasattr(encoder, "encode_pre_ln") else encoder(target_image)
        weights = (1.0, self.local_crop_weight, self.local_crop_weight)
        w_sum = sum(weights)

        results: list[SinkhornOTLossResult] = []
        weighted_loss = torch.zeros((), dtype=z_target.dtype, device=z_target.device)
        for idx, view_adv in enumerate(views_adv):
            z_adv = encoder.encode_pre_ln(view_adv) if hasattr(encoder, "encode_pre_ln") else encoder(view_adv)
            if views_clean is not None:
                with torch.no_grad():
                    z_cln = (
                        encoder.encode_pre_ln(views_clean[idx])
                        if hasattr(encoder, "encode_pre_ln")
                        else encoder(views_clean[idx])
                    )
            else:
                z_cln = None
            res = self.compute_from_tokens(z_adv, z_target, z_clean=z_cln)
            results.append(res)
            weighted_loss = weighted_loss + (weights[idx] / w_sum) * res.total_loss
        return weighted_loss, tuple(results)

    def forward(
        self,
        z_adv: Any,
        z_target: Any,
        z_clean: Any | None = None,
    ) -> SinkhornOTLossResult:
        return self.compute_from_tokens(z_adv, z_target, z_clean=z_clean)


def bounded_fp32_logvar_entropy_loss(
    logvar: Any,
    logvar_clean: Any,
    mask: Any | None = None,
    *,
    scale: float = 4.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute strictly fp32 bounded entropy maximization loss -mean(m * tanh((lv - lv_clean)/s)).

    Always disables AMP autocast so intermediate divisions and tanh run in pure
    ``torch.float32`` without overflow or NaN even for inputs up to +/-1e30.
    """
    if scale <= 0.0 or not math.isfinite(scale):
        raise ValueError(f"scale must be finite and positive, got {scale}")

    lv_in = logvar if isinstance(logvar, Tensor) else torch.as_tensor(logvar, dtype=torch.float32)
    lvc_in = (
        logvar_clean
        if isinstance(logvar_clean, Tensor)
        else torch.as_tensor(logvar_clean, dtype=torch.float32, device=lv_in.device)
    )
    if lv_in.shape != lvc_in.shape or lv_in.numel() == 0:
        raise ValueError(
            f"logvar {tuple(lv_in.shape)} and logvar_clean {tuple(lvc_in.shape)} must match and be non-empty."
        )
    if not (bool(torch.all(torch.isfinite(lv_in)).item()) and bool(torch.all(torch.isfinite(lvc_in)).item())):
        raise ValueError("logvar and logvar_clean must be finite.")

    dev = lv_in.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        lv = lv_in.to(dtype=torch.float32)
        lv_c = lvc_in.to(dtype=torch.float32, device=dev)
        s32 = float(scale)

        arg = (lv / s32) - (lv_c / s32)
        arg_safe = torch.clamp(arg, min=-80.0, max=80.0)
        b = torch.tanh(arg_safe)
        one_minus_b2 = torch.clamp(1.0 - b * b, min=0.0)

        grad_elem = -(one_minus_b2 / s32)
        hess_elem = (2.0 * b * one_minus_b2) / (s32 * s32)

        if mask is None:
            loss = -torch.mean(b)
            return loss.to(dtype=torch.float32), grad_elem, hess_elem

        m = (
            mask.to(dtype=torch.float32, device=dev)
            if isinstance(mask, Tensor)
            else torch.as_tensor(mask, dtype=torch.float32, device=dev)
        )
        if m.shape == lv.shape:
            m_b = m
        elif m.ndim == lv.ndim - 1 and m.shape == lv.shape[1:]:
            m_b = m.unsqueeze(0)
        elif m.ndim == 4 and lv.ndim == 4 and m.shape[0] == lv.shape[0] and m.shape[1] == 1 and m.shape[2:] == lv.shape[2:]:
            m_b = m
        elif m.ndim == 2 and lv.ndim == 4 and m.shape == lv.shape[2:]:
            m_b = m.unsqueeze(0).unsqueeze(0)
        else:
            raise ValueError(f"mask shape {tuple(m.shape)} incompatible with logvar shape {tuple(lv.shape)}")

        if bool(torch.any(m_b < 0.0).item()) or not bool(torch.all(torch.isfinite(m_b)).item()):
            raise ValueError("mask must be finite and non-negative.")

        m_bc = torch.broadcast_to(m_b, lv.shape)
        w_sum = torch.sum(m_bc)
        if float(w_sum.detach().item()) <= 0.0:
            raise ValueError("mask must have strictly positive total weight.")

        loss = -torch.sum(m_bc * b) / w_sum
        m_peak = float(torch.max(m_b.detach()).item())
        m_unit = (m_b / m_peak) if m_peak > 0.0 else m_b
        return loss.to(dtype=torch.float32), m_unit * grad_elem, m_unit * hess_elem


@dataclass(frozen=True)
class DualVAEVoidEUAResult:
    """Output bundle from fp32-stable Dual-VAE VOID EUA Loss (Gate 5)."""

    total_loss: Tensor
    adain_loss_4ch: Tensor
    adain_loss_16ch: Tensor
    entropy_loss_4ch: Tensor
    entropy_loss_16ch: Tensor
    max_abs_grad_logvar: float
    max_abs_hess_logvar: float


class LightweightVAEEncoder(nn.Module):
    """Lightweight differentiable VAE encoder producing fp32 (mu, logvar) for 4-ch or 16-ch latents."""

    def __init__(self, latent_channels: int = 4, downsample: int = 8, *, seed: int = 7) -> None:
        super().__init__()
        if latent_channels <= 0:
            raise ValueError(f"latent_channels must be positive, got {latent_channels}")
        if downsample < 1:
            raise ValueError(f"downsample must be >= 1, got {downsample}")
        self.latent_channels = latent_channels
        self.downsample = downsample
        rng = np.random.default_rng(seed)
        in_dim = downsample * downsample * 3
        self.w_mu = nn.Parameter(
            torch.as_tensor(rng.standard_normal((latent_channels, in_dim)) / math.sqrt(in_dim), dtype=torch.float32),
            requires_grad=False,
        )
        self.w_lv = nn.Parameter(
            torch.as_tensor(rng.standard_normal((latent_channels, in_dim)) * (0.5 / math.sqrt(in_dim)), dtype=torch.float32),
            requires_grad=False,
        )

    def encode(self, image: Any) -> tuple[Tensor, Tensor]:
        """Encode (B, 3, H, W) or (H, W, 3) image into fp32 (mu, logvar)."""
        t = image if isinstance(image, Tensor) else torch.as_tensor(image, dtype=torch.float32, device=self.w_mu.device)
        if t.ndim == 4 and t.shape[1] == 3:
            img_bhwc = t.permute(0, 2, 3, 1)
            squeeze = False
        elif t.ndim == 3 and t.shape[0] == 3 and t.shape[2] != 3:
            img_bhwc = t.permute(1, 2, 0).unsqueeze(0)
            squeeze = True
        elif t.ndim == 3 and t.shape[-1] == 3:
            img_bhwc = t.unsqueeze(0)
            squeeze = True
        else:
            raise ValueError(f"Expected image shape (B,3,H,W), (3,H,W), or (H,W,3), got {tuple(t.shape)}")

        bs, h, w, _ = img_bhwc.shape
        d = self.downsample
        gh, gw = h // d, w // d
        if gh < 1 or gw < 1:
            raise ValueError(f"Image {(h, w)} smaller than VAE downsample factor {d}.")

        with torch.amp.autocast(device_type=img_bhwc.device.type, enabled=False):
            crop = img_bhwc[:, : gh * d, : gw * d, :].to(dtype=torch.float32)
            patches = (
                crop.reshape(bs, gh, d, gw, d, 3)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bs, gh * gw, d * d * 3)
            )
            mu = torch.matmul(patches, self.w_mu.to(device=crop.device).T).transpose(1, 2).reshape(
                bs, self.latent_channels, gh, gw
            )
            lv = torch.matmul(patches, self.w_lv.to(device=crop.device).T).transpose(1, 2).reshape(
                bs, self.latent_channels, gh, gw
            )
            if squeeze:
                return mu[0], lv[0]
            return mu, lv

    def forward(self, image: Any) -> tuple[Tensor, Tensor]:
        return self.encode(image)


class DualVAEVoidEUALoss(nn.Module):
    """Differentiable Dual-VAE (4-ch + 16-ch) VOID EUA Loss in strict float32."""

    def __init__(
        self,
        *,
        adain_weight: float = 1.0,
        entropy_weight: float = 1.0,
        tanh_scale: float = 4.0,
        adain_eps: float = 1e-6,
    ) -> None:
        super().__init__()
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
        mu_adv: Any,
        logvar_adv: Any,
        mu_tsem: Any,
        logvar_clean: Any,
        mask: Any | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu_a = mu_adv if isinstance(mu_adv, Tensor) else torch.as_tensor(mu_adv, dtype=torch.float32)
        mu_t = (
            mu_tsem.to(device=mu_a.device)
            if isinstance(mu_tsem, Tensor)
            else torch.as_tensor(mu_tsem, dtype=torch.float32, device=mu_a.device)
        )
        if mu_a.shape != mu_t.shape or mu_a.ndim not in (3, 4):
            raise ValueError(
                f"Expected matching 3D (C,H,W) or 4D (B,C,H,W) latents, got {tuple(mu_a.shape)} vs {tuple(mu_t.shape)}"
            )

        dev = mu_a.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            mu_a32 = mu_a.to(dtype=torch.float32)
            mu_t32 = mu_t.to(dtype=torch.float32)
            hw = mu_a32.shape[-2:]

            m_spatial: Tensor | None = None
            if mask is not None:
                m_t = (
                    mask.to(dtype=torch.float32, device=dev)
                    if isinstance(mask, Tensor)
                    else torch.as_tensor(mask, dtype=torch.float32, device=dev)
                )
                if m_t.ndim == 4 and m_t.shape[1] == 1 and m_t.shape[2:] == hw:
                    m_spatial = m_t[0, 0] if mu_a32.ndim == 3 else m_t[:, 0]
                elif m_t.ndim == 3 and m_t.shape[1:] == hw:
                    m_spatial = m_t[0] if mu_a32.ndim == 3 else m_t
                elif m_t.ndim == 2 and m_t.shape == hw:
                    m_spatial = m_t
                else:
                    raise ValueError(f"mask shape {tuple(m_t.shape)} incompatible with latent spatial {hw}")
                if not bool(torch.all(torch.isfinite(m_spatial)).item()) or bool(torch.any(m_spatial < 0.0).item()):
                    raise ValueError("mask must be finite and non-negative.")

            if m_spatial is None:
                mu_target_adain = adain(mu_a32, mu_t32, eps=self.adain_eps, weights=None, spatial_axes=(-2, -1))
                adain_loss = torch.mean((mu_a32 - mu_target_adain) ** 2)
            elif m_spatial.ndim == 2:
                m_sum = torch.sum(m_spatial)
                if float(m_sum.detach().item()) <= 0.0:
                    raise ValueError("mask must have strictly positive sum.")
                mu_target_adain = adain(
                    mu_a32, mu_t32, eps=self.adain_eps, weights=m_spatial, spatial_axes=(-2, -1)
                )
                diff_sq = (mu_a32 - mu_target_adain) ** 2
                m_norm = m_spatial / m_sum
                adain_loss = torch.mean(torch.sum(diff_sq * m_norm, dim=(-2, -1)))
            else:
                # Per-sample 2D spatial masks (B, H, W)
                losses_b: list[Tensor] = []
                for b in range(mu_a32.shape[0]):
                    mb = m_spatial[b]
                    mb_sum = torch.sum(mb)
                    if float(mb_sum.detach().item()) <= 0.0:
                        raise ValueError("Each batch mask must have strictly positive sum.")
                    mt_b = adain(mu_a32[b], mu_t32[b], eps=self.adain_eps, weights=mb, spatial_axes=(-2, -1))
                    losses_b.append(torch.mean(torch.sum(((mu_a32[b] - mt_b) ** 2) * (mb / mb_sum), dim=(-2, -1))))
                adain_loss = torch.stack(losses_b).mean()

            ent_loss, grad_lv, hess_lv = bounded_fp32_logvar_entropy_loss(
                logvar_adv, logvar_clean, mask=mask, scale=self.tanh_scale
            )
            return adain_loss.to(dtype=torch.float32), ent_loss, grad_lv, hess_lv

    def compute(
        self,
        latents_4ch: tuple[Any, Any, Any, Any],
        latents_16ch: tuple[Any, Any, Any, Any],
        *,
        mask_4ch: Any | None = None,
        mask_16ch: Any | None = None,
    ) -> DualVAEVoidEUAResult:
        a4, e4, g4, h4 = self._single_vae_loss(*latents_4ch, mask=mask_4ch)
        a16, e16, g16, h16 = self._single_vae_loss(*latents_16ch, mask=mask_16ch)
        total = (0.5 * self.adain_weight * (a4 + a16) + 0.5 * self.entropy_weight * (e4 + e16)).to(
            dtype=torch.float32
        )
        max_g = float(max(torch.max(torch.abs(g4.detach())).item(), torch.max(torch.abs(g16.detach())).item()))
        max_h = float(max(torch.max(torch.abs(h4.detach())).item(), torch.max(torch.abs(h16.detach())).item()))
        return DualVAEVoidEUAResult(
            total_loss=total,
            adain_loss_4ch=a4,
            adain_loss_16ch=a16,
            entropy_loss_4ch=e4,
            entropy_loss_16ch=e16,
            max_abs_grad_logvar=max_g,
            max_abs_hess_logvar=max_h,
        )

    def forward(
        self,
        latents_4ch: tuple[Any, Any, Any, Any],
        latents_16ch: tuple[Any, Any, Any, Any],
        *,
        mask_4ch: Any | None = None,
        mask_16ch: Any | None = None,
    ) -> DualVAEVoidEUAResult:
        return self.compute(latents_4ch, latents_16ch, mask_4ch=mask_4ch, mask_16ch=mask_16ch)


@dataclass(frozen=True)
class PrioritizedCAGradResult:
    """Output bundle from Prioritized Dual-Layer CAGrad Projection (Gate 10)."""

    g_atk: Tensor
    g_l1_merged: Tensor
    g_l1_projected: Tensor
    cagrad_l1: CAGradResult
    cosine_l1_l2_before: float
    inner_atk_l2: float
    required_l2_floor: float
    projected: bool


def prioritized_dual_layer_cagrad(
    l1_grads: Any,
    g_l2: Any,
    *,
    c: float = 0.5,
    w_l1: float = 1.0,
    w_l2: float = 1.0,
) -> PrioritizedCAGradResult:
    """Merge Layer 1 gradients via CAGrad and project onto Layer 2 half-space."""
    if not math.isfinite(w_l1) or w_l1 < 0.0:
        raise ValueError(f"w_l1 must be finite and >= 0, got {w_l1}")
    if not math.isfinite(w_l2) or w_l2 <= 0.0:
        raise ValueError(f"w_l2 must be finite and > 0, got {w_l2}")

    if isinstance(l1_grads, (list, tuple)):
        l1_t = torch.stack([g if isinstance(g, Tensor) else torch.as_tensor(g, dtype=torch.float64) for g in l1_grads], dim=0)
    else:
        l1_t = l1_grads if isinstance(l1_grads, Tensor) else torch.as_tensor(l1_grads, dtype=torch.float64)

    cag_res = cagrad_direction(l1_t, c=c)
    g1 = cag_res.direction
    g2 = (
        g_l2.to(dtype=g1.dtype, device=g1.device).reshape(-1)
        if isinstance(g_l2, Tensor)
        else torch.as_tensor(g_l2, dtype=g1.dtype, device=g1.device).reshape(-1)
    )
    if g2.shape != g1.shape:
        raise ValueError(f"g_l2 shape {tuple(g2.shape)} must match L1 gradient dim {tuple(g1.shape)}")
    if not bool(torch.all(torch.isfinite(g2)).item()):
        raise ValueError("g_l2 must contain only finite entries.")

    g2_sq = float(torch.dot(g2, g2).item())
    g1_norm = float(torch.linalg.vector_norm(g1).item())
    g2_norm = math.sqrt(g2_sq)
    cos_before = float(torch.dot(g1, g2).item() / (g1_norm * g2_norm)) if (g1_norm > 0.0 and g2_norm > 0.0) else 0.0

    projected = False
    if g2_sq > 0.0:
        dot12 = torch.dot(g1, g2)
        if float(dot12.item()) < 0.0:
            g1_proj = g1 - (dot12 / g2_sq) * g2
            projected = True
        else:
            g1_proj = g1.clone()
    else:
        g1_proj = g1.clone()

    g_atk = w_l1 * g1_proj + w_l2 * g2
    inner = float(torch.dot(g_atk, g2).item())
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
class NaturalnessOutput:
    """Output bundle from 3-branch B >= 4 D_nat (RaHinge + Lazy R1)."""

    loss_d: Tensor
    loss_g: Tensor
    r1_penalty: Tensor
    r1_lazy_penalty: Tensor
    total_d_loss: Tensor
    real_scores: Tensor
    fake_scores: Tensor


class NaturalnessDiscriminator(nn.Module):
    """3-Branch B >= 4 Naturalness Discriminator D_nat (Spatial + Spectral FFT + Patch) with RaHinge + Lazy R1."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        *,
        input_dim: int | None = None,
        hidden_dim: int = 32,
        min_batch_size: int = 4,
        r1_gamma: float = 10.0,
        r1_interval: int = 16,
    ) -> None:
        super().__init__()
        if min_batch_size < 4:
            raise ValueError(f"Aegis-Triad v5.1 requires min_batch_size >= 4, got {min_batch_size}")
        self.min_batch_size = min_batch_size
        self.r1_gamma = float(r1_gamma)
        self.r1_interval = int(r1_interval)
        self.input_dim = input_dim

        # Branch 1: Spatial multi-scale conv branch
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(base_channels * 2, 1),
        )
        # Branch 2: Spectral log-FFT magnitude branch
        self.spectral_branch = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(base_channels, 1),
        )
        # Branch 3: PatchGAN local texture branch
        self.patch_branch = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(base_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1),
        )
        # Optional vector branch for flat feature-space inputs
        if input_dim is not None:
            self.vec_head = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.vec_head = None

    def score(self, x: Tensor) -> Tensor:
        """Compute scalar naturalness score r_psi(x) of shape (B,)."""
        if x.ndim == 2:
            if self.vec_head is None:
                raise ValueError("2D vector input passed to image NaturalnessDiscriminator without input_dim.")
            return self.vec_head(x).squeeze(-1)
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected image tensor (B, 3, H, W) or 2D vector (B, D), got {tuple(x.shape)}")
        s_spatial = self.spatial_branch(x).squeeze(-1)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spec_mag = torch.log1p(torch.abs(torch.fft.fft2(x.float(), dim=(-2, -1)))).to(dtype=x.dtype)
        s_spec = self.spectral_branch(spec_mag).squeeze(-1)
        s_patch = torch.mean(self.patch_branch(x), dim=(1, 2, 3))
        return (s_spatial + s_spec + s_patch) / 3.0

    def forward(
        self,
        real_batch: Any,
        fake_batch: Any,
        *,
        step: int = 0,
    ) -> NaturalnessOutput:
        real = real_batch if isinstance(real_batch, Tensor) else torch.as_tensor(real_batch, dtype=torch.float32)
        fake = fake_batch if isinstance(fake_batch, Tensor) else torch.as_tensor(fake_batch, dtype=torch.float32)
        if real.ndim < 2 or fake.ndim < 2 or real.shape[0] < self.min_batch_size or fake.shape[0] < self.min_batch_size:
            raise ValueError(
                f"D_nat requires batch size B >= {self.min_batch_size}, got {real.shape[0]} and {fake.shape[0]}."
            )

        need_r1 = (step % self.r1_interval) == 0
        real_in = real if real.requires_grad else real.detach().requires_grad_(need_r1)

        r_scores = self.score(real_in)
        f_scores = self.score(fake)
        loss_d, loss_g = relativistic_average_hinge_loss(r_scores, f_scores)

        if need_r1:
            (grad_real,) = torch.autograd.grad(r_scores.sum(), real_in, create_graph=self.training)
            r1, r1_lazy = lazy_r1_penalty(
                grad_real, gamma=self.r1_gamma, step=step, interval=self.r1_interval
            )
        else:
            r1 = torch.zeros((), dtype=r_scores.dtype, device=r_scores.device)
            r1_lazy = torch.zeros((), dtype=r_scores.dtype, device=r_scores.device)

        total_d = loss_d + r1_lazy
        return NaturalnessOutput(
            loss_d=loss_d,
            loss_g=loss_g,
            r1_penalty=r1,
            r1_lazy_penalty=r1_lazy,
            total_d_loss=total_d,
            real_scores=r_scores,
            fake_scores=f_scores,
        )


@dataclass(frozen=True)
class AdversarialProxyOutput:
    """Output bundle from 3-head Adversarial Purifier Proxy A_phi (SSIM + DISTS + Idempotence)."""

    purified: Tensor
    loss: Tensor
    ssim_loss: Tensor
    dists_loss: Tensor
    idempotence_loss: Tensor


class AdversarialProxyHead(nn.Module):
    """3-Head Adversarial Purifier Proxy A_phi (SSIM + DISTS + Clean Idempotence)."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 24,
        *,
        ssim_weight: float = 1.0,
        dists_weight: float = 0.5,
        idempotence_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.ssim_weight = ssim_weight
        self.dists_weight = dists_weight
        self.idempotence_weight = idempotence_weight

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(approximate="tanh"),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(approximate="tanh"),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1),
        )
        self.feat_head1 = nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1)
        self.feat_head2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)

    def purify(self, x: Tensor) -> Tensor:
        return torch.clamp(x + 0.1 * torch.tanh(self.net(x)), 0.0, 1.0)

    def _feature_pyramid(self, x: Tensor) -> tuple[Tensor, Tensor]:
        f1 = F.gelu(self.feat_head1(x), approximate="tanh")
        f2 = F.gelu(self.feat_head2(f1), approximate="tanh")
        return f1, f2

    def forward(
        self,
        fake_batch: Any,
        clean_batch: Any | None = None,
    ) -> AdversarialProxyOutput:
        fake = fake_batch if isinstance(fake_batch, Tensor) else torch.as_tensor(fake_batch, dtype=torch.float32)
        if fake.ndim != 4 or fake.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W) input to AdversarialProxyHead, got {tuple(fake.shape)}")
        clean = (
            clean_batch.to(dtype=fake.dtype, device=fake.device)
            if isinstance(clean_batch, Tensor)
            else (
                torch.as_tensor(clean_batch, dtype=fake.dtype, device=fake.device)
                if clean_batch is not None
                else fake.detach()
            )
        )

        purified = self.purify(fake)
        purified_clean = self.purify(clean)

        h, w = fake.shape[-2:]
        win_s = max(3, min(11, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1))
        with torch.amp.autocast(device_type=fake.device.type, enabled=False):
            p32 = purified.float()
            c32 = clean.float()
            ssim_val = ssim(p32, c32, data_range=1.0, win_size=win_s, padding="reflect")
            ssim_loss = 1.0 - ssim_val

            pf1, pf2 = self._feature_pyramid(p32)
            cf1, cf2 = self._feature_pyramid(c32)
            alpha_w = [
                torch.full((pf1.shape[1],), 0.25 / float(pf1.shape[1]), dtype=torch.float32, device=p32.device),
                torch.full((pf2.shape[1],), 0.25 / float(pf2.shape[1]), dtype=torch.float32, device=p32.device),
            ]
            beta_w = [
                torch.full((pf1.shape[1],), 0.25 / float(pf1.shape[1]), dtype=torch.float32, device=p32.device),
                torch.full((pf2.shape[1],), 0.25 / float(pf2.shape[1]), dtype=torch.float32, device=p32.device),
            ]
            dists_loss = dists_from_features(
                [cf1, cf2],
                [pf1, pf2],
                alpha_w,
                beta_w,
            )
            idemp_loss = F.mse_loss(purified_clean.float(), c32)
            total = (
                self.ssim_weight * ssim_loss
                + self.dists_weight * dists_loss
                + self.idempotence_weight * idemp_loss
            )

        return AdversarialProxyOutput(
            purified=purified,
            loss=total,
            ssim_loss=ssim_loss,
            dists_loss=dists_loss,
            idempotence_loss=idemp_loss,
        )
