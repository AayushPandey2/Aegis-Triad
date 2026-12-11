"""Differentiable PyTorch Dual-Subspace WaveTFNO Generator (Aegis-Triad v5.1).

Architecture:
  X_0 (B, 7, H, W)
    -> 2-Level Haar DWT (Formula 20): (B, 112, H/4, W/4)
    -> 1x1 Lift: (B, C, H/4, W/4), default C = 96
    -> 4x Tucker TFNO-2D Blocks (Formula 21: C=96, k_max=32, r=16)
       + Dual-Target FiLM (Formula 31: e_Tsem -> channels 0..C/2-1, e_Pu -> C/2..C-1)
       + Optional gradient checkpointing for 12-16 GB VRAM budgets
    -> Dual Stiefel Key Rotation Q_u^(1) (+) Q_u^(2) in O(C/2) x O(C/2)
       via HKDF-SHA256 domain separation (Formulas 08, 40) with 100.0% spatial locality
    -> Layer 1 Heads (channels 0..C/2-1 rotated by Q_u^(1)):
         u_spec_rg (B, H, W), u_spec_by (B, H, W) via 2-level Haar IDWT
    -> Layer 2 Heads (channels C/2..C-1 rotated by Q_u^(2)):
         u_macro (B, 2, 16, 16) (zero u_micro), k_raw (B, 2), psi_l2 (B, H, W)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from cloak_torch.color import srgb_to_linear
from cloak_torch.compositor import facial_stiffness_map
from cloak_torch.crypto_keying import keyed_haar_orthogonal_matrix, signed_qr
from cloak_torch.neural_ops import TuckerFNO2dLayer, film_modulate
from cloak_torch.spatial import haar_dwt2d_level2, haar_idwt2d_level2, raised_cosine_taper


def _channel_linear(weight: Tensor, x: Tensor) -> Tensor:
    """Fast BLAS 1x1 channel projection: weight (O, C) applied to x (..., C, H, W)."""
    lead = x.shape[:-3]
    c_in, h, w = x.shape[-3:]
    c_out = weight.shape[0]
    w_cast = weight.to(dtype=x.dtype, device=x.device)
    y = torch.matmul(w_cast.unsqueeze(0), x.reshape(-1, c_in, h * w))
    return y.reshape(*lead, c_out, h, w)


def _semi_orthogonal_tensor(
    out_dim: int,
    in_dim: int,
    rng: np.random.Generator,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build a matrix W of shape (out_dim, in_dim) with orthonormal rows (out_dim <= in_dim)."""
    if out_dim <= in_dim:
        q, _ = signed_qr(rng.standard_normal((in_dim, in_dim)))
        return q[:out_dim, :].to(dtype=dtype).clone()
    q, _ = signed_qr(rng.standard_normal((out_dim, out_dim)))
    return q[:, :in_dim].to(dtype=dtype).clone()


@dataclass(frozen=True)
class WaveTFNOConfig:
    """Configuration for the PyTorch Dual-Subspace WaveTFNO Generator (v5.1 Golden Master)."""

    in_channels: int = 7
    hidden_channels: int = 96
    num_blocks: int = 4
    k_max: int = 32
    tucker_rank: int = 16
    embed_dim: int = 32
    macro_grid: tuple[int, int] = (16, 16)
    dwt_mode: str = "packet"
    seed: int = 2026
    grad_checkpoint: bool = False

    def __post_init__(self) -> None:
        if self.in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {self.in_channels}")
        if self.hidden_channels <= 0 or self.hidden_channels % 2 != 0:
            raise ValueError(
                f"hidden_channels must be a positive even integer (for O(C/2)xO(C/2)), "
                f"got {self.hidden_channels}"
            )
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")
        if self.k_max < 1:
            raise ValueError(f"k_max must be >= 1, got {self.k_max}")
        if self.tucker_rank < 1:
            raise ValueError(f"tucker_rank must be >= 1, got {self.tucker_rank}")
        if self.embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {self.embed_dim}")
        gh, gw = self.macro_grid
        if gh < 2 or gw < 2:
            raise ValueError(f"macro_grid dimensions must be >= 2, got {self.macro_grid}")
        if self.dwt_mode not in ("packet", "pyramid"):
            raise ValueError(f"dwt_mode must be 'packet' or 'pyramid', got {self.dwt_mode!r}")


@dataclass(frozen=True)
class DualStiefelKeys:
    """Block-diagonal dual Stiefel keys Q_u^(1) (+) Q_u^(2) in O(d) x O(d)."""

    q_l1: Tensor  # (d, d)
    q_l2: Tensor  # (d, d)

    @property
    def subspace_dim(self) -> int:
        return int(self.q_l1.shape[0])

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "DualStiefelKeys":
        return DualStiefelKeys(
            q_l1=self.q_l1.to(device=device, dtype=dtype),
            q_l2=self.q_l2.to(device=device, dtype=dtype),
        )

    def block_diagonal(self) -> Tensor:
        """Return full (2d, 2d) block-diagonal matrix Q_u^(1) (+) Q_u^(2)."""
        d = self.subspace_dim
        out = torch.zeros((2 * d, 2 * d), dtype=self.q_l1.dtype, device=self.q_l1.device)
        out[:d, :d] = self.q_l1
        out[d:, d:] = self.q_l2
        return out


@dataclass(frozen=True)
class WaveTFNOOutput:
    """Structured Dual-Subspace WaveTFNO outputs (strictly zero u_micro)."""

    u_spec_rg: Tensor  # (B, H, W)
    u_spec_by: Tensor  # (B, H, W)
    u_macro: Tensor  # (B, 2, Gh, Gw)
    k_raw: Tensor  # (B, 2)
    psi_l2: Tensor  # (B, H, W)
    pre_key_features: Tensor  # (B, C, H/4, W/4)
    rotated_l1: Tensor  # (B, C/2, H/4, W/4)
    rotated_l2: Tensor  # (B, C/2, H/4, W/4)


def derive_dual_stiefel_keys(
    ikm: bytes,
    *,
    subspace_dim: int = 48,
    salt: bytes | None = None,
    context: bytes = b"aegis-triad:v5.1:stiefel",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> DualStiefelKeys:
    """Derive independent Q_u^(1), Q_u^(2) in O(subspace_dim) via HKDF-SHA256 domain separation."""
    if not isinstance(subspace_dim, int) or isinstance(subspace_dim, bool) or subspace_dim <= 0:
        raise ValueError(f"subspace_dim must be a positive integer, got {subspace_dim}")
    q_l1 = keyed_haar_orthogonal_matrix(
        subspace_dim, ikm, salt=salt, context=context + b":layer1", dtype=dtype, device=device
    )
    q_l2 = keyed_haar_orthogonal_matrix(
        subspace_dim, ikm, salt=salt, context=context + b":layer2", dtype=dtype, device=device
    )
    return DualStiefelKeys(q_l1=q_l1, q_l2=q_l2)


def build_wavetfno_input(
    srgb_image: Any,
    signed_distance: Any,
    *,
    w_stiff: Any | None = None,
    skirt_width: float = 48.0,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Assemble the 7-channel WaveTFNO input tensor X_0 of shape (B, 7, H, W).

    Supports `(B, 3, H, W)`, `(3, H, W)`, `(H, W, 3)`, and `(B, H, W, 3)` images.
    """
    img_t = srgb_image if isinstance(srgb_image, Tensor) else torch.as_tensor(srgb_image)
    if dtype is not None:
        img_t = img_t.to(dtype=dtype)
    elif not img_t.is_floating_point():
        img_t = img_t.to(dtype=torch.float32)
    if device is not None:
        img_t = img_t.to(device=device)

    work_dtype = img_t.dtype
    work_dev = img_t.device

    if img_t.ndim == 4 and img_t.shape[1] == 3:
        img_bhwc = img_t.permute(0, 2, 3, 1)
    elif img_t.ndim == 4 and img_t.shape[-1] == 3:
        img_bhwc = img_t
    elif img_t.ndim == 3 and img_t.shape[0] == 3 and img_t.shape[2] != 3:
        img_bhwc = img_t.permute(1, 2, 0).unsqueeze(0)
    elif img_t.ndim == 3 and img_t.shape[-1] == 3:
        img_bhwc = img_t.unsqueeze(0)
    else:
        raise ValueError(f"Expected sRGB image shape (B,3,H,W), (3,H,W), or (H,W,3), got {tuple(img_t.shape)}")

    bs, h, w, _ = img_bhwc.shape
    dist_t = (
        signed_distance.to(dtype=work_dtype, device=work_dev)
        if isinstance(signed_distance, Tensor)
        else torch.as_tensor(signed_distance, dtype=work_dtype, device=work_dev)
    )
    if dist_t.ndim == 2:
        dist_b = dist_t.unsqueeze(0).expand(bs, -1, -1)
    elif dist_t.ndim == 3 and dist_t.shape[0] == bs:
        dist_b = dist_t
    elif dist_t.ndim == 4 and dist_t.shape == (bs, 1, h, w):
        dist_b = dist_t[:, 0, :, :]
    else:
        raise ValueError(f"signed_distance shape {tuple(dist_t.shape)} incompatible with {(bs, h, w)}")

    lin_bhwc = srgb_to_linear(img_bhwc, clip=True)
    f_geo = raised_cosine_taper(dist_b, skirt_width=skirt_width)

    if w_stiff is None:
        stiff_b = facial_stiffness_map(h, w, dtype=work_dtype, device=work_dev).unsqueeze(0).expand(bs, -1, -1)
    else:
        stiff_t = (
            w_stiff.to(dtype=work_dtype, device=work_dev)
            if isinstance(w_stiff, Tensor)
            else torch.as_tensor(w_stiff, dtype=work_dtype, device=work_dev)
        )
        if stiff_t.ndim == 2:
            stiff_b = stiff_t.unsqueeze(0).expand(bs, -1, -1)
        elif stiff_t.ndim == 3 and stiff_t.shape[0] == bs:
            stiff_b = stiff_t
        elif stiff_t.ndim == 4 and stiff_t.shape == (bs, 1, h, w):
            stiff_b = stiff_t[:, 0, :, :]
        else:
            raise ValueError(f"w_stiff shape {tuple(stiff_t.shape)} incompatible with {(bs, h, w)}")

    yn = torch.linspace(-1.0, 1.0, h, dtype=work_dtype, device=work_dev)
    xn = torch.linspace(-1.0, 1.0, w, dtype=work_dtype, device=work_dev)
    yy, xx = torch.meshgrid(yn, xn, indexing="ij")
    yy_b = yy.unsqueeze(0).expand(bs, -1, -1)
    xx_b = xx.unsqueeze(0).expand(bs, -1, -1)

    return torch.stack(
        [
            lin_bhwc[..., 0],
            lin_bhwc[..., 1],
            lin_bhwc[..., 2],
            f_geo,
            stiff_b,
            yy_b,
            xx_b,
        ],
        dim=1,
    )


class DualSubspaceWaveTFNO(nn.Module):
    """Differentiable PyTorch Dual-Subspace WaveTFNO Generator for Aegis-Triad v5.1."""

    def __init__(self, config: WaveTFNOConfig = WaveTFNOConfig()) -> None:
        super().__init__()
        self.config = config
        self.grad_checkpoint = bool(config.grad_checkpoint)
        rng = np.random.default_rng(config.seed)
        c = config.hidden_channels
        half_c = c // 2
        dwt_channels = 16 * config.in_channels

        self.lift_w = nn.Parameter(
            torch.as_tensor(rng.standard_normal((c, dwt_channels)) / math.sqrt(dwt_channels), dtype=torch.float32)
        )
        self.lift_b = nn.Parameter(torch.zeros(c, dtype=torch.float32))

        r = config.tucker_rank
        self.blocks = nn.ModuleList()
        self.film_l1_w = nn.ParameterList()
        self.film_l1_b = nn.ParameterList()
        self.film_l2_w = nn.ParameterList()
        self.film_l2_b = nn.ParameterList()

        s_e = 0.25 / math.sqrt(config.embed_dim)
        for _ in range(config.num_blocks):
            self.blocks.append(
                TuckerFNO2dLayer(
                    in_channels=c,
                    out_channels=c,
                    modes_h=config.k_max,
                    modes_w=config.k_max,
                    ranks=(r, r, min(r, config.k_max), min(r, config.k_max)),
                    activation=nn.GELU(approximate="tanh"),
                    rng=rng,
                    dtype=torch.float32,
                )
            )
            self.film_l1_w.append(
                nn.Parameter(torch.as_tensor(rng.standard_normal((2 * half_c, config.embed_dim)) * s_e, dtype=torch.float32))
            )
            self.film_l1_b.append(nn.Parameter(torch.zeros(2 * half_c, dtype=torch.float32)))
            self.film_l2_w.append(
                nn.Parameter(torch.as_tensor(rng.standard_normal((2 * half_c, config.embed_dim)) * s_e, dtype=torch.float32))
            )
            self.film_l2_b.append(nn.Parameter(torch.zeros(2 * half_c, dtype=torch.float32)))

        self.head_l1_w = nn.Parameter(_semi_orthogonal_tensor(32, half_c, rng, dtype=torch.float32))
        self.head_l1_b = nn.Parameter(torch.zeros(32, dtype=torch.float32))

        self.head_psi_w = nn.Parameter(_semi_orthogonal_tensor(16, half_c, rng, dtype=torch.float32))
        self.head_psi_b = nn.Parameter(torch.zeros(16, dtype=torch.float32))

        self.head_macro_w = nn.Parameter(_semi_orthogonal_tensor(2, half_c, rng, dtype=torch.float32))
        self.head_macro_b = nn.Parameter(torch.zeros(2, dtype=torch.float32))

        self.head_lens_w = nn.Parameter(_semi_orthogonal_tensor(2, half_c, rng, dtype=torch.float32) * 0.5)
        self.head_lens_b = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def set_grad_checkpointing(self, enabled: bool) -> None:
        self.grad_checkpoint = bool(enabled)

    def freeze_subspace(self, layer: int) -> None:
        """Freeze parameters belonging to Layer 1 (`layer=1`) or Layer 2 (`layer=2`), or `0` to unfreeze all."""
        for p in self.parameters():
            p.requires_grad_(True)
        if layer == 1:
            for p in (self.head_l1_w, self.head_l1_b, *self.film_l1_w, *self.film_l1_b):
                p.requires_grad_(False)
        elif layer == 2:
            for p in (
                self.head_psi_w,
                self.head_psi_b,
                self.head_macro_w,
                self.head_macro_b,
                self.head_lens_w,
                self.head_lens_b,
                *self.film_l2_w,
                *self.film_l2_b,
            ):
                p.requires_grad_(False)
        elif layer != 0:
            raise ValueError(f"layer must be 0 (unfreeze all), 1, or 2, got {layer}")

    def _run_block(
        self,
        idx: int,
        feat: Tensor,
        e1: Tensor,
        e2: Tensor,
    ) -> Tensor:
        half_c = self.config.hidden_channels // 2
        block = self.blocks[idx]
        h_block = block(feat)

        p1 = torch.matmul(e1, self.film_l1_w[idx].to(dtype=e1.dtype, device=e1.device).T) + self.film_l1_b[idx].to(
            dtype=e1.dtype, device=e1.device
        ).unsqueeze(0)
        p2 = torch.matmul(e2, self.film_l2_w[idx].to(dtype=e2.dtype, device=e2.device).T) + self.film_l2_b[idx].to(
            dtype=e2.dtype, device=e2.device
        ).unsqueeze(0)

        a_full = torch.cat([1.0 + p1[:, :half_c], 1.0 + p2[:, :half_c]], dim=1).to(dtype=h_block.dtype)
        b_full = torch.cat([p1[:, half_c:], p2[:, half_c:]], dim=1).to(dtype=h_block.dtype)
        h_mod = film_modulate(h_block, a_full, b_full, channel_axis=-3)
        return feat.to(dtype=h_mod.dtype) + 0.5 * h_mod

    @staticmethod
    def apply_dual_subspace_rotation(
        features: Any, keys: DualStiefelKeys
    ) -> tuple[Tensor, Tensor]:
        """Apply pointwise Q_u^(1) (+) Q_u^(2) rotation with 100.0% spatial locality."""
        arr = features if isinstance(features, Tensor) else torch.as_tensor(features)
        d = keys.subspace_dim
        if arr.ndim < 3 or arr.shape[-3] != 2 * d:
            raise ValueError(
                f"Expected features channel dim {2 * d} matching keys O({d})xO({d}), got {tuple(arr.shape)}"
            )
        f_l1 = arr[..., :d, :, :]
        f_l2 = arr[..., d:, :, :]
        rot_l1 = _channel_linear(keys.q_l1.to(dtype=arr.dtype, device=arr.device), f_l1)
        rot_l2 = _channel_linear(keys.q_l2.to(dtype=arr.dtype, device=arr.device), f_l2)
        return rot_l1, rot_l2

    def extract_backbone_features(
        self,
        x0: Any,
        e_tsem: Any,
        e_pu: Any,
    ) -> Tensor:
        """Run 2-Level Haar DWT -> Lift -> 4x (Tucker TFNO-2D + Dual-Target FiLM)."""
        x = x0 if isinstance(x0, Tensor) else torch.as_tensor(x0, dtype=self.lift_w.dtype, device=self.lift_w.device)
        if x.ndim != 4 or x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected x0 shape (B, {self.config.in_channels}, H, W), got {tuple(x.shape)}"
            )
        b_size, _, h, w = x.shape
        if h % 4 != 0 or w % 4 != 0 or h < 8 or w < 8:
            raise ValueError(f"H, W must be divisible by 4 and >= 8, got ({h}, {w})")

        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dev = x.device
        x_w = x.to(dtype=work_dtype)

        e1 = e_tsem.to(dtype=work_dtype, device=dev) if isinstance(e_tsem, Tensor) else torch.as_tensor(e_tsem, dtype=work_dtype, device=dev)
        e2 = e_pu.to(dtype=work_dtype, device=dev) if isinstance(e_pu, Tensor) else torch.as_tensor(e_pu, dtype=work_dtype, device=dev)
        if e1.ndim == 1:
            e1 = e1.unsqueeze(0).expand(b_size, -1)
        if e2.ndim == 1:
            e2 = e2.unsqueeze(0).expand(b_size, -1)
        if e1.shape != (b_size, self.config.embed_dim) or e2.shape != (b_size, self.config.embed_dim):
            raise ValueError(
                f"Target embeddings must have shape ({b_size}, {self.config.embed_dim}), "
                f"got {tuple(e1.shape)} and {tuple(e2.shape)}"
            )

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            dwt = haar_dwt2d_level2(x_w, mode=self.config.dwt_mode)
            feat = _channel_linear(self.lift_w.to(dtype=work_dtype, device=dev), dwt) + self.lift_b.to(
                dtype=work_dtype, device=dev
            ).reshape(1, -1, 1, 1)

            for idx in range(len(self.blocks)):
                if self.grad_checkpoint and (feat.requires_grad or e1.requires_grad or e2.requires_grad):
                    feat = torch_checkpoint(
                        lambda f, _e1, _e2, i=idx: self._run_block(i, f, _e1, _e2),
                        feat,
                        e1,
                        e2,
                        use_reentrant=False,
                    )
                else:
                    feat = self._run_block(idx, feat, e1, e2)

            feat = feat - torch.mean(feat, dim=(-2, -1), keepdim=True)
            return feat

    def decode_heads(
        self,
        rot_l1: Tensor,
        rot_l2: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Decode Layer 1 and Layer 2 heads from dual-key-rotated subspaces."""
        work_dtype = torch.float64 if rot_l1.dtype == torch.float64 else torch.float32
        dev = rot_l1.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            r1 = rot_l1.to(dtype=work_dtype)
            r2 = rot_l2.to(dtype=work_dtype)

            l1_dwt = _channel_linear(self.head_l1_w, r1) + self.head_l1_b.to(dtype=work_dtype, device=dev).reshape(
                1, -1, 1, 1
            )
            l1_spatial = haar_idwt2d_level2(l1_dwt, mode=self.config.dwt_mode)
            u_spec_rg = l1_spatial[:, 0, :, :]
            u_spec_by = l1_spatial[:, 1, :, :]

            psi_dwt = _channel_linear(self.head_psi_w, r2) + self.head_psi_b.to(dtype=work_dtype, device=dev).reshape(
                1, -1, 1, 1
            )
            psi_l2 = haar_idwt2d_level2(psi_dwt, mode=self.config.dwt_mode)[:, 0, :, :]

            gh, gw = self.config.macro_grid
            pooled_macro = F.adaptive_avg_pool2d(r2, (gh, gw))
            u_macro_raw = _channel_linear(self.head_macro_w, pooled_macro) + self.head_macro_b.to(
                dtype=work_dtype, device=dev
            ).reshape(1, -1, 1, 1)
            border = torch.ones((1, 1, gh, gw), dtype=work_dtype, device=dev)
            border[:, :, 0, :] = 0.0
            border[:, :, -1, :] = 0.0
            border[:, :, :, 0] = 0.0
            border[:, :, :, -1] = 0.0
            u_macro = u_macro_raw * border

            fh, fw = r2.shape[-2], r2.shape[-1]
            ry = torch.linspace(-1.0, 1.0, fh, dtype=work_dtype, device=dev)
            rx = torch.linspace(-1.0, 1.0, fw, dtype=work_dtype, device=dev)
            r2_grid = ry[:, None] ** 2 + rx[None, :] ** 2
            w_rad = r2_grid - torch.mean(r2_grid)
            w_rms = float(torch.sqrt(torch.mean(w_rad * w_rad)).item())
            if w_rms <= 1e-12:
                w_rad = ry[:, None] + rx[None, :]
                w_rad = w_rad - torch.mean(w_rad)
                w_rms = float(torch.sqrt(torch.mean(w_rad * w_rad)).item())
            if w_rms > 1e-12:
                w_rad = w_rad / w_rms
            global_l2 = torch.mean(r2 * w_rad.reshape(1, 1, fh, fw), dim=(-2, -1))
            k_raw = torch.matmul(
                global_l2, self.head_lens_w.to(dtype=work_dtype, device=dev).T
            ) + self.head_lens_b.to(dtype=work_dtype, device=dev).unsqueeze(0)
            return u_spec_rg, u_spec_by, u_macro, k_raw, psi_l2

    def forward(
        self,
        x0: Any,
        e_tsem: Any,
        e_pu: Any,
        keys: DualStiefelKeys,
    ) -> WaveTFNOOutput:
        """Full Dual-Subspace WaveTFNO forward pass."""
        half_c = self.config.hidden_channels // 2
        if keys.subspace_dim != half_c:
            raise ValueError(
                f"DualStiefelKeys subspace_dim {keys.subspace_dim} != hidden_channels/2 ({half_c})"
            )
        feat = self.extract_backbone_features(x0, e_tsem, e_pu)
        rot_l1, rot_l2 = self.apply_dual_subspace_rotation(feat, keys)
        u_spec_rg, u_spec_by, u_macro, k_raw, psi_l2 = self.decode_heads(rot_l1, rot_l2)
        return WaveTFNOOutput(
            u_spec_rg=u_spec_rg,
            u_spec_by=u_spec_by,
            u_macro=u_macro,
            k_raw=k_raw,
            psi_l2=psi_l2,
            pre_key_features=feat,
            rotated_l1=rot_l1,
            rotated_l2=rot_l2,
        )
