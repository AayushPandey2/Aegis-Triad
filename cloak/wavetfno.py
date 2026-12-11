"""Aegis-Triad v5.1 Dual-Subspace WaveTFNO Generator.

Architecture:
  X_0 (B, 7, H, W)
    -> 2-Level Haar DWT (Formula 20): (B, 112, H/4, W/4)
    -> 1x1 Lift: (B, C, H/4, W/4), default C = 96
    -> 4x Tucker TFNO-2D Blocks (Formula 21: C=96, k_max=32, r=16)
       + Dual-Target FiLM (Formula 31: e_Tsem -> channels 0..47, e_Pu -> channels 48..95)
    -> Dual Stiefel Key Rotation Q_u^(1) (+) Q_u^(2) in O(48) x O(48)
       via HKDF-SHA256 domain separation (Formulas 08, 40) with 100.0% spatial locality
    -> Layer 1 Heads (channels 0..47 rotated by Q_u^(1)):
         u_spec_rg (B, H, W), u_spec_by (B, H, W) via 2-level Haar IDWT
    -> Layer 2 Heads (channels 48..95 rotated by Q_u^(2)):
         u_macro (B, 2, 16, 16) (zero u_micro), k_raw (B, 2), psi_l2 (B, H, W)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike, NDArray

from cloak.color import srgb_to_linear
from cloak.compositor import facial_stiffness_map
from cloak.crypto_keying import keyed_haar_orthogonal_matrix, signed_qr
from cloak.neural_ops import TuckerFNO2dLayer, film_modulate
from cloak.spatial import haar_dwt2d_level2, haar_idwt2d_level2, raised_cosine_taper


def _channel_linear(
    weight: NDArray[np.float64], x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Fast BLAS 1x1 channel projection: weight (O, C) applied to x (..., C, H, W)."""
    lead = x.shape[:-3]
    c_in, h, w = x.shape[-3:]
    c_out = weight.shape[0]
    y = np.matmul(weight[None, :, :], x.reshape(-1, c_in, h * w))
    return y.reshape(lead + (c_out, h, w))


def _gelu(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Smooth GELU activation (tanh approximation)."""
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def _semi_orthogonal_matrix(
    out_dim: int, in_dim: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Build a matrix W of shape (out_dim, in_dim) with orthonormal rows (out_dim <= in_dim)."""
    if out_dim <= in_dim:
        q, _ = signed_qr(rng.standard_normal((in_dim, in_dim)))
        return q[:out_dim, :].copy()
    q, _ = signed_qr(rng.standard_normal((out_dim, out_dim)))
    return q[:, :in_dim].copy()


def _adaptive_avg_pool_batch(
    x: NDArray[np.float64], target_hw: tuple[int, int]
) -> NDArray[np.float64]:
    """Adaptive average pool (B, C, H, W) -> (B, C, Gh, Gw)."""
    b, c, h, w = x.shape
    gh, gw = target_hw
    out = np.empty((b, c, gh, gw), dtype=np.float64)
    for ih in range(gh):
        h0 = (ih * h) // gh
        h1 = max(h0 + 1, ((ih + 1) * h) // gh)
        for iw in range(gw):
            w0 = (iw * w) // gw
            w1 = max(w0 + 1, ((iw + 1) * w) // gw)
            out[:, :, ih, iw] = np.mean(x[:, :, h0:h1, w0:w1], axis=(2, 3))
    return out


@dataclass(frozen=True)
class WaveTFNOConfig:
    """Configuration for the Dual-Subspace WaveTFNO Generator (v5.1 Golden Master)."""

    in_channels: int = 7
    hidden_channels: int = 96
    num_blocks: int = 4
    k_max: int = 32
    tucker_rank: int = 16
    embed_dim: int = 32
    macro_grid: tuple[int, int] = (16, 16)
    dwt_mode: str = "packet"
    seed: int = 2026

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

    q_l1: NDArray[np.float64]  # (d, d)
    q_l2: NDArray[np.float64]  # (d, d)

    @property
    def subspace_dim(self) -> int:
        return int(self.q_l1.shape[0])

    def block_diagonal(self) -> NDArray[np.float64]:
        """Return full (2d, 2d) block-diagonal matrix Q_u^(1) (+) Q_u^(2)."""
        d = self.subspace_dim
        out = np.zeros((2 * d, 2 * d), dtype=np.float64)
        out[:d, :d] = self.q_l1
        out[d:, d:] = self.q_l2
        return out


@dataclass(frozen=True)
class WaveTFNOOutput:
    """Structured Dual-Subspace WaveTFNO outputs (strictly zero u_micro)."""

    u_spec_rg: NDArray[np.float64]  # (B, H, W)
    u_spec_by: NDArray[np.float64]  # (B, H, W)
    u_macro: NDArray[np.float64]  # (B, 2, Gh, Gw)
    k_raw: NDArray[np.float64]  # (B, 2)
    psi_l2: NDArray[np.float64]  # (B, H, W)
    pre_key_features: NDArray[np.float64]  # (B, C, H/4, W/4)
    rotated_l1: NDArray[np.float64]  # (B, C/2, H/4, W/4)
    rotated_l2: NDArray[np.float64]  # (B, C/2, H/4, W/4)


def derive_dual_stiefel_keys(
    ikm: bytes,
    *,
    subspace_dim: int = 48,
    salt: bytes | None = None,
    context: bytes = b"aegis-triad:v5.1:stiefel",
) -> DualStiefelKeys:
    """Derive independent Q_u^(1), Q_u^(2) in O(subspace_dim) via HKDF-SHA256 domain separation."""
    if not isinstance(subspace_dim, int) or isinstance(subspace_dim, bool) or subspace_dim <= 0:
        raise ValueError(f"subspace_dim must be a positive integer, got {subspace_dim}")
    q_l1 = keyed_haar_orthogonal_matrix(
        subspace_dim, ikm, salt=salt, context=context + b":layer1"
    )
    q_l2 = keyed_haar_orthogonal_matrix(
        subspace_dim, ikm, salt=salt, context=context + b":layer2"
    )
    return DualStiefelKeys(q_l1=q_l1, q_l2=q_l2)


def build_wavetfno_input(
    srgb_image: ArrayLike,
    signed_distance: ArrayLike,
    *,
    w_stiff: ArrayLike | None = None,
    skirt_width: float = 48.0,
) -> NDArray[np.float64]:
    """Assemble the 7-channel WaveTFNO input tensor X_0 of shape (1, 7, H, W).

    Channels:
      0..2: Linear RGB (R, G, B)
      3:    48 px C^1 raised-cosine spatial taper F_geo
      4:    Facial stiffness map W_stiff
      5..6: Normalized spatial coordinates (y_norm, x_norm) in [-1, 1]
    """
    img = np.asarray(srgb_image, dtype=np.float64)
    dist = np.asarray(signed_distance, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected srgb_image shape (H, W, 3), got {img.shape}")
    h, w, _ = img.shape
    if dist.shape != (h, w):
        raise ValueError(f"signed_distance shape {dist.shape} must match {(h, w)}")

    lin = srgb_to_linear(img, clip=True)
    f_geo = raised_cosine_taper(dist, skirt_width=skirt_width)
    stiff = facial_stiffness_map(h, w) if w_stiff is None else np.asarray(w_stiff, dtype=np.float64)
    if stiff.shape != (h, w):
        raise ValueError(f"w_stiff shape {stiff.shape} must match {(h, w)}")

    yn = np.linspace(-1.0, 1.0, h, dtype=np.float64)
    xn = np.linspace(-1.0, 1.0, w, dtype=np.float64)
    yy, xx = np.meshgrid(yn, xn, indexing="ij")

    x0 = np.stack(
        [lin[..., 0], lin[..., 1], lin[..., 2], f_geo, stiff, yy, xx],
        axis=0,
    )
    return x0[None, :, :, :]


class DualSubspaceWaveTFNO:
    """Pure-NumPy Dual-Subspace WaveTFNO Generator for Aegis-Triad v5.1."""

    def __init__(self, config: WaveTFNOConfig = WaveTFNOConfig()) -> None:
        self.config = config
        rng = np.random.default_rng(config.seed)
        c = config.hidden_channels
        half_c = c // 2
        dwt_channels = 16 * config.in_channels  # 112 when in_channels == 7

        # 1x1 lift 112 -> C
        self.lift_w = rng.standard_normal((c, dwt_channels)) / math.sqrt(dwt_channels)
        self.lift_b = np.zeros(c, dtype=np.float64)

        # 4x Tucker TFNO-2D blocks + Dual-Target FiLM projections
        r = config.tucker_rank
        self.blocks: list[TuckerFNO2dLayer] = []
        self.film_l1_w: list[NDArray[np.float64]] = []
        self.film_l1_b: list[NDArray[np.float64]] = []
        self.film_l2_w: list[NDArray[np.float64]] = []
        self.film_l2_b: list[NDArray[np.float64]] = []
        for _ in range(config.num_blocks):
            self.blocks.append(
                TuckerFNO2dLayer(
                    in_channels=c,
                    out_channels=c,
                    modes_h=config.k_max,
                    modes_w=config.k_max,
                    ranks=(r, r, min(r, config.k_max), min(r, config.k_max)),
                    activation=_gelu,
                    rng=rng,
                )
            )
            # FiLM generators producing (delta_gamma, beta) for each 48-ch subspace
            # Centered around gamma = 1, beta = 0
            s_e = 0.25 / math.sqrt(config.embed_dim)
            self.film_l1_w.append(rng.standard_normal((2 * half_c, config.embed_dim)) * s_e)
            self.film_l1_b.append(np.zeros(2 * half_c, dtype=np.float64))
            self.film_l2_w.append(rng.standard_normal((2 * half_c, config.embed_dim)) * s_e)
            self.film_l2_b.append(np.zeros(2 * half_c, dtype=np.float64))

        # Layer 1 head (channels 0..47): 48 -> 32 (2 * 16 Haar subbands -> u_spec_rg, u_spec_by)
        # Semi-orthogonal rows preserve isotropic sensitivity across O(48) rotations.
        self.head_l1_w = _semi_orthogonal_matrix(32, half_c, rng)
        self.head_l1_b = np.zeros(32, dtype=np.float64)

        # Layer 2 heads (channels 48..95):
        # - psi_l2: 48 -> 16 Haar subbands -> (B, H, W)
        # - u_macro: 48 -> 2 on pooled 16x16 control lattice
        # - k_raw: 48 -> 2 global pooled lens parameters (k1, k2)
        self.head_psi_w = _semi_orthogonal_matrix(16, half_c, rng)
        self.head_psi_b = np.zeros(16, dtype=np.float64)
        self.head_macro_w = _semi_orthogonal_matrix(2, half_c, rng)
        self.head_macro_b = np.zeros(2, dtype=np.float64)
        self.head_lens_w = _semi_orthogonal_matrix(2, half_c, rng) * 0.5
        self.head_lens_b = np.zeros(2, dtype=np.float64)

    @staticmethod
    def _tfno_block_forward_adaptive(
        block: TuckerFNO2dLayer, u: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Run a TuckerFNO2dLayer, adapting retained modes if spatial H/4 < 2*k_max."""
        h, w = u.shape[-2], u.shape[-1]
        m1 = min(block.modes_h, h // 2)
        m2 = min(block.modes_w, w // 2 + 1)
        if m1 == block.modes_h and m2 == block.modes_w:
            return block.forward(u)

        u_hat = np.fft.rfft2(u, axes=(-2, -1))
        y_hat = np.zeros(u.shape[:-3] + (block.out_channels, h, w // 2 + 1), dtype=np.complex128)
        y_hat[..., :m1, :m2] = block._tucker_spectral_mul(
            u_hat[..., :m1, :m2],
            block.core_pos,
            block.u1_pos,
            block.u2_pos,
            block.u3_pos[:m1, :],
            block.u4_pos[:m2, :],
        )
        y_hat[..., -m1:, :m2] = block._tucker_spectral_mul(
            u_hat[..., -m1:, :m2],
            block.core_neg,
            block.u1_neg,
            block.u2_neg,
            block.u3_neg[:m1, :],
            block.u4_neg[:m2, :],
        )
        y_hat = block._enforce_rfft2_hermitian(y_hat, h, w)
        spatial_spec = np.fft.irfft2(y_hat, s=(h, w), axes=(-2, -1))
        local_mix = _channel_linear(block.b_mix, u)
        bias_shape = (1,) * (u.ndim - 3) + (block.out_channels, 1, 1)
        return block.activation(local_mix + spatial_spec + block.bias.reshape(bias_shape))

    @staticmethod
    def apply_dual_subspace_rotation(
        features: ArrayLike, keys: DualStiefelKeys
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Apply pointwise Q_u^(1) (+) Q_u^(2) rotation with 100.0% spatial locality.

        Args:
            features: Tensor of shape (..., 2*d, H, W).
            keys: DualStiefelKeys with q_l1, q_l2 of shape (d, d).

        Returns:
            (rot_l1, rot_l2), each of shape (..., d, H, W).
        """
        arr = np.asarray(features, dtype=np.float64)
        d = keys.subspace_dim
        if arr.ndim < 3 or arr.shape[-3] != 2 * d:
            raise ValueError(
                f"Expected features channel dim {2 * d} matching keys O({d})xO({d}), got {arr.shape}"
            )
        f_l1 = arr[..., :d, :, :]
        f_l2 = arr[..., d:, :, :]
        rot_l1 = _channel_linear(keys.q_l1, f_l1)
        rot_l2 = _channel_linear(keys.q_l2, f_l2)
        return rot_l1, rot_l2

    def extract_backbone_features(
        self,
        x0: ArrayLike,
        e_tsem: ArrayLike,
        e_pu: ArrayLike,
    ) -> NDArray[np.float64]:
        """Run 2-Level Haar DWT -> Lift -> 4x (Tucker TFNO-2D + Dual-Target FiLM)."""
        x = np.asarray(x0, dtype=np.float64)
        if x.ndim != 4 or x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected x0 shape (B, {self.config.in_channels}, H, W), got {x.shape}"
            )
        b_size, _, h, w = x.shape
        if h % 4 != 0 or w % 4 != 0 or h < 8 or w < 8:
            raise ValueError(f"H, W must be divisible by 4 and >= 8, got ({h}, {w})")

        e1 = np.asarray(e_tsem, dtype=np.float64)
        e2 = np.asarray(e_pu, dtype=np.float64)
        if e1.ndim == 1:
            e1 = np.broadcast_to(e1[None, :], (b_size, e1.size)).copy()
        if e2.ndim == 1:
            e2 = np.broadcast_to(e2[None, :], (b_size, e2.size)).copy()
        if e1.shape != (b_size, self.config.embed_dim) or e2.shape != (b_size, self.config.embed_dim):
            raise ValueError(
                f"Target embeddings must have shape ({b_size}, {self.config.embed_dim}), "
                f"got {e1.shape} and {e2.shape}"
            )

        # 1. 2-Level Haar DWT: (B, 7, H, W) -> (B, 112, H/4, W/4)
        dwt = haar_dwt2d_level2(x, mode=self.config.dwt_mode)

        # 2. Lift 112 -> C
        feat = _channel_linear(self.lift_w, dwt) + self.lift_b[None, :, None, None]
        half_c = self.config.hidden_channels // 2

        # 3. 4x Tucker TFNO-2D + Dual-Target FiLM residual blocks
        for idx, block in enumerate(self.blocks):
            h_block = self._tfno_block_forward_adaptive(block, feat)

            # Dual-Target FiLM: e_Tsem modulates channels 0..47, e_Pu modulates 48..95
            p1 = e1 @ self.film_l1_w[idx].T + self.film_l1_b[idx][None, :]
            a1 = 1.0 + p1[:, :half_c]
            b1 = p1[:, half_c:]
            p2 = e2 @ self.film_l2_w[idx].T + self.film_l2_b[idx][None, :]
            a2 = 1.0 + p2[:, :half_c]
            b2 = p2[:, half_c:]

            a_full = np.concatenate([a1, a2], axis=1)
            b_full = np.concatenate([b1, b2], axis=1)
            h_mod = film_modulate(h_block, a_full, b_full, channel_axis=-3)
            feat = feat + 0.5 * h_mod

        # Normalize per-sample spatial mean so channels remain zero-centered and well-conditioned
        feat = feat - np.mean(feat, axis=(-2, -1), keepdims=True)
        return feat

    def decode_heads(
        self,
        rot_l1: NDArray[np.float64],
        rot_l2: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Decode Layer 1 and Layer 2 heads from dual-key-rotated subspaces."""
        # Layer 1 heads: (B, 48, H/4, W/4) -> (B, 32, H/4, W/4) -> IDWT -> (B, 2, H, W)
        l1_dwt = _channel_linear(self.head_l1_w, rot_l1) + self.head_l1_b[None, :, None, None]
        l1_spatial = haar_idwt2d_level2(l1_dwt, mode=self.config.dwt_mode)
        u_spec_rg = l1_spatial[:, 0, :, :]
        u_spec_by = l1_spatial[:, 1, :, :]

        # Layer 2 illumination head: (B, 48, H/4, W/4) -> (B, 16, H/4, W/4) -> IDWT -> (B, H, W)
        psi_dwt = _channel_linear(self.head_psi_w, rot_l2) + self.head_psi_b[None, :, None, None]
        psi_l2 = haar_idwt2d_level2(psi_dwt, mode=self.config.dwt_mode)[:, 0, :, :]

        # Layer 2 macro warp head: adaptive pool -> (B, 48, 16, 16) -> (B, 2, 16, 16)
        pooled_macro = _adaptive_avg_pool_batch(rot_l2, self.config.macro_grid)
        u_macro = (
            _channel_linear(self.head_macro_w, pooled_macro)
            + self.head_macro_b[None, :, None, None]
        )
        # Zero boundary knots so macro cubic B-spline vanishes smoothly at borders
        u_macro[:, :, 0, :] = 0.0
        u_macro[:, :, -1, :] = 0.0
        u_macro[:, :, :, 0] = 0.0
        u_macro[:, :, :, -1] = 0.0

        # Layer 2 Brown-Conrady lens head: zero-mean radial-moment pool -> (B, 2)
        # Centered r^2 weighting extracts radial structure even after zero-mean backbone
        # centering while remaining strictly linear in the O(48) key rotation Q_u^(2).
        fh, fw = rot_l2.shape[-2], rot_l2.shape[-1]
        ry = np.linspace(-1.0, 1.0, fh, dtype=np.float64)
        rx = np.linspace(-1.0, 1.0, fw, dtype=np.float64)
        r2 = ry[:, None] ** 2 + rx[None, :] ** 2
        w_rad = r2 - float(np.mean(r2))
        w_rms = float(np.sqrt(np.mean(w_rad * w_rad)))
        if w_rms <= 1e-12:
            # Degenerate 2x2 or 1x1 latent grid where r^2 is constant: fall back to linear gradient
            w_rad = ry[:, None] + rx[None, :]
            w_rad = w_rad - float(np.mean(w_rad))
            w_rms = float(np.sqrt(np.mean(w_rad * w_rad)))
        if w_rms > 1e-12:
            w_rad = w_rad / w_rms
        global_l2 = np.mean(rot_l2 * w_rad[None, None, :, :], axis=(-2, -1))
        k_raw = global_l2 @ self.head_lens_w.T + self.head_lens_b[None, :]
        return u_spec_rg, u_spec_by, u_macro, k_raw, psi_l2

    def forward(
        self,
        x0: ArrayLike,
        e_tsem: ArrayLike,
        e_pu: ArrayLike,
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
