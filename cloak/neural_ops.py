"""Neural operator, conditioning, normalization, and attention primitives.

Implements verified formulas:
- 10: Bounded derivatives of a scaled hyperbolic tangent b(z) = tanh((z - r)/s)
- 21: Tucker-factorized 2D Fourier Neural Operator (FNO)
- 31: Feature-wise Linear Modulation (FiLM)
- 38: Adaptive Instance Normalization (AdaIN)
- 41: TOPIQ full-reference cross-scale attention fusion score
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable
import numpy as np
from numpy.typing import ArrayLike, NDArray


def bounded_tanh(z: ArrayLike, *, r: float = 0.0, s: float = 1.0) -> NDArray[np.float64]:
    """Evaluate b(z) = tanh((z - r) / s) (Formula 10)."""
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError(f"Scale s must be finite and strictly positive, got {s}")
    return np.tanh((np.asarray(z, dtype=np.float64) - r) / s)


def bounded_tanh_grad(z: ArrayLike, *, r: float = 0.0, s: float = 1.0) -> NDArray[np.float64]:
    """Evaluate exact first derivative b'(z) = (1 - b(z)^2) / s (Formula 10)."""
    b = bounded_tanh(z, r=r, s=s)
    return (1.0 - b * b) / s


def bounded_tanh_hess(z: ArrayLike, *, r: float = 0.0, s: float = 1.0) -> NDArray[np.float64]:
    """Evaluate exact second derivative b''(z) = -2 b(z) (1 - b(z)^2) / s^2 (Formula 10)."""
    b = bounded_tanh(z, r=r, s=s)
    return -2.0 * b * (1.0 - b * b) / (s * s)


def bounded_tanh_lipschitz_bounds(s: float = 1.0) -> tuple[float, float]:
    """Return global Lipschitz bounds (Lip(b), Lip(b')) = (1/s, 4/(3 sqrt(3) s^2)) (Formula 10)."""
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError(f"Scale s must be finite and strictly positive, got {s}")
    return 1.0 / s, 4.0 / (3.0 * math.sqrt(3.0) * s * s)


def tucker_reconstruct(
    core: ArrayLike,
    u1: ArrayLike,
    u2: ArrayLike,
    u3: ArrayLike,
    u4: ArrayLike,
) -> NDArray[np.complex128]:
    """Contract 4-way Tucker core G with factors U^(1..4) to form R_{o,i,k1,k2} (Formula 21)."""
    g = np.asarray(core, dtype=np.complex128)
    f1 = np.asarray(u1, dtype=np.complex128)
    f2 = np.asarray(u2, dtype=np.complex128)
    f3 = np.asarray(u3, dtype=np.complex128)
    f4 = np.asarray(u4, dtype=np.complex128)
    if g.ndim != 4:
        raise ValueError(f"Expected 4D core tensor G, got shape {g.shape}")
    for idx, (f, r) in enumerate([(f1, g.shape[0]), (f2, g.shape[1]), (f3, g.shape[2]), (f4, g.shape[3])], start=1):
        if f.ndim != 2 or f.shape[1] != r:
            raise ValueError(f"Factor U^({idx}) shape {f.shape} incompatible with core rank {r}")
    return np.einsum("abcd,oa,ib,kc,ld->oikl", g, f1, f2, f3, f4, optimize=True)


def tucker_parameter_counts(
    shape: tuple[int, int, int, int], ranks: tuple[int, int, int, int]
) -> tuple[int, int, float]:
    """Compute dense vs Tucker complex entry counts and compression ratio (Formula 21)."""
    if len(shape) != 4 or len(ranks) != 4:
        raise ValueError("shape and ranks must each be 4-tuples.")
    if any(n <= 0 for n in shape) or any(r <= 0 for r in ranks):
        raise ValueError("All axis lengths and Tucker ranks must be positive integers.")
    dense = math.prod(shape)
    tucker = math.prod(ranks) + sum(n * r for n, r in zip(shape, ranks))
    return dense, tucker, dense / tucker


class TuckerFNO2dLayer:
    """Real-output 2D Fourier Neural Operator layer with Tucker-factorized spectral weights (Formula 21).

    Uses real 2D FFT (rfft2 / irfft2) so conjugate symmetry is automatically satisfied
    for real inputs and outputs. Retains low-frequency modes:
      k1 in [0..modes_h-1] (top block) and [-modes_h..-1] (bottom block),
      k2 in [0..modes_w-1].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes_h: int,
        modes_w: int,
        ranks: tuple[int, int, int, int],
        *,
        activation: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if in_channels <= 0 or out_channels <= 0 or modes_h <= 0 or modes_w <= 0:
            raise ValueError("Channels and retained mode counts must be positive.")
        if len(ranks) != 4 or any(r <= 0 for r in ranks):
            raise ValueError(f"ranks must be a 4-tuple of positive integers, got {ranks}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_h = modes_h
        self.modes_w = modes_w
        self.ranks = ranks
        self.activation = activation if activation is not None else (lambda x: np.maximum(0.0, x))

        gen = rng if rng is not None else np.random.default_rng(0)
        scale_c = 1.0 / math.sqrt(in_channels * out_channels)
        r1, r2, r3, r4 = ranks

        def _rand_complex(shp: tuple[int, ...], s: float) -> NDArray[np.complex128]:
            return (gen.standard_normal(shp) + 1j * gen.standard_normal(shp)) * s

        # Top-half and bottom-half k1 blocks for rfft2 spectral convolution
        self.core_pos = _rand_complex((r1, r2, r3, r4), scale_c)
        self.u1_pos = _rand_complex((out_channels, r1), 1.0 / math.sqrt(r1))
        self.u2_pos = _rand_complex((in_channels, r2), 1.0 / math.sqrt(r2))
        self.u3_pos = _rand_complex((modes_h, r3), 1.0 / math.sqrt(r3))
        self.u4_pos = _rand_complex((modes_w, r4), 1.0 / math.sqrt(r4))

        self.core_neg = _rand_complex((r1, r2, r3, r4), scale_c)
        self.u1_neg = _rand_complex((out_channels, r1), 1.0 / math.sqrt(r1))
        self.u2_neg = _rand_complex((in_channels, r2), 1.0 / math.sqrt(r2))
        self.u3_neg = _rand_complex((modes_h, r3), 1.0 / math.sqrt(r3))
        self.u4_neg = _rand_complex((modes_w, r4), 1.0 / math.sqrt(r4))

        # Pointwise channel mixing B and bias b
        self.b_mix = gen.standard_normal((out_channels, in_channels)) / math.sqrt(in_channels)
        self.bias = np.zeros(out_channels, dtype=np.float64)

    @staticmethod
    def _tucker_spectral_mul(
        u_hat_block: NDArray[np.complex128],
        core: NDArray[np.complex128],
        u1: NDArray[np.complex128],
        u2: NDArray[np.complex128],
        u3: NDArray[np.complex128],
        u4: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        """Apply Tucker-factorized multiplier to u_hat_block (..., C_in, m1, m2) without dense R."""
        lead = u_hat_block.shape[:-3]
        c_in, m1, m2 = u_hat_block.shape[-3:]
        r1, r2, r3, r4 = core.shape
        c_out = u1.shape[0]
        # Project input channels via BLAS ZGEMM: (r2, C_in) @ (..., C_in, m1*m2)
        u_flat = u_hat_block.reshape(-1, c_in, m1 * m2)
        t1 = np.matmul(u2.T[None, :, :], u_flat).reshape(-1, r2, m1, m2)
        # Contract core with spatial factors: (r1, r2, r3, r4) x (m1, r3) x (m2, r4) -> (r1, r2, m1, m2)
        c_k = np.matmul(core.reshape(r1 * r2 * r3, r4), u4.T).reshape(r1 * r2, r3, m2)
        core_kl = np.matmul(u3[None, :, :], c_k).reshape(r1, r2, m1, m2)
        # Multiply in core space across (m1, m2): (B, r2, m1, m2) x (r1, r2, m1, m2) -> (B, r1, m1, m2)
        t2 = np.einsum("nbkl,abkl->nakl", t1, core_kl, optimize=True)
        # Expand output channels via BLAS ZGEMM: (C_out, r1) @ (B, r1, m1*m2)
        out = np.matmul(u1[None, :, :], t2.reshape(-1, r1, m1 * m2))
        return out.reshape(lead + (c_out, m1, m2))

    @staticmethod
    def _enforce_rfft2_hermitian(
        spec: NDArray[np.complex128], h: int, w: int
    ) -> NDArray[np.complex128]:
        """Enforce exact Hermitian symmetry on self-conjugate rfft2 columns (k2=0, and k2=w/2 if even)."""
        out = spec.copy()
        self_conj_cols = [0] + ([w // 2] if (w % 2 == 0 and spec.shape[-1] > w // 2) else [])
        for col in self_conj_cols:
            out[..., 0, col] = out[..., 0, col].real
            if h % 2 == 0:
                out[..., h // 2, col] = out[..., h // 2, col].real
                half = h // 2 - 1
            else:
                half = h // 2
            if half > 0:
                pos = out[..., 1 : 1 + half, col]
                neg = out[..., h - 1 : h - 1 - half : -1, col]
                sym = 0.5 * (pos + np.conj(neg))
                out[..., 1 : 1 + half, col] = sym
                out[..., h - 1 : h - 1 - half : -1, col] = np.conj(sym)
        return out

    def spectral_forward(self, u: ArrayLike) -> NDArray[np.complex128]:
        """Compute Hermitian-symmetric retained rfft2 spectrum y_hat for real input (..., C_in, H, W)."""
        arr = np.asarray(u, dtype=np.float64)
        if arr.ndim < 3 or arr.shape[-3] != self.in_channels:
            raise ValueError(f"Expected shape (..., {self.in_channels}, H, W), got {arr.shape}")
        h, w = arr.shape[-2], arr.shape[-1]
        if 2 * self.modes_h > h or self.modes_w > (w // 2 + 1):
            raise ValueError(
                f"Retained modes ({self.modes_h}, {self.modes_w}) exceed rfft2 grid for ({h}, {w})."
            )

        u_hat = np.fft.rfft2(arr, axes=(-2, -1))
        y_hat = np.zeros(
            arr.shape[:-3] + (self.out_channels, h, w // 2 + 1),
            dtype=np.complex128,
        )

        m1, m2 = self.modes_h, self.modes_w
        y_hat[..., :m1, :m2] = self._tucker_spectral_mul(
            u_hat[..., :m1, :m2],
            self.core_pos,
            self.u1_pos,
            self.u2_pos,
            self.u3_pos,
            self.u4_pos,
        )
        y_hat[..., -m1:, :m2] = self._tucker_spectral_mul(
            u_hat[..., -m1:, :m2],
            self.core_neg,
            self.u1_neg,
            self.u2_neg,
            self.u3_neg,
            self.u4_neg,
        )
        return self._enforce_rfft2_hermitian(y_hat, h, w)

    def forward(self, u: ArrayLike) -> NDArray[np.float64]:
        """Apply u_next = sigma(B u + F^{-1}(y_hat) + b) to real input (..., C_in, H, W)."""
        arr = np.asarray(u, dtype=np.float64)
        y_hat = self.spectral_forward(arr)
        h, w = arr.shape[-2], arr.shape[-1]
        spatial_spec = np.fft.irfft2(y_hat, s=(h, w), axes=(-2, -1))
        lead = arr.shape[:-3]
        local_mix = np.matmul(
            self.b_mix[None, :, :], arr.reshape(-1, self.in_channels, h * w)
        ).reshape(lead + (self.out_channels, h, w))
        bias_shape = (1,) * (arr.ndim - 3) + (self.out_channels, 1, 1)
        pre_act = local_mix + spatial_spec + self.bias.reshape(bias_shape)
        return self.activation(pre_act)


def film_modulate(
    u: ArrayLike, a: ArrayLike, b: ArrayLike, *, channel_axis: int = -3
) -> NDArray[np.float64]:
    """Apply Feature-wise Linear Modulation FiLM(u | z)_c(p) = a_c(z) u_c(p) + b_c(z) (Formula 31)."""
    feat = np.asarray(u, dtype=np.float64)
    scale = np.asarray(a, dtype=np.float64)
    shift = np.asarray(b, dtype=np.float64)

    c_ax = channel_axis % feat.ndim
    c_dim = feat.shape[c_ax]
    if scale.shape != shift.shape or scale.shape[-1] != c_dim:
        raise ValueError(
            f"a {scale.shape} and b {shift.shape} must match with trailing channel dim {c_dim}"
        )

    # Expand trailing spatial axes after channel axis
    n_spatial = feat.ndim - 1 - c_ax
    expand = (1,) * n_spatial
    scale_b = scale.reshape(scale.shape + expand)
    shift_b = shift.reshape(shift.shape + expand)
    return scale_b * feat + shift_b


def adain(
    x: ArrayLike,
    y: ArrayLike,
    *,
    eps: float = 0.0,
    weights: ArrayLike | None = None,
    spatial_axes: tuple[int, ...] = (-2, -1),
) -> NDArray[np.float64]:
    """Apply Adaptive Instance Normalization z(p) = mu_y + (sigma_y / sigma_x)(x(p) - mu_x) (Formula 38).

    Args:
        x: Content feature map, e.g. (..., C, H, W).
        y: Style reference feature map with matching channel dimension.
        eps: Non-negative variance stabilizer; sigma_x^safe = sqrt(sigma_x^2 + eps).
        weights: Optional nonnegative spatial weights matching spatial axes of x (normalized to 1).
        spatial_axes: Axes over which spatial mean and std are computed.
    """
    if eps < 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be finite and non-negative, got {eps}")

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    axes_x = tuple(ax % x_arr.ndim for ax in spatial_axes)
    axes_y = tuple(ax % y_arr.ndim for ax in spatial_axes)

    if weights is None:
        mu_x = np.mean(x_arr, axis=axes_x, keepdims=True)
        var_x = np.mean((x_arr - mu_x) ** 2, axis=axes_x, keepdims=True)
        mu_y = np.mean(y_arr, axis=axes_y, keepdims=True)
        var_y = np.mean((y_arr - mu_y) ** 2, axis=axes_y, keepdims=True)
    else:
        w = np.asarray(weights, dtype=np.float64)
        expected_x_spatial = tuple(x_arr.shape[ax] for ax in axes_x)
        expected_y_spatial = tuple(y_arr.shape[ax] for ax in axes_y)
        if w.shape != expected_x_spatial or w.shape != expected_y_spatial:
            raise ValueError(
                f"weights shape {w.shape} must match spatial shapes of x {expected_x_spatial} "
                f"and y {expected_y_spatial}."
            )
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("Spatial weights must be finite and non-negative.")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("Sum of spatial weights must be strictly positive.")
        w_norm = w / w_sum
        # Reshape weights to broadcast onto spatial axes
        w_shape_x = [1] * x_arr.ndim
        for i, ax in enumerate(axes_x):
            w_shape_x[ax] = w_norm.shape[i]
        wx = w_norm.reshape(w_shape_x)
        mu_x = np.sum(wx * x_arr, axis=axes_x, keepdims=True)
        var_x = np.sum(wx * (x_arr - mu_x) ** 2, axis=axes_x, keepdims=True)

        w_shape_y = [1] * y_arr.ndim
        for i, ax in enumerate(axes_y):
            w_shape_y[ax] = w_norm.shape[i]
        wy = w_norm.reshape(w_shape_y)
        mu_y = np.sum(wy * y_arr, axis=axes_y, keepdims=True)
        var_y = np.sum(wy * (y_arr - mu_y) ** 2, axis=axes_y, keepdims=True)

    sigma_x_safe = np.sqrt(var_x + eps)
    if np.any(sigma_x_safe == 0.0):
        raise ValueError("Zero spatial standard deviation sigma_x encountered with eps=0.")
    sigma_y = np.sqrt(var_y)
    return mu_y + (sigma_y / sigma_x_safe) * (x_arr - mu_x)


def _sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_neg = np.exp(arr[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _softmax_rows(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


@dataclass(frozen=True)
class TOPIQScaleParams:
    """Parameters for a single TOPIQ feature scale i (Formula 41)."""

    # Bottleneck phi_i: C_i -> 3*C_i (applied pointwise on Delta_i)
    phi_w: NDArray[np.float64]  # (3*C_i, C_i)
    phi_b: NDArray[np.float64]  # (3*C_i,)
    # Projection inside P_i: 3*C_i -> d_model
    proj_w: NDArray[np.float64]  # (d_model, 3*C_i)
    proj_b: NDArray[np.float64]  # (d_model,)
    # Self-attention weights on G_i + Pi
    sa_wq: NDArray[np.float64]  # (d_model, d_k)
    sa_wk: NDArray[np.float64]  # (d_model, d_k)
    sa_wv: NDArray[np.float64]  # (d_model, d_model)
    # Cross-attention weights (unused at coarsest scale n)
    ca_wq: NDArray[np.float64]  # (d_model, d_k)
    ca_wk: NDArray[np.float64]  # (d_model, d_k)
    ca_wv: NDArray[np.float64]  # (d_model, d_model)


@dataclass(frozen=True)
class TOPIQParams:
    """Full parameter bundle for TOPIQ cross-scale fusion (Formula 41)."""

    token_grid: tuple[int, int]  # (Gh, Gw), N = Gh * Gw
    pos_embed: NDArray[np.float64]  # (N, d_model)
    scales: tuple[TOPIQScaleParams, ...]  # ordered fine -> coarse (index 0 is scale 1, -1 is scale n)
    final_sa_wq: NDArray[np.float64]  # (d_model, d_k)
    final_sa_wk: NDArray[np.float64]  # (d_model, d_k)
    final_sa_wv: NDArray[np.float64]  # (d_model, d_model)
    mlp_w1: NDArray[np.float64]  # (d_hidden, d_model)
    mlp_b1: NDArray[np.float64]  # (d_hidden,)
    mlp_w2: NDArray[np.float64]  # (1, d_hidden)
    mlp_b2: NDArray[np.float64]  # (1,)


def init_topiq_params(
    scale_channels: tuple[int, ...],
    token_grid: tuple[int, int],
    d_model: int = 16,
    d_k: int = 8,
    d_hidden: int = 16,
    *,
    rng: np.random.Generator | None = None,
) -> TOPIQParams:
    """Create deterministic random TOPIQ parameters for testing and prototyping (Formula 41)."""
    gen = rng if rng is not None else np.random.default_rng(42)
    gh, gw = token_grid
    n_tokens = gh * gw
    scales: list[TOPIQScaleParams] = []
    for c_i in scale_channels:
        scales.append(
            TOPIQScaleParams(
                phi_w=gen.standard_normal((3 * c_i, c_i)) / math.sqrt(c_i),
                phi_b=np.zeros(3 * c_i, dtype=np.float64),
                proj_w=gen.standard_normal((d_model, 3 * c_i)) / math.sqrt(3 * c_i),
                proj_b=np.zeros(d_model, dtype=np.float64),
                sa_wq=gen.standard_normal((d_model, d_k)) / math.sqrt(d_model),
                sa_wk=gen.standard_normal((d_model, d_k)) / math.sqrt(d_model),
                sa_wv=gen.standard_normal((d_model, d_model)) / math.sqrt(d_model),
                ca_wq=gen.standard_normal((d_model, d_k)) / math.sqrt(d_model),
                ca_wk=gen.standard_normal((d_model, d_k)) / math.sqrt(d_model),
                ca_wv=gen.standard_normal((d_model, d_model)) / math.sqrt(d_model),
            )
        )
    return TOPIQParams(
        token_grid=token_grid,
        pos_embed=gen.standard_normal((n_tokens, d_model)) * 0.1,
        scales=tuple(scales),
        final_sa_wq=gen.standard_normal((d_model, d_k)) / math.sqrt(d_model),
        final_sa_wk=gen.standard_normal((d_model, d_k)) / math.sqrt(d_model),
        final_sa_wv=gen.standard_normal((d_model, d_model)) / math.sqrt(d_model),
        mlp_w1=gen.standard_normal((d_hidden, d_model)) / math.sqrt(d_model),
        mlp_b1=np.zeros(d_hidden, dtype=np.float64),
        mlp_w2=gen.standard_normal((1, d_hidden)) / math.sqrt(d_hidden),
        mlp_b2=np.zeros(1, dtype=np.float64),
    )


def _adaptive_avg_pool2d(feat: NDArray[np.float64], target_hw: tuple[int, int]) -> NDArray[np.float64]:
    """Adaptive spatial average pool (C, H, W) -> (C, Gh, Gw)."""
    c, h, w = feat.shape
    gh, gw = target_hw
    out = np.empty((c, gh, gw), dtype=np.float64)
    for ih in range(gh):
        h0 = (ih * h) // gh
        h1 = max(h0 + 1, ((ih + 1) * h) // gh)
        for iw in range(gw):
            w0 = (iw * w) // gw
            w1 = max(w0 + 1, ((iw + 1) * w) // gw)
            out[:, ih, iw] = np.mean(feat[:, h0:h1, w0:w1], axis=(1, 2))
    return out


def _residual_self_attention(
    x: NDArray[np.float64],
    wq: NDArray[np.float64],
    wk: NDArray[np.float64],
    wv: NDArray[np.float64],
) -> NDArray[np.float64]:
    q = x @ wq
    k = x @ wk
    v = x @ wv
    d_k = q.shape[-1]
    attn = _softmax_rows((q @ k.T) / math.sqrt(d_k))
    return x + attn @ v


def topiq_cross_scale_fusion(
    ref_feats: list[ArrayLike] | tuple[ArrayLike, ...],
    dist_feats: list[ArrayLike] | tuple[ArrayLike, ...],
    params: TOPIQParams,
) -> float:
    """Evaluate TOPIQ full-reference cross-scale quality score y_hat (Formula 41).

    Args:
        ref_feats: Multi-scale reference feature maps [(C_1, H_1, W_1), ..., (C_n, H_n, W_n)].
        dist_feats: Multi-scale distorted feature maps with identical shapes.
        params: TOPIQParams matching the number of scales and channels.

    Returns:
        Scalar predicted quality score y_hat.
    """
    n_scales = len(params.scales)
    if len(ref_feats) != n_scales or len(dist_feats) != n_scales or n_scales == 0:
        raise ValueError("ref_feats and dist_feats must match the non-empty scales in params.")

    u_tokens: list[NDArray[np.float64]] = []
    for f_r_raw, f_d_raw, sp in zip(ref_feats, dist_feats, params.scales):
        f_r = np.asarray(f_r_raw, dtype=np.float64)
        f_d = np.asarray(f_d_raw, dtype=np.float64)
        if f_r.shape != f_d.shape or f_r.ndim != 3:
            raise ValueError(f"Expected matching 3D (C, H, W) maps, got {f_r.shape} vs {f_d.shape}")

        delta = np.abs(f_d - f_r)
        # Gate: sigma(phi_i(Delta_i)) * (F_d (+) F_r (+) Delta_i)
        concat = np.concatenate([f_d, f_r, delta], axis=0)  # (3C, H, W)
        gate_logits = np.einsum("kc,chw->khw", sp.phi_w, delta) + sp.phi_b[:, None, None]
        gated = _sigmoid(gate_logits) * concat

        # Spatial average pooling + linear dimension reduction P_i
        pooled = _adaptive_avg_pool2d(gated, params.token_grid)  # (3C, Gh, Gw)
        tokens_3c = pooled.reshape(pooled.shape[0], -1).T  # (N, 3C)
        g_i = tokens_3c @ sp.proj_w.T + sp.proj_b[None, :]  # (N, d_model)

        # U_i = SA(G_i + Pi)
        u_i = _residual_self_attention(g_i + params.pos_embed, sp.sa_wq, sp.sa_wk, sp.sa_wv)
        u_tokens.append(u_i)

    # Coarse-to-fine residual cross-attention: H_n = U_n, H_i = H_{i+1} + softmax(Q_i K_i^T / sqrt(d_k)) V_i
    h_curr = u_tokens[-1]
    for idx in range(n_scales - 2, -1, -1):
        sp = params.scales[idx]
        q_i = h_curr @ sp.ca_wq
        k_i = u_tokens[idx] @ sp.ca_wk
        v_i = u_tokens[idx] @ sp.ca_wv
        d_k = q_i.shape[-1]
        attn = _softmax_rows((q_i @ k_i.T) / math.sqrt(d_k))
        h_curr = h_curr + attn @ v_i

    # Final SA, AvgPool, and MLP regressor
    h_final = _residual_self_attention(
        h_curr, params.final_sa_wq, params.final_sa_wk, params.final_sa_wv
    )
    pooled_vec = np.mean(h_final, axis=0)
    hidden = np.maximum(0.0, params.mlp_w1 @ pooled_vec + params.mlp_b1)
    y_hat = float((params.mlp_w2 @ hidden + params.mlp_b2)[0])
    return y_hat
