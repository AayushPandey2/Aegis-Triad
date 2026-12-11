"""Differentiable PyTorch neural operator, conditioning, normalization, and attention primitives.

Ports verified Phase 1 formulas from ``cloak.neural_ops``:
- 10: Bounded derivatives of a scaled hyperbolic tangent b(z) = tanh((z - r)/s)
- 21: Tucker-factorized 2D Fourier Neural Operator (FNO)
- 31: Feature-wise Linear Modulation (FiLM)
- 38: Adaptive Instance Normalization (AdaIN)
- 41: TOPIQ full-reference cross-scale attention fusion score
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

_NP_DTYPE_MAP: dict[np.dtype[Any], torch.dtype] = {
    np.dtype(np.float16): torch.float16,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float64,
    np.dtype(np.complex64): torch.complex64,
    np.dtype(np.complex128): torch.complex128,
}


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
                raise ValueError(
                    f"All input tensors must reside on the same device, got {dev} and {other}."
                )
    else:
        dev = torch.device("cpu")

    np_dtypes: list[torch.dtype] = []
    has_py_complex = False
    for item in items:
        if isinstance(item, np.ndarray) and item.dtype in _NP_DTYPE_MAP:
            np_dtypes.append(_NP_DTYPE_MAP[item.dtype])
        elif isinstance(item, complex):
            has_py_complex = True

    all_dtypes = tensor_dtypes + np_dtypes
    if all_dtypes:
        dtype = all_dtypes[0]
        for other_dt in all_dtypes[1:]:
            dtype = torch.promote_types(dtype, other_dt)
        if has_py_complex and not dtype.is_complex:
            return (torch.complex128 if dtype == torch.float64 else torch.complex64), dev
        return dtype, dev

    if has_py_complex:
        return torch.complex128, dev
    return torch.float64, dev


def _as_tensor(x: Any, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(dtype=dtype, device=device)
    return torch.as_tensor(x, dtype=dtype, device=device)


def _safe_sqrt(u: Tensor) -> Tensor:
    pos = u > 0.0
    su = torch.where(pos, u, torch.ones_like(u))
    return torch.where(pos, torch.sqrt(su), torch.zeros_like(u))


def bounded_tanh(z: Any, *, r: float = 0.0, s: float = 1.0) -> Tensor:
    """Evaluate b(z) = tanh((z - r) / s) (Formula 10)."""
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError(f"Scale s must be finite and strictly positive, got {s}")
    dtype, device = _infer_dtype_device(z)
    arr = _as_tensor(z, dtype=dtype, device=device)
    return torch.tanh((arr - r) / s)


def bounded_tanh_grad(z: Any, *, r: float = 0.0, s: float = 1.0) -> Tensor:
    """Evaluate exact first derivative b'(z) = (1 - b(z)^2) / s (Formula 10)."""
    b = bounded_tanh(z, r=r, s=s)
    return (1.0 - b * b) / s


def bounded_tanh_hess(z: Any, *, r: float = 0.0, s: float = 1.0) -> Tensor:
    """Evaluate exact second derivative b''(z) = -2 b(z) (1 - b(z)^2) / s^2 (Formula 10)."""
    b = bounded_tanh(z, r=r, s=s)
    return -2.0 * b * (1.0 - b * b) / (s * s)


def bounded_tanh_lipschitz_bounds(s: float = 1.0) -> tuple[float, float]:
    """Return global Lipschitz bounds (Lip(b), Lip(b')) = (1/s, 4/(3 sqrt(3) s^2)) (Formula 10)."""
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError(f"Scale s must be finite and strictly positive, got {s}")
    return 1.0 / s, 4.0 / (3.0 * math.sqrt(3.0) * s * s)


def tucker_reconstruct(
    core: Any,
    u1: Any,
    u2: Any,
    u3: Any,
    u4: Any,
) -> Tensor:
    """Contract 4-way Tucker core G with factors U^(1..4) to form R_{o,i,k1,k2} (Formula 21)."""
    dtype, device = _infer_dtype_device(core, u1, u2, u3, u4)
    g = _as_tensor(core, dtype=dtype, device=device)
    f1 = _as_tensor(u1, dtype=dtype, device=device)
    f2 = _as_tensor(u2, dtype=dtype, device=device)
    f3 = _as_tensor(u3, dtype=dtype, device=device)
    f4 = _as_tensor(u4, dtype=dtype, device=device)
    if g.ndim != 4:
        raise ValueError(f"Expected 4D core tensor G, got shape {tuple(g.shape)}")
    for idx, (f, r) in enumerate(
        [(f1, g.shape[0]), (f2, g.shape[1]), (f3, g.shape[2]), (f4, g.shape[3])], start=1
    ):
        if f.ndim != 2 or f.shape[1] != r:
            raise ValueError(
                f"Factor U^({idx}) shape {tuple(f.shape)} incompatible with core rank {r}"
            )
    return torch.einsum("abcd,oa,ib,kc,ld->oikl", g, f1, f2, f3, f4)


def tucker_parameter_counts(
    shape: tuple[int, int, int, int], ranks: tuple[int, int, int, int]
) -> tuple[int, int, float]:
    """Compute dense vs Tucker complex entry counts and compression ratio (Formula 21)."""
    if len(shape) != 4 or len(ranks) != 4:
        raise ValueError("shape and ranks must each be 4-tuples.")
    if any(n <= 0 for n in shape) or any(r <= 0 for r in ranks):
        raise ValueError("All axis lengths and Tucker ranks must be positive integers.")
    dense = math.prod(shape)
    tucker = math.prod(ranks) + sum(n * r for n, r in zip(shape, ranks, strict=True))
    return dense, tucker, dense / tucker


def _ri_to_complex(p_ri: Tensor) -> Tensor:
    p_f = p_ri.float() if p_ri.dtype in (torch.float16, torch.bfloat16) else p_ri
    return torch.complex(p_f[..., 0], p_f[..., 1])


class TuckerFNO2dLayer(nn.Module):
    """Differentiable 2D Fourier Neural Operator layer with Tucker-factorized spectral weights (Formula 21).

    Complex spectral weights are stored as real ``(..., 2)`` ``nn.Parameter`` tensors
    (with ``@property`` complex views) for full ``GradScaler``, ``.double()``,
    ``.to(torch.bfloat16)``, and ``gradcheck`` compatibility. ``spectral_forward`` and
    ``forward`` disable outer AMP autocast and run FFT operations in ``float32``/``complex64``
    (or ``float64``/``complex128`` for ``float64`` inputs), with adaptive mode clamping
    ``m1 = min(modes_h, h // 2)``, ``m2 = min(modes_w, w // 2 + 1)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes_h: int,
        modes_w: int,
        ranks: tuple[int, int, int, int],
        *,
        activation: Callable[[Tensor], Tensor] | nn.Module | None = None,
        rng: np.random.Generator | torch.Generator | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0 or modes_h <= 0 or modes_w <= 0:
            raise ValueError("Channels and retained mode counts must be positive.")
        if len(ranks) != 4 or any(r <= 0 for r in ranks):
            raise ValueError(f"ranks must be a 4-tuple of positive integers, got {ranks}")

        if dtype is None:
            real_dtype = torch.get_default_dtype()
        elif dtype == torch.complex64:
            real_dtype = torch.float32
        elif dtype == torch.complex128:
            real_dtype = torch.float64
        elif dtype.is_floating_point:
            real_dtype = dtype
        else:
            raise ValueError(f"Unsupported dtype for TuckerFNO2dLayer: {dtype}")

        dev = torch.device(device) if device is not None else torch.device("cpu")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_h = modes_h
        self.modes_w = modes_w
        self.ranks = ranks
        self.activation: Callable[[Tensor], Tensor] | nn.Module = (
            activation if activation is not None else nn.ReLU()
        )

        scale_c = 1.0 / math.sqrt(in_channels * out_channels)
        r1, r2, r3, r4 = ranks

        if isinstance(rng, torch.Generator):
            gen_dev = rng.device

            def _init_ri(shp: tuple[int, ...], s: float) -> nn.Parameter:
                re = torch.randn(shp, dtype=torch.float64, device=gen_dev, generator=rng) * s
                im = torch.randn(shp, dtype=torch.float64, device=gen_dev, generator=rng) * s
                ri = torch.stack([re, im], dim=-1).to(dtype=real_dtype, device=dev)
                return nn.Parameter(ri)

            def _init_b_mix() -> nn.Parameter:
                bm = torch.randn(
                    (out_channels, in_channels),
                    dtype=torch.float64,
                    device=gen_dev,
                    generator=rng,
                ) / math.sqrt(in_channels)
                return nn.Parameter(bm.to(dtype=real_dtype, device=dev))
        else:
            np_gen = rng if rng is not None else np.random.default_rng(0)

            def _init_ri(shp: tuple[int, ...], s: float) -> nn.Parameter:
                re = np_gen.standard_normal(shp) * s
                im = np_gen.standard_normal(shp) * s
                ri = np.stack([re, im], axis=-1)
                return nn.Parameter(torch.as_tensor(ri, dtype=real_dtype, device=dev))

            def _init_b_mix() -> nn.Parameter:
                bm = np_gen.standard_normal((out_channels, in_channels)) / math.sqrt(in_channels)
                return nn.Parameter(torch.as_tensor(bm, dtype=real_dtype, device=dev))

        self.core_pos_ri = _init_ri((r1, r2, r3, r4), scale_c)
        self.u1_pos_ri = _init_ri((out_channels, r1), 1.0 / math.sqrt(r1))
        self.u2_pos_ri = _init_ri((in_channels, r2), 1.0 / math.sqrt(r2))
        self.u3_pos_ri = _init_ri((modes_h, r3), 1.0 / math.sqrt(r3))
        self.u4_pos_ri = _init_ri((modes_w, r4), 1.0 / math.sqrt(r4))

        self.core_neg_ri = _init_ri((r1, r2, r3, r4), scale_c)
        self.u1_neg_ri = _init_ri((out_channels, r1), 1.0 / math.sqrt(r1))
        self.u2_neg_ri = _init_ri((in_channels, r2), 1.0 / math.sqrt(r2))
        self.u3_neg_ri = _init_ri((modes_h, r3), 1.0 / math.sqrt(r3))
        self.u4_neg_ri = _init_ri((modes_w, r4), 1.0 / math.sqrt(r4))

        self.b_mix = _init_b_mix()
        self.bias = nn.Parameter(torch.zeros(out_channels, dtype=real_dtype, device=dev))

    @property
    def core_pos(self) -> Tensor:
        return _ri_to_complex(self.core_pos_ri)

    @property
    def u1_pos(self) -> Tensor:
        return _ri_to_complex(self.u1_pos_ri)

    @property
    def u2_pos(self) -> Tensor:
        return _ri_to_complex(self.u2_pos_ri)

    @property
    def u3_pos(self) -> Tensor:
        return _ri_to_complex(self.u3_pos_ri)

    @property
    def u4_pos(self) -> Tensor:
        return _ri_to_complex(self.u4_pos_ri)

    @property
    def core_neg(self) -> Tensor:
        return _ri_to_complex(self.core_neg_ri)

    @property
    def u1_neg(self) -> Tensor:
        return _ri_to_complex(self.u1_neg_ri)

    @property
    def u2_neg(self) -> Tensor:
        return _ri_to_complex(self.u2_neg_ri)

    @property
    def u3_neg(self) -> Tensor:
        return _ri_to_complex(self.u3_neg_ri)

    @property
    def u4_neg(self) -> Tensor:
        return _ri_to_complex(self.u4_neg_ri)

    @staticmethod
    def _tucker_spectral_mul(
        u_hat_block: Tensor,
        core: Tensor,
        u1: Tensor,
        u2: Tensor,
        u3: Tensor,
        u4: Tensor,
    ) -> Tensor:
        """Apply Tucker-factorized multiplier to u_hat_block (..., C_in, m1, m2) without dense R."""
        lead = u_hat_block.shape[:-3]
        c_in, m1, m2 = u_hat_block.shape[-3:]
        r1, r2, r3, r4 = core.shape
        c_out = u1.shape[0]

        u_flat = u_hat_block.reshape(-1, c_in, m1 * m2)
        t1 = torch.matmul(u2.transpose(0, 1).unsqueeze(0), u_flat).reshape(-1, r2, m1, m2)
        c_k = torch.matmul(core.reshape(r1 * r2 * r3, r4), u4.transpose(0, 1)).reshape(
            r1 * r2, r3, m2
        )
        core_kl = torch.matmul(u3.unsqueeze(0), c_k).reshape(r1, r2, m1, m2)
        t2 = torch.einsum("nbkl,abkl->nakl", t1, core_kl)
        out = torch.matmul(u1.unsqueeze(0), t2.reshape(-1, r1, m1 * m2))
        return out.reshape(*lead, c_out, m1, m2)

    @staticmethod
    def _enforce_rfft2_hermitian(spec: Tensor, h: int, w: int) -> Tensor:
        """Enforce exact Hermitian symmetry on self-conjugate rfft2 columns functionally."""

        def _sym_column(col_vec: Tensor) -> Tensor:
            dc = torch.complex(col_vec[..., :1].real, torch.zeros_like(col_vec[..., :1].real))
            if h % 2 == 0:
                nyq = torch.complex(
                    col_vec[..., h // 2 : h // 2 + 1].real,
                    torch.zeros_like(col_vec[..., h // 2 : h // 2 + 1].real),
                )
                half = h // 2 - 1
                if half > 0:
                    pos = col_vec[..., 1 : 1 + half]
                    neg = torch.flip(col_vec[..., h - half : h], dims=(-1,))
                    sym = 0.5 * (pos + torch.conj(neg))
                    return torch.cat(
                        [dc, sym, nyq, torch.conj(torch.flip(sym, dims=(-1,)))], dim=-1
                    )
                return torch.cat([dc, nyq], dim=-1)
            half = h // 2
            if half > 0:
                pos = col_vec[..., 1 : 1 + half]
                neg = torch.flip(col_vec[..., h - half : h], dims=(-1,))
                sym = 0.5 * (pos + torch.conj(neg))
                return torch.cat([dc, sym, torch.conj(torch.flip(sym, dims=(-1,)))], dim=-1)
            return dc

        col0 = _sym_column(spec[..., :, 0]).unsqueeze(-1)
        has_nyq_col = w % 2 == 0 and spec.shape[-1] > w // 2
        if has_nyq_col:
            nyq_idx = w // 2
            col_nyq = _sym_column(spec[..., :, nyq_idx]).unsqueeze(-1)
            parts = [col0]
            if nyq_idx > 1:
                parts.append(spec[..., 1:nyq_idx])
            parts.append(col_nyq)
            if spec.shape[-1] > nyq_idx + 1:
                parts.append(spec[..., nyq_idx + 1 :])
            return torch.cat(parts, dim=-1)

        if spec.shape[-1] > 1:
            return torch.cat([col0, spec[..., 1:]], dim=-1)
        return col0

    def _prepare_input(self, u: Any) -> Tensor:
        dev = self.b_mix.device
        if isinstance(u, Tensor):
            if u.device != dev:
                raise ValueError(
                    f"Input tensor device {u.device} does not match layer device {dev}."
                )
            u_t = u if u.is_floating_point() else u.to(dtype=self.b_mix.dtype)
        else:
            dt, _ = _infer_dtype_device(u)
            if dt.is_complex:
                raise ValueError("TuckerFNO2dLayer expects real-valued spatial input.")
            u_t = _as_tensor(u, dtype=dt, device=dev)
        if u_t.ndim < 3 or u_t.shape[-3] != self.in_channels:
            raise ValueError(
                f"Expected shape (..., {self.in_channels}, H, W), got {tuple(u_t.shape)}"
            )
        h, w = u_t.shape[-2], u_t.shape[-1]
        if h < 1 or w < 1:
            raise ValueError(f"Spatial dimensions H, W must be >= 1, got ({h}, {w})")
        return u_t

    def spectral_forward(self, u: Any) -> Tensor:
        """Compute Hermitian-symmetric retained rfft2 spectrum y_hat for real input (..., C_in, H, W)."""
        u_t = self._prepare_input(u)
        h, w = u_t.shape[-2], u_t.shape[-1]
        w_r = w // 2 + 1
        lead = u_t.shape[:-3]

        island_real = torch.float64 if u_t.dtype == torch.float64 else torch.float32
        island_complex = torch.complex128 if u_t.dtype == torch.float64 else torch.complex64

        with torch.amp.autocast(device_type=u_t.device.type, enabled=False):
            u_work = u_t.to(dtype=island_real)
            u_hat = torch.fft.rfft2(u_work, dim=(-2, -1))
            m1 = min(self.modes_h, h // 2)
            m2 = min(self.modes_w, w_r)

            if m1 == 0 or m2 == 0:
                return torch.zeros(
                    (*lead, self.out_channels, h, w_r),
                    dtype=island_complex,
                    device=u_work.device,
                )

            c_pos = self.core_pos.to(dtype=island_complex)
            u1_p = self.u1_pos.to(dtype=island_complex)
            u2_p = self.u2_pos.to(dtype=island_complex)
            u3_p = self.u3_pos[:m1, :].to(dtype=island_complex)
            u4_p = self.u4_pos[:m2, :].to(dtype=island_complex)

            c_neg = self.core_neg.to(dtype=island_complex)
            u1_n = self.u1_neg.to(dtype=island_complex)
            u2_n = self.u2_neg.to(dtype=island_complex)
            u3_n = self.u3_neg[:m1, :].to(dtype=island_complex)
            u4_n = self.u4_neg[:m2, :].to(dtype=island_complex)

            pos_out = self._tucker_spectral_mul(
                u_hat[..., :m1, :m2], c_pos, u1_p, u2_p, u3_p, u4_p
            )
            neg_out = self._tucker_spectral_mul(
                u_hat[..., h - m1 : h, :m2], c_neg, u1_n, u2_n, u3_n, u4_n
            )

            mid_rows = h - 2 * m1
            if mid_rows > 0:
                zero_mid = torch.zeros(
                    (*lead, self.out_channels, mid_rows, m2),
                    dtype=island_complex,
                    device=u_work.device,
                )
                left_block = torch.cat([pos_out, zero_mid, neg_out], dim=-2)
            else:
                left_block = torch.cat([pos_out, neg_out], dim=-2)

            if m2 < w_r:
                zero_right = torch.zeros(
                    (*lead, self.out_channels, h, w_r - m2),
                    dtype=island_complex,
                    device=u_work.device,
                )
                y_hat = torch.cat([left_block, zero_right], dim=-1)
            else:
                y_hat = left_block

            return self._enforce_rfft2_hermitian(y_hat, h, w)

    def forward(self, u: Any) -> Tensor:
        """Apply u_next = sigma(B u + F^{-1}(y_hat) + b) to real input (..., C_in, H, W)."""
        u_t = self._prepare_input(u)
        h, w = u_t.shape[-2], u_t.shape[-1]
        lead = u_t.shape[:-3]
        island_real = torch.float64 if u_t.dtype == torch.float64 else torch.float32

        with torch.amp.autocast(device_type=u_t.device.type, enabled=False):
            u_work = u_t.to(dtype=island_real)
            y_hat = self.spectral_forward(u_work)
            spatial_spec = torch.fft.irfft2(y_hat, s=(h, w), dim=(-2, -1))
            b_mix_w = self.b_mix.to(dtype=island_real, device=u_work.device)
            bias_w = self.bias.to(dtype=island_real, device=u_work.device)
            local_mix = torch.matmul(
                b_mix_w.unsqueeze(0), u_work.reshape(-1, self.in_channels, h * w)
            ).reshape(*lead, self.out_channels, h, w)
            bias_shape = (1,) * (u_work.ndim - 3) + (self.out_channels, 1, 1)
            pre_act = local_mix + spatial_spec + bias_w.reshape(bias_shape)
            return self.activation(pre_act)


def film_modulate(u: Any, a: Any, b: Any, *, channel_axis: int = -3) -> Tensor:
    """Apply Feature-wise Linear Modulation FiLM(u | z)_c(p) = a_c(z) u_c(p) + b_c(z) (Formula 31)."""
    dtype, device = _infer_dtype_device(u, a, b)
    feat = _as_tensor(u, dtype=dtype, device=device)
    scale = _as_tensor(a, dtype=dtype, device=device)
    shift = _as_tensor(b, dtype=dtype, device=device)
    if feat.ndim < 1:
        raise ValueError(f"Expected feature tensor with ndim >= 1, got {tuple(feat.shape)}")
    c_ax = channel_axis % feat.ndim
    c_dim = feat.shape[c_ax]
    if scale.ndim < 1 or scale.shape != shift.shape or scale.shape[-1] != c_dim:
        raise ValueError(
            f"a {tuple(scale.shape)} and b {tuple(shift.shape)} must match with trailing channel dim {c_dim}"
        )
    expand = (1,) * (feat.ndim - 1 - c_ax)
    scale_b = scale.reshape(scale.shape + expand)
    shift_b = shift.reshape(shift.shape + expand)
    return scale_b * feat + shift_b


def adain(
    x: Any,
    y: Any,
    *,
    eps: float = 0.0,
    weights: Any | None = None,
    spatial_axes: tuple[int, ...] = (-2, -1),
) -> Tensor:
    """Apply Adaptive Instance Normalization z(p) = mu_y + (sigma_y / sigma_x)(x(p) - mu_x) (Formula 38)."""
    if eps < 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be finite and non-negative, got {eps}")
    if len(spatial_axes) == 0:
        raise ValueError("spatial_axes must be non-empty.")

    items: list[Any] = [x, y]
    if weights is not None:
        items.append(weights)
    dtype, device = _infer_dtype_device(*items)
    x_t = _as_tensor(x, dtype=dtype, device=device)
    y_t = _as_tensor(y, dtype=dtype, device=device)
    if x_t.ndim < len(spatial_axes) or y_t.ndim < len(spatial_axes):
        raise ValueError(
            f"Input tensors must have at least {len(spatial_axes)} dims, got {x_t.ndim} and {y_t.ndim}"
        )

    work_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    x_w = x_t.to(dtype=work_dtype)
    y_w = y_t.to(dtype=work_dtype)

    axes_x = tuple(ax % x_w.ndim for ax in spatial_axes)
    axes_y = tuple(ax % y_w.ndim for ax in spatial_axes)
    if len(set(axes_x)) != len(axes_x) or len(set(axes_y)) != len(axes_y):
        raise ValueError(f"spatial_axes must refer to distinct dimensions, got {spatial_axes}")

    if weights is None:
        mu_x = torch.mean(x_w, dim=axes_x, keepdim=True)
        var_x = torch.mean((x_w - mu_x) ** 2, dim=axes_x, keepdim=True)
        mu_y = torch.mean(y_w, dim=axes_y, keepdim=True)
        var_y = torch.mean((y_w - mu_y) ** 2, dim=axes_y, keepdim=True)
    else:
        w = _as_tensor(weights, dtype=work_dtype, device=device)
        expected_x_spatial = tuple(x_w.shape[ax] for ax in axes_x)
        expected_y_spatial = tuple(y_w.shape[ax] for ax in axes_y)
        if w.shape != expected_x_spatial or w.shape != expected_y_spatial:
            raise ValueError(
                f"weights shape {tuple(w.shape)} must match spatial shapes of x {expected_x_spatial} "
                f"and y {expected_y_spatial}."
            )
        if not bool(torch.all(torch.isfinite(w)).item()) or bool(torch.any(w < 0.0).item()):
            raise ValueError("Spatial weights must be finite and non-negative.")
        w_sum = torch.sum(w)
        if float(w_sum.item()) <= 0.0:
            raise ValueError("Sum of spatial weights must be strictly positive.")
        w_norm = w / w_sum

        order_x = sorted(range(len(axes_x)), key=lambda i: axes_x[i])
        w_x = w_norm if order_x == list(range(len(axes_x))) else w_norm.permute(order_x)
        w_shape_x = [1] * x_w.ndim
        for i, ax in enumerate(axes_x):
            w_shape_x[ax] = w_norm.shape[i]
        wx = w_x.reshape(w_shape_x)
        mu_x = torch.sum(wx * x_w, dim=axes_x, keepdim=True)
        var_x = torch.sum(wx * (x_w - mu_x) ** 2, dim=axes_x, keepdim=True)

        order_y = sorted(range(len(axes_y)), key=lambda i: axes_y[i])
        w_y = w_norm if order_y == list(range(len(axes_y))) else w_norm.permute(order_y)
        w_shape_y = [1] * y_w.ndim
        for i, ax in enumerate(axes_y):
            w_shape_y[ax] = w_norm.shape[i]
        wy = w_y.reshape(w_shape_y)
        mu_y = torch.sum(wy * y_w, dim=axes_y, keepdim=True)
        var_y = torch.sum(wy * (y_w - mu_y) ** 2, dim=axes_y, keepdim=True)

    if eps == 0.0 and bool(torch.any(var_x <= 0.0).item()):
        raise ValueError("Zero spatial standard deviation sigma_x encountered with eps=0.")
    sigma_x_safe = torch.sqrt(var_x + eps)
    sigma_y = _safe_sqrt(var_y)
    out = mu_y + (sigma_y / sigma_x_safe) * (x_w - mu_x)
    return out.to(dtype=dtype)


@dataclass(frozen=True)
class TOPIQScaleParams:
    """Parameters for a single TOPIQ feature scale i (Formula 41)."""

    phi_w: Tensor  # (3*C_i, C_i)
    phi_b: Tensor  # (3*C_i,)
    proj_w: Tensor  # (d_model, 3*C_i)
    proj_b: Tensor  # (d_model,)
    sa_wq: Tensor  # (d_model, d_k)
    sa_wk: Tensor  # (d_model, d_k)
    sa_wv: Tensor  # (d_model, d_model)
    ca_wq: Tensor  # (d_model, d_k)
    ca_wk: Tensor  # (d_model, d_k)
    ca_wv: Tensor  # (d_model, d_model)


@dataclass(frozen=True)
class TOPIQParams:
    """Full parameter bundle for TOPIQ cross-scale fusion (Formula 41)."""

    token_grid: tuple[int, int]  # (Gh, Gw), N = Gh * Gw
    pos_embed: Tensor  # (N, d_model)
    scales: tuple[TOPIQScaleParams, ...]
    final_sa_wq: Tensor  # (d_model, d_k)
    final_sa_wk: Tensor  # (d_model, d_k)
    final_sa_wv: Tensor  # (d_model, d_model)
    mlp_w1: Tensor  # (d_hidden, d_model)
    mlp_b1: Tensor  # (d_hidden,)
    mlp_w2: Tensor  # (1, d_hidden)
    mlp_b2: Tensor  # (1,)


def init_topiq_params(
    scale_channels: tuple[int, ...],
    token_grid: tuple[int, int],
    d_model: int = 16,
    d_k: int = 8,
    d_hidden: int = 16,
    *,
    rng: np.random.Generator | torch.Generator | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> TOPIQParams:
    """Create deterministic random TOPIQ parameters for testing and prototyping (Formula 41)."""
    if len(scale_channels) == 0 or any(c <= 0 for c in scale_channels):
        raise ValueError(f"scale_channels must be non-empty positive ints, got {scale_channels}")
    if len(token_grid) != 2 or token_grid[0] <= 0 or token_grid[1] <= 0:
        raise ValueError(f"token_grid must be 2 positive ints, got {token_grid}")
    if d_model <= 0 or d_k <= 0 or d_hidden <= 0:
        raise ValueError("d_model, d_k, and d_hidden must be positive integers.")

    target_dtype = dtype if dtype is not None else torch.float64
    if not target_dtype.is_floating_point:
        raise ValueError(f"dtype must be floating-point, got {target_dtype}")
    target_dev = torch.device(device) if device is not None else torch.device("cpu")

    gh, gw = token_grid
    n_tokens = gh * gw

    if isinstance(rng, torch.Generator):
        gen_dev = rng.device

        def _randn(shp: tuple[int, ...], scale: float) -> Tensor:
            t = torch.randn(shp, dtype=torch.float64, device=gen_dev, generator=rng) * scale
            return t.to(dtype=target_dtype, device=target_dev)
    else:
        np_gen = rng if rng is not None else np.random.default_rng(42)

        def _randn(shp: tuple[int, ...], scale: float) -> Tensor:
            arr = np_gen.standard_normal(shp) * scale
            return torch.as_tensor(arr, dtype=target_dtype, device=target_dev)

    scales: list[TOPIQScaleParams] = []
    for c_i in scale_channels:
        scales.append(
            TOPIQScaleParams(
                phi_w=_randn((3 * c_i, c_i), 1.0 / math.sqrt(c_i)),
                phi_b=torch.zeros(3 * c_i, dtype=target_dtype, device=target_dev),
                proj_w=_randn((d_model, 3 * c_i), 1.0 / math.sqrt(3 * c_i)),
                proj_b=torch.zeros(d_model, dtype=target_dtype, device=target_dev),
                sa_wq=_randn((d_model, d_k), 1.0 / math.sqrt(d_model)),
                sa_wk=_randn((d_model, d_k), 1.0 / math.sqrt(d_model)),
                sa_wv=_randn((d_model, d_model), 1.0 / math.sqrt(d_model)),
                ca_wq=_randn((d_model, d_k), 1.0 / math.sqrt(d_model)),
                ca_wk=_randn((d_model, d_k), 1.0 / math.sqrt(d_model)),
                ca_wv=_randn((d_model, d_model), 1.0 / math.sqrt(d_model)),
            )
        )

    return TOPIQParams(
        token_grid=token_grid,
        pos_embed=_randn((n_tokens, d_model), 0.1),
        scales=tuple(scales),
        final_sa_wq=_randn((d_model, d_k), 1.0 / math.sqrt(d_model)),
        final_sa_wk=_randn((d_model, d_k), 1.0 / math.sqrt(d_model)),
        final_sa_wv=_randn((d_model, d_model), 1.0 / math.sqrt(d_model)),
        mlp_w1=_randn((d_hidden, d_model), 1.0 / math.sqrt(d_model)),
        mlp_b1=torch.zeros(d_hidden, dtype=target_dtype, device=target_dev),
        mlp_w2=_randn((1, d_hidden), 1.0 / math.sqrt(d_hidden)),
        mlp_b2=torch.zeros(1, dtype=target_dtype, device=target_dev),
    )


def _residual_self_attention(
    x: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
) -> Tensor:
    q = torch.matmul(x, wq)
    k = torch.matmul(x, wk)
    v = torch.matmul(x, wv)
    d_k = q.shape[-1]
    attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k), dim=-1)
    return x + torch.matmul(attn, v)


def topiq_cross_scale_fusion(
    ref_feats: Sequence[Any],
    dist_feats: Sequence[Any],
    params: TOPIQParams,
) -> Tensor:
    """Evaluate TOPIQ full-reference cross-scale quality score y_hat (Formula 41).

    Supports both unbatched 3D ``(C, H, W)`` feature maps (returning a 0-D scalar
    ``Tensor``) and batched 4D ``(B, C, H, W)`` feature maps (returning a ``(B,)``
    ``Tensor``). Note: uses ``torch.nn.functional.adaptive_avg_pool2d`` which matches
    ``cloak.neural_ops._adaptive_avg_pool2d`` identically when ``H % Gh == 0`` and
    ``W % Gw == 0``.
    """
    n_scales = len(params.scales)
    if len(ref_feats) != n_scales or len(dist_feats) != n_scales or n_scales == 0:
        raise ValueError("ref_feats and dist_feats must match the non-empty scales in params.")

    dtype, device = _infer_dtype_device(*ref_feats, *dist_feats, params.pos_embed)
    pos_embed = _as_tensor(params.pos_embed, dtype=dtype, device=device)

    u_tokens: list[Tensor] = []
    expected_ndim: int | None = None
    expected_batch: int | None = None

    for f_r_raw, f_d_raw, sp in zip(ref_feats, dist_feats, params.scales, strict=True):
        f_r = _as_tensor(f_r_raw, dtype=dtype, device=device)
        f_d = _as_tensor(f_d_raw, dtype=dtype, device=device)
        if f_r.shape != f_d.shape or f_r.ndim not in (3, 4):
            raise ValueError(
                f"Expected matching 3D (C, H, W) or 4D (B, C, H, W) maps, got {tuple(f_r.shape)} vs {tuple(f_d.shape)}"
            )
        if expected_ndim is None:
            expected_ndim = f_r.ndim
            expected_batch = f_r.shape[0] if expected_ndim == 4 else None
        elif f_r.ndim != expected_ndim or (expected_ndim == 4 and f_r.shape[0] != expected_batch):
            raise ValueError("All scales must share consistent 3D or 4D batch shape.")

        if f_r.ndim == 3:
            f_r_b = f_r.unsqueeze(0)
            f_d_b = f_d.unsqueeze(0)
        else:
            f_r_b = f_r
            f_d_b = f_d

        phi_w = _as_tensor(sp.phi_w, dtype=dtype, device=device)
        phi_b = _as_tensor(sp.phi_b, dtype=dtype, device=device)
        proj_w = _as_tensor(sp.proj_w, dtype=dtype, device=device)
        proj_b = _as_tensor(sp.proj_b, dtype=dtype, device=device)
        sa_wq = _as_tensor(sp.sa_wq, dtype=dtype, device=device)
        sa_wk = _as_tensor(sp.sa_wk, dtype=dtype, device=device)
        sa_wv = _as_tensor(sp.sa_wv, dtype=dtype, device=device)

        if f_r_b.shape[1] != phi_w.shape[1]:
            raise ValueError(
                f"Feature channels {f_r_b.shape[1]} do not match scale phi_w input dim {phi_w.shape[1]}"
            )

        delta = torch.abs(f_d_b - f_r_b)
        concat = torch.cat([f_d_b, f_r_b, delta], dim=1)  # (B, 3C, H, W)
        gate_logits = torch.einsum("kc,bchw->bkhw", phi_w, delta) + phi_b.reshape(1, -1, 1, 1)
        gated = torch.sigmoid(gate_logits) * concat

        pooled = F.adaptive_avg_pool2d(gated, params.token_grid)  # (B, 3C, Gh, Gw)
        tokens_3c = pooled.flatten(2).transpose(1, 2)  # (B, N, 3C)
        g_i = torch.matmul(tokens_3c, proj_w.transpose(0, 1)) + proj_b.reshape(1, 1, -1)

        u_i = _residual_self_attention(g_i + pos_embed.unsqueeze(0), sa_wq, sa_wk, sa_wv)
        u_tokens.append(u_i)

    h_curr = u_tokens[-1]
    for idx in range(n_scales - 2, -1, -1):
        sp = params.scales[idx]
        ca_wq = _as_tensor(sp.ca_wq, dtype=dtype, device=device)
        ca_wk = _as_tensor(sp.ca_wk, dtype=dtype, device=device)
        ca_wv = _as_tensor(sp.ca_wv, dtype=dtype, device=device)
        q_i = torch.matmul(h_curr, ca_wq)
        k_i = torch.matmul(u_tokens[idx], ca_wk)
        v_i = torch.matmul(u_tokens[idx], ca_wv)
        d_k = q_i.shape[-1]
        attn = torch.softmax(torch.matmul(q_i, k_i.transpose(-2, -1)) / math.sqrt(d_k), dim=-1)
        h_curr = h_curr + torch.matmul(attn, v_i)

    final_sa_wq = _as_tensor(params.final_sa_wq, dtype=dtype, device=device)
    final_sa_wk = _as_tensor(params.final_sa_wk, dtype=dtype, device=device)
    final_sa_wv = _as_tensor(params.final_sa_wv, dtype=dtype, device=device)
    mlp_w1 = _as_tensor(params.mlp_w1, dtype=dtype, device=device)
    mlp_b1 = _as_tensor(params.mlp_b1, dtype=dtype, device=device)
    mlp_w2 = _as_tensor(params.mlp_w2, dtype=dtype, device=device)
    mlp_b2 = _as_tensor(params.mlp_b2, dtype=dtype, device=device)

    h_final = _residual_self_attention(h_curr, final_sa_wq, final_sa_wk, final_sa_wv)
    pooled_vec = torch.mean(h_final, dim=1)  # (B, d_model)
    hidden = torch.relu(torch.matmul(pooled_vec, mlp_w1.transpose(0, 1)) + mlp_b1.reshape(1, -1))
    y_hat = (torch.matmul(hidden, mlp_w2.transpose(0, 1)) + mlp_b2.reshape(1, -1)).squeeze(-1)
    if expected_ndim == 3:
        return y_hat.squeeze(0)
    return y_hat


class _TOPIQScaleModule(nn.Module):
    def __init__(self, sp: TOPIQScaleParams) -> None:
        super().__init__()
        self.phi_w = nn.Parameter(sp.phi_w.clone())
        self.phi_b = nn.Parameter(sp.phi_b.clone())
        self.proj_w = nn.Parameter(sp.proj_w.clone())
        self.proj_b = nn.Parameter(sp.proj_b.clone())
        self.sa_wq = nn.Parameter(sp.sa_wq.clone())
        self.sa_wk = nn.Parameter(sp.sa_wk.clone())
        self.sa_wv = nn.Parameter(sp.sa_wv.clone())
        self.ca_wq = nn.Parameter(sp.ca_wq.clone())
        self.ca_wk = nn.Parameter(sp.ca_wk.clone())
        self.ca_wv = nn.Parameter(sp.ca_wv.clone())

    def to_scale_params(self) -> TOPIQScaleParams:
        return TOPIQScaleParams(
            phi_w=self.phi_w,
            phi_b=self.phi_b,
            proj_w=self.proj_w,
            proj_b=self.proj_b,
            sa_wq=self.sa_wq,
            sa_wk=self.sa_wk,
            sa_wv=self.sa_wv,
            ca_wq=self.ca_wq,
            ca_wk=self.ca_wk,
            ca_wv=self.ca_wv,
        )


class TOPIQ(nn.Module):
    """Trainable ``nn.Module`` wrapper around TOPIQ cross-scale fusion (Formula 41)."""

    def __init__(
        self,
        scale_channels: tuple[int, ...],
        token_grid: tuple[int, int],
        d_model: int = 16,
        d_k: int = 8,
        d_hidden: int = 16,
        *,
        rng: np.random.Generator | torch.Generator | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        target_dtype = dtype if dtype is not None else torch.float32
        init_p = init_topiq_params(
            scale_channels=scale_channels,
            token_grid=token_grid,
            d_model=d_model,
            d_k=d_k,
            d_hidden=d_hidden,
            rng=rng,
            dtype=target_dtype,
            device=device,
        )
        self.token_grid = init_p.token_grid
        self.pos_embed = nn.Parameter(init_p.pos_embed.clone())
        self.scales = nn.ModuleList([_TOPIQScaleModule(sp) for sp in init_p.scales])
        self.final_sa_wq = nn.Parameter(init_p.final_sa_wq.clone())
        self.final_sa_wk = nn.Parameter(init_p.final_sa_wk.clone())
        self.final_sa_wv = nn.Parameter(init_p.final_sa_wv.clone())
        self.mlp_w1 = nn.Parameter(init_p.mlp_w1.clone())
        self.mlp_b1 = nn.Parameter(init_p.mlp_b1.clone())
        self.mlp_w2 = nn.Parameter(init_p.mlp_w2.clone())
        self.mlp_b2 = nn.Parameter(init_p.mlp_b2.clone())

    @classmethod
    def from_params(cls, params: TOPIQParams) -> TOPIQ:
        scale_channels = tuple(int(sp.phi_w.shape[1]) for sp in params.scales)
        d_model = int(params.pos_embed.shape[1])
        d_k = int(params.final_sa_wq.shape[1])
        d_hidden = int(params.mlp_w1.shape[0])
        mod = cls(
            scale_channels=scale_channels,
            token_grid=params.token_grid,
            d_model=d_model,
            d_k=d_k,
            d_hidden=d_hidden,
            dtype=params.pos_embed.dtype,
            device=params.pos_embed.device,
        )
        with torch.no_grad():
            mod.pos_embed.copy_(params.pos_embed)
            for sc_mod, sp in zip(mod.scales, params.scales, strict=True):
                assert isinstance(sc_mod, _TOPIQScaleModule)
                sc_mod.phi_w.copy_(sp.phi_w)
                sc_mod.phi_b.copy_(sp.phi_b)
                sc_mod.proj_w.copy_(sp.proj_w)
                sc_mod.proj_b.copy_(sp.proj_b)
                sc_mod.sa_wq.copy_(sp.sa_wq)
                sc_mod.sa_wk.copy_(sp.sa_wk)
                sc_mod.sa_wv.copy_(sp.sa_wv)
                sc_mod.ca_wq.copy_(sp.ca_wq)
                sc_mod.ca_wk.copy_(sp.ca_wk)
                sc_mod.ca_wv.copy_(sp.ca_wv)
            mod.final_sa_wq.copy_(params.final_sa_wq)
            mod.final_sa_wk.copy_(params.final_sa_wk)
            mod.final_sa_wv.copy_(params.final_sa_wv)
            mod.mlp_w1.copy_(params.mlp_w1)
            mod.mlp_b1.copy_(params.mlp_b1)
            mod.mlp_w2.copy_(params.mlp_w2)
            mod.mlp_b2.copy_(params.mlp_b2)
        return mod

    def to_params(self) -> TOPIQParams:
        return TOPIQParams(
            token_grid=self.token_grid,
            pos_embed=self.pos_embed,
            scales=tuple(
                sc.to_scale_params() for sc in self.scales if isinstance(sc, _TOPIQScaleModule)
            ),
            final_sa_wq=self.final_sa_wq,
            final_sa_wk=self.final_sa_wk,
            final_sa_wv=self.final_sa_wv,
            mlp_w1=self.mlp_w1,
            mlp_b1=self.mlp_b1,
            mlp_w2=self.mlp_w2,
            mlp_b2=self.mlp_b2,
        )

    def forward(self, ref_feats: Sequence[Any], dist_feats: Sequence[Any]) -> Tensor:
        return topiq_cross_scale_fusion(ref_feats, dist_feats, self.to_params())
