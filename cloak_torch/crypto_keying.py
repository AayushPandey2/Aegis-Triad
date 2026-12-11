"""Differentiable PyTorch cryptographic key derivation, Haar-uniform orthogonal matrices, and spherical moments.

Ports verified Phase 1 formulas from ``cloak.crypto_keying``:
- 08: Haar-uniform orthogonal matrix by signed QR (Mezzadri 2007)
- 09: Exact moments of projected spherical vectors
- 40: RFC 5869 HKDF-SHA256 extract and expand
"""

from __future__ import annotations

import hashlib
import hmac
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

HKDF_HASH_LEN = 32
HKDF_MAX_OUTPUT_LEN = 255 * HKDF_HASH_LEN  # 8160 bytes


def _as_float_tensor(
    x: Any,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    if isinstance(x, Tensor):
        target_dtype = dtype if dtype is not None else (x.dtype if x.is_floating_point() else torch.float64)
        target_device = torch.device(device) if device is not None else x.device
        return x.to(dtype=target_dtype, device=target_device)
    if dtype is None:
        if isinstance(x, np.ndarray) and x.dtype == np.float32:
            target_dtype = torch.float32
        else:
            target_dtype = torch.float64
    else:
        target_dtype = dtype
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    return torch.as_tensor(x, dtype=target_dtype, device=target_device)


def hkdf_extract(salt: bytes | None, ikm: bytes) -> bytes:
    """RFC 5869 HKDF-Extract using HMAC-SHA256 (Formula 40)."""
    if not isinstance(ikm, (bytes, bytearray, memoryview)):
        raise TypeError("ikm must be bytes-like.")
    key = bytes(HKDF_HASH_LEN) if (salt is None or len(salt) == 0) else bytes(salt)
    return hmac.new(key, bytes(ikm), hashlib.sha256).digest()


def hkdf_expand(prk: bytes, info: bytes, length: int) -> bytes:
    """RFC 5869 HKDF-Expand using HMAC-SHA256 (Formula 40)."""
    if not isinstance(prk, (bytes, bytearray, memoryview)):
        raise TypeError("prk must be bytes-like.")
    if not isinstance(info, (bytes, bytearray, memoryview)):
        raise TypeError("info must be bytes-like.")
    if len(prk) < HKDF_HASH_LEN:
        raise ValueError(f"PRK must be at least {HKDF_HASH_LEN} bytes, got {len(prk)}")
    if not isinstance(length, int) or isinstance(length, bool):
        raise TypeError("length must be an integer.")
    if length < 0 or length > HKDF_MAX_OUTPUT_LEN:
        raise ValueError(f"Requested length {length} outside valid range [0, {HKDF_MAX_OUTPUT_LEN}]")
    if length == 0:
        return b""

    n_blocks = (length + HKDF_HASH_LEN - 1) // HKDF_HASH_LEN
    prk_bytes = bytes(prk)
    info_bytes = bytes(info)

    blocks: list[bytes] = []
    t_prev = b""
    for counter in range(1, n_blocks + 1):
        t_prev = hmac.new(
            prk_bytes,
            t_prev + info_bytes + bytes([counter]),
            hashlib.sha256,
        ).digest()
        blocks.append(t_prev)
    return b"".join(blocks)[:length]


def hkdf_sha256(
    ikm: bytes,
    length: int,
    *,
    salt: bytes | None = None,
    info: bytes = b"",
) -> bytes:
    """Full RFC 5869 HKDF-SHA256 Extract-and-Expand (Formula 40)."""
    prk = hkdf_extract(salt, ikm)
    return hkdf_expand(prk, info, length)


def signed_qr(
    g_matrix: Any,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute unique positive-diagonal QR factorization G = Q_H R_+ (Formula 08)."""
    g = _as_float_tensor(g_matrix, dtype=dtype, device=device)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or g.shape[0] == 0:
        raise ValueError(f"Expected non-empty square matrix G, got shape {tuple(g.shape)}")
    q, r = torch.linalg.qr(g, mode="complete")
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    q_h = q * signs.unsqueeze(0)
    r_plus = signs.unsqueeze(1) * r
    return q_h, r_plus


def haar_orthogonal_matrix(
    d: int,
    *,
    rng: np.random.Generator | torch.Generator | None = None,
    gaussian_matrix: Any | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Sample a Haar-uniform orthogonal matrix Q_H in O(d) by signed QR (Formula 08)."""
    if gaussian_matrix is not None:
        g = _as_float_tensor(gaussian_matrix, dtype=dtype, device=device)
        if g.shape != (d, d):
            raise ValueError(f"Expected gaussian_matrix shape ({d}, {d}), got {tuple(g.shape)}")
    else:
        if not isinstance(d, int) or isinstance(d, bool) or d <= 0:
            raise ValueError(f"Dimension d must be a positive integer, got {d}")
        out_dtype = dtype if dtype is not None else torch.float64
        out_device = torch.device(device) if device is not None else torch.device("cpu")
        if isinstance(rng, torch.Generator):
            g = torch.randn((d, d), generator=rng, dtype=out_dtype, device=out_device)
        else:
            gen = rng if rng is not None else np.random.default_rng()
            g = torch.from_numpy(gen.standard_normal((d, d))).to(dtype=out_dtype, device=out_device)
    q_h, _ = signed_qr(g)
    return q_h


def keyed_haar_orthogonal_matrix(
    d: int,
    ikm: bytes,
    *,
    salt: bytes | None = None,
    context: bytes = b"cloak:haar-orthogonal:v1",
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Deterministically derive a Haar-uniform O(d) matrix from HKDF-SHA256 (Formulas 40 + 08)."""
    if not isinstance(d, int) or isinstance(d, bool) or d <= 0:
        raise ValueError(f"Dimension d must be a positive integer, got {d}")
    seed_bytes = hkdf_sha256(ikm, 32, salt=salt, info=context)
    seed_int = int.from_bytes(seed_bytes, byteorder="big", signed=False)
    rng = np.random.Generator(np.random.PCG64(seed_int))
    g_fp64 = torch.from_numpy(rng.standard_normal((d, d)))
    q_h, _ = signed_qr(g_fp64)
    return q_h.to(dtype=dtype, device=device)


def projected_spherical_moments(
    w_matrix: Any,
    *,
    r: float = 1.0,
    s: float = 1.0,
) -> tuple[float, Tensor]:
    """Compute exact mean and variance of (W u)^T (W v) for independent spherical u, v (Formula 09)."""
    if r < 0.0 or s < 0.0 or not (math.isfinite(r) and math.isfinite(s)):
        raise ValueError(f"Radii r, s must be finite and non-negative, got ({r}, {s})")
    w = _as_float_tensor(w_matrix)
    if w.ndim != 2 or w.shape[1] == 0:
        raise ValueError(f"Expected 2D matrix W with d > 0 columns, got shape {tuple(w.shape)}")
    d = w.shape[1]
    a_mat = w.transpose(-2, -1) @ w
    tr_a2 = torch.sum(a_mat * a_mat)
    variance = (r * r * s * s / (d * d)) * tr_a2
    return 0.0, variance
