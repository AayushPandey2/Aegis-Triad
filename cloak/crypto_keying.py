"""Cryptographic key derivation, Haar-uniform orthogonal matrices, and spherical moments.

Implements verified formulas:
- 08: Haar-uniform orthogonal matrix by signed QR (Mezzadri 2007)
- 09: Exact moments of projected spherical vectors
- 40: RFC 5869 HKDF-SHA256 extract and expand
"""

from __future__ import annotations

import hashlib
import hmac
import math
import numpy as np
from numpy.typing import ArrayLike, NDArray

HKDF_HASH_LEN = 32
HKDF_MAX_OUTPUT_LEN = 255 * HKDF_HASH_LEN  # 8160 bytes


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


def signed_qr(g_matrix: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute unique positive-diagonal QR factorization G = Q_H R_+ (Formula 08).

    Uses sign convention sgn(0) := +1 so D = diag(sgn(R_ii)) always satisfies D^2 = I
    and Q_H stays strictly orthogonal even if a diagonal entry is numerically zero.
    """
    g = np.asarray(g_matrix, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or g.shape[0] == 0:
        raise ValueError(f"Expected non-empty square matrix G, got shape {g.shape}")
    q, r = np.linalg.qr(g, mode="complete")
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q_h = q * signs[None, :]
    r_plus = signs[:, None] * r
    return q_h, r_plus


def haar_orthogonal_matrix(
    d: int,
    *,
    rng: np.random.Generator | None = None,
    gaussian_matrix: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Sample a Haar-uniform orthogonal matrix Q_H in O(d) by signed QR (Formula 08)."""
    if gaussian_matrix is not None:
        g = np.asarray(gaussian_matrix, dtype=np.float64)
        if g.shape != (d, d):
            raise ValueError(f"Expected gaussian_matrix shape ({d}, {d}), got {g.shape}")
    else:
        if not isinstance(d, int) or isinstance(d, bool) or d <= 0:
            raise ValueError(f"Dimension d must be a positive integer, got {d}")
        gen = rng if rng is not None else np.random.default_rng()
        g = gen.standard_normal((d, d))
    q_h, _ = signed_qr(g)
    return q_h


def keyed_haar_orthogonal_matrix(
    d: int,
    ikm: bytes,
    *,
    salt: bytes | None = None,
    context: bytes = b"cloak:haar-orthogonal:v1",
) -> NDArray[np.float64]:
    """Deterministically derive a Haar-uniform O(d) matrix from HKDF-SHA256 (Formulas 40 + 08)."""
    if not isinstance(d, int) or isinstance(d, bool) or d <= 0:
        raise ValueError(f"Dimension d must be a positive integer, got {d}")
    seed_bytes = hkdf_sha256(ikm, 32, salt=salt, info=context)
    seed_int = int.from_bytes(seed_bytes, byteorder="big", signed=False)
    rng = np.random.Generator(np.random.PCG64(seed_int))
    return haar_orthogonal_matrix(d, rng=rng)


def projected_spherical_moments(
    w_matrix: ArrayLike,
    *,
    r: float = 1.0,
    s: float = 1.0,
) -> tuple[float, float]:
    """Compute exact mean and variance of (W u)^T (W v) for independent spherical u, v (Formula 09).

    Args:
        w_matrix: Real linear map W of shape (m, d).
        r: Sphere radius of u (>= 0).
        s: Sphere radius of v (>= 0).

    Returns:
        (mean, variance) where mean = 0.0 and variance = (r^2 s^2 / d^2) tr((W^T W)^2).
    """
    if r < 0.0 or s < 0.0 or not (math.isfinite(r) and math.isfinite(s)):
        raise ValueError(f"Radii r, s must be finite and non-negative, got ({r}, {s})")
    w = np.asarray(w_matrix, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] == 0:
        raise ValueError(f"Expected 2D matrix W with d > 0 columns, got shape {w.shape}")
    d = w.shape[1]
    a_mat = w.T @ w
    tr_a2 = float(np.sum(a_mat * a_mat))  # tr(A^2) = ||A||_F^2 since A is symmetric
    variance = (r * r * s * s / (d * d)) * tr_a2
    return 0.0, variance
