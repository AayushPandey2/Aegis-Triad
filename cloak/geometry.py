"""Diffeomorphic Lie flows, cubic B-splines, Brown-Conrady lens model, and warp regularizers.

Implements verified formulas:
- 11: Stationary Lie flow by scaling and squaring exp(v)
- 12: Uniform cubic B-spline interpolation on a 2D control lattice
- 13: Brown-Conrady radial + tangential lens distortion and inverse undistortion
- 14: Normalized Jacobian determinant log barrier b_tau(j) and matrix gradient
- 15: Thin-plate bending energy E_bend[u]
"""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike, NDArray


def sample_grid_bilinear(
    field: ArrayLike,
    coords_yx: ArrayLike,
    *,
    border_mode: str = "clamp",
) -> NDArray[np.float64]:
    """Bilinearly sample a 2D field (..., H, W) at continuous pixel coordinates (2, ...).

    Args:
        field: Array of shape (..., H, W).
        coords_yx: Array of shape (2, *out_shape) storing (y, x) coordinates in pixels.
        border_mode: "clamp" (constant border extension) or "zero" (out-of-bounds = 0).
    """
    arr = np.asarray(field, dtype=np.float64)
    coords = np.asarray(coords_yx, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"field must be at least 2D, got shape {arr.shape}")
    if coords.ndim < 1 or coords.shape[0] != 2:
        raise ValueError(f"coords_yx must have leading axis 2, got shape {coords.shape}")
    if not np.all(np.isfinite(coords)):
        raise ValueError("coords_yx must contain only finite coordinates.")
    if border_mode not in ("clamp", "zero"):
        raise ValueError(f"border_mode must be 'clamp' or 'zero', got {border_mode!r}")

    h, w = arr.shape[-2], arr.shape[-1]
    y = coords[0]
    x = coords[1]

    if border_mode == "clamp":
        y = np.clip(y, 0.0, float(h - 1))
        x = np.clip(x, 0.0, float(w - 1))

    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = y0 + 1
    x1 = x0 + 1

    wy = y - y0
    wx = x - x0

    if border_mode == "clamp":
        y0c = np.clip(y0, 0, h - 1)
        y1c = np.clip(y1, 0, h - 1)
        x0c = np.clip(x0, 0, w - 1)
        x1c = np.clip(x1, 0, w - 1)

        v00 = arr[..., y0c, x0c]
        v01 = arr[..., y0c, x1c]
        v10 = arr[..., y1c, x0c]
        v11 = arr[..., y1c, x1c]
    else:
        def _safe_sample(yi: NDArray[np.int64], xi: NDArray[np.int64]) -> NDArray[np.float64]:
            valid = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
            yc = np.clip(yi, 0, h - 1)
            xc = np.clip(xi, 0, w - 1)
            return np.where(valid, arr[..., yc, xc], 0.0)

        v00 = _safe_sample(y0, x0)
        v01 = _safe_sample(y0, x1)
        v10 = _safe_sample(y1, x0)
        v11 = _safe_sample(y1, x1)

    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx

    return v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11


def lie_flow_scaling_and_squaring(
    velocity: ArrayLike,
    *,
    steps: int = 6,
    inverse: bool = False,
    border_mode: str = "clamp",
) -> NDArray[np.float64]:
    """Integrate stationary velocity field v via scaling and squaring (Formula 11).

    Computes the displacement field d(p) = Phi_1(p) - p approximating exp(v) (or exp(-v)
    when inverse=True) using Psi_0(p) = p + 2^{-n} v(p) and Psi_{j+1} = Psi_j o Psi_j.

    Args:
        velocity: Velocity field of shape (2, H, W) in (vy, vx) pixel units.
        steps: Number of squaring steps n >= 0 (h = 2^{-n}).
        inverse: If True, integrate -v to obtain Phi_{-1}.
        border_mode: Border mode for composition resampling ("clamp" or "zero").

    Returns:
        Displacement field of shape (2, H, W) in (dy, dx) pixel units.
    """
    v = np.asarray(velocity, dtype=np.float64)
    if v.ndim != 3 or v.shape[0] != 2:
        raise ValueError(f"Expected velocity shape (2, H, W), got {v.shape}")
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")

    _, h, w = v.shape
    if inverse:
        v = -v

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float64),
        np.arange(w, dtype=np.float64),
        indexing="ij",
    )
    identity = np.stack([yy, xx], axis=0)

    disp = v * (2.0 ** (-steps))
    for _ in range(steps):
        warped_disp = sample_grid_bilinear(disp, identity + disp, border_mode=border_mode)
        disp = disp + warped_disp
    return disp


def warp_image_bilinear(
    image: ArrayLike,
    displacement: ArrayLike,
    *,
    channels_last: bool = True,
    border_mode: str = "clamp",
) -> NDArray[np.float64]:
    """Warp an image using a (2, H, W) displacement field (pull-warp: out(p) = img(p + d(p)))."""
    img = np.asarray(image, dtype=np.float64)
    disp = np.asarray(displacement, dtype=np.float64)
    if disp.ndim != 3 or disp.shape[0] != 2:
        raise ValueError(f"Expected displacement shape (2, H, W), got {disp.shape}")
    _, h, w = disp.shape

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float64),
        np.arange(w, dtype=np.float64),
        indexing="ij",
    )
    coords = np.stack([yy + disp[0], xx + disp[1]], axis=0)

    if img.ndim == 2:
        if img.shape != (h, w):
            raise ValueError(f"Image shape {img.shape} does not match displacement {(h, w)}")
        return sample_grid_bilinear(img, coords, border_mode=border_mode)

    if img.ndim == 3:
        if channels_last:
            if img.shape[:2] != (h, w):
                raise ValueError(f"Image spatial shape {img.shape[:2]} != {(h, w)}")
            ch_first = np.moveaxis(img, -1, 0)
            warped = sample_grid_bilinear(ch_first, coords, border_mode=border_mode)
            return np.moveaxis(warped, 0, -1)
        if img.shape[1:] != (h, w):
            raise ValueError(f"Image spatial shape {img.shape[1:]} != {(h, w)}")
        return sample_grid_bilinear(img, coords, border_mode=border_mode)

    raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}")


def cubic_bspline_weights(
    t: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute uniform cubic B-spline basis weights (w0, w1, w2, w3) for t in [0, 1] (Formula 12)."""
    u = np.asarray(t, dtype=np.float64)
    if not np.all(np.isfinite(u)) or np.any((u < -1e-12) | (u > 1.0 + 1e-12)):
        raise ValueError("Cubic B-spline local coordinate t must be finite and lie in [0, 1].")
    u = np.clip(u, 0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    om = 1.0 - u
    w0 = (om * om * om) / 6.0
    w1 = (4.0 - 6.0 * u2 + 3.0 * u3) / 6.0
    w2 = (1.0 + 3.0 * u + 3.0 * u2 - 3.0 * u3) / 6.0
    w3 = u3 / 6.0
    return w0, w1, w2, w3


def cubic_bspline_eval_2d(
    control_grid: ArrayLike,
    coords_yx: ArrayLike,
) -> NDArray[np.float64]:
    """Evaluate 2D uniform cubic B-spline field on a control lattice (Formula 12).

    Uses explicit constant-extension clamping at lattice boundaries so the basis
    retains an exact partition of unity across the entire finite lattice.

    Args:
        control_grid: Control values of shape (..., Gh, Gw).
        coords_yx: Lattice coordinates (2, *out_shape) in continuous control-cell units.

    Returns:
        Evaluated field of shape (..., *out_shape).
    """
    ctrl = np.asarray(control_grid, dtype=np.float64)
    coords = np.asarray(coords_yx, dtype=np.float64)
    if ctrl.ndim < 2:
        raise ValueError(f"control_grid must be at least 2D, got shape {ctrl.shape}")
    if coords.ndim < 1 or coords.shape[0] != 2:
        raise ValueError(f"coords_yx must have leading axis 2, got shape {coords.shape}")
    if not np.all(np.isfinite(coords)):
        raise ValueError("coords_yx must contain only finite coordinates.")

    gh, gw = ctrl.shape[-2], ctrl.shape[-1]
    y = coords[0]
    x = coords[1]

    i = np.floor(y).astype(np.int64)
    j = np.floor(x).astype(np.int64)
    t = y - i
    s = x - j

    wt = cubic_bspline_weights(t)
    ws = cubic_bspline_weights(s)

    out = np.zeros(ctrl.shape[:-2] + y.shape, dtype=np.float64)
    for m in range(4):
        iy = np.clip(i + m - 1, 0, gh - 1)
        wm = wt[m]
        for n in range(4):
            ix = np.clip(j + n - 1, 0, gw - 1)
            out += (wm * ws[n]) * ctrl[..., iy, ix]
    return out


def brown_conrady_distort(
    x: ArrayLike,
    y: ArrayLike,
    *,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply forward Brown-Conrady radial + tangential distortion (Formula 13)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    r2 = xa * xa + ya * ya
    r4 = r2 * r2
    r6 = r4 * r2
    d_rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    xd = xa * d_rad + 2.0 * p1 * xa * ya + p2 * (r2 + 2.0 * xa * xa)
    yd = ya * d_rad + p1 * (r2 + 2.0 * ya * ya) + 2.0 * p2 * xa * ya
    return xd, yd


def brown_conrady_radial_eigenvalues(
    r_sq: ArrayLike,
    *,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (tangential_eig=D, radial_eig=D + r D') for radial-only Brown-Conrady (Formula 13)."""
    r2 = np.asarray(r_sq, dtype=np.float64)
    if not np.all(np.isfinite(r2)) or np.any(r2 < 0.0):
        raise ValueError("Squared radius r_sq must be finite and non-negative.")
    r4 = r2 * r2
    r6 = r4 * r2
    tangential = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    radial = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4 + 7.0 * k3 * r6
    return tangential, radial


def brown_conrady_undistort(
    xd: ArrayLike,
    yd: ArrayLike,
    *,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
    max_iter: int = 30,
    tol: float = 1e-12,
    raise_on_nonconvergence: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Invert Brown-Conrady distortion via damped Newton-Raphson with analytical Jacobian (Formula 13)."""
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol must be finite and positive, got {tol}")

    xd_arr, yd_arr = np.broadcast_arrays(
        np.asarray(xd, dtype=np.float64), np.asarray(yd, dtype=np.float64)
    )
    if xd_arr.size == 0:
        return xd_arr.copy(), yd_arr.copy()
    if not (np.all(np.isfinite(xd_arr)) and np.all(np.isfinite(yd_arr))):
        raise ValueError("Distorted coordinates xd, yd must be finite.")

    x = xd_arr.copy()
    y = yd_arr.copy()

    converged = False
    max_res = math.inf
    for _ in range(max_iter):
        fx, fy = brown_conrady_distort(x, y, k1=k1, k2=k2, k3=k3, p1=p1, p2=p2)
        rx = fx - xd_arr
        ry = fy - yd_arr
        res_norm = np.hypot(rx, ry)
        max_res = float(np.max(res_norm))
        if max_res <= tol:
            converged = True
            break

        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        d_rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        d_rad_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4

        j11 = d_rad + 2.0 * x * x * d_rad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
        j12 = 2.0 * x * y * d_rad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        j21 = 2.0 * x * y * d_rad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        j22 = d_rad + 2.0 * y * y * d_rad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x

        det = j11 * j22 - j12 * j21
        if np.any(np.abs(det) < 1e-15):
            raise ValueError("Singular Jacobian encountered during Brown-Conrady undistortion.")
        dx = (j22 * rx - j12 * ry) / det
        dy = (-j21 * rx + j11 * ry) / det

        # Pointwise backtracking damping so strong barrel/pincushion steps stay decreasing
        alpha = np.ones_like(x)
        x_try = x - dx
        y_try = y - dy
        for _ls in range(10):
            fx_t, fy_t = brown_conrady_distort(x_try, y_try, k1=k1, k2=k2, k3=k3, p1=p1, p2=p2)
            res_try = np.hypot(fx_t - xd_arr, fy_t - yd_arr)
            worse = res_try > res_norm
            if not np.any(worse):
                break
            alpha = np.where(worse, 0.5 * alpha, alpha)
            x_try = x - alpha * dx
            y_try = y - alpha * dy
        x, y = x_try, y_try

    if not converged:
        fx, fy = brown_conrady_distort(x, y, k1=k1, k2=k2, k3=k3, p1=p1, p2=p2)
        max_res = float(np.max(np.hypot(fx - xd_arr, fy - yd_arr)))
        if max_res <= tol:
            converged = True
    if not converged and raise_on_nonconvergence:
        raise ValueError(
            f"Brown-Conrady undistortion failed to converge within {max_iter} iterations "
            f"(max residual {max_res:.3e} > tol {tol:.3e})."
        )

    return x, y


def jacobian_2d(
    field: ArrayLike,
    *,
    is_displacement: bool = True,
    spacing: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute 2x2 spatial Jacobian J(p) = D Phi(p) and determinant det(J) (Formula 14).

    Args:
        field: Array of shape (2, H, W) representing either displacement u(p)
            (so Phi(p) = p + u(p)) or absolute coordinates Phi(p).
        is_displacement: If True, add identity matrix I to Du.
        spacing: Grid spacing in pixels (> 0).

    Returns:
        (J, det_J) where J has shape (H, W, 2, 2) and det_J has shape (H, W).
    """
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != 2:
        raise ValueError(f"Expected field shape (2, H, W), got {arr.shape}")
    if spacing <= 0.0 or not math.isfinite(spacing):
        raise ValueError(f"spacing must be finite and positive, got {spacing}")

    d0_dy, d0_dx = np.gradient(arr[0], spacing)
    d1_dy, d1_dx = np.gradient(arr[1], spacing)

    if is_displacement:
        d0_dy = d0_dy + 1.0
        d1_dx = d1_dx + 1.0

    j_mat = np.empty(arr.shape[1:] + (2, 2), dtype=np.float64)
    j_mat[..., 0, 0] = d0_dy
    j_mat[..., 0, 1] = d0_dx
    j_mat[..., 1, 0] = d1_dy
    j_mat[..., 1, 1] = d1_dx
    det_j = d0_dy * d1_dx - d0_dx * d1_dy
    return j_mat, det_j


def jacobian_determinant_barrier(j: ArrayLike, *, tau: float = 0.91) -> NDArray[np.float64]:
    """Evaluate normalized Jacobian determinant log barrier b_tau(j) = s - 1 - log(s) (Formula 14)."""
    if tau >= 1.0 or not math.isfinite(tau):
        raise ValueError(f"Barrier threshold tau must be finite and < 1, got {tau}")
    det_arr = np.asarray(j, dtype=np.float64)
    if not np.all(np.isfinite(det_arr)) or np.any(det_arr <= tau):
        raise ValueError(f"Jacobian determinant violates strict finite feasibility j > tau={tau}")
    s = (det_arr - tau) / (1.0 - tau)
    return s - 1.0 - np.log(s)


def jacobian_barrier_grad_j(j: ArrayLike, *, tau: float = 0.91) -> NDArray[np.float64]:
    """Evaluate scalar derivative b_tau'(j) = 1/(1 - tau) - 1/(j - tau) (Formula 14)."""
    if tau >= 1.0 or not math.isfinite(tau):
        raise ValueError(f"Barrier threshold tau must be finite and < 1, got {tau}")
    det_arr = np.asarray(j, dtype=np.float64)
    if not np.all(np.isfinite(det_arr)) or np.any(det_arr <= tau):
        raise ValueError(f"Jacobian determinant violates strict finite feasibility j > tau={tau}")
    return (1.0 / (1.0 - tau)) - (1.0 / (det_arr - tau))


def jacobian_barrier_grad_matrix(j_mat: ArrayLike, *, tau: float = 0.91) -> NDArray[np.float64]:
    """Evaluate matrix gradient nabla_J b_tau(det J) = b_tau'(det J) * cof(J) (Formula 14)."""
    mat = np.asarray(j_mat, dtype=np.float64)
    if mat.shape[-2:] != (2, 2):
        raise ValueError(f"Expected trailing (2, 2) matrix shape, got {mat.shape}")
    det_j = mat[..., 0, 0] * mat[..., 1, 1] - mat[..., 0, 1] * mat[..., 1, 0]
    bp = jacobian_barrier_grad_j(det_j, tau=tau)

    cof = np.empty_like(mat)
    cof[..., 0, 0] = mat[..., 1, 1]
    cof[..., 0, 1] = -mat[..., 1, 0]
    cof[..., 1, 0] = -mat[..., 0, 1]
    cof[..., 1, 1] = mat[..., 0, 0]
    return bp[..., None, None] * cof


def thin_plate_bending_energy(
    u: ArrayLike,
    *,
    hx: float = 1.0,
    hy: float = 1.0,
    mean: bool = False,
) -> float:
    """Compute 2D thin-plate bending energy E_bend[u] on interior grid points (Formula 15).

    Supports scalar (H, W) or vector displacement (..., H, W) with H >= 3, W >= 3.
    """
    if hx <= 0.0 or hy <= 0.0 or not (math.isfinite(hx) and math.isfinite(hy)):
        raise ValueError(f"Grid spacings hx, hy must be finite and positive, got ({hx}, {hy})")
    arr = np.asarray(u, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2] < 3 or arr.shape[-1] < 3:
        raise ValueError(f"Expected spatial size at least (3, 3), got shape {arr.shape}")

    u_yy = (arr[..., 2:, 1:-1] - 2.0 * arr[..., 1:-1, 1:-1] + arr[..., :-2, 1:-1]) / (hy * hy)
    u_xx = (arr[..., 1:-1, 2:] - 2.0 * arr[..., 1:-1, 1:-1] + arr[..., 1:-1, :-2]) / (hx * hx)
    u_xy = (
        arr[..., 2:, 2:]
        - arr[..., 2:, :-2]
        - arr[..., :-2, 2:]
        + arr[..., :-2, :-2]
    ) / (4.0 * hx * hy)

    density = u_xx * u_xx + 2.0 * (u_xy * u_xy) + u_yy * u_yy
    if arr.ndim > 2:
        density = np.sum(density, axis=tuple(range(arr.ndim - 2)))
    if mean:
        return float(np.mean(density))
    return float(np.sum(density) * hx * hy)
