"""Differentiable PyTorch diffeomorphic Lie flows, cubic B-splines, Brown-Conrady lens model, and warp regularizers.

Ports verified Phase 1 formulas from ``cloak.geometry``:
- 11: Stationary Lie flow by scaling and squaring exp(v)
- 12: Uniform cubic B-spline interpolation on a 2D control lattice
- 13: Brown-Conrady radial + tangential lens distortion and inverse undistortion
- 14: Normalized Jacobian determinant log barrier b_tau(j) and matrix gradient
- 15: Thin-plate bending energy E_bend[u]
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor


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


def _safe_hypot(x: Tensor, y: Tensor) -> Tensor:
    zero = (x == 0.0) & (y == 0.0)
    sx = torch.where(zero, torch.ones_like(x), x)
    sy = torch.where(zero, torch.zeros_like(y), y)
    return torch.where(zero, torch.zeros_like(sx), torch.hypot(sx, sy))


def _gradient_2d(f: Tensor, spacing: float = 1.0) -> tuple[Tensor, Tensor]:
    """Compute central/one-sided finite differences matching ``np.gradient(f, spacing)``."""
    if f.ndim != 2 or f.shape[0] < 2 or f.shape[1] < 2:
        raise ValueError(f"Expected 2D tensor with shape >= (2, 2), got {tuple(f.shape)}")
    top = (f[1:2, :] - f[0:1, :]) / spacing
    mid_y = (f[2:, :] - f[:-2, :]) / (2.0 * spacing)
    bot = (f[-1:, :] - f[-2:-1, :]) / spacing
    gy = torch.cat([top, mid_y, bot], dim=0)

    left = (f[:, 1:2] - f[:, 0:1]) / spacing
    mid_x = (f[:, 2:] - f[:, :-2]) / (2.0 * spacing)
    right = (f[:, -1:] - f[:, -2:-1]) / spacing
    gx = torch.cat([left, mid_x, right], dim=1)
    return gy, gx


def sample_grid_bilinear(
    field: Any,
    coords_yx: Any,
    *,
    border_mode: str = "clamp",
) -> Tensor:
    """Bilinearly sample a 2D field (..., H, W) at continuous pixel coordinates (2, ...)."""
    dtype, device = _infer_dtype_device(field, coords_yx)
    arr = _as_float_tensor(field, dtype=dtype, device=device)
    coords = _as_float_tensor(coords_yx, dtype=dtype, device=device)
    if arr.ndim < 2:
        raise ValueError(f"field must be at least 2D, got shape {tuple(arr.shape)}")
    if coords.ndim < 1 or coords.shape[0] != 2:
        raise ValueError(f"coords_yx must have leading axis 2, got shape {tuple(coords.shape)}")
    if not bool(torch.all(torch.isfinite(coords)).item()):
        raise ValueError("coords_yx must contain only finite coordinates.")
    if border_mode not in ("clamp", "zero"):
        raise ValueError(f"border_mode must be 'clamp' or 'zero', got {border_mode!r}")

    h, w = arr.shape[-2], arr.shape[-1]
    y = coords[0]
    x = coords[1]

    if border_mode == "clamp":
        y = torch.clamp(y, 0.0, float(h - 1))
        x = torch.clamp(x, 0.0, float(w - 1))

    y0 = torch.floor(y).to(torch.long)
    x0 = torch.floor(x).to(torch.long)
    y1 = y0 + 1
    x1 = x0 + 1

    wy = y - y0.to(y.dtype)
    wx = x - x0.to(x.dtype)

    if border_mode == "clamp":
        y0c = torch.clamp(y0, 0, h - 1)
        y1c = torch.clamp(y1, 0, h - 1)
        x0c = torch.clamp(x0, 0, w - 1)
        x1c = torch.clamp(x1, 0, w - 1)

        v00 = arr[..., y0c, x0c]
        v01 = arr[..., y0c, x1c]
        v10 = arr[..., y1c, x0c]
        v11 = arr[..., y1c, x1c]
    else:
        zeros = torch.zeros((), dtype=arr.dtype, device=arr.device)

        def _safe_sample(yi: Tensor, xi: Tensor) -> Tensor:
            valid = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
            yc = torch.clamp(yi, 0, h - 1)
            xc = torch.clamp(xi, 0, w - 1)
            return torch.where(valid, arr[..., yc, xc], zeros)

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
    velocity: Any,
    *,
    steps: int = 6,
    inverse: bool = False,
    border_mode: str = "clamp",
) -> Tensor:
    """Integrate stationary velocity field v via scaling and squaring (Formula 11)."""
    v = _as_float_tensor(velocity)
    if v.ndim != 3 or v.shape[0] != 2:
        raise ValueError(f"Expected velocity shape (2, H, W), got {tuple(v.shape)}")
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")

    _, h, w = v.shape
    if inverse:
        v = -v

    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=v.dtype, device=v.device),
        torch.arange(w, dtype=v.dtype, device=v.device),
        indexing="ij",
    )
    identity = torch.stack([yy, xx], dim=0)

    disp = v * (2.0 ** (-steps))
    for _ in range(steps):
        warped_disp = sample_grid_bilinear(disp, identity + disp, border_mode=border_mode)
        disp = disp + warped_disp
    return disp


def warp_image_bilinear(
    image: Any,
    displacement: Any,
    *,
    channels_last: bool = True,
    border_mode: str = "clamp",
) -> Tensor:
    """Warp an image using a (2, H, W) displacement field (pull-warp: out(p) = img(p + d(p)))."""
    dtype, device = _infer_dtype_device(image, displacement)
    img = _as_float_tensor(image, dtype=dtype, device=device)
    disp = _as_float_tensor(displacement, dtype=dtype, device=device)
    if disp.ndim != 3 or disp.shape[0] != 2:
        raise ValueError(f"Expected displacement shape (2, H, W), got {tuple(disp.shape)}")
    _, h, w = disp.shape

    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=dtype, device=device),
        torch.arange(w, dtype=dtype, device=device),
        indexing="ij",
    )
    coords = torch.stack([yy + disp[0], xx + disp[1]], dim=0)

    if img.ndim == 2:
        if img.shape != (h, w):
            raise ValueError(f"Image shape {tuple(img.shape)} does not match displacement {(h, w)}")
        return sample_grid_bilinear(img, coords, border_mode=border_mode)

    if img.ndim == 3:
        if channels_last:
            if img.shape[:2] != (h, w):
                raise ValueError(f"Image spatial shape {tuple(img.shape[:2])} != {(h, w)}")
            ch_first = torch.movedim(img, -1, 0)
            warped = sample_grid_bilinear(ch_first, coords, border_mode=border_mode)
            return torch.movedim(warped, 0, -1)
        if img.shape[1:] != (h, w):
            raise ValueError(f"Image spatial shape {tuple(img.shape[1:])} != {(h, w)}")
        return sample_grid_bilinear(img, coords, border_mode=border_mode)

    raise ValueError(f"Expected 2D or 3D image, got shape {tuple(img.shape)}")


def cubic_bspline_weights(t: Any) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute uniform cubic B-spline basis weights (w0, w1, w2, w3) for t in [0, 1] (Formula 12)."""
    u = _as_float_tensor(t)
    if not bool(torch.all(torch.isfinite(u)).item()) or bool(torch.any((u < -1e-12) | (u > 1.0 + 1e-12)).item()):
        raise ValueError("Cubic B-spline local coordinate t must be finite and lie in [0, 1].")
    u = torch.clamp(u, 0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    om = 1.0 - u
    w0 = (om * om * om) / 6.0
    w1 = (4.0 - 6.0 * u2 + 3.0 * u3) / 6.0
    w2 = (1.0 + 3.0 * u + 3.0 * u2 - 3.0 * u3) / 6.0
    w3 = u3 / 6.0
    return w0, w1, w2, w3


def cubic_bspline_eval_2d(control_grid: Any, coords_yx: Any) -> Tensor:
    """Evaluate 2D uniform cubic B-spline field on a control lattice (Formula 12)."""
    dtype, device = _infer_dtype_device(control_grid, coords_yx)
    ctrl = _as_float_tensor(control_grid, dtype=dtype, device=device)
    coords = _as_float_tensor(coords_yx, dtype=dtype, device=device)
    if ctrl.ndim < 2:
        raise ValueError(f"control_grid must be at least 2D, got shape {tuple(ctrl.shape)}")
    if coords.ndim < 1 or coords.shape[0] != 2:
        raise ValueError(f"coords_yx must have leading axis 2, got shape {tuple(coords.shape)}")
    if not bool(torch.all(torch.isfinite(coords)).item()):
        raise ValueError("coords_yx must contain only finite coordinates.")

    gh, gw = ctrl.shape[-2], ctrl.shape[-1]
    y = coords[0]
    x = coords[1]

    i = torch.floor(y).to(torch.long)
    j = torch.floor(x).to(torch.long)
    t = y - i.to(y.dtype)
    s = x - j.to(x.dtype)

    wt = cubic_bspline_weights(t)
    ws = cubic_bspline_weights(s)

    out = torch.zeros(ctrl.shape[:-2] + y.shape, dtype=dtype, device=device)
    for m in range(4):
        iy = torch.clamp(i + m - 1, 0, gh - 1)
        wm = wt[m]
        for n in range(4):
            ix = torch.clamp(j + n - 1, 0, gw - 1)
            out = out + (wm * ws[n]) * ctrl[..., iy, ix]
    return out


def brown_conrady_distort(
    x: Any,
    y: Any,
    *,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Apply forward Brown-Conrady radial + tangential distortion (Formula 13)."""
    dtype, device = _infer_dtype_device(x, y)
    xa = _as_float_tensor(x, dtype=dtype, device=device)
    ya = _as_float_tensor(y, dtype=dtype, device=device)
    r2 = xa * xa + ya * ya
    r4 = r2 * r2
    r6 = r4 * r2
    d_rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    xd = xa * d_rad + 2.0 * p1 * xa * ya + p2 * (r2 + 2.0 * xa * xa)
    yd = ya * d_rad + p1 * (r2 + 2.0 * ya * ya) + 2.0 * p2 * xa * ya
    return xd, yd


def brown_conrady_radial_eigenvalues(
    r_sq: Any,
    *,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Return (tangential_eig=D, radial_eig=D + r D') for radial-only Brown-Conrady (Formula 13)."""
    r2 = _as_float_tensor(r_sq)
    if not bool(torch.all(torch.isfinite(r2)).item()) or bool(torch.any(r2 < 0.0).item()):
        raise ValueError("Squared radius r_sq must be finite and non-negative.")
    r4 = r2 * r2
    r6 = r4 * r2
    tangential = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    radial = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4 + 7.0 * k3 * r6
    return tangential, radial


def brown_conrady_undistort(
    xd: Any,
    yd: Any,
    *,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
    max_iter: int = 30,
    tol: float = 1e-12,
    raise_on_nonconvergence: bool = True,
) -> tuple[Tensor, Tensor]:
    """Invert Brown-Conrady distortion via damped Newton-Raphson in float64 (Formula 13)."""
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol must be finite and positive, got {tol}")

    orig_dtype, device = _infer_dtype_device(xd, yd)
    xd_t = _as_float_tensor(xd, dtype=torch.float64, device=device)
    yd_t = _as_float_tensor(yd, dtype=torch.float64, device=device)
    xd_arr, yd_arr = torch.broadcast_tensors(xd_t, yd_t)

    if xd_arr.numel() == 0:
        return xd_arr.to(orig_dtype).clone(), yd_arr.to(orig_dtype).clone()
    if not (bool(torch.all(torch.isfinite(xd_arr)).item()) and bool(torch.all(torch.isfinite(yd_arr)).item())):
        raise ValueError("Distorted coordinates xd, yd must be finite.")

    x = xd_arr.clone()
    y = yd_arr.clone()

    converged = False
    max_res = math.inf
    for _ in range(max_iter):
        fx, fy = brown_conrady_distort(x, y, k1=k1, k2=k2, k3=k3, p1=p1, p2=p2)
        rx = fx - xd_arr
        ry = fy - yd_arr
        res_norm = _safe_hypot(rx, ry)
        max_res = float(torch.max(res_norm.detach()).item())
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
        if bool(torch.any(torch.abs(det.detach()) < 1e-15).item()):
            raise ValueError("Singular Jacobian encountered during Brown-Conrady undistortion.")
        dx = (j22 * rx - j12 * ry) / det
        dy = (-j21 * rx + j11 * ry) / det

        alpha = torch.ones_like(x)
        x_try = x - dx
        y_try = y - dy
        for _ls in range(10):
            fx_t, fy_t = brown_conrady_distort(x_try, y_try, k1=k1, k2=k2, k3=k3, p1=p1, p2=p2)
            res_try = _safe_hypot(fx_t - xd_arr, fy_t - yd_arr)
            worse = res_try > res_norm
            if not bool(torch.any(worse.detach()).item()):
                break
            alpha = torch.where(worse, 0.5 * alpha, alpha)
            x_try = x - alpha * dx
            y_try = y - alpha * dy
        x, y = x_try, y_try

    if not converged:
        fx, fy = brown_conrady_distort(x, y, k1=k1, k2=k2, k3=k3, p1=p1, p2=p2)
        max_res = float(torch.max(_safe_hypot(fx - xd_arr, fy - yd_arr).detach()).item())
        if max_res <= tol:
            converged = True
    if not converged and raise_on_nonconvergence:
        raise ValueError(
            f"Brown-Conrady undistortion failed to converge within {max_iter} iterations "
            f"(max residual {max_res:.3e} > tol {tol:.3e})."
        )

    return x.to(orig_dtype), y.to(orig_dtype)


def jacobian_2d(
    field: Any,
    *,
    is_displacement: bool = True,
    spacing: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Compute 2x2 spatial Jacobian J(p) = D Phi(p) and determinant det(J) (Formula 14)."""
    arr = _as_float_tensor(field)
    if arr.ndim != 3 or arr.shape[0] != 2:
        raise ValueError(f"Expected field shape (2, H, W), got {tuple(arr.shape)}")
    if spacing <= 0.0 or not math.isfinite(spacing):
        raise ValueError(f"spacing must be finite and positive, got {spacing}")

    d0_dy, d0_dx = _gradient_2d(arr[0], spacing)
    d1_dy, d1_dx = _gradient_2d(arr[1], spacing)

    if is_displacement:
        d0_dy = d0_dy + 1.0
        d1_dx = d1_dx + 1.0

    row0 = torch.stack([d0_dy, d0_dx], dim=-1)
    row1 = torch.stack([d1_dy, d1_dx], dim=-1)
    j_mat = torch.stack([row0, row1], dim=-2)
    det_j = d0_dy * d1_dx - d0_dx * d1_dy
    return j_mat, det_j


def jacobian_determinant_barrier(j: Any, *, tau: float = 0.91) -> Tensor:
    """Evaluate normalized Jacobian determinant log barrier b_tau(j) = s - 1 - log(s) (Formula 14)."""
    if tau >= 1.0 or not math.isfinite(tau):
        raise ValueError(f"Barrier threshold tau must be finite and < 1, got {tau}")
    det_arr = _as_float_tensor(j)
    if not bool(torch.all(torch.isfinite(det_arr)).item()) or bool(torch.any(det_arr <= tau).item()):
        raise ValueError(f"Jacobian determinant violates strict finite feasibility j > tau={tau}")
    s = (det_arr - tau) / (1.0 - tau)
    return s - 1.0 - torch.log(s)


def jacobian_barrier_grad_j(j: Any, *, tau: float = 0.91) -> Tensor:
    """Evaluate scalar derivative b_tau'(j) = 1/(1 - tau) - 1/(j - tau) (Formula 14)."""
    if tau >= 1.0 or not math.isfinite(tau):
        raise ValueError(f"Barrier threshold tau must be finite and < 1, got {tau}")
    det_arr = _as_float_tensor(j)
    if not bool(torch.all(torch.isfinite(det_arr)).item()) or bool(torch.any(det_arr <= tau).item()):
        raise ValueError(f"Jacobian determinant violates strict finite feasibility j > tau={tau}")
    return (1.0 / (1.0 - tau)) - (1.0 / (det_arr - tau))


def jacobian_barrier_grad_matrix(j_mat: Any, *, tau: float = 0.91) -> Tensor:
    """Evaluate matrix gradient nabla_J b_tau(det J) = b_tau'(det J) * cof(J) (Formula 14)."""
    mat = _as_float_tensor(j_mat)
    if mat.ndim < 2 or mat.shape[-2:] != (2, 2):
        raise ValueError(f"Expected trailing (2, 2) matrix shape, got {tuple(mat.shape)}")
    det_j = mat[..., 0, 0] * mat[..., 1, 1] - mat[..., 0, 1] * mat[..., 1, 0]
    bp = jacobian_barrier_grad_j(det_j, tau=tau)

    row0 = torch.stack([mat[..., 1, 1], -mat[..., 1, 0]], dim=-1)
    row1 = torch.stack([-mat[..., 0, 1], mat[..., 0, 0]], dim=-1)
    cof = torch.stack([row0, row1], dim=-2)
    return bp[..., None, None] * cof


def thin_plate_bending_energy(
    u: Any,
    *,
    hx: float = 1.0,
    hy: float = 1.0,
    mean: bool = False,
) -> Tensor:
    """Compute 2D thin-plate bending energy E_bend[u] on interior grid points (Formula 15)."""
    if hx <= 0.0 or hy <= 0.0 or not (math.isfinite(hx) and math.isfinite(hy)):
        raise ValueError(f"Grid spacings hx, hy must be finite and positive, got ({hx}, {hy})")
    arr = _as_float_tensor(u)
    if arr.ndim < 2 or arr.shape[-2] < 3 or arr.shape[-1] < 3:
        raise ValueError(f"Expected spatial size at least (3, 3), got shape {tuple(arr.shape)}")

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
        density = torch.sum(density, dim=tuple(range(arr.ndim - 2)))
    if mean:
        return torch.mean(density)
    return torch.sum(density) * (hx * hy)
