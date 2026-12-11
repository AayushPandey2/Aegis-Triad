"""Differentiable PyTorch optimal transport, diffusion, adversarial losses, meta-learning, CAGrad, GARIP-OAdam, EMA, and Gaussian entropy.

Ports verified Phase 1 formulas from ``cloak.optimization`` and ``cloak.objectives.GARIPOAdam``:
- 22: Entropy-regularized optimal transport by log-domain Sinkhorn scaling
- 23: Envelope derivative of the regularized transport value V_eps(C(theta))
- 24: DDPM forward Gaussian marginal and SNR
- 25: Tweedie conditional mean for Gaussian denoising (score and noise forms)
- 26: Relativistic average hinge losses (RaHingeGAN, sum convention) and gradients
- 27: Lazy zero-centered R1 gradient penalty
- 28: One-step first-order MAML (FOMAML)
- 29: Conflict-Averse Gradient Descent (CAGrad, unrescaled convention)
- 30: Exponential moving average (EMA), moving-anchor identity, and GARIP-OAdam
- 42: Differential entropy of a diagonal Gaussian in log-variance coordinates
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Any

import numpy as np
import torch
from torch import Tensor

_NP_FLOAT_DTYPE_MAP: dict[np.dtype[Any], torch.dtype] = {
    np.dtype(np.float16): torch.float16,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float64,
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
    for item in items:
        if isinstance(item, np.ndarray) and item.dtype in _NP_FLOAT_DTYPE_MAP:
            np_dtypes.append(_NP_FLOAT_DTYPE_MAP[item.dtype])

    all_dtypes = tensor_dtypes + np_dtypes
    if all_dtypes:
        dtype = all_dtypes[0]
        for other_dt in all_dtypes[1:]:
            dtype = torch.promote_types(dtype, other_dt)
        return dtype, dev
    return torch.float64, dev


def _as_float_tensor(
    x: Any,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> Tensor:
    if isinstance(x, Tensor):
        target_dtype = (
            dtype if dtype is not None else (x.dtype if x.is_floating_point() else torch.float64)
        )
        target_device = device if device is not None else x.device
        return x.to(dtype=target_dtype, device=target_device)
    if dtype is None:
        if isinstance(x, np.ndarray) and x.dtype in _NP_FLOAT_DTYPE_MAP:
            target_dtype = _NP_FLOAT_DTYPE_MAP[x.dtype]
        else:
            target_dtype = torch.float64
    else:
        target_dtype = dtype
    target_device = device if device is not None else torch.device("cpu")
    return torch.as_tensor(x, dtype=target_dtype, device=target_device)


def _svd_lstsq(a: Tensor, b: Tensor, rcond: float) -> Tensor:
    """Minimum-norm least-squares solve via SVD (compatible across CPU and CUDA)."""
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    if s.numel() == 0:
        out_shape = (a.shape[1],) if b.ndim == 1 else (a.shape[1], b.shape[1])
        return torch.zeros(out_shape, dtype=a.dtype, device=a.device)
    s_max = torch.max(s)
    cutoff = rcond * s_max
    keep = s > cutoff
    inv_s = torch.where(
        keep,
        1.0 / torch.where(keep, s, torch.ones_like(s)),
        torch.zeros_like(s),
    )
    ut_b = torch.matmul(u.transpose(-2, -1), b)
    if b.ndim == 1:
        return torch.matmul(vh.transpose(-2, -1), inv_s * ut_b)
    return torch.matmul(vh.transpose(-2, -1), inv_s.unsqueeze(-1) * ut_b)


@dataclass(frozen=True)
class SinkhornResult:
    """Output bundle from entropy-regularized Sinkhorn optimal transport (Formula 22)."""

    plan: Tensor
    value: Tensor
    raw_cost: float
    entropy: float
    kl_divergence: float
    converged: bool
    iterations: int
    marginal_error: float


def _sinkhorn_solve(
    c_mat: Tensor,
    a_vec: Tensor,
    b_vec: Tensor,
    eps: float,
    max_iter: int,
    tol: float,
) -> tuple[Tensor, float, float, float, float, bool, int, float]:
    with torch.no_grad():
        dev = c_mat.device
        c_f64 = c_mat.detach().to(dtype=torch.float64)
        a_f64 = a_vec.detach().to(dtype=torch.float64)
        b_f64 = b_vec.detach().to(dtype=torch.float64)
        a_f64 = a_f64 / torch.sum(a_f64)
        b_f64 = b_f64 / torch.sum(b_f64)

        log_a = torch.log(a_f64)
        log_b = torch.log(b_f64)

        def _sinkhorn_step(f_cur: Tensor, g_cur: Tensor, neg_c: Tensor) -> tuple[Tensor, Tensor]:
            f_new = log_a - torch.logsumexp(neg_c + g_cur.unsqueeze(0), dim=1)
            g_new = log_b - torch.logsumexp(neg_c + f_new.unsqueeze(1), dim=0)
            return f_new, g_new

        u_pot = torch.zeros(a_f64.numel(), dtype=torch.float64, device=dev)
        v_pot = torch.zeros(b_f64.numel(), dtype=torch.float64, device=dev)
        n_iter = 0
        c_span = float((torch.max(c_f64) - torch.min(c_f64)).item())
        if c_span > 0.0 and eps < 0.05 * c_span and max_iter >= 100:
            eps_curr = 0.1 * c_span
            warm_budget = max_iter // 4
            n_stages = max(1, math.ceil(math.log(eps_curr / eps) / math.log(2.0)))
            iters_per_stage = max(5, min(20, warm_budget // n_stages))
            while eps_curr > 1.5 * eps and n_iter < warm_budget:
                neg_c_stage = -c_f64 / eps_curr
                f_s = u_pot / eps_curr
                g_s = v_pot / eps_curr
                for _ in range(iters_per_stage):
                    f_s, g_s = _sinkhorn_step(f_s, g_s, neg_c_stage)
                    n_iter += 1
                u_pot = f_s * eps_curr
                v_pot = g_s * eps_curr
                eps_curr *= 0.5

        neg_c_over_eps = -c_f64 / eps
        f = u_pot / eps
        g = v_pot / eps

        k_hist = 5
        g_hist: list[Tensor] = []
        r_hist: list[Tensor] = []

        converged = False
        marginal_err = math.inf
        best_err = math.inf
        best_f = f.clone()
        best_g = g.clone()
        stall_checks = 0
        use_aa = True
        rem_iters = max(1, max_iter - n_iter)

        for it in range(1, rem_iters + 1):
            n_iter += 1
            f_next, g_next = _sinkhorn_step(f, g, neg_c_over_eps)
            shift = torch.mean(g_next)
            g_next = g_next - shift
            f_next = f_next + shift

            res = g_next - g
            res_norm = float(torch.linalg.vector_norm(res).item())
            if use_aa:
                g_hist.append(g_next.clone())
                r_hist.append(res.clone())
                if len(g_hist) > k_hist:
                    g_hist.pop(0)
                    r_hist.pop(0)

            f, g = f_next, g_next

            if use_aa and len(r_hist) >= 2 and it % 2 == 0 and res_norm > 0.0:
                r_mat = torch.stack(r_hist, dim=1)
                k_cur = r_mat.shape[1]
                dr_mat = r_mat[:, 1:] - r_mat[:, :-1]
                try:
                    gam = _svd_lstsq(dr_mat, r_mat[:, -1], rcond=1e-12)
                    c_w = torch.empty(k_cur, dtype=torch.float64, device=dev)
                    c_w[0] = gam[0]
                    if k_cur > 2:
                        c_w[1:-1] = gam[1:] - gam[:-1]
                    c_w[-1] = 1.0 - gam[-1]
                    g_aa = torch.matmul(torch.stack(g_hist, dim=1), c_w)
                    if bool(torch.all(torch.isfinite(g_aa)).item()):
                        f_aa, g_aa_next = _sinkhorn_step(f, g_aa, neg_c_over_eps)
                        sh2 = torch.mean(g_aa_next)
                        g_aa_next = g_aa_next - sh2
                        f_aa = f_aa + sh2
                        if float(torch.linalg.vector_norm(g_aa_next - g_aa).item()) < res_norm:
                            p_aa = torch.exp(f_aa.unsqueeze(1) + neg_c_over_eps + g_aa_next.unsqueeze(0))
                            err_aa = max(
                                float(torch.max(torch.abs(torch.sum(p_aa, dim=1) - a_f64)).item()),
                                float(torch.max(torch.abs(torch.sum(p_aa, dim=0) - b_f64)).item()),
                            )
                            if err_aa <= best_err * 2.0 or best_err == math.inf:
                                f, g = f_aa, g_aa_next
                except RuntimeError:
                    pass

            if it % 5 == 0 or it == rem_iters:
                log_p = f.unsqueeze(1) + neg_c_over_eps + g.unsqueeze(0)
                p = torch.exp(log_p)
                err_r = float(torch.max(torch.abs(torch.sum(p, dim=1) - a_f64)).item())
                err_c = float(torch.max(torch.abs(torch.sum(p, dim=0) - b_f64)).item())
                marginal_err = max(err_r, err_c)
                if marginal_err < best_err:
                    best_err = marginal_err
                    best_f = f.clone()
                    best_g = g.clone()
                    stall_checks = 0
                else:
                    stall_checks += 1
                    if use_aa and stall_checks >= 40:
                        f, g = best_f.clone(), best_g.clone()
                        use_aa = False
                        g_hist.clear()
                        r_hist.clear()
                if marginal_err <= tol:
                    converged = True
                    break

        if not converged and best_err < marginal_err:
            f, g = best_f.clone(), best_g.clone()
            marginal_err = best_err

        n_rows, n_cols = a_f64.numel(), b_f64.numel()
        if not converged and n_rows + n_cols <= 64 and max_iter >= 50:
            def _dual_eval(ff: Tensor, gg: Tensor) -> tuple[Tensor, Tensor]:
                lp = ff.unsqueeze(1) + neg_c_over_eps + gg.unsqueeze(0)
                p_eval = torch.exp(lp)
                obj_val = torch.sum(p_eval) - torch.dot(a_f64, ff) - torch.dot(b_f64, gg)
                return obj_val, p_eval

            obj_cur, p_cur = _dual_eval(f, g)
            for _ in range(15):
                r_sum = torch.sum(p_cur, dim=1)
                c_sum = torch.sum(p_cur, dim=0)
                gr = r_sum - a_f64
                gc = c_sum - b_f64
                err_cur = max(
                    float(torch.max(torch.abs(gr)).item()),
                    float(torch.max(torch.abs(gc)).item()),
                )
                if err_cur <= tol:
                    marginal_err = err_cur
                    converged = True
                    break
                grad_vec = torch.cat([gr, gc])
                hess = torch.zeros((n_rows + n_cols, n_rows + n_cols), dtype=torch.float64, device=dev)
                hess[:n_rows, :n_rows] = torch.diag(r_sum)
                hess[n_rows:, n_rows:] = torch.diag(c_sum)
                hess[:n_rows, n_rows:] = p_cur
                hess[n_rows:, :n_rows] = p_cur.transpose(0, 1)
                delta = _svd_lstsq(hess, -grad_vec, rcond=1e-15)
                df_step = delta[:n_rows]
                dg_step = delta[n_rows:]
                slope = float(torch.dot(grad_vec, delta).item())
                if slope >= 0.0:
                    break
                alpha = 1.0
                accepted = False
                for _ls in range(25):
                    fn = f + alpha * df_step
                    gn = g + alpha * dg_step
                    if float(torch.max(fn.unsqueeze(1) + neg_c_over_eps + gn.unsqueeze(0)).item()) < 50.0:
                        obj_n, p_n = _dual_eval(fn, gn)
                        if bool(torch.isfinite(obj_n).item()) and float(obj_n.item()) <= float(obj_cur.item()) + 1e-4 * alpha * slope:
                            sh_n = torch.mean(gn)
                            f = fn + sh_n
                            g = gn - sh_n
                            obj_cur = obj_n
                            p_cur = p_n
                            accepted = True
                            break
                    alpha *= 0.5
                if not accepted:
                    break
                n_iter += 1
                err_new = max(
                    float(torch.max(torch.abs(torch.sum(p_cur, dim=1) - a_f64)).item()),
                    float(torch.max(torch.abs(torch.sum(p_cur, dim=0) - b_f64)).item()),
                )
                if err_new < best_err:
                    best_err = err_new
                    best_f = f.clone()
                    best_g = g.clone()
                if err_new <= tol:
                    marginal_err = err_new
                    converged = True
                    break
            if not converged and best_err < marginal_err:
                f, g = best_f, best_g
                marginal_err = best_err

        log_p = f.unsqueeze(1) + neg_c_over_eps + g.unsqueeze(0)
        p = torch.exp(log_p)
        raw_cost = float(torch.sum(p * c_f64).item())
        pos = p > 0.0
        p_pos = p[pos]
        log_p_pos = log_p[pos]
        entropy = float(-torch.sum(p_pos * log_p_pos).item())
        value = raw_cost - eps * entropy

        log_ab = log_a.unsqueeze(1) + log_b.unsqueeze(0)
        kl_div = float(torch.sum(p_pos * (log_p_pos - log_ab[pos])).item())
        kl_div = max(0.0, kl_div)

        return p, value, raw_cost, entropy, kl_div, converged, n_iter, marginal_err


class SinkhornOTFunction(torch.autograd.Function):
    """Custom autograd Function for Sinkhorn OT using the Envelope Theorem (Formulas 22, 23)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        cost_matrix: Tensor,
        a: Tensor,
        b: Tensor,
        eps: float = 0.05,
        max_iter: int = 4000,
        tol: float = 1e-12,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[Tensor, Tensor]:
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"Entropic regularization eps must be finite and > 0, got {eps}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if tol <= 0.0 or not math.isfinite(tol):
            raise ValueError(f"tol must be finite and > 0, got {tol}")

        a_vec = a.reshape(-1)
        b_vec = b.reshape(-1)
        if cost_matrix.ndim != 2 or cost_matrix.shape != (a_vec.numel(), b_vec.numel()):
            raise ValueError(
                f"cost_matrix shape {tuple(cost_matrix.shape)} incompatible with marginals "
                f"({a_vec.numel()}, {b_vec.numel()})"
            )
        if not bool(torch.all(torch.isfinite(cost_matrix)).item()):
            raise ValueError("cost_matrix must contain only finite entries.")
        if not (
            bool(torch.all(torch.isfinite(a_vec)).item())
            and bool(torch.all(torch.isfinite(b_vec)).item())
        ):
            raise ValueError("Marginals a and b must be finite probability vectors.")
        if bool(torch.any(a_vec <= 0.0).item()) or bool(torch.any(b_vec <= 0.0).item()):
            raise ValueError("Marginals a and b must be strictly positive probability vectors.")

        def _marginal_sum_tol(dt: torch.dtype) -> float:
            if dt in (torch.float16, torch.bfloat16):
                return 5e-3
            if dt == torch.float32:
                return 5e-5
            return 1e-7

        a_tol = _marginal_sum_tol(a.dtype)
        b_tol = _marginal_sum_tol(b.dtype)
        a_sum = float(torch.sum(a_vec.to(torch.float64)).item())
        b_sum = float(torch.sum(b_vec.to(torch.float64)).item())
        if not (
            math.isclose(a_sum, 1.0, rel_tol=a_tol, abs_tol=a_tol)
            and math.isclose(b_sum, 1.0, rel_tol=b_tol, abs_tol=b_tol)
        ):
            raise ValueError("Marginals a and b must each sum to 1.")

        orig_dtype = cost_matrix.dtype
        orig_device = cost_matrix.device
        p_f64, val_f64, raw_cost, entropy, kl_div, converged, n_iter, marginal_err = _sinkhorn_solve(
            cost_matrix, a_vec, b_vec, float(eps), int(max_iter), float(tol)
        )

        value_t = torch.as_tensor(val_f64, dtype=orig_dtype, device=orig_device)
        plan_t = p_f64.to(dtype=orig_dtype, device=orig_device)
        if meta_out is not None:
            meta_out["raw_cost"] = raw_cost
            meta_out["entropy"] = entropy
            meta_out["kl_divergence"] = kl_div
            meta_out["converged"] = converged
            meta_out["iterations"] = n_iter
            meta_out["marginal_error"] = marginal_err

        ctx.save_for_backward(plan_t)
        ctx.mark_non_differentiable(plan_t)
        return value_t, plan_t

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_value: Tensor | None, grad_plan: Tensor | None = None
    ) -> tuple[Tensor | None, None, None, None, None, None, None]:
        del grad_plan
        if grad_value is None:
            return None, None, None, None, None, None, None
        (plan,) = ctx.saved_tensors
        grad_cost = grad_value.to(dtype=plan.dtype, device=plan.device) * plan
        return grad_cost, None, None, None, None, None, None


def sinkhorn_ot(
    cost_matrix: Any,
    a: Any,
    b: Any,
    eps: float,
    *,
    max_iter: int = 4000,
    tol: float = 1e-12,
) -> SinkhornResult:
    """Solve entropy-regularized optimal transport via log-domain Sinkhorn scaling (Formula 22)."""
    dtype, device = _infer_dtype_device(cost_matrix, a, b)
    a_dtype, _ = _infer_dtype_device(a)
    b_dtype, _ = _infer_dtype_device(b)
    c_mat = _as_float_tensor(cost_matrix, dtype=dtype, device=device)
    a_vec = _as_float_tensor(a, dtype=a_dtype, device=device).reshape(-1)
    b_vec = _as_float_tensor(b, dtype=b_dtype, device=device).reshape(-1)
    meta_out: dict[str, Any] = {}
    val_t, plan_t = SinkhornOTFunction.apply(
        c_mat, a_vec, b_vec, float(eps), int(max_iter), float(tol), meta_out
    )
    return SinkhornResult(
        plan=plan_t,
        value=val_t,
        raw_cost=float(meta_out["raw_cost"]),
        entropy=float(meta_out["entropy"]),
        kl_divergence=float(meta_out["kl_divergence"]),
        converged=bool(meta_out["converged"]),
        iterations=int(meta_out["iterations"]),
        marginal_error=float(meta_out["marginal_error"]),
    )


def sinkhorn_envelope_grad(
    cost_matrix: Any,
    a: Any,
    b: Any,
    eps: float,
    *,
    dc_dtheta: Any | None = None,
    max_iter: int = 4000,
    tol: float = 1e-12,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Compute V_eps(C), nabla_C V_eps = P*(C), and optional nabla_theta V_eps (Formula 23)."""
    res = sinkhorn_ot(cost_matrix, a, b, eps, max_iter=max_iter, tol=tol)
    grad_theta: Tensor | None = None
    if dc_dtheta is not None:
        out_dt, out_dev = _infer_dtype_device(res.plan, dc_dtheta)
        jac = _as_float_tensor(dc_dtheta, dtype=out_dt, device=out_dev)
        if jac.shape[:2] != res.plan.shape:
            raise ValueError(
                f"dc_dtheta leading shape {tuple(jac.shape[:2])} must match C shape {tuple(res.plan.shape)}"
            )
        grad_theta = torch.tensordot(res.plan.to(dtype=out_dt), jac, dims=([0, 1], [0, 1]))
    return res.value, res.plan, grad_theta


def ddpm_schedule(betas: Any) -> tuple[Tensor, Tensor]:
    """Compute DDPM alphas = 1 - beta_t and cumulative products alpha_bar_t (Formula 24)."""
    dtype, device = _infer_dtype_device(betas)
    b = _as_float_tensor(betas, dtype=dtype, device=device)
    if b.ndim != 1 or b.numel() == 0:
        raise ValueError("betas must be a non-empty 1D schedule.")
    if not bool(torch.all(torch.isfinite(b)).item()) or bool(
        torch.any((b <= 0.0) | (b >= 1.0)).item()
    ):
        raise ValueError("All beta_t must be finite and satisfy 0 < beta_t < 1.")
    alphas = 1.0 - b
    alpha_bars = torch.cumprod(alphas, dim=0)
    return alphas, alpha_bars


def ddpm_forward_marginal(
    x0: Any,
    alpha_bar_t: Any,
    *,
    eps: Any | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps (Formula 24)."""
    items: list[Any] = [x0]
    if isinstance(alpha_bar_t, Tensor):
        items.append(alpha_bar_t)
    if eps is not None:
        items.append(eps)
    dtype, device = _infer_dtype_device(*items)

    x0_t = _as_float_tensor(x0, dtype=dtype, device=device)
    if isinstance(alpha_bar_t, Tensor):
        ab_t = _as_float_tensor(alpha_bar_t, dtype=dtype, device=device)
        if not bool(torch.all(torch.isfinite(ab_t)).item()) or bool(
            torch.any((ab_t <= 0.0) | (ab_t >= 1.0)).item()
        ):
            raise ValueError("alpha_bar_t must be finite and satisfy 0 < alpha_bar_t < 1.")
    else:
        ab_val = float(alpha_bar_t)
        if not math.isfinite(ab_val) or not (0.0 < ab_val < 1.0):
            raise ValueError(
                f"alpha_bar_t must be finite and satisfy 0 < alpha_bar_t < 1, got {alpha_bar_t}"
            )
        ab_t = torch.as_tensor(ab_val, dtype=dtype, device=device)

    if eps is None:
        if generator is not None and generator.device != device:
            noise = torch.randn(x0_t.shape, dtype=dtype, device=generator.device, generator=generator).to(
                device=device
            )
        else:
            noise = torch.randn(x0_t.shape, dtype=dtype, device=device, generator=generator)
    else:
        noise = _as_float_tensor(eps, dtype=dtype, device=device)
        if noise.shape != x0_t.shape:
            raise ValueError(
                f"eps shape {tuple(noise.shape)} must match x0 shape {tuple(x0_t.shape)}"
            )
    x_t = torch.sqrt(ab_t) * x0_t + torch.sqrt(1.0 - ab_t) * noise
    return x_t, noise


def ddpm_snr(alpha_bar_t: Any) -> Tensor:
    """Compute DDPM signal-to-noise ratio alpha_bar_t / (1 - alpha_bar_t) (Formula 24)."""
    dtype, device = _infer_dtype_device(alpha_bar_t)
    ab = _as_float_tensor(alpha_bar_t, dtype=dtype, device=device)
    if not bool(torch.all(torch.isfinite(ab)).item()) or bool(
        torch.any((ab <= 0.0) | (ab >= 1.0)).item()
    ):
        raise ValueError("alpha_bar_t must be finite and satisfy 0 < alpha_bar_t < 1.")
    return ab / (1.0 - ab)


def tweedie_denoise_score(
    y: Any, score: Any, *, a: float | Tensor, sigma: float | Tensor
) -> Tensor:
    """Evaluate Tweedie MMSE estimator E[x | y] = (y + sigma^2 * score) / a (Formula 25)."""
    items: list[Any] = [y, score]
    if isinstance(a, Tensor):
        items.append(a)
    if isinstance(sigma, Tensor):
        items.append(sigma)
    dtype, device = _infer_dtype_device(*items)

    y_t = _as_float_tensor(y, dtype=dtype, device=device)
    s_t = _as_float_tensor(score, dtype=dtype, device=device)
    if y_t.shape != s_t.shape:
        raise ValueError(f"y shape {tuple(y_t.shape)} must match score shape {tuple(s_t.shape)}")

    a_t = _as_float_tensor(a, dtype=dtype, device=device)
    sig_t = _as_float_tensor(sigma, dtype=dtype, device=device)
    if (
        not bool(torch.all(torch.isfinite(a_t)).item())
        or not bool(torch.all(torch.isfinite(sig_t)).item())
        or bool(torch.any(a_t <= 0.0).item())
        or bool(torch.any(sig_t <= 0.0).item())
    ):
        raise ValueError(f"a and sigma must be finite and > 0, got a={a}, sigma={sigma}")

    return (y_t + (sig_t * sig_t) * s_t) / a_t


def tweedie_denoise_noise(
    y: Any, eps_hat: Any, *, a: float | Tensor, sigma: float | Tensor
) -> Tensor:
    """Evaluate Tweedie MMSE estimator E[x | y] = (y - sigma * E[eps | y]) / a (Formula 25)."""
    items: list[Any] = [y, eps_hat]
    if isinstance(a, Tensor):
        items.append(a)
    if isinstance(sigma, Tensor):
        items.append(sigma)
    dtype, device = _infer_dtype_device(*items)

    y_t = _as_float_tensor(y, dtype=dtype, device=device)
    e_t = _as_float_tensor(eps_hat, dtype=dtype, device=device)
    if y_t.shape != e_t.shape:
        raise ValueError(f"y shape {tuple(y_t.shape)} must match eps_hat shape {tuple(e_t.shape)}")

    a_t = _as_float_tensor(a, dtype=dtype, device=device)
    sig_t = _as_float_tensor(sigma, dtype=dtype, device=device)
    if (
        not bool(torch.all(torch.isfinite(a_t)).item())
        or not bool(torch.all(torch.isfinite(sig_t)).item())
        or bool(torch.any(a_t <= 0.0).item())
        or bool(torch.any(sig_t <= 0.0).item())
    ):
        raise ValueError(f"a and sigma must be finite and > 0, got a={a}, sigma={sigma}")

    return (y_t - sig_t * e_t) / a_t


def relativistic_average_hinge_loss(real_scores: Any, fake_scores: Any) -> tuple[Tensor, Tensor]:
    """Compute relativistic average hinge losses (L_D, L_G) in sum convention (Formula 26)."""
    dtype, device = _infer_dtype_device(real_scores, fake_scores)
    r = _as_float_tensor(real_scores, dtype=dtype, device=device).reshape(-1)
    f = _as_float_tensor(fake_scores, dtype=dtype, device=device).reshape(-1)
    if r.numel() == 0 or f.numel() == 0:
        raise ValueError("real_scores and fake_scores must both be non-empty.")
    r_bar = torch.mean(r)
    f_bar = torch.mean(f)
    cap_r = r - f_bar
    cap_f = f - r_bar

    loss_d = torch.mean(torch.clamp(1.0 - cap_r, min=0.0)) + torch.mean(
        torch.clamp(1.0 + cap_f, min=0.0)
    )
    loss_g = torch.mean(torch.clamp(1.0 + cap_r, min=0.0)) + torch.mean(
        torch.clamp(1.0 - cap_f, min=0.0)
    )
    return loss_d, loss_g


def relativistic_average_hinge_grads(
    real_scores: Any, fake_scores: Any
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute exact subgradients (dLD/dr, dLD/df, dLG/dr, dLG/df) including mean cross-terms (Formula 26)."""
    dtype, device = _infer_dtype_device(real_scores, fake_scores)
    r = _as_float_tensor(real_scores, dtype=dtype, device=device).reshape(-1)
    f = _as_float_tensor(fake_scores, dtype=dtype, device=device).reshape(-1)
    if r.numel() == 0 or f.numel() == 0:
        raise ValueError("real_scores and fake_scores must both be non-empty.")

    nr = float(r.numel())
    nf = float(f.numel())
    r_bar = torch.mean(r)
    f_bar = torch.mean(f)
    cap_r = r - f_bar
    cap_f = f - r_bar

    act_d_r = (1.0 - cap_r > 0.0).to(dtype=dtype)
    act_d_f = (1.0 + cap_f > 0.0).to(dtype=dtype)
    act_g_r = (1.0 + cap_r > 0.0).to(dtype=dtype)
    act_g_f = (1.0 - cap_f > 0.0).to(dtype=dtype)

    dld_dr = -act_d_r / nr - torch.mean(act_d_f) / nr
    dld_df = torch.mean(act_d_r) / nf + act_d_f / nf
    dlg_dr = act_g_r / nr + torch.mean(act_g_f) / nr
    dlg_df = -torch.mean(act_g_r) / nf - act_g_f / nf
    return dld_dr, dld_df, dlg_dr, dlg_df


def lazy_r1_penalty(
    grad_x: Any,
    *,
    gamma: float,
    step: int,
    interval: int = 16,
) -> tuple[Tensor, Tensor]:
    """Compute R1 penalty and lazy k-step scaled R1_lazy preserving second-order autograd (Formula 27)."""
    if gamma < 0.0 or not math.isfinite(gamma):
        raise ValueError(f"gamma must be finite and non-negative, got {gamma}")
    if isinstance(interval, bool) or interval < 1:
        raise ValueError(f"Lazy interval k must be >= 1, got {interval}")
    if isinstance(step, bool) or step < 0:
        raise ValueError(f"step must be >= 0, got {step}")

    dtype, device = _infer_dtype_device(grad_x)
    gx = _as_float_tensor(grad_x, dtype=dtype, device=device)
    if gx.ndim == 0 or gx.shape[0] == 0:
        raise ValueError("grad_x must have a non-empty batch axis 0.")

    flat = gx.reshape(gx.shape[0], -1)
    sq_norms = torch.sum(flat * flat, dim=1)
    r1 = 0.5 * gamma * torch.mean(sq_norms)
    if step % interval == 0:
        r1_lazy = float(interval) * r1
    else:
        r1_lazy = torch.zeros((), dtype=gx.dtype, device=gx.device)
    return r1, r1_lazy


def one_step_fomaml(
    theta: Any,
    support_grads: Sequence[Any],
    query_grad_fn: Callable[[int, Any], Any],
    *,
    alpha: float,
) -> tuple[Any, list[Any]]:
    """Compute one-step first-order MAML meta-gradient g_FOMAML (Formula 28).

    Supports single-tensor ``theta`` (Tensor, NumPy array, or nested numeric sequence)
    as well as multi-tensor ``Sequence[Tensor]`` (e.g., ``list(model.parameters())``)
    and ``Mapping[str, Tensor]``.
    """
    if not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha}")
    if len(support_grads) == 0:
        raise ValueError("support_grads must contain at least one task.")

    if isinstance(theta, Mapping):
        keys = list(theta.keys())
        if len(keys) == 0:
            raise ValueError("theta mapping must be non-empty.")
        adapted_dicts: list[dict[Any, Tensor]] = []
        query_dicts: list[dict[Any, Tensor]] = []
        for idx, sg in enumerate(support_grads):
            if not isinstance(sg, Mapping) or set(sg.keys()) != set(keys):
                raise ValueError(f"Task {idx} support_grad keys must match theta keys.")
            theta_p: dict[Any, Tensor] = {}
            for k in keys:
                th_k = _as_float_tensor(theta[k])
                sg_k = _as_float_tensor(sg[k], dtype=th_k.dtype, device=th_k.device)
                if sg_k.shape != th_k.shape:
                    raise ValueError(
                        f"Task {idx} support_grad[{k!r}] shape {tuple(sg_k.shape)} != {tuple(th_k.shape)}"
                    )
                theta_p[k] = th_k - alpha * sg_k
            adapted_dicts.append(theta_p)
            qg_raw = query_grad_fn(idx, theta_p)
            if not isinstance(qg_raw, Mapping) or set(qg_raw.keys()) != set(keys):
                raise ValueError(f"Task {idx} query_grad keys must match theta keys.")
            qg_dict: dict[Any, Tensor] = {}
            for k in keys:
                th_k = theta_p[k]
                qg_k = _as_float_tensor(qg_raw[k], dtype=th_k.dtype, device=th_k.device)
                if qg_k.shape != th_k.shape:
                    raise ValueError(
                        f"Task {idx} query_grad[{k!r}] shape {tuple(qg_k.shape)} != {tuple(th_k.shape)}"
                    )
                qg_dict[k] = qg_k
            query_dicts.append(qg_dict)
        g_fomaml_dict = {
            k: torch.mean(torch.stack([qd[k] for qd in query_dicts], dim=0), dim=0) for k in keys
        }
        return g_fomaml_dict, adapted_dicts

    is_multi_seq = (
        isinstance(theta, Sequence)
        and not isinstance(theta, (str, bytes))
        and len(theta) > 0
        and isinstance(theta[0], Tensor)
    )
    if is_multi_seq:
        theta_list: list[Tensor] = list(theta)
        adapted_lists: list[list[Tensor]] = []
        query_lists: list[list[Tensor]] = []
        for idx, sg in enumerate(support_grads):
            if not isinstance(sg, Sequence) or len(sg) != len(theta_list):
                raise ValueError(
                    f"Task {idx} support_grad sequence length must match theta ({len(theta_list)})."
                )
            theta_p_list: list[Tensor] = []
            for p_idx, (th_p, sg_p_raw) in enumerate(zip(theta_list, sg, strict=True)):
                sg_p = _as_float_tensor(sg_p_raw, dtype=th_p.dtype, device=th_p.device)
                if sg_p.shape != th_p.shape:
                    raise ValueError(
                        f"Task {idx} param {p_idx} support_grad shape {tuple(sg_p.shape)} != {tuple(th_p.shape)}"
                    )
                theta_p_list.append(th_p - alpha * sg_p)
            adapted_lists.append(theta_p_list)
            qg_raw = query_grad_fn(idx, theta_p_list)
            if not isinstance(qg_raw, Sequence) or len(qg_raw) != len(theta_list):
                raise ValueError(
                    f"Task {idx} query_grad sequence length must match theta ({len(theta_list)})."
                )
            qg_list: list[Tensor] = []
            for p_idx, (th_p, qg_p_raw) in enumerate(zip(theta_list, qg_raw, strict=True)):
                qg_p = _as_float_tensor(qg_p_raw, dtype=th_p.dtype, device=th_p.device)
                if qg_p.shape != th_p.shape:
                    raise ValueError(
                        f"Task {idx} param {p_idx} query_grad shape {tuple(qg_p.shape)} != {tuple(th_p.shape)}"
                    )
                qg_list.append(qg_p)
            query_lists.append(qg_list)
        g_fomaml_list = [
            torch.mean(torch.stack([ql[j] for ql in query_lists], dim=0), dim=0)
            for j in range(len(theta_list))
        ]
        return g_fomaml_list, adapted_lists

    dtype, device = _infer_dtype_device(theta, *support_grads)
    theta_t = _as_float_tensor(theta, dtype=dtype, device=device)
    adapted: list[Tensor] = []
    query_grads: list[Tensor] = []
    for idx, sg in enumerate(support_grads):
        sg_t = _as_float_tensor(sg, dtype=dtype, device=device)
        if sg_t.shape != theta_t.shape:
            raise ValueError(
                f"Task {idx} support_grad shape {tuple(sg_t.shape)} != theta {tuple(theta_t.shape)}"
            )
        theta_p = theta_t - alpha * sg_t
        adapted.append(theta_p)
        qg_t = _as_float_tensor(query_grad_fn(idx, theta_p), dtype=dtype, device=device)
        if qg_t.shape != theta_t.shape:
            raise ValueError(
                f"Task {idx} query_grad shape {tuple(qg_t.shape)} != theta {tuple(theta_t.shape)}"
            )
        query_grads.append(qg_t)
    g_fomaml = torch.mean(torch.stack(query_grads, dim=0), dim=0)
    return g_fomaml, adapted


def _min_norm_polyhedron(
    a_mat: Tensor,
    rhs: Tensor,
    max_norm: float,
    max_active_iters: int = 200,
) -> tuple[bool, Tensor | None, Tensor]:
    """Solve min { 0.5 ||u||_2^2 : A u >= rhs } via primal-dual active-set QP in float64."""
    with torch.no_grad():
        dev = a_mat.device
        m, p = a_mat.shape
        if bool(torch.all(rhs <= 1e-15).item()):
            return (
                True,
                torch.zeros(p, dtype=torch.float64, device=dev),
                torch.zeros(m, dtype=torch.float64, device=dev),
            )

        mu = torch.zeros(m, dtype=torch.float64, device=dev)
        u = torch.zeros(p, dtype=torch.float64, device=dev)
        active = torch.zeros(m, dtype=torch.bool, device=dev)
        rhs_scale = max(1.0, float(torch.max(torch.abs(rhs)).item()))
        inf_t = torch.full((m,), float("inf"), dtype=torch.float64, device=dev)

        for _ in range(max_active_iters):
            grad = torch.matmul(a_mat, u) - rhs
            u_norm = float(torch.linalg.vector_norm(u).item())
            inactive_grad = torch.where(~active, grad, inf_t)
            idx = int(torch.argmin(inactive_grad).item())
            if float(inactive_grad[idx].item()) >= -1e-12 * rhs_scale:
                if u_norm <= max_norm + 1e-12 * max(1.0, max_norm):
                    return True, u, mu
                return False, None, mu

            active[idx] = True

            for _inner in range(m + 10):
                idx_p = torch.nonzero(active, as_tuple=True)[0]
                ap = a_mat[idx_p]
                rhsp = rhs[idx_p]

                u_s = _svd_lstsq(ap, rhsp, rcond=1e-15)
                res_eq = rhsp - torch.matmul(ap, u_s)
                res_norm = float(torch.linalg.vector_norm(res_eq).item())
                if res_norm > 1e-11 * (1.0 + float(torch.linalg.vector_norm(rhsp).item())):
                    neg_mask = res_eq < -1e-12 * res_norm
                    if not bool(torch.any(neg_mask).item()):
                        witness = torch.zeros(m, dtype=torch.float64, device=dev)
                        witness[idx_p] = torch.clamp(res_eq, min=0.0)
                        return False, None, witness
                    ratios = -mu[idx_p[neg_mask]] / res_eq[neg_mask]
                    alpha = float(torch.min(ratios).item())
                    mu[idx_p] = torch.clamp(mu[idx_p] + alpha * res_eq, min=0.0)
                    max_mu = float(torch.max(mu[idx_p]).item())
                    drop = (mu[idx_p] <= 1e-14 * max(1.0, max_mu)) & neg_mask
                    if not bool(torch.any(drop).item()):
                        neg_indices = torch.nonzero(neg_mask, as_tuple=True)[0]
                        active[idx_p[neg_indices[int(torch.argmin(ratios).item())]]] = False
                    else:
                        active[idx_p[drop]] = False
                    mu[~active] = 0.0
                    if not bool(torch.any(active).item()):
                        u = torch.zeros(p, dtype=torch.float64, device=dev)
                        break
                    continue

                s_p = _svd_lstsq(ap.transpose(0, 1), u_s, rcond=1e-15)
                s_scale = max(1.0, float(torch.max(torch.abs(s_p)).item()))
                neg_s = s_p < -1e-12 * s_scale
                if not bool(torch.any(neg_s).item()):
                    mu.zero_()
                    mu[idx_p] = torch.clamp(s_p, min=0.0)
                    u = u_s
                    if (
                        float(torch.linalg.vector_norm(u_s).item())
                        > max_norm + 1e-11 * max(1.0, max_norm)
                    ):
                        return False, None, mu
                    break

                diff = s_p - mu[idx_p]
                move_neg = neg_s & (diff < -1e-15 * s_scale)
                if not bool(torch.any(move_neg).item()):
                    drop_i = idx_p[int(torch.argmin(s_p).item())]
                    active[drop_i] = False
                    mu[drop_i] = 0.0
                else:
                    ratios = -mu[idx_p[move_neg]] / diff[move_neg]
                    alpha = float(torch.min(ratios).item())
                    mu[idx_p] = torch.clamp(mu[idx_p] + alpha * diff, min=0.0)
                    drop = (mu[idx_p] <= 1e-14 * s_scale) & move_neg
                    if not bool(torch.any(drop).item()):
                        mn_idx = torch.nonzero(move_neg, as_tuple=True)[0]
                        active[idx_p[mn_idx[int(torch.argmin(ratios).item())]]] = False
                    else:
                        active[idx_p[drop]] = False
                    mu[~active] = 0.0
                if not bool(torch.any(active).item()):
                    u = torch.zeros(p, dtype=torch.float64, device=dev)
                    break

        u_norm = float(torch.linalg.vector_norm(u).item())
        if (
            bool(torch.all(torch.matmul(a_mat, u) >= rhs - 1e-10 * rhs_scale).item())
            and u_norm <= max_norm + 1e-10 * max(1.0, max_norm)
        ):
            return True, u, mu
        return False, None, mu


@dataclass(frozen=True)
class CAGradResult:
    """Output bundle from Conflict-Averse Gradient Descent (Formula 29)."""

    direction: Tensor
    weights: Tensor
    dual_value: float
    primal_value: float


def cagrad_direction(
    grads: Any,
    *,
    c: float = 0.5,
    max_iter: int = 2000,
    tol: float = 1e-12,
) -> CAGradResult:
    """Compute Conflict-Averse Gradient Descent direction d* (unrescaled convention, Formula 29)."""
    if not math.isfinite(c) or not (0.0 <= c < 1.0):
        raise ValueError(
            f"CAGrad conflict parameter c must be finite and satisfy 0 <= c < 1, got {c}"
        )
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol must be finite and > 0, got {tol}")

    orig_dtype, orig_device = _infer_dtype_device(grads)
    g_in = _as_float_tensor(grads, dtype=orig_dtype, device=orig_device)
    if g_in.ndim != 2 or g_in.shape[0] == 0 or g_in.shape[1] == 0:
        raise ValueError(f"Expected 2D grads tensor of shape (K, D), got {tuple(g_in.shape)}")
    if not bool(torch.all(torch.isfinite(g_in)).item()):
        raise ValueError("grads must contain only finite entries.")

    with torch.no_grad():
        g_mat = g_in.detach().to(dtype=torch.float64)
        k_tasks, _ = g_mat.shape
        g0 = torch.mean(g_mat, dim=0)
        g0_norm = float(torch.linalg.vector_norm(g0).item())
        r = c * g0_norm

        if g0_norm == 0.0:
            w_unif = torch.full((k_tasks,), 1.0 / k_tasks, dtype=orig_dtype, device=orig_device)
            return CAGradResult(
                direction=g0.to(dtype=orig_dtype, device=orig_device),
                weights=w_unif,
                dual_value=0.0,
                primal_value=0.0,
            )

        if c == 0.0:
            dots = torch.matmul(g_mat, g0)
            i_min = int(torch.argmin(dots).item())
            w_min = torch.zeros(k_tasks, dtype=orig_dtype, device=orig_device)
            w_min[i_min] = 1.0
            primal_val = float(dots[i_min].item())
            return CAGradResult(
                direction=g0.to(dtype=orig_dtype, device=orig_device),
                weights=w_min,
                dual_value=primal_val,
                primal_value=primal_val,
            )

        if k_tasks == 1:
            val = (1.0 + c) * g0_norm * g0_norm
            return CAGradResult(
                direction=((1.0 + c) * g0).to(dtype=orig_dtype, device=orig_device),
                weights=torch.tensor([1.0], dtype=orig_dtype, device=orig_device),
                dual_value=val,
                primal_value=val,
            )

        g_n = g_mat / g0_norm
        g0_n = g0 / g0_norm
        b_n = torch.matmul(g_n, g0_n)

        q_basis, r_tri = torch.linalg.qr(g_n.transpose(0, 1), mode="reduced")
        g_red = r_tri.transpose(0, 1)  # (K, p)
        row_norms = torch.linalg.vector_norm(g_red, dim=1)
        max_rn = float(torch.max(row_norms).item())
        zero_rows = row_norms <= 1e-15 * max_rn

        t_lo = float(torch.min(b_n).item())
        t_hi = 1.0 + c
        if bool(torch.any(zero_rows).item()):
            t_hi = min(t_hi, 0.0)

        nonzero_idx = torch.nonzero(~zero_rows, as_tuple=True)[0]
        a_hat = g_red[nonzero_idx] / row_norms[nonzero_idx].unsqueeze(1)

        best_u_red = torch.zeros(g_red.shape[1], dtype=torch.float64, device=orig_device)
        best_w = torch.zeros(k_tasks, dtype=torch.float64, device=orig_device)
        if bool(torch.any(zero_rows).item()):
            first_zero = int(torch.nonzero(zero_rows, as_tuple=True)[0][0].item())
            best_w[first_zero] = 1.0
        else:
            best_w[int(torch.argmin(b_n).item())] = 1.0

        def _dual_val_norm(w: Tensor) -> float:
            gw_r = torch.matmul(g_red.transpose(0, 1), w)
            return float(torch.dot(b_n, w).item()) + c * float(
                torch.linalg.vector_norm(gw_r).item()
            )

        best_dual = _dual_val_norm(best_w)
        active_budget = max(50, min(max_iter, 4 * k_tasks + 100))
        bisect_tol = min(tol, 1e-13)

        for _ in range(64):
            if t_hi - t_lo <= bisect_tol * max(1.0, abs(t_hi)):
                break
            t_mid = 0.5 * (t_lo + t_hi)
            rhs = (t_mid - b_n[nonzero_idx]) / row_norms[nonzero_idx]
            ok, u_red, mu = _min_norm_polyhedron(
                a_hat, rhs, max_norm=c, max_active_iters=active_budget
            )
            if ok and u_red is not None:
                t_lo = t_mid
                best_u_red = u_red
            else:
                t_hi = t_mid
                if float(torch.sum(mu).item()) > 0.0:
                    w_cand = torch.zeros(k_tasks, dtype=torch.float64, device=orig_device)
                    w_cand[nonzero_idx] = mu / row_norms[nonzero_idx]
                    s_w = float(torch.sum(w_cand).item())
                    if s_w > 0.0:
                        w_cand = w_cand / s_w
                        dv = _dual_val_norm(w_cand)
                        if dv < best_dual:
                            best_dual = dv
                            best_w = w_cand

        u_norm = float(torch.linalg.vector_norm(best_u_red).item())
        if u_norm > c:
            best_u_red = best_u_red * (c / u_norm)
        d_star = g0 + g0_norm * torch.matmul(q_basis, best_u_red)

        g_w = torch.matmul(g_mat.transpose(0, 1), best_w)
        g_w_norm = float(torch.linalg.vector_norm(g_w).item())
        if g_w_norm > 1e-12 * g0_norm:
            d_dual = g0 + r * (g_w / g_w_norm)
            if float(torch.min(torch.matmul(g_mat, d_dual)).item()) > float(
                torch.min(torch.matmul(g_mat, d_star)).item()
            ):
                d_star = d_dual

        primal_val = float(torch.min(torch.matmul(g_mat, d_star)).item())
        dual_val = float(torch.dot(g0, g_w).item()) + r * g_w_norm
        return CAGradResult(
            direction=d_star.to(dtype=orig_dtype, device=orig_device),
            weights=best_w.to(dtype=orig_dtype, device=orig_device),
            dual_value=dual_val,
            primal_value=primal_val,
        )


def ema_update(m_prev: Any, z_t: Any, *, rho: float) -> Tensor:
    """Perform one EMA step m_t = (1 - rho) m_{t-1} + rho z_t (Formula 30)."""
    if not (0.0 < rho <= 1.0) or not math.isfinite(rho):
        raise ValueError(f"EMA weight rho must satisfy 0 < rho <= 1, got {rho}")
    dtype, device = _infer_dtype_device(m_prev, z_t)
    m = _as_float_tensor(m_prev, dtype=dtype, device=device)
    z = _as_float_tensor(z_t, dtype=dtype, device=device)
    return (1.0 - rho) * m + rho * z


def ema_unrolled(m0: Any, z_stream: Sequence[Any], *, rho: float) -> Tensor:
    """Evaluate closed-form unrolled EMA m_t = (1-rho)^t m_0 + rho sum_{k=1}^t (1-rho)^{t-k} z_k (Formula 30)."""
    if not (0.0 < rho <= 1.0) or not math.isfinite(rho):
        raise ValueError(f"EMA weight rho must satisfy 0 < rho <= 1, got {rho}")
    dtype, device = _infer_dtype_device(m0, *z_stream)
    t = len(z_stream)
    acc = ((1.0 - rho) ** t) * _as_float_tensor(m0, dtype=dtype, device=device)
    for k, z_k in enumerate(z_stream, start=1):
        z_t = _as_float_tensor(z_k, dtype=dtype, device=device)
        acc = acc + rho * ((1.0 - rho) ** (t - k)) * z_t
    return acc


def moving_anchor_blend(
    p_t: Any, m_t: Any, *, lam_t: float, rho: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute moving-anchor blend z_{t+1}, updated anchor m_{t+1}, and gap z_{t+1} - m_{t+1} (Formula 30).

    Satisfies exact identity z_{t+1} - m_{t+1} = (1 - rho)(1 - lam_t)(p_t - m_t).
    """
    if not (0.0 <= lam_t <= 1.0) or not math.isfinite(lam_t):
        raise ValueError(f"Blend coefficient lam_t must satisfy 0 <= lam_t <= 1, got {lam_t}")
    if not (0.0 < rho <= 1.0) or not math.isfinite(rho):
        raise ValueError(f"EMA weight rho must satisfy 0 < rho <= 1, got {rho}")
    dtype, device = _infer_dtype_device(p_t, m_t)
    p = _as_float_tensor(p_t, dtype=dtype, device=device)
    m = _as_float_tensor(m_t, dtype=dtype, device=device)
    z_next = (1.0 - lam_t) * p + lam_t * m
    m_next = (1.0 - rho) * m + rho * z_next
    gap_next = z_next - m_next
    return z_next, m_next, gap_next


def diagonal_gaussian_entropy(log_vars: Any) -> Tensor:
    """Compute differential entropy h(Z) = (d/2) log(2 pi e) + (1/2) sum l_i in nats (Formula 42)."""
    dtype, device = _infer_dtype_device(log_vars)
    lv = _as_float_tensor(log_vars, dtype=dtype, device=device).reshape(-1)
    if lv.numel() == 0:
        raise ValueError("log_vars must be non-empty.")
    if not bool(torch.all(torch.isfinite(lv)).item()):
        raise ValueError("All log-variances must be finite.")
    d = lv.numel()
    const = torch.as_tensor(0.5 * d * math.log(2.0 * math.pi * math.e), dtype=dtype, device=device)
    return const + 0.5 * torch.sum(lv)


def diagonal_gaussian_entropy_grad(log_vars: Any) -> Tensor:
    """Return exact gradient dh/d(log_vars) = 0.5 * 1 (Formula 42)."""
    dtype, device = _infer_dtype_device(log_vars)
    lv = _as_float_tensor(log_vars, dtype=dtype, device=device)
    if lv.numel() == 0:
        raise ValueError("log_vars must be non-empty.")
    return torch.full_like(lv, 0.5)


class GARIPOAdam(torch.optim.Optimizer):
    """Stage-1B / Stage-2 GARIP-OAdam Minimax Optimizer (Optimistic Adam + Halpern EMA Anchor, Formula 30).

    Update at step t >= 1:
      1. Adam moment estimates m_t, v_t -> bias-corrected step u_t = m_hat_t / (sqrt(v_hat_t) + eps)
      2. Optimistic Adam tentative point:
         p_t = theta_t - lr * u_1 (t == 1) else theta_t - 2*lr*u_t + lr*u_{t-1}
      3. Halpern EMA anchor blend (Formula 30):
           lam_t = max(lam_min, lam_init / (1 + t / lam_decay))
           theta_{t+1} = (1 - lam_t) * p_t + lam_t * ema_t
           ema_{t+1}   = (1 - rho) * ema_t + rho * theta_{t+1}
         satisfying exact identity theta_{t+1} - ema_{t+1} = (1 - rho)(1 - lam_t)(p_t - ema_t).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 0.03,
        betas: tuple[float, float] = (0.0, 0.999),
        eps: float = 1e-8,
        ema_rho: float = 0.05,
        lam_init: float = 0.05,
        lam_min: float = 0.005,
        lam_decay: float = 500.0,
    ) -> None:
        self._validate_hyperparams(
            lr=lr,
            betas=betas,
            eps=eps,
            ema_rho=ema_rho,
            lam_init=lam_init,
            lam_min=lam_min,
            lam_decay=lam_decay,
        )
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "ema_rho": ema_rho,
            "lam_init": lam_init,
            "lam_min": lam_min,
            "lam_decay": lam_decay,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            self._validate_hyperparams(
                lr=group["lr"],
                betas=group["betas"],
                eps=group["eps"],
                ema_rho=group["ema_rho"],
                lam_init=group["lam_init"],
                lam_min=group["lam_min"],
                lam_decay=group["lam_decay"],
            )
            for p in group["params"]:
                self._init_param_state(p)
        self.last_step_info: dict[str, float | int] = {}

    @staticmethod
    def _validate_hyperparams(
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        ema_rho: float,
        lam_init: float,
        lam_min: float,
        lam_decay: float,
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be finite and > 0, got {lr}")
        beta1, beta2 = betas
        if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
            raise ValueError(f"beta1, beta2 must lie in [0, 1), got ({beta1}, {beta2})")
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be finite and > 0, got {eps}")
        if not (0.0 < ema_rho <= 1.0) or not math.isfinite(ema_rho):
            raise ValueError(f"ema_rho must lie in (0, 1], got {ema_rho}")
        if not (0.0 <= lam_min <= lam_init <= 1.0) or not (
            math.isfinite(lam_min) and math.isfinite(lam_init)
        ):
            raise ValueError(f"Expected 0 <= lam_min <= lam_init <= 1, got ({lam_min}, {lam_init})")
        if lam_decay <= 0.0 or not math.isfinite(lam_decay):
            raise ValueError(f"lam_decay must be finite and > 0, got {lam_decay}")

    @staticmethod
    def _work_dtype(p: Tensor) -> torch.dtype:
        return torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype

    def _init_param_state(self, p: Tensor) -> None:
        state = self.state[p]
        work_dtype = self._work_dtype(p)
        if len(state) == 0:
            state["step"] = 0
            state["exp_avg"] = torch.zeros(p.shape, dtype=work_dtype, device=p.device)
            state["exp_avg_sq"] = torch.zeros(p.shape, dtype=work_dtype, device=p.device)
            state["u_prev"] = torch.zeros(p.shape, dtype=work_dtype, device=p.device)
            state["ema_anchor"] = p.detach().to(dtype=work_dtype, device=p.device).clone()
        else:
            step_val = state.get("step", 0)
            if isinstance(step_val, Tensor):
                state["step"] = int(step_val.item())
            else:
                state["step"] = int(step_val)
            for key in ("exp_avg", "exp_avg_sq", "u_prev", "ema_anchor"):
                t = state[key]
                if t.dtype != work_dtype or t.device != p.device:
                    state[key] = t.detach().to(dtype=work_dtype, device=p.device).clone()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state while preserving ``float32`` mixed-precision state tensors."""
        sd = state_dict.copy()
        for pre_hook in getattr(self, "_optimizer_load_state_dict_pre_hooks", {}).values():
            hook_result = pre_hook(self, sd)
            if hook_result is not None:
                sd = hook_result

        groups = self.param_groups
        saved_groups = copy.deepcopy(sd["param_groups"])
        if len(groups) != len(saved_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        if any(len(g["params"]) != len(sg["params"]) for g, sg in zip(groups, saved_groups, strict=True)):
            raise ValueError(
                "loaded state dict contains a parameter group that doesn't match the size of optimizer's group"
            )

        id_map = dict(
            zip(
                chain.from_iterable(g["params"] for g in saved_groups),
                chain.from_iterable(g["params"] for g in groups),
                strict=True,
            )
        )

        loaded_state: defaultdict[Tensor, dict[Any, Any]] = defaultdict(dict)
        for k, v in sd["state"].items():
            if k in id_map:
                param = id_map[k]
                work_dtype = self._work_dtype(param)
                param_state: dict[Any, Any] = {}
                for sk, sv in v.items():
                    if sk == "step":
                        param_state[sk] = int(sv.item()) if isinstance(sv, Tensor) else int(sv)
                    elif isinstance(sv, Tensor):
                        if param.is_floating_point():
                            param_state[sk] = sv.detach().to(dtype=work_dtype, device=param.device).clone()
                        else:
                            param_state[sk] = sv.detach().to(device=param.device).clone()
                    else:
                        param_state[sk] = copy.deepcopy(sv)
                loaded_state[param] = param_state
            else:
                loaded_state[k] = copy.deepcopy(v)

        def _update_group(group: dict[str, Any], new_group: dict[str, Any]) -> dict[str, Any]:
            new_group["params"] = group["params"]
            if "param_names" in group and "param_names" not in new_group:
                new_group["param_names"] = group["param_names"]
            return new_group

        param_groups = [_update_group(g, ng) for g, ng in zip(groups, saved_groups, strict=True)]
        self.__setstate__({"state": loaded_state, "param_groups": param_groups})

        for post_hook in getattr(self, "_optimizer_load_state_dict_post_hooks", {}).values():
            post_hook(self)

    def ema_anchor(self, p: Tensor) -> Tensor:
        """Return the current EMA anchor tensor for parameter ``p``."""
        self._init_param_state(p)
        return self.state[p]["ema_anchor"]

    @staticmethod
    def anchor_lambda(step: int, *, lam_init: float, lam_min: float, lam_decay: float) -> float:
        """Evaluate Halpern EMA anchor schedule lam_t = max(lam_min, lam_init / (1 + t / lam_decay))."""
        return max(lam_min, lam_init / (1.0 + float(step) / lam_decay))

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:  # type: ignore[override]
        loss: Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        max_gap = 0.0
        last_step = 0
        last_lam = 0.0
        last_rho = 0.0
        updated = False

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            rho = float(group["ema_rho"])
            lam_init = float(group["lam_init"])
            lam_min = float(group["lam_min"])
            lam_decay = float(group["lam_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("GARIPOAdam does not support sparse gradients.")
                if not bool(torch.all(torch.isfinite(p.grad)).item()):
                    raise ValueError("grad must contain only finite entries.")

                self._init_param_state(p)
                state = self.state[p]
                work_dtype = (
                    torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype
                )

                state["step"] = int(state["step"]) + 1
                t = int(state["step"])

                g = p.grad.detach().to(dtype=work_dtype)
                p_work = p.detach().to(dtype=work_dtype)
                m1: Tensor = state["exp_avg"]
                v2: Tensor = state["exp_avg_sq"]
                u_prev: Tensor = state["u_prev"]
                ema_t: Tensor = state["ema_anchor"]

                m1.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v2.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                m_hat = m1 / (1.0 - beta1**t)
                v_hat = v2 / (1.0 - beta2**t)
                u_t = m_hat / (torch.sqrt(v_hat) + eps)

                if t == 1:
                    p_t = p_work - lr * u_t
                else:
                    p_t = p_work - 2.0 * lr * u_t + lr * u_prev
                u_prev.copy_(u_t)

                lam_t = self.anchor_lambda(
                    t, lam_init=lam_init, lam_min=lam_min, lam_decay=lam_decay
                )
                z_next = (1.0 - lam_t) * p_t + lam_t * ema_t
                ema_next = (1.0 - rho) * ema_t + rho * z_next
                if z_next.numel() > 0:
                    gap = float(torch.max(torch.abs(z_next - ema_next)).item())
                    max_gap = max(max_gap, gap)

                p.copy_(z_next.to(dtype=p.dtype))
                ema_t.copy_(ema_next)

                last_step = t
                last_lam = lam_t
                last_rho = rho
                updated = True

        if updated:
            self.last_step_info = {
                "step": last_step,
                "lam_t": last_lam,
                "ema_rho": last_rho,
                "max_anchor_gap": max_gap,
            }
        return loss
