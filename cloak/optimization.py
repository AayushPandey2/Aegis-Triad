"""Optimal transport, diffusion, adversarial losses, meta-learning, CAGrad, EMA, and Gaussian entropy.

Implements verified formulas:
- 22: Entropy-regularized optimal transport by log-domain Sinkhorn scaling
- 23: Envelope derivative of the regularized transport value V_eps(C(theta))
- 24: DDPM forward Gaussian marginal and SNR
- 25: Tweedie conditional mean for Gaussian denoising (score and noise forms)
- 26: Relativistic average hinge losses (RaHingeGAN, sum convention) and gradients
- 27: Lazy zero-centered R1 gradient penalty
- 28: One-step first-order MAML (FOMAML)
- 29: Conflict-Averse Gradient Descent (CAGrad, unrescaled convention)
- 30: Exponential moving average (EMA) and moving-anchor identity
- 42: Differential entropy of a diagonal Gaussian in log-variance coordinates
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _logsumexp(a: NDArray[np.float64], axis: int) -> NDArray[np.float64]:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


@dataclass(frozen=True)
class SinkhornResult:
    """Output bundle from entropy-regularized Sinkhorn optimal transport (Formula 22)."""

    plan: NDArray[np.float64]
    value: float
    raw_cost: float
    entropy: float
    kl_divergence: float
    converged: bool
    iterations: int
    marginal_error: float


def sinkhorn_ot(
    cost_matrix: ArrayLike,
    a: ArrayLike,
    b: ArrayLike,
    eps: float,
    *,
    max_iter: int = 4000,
    tol: float = 1e-12,
) -> SinkhornResult:
    """Solve entropy-regularized optimal transport via log-domain Sinkhorn scaling (Formula 22).

    Solves V_eps(C) = min_{P in U(a, b)} { <P, C> - eps * H(P) } with
    H(P) = -sum_{ij} P_{ij} log P_{ij}.
    """
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"Entropic regularization eps must be finite and > 0, got {eps}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol must be finite and > 0, got {tol}")
    c_mat = np.asarray(cost_matrix, dtype=np.float64)
    a_vec = np.asarray(a, dtype=np.float64).reshape(-1)
    b_vec = np.asarray(b, dtype=np.float64).reshape(-1)
    if c_mat.ndim != 2 or c_mat.shape != (a_vec.size, b_vec.size):
        raise ValueError(
            f"cost_matrix shape {c_mat.shape} incompatible with marginals ({a_vec.size}, {b_vec.size})"
        )
    if not np.all(np.isfinite(c_mat)):
        raise ValueError("cost_matrix must contain only finite entries.")
    if not (np.all(np.isfinite(a_vec)) and np.all(np.isfinite(b_vec))):
        raise ValueError("Marginals a and b must be finite probability vectors.")
    if np.any(a_vec <= 0.0) or np.any(b_vec <= 0.0):
        raise ValueError("Marginals a and b must be strictly positive probability vectors.")
    if not (math.isclose(float(np.sum(a_vec)), 1.0, rel_tol=1e-7, abs_tol=1e-7)
            and math.isclose(float(np.sum(b_vec)), 1.0, rel_tol=1e-7, abs_tol=1e-7)):
        raise ValueError("Marginals a and b must each sum to 1.")

    log_a = np.log(a_vec)
    log_b = np.log(b_vec)

    def _sinkhorn_step(
        f_cur: NDArray[np.float64], g_cur: NDArray[np.float64], neg_c: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        f_new = log_a - _logsumexp(neg_c + g_cur[None, :], axis=1)
        g_new = log_b - _logsumexp(neg_c + f_new[:, None], axis=0)
        return f_new, g_new

    # Optional epsilon-scaling warm-start when eps is much smaller than the cost range
    u_pot = np.zeros(a_vec.size, dtype=np.float64)
    v_pot = np.zeros(b_vec.size, dtype=np.float64)
    n_iter = 0
    c_span = float(np.max(c_mat) - np.min(c_mat))
    if c_span > 0.0 and eps < 0.05 * c_span and max_iter >= 100:
        eps_curr = 0.1 * c_span
        warm_budget = max_iter // 4
        n_stages = max(1, int(math.ceil(math.log(eps_curr / eps) / math.log(2.0))))
        iters_per_stage = max(5, min(20, warm_budget // n_stages))
        while eps_curr > 1.5 * eps and n_iter < warm_budget:
            neg_c_stage = -c_mat / eps_curr
            f_s = u_pot / eps_curr
            g_s = v_pot / eps_curr
            for _ in range(iters_per_stage):
                f_s, g_s = _sinkhorn_step(f_s, g_s, neg_c_stage)
                n_iter += 1
            u_pot = f_s * eps_curr
            v_pot = g_s * eps_curr
            eps_curr *= 0.5

    neg_c_over_eps = -c_mat / eps
    f = u_pot / eps
    g = v_pot / eps

    # Safeguarded Anderson acceleration (history depth 5) on gauge-centered dual potential g
    k_hist = 5
    g_hist: list[NDArray[np.float64]] = []
    r_hist: list[NDArray[np.float64]] = []

    converged = False
    marginal_err = math.inf
    rem_iters = max(1, max_iter - n_iter)
    for it in range(1, rem_iters + 1):
        n_iter += 1
        f_next, g_next = _sinkhorn_step(f, g, neg_c_over_eps)
        shift = float(np.mean(g_next))
        g_next = g_next - shift
        f_next = f_next + shift

        res = g_next - g
        res_norm = float(np.linalg.norm(res))
        g_hist.append(g_next.copy())
        r_hist.append(res.copy())
        if len(g_hist) > k_hist:
            g_hist.pop(0)
            r_hist.pop(0)

        f, g = f_next, g_next

        if len(r_hist) >= 2 and it % 2 == 0 and res_norm > 0.0:
            r_mat = np.column_stack(r_hist)
            k_cur = r_mat.shape[1]
            dr_mat = r_mat[:, 1:] - r_mat[:, :-1]
            try:
                gam, _, _, _ = np.linalg.lstsq(dr_mat, r_mat[:, -1], rcond=1e-12)
                c_w = np.empty(k_cur, dtype=np.float64)
                c_w[0] = gam[0]
                if k_cur > 2:
                    c_w[1:-1] = gam[1:] - gam[:-1]
                c_w[-1] = 1.0 - gam[-1]
                g_aa = np.column_stack(g_hist) @ c_w
                if np.all(np.isfinite(g_aa)):
                    f_aa, g_aa_next = _sinkhorn_step(f, g_aa, neg_c_over_eps)
                    sh2 = float(np.mean(g_aa_next))
                    g_aa_next = g_aa_next - sh2
                    f_aa = f_aa + sh2
                    if float(np.linalg.norm(g_aa_next - g_aa)) < res_norm:
                        f, g = f_aa, g_aa_next
            except np.linalg.LinAlgError:
                pass

        if it % 5 == 0 or it == rem_iters:
            log_p = f[:, None] + neg_c_over_eps + g[None, :]
            p = np.exp(log_p)
            err_r = float(np.max(np.abs(np.sum(p, axis=1) - a_vec)))
            err_c = float(np.max(np.abs(np.sum(p, axis=0) - b_vec)))
            marginal_err = max(err_r, err_c)
            if marginal_err <= tol:
                converged = True
                break

    log_p = f[:, None] + neg_c_over_eps + g[None, :]
    p = np.exp(log_p)
    raw_cost = float(np.sum(p * c_mat))
    # H(P) = -sum P_ij log P_ij with 0 log 0 = 0
    pos = p > 0.0
    entropy = float(-np.sum(p[pos] * log_p[pos]))
    value = raw_cost - eps * entropy

    kl_div = float(np.sum(p[pos] * (log_p[pos] - (log_a[:, None] + log_b[None, :])[pos])))
    # Numerically clamp tiny negative rounding noise
    kl_div = max(0.0, kl_div)

    return SinkhornResult(
        plan=p,
        value=value,
        raw_cost=raw_cost,
        entropy=entropy,
        kl_divergence=kl_div,
        converged=converged,
        iterations=n_iter,
        marginal_error=marginal_err,
    )


def sinkhorn_envelope_grad(
    cost_matrix: ArrayLike,
    a: ArrayLike,
    b: ArrayLike,
    eps: float,
    *,
    dc_dtheta: ArrayLike | None = None,
    max_iter: int = 4000,
    tol: float = 1e-12,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64] | None]:
    """Compute V_eps(C), nabla_C V_eps = P*(C), and optional nabla_theta V_eps (Formula 23).

    Args:
        cost_matrix: Cost matrix C of shape (m, n).
        a, b: Positive probability marginals of lengths m, n.
        eps: Entropic regularization > 0.
        dc_dtheta: Optional Jacobian dC/dtheta of shape (m, n, ...).

    Returns:
        (value, grad_C, grad_theta) where grad_C = P*(C) and
        grad_theta = sum_{ij} P*_{ij} (dC_{ij}/dtheta) if dc_dtheta is provided.
    """
    res = sinkhorn_ot(cost_matrix, a, b, eps, max_iter=max_iter, tol=tol)
    grad_theta: NDArray[np.float64] | None = None
    if dc_dtheta is not None:
        jac = np.asarray(dc_dtheta, dtype=np.float64)
        if jac.shape[:2] != res.plan.shape:
            raise ValueError(
                f"dc_dtheta leading shape {jac.shape[:2]} must match C shape {res.plan.shape}"
            )
        grad_theta = np.tensordot(res.plan, jac, axes=([0, 1], [0, 1]))
    return res.value, res.plan, grad_theta


def ddpm_schedule(betas: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute DDPM alphas = 1 - beta_t and cumulative products alpha_bar_t (Formula 24)."""
    b = np.asarray(betas, dtype=np.float64)
    if b.ndim != 1 or b.size == 0:
        raise ValueError("betas must be a non-empty 1D schedule.")
    if not np.all(np.isfinite(b)) or np.any((b <= 0.0) | (b >= 1.0)):
        raise ValueError("All beta_t must be finite and satisfy 0 < beta_t < 1.")
    alphas = 1.0 - b
    alpha_bars = np.cumprod(alphas)
    return alphas, alpha_bars


def ddpm_forward_marginal(
    x0: ArrayLike,
    alpha_bar_t: float,
    *,
    eps: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps (Formula 24)."""
    if not math.isfinite(alpha_bar_t) or not (0.0 < alpha_bar_t < 1.0):
        raise ValueError(f"alpha_bar_t must be finite and satisfy 0 < alpha_bar_t < 1, got {alpha_bar_t}")
    x0_arr = np.asarray(x0, dtype=np.float64)
    if eps is None:
        gen = rng if rng is not None else np.random.default_rng()
        noise = gen.standard_normal(x0_arr.shape)
    else:
        noise = np.asarray(eps, dtype=np.float64)
        if noise.shape != x0_arr.shape:
            raise ValueError(f"eps shape {noise.shape} must match x0 shape {x0_arr.shape}")
    x_t = math.sqrt(alpha_bar_t) * x0_arr + math.sqrt(1.0 - alpha_bar_t) * noise
    return x_t, noise


def ddpm_snr(alpha_bar_t: ArrayLike) -> NDArray[np.float64]:
    """Compute scalar DDPM signal-to-noise ratio alpha_bar_t / (1 - alpha_bar_t) (Formula 24)."""
    ab = np.asarray(alpha_bar_t, dtype=np.float64)
    if not np.all(np.isfinite(ab)) or np.any((ab <= 0.0) | (ab >= 1.0)):
        raise ValueError("alpha_bar_t must be finite and satisfy 0 < alpha_bar_t < 1.")
    return ab / (1.0 - ab)


def tweedie_denoise_score(
    y: ArrayLike, score: ArrayLike, *, a: float, sigma: float
) -> NDArray[np.float64]:
    """Evaluate Tweedie MMSE estimator E[x | y] = (y + sigma^2 * score) / a (Formula 25)."""
    if a <= 0.0 or sigma <= 0.0 or not (math.isfinite(a) and math.isfinite(sigma)):
        raise ValueError(f"a and sigma must be finite and > 0, got a={a}, sigma={sigma}")
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(score, dtype=np.float64)
    if y_arr.shape != s_arr.shape:
        raise ValueError(f"y shape {y_arr.shape} must match score shape {s_arr.shape}")
    return (y_arr + (sigma * sigma) * s_arr) / a


def tweedie_denoise_noise(
    y: ArrayLike, eps_hat: ArrayLike, *, a: float, sigma: float
) -> NDArray[np.float64]:
    """Evaluate Tweedie MMSE estimator E[x | y] = (y - sigma * E[eps | y]) / a (Formula 25)."""
    if a <= 0.0 or sigma <= 0.0 or not (math.isfinite(a) and math.isfinite(sigma)):
        raise ValueError(f"a and sigma must be finite and > 0, got a={a}, sigma={sigma}")
    y_arr = np.asarray(y, dtype=np.float64)
    e_arr = np.asarray(eps_hat, dtype=np.float64)
    if y_arr.shape != e_arr.shape:
        raise ValueError(f"y shape {y_arr.shape} must match eps_hat shape {e_arr.shape}")
    return (y_arr - sigma * e_arr) / a


def relativistic_average_hinge_loss(
    real_scores: ArrayLike, fake_scores: ArrayLike
) -> tuple[float, float]:
    """Compute relativistic average hinge losses (L_D, L_G) in sum convention (Formula 26)."""
    r = np.asarray(real_scores, dtype=np.float64).reshape(-1)
    f = np.asarray(fake_scores, dtype=np.float64).reshape(-1)
    if r.size == 0 or f.size == 0:
        raise ValueError("real_scores and fake_scores must both be non-empty.")
    r_bar = float(np.mean(r))
    f_bar = float(np.mean(f))
    cap_r = r - f_bar
    cap_f = f - r_bar

    loss_d = float(np.mean(np.maximum(0.0, 1.0 - cap_r)) + np.mean(np.maximum(0.0, 1.0 + cap_f)))
    loss_g = float(np.mean(np.maximum(0.0, 1.0 + cap_r)) + np.mean(np.maximum(0.0, 1.0 - cap_f)))
    return loss_d, loss_g


def relativistic_average_hinge_grads(
    real_scores: ArrayLike, fake_scores: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact subgradients (dLD/dr, dLD/df, dLG/dr, dLG/df) including mean cross-terms (Formula 26)."""
    r = np.asarray(real_scores, dtype=np.float64).reshape(-1)
    f = np.asarray(fake_scores, dtype=np.float64).reshape(-1)
    if r.size == 0 or f.size == 0:
        raise ValueError("real_scores and fake_scores must both be non-empty.")
    nr = float(r.size)
    nf = float(f.size)
    r_bar = float(np.mean(r))
    f_bar = float(np.mean(f))
    cap_r = r - f_bar
    cap_f = f - r_bar

    # Active indicators for hinge terms
    act_d_r = (1.0 - cap_r > 0.0).astype(np.float64)
    act_d_f = (1.0 + cap_f > 0.0).astype(np.float64)
    act_g_r = (1.0 + cap_r > 0.0).astype(np.float64)
    act_g_f = (1.0 - cap_f > 0.0).astype(np.float64)

    # dL_D / dr_i = -(1/nr)*act_d_r[i] - (1/nr)*mean(act_d_f)
    dld_dr = -act_d_r / nr - float(np.mean(act_d_f)) / nr
    # dL_D / df_j = (1/nf)*mean(act_d_r) + (1/nf)*act_d_f[j]
    dld_df = float(np.mean(act_d_r)) / nf + act_d_f / nf

    # dL_G / dr_i = (1/nr)*act_g_r[i] + (1/nr)*mean(act_g_f)
    dlg_dr = act_g_r / nr + float(np.mean(act_g_f)) / nr
    # dL_G / df_j = -(1/nf)*mean(act_g_r) - (1/nf)*act_g_f[j]
    dlg_df = -float(np.mean(act_g_r)) / nf - act_g_f / nf
    return dld_dr, dld_df, dlg_dr, dlg_df


def lazy_r1_penalty(
    grad_x: ArrayLike,
    *,
    gamma: float,
    step: int,
    interval: int = 16,
) -> tuple[float, float]:
    """Compute R1 penalty and lazy k-step scaled R1_lazy (Formula 27).

    Args:
        grad_x: Batch of input gradients nabla_x r_psi(x) of shape (B, ...).
        gamma: Regularization weight >= 0.
        step: Non-negative optimizer step index t.
        interval: Lazy evaluation period k >= 1.

    Returns:
        (r1, r1_lazy) where r1 = (gamma / 2) * E[||grad_x||_2^2] and
        r1_lazy = k * r1 if step % k == 0 else 0.0.
    """
    if gamma < 0.0 or not math.isfinite(gamma):
        raise ValueError(f"gamma must be finite and non-negative, got {gamma}")
    if interval < 1:
        raise ValueError(f"Lazy interval k must be >= 1, got {interval}")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")

    gx = np.asarray(grad_x, dtype=np.float64)
    if gx.ndim == 0 or gx.shape[0] == 0:
        raise ValueError("grad_x must have a non-empty batch axis 0.")
    flat = gx.reshape(gx.shape[0], -1)
    sq_norms = np.sum(flat * flat, axis=1)
    r1 = 0.5 * gamma * float(np.mean(sq_norms))
    r1_lazy = (float(interval) * r1) if (step % interval == 0) else 0.0
    return r1, r1_lazy


def one_step_fomaml(
    theta: ArrayLike,
    support_grads: list[ArrayLike] | tuple[ArrayLike, ...],
    query_grad_fn: Callable[[int, NDArray[np.float64]], ArrayLike],
    *,
    alpha: float,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Compute one-step first-order MAML meta-gradient g_FOMAML (Formula 28).

    Args:
        theta: Shared initialization parameter vector/array.
        support_grads: Per-task support gradients nabla_theta L_{S_tau}(theta).
        query_grad_fn: Callable (task_index, theta_prime) -> nabla_{theta'} L_{Q_tau}(theta').
        alpha: Scalar inner learning rate.

    Returns:
        (g_fomaml, adapted_thetas) where adapted_thetas[tau] = theta - alpha * support_grads[tau].
    """
    if len(support_grads) == 0:
        raise ValueError("support_grads must contain at least one task.")
    theta_arr = np.asarray(theta, dtype=np.float64)
    adapted: list[NDArray[np.float64]] = []
    query_grads: list[NDArray[np.float64]] = []
    for idx, sg in enumerate(support_grads):
        sg_arr = np.asarray(sg, dtype=np.float64)
        if sg_arr.shape != theta_arr.shape:
            raise ValueError(f"Task {idx} support_grad shape {sg_arr.shape} != theta {theta_arr.shape}")
        theta_p = theta_arr - alpha * sg_arr
        adapted.append(theta_p)
        qg_arr = np.asarray(query_grad_fn(idx, theta_p), dtype=np.float64)
        if qg_arr.shape != theta_arr.shape:
            raise ValueError(f"Task {idx} query_grad shape {qg_arr.shape} != theta {theta_arr.shape}")
        query_grads.append(qg_arr)
    g_fomaml = np.mean(np.stack(query_grads, axis=0), axis=0)
    return g_fomaml, adapted


def _min_norm_polyhedron(
    a_mat: NDArray[np.float64],
    rhs: NDArray[np.float64],
    max_norm: float,
    max_active_iters: int = 200,
) -> tuple[bool, NDArray[np.float64] | None, NDArray[np.float64]]:
    """Solve min { 0.5 ||u||_2^2 : A u >= rhs } via primal-dual active-set QP.

    Returns:
        (feasible_within_ball, u_opt, mu_dual) where u_opt is accurate directly from
        the SVD minimum-norm equality solve (avoiding normal-equation cancellation),
        and mu_dual >= 0 certifies infeasibility or ||u_opt|| > max_norm when False.
    """
    m, p = a_mat.shape
    if np.all(rhs <= 1e-15):
        return True, np.zeros(p, dtype=np.float64), np.zeros(m, dtype=np.float64)

    mu = np.zeros(m, dtype=np.float64)
    u = np.zeros(p, dtype=np.float64)
    active = np.zeros(m, dtype=bool)
    rhs_scale = max(1.0, float(np.max(np.abs(rhs))))

    for _ in range(max_active_iters):
        grad = a_mat @ u - rhs
        u_norm = float(np.linalg.norm(u))
        inactive_grad = np.where(~active, grad, np.inf)
        idx = int(np.argmin(inactive_grad))
        if inactive_grad[idx] >= -1e-12 * rhs_scale:
            if u_norm <= max_norm + 1e-12 * max(1.0, max_norm):
                return True, u, mu
            return False, None, mu

        active[idx] = True

        for _inner in range(m + 10):
            idx_p = np.flatnonzero(active)
            ap = a_mat[idx_p]
            rhsp = rhs[idx_p]

            u_s, _, _, _ = np.linalg.lstsq(ap, rhsp, rcond=1e-15)
            res_eq = rhsp - ap @ u_s
            res_norm = float(np.linalg.norm(res_eq))
            if res_norm > 1e-11 * (1.0 + float(np.linalg.norm(rhsp))):
                neg_mask = res_eq < -1e-12 * res_norm
                if not np.any(neg_mask):
                    witness = np.zeros(m, dtype=np.float64)
                    witness[idx_p] = np.maximum(res_eq, 0.0)
                    return False, None, witness
                ratios = -mu[idx_p[neg_mask]] / res_eq[neg_mask]
                alpha = float(np.min(ratios))
                mu[idx_p] = np.maximum(0.0, mu[idx_p] + alpha * res_eq)
                drop = (mu[idx_p] <= 1e-14 * max(1.0, float(np.max(mu[idx_p])))) & neg_mask
                if not np.any(drop):
                    neg_indices = np.flatnonzero(neg_mask)
                    active[idx_p[neg_indices[int(np.argmin(ratios))]]] = False
                else:
                    active[idx_p[drop]] = False
                mu[~active] = 0.0
                if not np.any(active):
                    u = np.zeros(p, dtype=np.float64)
                    break
                continue

            s_p, _, _, _ = np.linalg.lstsq(ap.T, u_s, rcond=1e-15)
            s_scale = max(1.0, float(np.max(np.abs(s_p))))
            neg_s = s_p < -1e-12 * s_scale
            if not np.any(neg_s):
                mu[:] = 0.0
                mu[idx_p] = np.maximum(s_p, 0.0)
                u = u_s
                if float(np.linalg.norm(u_s)) > max_norm + 1e-11 * max(1.0, max_norm):
                    return False, None, mu
                break

            diff = s_p - mu[idx_p]
            move_neg = neg_s & (diff < -1e-15 * s_scale)
            if not np.any(move_neg):
                drop_i = idx_p[int(np.argmin(s_p))]
                active[drop_i] = False
                mu[drop_i] = 0.0
            else:
                ratios = -mu[idx_p[move_neg]] / diff[move_neg]
                alpha = float(np.min(ratios))
                mu[idx_p] = np.maximum(0.0, mu[idx_p] + alpha * diff)
                drop = (mu[idx_p] <= 1e-14 * s_scale) & move_neg
                if not np.any(drop):
                    mn_idx = np.flatnonzero(move_neg)
                    active[idx_p[mn_idx[int(np.argmin(ratios))]]] = False
                else:
                    active[idx_p[drop]] = False
                mu[~active] = 0.0
            if not np.any(active):
                u = np.zeros(p, dtype=np.float64)
                break

    u_norm = float(np.linalg.norm(u))
    if np.all(a_mat @ u >= rhs - 1e-10 * rhs_scale) and u_norm <= max_norm + 1e-10 * max(1.0, max_norm):
        return True, u, mu
    return False, None, mu


@dataclass(frozen=True)
class CAGradResult:
    """Output bundle from Conflict-Averse Gradient Descent (Formula 29)."""

    direction: NDArray[np.float64]
    weights: NDArray[np.float64]
    dual_value: float
    primal_value: float


def cagrad_direction(
    grads: ArrayLike,
    *,
    c: float = 0.5,
    max_iter: int = 2000,
    tol: float = 1e-12,
) -> CAGradResult:
    """Compute Conflict-Averse Gradient Descent direction d* (unrescaled convention, Formula 29).

    Solves d* in argmax_{||d - g_0|| <= c ||g_0||} min_i g_i^T d and its convex simplex dual
    w* in argmin_{w in Delta_K} (g_0^T g_w + r ||g_w||) using a scale-invariant, diagonally
    preconditioned primal-dual active-set epigraph solver. Handles arbitrary K >= 1, severe
    gradient scale disparities, tiny norms, and degenerate 0 in conv{g_i} cases accurately.
    """
    if not math.isfinite(c) or not (0.0 <= c < 1.0):
        raise ValueError(f"CAGrad conflict parameter c must be finite and satisfy 0 <= c < 1, got {c}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol must be finite and > 0, got {tol}")

    g_mat = np.asarray(grads, dtype=np.float64)
    if g_mat.ndim != 2 or g_mat.shape[0] == 0 or g_mat.shape[1] == 0:
        raise ValueError(f"Expected 2D grads array of shape (K, D), got {g_mat.shape}")
    if not np.all(np.isfinite(g_mat)):
        raise ValueError("grads must contain only finite entries.")

    k_tasks, _ = g_mat.shape
    g0 = np.mean(g_mat, axis=0)
    g0_norm = float(np.linalg.norm(g0))
    r = c * g0_norm

    if g0_norm == 0.0:
        w_unif = np.full(k_tasks, 1.0 / k_tasks, dtype=np.float64)
        return CAGradResult(direction=g0.copy(), weights=w_unif, dual_value=0.0, primal_value=0.0)

    if c == 0.0:
        dots = g_mat @ g0
        i_min = int(np.argmin(dots))
        w_min = np.zeros(k_tasks, dtype=np.float64)
        w_min[i_min] = 1.0
        primal_val = float(dots[i_min])
        return CAGradResult(direction=g0.copy(), weights=w_min, dual_value=primal_val, primal_value=primal_val)

    if k_tasks == 1:
        val = (1.0 + c) * g0_norm * g0_norm
        return CAGradResult(
            direction=(1.0 + c) * g0,
            weights=np.array([1.0], dtype=np.float64),
            dual_value=val,
            primal_value=val,
        )

    # Scale-invariant normalization by ||g_0||_2 and thin QR reduction onto span(G^T)
    g_n = g_mat / g0_norm
    g0_n = g0 / g0_norm
    b_n = g_n @ g0_n

    q_basis, r_tri = np.linalg.qr(g_n.T, mode="reduced")
    g_red = r_tri.T  # (K, p) with g_red @ g_red.T == g_n @ g_n.T
    row_norms = np.linalg.norm(g_red, axis=1)
    max_rn = float(np.max(row_norms))
    zero_rows = row_norms <= 1e-15 * max_rn

    t_lo = float(np.min(b_n))
    t_hi = 1.0 + c
    if np.any(zero_rows):
        t_hi = min(t_hi, 0.0)

    nonzero_idx = np.flatnonzero(~zero_rows)
    a_hat = g_red[nonzero_idx] / row_norms[nonzero_idx, None]

    best_u_red = np.zeros(g_red.shape[1], dtype=np.float64)
    best_w = np.zeros(k_tasks, dtype=np.float64)
    if np.any(zero_rows):
        best_w[int(np.flatnonzero(zero_rows)[0])] = 1.0
    else:
        best_w[int(np.argmin(b_n))] = 1.0

    def _dual_val_norm(w: NDArray[np.float64]) -> float:
        gw_r = g_red.T @ w
        return float(b_n @ w) + c * float(np.linalg.norm(gw_r))

    best_dual = _dual_val_norm(best_w)
    active_budget = max(50, min(max_iter, 4 * k_tasks + 100))
    bisect_tol = min(tol, 1e-13)

    for _ in range(64):
        if t_hi - t_lo <= bisect_tol * max(1.0, abs(t_hi)):
            break
        t_mid = 0.5 * (t_lo + t_hi)
        rhs = (t_mid - b_n[nonzero_idx]) / row_norms[nonzero_idx]
        ok, u_red, mu = _min_norm_polyhedron(a_hat, rhs, max_norm=c, max_active_iters=active_budget)
        if ok and u_red is not None:
            t_lo = t_mid
            best_u_red = u_red
        else:
            t_hi = t_mid
            if float(np.sum(mu)) > 0.0:
                w_cand = np.zeros(k_tasks, dtype=np.float64)
                w_cand[nonzero_idx] = mu / row_norms[nonzero_idx]
                s_w = float(np.sum(w_cand))
                if s_w > 0.0:
                    w_cand /= s_w
                    dv = _dual_val_norm(w_cand)
                    if dv < best_dual:
                        best_dual = dv
                        best_w = w_cand

    u_norm = float(np.linalg.norm(best_u_red))
    if u_norm > c:
        best_u_red = best_u_red * (c / u_norm)
    d_star = g0 + g0_norm * (q_basis @ best_u_red)

    # Also check closed-form dual direction when g_{w*} is well-separated from zero
    g_w = g_mat.T @ best_w
    g_w_norm = float(np.linalg.norm(g_w))
    if g_w_norm > 1e-12 * g0_norm:
        d_dual = g0 + r * (g_w / g_w_norm)
        if float(np.min(g_mat @ d_dual)) > float(np.min(g_mat @ d_star)):
            d_star = d_dual

    primal_val = float(np.min(g_mat @ d_star))
    dual_val = float(g0 @ g_w) + r * g_w_norm
    return CAGradResult(
        direction=d_star,
        weights=best_w,
        dual_value=dual_val,
        primal_value=primal_val,
    )


def ema_update(m_prev: ArrayLike, z_t: ArrayLike, *, rho: float) -> NDArray[np.float64]:
    """Perform one EMA step m_t = (1 - rho) m_{t-1} + rho z_t (Formula 30)."""
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"EMA weight rho must satisfy 0 < rho <= 1, got {rho}")
    return (1.0 - rho) * np.asarray(m_prev, dtype=np.float64) + rho * np.asarray(z_t, dtype=np.float64)


def ema_unrolled(
    m0: ArrayLike, z_stream: list[ArrayLike] | tuple[ArrayLike, ...], *, rho: float
) -> NDArray[np.float64]:
    """Evaluate closed-form unrolled EMA m_t = (1-rho)^t m_0 + rho sum_{k=1}^t (1-rho)^{t-k} z_k (Formula 30)."""
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"EMA weight rho must satisfy 0 < rho <= 1, got {rho}")
    t = len(z_stream)
    acc = ((1.0 - rho) ** t) * np.asarray(m0, dtype=np.float64)
    for k, z_k in enumerate(z_stream, start=1):
        acc = acc + rho * ((1.0 - rho) ** (t - k)) * np.asarray(z_k, dtype=np.float64)
    return acc


def moving_anchor_blend(
    p_t: ArrayLike, m_t: ArrayLike, *, lam_t: float, rho: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute moving-anchor blend z_{t+1}, updated anchor m_{t+1}, and gap z_{t+1} - m_{t+1} (Formula 30).

    Satisfies exact identity z_{t+1} - m_{t+1} = (1 - rho)(1 - lam_t)(p_t - m_t).
    """
    if not (0.0 <= lam_t <= 1.0):
        raise ValueError(f"Blend coefficient lam_t must satisfy 0 <= lam_t <= 1, got {lam_t}")
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"EMA weight rho must satisfy 0 < rho <= 1, got {rho}")
    p = np.asarray(p_t, dtype=np.float64)
    m = np.asarray(m_t, dtype=np.float64)
    z_next = (1.0 - lam_t) * p + lam_t * m
    m_next = ema_update(m, z_next, rho=rho)
    gap_next = z_next - m_next
    return z_next, m_next, gap_next


def diagonal_gaussian_entropy(log_vars: ArrayLike) -> float:
    """Compute differential entropy h(Z) = (d/2) log(2 pi e) + (1/2) sum l_i in nats (Formula 42)."""
    lv = np.asarray(log_vars, dtype=np.float64).reshape(-1)
    if lv.size == 0:
        raise ValueError("log_vars must be non-empty.")
    if not np.all(np.isfinite(lv)):
        raise ValueError("All log-variances must be finite.")
    d = lv.size
    return 0.5 * d * math.log(2.0 * math.pi * math.e) + 0.5 * float(np.sum(lv))


def diagonal_gaussian_entropy_grad(log_vars: ArrayLike) -> NDArray[np.float64]:
    """Return exact gradient dh/d(log_vars) = 0.5 * 1 (Formula 42)."""
    lv = np.asarray(log_vars, dtype=np.float64)
    if lv.size == 0:
        raise ValueError("log_vars must be non-empty.")
    return np.full_like(lv, 0.5, dtype=np.float64)
