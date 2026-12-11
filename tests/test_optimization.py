"""Tests for cloak.optimization (Formulas 22, 23, 24, 25, 26, 27, 28, 29, 30, 42)."""

from __future__ import annotations

import math
import unittest
import numpy as np

from cloak.optimization import (
    cagrad_direction,
    ddpm_forward_marginal,
    ddpm_schedule,
    ddpm_snr,
    diagonal_gaussian_entropy,
    diagonal_gaussian_entropy_grad,
    ema_unrolled,
    ema_update,
    lazy_r1_penalty,
    moving_anchor_blend,
    one_step_fomaml,
    relativistic_average_hinge_grads,
    relativistic_average_hinge_loss,
    sinkhorn_envelope_grad,
    sinkhorn_ot,
    tweedie_denoise_noise,
    tweedie_denoise_score,
)


class TestOptimizationFormulas(unittest.TestCase):
    def test_f22_sinkhorn_optimal_transport(self) -> None:
        a = np.array([0.2, 0.5, 0.3])
        b = np.array([0.4, 0.6])
        eps = 0.25

        # C = 0 -> P* = a b^T and V_eps(0) = -eps * (H(a) + H(b))
        res0 = sinkhorn_ot(np.zeros((3, 2)), a, b, eps)
        self.assertTrue(res0.converged)
        np.testing.assert_allclose(res0.plan, np.outer(a, b), atol=1e-12)
        h_a = -float(np.sum(a * np.log(a)))
        h_b = -float(np.sum(b * np.log(b)))
        self.assertAlmostEqual(res0.value, -eps * (h_a + h_b), places=12)
        self.assertAlmostEqual(res0.kl_divergence, 0.0, places=12)

        # Verification example: uniform marginals, C = [[0, 1], [1, 0]] -> positive off-diagonal raw cost
        u2 = np.array([0.5, 0.5])
        c_swap = np.array([[0.0, 1.0], [1.0, 0.0]])
        res_swap = sinkhorn_ot(c_swap, u2, u2, eps=0.5)
        self.assertTrue(res_swap.converged)
        self.assertGreater(res_swap.raw_cost, 0.0)
        # Regularized optimum <= rigid diagonal plan regularized value
        rigid_p = np.diag(u2)
        rigid_h = -float(np.sum(u2 * np.log(u2)))
        rigid_val = 0.0 - 0.5 * rigid_h
        self.assertLess(res_swap.value, rigid_val)

        # Small eps numerical stability (log-domain does not underflow)
        c_large = np.array([[0.0, 50.0], [50.0, 0.0]])
        res_small = sinkhorn_ot(c_large, u2, u2, eps=0.05)
        self.assertTrue(res_small.converged)
        np.testing.assert_allclose(res_small.plan, np.diag(u2), atol=1e-12)

    def test_f23_transport_envelope_derivative(self) -> None:
        rng = np.random.default_rng(23)
        a = np.array([0.25, 0.35, 0.40])
        b = np.array([0.30, 0.20, 0.50])
        c_mat = rng.uniform(0.1, 2.0, size=(3, 3))
        eps = 0.15

        val, grad_c, _ = sinkhorn_envelope_grad(c_mat, a, b, eps)

        # Shift invariance: C + h*11^T increases V_eps by exact h
        h_shift = 0.73
        val_shift, _, _ = sinkhorn_envelope_grad(c_mat + h_shift, a, b, eps)
        self.assertAlmostEqual(val_shift - val, h_shift, places=11)

        # Finite-difference check on every entry of nabla_C V_eps == P*(C)
        delta = 1e-6
        grad_num = np.zeros_like(c_mat)
        for i in range(3):
            for j in range(3):
                cp = c_mat.copy()
                cm = c_mat.copy()
                cp[i, j] += delta
                cm[i, j] -= delta
                vp = sinkhorn_ot(cp, a, b, eps).value
                vm = sinkhorn_ot(cm, a, b, eps).value
                grad_num[i, j] = (vp - vm) / (2 * delta)
        np.testing.assert_allclose(grad_c, grad_num, atol=1e-7)

        # Parameter chain rule check C(theta) = C0 + theta[0]*A + theta[1]*B
        a_dir = rng.normal(size=(3, 3))
        b_dir = rng.normal(size=(3, 3))
        dc_dtheta = np.stack([a_dir, b_dir], axis=-1)
        _, _, grad_theta = sinkhorn_envelope_grad(c_mat, a, b, eps, dc_dtheta=dc_dtheta)
        assert grad_theta is not None
        fd_t0 = (sinkhorn_ot(c_mat + delta * a_dir, a, b, eps).value
                 - sinkhorn_ot(c_mat - delta * a_dir, a, b, eps).value) / (2 * delta)
        fd_t1 = (sinkhorn_ot(c_mat + delta * b_dir, a, b, eps).value
                 - sinkhorn_ot(c_mat - delta * b_dir, a, b, eps).value) / (2 * delta)
        np.testing.assert_allclose(grad_theta, [fd_t0, fd_t1], atol=1e-7)

    def test_f24_ddpm_forward_marginal(self) -> None:
        betas = np.linspace(1e-4, 0.02, 20)
        alphas, alpha_bars = ddpm_schedule(betas)
        self.assertAlmostEqual(1.0 - float(alpha_bars[0]), float(betas[0]), places=15)
        self.assertAlmostEqual(
            float(ddpm_snr(alpha_bars[5])),
            float(alpha_bars[5] / (1.0 - alpha_bars[5])),
            places=15,
        )

        # If x0 ~ N(0, I), unconditional x_t remains N(0, I)
        rng = np.random.default_rng(24)
        x0 = rng.standard_normal((20000, 4))
        x_t, _ = ddpm_forward_marginal(x0, float(alpha_bars[10]), rng=rng)
        np.testing.assert_allclose(np.mean(x_t, axis=0), 0.0, atol=0.03)
        np.testing.assert_allclose(np.var(x_t, axis=0), 1.0, atol=0.05)

    def test_f25_tweedie_mmse_denoising(self) -> None:
        # For x ~ N(0, I), y = a x + sigma eps, score(y) = -y/(a^2 + sigma^2)
        # -> E[x|y] = a y / (a^2 + sigma^2), and E[eps|y] = sigma y / (a^2 + sigma^2)
        a, sigma = 0.8, 0.6
        y = np.array([-2.0, 0.5, 3.1])
        score = -y / (a * a + sigma * sigma)
        eps_hat = sigma * y / (a * a + sigma * sigma)
        expected = a * y / (a * a + sigma * sigma)
        np.testing.assert_allclose(tweedie_denoise_score(y, score, a=a, sigma=sigma), expected, atol=1e-14)
        np.testing.assert_allclose(tweedie_denoise_noise(y, eps_hat, a=a, sigma=sigma), expected, atol=1e-14)

    def test_f26_relativistic_average_hinge(self) -> None:
        # Verification example: all real=1, all fake=0 -> L_D=0, L_G=4
        ld, lg = relativistic_average_hinge_loss([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(ld, 0.0, places=15)
        self.assertAlmostEqual(lg, 4.0, places=15)

        # Common additive shift invariance
        r = np.array([0.3, -0.2, 0.9, 0.1])
        f = np.array([-0.1, 0.4, -0.5])
        ld1, lg1 = relativistic_average_hinge_loss(r, f)
        ld2, lg2 = relativistic_average_hinge_loss(r + 7.5, f + 7.5)
        self.assertAlmostEqual(ld1, ld2, places=14)
        self.assertAlmostEqual(lg1, lg2, places=14)

        # Analytical gradient vs finite differences (away from hinge kinks)
        dld_dr, dld_df, dlg_dr, dlg_df = relativistic_average_hinge_grads(r, f)
        eps = 1e-6
        for i in range(r.size):
            rp = r.copy()
            rm = r.copy()
            rp[i] += eps
            rm[i] -= eps
            ld_p, lg_p = relativistic_average_hinge_loss(rp, f)
            ld_m, lg_m = relativistic_average_hinge_loss(rm, f)
            self.assertAlmostEqual(dld_dr[i], (ld_p - ld_m) / (2 * eps), places=8)
            self.assertAlmostEqual(dlg_dr[i], (lg_p - lg_m) / (2 * eps), places=8)
        for j in range(f.size):
            fp = f.copy()
            fm = f.copy()
            fp[j] += eps
            fm[j] -= eps
            ld_p, lg_p = relativistic_average_hinge_loss(r, fp)
            ld_m, lg_m = relativistic_average_hinge_loss(r, fm)
            self.assertAlmostEqual(dld_df[j], (ld_p - ld_m) / (2 * eps), places=8)
            self.assertAlmostEqual(dlg_df[j], (lg_p - lg_m) / (2 * eps), places=8)

    def test_f27_lazy_r1_penalty(self) -> None:
        # Linear r_psi(x) = psi^T x -> grad_x = psi for all batch items -> R1 = (gamma/2)||psi||^2
        psi = np.array([1.5, -2.0, 0.5])
        grad_x = np.tile(psi, (8, 1))
        gamma = 10.0
        k = 16
        r1_0, lazy_0 = lazy_r1_penalty(grad_x, gamma=gamma, step=0, interval=k)
        r1_1, lazy_1 = lazy_r1_penalty(grad_x, gamma=gamma, step=1, interval=k)
        expected_r1 = 0.5 * gamma * float(np.sum(psi * psi))
        self.assertAlmostEqual(r1_0, expected_r1, places=14)
        self.assertAlmostEqual(r1_1, expected_r1, places=14)
        self.assertAlmostEqual(lazy_0, k * expected_r1, places=14)
        self.assertEqual(lazy_1, 0.0)
        # Sum across k steps equals k * R1
        cycle_sum = sum(lazy_r1_penalty(grad_x, gamma=gamma, step=t, interval=k)[1] for t in range(k))
        self.assertAlmostEqual(cycle_sum, k * expected_r1, places=13)

    def test_f28_one_step_fomaml(self) -> None:
        # Verification example: L_S = a * theta^2 / 2, L_Q = (theta')^2 / 2
        # -> g_FOMAML = (1 - alpha * a) * theta
        theta = np.array([2.5, -1.0])
        a_coef = 3.0
        alpha = 0.1
        g_fo, adapted = one_step_fomaml(
            theta,
            [a_coef * theta],
            lambda _idx, th_p: th_p,
            alpha=alpha,
        )
        np.testing.assert_allclose(adapted[0], (1.0 - alpha * a_coef) * theta, atol=1e-15)
        np.testing.assert_allclose(g_fo, (1.0 - alpha * a_coef) * theta, atol=1e-15)

    def test_f29_conflict_averse_gradient_descent(self) -> None:
        # Case 1: c = 0 -> d* = g_0
        grads = np.array([[2.0, 1.0], [-1.0, 3.0], [0.5, -2.0]])
        g0 = np.mean(grads, axis=0)
        res0 = cagrad_direction(grads, c=0.0)
        np.testing.assert_allclose(res0.direction, g0, atol=1e-14)

        # Case 2: Conflicting 2-task example: g1=(2,0), g2=(-1,0), c=0.5 -> exact d*=(0.25, 0)
        g_conf = np.array([[2.0, 0.0], [-1.0, 0.0]])
        res2 = cagrad_direction(g_conf, c=0.5)
        np.testing.assert_allclose(res2.direction, [0.25, 0.0], atol=1e-12)
        self.assertAlmostEqual(res2.primal_value, res2.dual_value, places=11)

        # Case 3: Multi-task strong duality and feasibility + Cauchy-Schwarz lower bound
        rng = np.random.default_rng(29)
        g_multi = rng.normal(size=(5, 8))
        g0_m = np.mean(g_multi, axis=0)
        c = 0.6
        res_m = cagrad_direction(g_multi, c=c)
        # Feasibility ||d* - g0|| <= c ||g0||
        self.assertLessEqual(
            float(np.linalg.norm(res_m.direction - g0_m)),
            c * float(np.linalg.norm(g0_m)) + 1e-10,
        )
        # Cauchy-Schwarz bound g0^T d* >= (1 - c) ||g0||^2
        self.assertGreaterEqual(
            float(g0_m @ res_m.direction),
            (1.0 - c) * float(g0_m @ g0_m) - 1e-10,
        )
        # Strong duality: primal == dual
        self.assertAlmostEqual(res_m.primal_value, res_m.dual_value, places=6)

        # Case 4: Degenerate zero-dual-gradient case: g1=(1,1), g2=(1,-1), g3=(-2,0)? No, g0!=0:
        # Choose g1=(1, 1), g2=(1, -1), g3=(0, 0) -> g0=(2/3, 0), g3=0 is in conv hull -> dual opt = 0
        g_deg = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 0.0]])
        res_deg = cagrad_direction(g_deg, c=0.5)
        self.assertAlmostEqual(res_deg.dual_value, 0.0, places=9)
        self.assertAlmostEqual(res_deg.primal_value, 0.0, places=9)

    def test_f30_exponential_moving_average(self) -> None:
        rng = np.random.default_rng(30)
        m0 = rng.normal(size=5)
        stream = [rng.normal(size=5) for _ in range(10)]
        rho = 0.2
        m = m0.copy()
        for z in stream:
            m = ema_update(m, z, rho=rho)
        np.testing.assert_allclose(m, ema_unrolled(m0, stream, rho=rho), atol=1e-14)

        # Exact moving-anchor identity: z_{t+1} - m_{t+1} = (1 - rho)(1 - lam_t)(p_t - m_t)
        p_t = rng.normal(size=5)
        lam_t = 0.35
        _, m_next, gap_next = moving_anchor_blend(p_t, m, lam_t=lam_t, rho=rho)
        expected_gap = (1.0 - rho) * (1.0 - lam_t) * (p_t - m)
        np.testing.assert_allclose(gap_next, expected_gap, atol=1e-14)

        # Drift example from Formula 30 Verification: p_t = m_t + c -> m_{t+1} - m_t = rho(1 - lam) c
        c_vec = np.array([1.0, -2.0, 0.5, 0.0, 3.0])
        _, m_drift, _ = moving_anchor_blend(m + c_vec, m, lam_t=lam_t, rho=rho)
        np.testing.assert_allclose(m_drift - m, rho * (1.0 - lam_t) * c_vec, atol=1e-14)

    def test_f42_diagonal_gaussian_entropy(self) -> None:
        # d=1, l=0 -> 0.5 * log(2 pi e)
        self.assertAlmostEqual(diagonal_gaussian_entropy([0.0]), 0.5 * math.log(2.0 * math.pi * math.e), places=15)

        # Doubling std of one coordinate (adding 2*log(2) to log_var) adds log(2) to entropy
        lv = np.array([-1.2, 0.4, 2.1])
        lv2 = lv.copy()
        lv2[1] += 2.0 * math.log(2.0)
        self.assertAlmostEqual(
            diagonal_gaussian_entropy(lv2) - diagonal_gaussian_entropy(lv),
            math.log(2.0),
            places=14,
        )

        # Gradient is identically 0.5
        grad = diagonal_gaussian_entropy_grad(lv)
        np.testing.assert_allclose(grad, 0.5, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
