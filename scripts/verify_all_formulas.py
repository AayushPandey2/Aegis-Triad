#!/usr/bin/env python3
"""Programmatic verification script for all 43 mathematical formulas in Cloak Phase 1.

Run from the project root:
    python3 scripts/verify_all_formulas.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np

# Ensure project root is on sys.path when invoked directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cloak.color import (
    BT709_WEIGHTS,
    D65_WHITE,
    bt709_orthonormal_basis,
    ciede2000,
    lab_hue_deg,
    linear_to_srgb,
    orthogonality_residual,
    project_parallel,
    project_perpendicular,
    srgb_to_linear,
    xyz_to_lab,
)
from cloak.crypto_keying import (
    hkdf_sha256,
    projected_spherical_moments,
    signed_qr,
)
from cloak.geometry import (
    brown_conrady_distort,
    brown_conrady_undistort,
    cubic_bspline_weights,
    jacobian_barrier_grad_matrix,
    jacobian_determinant_barrier,
    lie_flow_scaling_and_squaring,
    thin_plate_bending_energy,
)
from cloak.metrics import (
    MSSSIM_DEFAULT_WEIGHTS,
    biometric_fmr,
    cosine_similarity,
    cosine_similarity_grad,
    dists_from_features,
    ms_ssim,
    ssim,
    transaction_far,
    two_afc_accuracy,
    two_afc_two_sided_pvalue,
)
from cloak.neural_ops import (
    TuckerFNO2dLayer,
    adain,
    bounded_tanh_hess,
    bounded_tanh_lipschitz_bounds,
    film_modulate,
    init_topiq_params,
    topiq_cross_scale_fusion,
    tucker_parameter_counts,
)
from cloak.optimization import (
    cagrad_direction,
    ddpm_schedule,
    ddpm_snr,
    diagonal_gaussian_entropy,
    lazy_r1_penalty,
    moving_anchor_blend,
    one_step_fomaml,
    relativistic_average_hinge_loss,
    sinkhorn_envelope_grad,
    sinkhorn_ot,
    tweedie_denoise_noise,
    tweedie_denoise_score,
)
from cloak.psychophysics import (
    angular_spatial_frequency_cpd,
    stelacsf_sensitivity,
    threshold_modulation,
    weber_fechner_finite_jnd,
    weber_fechner_perceptual_diff,
)
from cloak.spatial import (
    alias_fold_frequency,
    dft_product_convolution,
    downsampled_frequency,
    gaussian_optical_mtf,
    haar_dwt2d_level2,
    haar_idwt2d_level2,
    is_alias_free,
    outside_energy_fraction,
    raised_cosine_taper,
    spectral_band_energy_fraction,
    structure_tensor,
    structure_tensor_eigenvalues,
)


def run_all_checks() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    rng = np.random.default_rng(2026)

    def _rec(fid: str, ok: bool, detail: str) -> None:
        results.append((fid, bool(ok), detail))

    # 01: BT.709 orthonormal basis
    m = bt709_orthonormal_basis()
    err01 = max(float(np.max(np.abs(m @ m.T - np.eye(3)))), abs(float(np.linalg.det(m)) - 1.0))
    _rec("01-bt709-orthonormal-basis", err01 < 1e-14, f"max_err={err01:.2e}, det={np.linalg.det(m):.12f}")

    # 02: Pointwise orthogonal projections
    a, b = rng.normal(size=(8, 8, 3)), rng.normal(size=(8, 8, 3))
    res02 = orthogonality_residual(project_parallel(a, BT709_WEIGHTS), project_perpendicular(b, BT709_WEIGHTS))
    _rec("02-pointwise-orthogonal-projections", res02 < 1e-14, f"max_dot={res02:.2e}")

    # 03: CIELAB hue under linear gain
    r03 = np.array([0.018, 0.009, 0.004])
    l1 = xyz_to_lab(r03 * D65_WHITE)
    l2 = xyz_to_lab(0.5 * r03 * D65_WHITE)
    h1, h2 = float(lab_hue_deg(l1[1], l1[2])), float(lab_hue_deg(l2[1], l2[2]))
    ok03 = abs(h1 - 16.067126) < 1e-6 and abs(h2 - 12.530881) < 1e-6
    _rec("03-cielab-hue-under-linear-gain", ok03, f"h1={h1:.6f} deg, h2={h2:.6f} deg")

    # 04: Raised-cosine spatial taper
    d04 = np.linspace(-10.0, 60.0, 32)[:, None] * np.ones((1, 32))
    z04 = rng.normal(size=(32, 32, 3))
    out04 = outside_energy_fraction(d04, z04, skirt_width=48.0)
    ok04 = (
        float(raised_cosine_taper(0.0, 48.0)) == 0.0
        and abs(float(raised_cosine_taper(24.0, 48.0)) - 0.5) < 1e-15
        and float(raised_cosine_taper(48.0, 48.0)) == 1.0
        and out04 == 0.0
    )
    _rec("04-raised-cosine-taper", ok04, f"F(24)={float(raised_cosine_taper(24.0, 48.0))}, outside={out04:.1e}")

    # 05: Fourier product & energy
    n05 = 64
    p05 = np.arange(n05, dtype=np.float64)
    prod05 = 0.5 * (1.0 + np.cos(2 * math.pi * 3 * p05 / n05)) * np.cos(2 * math.pi * 10 * p05 / n05)
    mask05 = np.zeros(n05, dtype=bool)
    for k in (7, 13, n05 - 7, n05 - 13):
        mask05[k] = True
    e05 = spectral_band_energy_fraction(prod05, mask05, spatial_axes=(0,))
    conv_err = float(np.max(np.abs(dft_product_convolution(p05[:16], p05[:16]) - np.fft.fft(p05[:16] ** 2))))
    _rec("05-fourier-product-and-energy", abs(e05 - 1 / 3) < 1e-12 and conv_err < 1e-11, f"sideband_E={e05:.12f}")

    # 06: Gaussian optical MTF
    f06 = np.array([0.1, -0.05])
    m1 = float(gaussian_optical_mtf(f06, 2.0))
    m2 = float(gaussian_optical_mtf(2.0 * f06, 2.0))
    ok06 = float(gaussian_optical_mtf([0.0, 0.0], 2.0)) == 1.0 and abs(m2 - m1**4) < 1e-14
    _rec("06-gaussian-optical-mtf", ok06, f"MTF(2f)-MTF(f)^4={abs(m2 - m1**4):.2e}")

    # 07: Downsampling & Nyquist
    f_fold = float(alias_fold_frequency(downsampled_frequency(0.30, 0.5)))
    ok07 = abs(f_fold - (-0.40)) < 1e-15 and bool(is_alias_free(0.20, 0.5)) and not bool(is_alias_free(0.25, 0.5))
    _rec("07-downsampling-and-nyquist", ok07, f"folded(0.30@0.5)={f_fold:.2f}")

    # 08: Haar orthogonal matrix
    g08 = rng.standard_normal((12, 12))
    qh, rp = signed_qr(g08)
    err08 = max(float(np.max(np.abs(qh.T @ qh - np.eye(12)))), float(np.max(np.abs(qh @ rp - g08))))
    _rec("08-haar-orthogonal-matrix", err08 < 1e-13 and bool(np.all(np.diag(rp) >= 0.0)), f"err={err08:.2e}")

    # 09: Projected spherical moments
    mean09, var09 = projected_spherical_moments(np.eye(48))
    _rec("09-projected-spherical-moments", mean09 == 0.0 and abs(var09 - 1 / 48) < 1e-15, f"var(I_48)={var09:.10f}")

    # 10: Bounded tanh derivatives
    l1_10, l2_10 = bounded_tanh_lipschitz_bounds(4.0)
    z_pk = 4.0 * math.atanh(1.0 / math.sqrt(3.0))
    ok10 = abs(l1_10 - 0.25) < 1e-15 and abs(abs(float(bounded_tanh_hess(z_pk, s=4.0))) - l2_10) < 1e-15
    _rec("10-bounded-tanh-derivatives", ok10, f"Lip(b)={l1_10}, Lip(b')={l2_10:.7f}")

    # 11: Stationary Lie flow scaling and squaring
    v11 = np.zeros((2, 16, 16))
    v11[0], v11[1] = 1.5, -0.75
    d11 = lie_flow_scaling_and_squaring(v11, steps=6)
    err11 = float(np.max(np.abs(d11 - v11)))
    _rec("11-lie-flow-scaling-and-squaring", err11 < 1e-12, f"const_flow_err={err11:.2e}")

    # 12: Uniform cubic B-spline
    w12 = cubic_bspline_weights(np.linspace(0, 1, 101))
    err12 = float(np.max(np.abs(sum(w12) - 1.0)))
    _rec("12-uniform-cubic-b-spline", err12 < 1e-15, f"partition_err={err12:.2e}")

    # 13: Brown-Conrady lens distortion
    xd, yd = brown_conrady_distort(0.3, -0.2, k1=-0.15, k2=0.03, k3=-0.004, p1=0.001, p2=-0.002)
    xu, yu = brown_conrady_undistort(xd, yd, k1=-0.15, k2=0.03, k3=-0.004, p1=0.001, p2=-0.002)
    err13 = float(math.hypot(float(xu) - 0.3, float(yu) + 0.2))
    _rec("13-brown-conrady-lens-distortion", err13 < 1e-12, f"roundtrip_err={err13:.2e}")

    # 14: Jacobian determinant barrier
    b14_id = float(jacobian_determinant_barrier(1.0, tau=0.91))
    g14_id = float(np.max(np.abs(jacobian_barrier_grad_matrix(np.eye(2), tau=0.91))))
    _rec("14-jacobian-determinant-barrier", abs(b14_id) < 1e-15 and g14_id < 1e-15, f"b(1)={b14_id:.1e}, |grad(I)|={g14_id:.1e}")

    # 15: Thin-plate bending energy
    yy, xx = np.meshgrid(np.arange(12, dtype=np.float64), np.arange(12, dtype=np.float64), indexing="ij")
    e15 = thin_plate_bending_energy(xx * yy, mean=True)
    _rec("15-thin-plate-bending-energy", abs(e15 - 2.0) < 1e-12, f"mean_E(xy)={e15:.12f}")

    # 16: sRGB transfer functions
    vals16 = np.linspace(0.0, 1.0, 501)
    err16 = float(np.max(np.abs(srgb_to_linear(linear_to_srgb(vals16)) - vals16)))
    _rec("16-srgb-transfer-functions", err16 < 1e-7, f"roundtrip_err={err16:.2e}")

    # 17: CIEDE2000
    de17 = float(ciede2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]))
    _rec("17-ciede2000", abs(de17 - 2.0425) < 5e-5, f"Sharma_pair1={de17:.4f}")

    # 18: Chromatic contrast sensitivity
    w18 = 2.0 * 50.0 * math.tan(math.radians(5.0))
    f18 = float(angular_spatial_frequency_cpd(20.0, w18, 50.0))
    m18 = float(threshold_modulation(50.0))
    _rec("18-chromatic-contrast-sensitivity", abs(f18 - 2.0) < 1e-12 and abs(m18 - 0.02) < 1e-15, f"f_cpd={f18:.4f}, m_th={m18:.4f}")

    # 19: Weber-Fechner threshold
    dl19 = float(weber_fechner_finite_jnd(50.0, k=0.02, l0=1.0))
    dp19 = float(weber_fechner_perceptual_diff(50.0 + dl19, 50.0, k=0.02, l0=1.0))
    _rec("19-weber-fechner-threshold", abs(dp19 - 1.0) < 1e-14, f"DeltaP(1_JND)={dp19:.14f}")

    # 20: Two-level Haar DWT
    x20 = rng.normal(size=(7, 32, 32))
    c20 = haar_dwt2d_level2(x20, mode="packet")
    err20 = float(np.max(np.abs(haar_idwt2d_level2(c20, mode="packet") - x20)))
    _rec("20-two-level-haar-dwt", c20.shape == (112, 8, 8) and err20 < 1e-13, f"shape={c20.shape}, err={err20:.2e}")

    # 21: Tucker FNO
    d21, t21, r21 = tucker_parameter_counts((96, 96, 32, 32), (16, 16, 16, 16))
    fno = TuckerFNO2dLayer(3, 4, 4, 4, (2, 2, 2, 2), rng=rng)
    y21 = fno.forward(rng.normal(size=(1, 3, 16, 16)))
    _rec("21-tucker-fourier-neural-operator", d21 == 9437184 and t21 == 69632 and y21.shape == (1, 4, 16, 16), f"ratio={r21:.2f}")

    # 22: Sinkhorn optimal transport
    res22 = sinkhorn_ot([[0.0, 1.0], [1.0, 0.0]], [0.5, 0.5], [0.5, 0.5], eps=0.5)
    _rec("22-sinkhorn-optimal-transport", res22.converged and res22.marginal_error < 1e-11, f"V={res22.value:.6f}, marg_err={res22.marginal_error:.2e}")

    # 23: Transport envelope derivative
    c23 = np.array([[0.2, 0.8], [0.9, 0.1]])
    v23, p23, _ = sinkhorn_envelope_grad(c23, [0.4, 0.6], [0.3, 0.7], eps=0.2)
    h23 = 1e-6
    fd00 = (sinkhorn_ot(c23 + [[h23, 0], [0, 0]], [0.4, 0.6], [0.3, 0.7], 0.2).value
            - sinkhorn_ot(c23 - [[h23, 0], [0, 0]], [0.4, 0.6], [0.3, 0.7], 0.2).value) / (2 * h23)
    err23 = abs(p23[0, 0] - fd00)
    _rec("23-transport-envelope-derivative", err23 < 1e-7, f"|P*_00 - FD|={err23:.2e}")

    # 24: DDPM forward marginal
    _, ab24 = ddpm_schedule(np.linspace(1e-4, 0.02, 10))
    snr24 = float(ddpm_snr(ab24[0]))
    _rec("24-ddpm-forward-marginal", abs(1.0 - float(ab24[0]) - 1e-4) < 1e-15, f"SNR(t=1)={snr24:.1f}")

    # 25: Tweedie MMSE denoising
    est25 = float(tweedie_denoise_score(2.0, -2.0 / 1.0, a=0.8, sigma=0.6))
    est25_n = float(tweedie_denoise_noise(2.0, 0.6 * 2.0 / 1.0, a=0.8, sigma=0.6))
    _rec("25-tweedie-mmse-denoising", abs(est25 - 1.6) < 1e-14 and abs(est25 - est25_n) < 1e-14, f"E[x|y]={est25:.6f}")

    # 26: Relativistic average hinge
    ld26, lg26 = relativistic_average_hinge_loss([1.0, 1.0], [0.0, 0.0])
    _rec("26-relativistic-average-hinge", ld26 == 0.0 and lg26 == 4.0, f"L_D={ld26}, L_G={lg26}")

    # 27: Lazy R1 penalty
    r1_27, lazy27 = lazy_r1_penalty(np.array([[3.0, 4.0]]), gamma=2.0, step=16, interval=16)
    _rec("27-lazy-r1-penalty", abs(r1_27 - 25.0) < 1e-14 and abs(lazy27 - 400.0) < 1e-14, f"R1={r1_27}, R1_lazy={lazy27}")

    # 28: One-step FOMAML
    g28, _ = one_step_fomaml(np.array([2.0]), [np.array([6.0])], lambda _i, tp: tp, alpha=0.1)
    _rec("28-one-step-fomaml", abs(float(g28[0]) - 1.4) < 1e-15, f"g_FOMAML={float(g28[0]):.4f}")

    # 29: Conflict-averse gradient descent
    res29 = cagrad_direction(np.array([[2.0, 0.0], [-1.0, 0.0]]), c=0.5)
    gap29 = abs(res29.dual_value - res29.primal_value)
    _rec("29-conflict-averse-gradient-descent", gap29 < 1e-11 and abs(res29.direction[0] - 0.25) < 1e-12, f"d*={res29.direction.tolist()}, gap={gap29:.2e}")

    # 30: EMA & moving-anchor identity
    _, _, gap30 = moving_anchor_blend(np.array([3.0]), np.array([1.0]), lam_t=0.4, rho=0.25)
    err30 = abs(float(gap30[0]) - (1 - 0.25) * (1 - 0.4) * 2.0)
    _rec("30-exponential-moving-average", err30 < 1e-15, f"anchor_identity_err={err30:.2e}")

    # 31: FiLM
    u31 = rng.normal(size=(3, 4, 4))
    err31 = float(np.max(np.abs(film_modulate(u31, np.ones(3), np.zeros(3)) - u31)))
    _rec("31-feature-wise-linear-modulation", err31 < 1e-15, f"identity_err={err31:.2e}")

    # 32: SSIM
    img32 = rng.uniform(0, 1, size=(32, 32))
    s32 = ssim(img32, img32, data_range=1.0)
    _rec("32-structural-similarity", abs(s32 - 1.0) < 1e-14, f"SSIM(x,x)={s32:.14f}")

    # 33: MS-SSIM
    img33 = rng.uniform(0, 1, size=(64, 64))
    ms33 = ms_ssim(img33, img33, data_range=1.0)
    _rec("33-multiscale-structural-similarity", abs(ms33 - 1.0) < 1e-13 and abs(sum(MSSSIM_DEFAULT_WEIGHTS) - 1.0001) < 1e-10, f"MS-SSIM(x,x)={ms33:.14f}")

    # 34: DISTS
    f34 = [rng.normal(size=(3, 8, 8))]
    d34 = dists_from_features(f34, f34, [np.full(3, 1 / 6)], [np.full(3, 1 / 6)])
    _rec("34-dists", abs(d34) < 1e-14, f"DISTS(x,x)={d34:.2e}")

    # 35: Cosine similarity & derivative
    x35, y35 = np.array([3.0, 4.0]), np.array([4.0, -3.0])
    s35 = float(cosine_similarity(x35, y35))
    g35 = cosine_similarity_grad(x35, y35)
    _rec("35-cosine-similarity", abs(s35) < 1e-15 and abs(float(x35 @ g35)) < 1e-15, f"s={s35:.1e}, x^T grad={float(x35 @ g35):.1e}")

    # 36: Biometric error rates
    nm36 = np.concatenate([np.ones(10), np.zeros(9990)])
    fmr36 = biometric_fmr(nm36, 0.5)
    far36 = transaction_far(0.001, 5)
    _rec("36-biometric-comparison-error-rates", abs(fmr36 - 0.001) < 1e-15 and abs(far36 - (1 - 0.999**5)) < 1e-15, f"FMR={fmr36}, FAR_5={far36:.6f}")

    # 37: 2AFC accuracy & binomial test
    p37 = two_afc_two_sided_pvalue(50, 100)
    acc37 = two_afc_accuracy([1] * 50 + [0] * 50)
    _rec("37-two-alternative-forced-choice", acc37 == 0.5 and p37 == 1.0, f"p_hat={acc37}, p_val={p37}")

    # 38: AdaIN
    x38 = rng.normal(2.0, 3.0, size=(3, 16, 16))
    y38 = rng.normal(-1.0, 0.5, size=(3, 16, 16))
    z38 = adain(x38, y38)
    err38 = float(np.max(np.abs(np.std(z38, axis=(1, 2)) - np.std(y38, axis=(1, 2)))))
    _rec("38-adaptive-instance-normalization", err38 < 1e-13, f"std_match_err={err38:.2e}")

    # 39: Structure tensor
    j11, j12, j22 = structure_tensor(np.full((16, 16), 1.0))
    lp39, lm39 = structure_tensor_eigenvalues(j11, j12, j22)
    _rec("39-structure-tensor", float(np.max(np.abs(lp39))) < 1e-14 and float(np.max(np.abs(lm39))) < 1e-14, "const_eigs=0")

    # 40: HKDF-SHA256 RFC 5869 TC1
    okm40 = hkdf_sha256(bytes.fromhex("0b" * 22), 42, salt=bytes.fromhex("000102030405060708090a0b0c"), info=bytes.fromhex("f0f1f2f3f4f5f6f7f8f9"))
    exp40 = "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
    _rec("40-hkdf-sha256", okm40.hex() == exp40, "RFC5869_TC1=EXACT")

    # 41: TOPIQ quality score
    tp41 = init_topiq_params((4, 8), (2, 2), d_model=8, d_k=4, rng=rng)
    f41 = [rng.normal(size=(4, 8, 8)), rng.normal(size=(8, 4, 4))]
    y41 = topiq_cross_scale_fusion(f41, f41, tp41)
    _rec("41-topiq-quality-score", math.isfinite(y41), f"score={y41:.6f}")

    # 42: Diagonal Gaussian entropy
    h42 = diagonal_gaussian_entropy([0.0])
    err42 = abs(h42 - 0.5 * math.log(2.0 * math.pi * math.e))
    _rec("42-diagonal-gaussian-entropy", err42 < 1e-15, f"h(N(0,1))={h42:.10f}")

    # 43: stelaCSF achromatic model
    s43 = float(stelacsf_sensitivity(4.0, 0.0, 100.0, 10.0))
    _rec("43-stelacsf-achromatic-model", math.isfinite(s43) and 200.0 < s43 < 500.0, f"S(4cpd,100cd/m2,10deg2)={s43:.2f}")

    return results


def main() -> int:
    results = run_all_checks()
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"Cloak Phase 1 Formula Verification ({passed}/{total} passed)")
    print("-" * 80)
    for fid, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {fid:<42} {detail}")
    print("-" * 80)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
