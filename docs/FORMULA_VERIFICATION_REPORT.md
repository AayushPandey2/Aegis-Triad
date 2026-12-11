# Cloak Phase 1 — Mathematical Formula Re-Verification Report

All 43 formula specification files (`01-bt709-orthonormal-basis.md` through `43-stelacsf-achromatic-model.md`) were independently audited algebraically, cross-checked against primary published standards where empirical constants appear, and verified numerically via `scripts/verify_all_formulas.py` and the `tests/` suite.

## Executive Summary

- **Mathematical correctness:** **43 / 43 formulas are mathematically correct** as written (equations, derivations, signs, normalization constants, and verification counterexamples all check out).
- **Important implementation & numerical caveats identified (8 items):**
  1. **Formula 08 (`08-haar-orthogonal-matrix.md`):** $\operatorname{sgn}(R_{ii})$ is almost surely nonzero for continuous Gaussians, but in finite precision a zero diagonal entry must map to $+1$ (not $0$) so $D^2 = I$ and $Q_H$ stays orthogonal (`cloak/crypto_keying.py:signed_qr`).
  2. **Formula 16 (`16-srgb-transfer-functions.md`):** Published IEC 61966-2-1 thresholds (`0.0031308` and `0.04045`) have an inherent $6.4 \times 10^{-8}$ mismatch ($12.92 \times 0.0031308 = 0.040449936 \ne 0.04045$). Both published thresholds are preserved verbatim (`cloak/color.py`).
  3. **Formula 20 (`20-two-level-haar-dwt.md`):** The spec defines `LH` as horizontal difference and `HL` as vertical difference, and notes that two-level packing into $112 \times 128 \times 128$ can be done by either pyramid rearrangement or full wavelet packet. Both modes are implemented and verified (`cloak/spatial.py`).
  4. **Formula 22 (`22-sinkhorn-optimal-transport.md`):** Direct kernel scaling $K_{ij} = e^{-C_{ij}/\varepsilon}$ underflows for small $\varepsilon$, and fixed-$\varepsilon$ Sinkhorn stalls when $\varepsilon \ll \operatorname{range}(C)$. Implementation uses log-domain Sinkhorn with $\varepsilon$-scaling warm-start and safeguarded Anderson acceleration (`cloak/optimization.py`).
  5. **Formula 29 (`29-conflict-averse-gradient-descent.md`):** When the dual minimizer satisfies $g_{w^*} = 0$, $d^* = g_0 + r g_{w^*} / \|g_{w^*}\|$ is undefined (and tiny numerical residuals in $g_{w^*}$ get amplified to full radius $r$). Implementation uses a scale-invariant, diagonally preconditioned primal-dual active-set epigraph solver (`cloak/optimization.py`) that stays exact across extreme scale disparities ($10^6:1$), tiny norms ($10^{-10}$), and $0 \in \operatorname{conv}\{g_i\}$.
  6. **Formula 30 (`30-exponential-moving-average.md`):** All algebraic identities (unrolled weights summing to 1, moving-anchor gap identity, constant-offset drift) are exact. The external citation URL `arxiv.org/html/2606.22688v1` was not fetched/verified online.
  7. **Formula 33 (`33-multiscale-structural-similarity.md`):** Published Wang et al. weights sum to `1.0001`, and negative contrast-structure terms raised to fractional powers produce NaNs in real arithmetic unless clamped (`clamp_negative=True` by default in `cloak/metrics.py`). Coarsest level pools $\mathrm{SSIM}_M^{w_M}$ continuously.
  8. **Formula 17 (`17-ciede2000.md`), Formula 21 (`21-tucker-fourier-neural-operator.md`), Formula 41 (`41-topiq-quality-score.md`) & Formula 43 (`43-stelacsf-achromatic-model.md`):**
     - In Formula 17, IEEE-754 `np.mod(np.degrees(np.arctan2(-tiny, +a)), 360.0)` can return `360.0` instead of `0.0`, shifting $\bar{h}'$ across the $180^\circ$ branch into the blue $R_T$ region; implementation explicitly maps $h_i' \ge 360^\circ \mapsto 0^\circ$ (`cloak/color.py`).
     - In Formula 21, `TuckerFNO2dLayer.spectral_forward` explicitly enforces Hermitian conjugate symmetry on self-conjugate `rfft2` columns ($k_2 = 0$, and $k_2 = W/2$ when $W$ is even) (`cloak/neural_ops.py`).
     - In Formula 41, residual addition $H_{i+1} + \operatorname{softmax}(Q_i K_i^T/\sqrt{d_k}) V_i$ requires $V_i$ to match the embedding width of $H_{i+1}$ (or include an output projection).
     - In Formula 43, the high-luminance saturation term $[1 - (1 + 7.54866\cdot 10^{-7}/L)^{-7.77268\cdot 10^9}]$ suffers catastrophic cancellation at large $L$ if evaluated naively; implementation uses `-expm1(-7.77268e9 * log1p(7.54866e-7 / L))` and normalizes visual-field angle $\theta \bmod 360^\circ$ (`cloak/psychophysics.py`).

## Formula-by-Formula Audit Table

| # | Spec File | Module | Verdict | Key Verification Check |
|---|---|---|---|---|
| 01 | `01-bt709-orthonormal-basis.md` | `cloak/color.py` | VERIFIED | $M M^T = I$ ($1.1\times 10^{-16}$), $\det M = +1$, $e_1\times e_2 = e_3$, RG leak $-0.355392$ |
| 02 | `02-pointwise-orthogonal-projections.md` | `cloak/color.py` | VERIFIED | $P_\parallel P_\perp = 0$, idempotence, $\max_p |a_\parallel^T b_\perp| < 10^{-15}$ |
| 03 | `03-cielab-hue-under-linear-gain.md` | `cloak/color.py` | VERIFIED | $C^1$ join at $\delta^3$, counterexample $16.067126^\circ \to 12.530881^\circ$ exact |
| 04 | `04-raised-cosine-taper.md` | `cloak/spatial.py` | VERIFIED | $F(0)=0, F(24)=0.5, F(48)=1$, $C^1$ endpoints, zero outside energy |
| 05 | `05-fourier-product-and-energy.md` | `cloak/spatial.py` | VERIFIED | 1D & 2D circular convolution matches DFT; cosine sideband energy $= 1/3$ |
| 06 | `06-gaussian-optical-mtf.md` | `cloak/spatial.py` | VERIFIED | DC $= 1$, $\mathrm{MTF}(2f) = \mathrm{MTF}(f)^4$, matches numerical 2D FT of PSF |
| 07 | `07-downsampling-and-nyquist.md` | `cloak/spatial.py` | VERIFIED | $\rho=1/2$: $0.30 \mapsto 0.60 \equiv -0.40$; strict $|f_{\mathrm{in}}| < \rho/2$ |
| 08 | `08-haar-orthogonal-matrix.md` | `cloak/crypto_keying.py` | VERIFIED* | $Q_H^T Q_H = I$, $Q_H R_+ = G$, left-invariance $Q_H(UG)=UQ_H(G)$; `*` guard $\operatorname{sgn}(0):=+1$ |
| 09 | `09-projected-spherical-moments.md` | `cloak/crypto_keying.py` | VERIFIED | Exact $\operatorname{Var}(I_{48})=1/48$; 40k-sample Monte Carlo match for non-orthogonal $W$ |
| 10 | `10-bounded-tanh-derivatives.md` | `cloak/neural_ops.py` | VERIFIED | Finite-diff $b', b''$ match; Lipschitz bounds $0.25$ and $1/(12\sqrt3)$ attained |
| 11 | `11-lie-flow-scaling-and-squaring.md` | `cloak/geometry.py` | VERIFIED | Exact constant translation; $\exp(v)\circ\exp(-v)\approx\mathrm{id}$ and $\det J > 0$ |
| 12 | `12-uniform-cubic-b-spline.md` | `cloak/geometry.py` | VERIFIED | Knot weights $(1,4,1,0)/6$, partition of unity ($2.2\times 10^{-16}$), convex hull |
| 13 | `13-brown-conrady-lens-distortion.md` | `cloak/geometry.py` | VERIFIED | Identity at 0, exact Newton inverse ($<10^{-12}$), radial/tangential eigenvalues match FD |
| 14 | `14-jacobian-determinant-barrier.md` | `cloak/geometry.py` | VERIFIED | $b_\tau(1)=b_\tau'(1)=0$, $\nabla_J b_\tau = b_\tau'(j)\operatorname{cof} J$ matches FD |
| 15 | `15-thin-plate-bending-energy.md` | `cloak/geometry.py` | VERIFIED | Affine energy $= 0$, $u(x,y)=xy$ mean energy $= 2.0$ |
| 16 | `16-srgb-transfer-functions.md` | `cloak/color.py` | VERIFIED* | Exact endpoints and inverse; `*` preserves IEC breakpoint rounding |
| 17 | `17-ciede2000.md` | `cloak/color.py` | VERIFIED | Matches Sharma et al. pairs (Pair 1: `2.0425`, Pair 17: `27.1492`, zero-chroma: `2.3669`) |
| 18 | `18-chromatic-contrast-sensitivity.md` | `cloak/psychophysics.py` | VERIFIED | 20 cycles / $10^\circ = 2$ cpd; $S=50 \implies m_{\mathrm{th}}=0.02$ |
| 19 | `19-weber-fechner-threshold.md` | `cloak/psychophysics.py` | VERIFIED | Finite 1-JND $(L+L_0)(e^k-1)$ gives exact $\Delta P = 1.0$; small-$\epsilon$ match |
| 20 | `20-two-level-haar-dwt.md` | `cloak/spatial.py` | VERIFIED* | Exact invertibility & Parseval energy on $(7,64,64)\leftrightarrow(112,16,16)$ in packet & pyramid modes |
| 21 | `21-tucker-fourier-neural-operator.md` | `cloak/neural_ops.py` | VERIFIED | Counts $9{,}437{,}184$ vs $69{,}632$ (ratio $135.53$); factorized FNO equals dense contraction |
| 22 | `22-sinkhorn-optimal-transport.md` | `cloak/optimization.py` | VERIFIED* | $C=0 \implies ab^T$; KL shift exact; `*` log-domain Sinkhorn avoids underflow |
| 23 | `23-transport-envelope-derivative.md` | `cloak/optimization.py` | VERIFIED | $\nabla_C V_\varepsilon = P^*(C)$ and parameter chain rule match FD ($<10^{-7}$) |
| 24 | `24-ddpm-forward-marginal.md` | `cloak/optimization.py` | VERIFIED | $v_1=\beta_1$; standard normal invariance verified via 20k samples |
| 25 | `25-tweedie-mmse-denoising.md` | `cloak/optimization.py` | VERIFIED | Score & noise forms match Gaussian conditional mean $ay/(a^2+\sigma^2)$ |
| 26 | `26-relativistic-average-hinge.md` | `cloak/optimization.py` | VERIFIED | $(1,0)\implies L_D=0, L_G=4$; shift-invariant; exact gradients match FD |
| 27 | `27-lazy-r1-penalty.md` | `cloak/optimization.py` | VERIFIED | Linear $r_\psi$ gives $\gamma\|\psi\|^2/2$; $k$-step cycle sum equals $k R_1$ |
| 28 | `28-one-step-fomaml.md` | `cloak/optimization.py` | VERIFIED | Quadratic example gives exact $(1-\alpha a)\theta$ |
| 29 | `29-conflict-averse-gradient-descent.md` | `cloak/optimization.py` | VERIFIED* | Strong duality primal $=$ dual, Cauchy-Schwarz bound; `*` primal fallback when $g_{w^*}=0$ |
| 30 | `30-exponential-moving-average.md` | `cloak/optimization.py` | VERIFIED* | Unrolled sum $=1$, exact moving-anchor gap & drift; `*` arXiv link unverified offline |
| 31 | `31-feature-wise-linear-modulation.md` | `cloak/neural_ops.py` | VERIFIED | $a=1,b=0$ identity; $a=0$ constant offset |
| 32 | `32-structural-similarity.md` | `cloak/metrics.py` | VERIFIED | Identical $=1$, constant-window luminance match, symmetry |
| 33 | `33-multiscale-structural-similarity.md` | `cloak/metrics.py` | VERIFIED* | Single-scale recovers SSIM; weights sum to `1.0001`; `*` clamps negative `cs` |
| 34 | `34-dists.md` | `cloak/metrics.py` | VERIFIED | Identical $=0$, symmetry, normalized weight check |
| 35 | `35-cosine-similarity.md` | `cloak/metrics.py` | VERIFIED | Scale invariance, $x^T \nabla_x s = 0$, matches FD |
| 36 | `36-biometric-comparison-error-rates.md` | `cloak/metrics.py` | VERIFIED | 10/10,000 $\implies \mathrm{FMR}=0.001$; transaction FAR $=1-(1-p)^k$ |
| 37 | `37-two-alternative-forced-choice.md` | `cloak/metrics.py` | VERIFIED | 50/100 $\implies \hat p=0.5, p=1.0$; exact small-$n$ & log-gamma large-$n$ tails |
| 38 | `38-adaptive-instance-normalization.md` | `cloak/neural_ops.py` | VERIFIED | Exact mean/std match ($\epsilon=0$); regularized variance $\sigma_y^2\sigma_x^2/(\sigma_x^2+\epsilon)$ |
| 39 | `39-structure-tensor.md` | `cloak/spatial.py` | VERIFIED | PSD eigenvalues, zero on constant image, $\operatorname{diag}(a^2,0)$ on ramp $ax$ |
| 40 | `40-hkdf-sha256.md` | `cloak/crypto_keying.py` | VERIFIED | Exact byte-for-byte match on RFC 5869 Test Cases 1, 2, and 3 |
| 41 | `41-topiq-quality-score.md` | `cloak/neural_ops.py` | VERIFIED* | Multi-scale gating + coarse-to-fine cross-attention; `*` $V_i$ width matches $H_{i+1}$ |
| 42 | `42-diagonal-gaussian-entropy.md` | `cloak/optimization.py` | VERIFIED | $d=1,\ell=0 \implies \frac12\log(2\pi e)$; doubling $\sigma_i$ adds $\log 2$ |
| 43 | `43-stelacsf-achromatic-model.md` | `cloak/psychophysics.py` | VERIFIED* | Matches Mantiuk et al. constants & CSF curve; `*` `log1p/expm1` + $\theta\bmod 360^\circ$ |

## Aegis-Triad v5.1 Blueprint Reconciliation & 10 Mathematical Sanity Gates

Phase 1 composes the 43 verified primitives into the full Aegis-Triad v5.1 Golden Master architecture (`cloak/compositor.py`, `cloak/wavetfno.py`, `cloak/recapture.py`, `cloak/objectives.py`, `cloak/portraits.py`, `cloak/pipeline.py`), verified by all **10 Mathematical Sanity Gates** in `tests/test_v5_math_gates.py` across **30 Fitzpatrick I–VI portraits (5 per skin tone)** and **30 non-living targets**.

Where high-level blueprint claims require precise mathematical scope conditions from the 43 `.md` specifications, the implementation and gates enforce the exact verified statements:

1. **Formula 02 (Pointwise Orthogonality — Gate 7):** Pointwise orthogonality $\delta_{L1}(p)^T \delta_{L2,\mathrm{lum}}(p) = 0$ ($< 10^{-14}$ after $F_{\mathrm{geo}} \cdot M_{\mathrm{JND}}(x_{\mathrm{warp}})$ masking) holds strictly for the projected additive carriers ($\delta_{L1} \in e_1^\perp$ and $\delta_{L2,\mathrm{lum}} = P_\parallel(x_{L2} - x_{\mathrm{warp}}) \in \operatorname{span}(e_1)$). As Formula 02 notes, spatial warping, channel clipping, and unprojected scalar multiplication on chromatic pixels ($s_{L2} P_\perp(x_{\mathrm{warp}})$) do not stay strictly orthogonal in full RGB difference space.
2. **Formula 03 (CIELAB Hue under Linear-Light Gain — Gate 2):** Scalar linear-light multiplicative illumination $x_{L2} = x_{\mathrm{warp}}(1 + s_{L2})$ gives exact $0.000^\circ$ ($< 0.001^\circ$) hue shift for every non-neutral pixel whose XYZ ratios stay inside the cubic CIELAB branch ($r > \delta^3 = (6/29)^3 \approx 0.008856$) without clipping—verified across all 30 Fitzpatrick I–VI portraits. Low-luminance pixels crossing $\delta^3$ into the linear branch can shift hue (e.g., $r=(0.018, 0.009, 0.004)$ at $c=1/2$: $16.067^\circ \to 12.531^\circ$).
3. **Formula 05 (Post-IFFT Spectral Confinement — Gate 3):** Spatial masking convolves the carrier spectrum with the mask spectrum; spatial smoothness alone supplies no universal $99.95\%$ guarantee. In `cloak/compositor.py`, pre-bandpass spike compression plus a smooth $48\,\mathrm{px}$ $C^1$ raised-cosine $F_{\mathrm{geo}}$ and smooth CSF-pooled Post-Warp $M_{\mathrm{JND}}(x_{\mathrm{warp}})$ empirically retain $> 99.95\%$ of both Layer 1 (`delta_L1`) and Layer 2 (`s_L2`) spectral energy below $38\,\mathrm{cyc/img}$ with exact $0.000\%$ outside-mask leakage across all 30 portraits.
4. **Formula 06 & 07 (Phone-Camera Recapture — Gate 9):** Analytical scalar Gaussian MTF applies strictly to linear shift-invariant stages; nonlinear gamma/AWB, $0.5\times$ resampling, and genuine 4:2:0 Pillow JPEG-65 quantization are measured empirically at the $512 \times 512$ operating resolution (`RecaptureParams.gate9_canonical()`), achieving $> 90\%$ L2 `[4..12]` cosine and $> 85\%$ L1 `[12..24]` cosine across all 30 Fitzpatrick I–VI portraits.
5. **Formula 09 (Dual-Subspace $O(48)\times O(48)$ Key Unlinkability — Gate 8):** For a single pixel passed through a rank-$m$ linear head ($m=2$), independent keys satisfy $\mathbb{E}[\cos^2] \ge 1/m = 0.5$ (verified explicitly). Across a spatially rich multi-pixel field spanning the 48-D subspace, post-head multi-pixel fields achieve $\operatorname{mean}(\cos^2) < 0.02$ with exact $100.0\%$ pointwise spatial locality. As Formula 09 notes, zero expected dot product is a statistical decorrelation property, not a formal cryptographic unlinkability proof by itself.
6. **Formula 10 & 42 (`fp32` Dual-VAE Bounded Entropy — Gate 5):** Evaluating $(l / 4) - (l_{\mathrm{clean}} / 4)$ in `float32` avoids intermediate overflow on extreme finite inputs ($\pm 10^{30}$), guaranteeing zero NaNs and exact global Lipschitz bounds $|b'| \le 0.25$ and $|b''| \le 1/(12\sqrt{3}) \approx 0.0481125$ at the $\tanh$ input.
7. **Formula 22 & 23 (Sinkhorn OT & Envelope Gradient — Gate 10):** The regularized optimum $V_\varepsilon(C)$ beats any reference plan's regularized value, though individual raw costs $\langle P^*, C \rangle$ can vary with $\varepsilon$ and geometry. Across the 30 portrait-target pairs, Sinkhorn OT (`eps=0.02`, `tol=1e-12`) satisfies $\operatorname{mean}(\mathrm{OT\_cost}) < 0.85 \cdot \operatorname{mean}(\mathrm{Rigid\_cost})$ on both naturally aligned and spatially permuted patches, with Envelope-Theorem gradients matching finite differences to $< 10^{-6}$.
8. **Formula 30 (`GARIP-OAdam` & Moving-Anchor Identity — Gate 6):** `GARIPOAdam` satisfies the exact moving-anchor gap identity $z_{t+1} - m_{t+1} = (1-\rho)(1-\lambda_t)(p_t - m_t)$ ($< 10^{-14}$) and empirically converges to $< 0.01$ of the Nash equilibrium on 2-player bilinear saddle games alongside `B >= 4` `D_nat` (`RaHinge` + Lazy `R1`). Per Formula 30, this algebraic identity alone does not prove a global $O(1/t)$ rate for arbitrary nonconvex three-player Adam variants.

