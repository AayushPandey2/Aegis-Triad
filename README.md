# Cloak — Aegis-Triad v5.1 Phase 1: Verified Mathematical Foundation & Core Architecture

Phase 1 audits and implements all 43 mathematical formulas specified in the repository root (`01-*.md` through `43-*.md`) as a pure-NumPy + Pillow Python package (`cloak`), and builds the complete **Aegis-Triad v5.1** Phase 1 architecture verified across all **10 Mathematical Sanity Gates** on **30 Fitzpatrick I–VI portraits (5 per skin tone)** and **30 non-living targets**.

## Formula Verification & 10 Mathematical Sanity Gates

All 43 formula specifications were verified algebraically and numerically before implementation, with explicit blueprint-vs-formula scope reconciliations documented in [`docs/FORMULA_VERIFICATION_REPORT.md`](docs/FORMULA_VERIFICATION_REPORT.md).

Run the 43-formula verification suite:

```bash
python3 scripts/verify_all_formulas.py
```

Run the complete test suite (all 52 formula/edge-case tests + all 10 Aegis-Triad v5.1 Mathematical Sanity Gates):

```bash
python3 -m unittest discover -s tests -v
```

Run only the 10 Mathematical Sanity Gates (`unittest` or `pytest` compatible):

```bash
python3 -m unittest tests/test_v5_math_gates.py -v
```

## Package Architecture

### Verified Mathematical Primitives (43 Formulas)

| Module | Formulas Implemented | Responsibility |
|---|---|---|
| `cloak/color.py` | 01, 02, 03, 16, 17 | BT.709 orthonormal basis (`M_iso`), orthogonal projections, sRGB transfer, CIELAB, CIEDE2000 |
| `cloak/spatial.py` | 04, 05, 06, 07, 20, 39 | 48 px raised-cosine taper, Fourier product energy, Gaussian MTF, Nyquist, 2-level Haar DWT, structure tensor |
| `cloak/geometry.py` | 11, 12, 13, 14, 15 | Stationary Lie flow, uniform cubic B-spline, Brown-Conrady lens model, Jacobian barrier (`det J >= 0.91`), thin-plate energy |
| `cloak/psychophysics.py` | 18, 19, 43 | Angular spatial frequency, Weber-Fechner thresholds, stelaCSF achromatic CSF |
| `cloak/crypto_keying.py` | 08, 09, 40 | RFC 5869 HKDF-SHA256, Mezzadri signed-QR Haar orthogonal matrices, projected spherical moments |
| `cloak/neural_ops.py` | 10, 21, 31, 38, 41 | Bounded tanh, Tucker-factorized 2D FNO, FiLM, AdaIN, TOPIQ cross-scale fusion |
| `cloak/optimization.py` | 22–30, 42 | Log-domain Sinkhorn OT & envelope grad, DDPM, Tweedie, RaHingeGAN, lazy R1, FOMAML, CAGrad, EMA, Gaussian entropy |
| `cloak/metrics.py` | 32–37 | SSIM, MS-SSIM, DISTS, cosine similarity & grad, biometric FMR/FNMR/FAR, 2AFC binomial test |

### Aegis-Triad v5.1 Phase 1 Core System

| Module | Responsibility |
|---|---|
| `cloak/compositor.py` | Dual-Layer Pointwise-Orthogonal Linear-Light Compositor: Carrier I (`16×16` Macro Lie Warp + Brown-Conrady Lens, zero `u_micro`), Carrier II (`[4..12]` Linear-Light Illumination `e_1`), Carrier III (`[12..24]` Post-IFFT Iso-Chroma × `48 px` `F_geo` × Post-Warp `M_JND(x_warp)`), final `clip(x_L2 + delta_L1, 0, 1) -> IEC sRGB` |
| `cloak/wavetfno.py` | Dual-Subspace `WaveTFNO` Generator (`7 -> 112` 2-Level Haar DWT -> `4× Tucker TFNO-2D (C=96, k_max=32, r=16)` + Dual-Target FiLM -> HKDF-keyed `O(48)×O(48)` Stiefel rotation -> Layer 1 & Layer 2 heads) |
| `cloak/recapture.py` | Phone-Camera-of-Screen Recapture EoT (Perspective Tilt `±8°` -> Defocus PSF -> Moiré -> AWB/Gamma -> Resize -> real Pillow JPEG -> `FreqPure-38`, 3 Global-Local views) + MTF & Metameric Efficiency Ratio |
| `cloak/objectives.py` | Differentiable Pre-LN Vision Patch Encoder & Single-Target 3-View Sinkhorn OT (Envelope-Theorem grad, `2×` local crops, anti-source repulsion), `fp32`-stable Dual-VAE (`4-ch` + `16-ch`) VOID EUA, Prioritized Dual-Layer CAGrad, `B >= 4` `D_nat` (`RaHinge` + Lazy `R1`), and `GARIP-OAdam` minimax optimizer |
| `cloak/portraits.py` | Deterministic 30-portrait Fitzpatrick I–VI (5 per skin tone) & 30 non-living semantic target benchmark generator |
| `cloak/pipeline.py` | End-to-end `run_aegis_v5_phase1` pipeline (plus backward-compatible `apply_phase1_cloak`) |

## 10 Mathematical Sanity Gates (`tests/test_v5_math_gates.py`)

1. **Gate 1:** `M_iso` orthonormality (`< 1e-14`) & zero Layer 1 luminance leak (`< 1e-14`).
2. **Gate 2:** Linear-light multiplicative illumination hue shift (`< 0.001°` in cubic CIELAB branch across Fitzpatrick I–VI, preserving Formula 03's linear-branch crossing note).
3. **Gate 3:** `48 px` Post-IFFT outside-mask leak (`= 0.000%`) & `> 99.95%` spectral energy below `38 cyc/img` (plus `det J >= 0.91`, `16×16` macro grid, zero `u_micro`).
4. **Gate 4:** Pre-LN VLM gradients (`> 1e-3`, immune to post-LayerNorm scale/shift invariance).
5. **Gate 5:** `fp32` Dual-VAE (`4-ch` + `16-ch`) `tanh((logvar - logvar_clean)/4.0)` zero-NaN & exact Lipschitz bounds (`0.25`, `1/(12 sqrt(3))`) across extreme inputs up to `±1e30`.
6. **Gate 6:** `B >= 4` `D_nat` (`RaHinge` + Lazy `R1`) + `GARIP-OAdam` bilinear Nash convergence (`< 0.01`) & Formula 30 moving-anchor identity.
7. **Gate 7:** Pointwise orthogonality after `F_geo * M_JND(x_warp)` masking (`max |d_L1 · d_L2_lum| < 1e-14`, Formula 02 scope).
8. **Gate 8:** Dual-Subspace `O(48)×O(48)` key unlinkability (`100.0%` spatial locality, post-head multi-pixel `mean(cos^2) < 0.02`, preserving Formula 09's single-pixel `1/m` theorem).
9. **Gate 9:** Phone-Camera-of-Screen Recapture Chain (`Defocus σ=1.35 -> Gamma/AWB -> 0.5× -> JPEG-65 -> FreqPure-38`) across all 30 Fitzpatrick I–VI portraits: L2 `[4..12]` cosine `> 90%`, L1 `[12..24]` cosine `> 85%`.
10. **Gate 10:** Sinkhorn OT Envelope-Theorem gradient (`mean(OT_cost) < 0.85 * mean(Rigid_cost)` across 30 pairs, FD match `< 1e-6`) & Prioritized Dual-Layer CAGrad (`<g_atk, g_L2> >= w_L2 * ||g_L2||^2` under negative cosine conflict).

## Quick Example

```python
from cloak import AegisV5Config, generate_fitzpatrick_portrait, run_aegis_v5_phase1

portrait = generate_fitzpatrick_portrait(fitzpatrick_type=4, variation=0, size=512)
result = run_aegis_v5_phase1(
    srgb_image=portrait.srgb,
    signed_distance=portrait.signed_distance,
    ikm=b"my-secret-user-key",
    w_stiff=portrait.w_stiff,
    config=AegisV5Config(),
    evaluate_recapture=True,
)
print(result.compositor_output.telemetry)
print(result.recapture_retention)
```
