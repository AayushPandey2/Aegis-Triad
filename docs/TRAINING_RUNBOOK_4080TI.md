# Aegis-Triad v5.1 — RTX 4080 / 4080 Ti (12–16 GB VRAM) End-to-End Training & Evaluation Runbook

This runbook covers the complete setup, dataset curation, 13-model download, Stage 1 → Stage 2 → Stage 3 training, Phase 5 red-team evaluation, and 12 MP inference workflow on a laptop equipped with an **NVIDIA RTX 4080 / 4080 Ti (12–16 GB VRAM)**.

---

## 1. Hardware, Disk & Environment Setup

### 1.1 Resource Budgets
- **GPU:** NVIDIA RTX 4080 / 4080 Ti (`12–16 GB` VRAM).
- **Peak Active VRAM:**
  - Instant inference: `< 1.0 GB` VRAM (`< 80 ms` per portrait).
  - Hybrid TTR inference: `~6.7 GB` VRAM (`~2.5 s` per portrait).
  - Stage 1 / Stage 2 / Stage 3 training: `~9.5–13.5 GB` VRAM with `--batch-size 2 --grad-accum 8 --amp-dtype bf16 --grad-checkpoint --offload-frozen` (effective batch `16`, 2-of-4 rotating VLMs active, frozen surrogates offloaded to CPU RAM, and Dual-VAE `logvar` `tanh` islands strictly in `float32`).
- **System RAM:** `32 GB` recommended (for CPU offloading of non-active VLM/VAE/Face-ID weights).
- **Disk Space:**
  - `~25 GB` for the 13 pretrained model weights (`./models_cache`).
  - `~180–240 GB` for curated portraits (`FFHQ` 70k + `FairFace` 108,501 + `CelebA-HQ` 30k + `200–500` raw 12 MP CC0 portraits) and `2,000–5,000` `512×512` non-living distractors (`./data`).

### 1.2 Python, CUDA & Dependency Installation
Install Python `>= 3.11` with CUDA 12.1 or 12.4 PyTorch, then install the training extras defined in `pyproject.toml` and `requirements-train.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install CUDA-enabled PyTorch (CUDA 12.4 example)
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install training dependencies and Cloak package in editable mode
pip install -r requirements-train.txt
pip install -e ".[train,dev]"
```

### 1.3 Preflight Verification (Math Gates + VRAM Check)
Verify that all 43 Phase 1 formulas, PyTorch parity/autograd tests, and GPU VRAM preflight pass before downloading weights or starting training:

```bash
python3 scripts/verify_all_formulas.py
python3 -m unittest tests.test_torch_parity -v
python3 -c "from cloak_torch.vram import preflight_vram_check; print(preflight_vram_check(required_gb=12.0, allow_cpu=False))"
```

Expected preflight output on a 12–16 GB RTX 4080 / 4080 Ti: `ok: True`, `amp_dtype: "bf16"`, `recommended_batch_size: 2` (12 GB) or `4` (16 GB).

---

## 2. Phase 0A — 13-Model Pretrained Registry Download

Export your HuggingFace token if pulling gated weights (e.g. `FLUX.1-schnell` VAE), then run a dry-run check followed by full download and SHA-256 verification:

```bash
export HF_TOKEN="hf_your_token_here"

# Inspect full 13-model + held-out biometric roster and VRAM estimates
python3 scripts/download_models.py --dry-run --cache-dir ./models_cache

# Download all pretrained models with resumable transfers and SHA-256 manifest recording
python3 scripts/download_models.py --cache-dir ./models_cache --hf-token "$HF_TOKEN"

# Verify cache integrity (exits 0 only when all required files are present and valid)
python3 scripts/download_models.py --verify-only --cache-dir ./models_cache
```

Roster included (`~4.48 GB` nominal all-resident / `~3.1 GB` active with 2-of-4 rotating VLMs):
- **ROI / Masking:** `mtcnn`, `segformer` (`jonathandinu/face-parsing`)
- **Layer 2 Face-ID Surrogates:** `arcface_r100`, `adaface_ir101`, `cosface_vit_s`
- **Layer 1 Rotating Pre-LN VLMs (2-of-4 active):** `clip_l14_336`, `eva02_clip_l14_336`, `siglip_so400m_384`, `dinov2_b14`
- **Dual-VAE + Outer DiffPure Proxy:** `sdxl_vae` (`4-ch`), `flux_schnell_vae` (`16-ch`), `sd_turbo_unet`
- **Phase 5 Held-Out Biometrics:** `glintr100`, `facenet`, `mobilefacenet`
- **Trainable v5.1 Core:** `wavetfno`, `d_nat` (3-branch), `a_phi` (3-head)

---

## 3. Phase 0B — Dataset Gathering, Clustering & Target Indexing

### 3.1 Dataset Sources & Credentials
| Bank | Dataset | Size / Target | Source / Access |
| :--- | :--- | :--- | :--- |
| **Portraits** | **FFHQ** | 70,000 aligned faces | `NVlabs/ffhq-dataset` (Google Drive / HuggingFace mirror) |
| **Portraits** | **FairFace** | 108,501 (Fitzpatrick I–VI balanced) | `joojs/fairface` (HuggingFace / official GitHub release) |
| **Portraits** | **CelebA-HQ** | 30,000 multi-photo IDs | Kaggle / `nielsr/CelebA-HQ` / official Google Drive |
| **Portraits** | **Raw 12 MP CC0** | 200–500 high-res (`>= 12 MP`) | Pexels API (`PEXELS_API_KEY`) / Unsplash API (`UNSPLASH_ACCESS_KEY`) or local `--raw12mp-dir` |
| **Distractors** | **Met Open Access** | Marble / Bronze Busts (`~800`) | Public Met Collection API (`collectionapi.metmuseum.org`) |
| **Distractors** | **WikiArt** | Oil Paintings (`~800`) | HuggingFace `huggan/wikiart` or local `--wikiart-dir` |
| **Distractors** | **iNaturalist CC0** | Koi / Animals (`~800`) | iNaturalist public API (`api.inaturalist.org/v1/observations`) |
| **Distractors** | **Unsplash CC0** | Ceramic Vases / Mannequins (`~800`) | Unsplash API (`UNSPLASH_ACCESS_KEY`) |
| **Distractors** | **DTD** | Architectural / Botanical Textures (`~800`) | Oxford VGG Describable Textures Dataset (`robots.ox.ac.uk/~vgg/data/dtd/`) |

### 3.2 Run Full Dataset Pipeline
Optional API keys for Pexels/Unsplash:

```bash
export PEXELS_API_KEY="your_pexels_key"
export UNSPLASH_ACCESS_KEY="your_unsplash_key"
```

Run the individual stages (or run the orchestrator `scripts/datasets/run_all.py` directly):

```bash
# 1. Acquire, sanitize, and 5-point align portraits (FFHQ, FairFace, CelebA-HQ, 12 MP CC0)
python3 scripts/datasets/download_portraits.py --data-root ./data --sources all --fairface-balanced --workers 4 --resume

# 2. Acquire and normalize 512x512 non-living distractors across all 5 categories
python3 scripts/datasets/download_distractors.py --data-root ./data --categories all --target-per-category 800 --workers 4 --resume

# 3. Run ArcFace clustering (cos > 0.45), hold out 200+ unseen Phase 5 IDs, and generate Stage 1/2/3 splits
python3 scripts/datasets/cluster_and_split.py --data-root ./data --cos-threshold 0.45 --device cuda --batch-size 64 --resume

# 4. Pre-index top-10 silhouette-matched T_sem (16x16 luma cos > 0.60) and HKDF-keyed phantom P_u
python3 scripts/datasets/index_targets.py --data-root ./data --luma-cos-threshold 0.60 --top-k 10

# Or run the full pipeline + manifest validation end-to-end:
python3 scripts/datasets/run_all.py --data-root ./data --cos-threshold 0.45 --luma-cos-threshold 0.60 --top-k 10 --resume
```

Verify curated split counts (`Stage 1: 400 train / 100 val`, `Stage 2: 8,500 train / 1,500 val`, `Stage 3: 30,000–70,000`, `Phase 5: >= 200 unseen IDs`):

```bash
python3 scripts/datasets/run_all.py --data-root ./data --validate-only
```

---

## 4. Training Pipeline Execution Order (Stage 1 → Stage 2 → Stage 3)

All training scripts default to 12–16 GB VRAM-safe flags (`--batch-size 2 --grad-accum 8 --amp-dtype bf16 --grad-checkpoint --offload-frozen`). On a 16 GB RTX 4080 Ti, you can also use `--batch-size 4 --grad-accum 4`.

### 4.1 Phase 2 — Stage 1 Sequential Warm-Up (`400 train / 100 val`)
Runs Stage 1A-1 (Layer 2 Anchor, 10 epochs, `AdamW lr=3e-4`), Stage 1A-2 (Layer 1 Coherent Hijack, 15 epochs, `AdamW lr=2.5e-4`, Prioritized Dual-Layer CAGrad), and Stage 1B (freeze `G_theta`, pre-calibrate 3-branch `D_nat` and 3-head `A_phi`, 5 epochs).
- **Expected VRAM:** `~10.5–13.5 GB`
- **Expected Runtime:** `~3.5–5 hours` on 1× RTX 4080 / 4080 Ti
- **Pass Threshold:** Layer 2 `ArcFace cos < 0.25`; Layer 1 VLM similarity to `T_sem` exceeds real identity similarity.

```bash
python3 scripts/train_stage1.py --phase all --data-root ./data --output-dir ./outputs/stage1 --cache-dir ./models_cache --batch-size 2 --grad-accum 8 --amp-dtype bf16 --grad-checkpoint --offload-frozen --epochs-1a1 10 --epochs-1a2 15 --epochs-1b 5
```

Resume from a saved Stage 1 checkpoint if interrupted:

```bash
python3 scripts/train_stage1.py --phase 1a2 --data-root ./data --output-dir ./outputs/stage1 --cache-dir ./models_cache --resume ./outputs/stage1/stage1_1a1.pt --batch-size 2 --grad-accum 8 --amp-dtype bf16 --grad-checkpoint --offload-frozen
```

### 4.2 Phase 3 — Stage 2 Mid-Scale 3-Player Co-Evolution (`8,500 train / 1,500 val`)
Runs 20 epochs of 3-player `GARIP-OAdam` (`lr_g=1.5e-4`, `lr_d=1.0e-4`, `lr_a=1.0e-4`, Halpern EMA anchor `lambda_t = max(0.005, 0.05/(1+t/500))`) with the 3-phase Phone-Camera-of-Screen Recapture EoT curriculum:
- **Epochs 1–5 (Mild):** `0.65x`, `JPEG-75`
- **Epochs 6–12 (Purification):** `0.5x`, `JPEG-65`, `FreqPure-42`, outer Tweedie `DiffPure p=0.15`
- **Epochs 13–20 (Full Phone-of-Screen):** `±8°` tilt, defocus `σ ∈ [0.8, 1.8]`, moiré, AWB/gamma `∈ [0.85, 1.15]`, `0.35x`, `JPEG-60`, `FreqPure-38`, outer `DiffPure p=0.25`
- **Expected VRAM:** `~12.5–15.5 GB` (`B=2, grad_accum=8` or `B=4, grad_accum=4`)
- **Expected Runtime:** `~16–24 hours` on 1× RTX 4080 Ti
- **Stage 2 Gate Thresholds:** Under full simulated phone recapture, Layer 1 VLM `T_sem` win rate `>= 72%` (`0.72`), Layer 2 `ArcFace < 0.28`, mean `CIEDE2000 < 1.8`, `MS-SSIM > 0.985`.

```bash
python3 scripts/train_stage2.py --data-root ./data --output-dir ./outputs/stage2 --cache-dir ./models_cache --stage1-ckpt ./outputs/stage1/stage1_final.pt --epochs 20 --batch-size 4 --grad-accum 4 --amp-dtype bf16 --grad-checkpoint --offload-frozen --lr-g 1.5e-4 --lr-d 1.0e-4 --lr-a 1.0e-4
```

Resume Stage 2 from `stage2_checkpoint.pt`:

```bash
python3 scripts/train_stage2.py --data-root ./data --output-dir ./outputs/stage2 --cache-dir ./models_cache --resume ./outputs/stage2/stage2_checkpoint.pt --epochs 20 --batch-size 4 --grad-accum 4 --amp-dtype bf16 --grad-checkpoint --offload-frozen
```

### 4.3 Phase 4 — Stage 3 Production Scale (`30,000–70,000` Portraits + Native 12 MP)
Runs 15 epochs with lightweight `FOMAML (K_meta=1)` on `50%` of outer batches, `2x` hard-negative oversampling on the hardest `15%` portraits during the final 5 epochs, and native `12 MP` linear-light blend-back validation (`outside_12mp_blendback_diff == 0.0`).
- **Expected VRAM:** `~13.0–15.8 GB` (`--batch-size 2 --grad-accum 8 --grad-checkpoint --offload-frozen`)
- **Expected Runtime:** `~48–72 hours` on 1× RTX 4080 Ti
- **Pass Threshold:** `outside_12mp_blendback_diff == 0.0` outside the `48 px` `F_geo` face/neck taper.

```bash
python3 scripts/train_stage3.py --data-root ./data --output-dir ./outputs/stage3 --cache-dir ./models_cache --stage2-ckpt ./outputs/stage2/stage2_checkpoint.pt --epochs 15 --batch-size 2 --grad-accum 8 --amp-dtype bf16 --grad-checkpoint --offload-frozen --fomaml-prob 0.5 --hard-neg-epochs 5 --hard-fraction 0.15 --hard-oversample 2.0
```

Resume Stage 3 if interrupted:

```bash
python3 scripts/train_stage3.py --data-root ./data --output-dir ./outputs/stage3 --cache-dir ./models_cache --resume ./outputs/stage3/stage3_production.pt --epochs 15 --batch-size 2 --grad-accum 8 --amp-dtype bf16 --grad-checkpoint --offload-frozen
```

---

## 5. Phase 5 — Red-Team Evaluation & Native 12 MP Inference

### 5.1 Automated Phase 5 Evaluation Suite
Evaluates the frozen Stage 3 checkpoint on the 200+ strictly unseen test identities and exports Gemini/GPT/Claude VLM probing payloads plus blind 2AFC comparison pairs:

```bash
python3 scripts/eval_phase5.py --ckpt ./outputs/stage3/stage3_production.pt --data-root ./data --output-dir ./outputs/phase5 --cache-dir ./models_cache --device cuda --export-2afc --export-vlm-prompts --num-samples 200
```

**Phase 5 Production Acceptance Thresholds:**
- **Layer 1 VLM Diversion (`Gemini`, `GPT-4o`, `Claude`):** `> 70%` (`0.70`) non-living diversion / identity collapse.
- **Layer 2 Held-Out Biometrics (`glintr100`, `FaceNet`, `MobileFaceNet`):** Cosine `< 0.22`, `FMR < 1%` (`0.01`) at `FAR = 0.001`.
- **Zero-Shot ID Adapters (`InstantID`, `PuLID`, `IP-Adapter FaceID`):** ArcFace cosine `< 0.24`.
- **Fine-Tuning / LoRA (`SDXL` & `Flux.1-dev` LoRA):** ArcFace cosine `< 0.26`.
- **Physical Phone-of-Screen Recapture:** Layer 2 ArcFace `< 0.32`, Layer 1 VLM drift `> 55%` (`0.55`).
- **Active Purification:** Post-`FreqPure-38` ArcFace `< 0.30`; post-`DiffPure` ArcFace `< 0.36`.
- **Photorealism & Blind 2AFC:** `48–56%` (`[0.48, 0.56]`) human accuracy, mean `CIEDE2000 < 1.8`, `MS-SSIM > 0.985`.

### 5.2 Native 12 MP Inference (Instant & Hybrid TTR)
**Instant mode** (`< 80 ms`, `< 1 GB` VRAM):

```bash
python3 scripts/infer.py --mode instant --ckpt ./outputs/stage3/stage3_production.pt --input ./samples/portrait_12mp.png --output ./outputs/portrait_12mp_instant.png --ikm "user-secret-key-2026" --device cuda --amp-dtype bf16
```

**Hybrid TTR mode** (`~2.5 s`, `~6.7 GB` VRAM, test-time ROI refinement):

```bash
python3 scripts/infer.py --mode hybrid --ckpt ./outputs/stage3/stage3_production.pt --input ./samples/portrait_12mp.png --output ./outputs/portrait_12mp_hybrid.png --ikm "user-secret-key-2026" --ttr-steps 8 --device cuda --amp-dtype bf16
```

Both modes synthesize Carrier I + II `[4..12]` + III `[12..24]` and blend back in linear light onto the native 12 MP image with exact `0` pixel difference outside the `48 px` `F_geo` mask.
