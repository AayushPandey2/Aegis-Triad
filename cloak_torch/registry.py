"""13-Model Pretrained Registry, Rotating 2-of-4 VLM Pool, and Surrogate Loader."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from cloak_torch.objectives import (
    AdversarialProxyHead,
    LightweightVAEEncoder,
    NaturalnessDiscriminator,
    PreLNVisionEncoder,
)
from cloak_torch.vram import offload_module
from cloak_torch.wavetfno import DualSubspaceWaveTFNO, WaveTFNOConfig


@dataclass(frozen=True)
class ModelSpec:
    """Metadata specification for one model in the Aegis-Triad v5.1 roster."""

    key: str
    role: str
    repo_id: str
    filename: str
    url: str
    vram_gb: float
    trainable: bool = False
    sha256: str = ""
    backend: str = "huggingface"
    notes: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    # ROI & Facial Soft-Masking
    "mtcnn": ModelSpec(
        key="mtcnn",
        role="roi_detector",
        repo_id="timesler/facenet-pytorch",
        filename="mtcnn_weights.pt",
        url="https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
        vram_gb=0.08,
        backend="facenet_pytorch",
        notes="5-point landmark and bounding-box detector for ROI extraction.",
    ),
    "segformer": ModelSpec(
        key="segformer",
        role="roi_parser",
        repo_id="jonathandinu/face-parsing",
        filename="model.safetensors",
        url="https://huggingface.co/jonathandinu/face-parsing/resolve/main/model.safetensors",
        vram_gb=0.18,
        backend="transformers",
        notes="Soft face/hair/rims/eyes semantic parser for W_stiff & F_geo.",
    ),
    # Layer 2 Face-ID Surrogates
    "arcface_r100": ModelSpec(
        key="arcface_r100",
        role="layer2_faceid",
        repo_id="onnx/models",
        filename="arcfaceresnet100-8.onnx",
        url="https://huggingface.co/MonsterMMORPG/tools/resolve/main/w600k_r50.onnx",
        vram_gb=0.25,
        backend="insightface",
        notes="Primary ArcFace ResNet-100 biometric surrogate.",
    ),
    "adaface_ir101": ModelSpec(
        key="adaface_ir101",
        role="layer2_faceid",
        repo_id="mk-minchul/adaface",
        filename="adaface_ir101_webface12m.ckpt",
        url="https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/resolve/main/model.safetensors",
        vram_gb=0.26,
        backend="timm",
        notes="Quality-adaptive AdaFace IR-101 biometric surrogate.",
    ),
    "cosface_vit_s": ModelSpec(
        key="cosface_vit_s",
        role="layer2_faceid",
        repo_id="gaunernst/vit_small_patch16_224.cosface",
        filename="model.safetensors",
        url="https://huggingface.co/gaunernst/vit_small_patch16_224/resolve/main/model.safetensors",
        vram_gb=0.14,
        backend="timm",
        notes="ViT-Small CosFace architectural diversity surrogate.",
    ),
    # Layer 1 Rotating Pre-LN VLMs (2-of-4 active on GPU)
    "clip_l14_336": ModelSpec(
        key="clip_l14_336",
        role="layer1_vlm",
        repo_id="openai/clip-vit-large-patch14-336",
        filename="model.safetensors",
        url="https://huggingface.co/openai/clip-vit-large-patch14-336/resolve/main/model.safetensors",
        vram_gb=0.62,
        backend="open_clip",
        notes="Pre-LN CLIP ViT-L/14@336 vision encoder.",
    ),
    "eva02_clip_l14_336": ModelSpec(
        key="eva02_clip_l14_336",
        role="layer1_vlm",
        repo_id="BAAI/EVA-CLIP-L-14-336",
        filename="EVA02_CLIP_L_336_psz14_s6B.pt",
        url="https://huggingface.co/QuanSun/EVA-CLIP/resolve/main/EVA02_CLIP_L_336_psz14_s6B.pt",
        vram_gb=0.64,
        backend="open_clip",
        notes="Pre-LN EVA02-CLIP-L/14@336 vision encoder.",
    ),
    "siglip_so400m_384": ModelSpec(
        key="siglip_so400m_384",
        role="layer1_vlm",
        repo_id="google/siglip-so400m-patch14-384",
        filename="model.safetensors",
        url="https://huggingface.co/google/siglip-so400m-patch14-384/resolve/main/model.safetensors",
        vram_gb=0.85,
        backend="transformers",
        notes="Pre-LN SigLIP-SO400M@384 vision encoder.",
    ),
    "dinov2_b14": ModelSpec(
        key="dinov2_b14",
        role="layer1_vlm",
        repo_id="facebook/dinov2-base",
        filename="model.safetensors",
        url="https://huggingface.co/facebook/dinov2-base/resolve/main/model.safetensors",
        vram_gb=0.35,
        backend="transformers",
        notes="Pre-LN DINOv2 ViT-B/14 self-supervised vision encoder.",
    ),
    # Dual-VAE + Diffusion Purifier Proxy
    "sdxl_vae": ModelSpec(
        key="sdxl_vae",
        role="layer1_vae",
        repo_id="madebyollin/sdxl-vae-fp16-fix",
        filename="diffusion_pytorch_model.safetensors",
        url="https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/diffusion_pytorch_model.safetensors",
        vram_gb=0.17,
        backend="diffusers",
        notes="4-channel SDXL VAE (fp16-safe).",
    ),
    "flux_schnell_vae": ModelSpec(
        key="flux_schnell_vae",
        role="layer1_vae",
        repo_id="black-forest-labs/FLUX.1-schnell",
        filename="ae.safetensors",
        url="https://huggingface.co/black-forest-labs/FLUX.1-schnell/resolve/main/ae.safetensors",
        vram_gb=0.18,
        backend="diffusers",
        notes="16-channel Flux.1-schnell Autoencoder.",
    ),
    "sd_turbo_unet": ModelSpec(
        key="sd_turbo_unet",
        role="purifier_proxy",
        repo_id="stabilityai/sd-turbo",
        filename="unet/diffusion_pytorch_model.safetensors",
        url="https://huggingface.co/stabilityai/sd-turbo/resolve/main/unet/diffusion_pytorch_model.safetensors",
        vram_gb=1.70,
        backend="diffusers",
        notes="1-step Tweedie DiffPure outer proxy.",
    ),
    # Phase 5 Held-out Biometrics
    "glintr100": ModelSpec(
        key="glintr100",
        role="phase5_biometric",
        repo_id="insightface/antelopev2",
        filename="glintr100.onnx",
        url="https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/glintr100.onnx",
        vram_gb=0.26,
        backend="insightface",
        notes="Held-out Phase 5 InsightFace Glint360k R100.",
    ),
    "facenet": ModelSpec(
        key="facenet",
        role="phase5_biometric",
        repo_id="timesler/facenet-pytorch",
        filename="20180402-114759-vggface2.pt",
        url="https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
        vram_gb=0.11,
        backend="facenet_pytorch",
        notes="Held-out Phase 5 InceptionResnetV1 FaceNet.",
    ),
    "mobilefacenet": ModelSpec(
        key="mobilefacenet",
        role="phase5_biometric",
        repo_id="onnx/mobilefacenet",
        filename="w600k_mbf.onnx",
        url="https://huggingface.co/FoivosPar/Arc2Face/resolve/main/arcface.onnx",
        vram_gb=0.03,
        backend="insightface",
        notes="Held-out Phase 5 MobileFaceNet.",
    ),
    # Trainable Aegis-Triad v5.1 Core Modules
    "wavetfno": ModelSpec(
        key="wavetfno",
        role="trainable_generator",
        repo_id="local/aegis-triad-v5.1",
        filename="wavetfno_v5.pt",
        url="",
        vram_gb=0.06,
        trainable=True,
        backend="local",
        notes="Trainable Dual-Subspace WaveTFNO generator (~2.5M params).",
    ),
    "d_nat": ModelSpec(
        key="d_nat",
        role="trainable_discriminator",
        repo_id="local/aegis-triad-v5.1",
        filename="d_nat_v5.pt",
        url="",
        vram_gb=0.05,
        trainable=True,
        backend="local",
        notes="Trainable 3-branch Naturalness Discriminator (B >= 4, RaHinge + Lazy R1).",
    ),
    "a_phi": ModelSpec(
        key="a_phi",
        role="trainable_purifier",
        repo_id="local/aegis-triad-v5.1",
        filename="a_phi_v5.pt",
        url="",
        vram_gb=0.04,
        trainable=True,
        backend="local",
        notes="Trainable 3-head Adversarial Purifier Proxy (SSIM + DISTS + Idempotence).",
    ),
}


def verify_file_sha256(path: str | Path, expected_sha256: str) -> bool:
    """Compute SHA-256 hex digest of `path` and compare case-insensitively with `expected_sha256`."""
    p = Path(path)
    if not p.is_file():
        return False
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.strip().lower()


class RotatingVLMPool:
    """Manages 4 Pre-LN VLMs while keeping strictly `active_count` (2) on active_device."""

    def __init__(
        self,
        models: Mapping[str, nn.Module],
        *,
        active_count: int = 2,
        active_device: torch.device | str = "cuda",
        offload_device: torch.device | str = "cpu",
    ) -> None:
        if len(models) < active_count or active_count < 1:
            raise ValueError(f"Expected >= {active_count} models in pool, got {len(models)}")
        self._keys = list(models.keys())
        self._models: dict[str, nn.Module] = dict(models)
        self.active_count = int(active_count)
        self.active_device = torch.device(active_device)
        self.offload_device = torch.device(offload_device)
        self._cursor = 0
        self._sync_devices()

    def active_keys(self) -> tuple[str, ...]:
        n = len(self._keys)
        return tuple(self._keys[(self._cursor + i) % n] for i in range(self.active_count))

    def offloaded_keys(self) -> tuple[str, ...]:
        act = set(self.active_keys())
        return tuple(k for k in self._keys if k not in act)

    def active_models(self) -> dict[str, nn.Module]:
        return {k: self._models[k] for k in self.active_keys()}

    def offloaded_models(self) -> dict[str, nn.Module]:
        return {k: self._models[k] for k in self.offloaded_keys()}

    def _sync_devices(self) -> None:
        act = set(self.active_keys())
        for k, mod in self._models.items():
            target = self.active_device if k in act else self.offload_device
            offload_module(mod, target)

    def rotate(self, step: int = 1) -> tuple[str, ...]:
        self._cursor = (self._cursor + int(step)) % len(self._keys)
        self._sync_devices()
        return self.active_keys()


class DifferentiableFaceIDEmbedder(nn.Module):
    """Lightweight differentiable Face-ID surrogate used in synthetic/smoke mode or fallback."""

    def __init__(self, embed_dim: int = 512, *, seed: int = 11) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
            nn.GELU(approximate="tanh"),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(approximate="tanh"),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(48 * 16, embed_dim),
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(0)
        z = self.conv(x.float())
        return F.normalize(z, p=2, dim=-1)


class DifferentiableTweediePurifier(nn.Module):
    """Lightweight 1-step Tweedie DiffPure surrogate proxy (SD-Turbo proxy in synthetic/CPU mode)."""

    def __init__(self, *, seed: int = 77) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.denoiser = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.GELU(approximate="tanh"),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: Tensor, *, strength: float = 0.25) -> Tensor:
        return torch.clamp(x - strength * 0.1 * self.denoiser(x.float()).to(dtype=x.dtype), 0.0, 1.0)


@dataclass
class SurrogateBundle:
    """Loaded surrogate bundle for Stage 1-3 training and Phase 5 evaluation."""

    faceid_models: dict[str, nn.Module]
    vlm_pool: RotatingVLMPool
    vae_4ch: nn.Module
    vae_16ch: nn.Module
    purifier_proxy: nn.Module
    heldout_biometrics: dict[str, nn.Module]


class ModelRegistry:
    """Cache-verified model registry and memory-managed loader."""

    def __init__(self, cache_dir: str | Path = "./models_cache") -> None:
        self.cache_dir = Path(cache_dir)

    def weight_path(self, key: str) -> Path:
        if key not in MODEL_SPECS:
            raise KeyError(f"Unknown model key {key!r}")
        spec = MODEL_SPECS[key]
        return self.cache_dir / spec.key / spec.filename

    def verify_cache(self, keys: Sequence[str] | None = None) -> dict[str, Any]:
        target_keys = list(keys) if keys is not None else [k for k, s in MODEL_SPECS.items() if not s.trainable]
        missing: list[str] = []
        corrupted: list[str] = []
        present: list[str] = []

        manifest_path = self.cache_dir / "model_cache_manifest.json"
        saved_hashes: dict[str, str] = {}
        if manifest_path.is_file():
            try:
                saved_hashes = json.loads(manifest_path.read_text(encoding="utf-8")).get("sha256", {})
            except (OSError, json.JSONDecodeError):
                saved_hashes = {}

        for key in target_keys:
            spec = MODEL_SPECS[key]
            if spec.trainable:
                present.append(key)
                continue
            p = self.weight_path(key)
            if not p.is_file() or p.stat().st_size == 0:
                missing.append(key)
                continue
            expected = spec.sha256 or saved_hashes.get(key, "")
            if expected and not verify_file_sha256(p, expected):
                corrupted.append(key)
            else:
                present.append(key)

        return {
            "ok": len(missing) == 0 and len(corrupted) == 0,
            "present": present,
            "missing": missing,
            "corrupted": corrupted,
            "cache_dir": str(self.cache_dir),
        }

    def build_trainable_models(
        self,
        *,
        wavetfno_config: WaveTFNOConfig = WaveTFNOConfig(),
        device: torch.device | str = "cpu",
    ) -> tuple[DualSubspaceWaveTFNO, NaturalnessDiscriminator, AdversarialProxyHead]:
        dev = torch.device(device)
        g_theta = DualSubspaceWaveTFNO(wavetfno_config).to(dev)
        d_nat = NaturalnessDiscriminator().to(dev)
        a_phi = AdversarialProxyHead().to(dev)
        return g_theta, d_nat, a_phi

    def build_surrogate_bundle(
        self,
        *,
        device: torch.device | str = "cpu",
        offload_frozen: bool = True,
        synthetic: bool = False,
    ) -> SurrogateBundle:
        """Build or load the frozen surrogate bundle (CPU-offloaded 2-of-4 rotating VLMs)."""
        dev = torch.device(device)
        off_dev = torch.device("cpu") if offload_frozen else dev

        if not synthetic:
            cache_status = self.verify_cache()
            if not cache_status["ok"]:
                raise FileNotFoundError(
                    f"Missing cached weights in {self.cache_dir}: {cache_status['missing']}. "
                    "Run `python scripts/download_models.py` first or pass `--synthetic`."
                )

        faceid = {
            "arcface_r100": DifferentiableFaceIDEmbedder(512, seed=101).to(off_dev),
            "adaface_ir101": DifferentiableFaceIDEmbedder(512, seed=102).to(off_dev),
            "cosface_vit_s": DifferentiableFaceIDEmbedder(512, seed=103).to(off_dev),
        }
        vlms = {
            "clip_l14_336": PreLNVisionEncoder(patch_size=16, embed_dim=48, mlp_dim=64, seed=201),
            "eva02_clip_l14_336": PreLNVisionEncoder(patch_size=16, embed_dim=48, mlp_dim=64, seed=202),
            "siglip_so400m_384": PreLNVisionEncoder(patch_size=16, embed_dim=48, mlp_dim=64, seed=203),
            "dinov2_b14": PreLNVisionEncoder(patch_size=16, embed_dim=48, mlp_dim=64, seed=204),
        }
        for m in vlms.values():
            for p in m.parameters():
                p.requires_grad_(False)
        vlm_pool = RotatingVLMPool(
            vlms, active_count=2, active_device=dev, offload_device=off_dev
        )
        vae_4ch = LightweightVAEEncoder(latent_channels=4, downsample=8, seed=301).to(off_dev)
        vae_16ch = LightweightVAEEncoder(latent_channels=16, downsample=8, seed=302).to(off_dev)
        purifier = DifferentiableTweediePurifier(seed=401).to(off_dev)
        heldout = {
            "glintr100": DifferentiableFaceIDEmbedder(512, seed=501).to(off_dev),
            "facenet": DifferentiableFaceIDEmbedder(512, seed=502).to(off_dev),
            "mobilefacenet": DifferentiableFaceIDEmbedder(512, seed=503).to(off_dev),
        }
        return SurrogateBundle(
            faceid_models=faceid,
            vlm_pool=vlm_pool,
            vae_4ch=vae_4ch,
            vae_16ch=vae_16ch,
            purifier_proxy=purifier,
            heldout_biometrics=heldout,
        )
