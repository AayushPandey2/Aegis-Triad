"""Manifest-backed and synthetic PyTorch Datasets and Hard-Negative Sampler."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from cloak.portraits import generate_fitzpatrick_portrait, generate_nonliving_targets
from cloak_torch.compositor import facial_stiffness_map


def _load_rgb_tensor(path: Path, size: int | None = None) -> Tensor:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if size is not None and rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1))).contiguous()


def _load_mask_signed_distance(mask_path: Path | None, h: int, w: int) -> Tensor:
    if mask_path is not None and mask_path.is_file():
        with Image.open(mask_path) as im:
            m = im.convert("L")
            if m.size != (w, h):
                m = m.resize((w, h), Image.Resampling.BILINEAR)
            arr = (np.asarray(m, dtype=np.float32) / 255.0) > 0.5
        # Smooth approximate signed distance scaled to ROI radius
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        if np.any(arr):
            ys, xs = np.where(arr)
            cy = float(np.mean(ys))
            cx = float(np.mean(xs))
            ry = max(8.0, 0.5 * float(np.max(ys) - np.min(ys)))
            rx = max(8.0, 0.5 * float(np.max(xs) - np.min(xs)))
            norm_r = np.hypot((yy - cy) / ry, (xx - cx) / rx)
            sd = (1.0 - norm_r) * math.sqrt(ry * rx)
            sd = np.where(arr, np.maximum(sd, 1.0), np.minimum(sd, -1.0))
            return torch.from_numpy(sd.astype(np.float32))
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    ry, rx = 0.38 * h, 0.32 * w
    norm_r = torch.hypot((yy - 0.5 * (h - 1)) / ry, (xx - 0.5 * (w - 1)) / rx)
    return (1.0 - norm_r) * math.sqrt(ry * rx)


class CloakManifestDataset(Dataset[dict[str, Any]]):
    """Dataset loading curated Stage 1-3 and Phase 5 splits from manifests/."""

    def __init__(
        self,
        data_root: str | Path,
        *,
        split: str = "stage1_train",
        seed: int = 42,
        image_size: int | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.seed = int(seed)
        self.image_size = image_size

        manifests_dir = self.data_root / "manifests"
        splits_obj = json.loads((manifests_dir / "splits.json").read_text(encoding="utf-8"))
        if split not in splits_obj:
            raise KeyError(f"Split {split!r} not found in {manifests_dir / 'splits.json'}")
        split_ids = list(splits_obj[split])
        if split == "phase5_test_identities" and split_ids and isinstance(split_ids[0], int):
            target_clusters = set(int(c) for c in split_ids)
        else:
            target_clusters = None

        portraits: dict[str, dict[str, Any]] = {}
        with (manifests_dir / "portraits_master.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    portraits[rec["id"]] = rec

        distractors: dict[str, dict[str, Any]] = {}
        with (manifests_dir / "distractors_master.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    distractors[rec["id"]] = rec

        target_index: dict[str, dict[str, Any]] = {}
        with (manifests_dir / "target_index.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    target_index[rec["portrait_id"]] = rec

        self.portraits = portraits
        self.distractors = distractors
        self.target_index = target_index
        if target_clusters is not None:
            self.ids = sorted(pid for pid, rec in portraits.items() if int(rec["identity_cluster"]) in target_clusters)
        else:
            self.ids = [str(pid) for pid in split_ids if str(pid) in portraits]

    def __len__(self) -> int:
        return len(self.ids)

    def _resolve_path(self, p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (self.data_root / p)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        pid = self.ids[idx]
        rec = self.portraits[pid]
        t_rec = self.target_index[pid]

        # Deterministic selection among top-k matched T_sem distractors using (seed, pid)
        t_sem_list = t_rec["t_sem_ids"]
        rng = np.random.default_rng(abs(hash((self.seed, pid))) % (2**32))
        t_sem_id = t_sem_list[int(rng.integers(0, len(t_sem_list)))]
        pu_id = t_rec["phantom_p_u_id"]

        p_path = self._resolve_path(rec["aligned_512_path"])
        t_path = self._resolve_path(self.distractors[t_sem_id]["path_512"])
        pu_path = self._resolve_path(self.portraits[pu_id]["aligned_512_path"])

        portrait_t = _load_rgb_tensor(p_path, size=self.image_size)
        _, h, w = portrait_t.shape
        t_sem_t = _load_rgb_tensor(t_path, size=h)
        pu_t = _load_rgb_tensor(pu_path, size=h)

        m_str = rec.get("mask_path")
        m_path = self._resolve_path(m_str) if m_str else None
        sd_t = _load_mask_signed_distance(m_path, h, w)
        w_stiff = facial_stiffness_map(h, w, dtype=torch.float32)

        return {
            "portrait_id": pid,
            "portrait": portrait_t,
            "image": portrait_t,
            "t_sem_id": t_sem_id,
            "t_sem": t_sem_t,
            "phantom_p_u_id": pu_id,
            "phantom_p_u": pu_t,
            "signed_distance": sd_t,
            "w_stiff": w_stiff,
            "key_hex": str(t_rec["key_hex"]),
            "is_12mp": bool(rec.get("is_12mp", False)),
            "source": str(rec.get("source", "unknown")),
        }


class SyntheticCloakDataset(Dataset[dict[str, Any]]):
    """Deterministic synthetic Fitzpatrick I-VI + non-living target dataset for dry-runs/smoke tests."""

    def __init__(
        self,
        num_samples: int = 16,
        *,
        size: int = 128,
        seed: int = 42,
    ) -> None:
        self.num_samples = max(4, int(num_samples))
        self.size = int(size)
        self.seed = int(seed)
        self._targets = generate_nonliving_targets(self.num_samples, size=self.size)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        fitz = (idx % 6) + 1
        var = idx // 6
        syn_p = generate_fitzpatrick_portrait(fitz, var, size=self.size, index=idx)
        syn_t = self._targets[idx % len(self._targets)]
        pu_idx = (idx + 3) % self.num_samples
        syn_pu = generate_fitzpatrick_portrait((pu_idx % 6) + 1, pu_idx // 6, size=self.size, index=pu_idx)

        p_chw = torch.from_numpy(np.transpose(syn_p.srgb, (2, 0, 1)).astype(np.float32))
        t_chw = torch.from_numpy(np.transpose(syn_t.srgb, (2, 0, 1)).astype(np.float32))
        pu_chw = torch.from_numpy(np.transpose(syn_pu.srgb, (2, 0, 1)).astype(np.float32))
        sd = torch.from_numpy(syn_p.signed_distance.astype(np.float32))
        w_stiff = torch.from_numpy(syn_p.w_stiff.astype(np.float32))
        key_hex = f"{(self.seed + idx):064x}"

        return {
            "portrait_id": f"syn_{idx:04d}",
            "portrait": p_chw,
            "image": p_chw,
            "t_sem_id": f"syn_t_{idx:04d}",
            "t_sem": t_chw,
            "phantom_p_u_id": f"syn_{pu_idx:04d}",
            "phantom_p_u": pu_chw,
            "signed_distance": sd,
            "w_stiff": w_stiff,
            "key_hex": key_hex,
            "is_12mp": False,
            "source": "synthetic",
        }


class HardNegativeSampler(Sampler[int]):
    """Weighted sampler that oversamples the hardest `hard_fraction` items by `oversample_factor` (2.0x)."""

    def __init__(
        self,
        num_samples: int | None = None,
        *,
        scores: Sequence[float] | None = None,
        hardness_scores: Sequence[float] | None = None,
        hard_fraction: float = 0.15,
        oversample_factor: float = 2.0,
        seed: int = 42,
    ) -> None:
        raw_scores = scores if scores is not None else hardness_scores
        if num_samples is None:
            if raw_scores is None:
                raise ValueError("Either num_samples or scores must be provided.")
            num_samples = len(raw_scores)
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if not (0.0 < hard_fraction < 1.0):
            raise ValueError(f"hard_fraction must lie in (0, 1), got {hard_fraction}")
        if oversample_factor < 1.0:
            raise ValueError(f"oversample_factor must be >= 1.0, got {oversample_factor}")

        self.num_samples = int(num_samples)
        self.hard_fraction = float(hard_fraction)
        self.oversample_factor = float(oversample_factor)
        self.rng = np.random.default_rng(seed)
        self.weights = np.ones(self.num_samples, dtype=np.float64)
        if raw_scores is not None:
            self.update_hardness(raw_scores)

    def update_hardness(self, scores: Sequence[float]) -> None:
        arr = np.asarray(scores, dtype=np.float64)
        if arr.shape != (self.num_samples,):
            raise ValueError(f"Expected {self.num_samples} hardness scores, got {arr.shape}")
        n_hard = max(1, int(round(self.hard_fraction * self.num_samples)))
        hard_idx = np.argsort(arr)[-n_hard:]
        w = np.ones(self.num_samples, dtype=np.float64)
        w[hard_idx] = self.oversample_factor
        self.weights = w / np.sum(w)

    def __iter__(self) -> Iterator[int]:
        probs = self.weights / np.sum(self.weights)
        draws = self.rng.choice(self.num_samples, size=self.num_samples, replace=True, p=probs)
        return iter(int(i) for i in draws)

    def __len__(self) -> int:
        return self.num_samples
