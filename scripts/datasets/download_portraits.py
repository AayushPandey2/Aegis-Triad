#!/usr/bin/env python3
"""Download, filter, align, and register the Cloak human portrait bank.

Supports:
- FFHQ (70,000)
- FairFace (108,501, Fitzpatrick I-VI annotated & balanced)
- CelebA-HQ (30,000)
- Raw 12 MP CC0 portraits (200-500, >= 10-12 MP verified)
- Deterministic --synthetic-smoke mode (pure NumPy + Pillow, zero ML deps)
- --verify-only manifest and image integrity verification
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageOps

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloak.pipeline import elliptical_signed_distance
from cloak.portraits import generate_fitzpatrick_portrait
from scripts.datasets.common import (
    CANONICAL_5PT_512,
    MIN_12MP_ALLOWABLE_PIXELS,
    MIN_12MP_PIXELS,
    VALID_PORTRAIT_SOURCES,
    DetectedFace,
    FaceDetector,
    RateLimiter,
    align_portrait_512,
    atomic_write_json,
    atomic_write_jsonl,
    build_http_session,
    download_file,
    ensure_dir,
    estimate_fitzpatrick_ita,
    fetch_json,
    load_json,
    load_jsonl,
    merge_jsonl_by_id,
    progress_iter,
    resolve_data_path,
    sanitize_to_srgb_image,
    to_relative_posix,
    validate_portrait_record,
)

DEFAULT_SOURCE_TARGETS: dict[str, int] = {
    "ffhq": 70_000,
    "fairface": 108_501,
    "celebahq": 30_000,
    "raw12mp": 500,
}

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
PEXELS_SEARCH_URL = "https://api.pexels.com/v1/search"
UNSPLASH_SEARCH_URL = "https://api.unsplash.com/search/photos"

RAW12MP_QUERIES: tuple[str, ...] = (
    "CC0 studio portrait",
    "CC0 headshot person",
    "CC0 face portrait",
    "CC0 senior portrait",
    "CC0 woman portrait",
    "CC0 man portrait",
)

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


def _save_mask_from_sd(sd: np.ndarray, dest_path: Path) -> None:
    ensure_dir(dest_path.parent)
    # Soft foreground mask in [0, 255]: 255 inside ROI (sd >= 0), tapering smoothly across 4px border
    alpha = np.clip((sd + 2.0) / 4.0, 0.0, 1.0)
    mask_u8 = np.rint(alpha * 255.0).astype(np.uint8)
    Image.fromarray(mask_u8, mode="L").save(dest_path, format="PNG", compress_level=1)


def _save_elliptical_mask_512(dest_path: Path) -> None:
    sd = elliptical_signed_distance(512, 512)
    _save_mask_from_sd(sd, dest_path)


def _canonical_1024_landmarks() -> tuple[list[float], list[list[float]]]:
    bbox = [220.0, 200.0, 804.0, 860.0]
    landmarks = [[2.0 * x, 2.0 * y] for (x, y) in CANONICAL_5PT_512]
    return bbox, landmarks


def _iter_local_images(root_dir: Path) -> Iterator[Path]:
    for path in sorted(root_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def _load_download_state(state_path: Path) -> dict[str, Any]:
    if state_path.is_file():
        try:
            data = load_json(state_path)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"completed_ids": {}}


def _save_download_state(state_path: Path, state: dict[str, Any]) -> None:
    atomic_write_json(state_path, state)


def _write_synthetic_smoke(
    data_root: Path,
    sources: list[str],
    *,
    smoke_per_source: int | None,
    smoke_scale: float,
    min_12mp_pixels: int,
    resume: bool,
) -> list[dict[str, Any]]:
    """Generate a deterministic synthetic smoke portrait corpus covering all sources & I-VI."""
    existing_by_id: dict[str, dict[str, Any]] = {}
    manifest_path = data_root / "manifests" / "portraits_master.jsonl"
    if resume and manifest_path.is_file():
        for rec in load_jsonl(manifest_path):
            existing_by_id[str(rec["id"])] = rec

    subj_cache_path = data_root / "cache" / "synthetic_subjects.json"
    subject_map: dict[str, str] = {}
    if resume and subj_cache_path.is_file():
        loaded = load_json(subj_cache_path)
        if isinstance(loaded, dict):
            subject_map = {str(k): str(v) for k, v in loaded.items()}

    if smoke_per_source is not None:
        counts = {src: max(1, int(smoke_per_source)) for src in sources}
    else:
        s = max(0.25, float(smoke_scale))
        counts = {
            "ffhq": max(6, int(round(60 * s))),
            "fairface": max(6, int(round(48 * s))),
            "celebahq": max(6, int(round(36 * s))),
            "raw12mp": max(2, int(round(6 * s))),
        }

    # Plan deterministic records, including >= 6 multi-photo identities (6 photos each)
    # when default smoke size is used (or proportional when --smoke-per-source is set).
    specs: list[tuple[str, str, int, int, str]] = []
    # Tuple: (portrait_id, source, fitzpatrick, variation, subject_id)
    multi_subject_sources: list[tuple[str, int, int]] = []
    if smoke_per_source is None:
        s = max(0.25, float(smoke_scale))
        p5_cluster_target = max(2, round(6 * s))
        singleton_reserve = {
            "ffhq": max(6, round(0.45 * counts["ffhq"])),
            "fairface": max(6, round(0.65 * counts["fairface"])),
            "celebahq": max(3, round(0.30 * counts["celebahq"])),
        }
        source_caps = {
            src: max(0, (counts[src] - singleton_reserve[src]) // 6)
            for src in ("ffhq", "celebahq", "fairface")
            if src in sources
        }
        source_used_clusters: Counter[str] = Counter()
        subj_idx = 0
        eligible_srcs = [s_name for s_name in ("ffhq", "celebahq", "fairface") if s_name in source_caps]
        while len(multi_subject_sources) < p5_cluster_target and eligible_srcs:
            made_progress = False
            for src in eligible_srcs:
                if len(multi_subject_sources) >= p5_cluster_target:
                    break
                if source_used_clusters[src] < source_caps[src]:
                    ftype = (subj_idx % 6) + 1
                    multi_subject_sources.append((src, subj_idx, ftype))
                    source_used_clusters[src] += 1
                    subj_idx += 1
                    made_progress = True
            if not made_progress:
                break
    else:
        # Create as many 6-photo identities as fit inside smoke_per_source across non-12mp sources
        subj_idx = 0
        for src in ("ffhq", "fairface", "celebahq"):
            if src in sources and counts[src] >= 6:
                ftype = (subj_idx % 6) + 1
                multi_subject_sources.append((src, subj_idx, ftype))
                subj_idx += 1

    multi_used_per_source: Counter[str] = Counter()
    for src, sidx, ftype in multi_subject_sources:
        subj_id = f"subj_{sidx:03d}"
        for k in range(6):
            idx_in_src = multi_used_per_source[src]
            if idx_in_src >= counts[src]:
                break
            pid = f"{src}_{idx_in_src:05d}"
            specs.append((pid, src, ftype, k, subj_id))
            multi_used_per_source[src] += 1

    singleton_counter = 100
    for src in sources:
        total_for_src = counts[src]
        start_idx = multi_used_per_source[src]
        for idx in range(start_idx, total_for_src):
            pid = f"{src}_{idx:05d}"
            ftype = ((idx - start_idx) % 6) + 1
            var = (idx // 6) % 5
            subj_id = f"subj_{singleton_counter:04d}"
            singleton_counter += 1
            specs.append((pid, src, ftype, var, subj_id))

    records: list[dict[str, Any]] = []
    # Cache rendered base portraits and masks by (fitzpatrick, variation) so
    # --synthetic-smoke stays < 3s even for 150 portraits.
    render_cache: dict[
        tuple[int, int],
        tuple[Image.Image, bytes, bytes, float, float, float, float],
    ] = {}
    feather_alpha_1800: Image.Image | None = None

    def _get_cached_portrait(
        ftype_val: int, var_val: int
    ) -> tuple[Image.Image, bytes, bytes, float, float, float, float]:
        key = (ftype_val, var_val)
        cached = render_cache.get(key)
        if cached is not None:
            return cached
        base_sz = 96
        scale = 512.0 / float(base_sz)
        syn = generate_fitzpatrick_portrait(ftype_val, var_val, size=base_sz)
        u8_base = np.clip(np.rint(syn.srgb * 255.0), 0, 255).astype(np.uint8)
        im_512 = Image.fromarray(u8_base, mode="RGB").resize(
            (512, 512), Image.Resampling.BILINEAR
        )
        buf_img = io.BytesIO()
        im_512.save(buf_img, format="PNG", compress_level=0)

        alpha_base = np.clip((syn.signed_distance * scale + 2.0) / 4.0, 0.0, 1.0)
        mask_base_u8 = np.rint(alpha_base * 255.0).astype(np.uint8)
        mask_512 = Image.fromarray(mask_base_u8, mode="L").resize(
            (512, 512), Image.Resampling.BILINEAR
        )
        buf_mask = io.BytesIO()
        mask_512.save(buf_mask, format="PNG", compress_level=0)

        cy_512 = syn.center_yx[0] * scale
        cx_512 = syn.center_yx[1] * scale
        ry_512 = syn.radii_yx[0] * scale
        rx_512 = syn.radii_yx[1] * scale
        entry = (
            im_512,
            buf_img.getvalue(),
            buf_mask.getvalue(),
            cy_512,
            cx_512,
            ry_512,
            rx_512,
        )
        render_cache[key] = entry
        return entry

    for pid, src, ftype, var, subj_id in progress_iter(
        specs, total=len(specs), desc="Synthesizing smoke portraits"
    ):
        subject_map[pid] = subj_id

        if resume and pid in existing_by_id:
            try:
                validate_portrait_record(
                    existing_by_id[pid],
                    data_root=data_root,
                    check_files=True,
                    min_12mp_pixels=min_12mp_pixels,
                )
                records.append(existing_by_id[pid])
                continue
            except Exception:
                pass

        is_12mp = src == "raw12mp"
        raw_dir = ensure_dir(data_root / "portraits" / "raw" / src)
        aligned_dir = ensure_dir(data_root / "portraits" / "aligned_512" / src)
        mask_dir = ensure_dir(data_root / "portraits" / "masks" / src)

        aligned_path = aligned_dir / f"{pid}.png"
        mask_path = mask_dir / f"{pid}.png"

        im_512, png_512_bytes, mask_png_bytes, cy, cx, ry, rx = _get_cached_portrait(ftype, var)

        if is_12mp:
            raw_path = raw_dir / f"{pid}.jpg"
            w_raw, h_raw = 4000, 3000
            # Fast 500x375 studio gradient backdrop upscaled to 4000x3000
            yy_s = np.linspace(0.0, 1.0, 375, dtype=np.float32)[:, None]
            xx_s = np.linspace(0.0, 1.0, 500, dtype=np.float32)[None, :]
            rng = np.random.default_rng(9000 + 31 * ftype + 7 * var)
            base_bg = rng.uniform(0.26, 0.48, size=3).astype(np.float32)
            grad = 0.85 + 0.15 * np.cos(math.pi * (xx_s - 0.5)) * np.cos(math.pi * (yy_s - 0.5))
            bg_small = np.clip(base_bg[None, None, :] * grad[:, :, None] * 255.0, 0, 255).astype(
                np.uint8
            )
            canvas = Image.fromarray(bg_small, mode="RGB").resize(
                (w_raw, h_raw), Image.Resampling.BILINEAR
            )

            roi_size = 1800
            roi_big = im_512.resize((roi_size, roi_size), Image.Resampling.BILINEAR)
            if feather_alpha_1800 is None:
                yy_m, xx_m = np.meshgrid(
                    np.linspace(-1.0, 1.0, 225, dtype=np.float32),
                    np.linspace(-1.0, 1.0, 225, dtype=np.float32),
                    indexing="ij",
                )
                rad_m = np.maximum(np.abs(yy_m), np.abs(xx_m))
                feather = np.clip((0.98 - rad_m) / 0.12, 0.0, 1.0)
                feather_alpha_1800 = Image.fromarray(
                    np.rint(feather * 255.0).astype(np.uint8), mode="L"
                ).resize((roi_size, roi_size), Image.Resampling.BILINEAR)
            ox, oy = 1100, 600
            canvas.paste(roi_big, (ox, oy), mask=feather_alpha_1800)
            canvas.save(raw_path, format="JPEG", quality=88)

            scale_roi = roi_size / 512.0
            cx_raw = ox + cx * scale_roi
            cy_raw = oy + cy * scale_roi
            rx_raw = rx * scale_roi
            ry_raw = ry * scale_roi
            bbox = [
                round(cx_raw - rx_raw, 2),
                round(cy_raw - ry_raw, 2),
                round(cx_raw + rx_raw, 2),
                round(cy_raw + ry_raw, 2),
            ]
            landmarks = [
                [round(ox + (cx - 0.30 * rx) * scale_roi, 2), round(oy + (cy - 0.14 * ry) * scale_roi, 2)],
                [round(ox + (cx + 0.30 * rx) * scale_roi, 2), round(oy + (cy - 0.14 * ry) * scale_roi, 2)],
                [round(ox + cx * scale_roi, 2), round(oy + (cy + 0.04 * ry) * scale_roi, 2)],
                [round(ox + (cx - 0.24 * rx) * scale_roi, 2), round(oy + (cy + 0.34 * ry) * scale_roi, 2)],
                [round(ox + (cx + 0.24 * rx) * scale_roi, 2), round(oy + (cy + 0.34 * ry) * scale_roi, 2)],
            ]
            aligned_im, _, _ = align_portrait_512(canvas, bbox, landmarks)
            aligned_im.save(aligned_path, format="PNG", compress_level=0)
        else:
            raw_path = raw_dir / f"{pid}.png"
            raw_path.write_bytes(png_512_bytes)
            aligned_path.write_bytes(png_512_bytes)
            bbox = [
                round(cx - rx, 2),
                round(cy - ry, 2),
                round(cx + rx, 2),
                round(cy + ry, 2),
            ]
            landmarks = [
                [round(cx - 0.30 * rx, 2), round(cy - 0.14 * ry, 2)],
                [round(cx + 0.30 * rx, 2), round(cy - 0.14 * ry, 2)],
                [round(cx, 2), round(cy + 0.04 * ry, 2)],
                [round(cx - 0.24 * rx, 2), round(cy + 0.34 * ry, 2)],
                [round(cx + 0.24 * rx, 2), round(cy + 0.34 * ry, 2)],
            ]

        mask_path.write_bytes(mask_png_bytes)

        rec = {
            "id": pid,
            "source": src,
            "path": to_relative_posix(data_root, raw_path),
            "aligned_512_path": to_relative_posix(data_root, aligned_path),
            "fitzpatrick": int(ftype),
            "identity_cluster": -1,
            "is_12mp": bool(is_12mp),
            "bbox": bbox,
            "landmarks": landmarks,
            "mask_path": to_relative_posix(data_root, mask_path),
        }
        validate_portrait_record(
            rec,
            data_root=data_root,
            check_files=False,
            min_12mp_pixels=min_12mp_pixels,
        )
        records.append(rec)

    atomic_write_json(subj_cache_path, subject_map)
    return records


def _process_real_portrait(
    *,
    pid: str,
    source: str,
    raw_img_path: Path,
    data_root: Path,
    detector: FaceDetector,
    min_12mp_pixels: int,
    assume_ffhq_aligned: bool = False,
    require_single_face: bool = False,
    min_face_box_px: float = 0.0,
    min_side: int = 128,
    pre_clean: Image.Image | None = None,
    pre_face: DetectedFace | None = None,
    pre_fitzpatrick: int | None = None,
) -> dict[str, Any] | None:
    """Sanitize, detect face, align 512x512, estimate Fitzpatrick ITA, and return record."""
    clean = pre_clean if pre_clean is not None else sanitize_to_srgb_image(raw_img_path, min_side=min_side)
    w, h = clean.size
    is_12mp = (w * h) >= min_12mp_pixels
    if source == "raw12mp" and not is_12mp:
        return None

    faces = [pre_face] if pre_face is not None else detector.detect(clean)
    if require_single_face and len(faces) != 1:
        return None

    if faces:
        face = faces[0]
        bbox = face.bbox
        landmarks = face.landmarks
    elif assume_ffhq_aligned and w == 1024 and h == 1024:
        bbox, landmarks = _canonical_1024_landmarks()
    else:
        return None

    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    if min(bw, bh) < min_face_box_px:
        return None

    aligned_dir = ensure_dir(data_root / "portraits" / "aligned_512" / source)
    mask_dir = ensure_dir(data_root / "portraits" / "masks" / source)
    aligned_path = aligned_dir / f"{pid}.png"
    mask_path = mask_dir / f"{pid}.png"

    if assume_ffhq_aligned and w == 1024 and h == 1024:
        aligned_im = clean.resize((512, 512), Image.Resampling.LANCZOS)
    else:
        aligned_im, bbox, landmarks = align_portrait_512(clean, bbox, landmarks)

    aligned_im.save(aligned_path, format="PNG")
    _save_elliptical_mask_512(mask_path)
    fitz = (
        int(pre_fitzpatrick)
        if pre_fitzpatrick is not None
        else estimate_fitzpatrick_ita(clean, bbox=bbox, landmarks=landmarks)
    )

    rec = {
        "id": pid,
        "source": source,
        "path": to_relative_posix(data_root, raw_img_path),
        "aligned_512_path": to_relative_posix(data_root, aligned_path),
        "fitzpatrick": int(fitz),
        "identity_cluster": -1,
        "is_12mp": bool(is_12mp),
        "bbox": [round(float(v), 2) for v in bbox],
        "landmarks": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in landmarks[:5]],
        "mask_path": to_relative_posix(data_root, mask_path),
    }
    validate_portrait_record(
        rec,
        data_root=data_root,
        check_files=True,
        min_12mp_pixels=min_12mp_pixels,
    )
    return rec


def _acquire_ffhq(
    data_root: Path,
    target: int,
    *,
    local_dir: Path | None,
    detector: FaceDetector,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
    min_12mp_pixels: int,
) -> list[dict[str, Any]]:
    raw_dir = ensure_dir(data_root / "portraits" / "raw" / "ffhq")
    records: list[dict[str, Any]] = []

    def _try_existing(pid: str) -> dict[str, Any] | None:
        if resume and pid in existing_by_id:
            try:
                validate_portrait_record(
                    existing_by_id[pid],
                    data_root=data_root,
                    check_files=True,
                    min_12mp_pixels=min_12mp_pixels,
                )
                return existing_by_id[pid]
            except Exception:
                return None
        return None

    if local_dir is not None:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"--ffhq-dir does not exist: {local_dir}")
        for idx, img_path in enumerate(
            progress_iter(_iter_local_images(local_dir), desc="FFHQ (local)")
        ):
            if len(records) >= target:
                break
            pid = f"ffhq_{idx:05d}"
            cached = _try_existing(pid)
            if cached is not None:
                records.append(cached)
                continue
            dest = raw_dir / f"{pid}.png"
            if not (resume and dest.is_file()):
                clean = sanitize_to_srgb_image(img_path, min_side=512)
                clean.save(dest, format="PNG")
            rec = _process_real_portrait(
                pid=pid,
                source="ffhq",
                raw_img_path=dest,
                data_root=data_root,
                detector=detector,
                min_12mp_pixels=min_12mp_pixels,
                assume_ffhq_aligned=True,
                min_side=512,
            )
            if rec is not None:
                records.append(rec)
        return records

    # Try HuggingFace datasets streaming (`marcosv/ffhq-dataset`)
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("marcosv/ffhq-dataset", split="train", streaming=True)
        for idx, row in enumerate(progress_iter(ds, total=target, desc="FFHQ (HF)")):
            if len(records) >= target:
                break
            pid = f"ffhq_{idx:05d}"
            cached = _try_existing(pid)
            if cached is not None:
                records.append(cached)
                continue
            dest = raw_dir / f"{pid}.png"
            if not (resume and dest.is_file()):
                im = row.get("image")
                if not isinstance(im, Image.Image):
                    continue
                clean = sanitize_to_srgb_image(im, min_side=512)
                clean.save(dest, format="PNG")
            rec = _process_real_portrait(
                pid=pid,
                source="ffhq",
                raw_img_path=dest,
                data_root=data_root,
                detector=detector,
                min_12mp_pixels=min_12mp_pixels,
                assume_ffhq_aligned=True,
                min_side=512,
            )
            if rec is not None:
                records.append(rec)
        return records
    except ImportError:
        pass

    # Fallback: direct HTTP download of gaunernst/ffhq-1024-wds tar shards
    shard_cache = ensure_dir(data_root / "cache" / "ffhq_wds")
    session = build_http_session()
    limiter = RateLimiter(0.1)
    idx = 0
    for shard_num in range(70):
        if len(records) >= target:
            break
        shard_name = f"ffhq-1024-wds-{shard_num:04d}.tar"
        shard_url = (
            f"https://huggingface.co/datasets/gaunernst/ffhq-1024-wds/resolve/main/{shard_name}"
        )
        shard_path = shard_cache / shard_name
        try:
            download_file(
                shard_url,
                shard_path,
                session=session,
                resume=resume,
                rate_limiter=limiter,
            )
        except Exception as exc:
            if idx == 0:
                raise RuntimeError(
                    "Unable to acquire FFHQ automatically. Install `datasets` & `huggingface-hub` "
                    "or pass --ffhq-dir /path/to/ffhq-1024x1024. Underlying error: " + str(exc)
                ) from exc
            break
        with tarfile.open(shard_path, "r:*") as tf:
            for member in tf.getmembers():
                if len(records) >= target:
                    break
                if not member.isfile() or Path(member.name).suffix.lower() not in IMAGE_EXTS:
                    continue
                pid = f"ffhq_{idx:05d}"
                idx += 1
                cached = _try_existing(pid)
                if cached is not None:
                    records.append(cached)
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                with Image.open(io.BytesIO(fobj.read())) as opened:
                    clean = sanitize_to_srgb_image(opened, min_side=512)
                dest = raw_dir / f"{pid}.png"
                clean.save(dest, format="PNG")
                rec = _process_real_portrait(
                    pid=pid,
                    source="ffhq",
                    raw_img_path=dest,
                    data_root=data_root,
                    detector=detector,
                    min_12mp_pixels=min_12mp_pixels,
                    assume_ffhq_aligned=True,
                    min_side=512,
                )
                if rec is not None:
                    records.append(rec)
    return records


def _acquire_fairface(
    data_root: Path,
    target: int,
    *,
    local_dir: Path | None,
    detector: FaceDetector,
    balanced: bool,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
    min_12mp_pixels: int,
) -> list[dict[str, Any]]:
    raw_dir = ensure_dir(data_root / "portraits" / "raw" / "fairface")

    def _iter_fairface_images() -> Iterator[Image.Image | Path]:
        if local_dir is not None:
            if not local_dir.is_dir():
                raise FileNotFoundError(f"--fairface-dir does not exist: {local_dir}")
            # Check standard FairFace CSVs if present, else walk directory
            csv_candidates = list(local_dir.glob("*label*.csv"))
            if csv_candidates:
                seen: set[Path] = set()
                for csv_path in sorted(csv_candidates):
                    with open(csv_path, "r", encoding="utf-8") as fh:
                        reader = csv.DictReader(fh)
                        for row in reader:
                            rel = row.get("file") or row.get("path") or ""
                            p = local_dir / rel
                            if p.is_file() and p not in seen:
                                seen.add(p)
                                yield p
            else:
                yield from _iter_local_images(local_dir)
            return

        try:
            from datasets import load_dataset  # type: ignore

            for split in ("train", "validation"):
                ds = load_dataset("HuggingFaceM4/FairFace", "1.25", split=split, streaming=True)
                for row in ds:
                    im = row.get("image")
                    if isinstance(im, Image.Image):
                        yield im
            return
        except ImportError as exc:
            raise RuntimeError(
                "FairFace acquisition requires `datasets` & `huggingface-hub` "
                "(pip install datasets huggingface-hub) or --fairface-dir /path/to/fairface."
            ) from exc

    # When capped and balanced, fill round-robin quotas across Fitzpatrick I..VI
    per_bucket_cap = math.ceil(target / 6) if (balanced and target < DEFAULT_SOURCE_TARGETS["fairface"]) else target
    bucket_counts: Counter[int] = Counter()
    records: list[dict[str, Any]] = []
    idx = 0

    for item in progress_iter(_iter_fairface_images(), desc="FairFace"):
        if len(records) >= target:
            break
        pid = f"fairface_{idx:06d}"
        idx += 1

        if resume and pid in existing_by_id:
            try:
                cached = existing_by_id[pid]
                validate_portrait_record(
                    cached,
                    data_root=data_root,
                    check_files=True,
                    min_12mp_pixels=min_12mp_pixels,
                )
                ft = int(cached["fitzpatrick"] or 3)
                if not balanced or bucket_counts[ft] < per_bucket_cap:
                    bucket_counts[ft] += 1
                    records.append(cached)
                continue
            except Exception:
                pass

        try:
            clean = sanitize_to_srgb_image(item, min_side=128)
        except ValueError:
            continue

        faces = detector.detect(clean)
        if not faces:
            continue
        face = faces[0]
        fitz = estimate_fitzpatrick_ita(clean, bbox=face.bbox, landmarks=face.landmarks)
        if balanced and target < DEFAULT_SOURCE_TARGETS["fairface"]:
            if bucket_counts[fitz] >= per_bucket_cap:
                continue

        dest = raw_dir / f"{pid}.png"
        clean.save(dest, format="PNG")
        rec = _process_real_portrait(
            pid=pid,
            source="fairface",
            raw_img_path=dest,
            data_root=data_root,
            detector=detector,
            min_12mp_pixels=min_12mp_pixels,
            min_side=128,
            pre_clean=clean,
            pre_face=face,
            pre_fitzpatrick=fitz,
        )
        if rec is None:
            dest.unlink(missing_ok=True)
            continue
        bucket_counts[int(rec["fitzpatrick"])] += 1
        records.append(rec)

    return records[:target]


def _acquire_celebahq(
    data_root: Path,
    target: int,
    *,
    local_dir: Path | None,
    detector: FaceDetector,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
    min_12mp_pixels: int,
) -> list[dict[str, Any]]:
    raw_dir = ensure_dir(data_root / "portraits" / "raw" / "celebahq")

    def _iter_celebahq_images() -> Iterator[Image.Image | Path]:
        if local_dir is not None:
            if not local_dir.is_dir():
                raise FileNotFoundError(f"--celebahq-dir does not exist: {local_dir}")
            yield from _iter_local_images(local_dir)
            return
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("mattymchen/celeba-hq", split="train", streaming=True)
            for row in ds:
                im = row.get("image")
                if isinstance(im, Image.Image):
                    yield im
            return
        except ImportError as exc:
            raise RuntimeError(
                "CelebA-HQ acquisition requires `datasets` & `huggingface-hub` "
                "(pip install datasets huggingface-hub) or --celebahq-dir /path/to/celeba-hq."
            ) from exc

    records: list[dict[str, Any]] = []
    idx = 0
    for item in progress_iter(_iter_celebahq_images(), total=target, desc="CelebA-HQ"):
        if len(records) >= target:
            break
        pid = f"celebahq_{idx:05d}"
        idx += 1

        if resume and pid in existing_by_id:
            try:
                validate_portrait_record(
                    existing_by_id[pid],
                    data_root=data_root,
                    check_files=True,
                    min_12mp_pixels=min_12mp_pixels,
                )
                records.append(existing_by_id[pid])
                continue
            except Exception:
                pass

        try:
            clean = sanitize_to_srgb_image(item, min_side=512)
        except ValueError:
            continue
        dest = raw_dir / f"{pid}.png"
        clean.save(dest, format="PNG")
        rec = _process_real_portrait(
            pid=pid,
            source="celebahq",
            raw_img_path=dest,
            data_root=data_root,
            detector=detector,
            min_12mp_pixels=min_12mp_pixels,
            min_side=512,
        )
        if rec is None:
            dest.unlink(missing_ok=True)
            continue
        records.append(rec)

    return records


def _iter_wikimedia_cc0_12mp(
    session: Any,
    limiter: RateLimiter,
    min_12mp_pixels: int,
) -> Iterator[tuple[str, str]]:
    """Yield (unique_key, image_url) for >= 12 MP CC0 / Public Domain portraits on Wikimedia."""
    seen_urls: set[str] = set()
    for query in RAW12MP_QUERIES:
        gsroffset: int | None = 0
        while gsroffset is not None:
            params: dict[str, Any] = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": f"{query} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": 50,
                "gsroffset": gsroffset,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
            }
            data = fetch_json(COMMONS_API_URL, session=session, params=params, rate_limiter=limiter)
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                infos = page.get("imageinfo", [])
                if not infos:
                    continue
                info = infos[0]
                mime = str(info.get("mime", "")).lower()
                if mime not in ("image/jpeg", "image/png", "image/tiff", "image/webp"):
                    continue
                w = int(info.get("width", 0) or 0)
                h = int(info.get("height", 0) or 0)
                if (w * h) < min_12mp_pixels:
                    continue
                ext = info.get("extmetadata", {})
                lic = str(ext.get("LicenseShortName", {}).get("value", "")).lower()
                if "cc0" not in lic and "public domain" not in lic:
                    continue
                url = str(info.get("url", ""))
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    yield f"commons_{page.get('pageid', len(seen_urls))}", url
            cont = data.get("continue", {})
            gsroffset = cont.get("gsroffset")


def _acquire_raw12mp(
    data_root: Path,
    target: int,
    *,
    local_dir: Path | None,
    detector: FaceDetector,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
    min_12mp_pixels: int,
    pexels_api_key: str | None,
    unsplash_access_key: str | None,
) -> list[dict[str, Any]]:
    raw_dir = ensure_dir(data_root / "portraits" / "raw" / "raw12mp")
    records: list[dict[str, Any]] = []

    if local_dir is not None:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"--raw12mp-dir does not exist: {local_dir}")
        for idx, img_path in enumerate(
            progress_iter(_iter_local_images(local_dir), desc="Raw12MP (local)")
        ):
            if len(records) >= target:
                break
            pid = f"raw12mp_{idx:05d}"
            if resume and pid in existing_by_id:
                try:
                    validate_portrait_record(
                        existing_by_id[pid],
                        data_root=data_root,
                        check_files=True,
                        min_12mp_pixels=min_12mp_pixels,
                    )
                    records.append(existing_by_id[pid])
                    continue
                except Exception:
                    pass
            try:
                clean = sanitize_to_srgb_image(img_path, min_side=1000)
            except ValueError:
                continue
            if clean.size[0] * clean.size[1] < min_12mp_pixels:
                continue
            dest = raw_dir / f"{pid}.jpg"
            clean.save(dest, format="JPEG", quality=95)
            rec = _process_real_portrait(
                pid=pid,
                source="raw12mp",
                raw_img_path=dest,
                data_root=data_root,
                detector=detector,
                min_12mp_pixels=min_12mp_pixels,
                require_single_face=True,
                min_face_box_px=300.0,
                min_side=1000,
            )
            if rec is not None:
                records.append(rec)
            else:
                dest.unlink(missing_ok=True)
        return records

    session = build_http_session()
    limiter = RateLimiter(0.25)

    def _candidate_urls() -> Iterator[tuple[str, str, dict[str, str] | None]]:
        yield from (
            (key, url, None)
            for key, url in _iter_wikimedia_cc0_12mp(session, limiter, min_12mp_pixels)
        )
        if pexels_api_key:
            hdrs = {"Authorization": pexels_api_key}
            for q in ("portrait person face", "headshot studio"):
                for page in range(1, 10):
                    data = fetch_json(
                        PEXELS_SEARCH_URL,
                        session=session,
                        params={"query": q, "per_page": 80, "page": page},
                        headers=hdrs,
                        rate_limiter=limiter,
                    )
                    for ph in data.get("photos", []):
                        pw = int(ph.get("width", 0) or 0)
                        ph_h = int(ph.get("height", 0) or 0)
                        if pw * ph_h >= min_12mp_pixels:
                            orig = ph.get("src", {}).get("original")
                            if orig:
                                yield f"pexels_{ph['id']}", orig, None
        if unsplash_access_key:
            hdrs = {"Authorization": f"Client-ID {unsplash_access_key}"}
            for q in ("portrait headshot", "studio face portrait"):
                for page in range(1, 10):
                    data = fetch_json(
                        UNSPLASH_SEARCH_URL,
                        session=session,
                        params={"query": q, "per_page": 30, "page": page},
                        headers=hdrs,
                        rate_limiter=limiter,
                    )
                    for ph in data.get("results", []):
                        pw = int(ph.get("width", 0) or 0)
                        ph_h = int(ph.get("height", 0) or 0)
                        if pw * ph_h >= min_12mp_pixels:
                            raw_u = ph.get("urls", {}).get("raw")
                            if raw_u:
                                yield f"unsplash_{ph['id']}", raw_u, None

    idx = 0
    for key, url, hdrs in progress_iter(_candidate_urls(), total=target, desc="Raw12MP (CC0)"):
        if len(records) >= target:
            break
        pid = f"raw12mp_{idx:05d}"
        if resume and pid in existing_by_id:
            try:
                validate_portrait_record(
                    existing_by_id[pid],
                    data_root=data_root,
                    check_files=True,
                    min_12mp_pixels=min_12mp_pixels,
                )
                records.append(existing_by_id[pid])
                idx += 1
                continue
            except Exception:
                pass

        tmp_dl = ensure_dir(data_root / "cache" / "raw12mp_dl") / f"{key}.img"
        try:
            download_file(url, tmp_dl, session=session, headers=hdrs, resume=resume, rate_limiter=limiter)
            clean = sanitize_to_srgb_image(tmp_dl, min_side=1000)
        except Exception:
            tmp_dl.unlink(missing_ok=True)
            continue

        if clean.size[0] * clean.size[1] < min_12mp_pixels:
            tmp_dl.unlink(missing_ok=True)
            continue

        dest = raw_dir / f"{pid}.jpg"
        clean.save(dest, format="JPEG", quality=95)
        rec = _process_real_portrait(
            pid=pid,
            source="raw12mp",
            raw_img_path=dest,
            data_root=data_root,
            detector=detector,
            min_12mp_pixels=min_12mp_pixels,
            require_single_face=True,
            min_face_box_px=300.0,
            min_side=1000,
        )
        if rec is None:
            dest.unlink(missing_ok=True)
            continue
        records.append(rec)
        idx += 1

    return records


def verify_portraits_manifest(
    data_root: Path,
    *,
    min_12mp_pixels: int = MIN_12MP_ALLOWABLE_PIXELS,
) -> dict[str, Any]:
    """Validate manifests/portraits_master.jsonl and every referenced image/mask on disk."""
    manifest_path = data_root / "manifests" / "portraits_master.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing portrait manifest: {manifest_path}")

    rows = load_jsonl(manifest_path)
    seen_ids: set[str] = set()
    by_source: Counter[str] = Counter()
    by_fitz: Counter[str] = Counter()
    n_12mp = 0

    for raw in rows:
        rec = validate_portrait_record(
            raw,
            data_root=data_root,
            check_files=True,
            min_12mp_pixels=min_12mp_pixels,
        )
        if rec.id in seen_ids:
            raise ValueError(f"Duplicate portrait id in manifest: {rec.id}")
        seen_ids.add(rec.id)
        by_source[rec.source] += 1
        by_fitz[str(rec.fitzpatrick)] += 1
        if rec.is_12mp:
            n_12mp += 1

    return {
        "total_portraits": len(rows),
        "by_source": dict(sorted(by_source.items())),
        "by_fitzpatrick": dict(sorted(by_fitz.items())),
        "is_12mp_count": n_12mp,
    }


def _resolve_sources(raw_sources: list[str]) -> list[str]:
    if "all" in raw_sources:
        return list(VALID_PORTRAIT_SOURCES)
    resolved: list[str] = []
    for s in raw_sources:
        if s not in resolved:
            resolved.append(s)
    return resolved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, sanitize, align, and validate the Cloak human portrait bank."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=(*VALID_PORTRAIT_SOURCES, "all"),
        default=["all"],
        help="Portrait sources to acquire (default: all).",
    )
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing verified files and manifest entries.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing manifests/portraits_master.jsonl and files without downloading.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Generate deterministic synthetic smoke portraits using NumPy + Pillow only.",
    )
    parser.add_argument(
        "--smoke-per-source",
        type=int,
        default=None,
        help="Override number of portraits per source in --synthetic-smoke.",
    )
    parser.add_argument(
        "--smoke-scale",
        type=float,
        default=1.0,
        help="Scale factor for default --synthetic-smoke corpus size.",
    )
    parser.add_argument("--max-per-source", type=int, default=None)
    parser.add_argument(
        "--fairface-balanced",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Balance FairFace samples across Fitzpatrick I-VI when capped.",
    )
    parser.add_argument(
        "--min-12mp-pixels",
        type=int,
        default=MIN_12MP_PIXELS,
        help="Minimum pixel area for raw12mp portraits (floor 10,000,000).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--allow-heuristic-bbox",
        action="store_true",
        help="Allow pure-NumPy heuristic face detector if MTCNN/InsightFace are absent.",
    )
    parser.add_argument("--ffhq-dir", type=Path, default=None)
    parser.add_argument("--fairface-dir", type=Path, default=None)
    parser.add_argument("--celebahq-dir", type=Path, default=None)
    parser.add_argument("--raw12mp-dir", type=Path, default=None)
    parser.add_argument("--pexels-api-key", type=str, default=os.environ.get("PEXELS_API_KEY"))
    parser.add_argument(
        "--unsplash-access-key", type=str, default=os.environ.get("UNSPLASH_ACCESS_KEY")
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_12mp_pixels < MIN_12MP_ALLOWABLE_PIXELS:
        raise ValueError(
            f"--min-12mp-pixels must be >= {MIN_12MP_ALLOWABLE_PIXELS}, got {args.min_12mp_pixels}"
        )

    data_root = args.data_root.resolve()
    ensure_dir(data_root / "manifests")
    ensure_dir(data_root / "cache")

    if args.verify_only:
        summary = verify_portraits_manifest(
            data_root, min_12mp_pixels=args.min_12mp_pixels
        )
        print(json.dumps(summary, indent=2))
        return 0

    sources = _resolve_sources(args.sources)
    raw_manifest_path = data_root / "manifests" / "portraits_raw.jsonl"
    manifest_path = data_root / "manifests" / "portraits_master.jsonl"
    existing_master_records = (
        load_jsonl(manifest_path) if (args.resume and manifest_path.is_file()) else []
    )
    existing_raw_records = (
        load_jsonl(raw_manifest_path)
        if (args.resume and raw_manifest_path.is_file())
        else existing_master_records
    )
    existing_by_id = {str(r["id"]): r for r in existing_raw_records}
    existing_cluster_by_id = {
        str(r["id"]): int(r["identity_cluster"])
        for r in existing_master_records
        if isinstance(r.get("identity_cluster"), int) and r["identity_cluster"] >= 0
    }

    if args.synthetic_smoke:
        new_records = _write_synthetic_smoke(
            data_root,
            sources,
            smoke_per_source=args.smoke_per_source,
            smoke_scale=args.smoke_scale,
            min_12mp_pixels=args.min_12mp_pixels,
            resume=args.resume,
        )
    else:
        detector = FaceDetector(
            backend="auto",
            allow_heuristic=args.allow_heuristic_bbox,
        )
        new_records = []
        for src in sources:
            target = (
                int(args.max_per_source)
                if args.max_per_source is not None
                else DEFAULT_SOURCE_TARGETS[src]
            )
            if src == "ffhq":
                new_records.extend(
                    _acquire_ffhq(
                        data_root,
                        target,
                        local_dir=args.ffhq_dir,
                        detector=detector,
                        resume=args.resume,
                        existing_by_id=existing_by_id,
                        min_12mp_pixels=args.min_12mp_pixels,
                    )
                )
            elif src == "fairface":
                new_records.extend(
                    _acquire_fairface(
                        data_root,
                        target,
                        local_dir=args.fairface_dir,
                        detector=detector,
                        balanced=args.fairface_balanced,
                        resume=args.resume,
                        existing_by_id=existing_by_id,
                        min_12mp_pixels=args.min_12mp_pixels,
                    )
                )
            elif src == "celebahq":
                new_records.extend(
                    _acquire_celebahq(
                        data_root,
                        target,
                        local_dir=args.celebahq_dir,
                        detector=detector,
                        resume=args.resume,
                        existing_by_id=existing_by_id,
                        min_12mp_pixels=args.min_12mp_pixels,
                    )
                )
            elif src == "raw12mp":
                new_records.extend(
                    _acquire_raw12mp(
                        data_root,
                        target,
                        local_dir=args.raw12mp_dir,
                        detector=detector,
                        resume=args.resume,
                        existing_by_id=existing_by_id,
                        min_12mp_pixels=args.min_12mp_pixels,
                        pexels_api_key=args.pexels_api_key,
                        unsplash_access_key=args.unsplash_access_key,
                    )
                )

    merged_raw = (
        merge_jsonl_by_id(existing_raw_records, new_records, id_key="id")
        if args.resume
        else new_records
    )
    atomic_write_jsonl(raw_manifest_path, merged_raw)
    merged_master = []
    for rec in merged_raw:
        pid = str(rec["id"])
        if args.resume and pid in existing_cluster_by_id:
            rec_copy = dict(rec)
            rec_copy["identity_cluster"] = existing_cluster_by_id[pid]
            merged_master.append(rec_copy)
        else:
            merged_master.append(rec)
    atomic_write_jsonl(manifest_path, merged_master)
    _save_download_state(
        data_root / "cache" / "download_state_portraits.json",
        {"count": len(merged_raw), "sources": sources, "synthetic_smoke": bool(args.synthetic_smoke)},
    )
    summary = verify_portraits_manifest(data_root, min_12mp_pixels=args.min_12mp_pixels)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
