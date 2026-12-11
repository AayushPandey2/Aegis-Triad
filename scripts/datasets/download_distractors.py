#!/usr/bin/env python3
"""Download, filter, 512x512-normalize, and index non-living semantic distractors.

Categories (2,000-5,000 total; default 800/category = 4,000):
- met_busts: Met Museum Open Access marble/bronze/terracotta busts
- wikiart: WikiArt oil paintings (portrait/self-portrait genres excluded)
- inaturalist: iNaturalist CC0 koi, fishes, birds, butterflies, reptiles, cats
- unsplash: Unsplash CC0 / Openverse CC0 / Wikimedia CC0 ceramic vases & mannequins
- dtd: Oxford VGG Describable Textures Dataset (architectural & botanical textures)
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
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets.common import (
    VALID_DISTRACTOR_CATEGORIES,
    RateLimiter,
    atomic_write_json,
    atomic_write_jsonl,
    build_http_session,
    compute_luma_16x16,
    download_file,
    ensure_dir,
    fetch_json,
    load_jsonl,
    merge_jsonl_by_id,
    normalize_distractor_512,
    progress_iter,
    sanitize_to_srgb_image,
    to_relative_posix,
    validate_distractor_record,
)

MET_SEARCH_URL = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"
MET_OBJECT_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{object_id}"
MET_QUERIES: tuple[str, ...] = (
    "marble bust",
    "bronze bust",
    "roman bust",
    "stone sculpture bust",
    "terracotta bust",
)

WIKIART_API_URL = "https://www.wikiart.org/en/App/Api/MostViewedPaintings"
EXCLUDED_PORTRAIT_KEYWORDS: tuple[str, ...] = (
    "portrait",
    "self-portrait",
    "self_portrait",
    "headshot",
    "person",
    "people",
    "human face",
    "man face",
    "woman face",
)

INAT_OBSERVATIONS_URL = "https://api.inaturalist.org/v1/observations"
INAT_TAXON_IDS: tuple[int, ...] = (61313, 47178, 3, 47157, 26036, 41944)

UNSPLASH_API_URL = "https://api.unsplash.com/search/photos"
UNSPLASH_HF_TSV_URL = (
    "https://huggingface.co/datasets/jamescalam/unsplash-25k-photos/resolve/main/photos.tsv000"
)
OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
UNSPLASH_QUERIES: tuple[str, ...] = (
    "ceramic vase",
    "pottery vessel",
    "mannequin",
    "tailor dummy",
    "porcelain sculpture",
)

DTD_URL = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"
DTD_SHA256 = "7031f062edb83a18c816e387632988d97a1b95eaedcf65abc9524dcc693813ad"
DTD_PRIORITY_CLASSES: tuple[str, ...] = (
    "banded",
    "braided",
    "chequered",
    "cobwebbed",
    "cracked",
    "crystalline",
    "fibrous",
    "grid",
    "grooved",
    "honeycombed",
    "interlaced",
    "knitted",
    "lacelike",
    "lined",
    "marbled",
    "meshed",
    "paisley",
    "perforated",
    "pleated",
    "porous",
    "scaly",
    "spiralled",
    "stratified",
    "striped",
    "veined",
    "waffled",
    "woven",
    "zigzagged",
)

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


def _contains_portrait_term(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in EXCLUDED_PORTRAIT_KEYWORDS)


def _save_smoke_distractor_image(
    category: str,
    idx: int,
    dest_path: Path,
) -> Image.Image:
    """Render a deterministic 512x512 polarity-balanced non-living distractor."""
    rng = np.random.default_rng(5000 + 97 * VALID_DISTRACTOR_CATEGORIES.index(category) + 19 * idx)
    h = w = 512
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float64),
        np.linspace(-1.0, 1.0, w, dtype=np.float64),
        indexing="ij",
    )

    # Alternate bright-object-on-dark-bg and dark-object-on-bright-bg so every
    # Fitzpatrick I-VI portrait achieves high 16x16 BT.709 luminance cosine (> 0.60).
    bright_fg = (idx % 2) == 0
    ry = 0.72 + rng.uniform(-0.04, 0.04)
    rx = 0.60 + rng.uniform(-0.04, 0.04)
    waist = 1.0 + (0.14 if category in ("met_busts", "unsplash") else 0.08) * np.sin(
        3.0 * yy + rng.uniform(0.0, 6.28)
    )
    r_obj = np.hypot(yy / ry, xx / (rx * waist))
    obj_mask = np.clip((1.0 - r_obj) * 20.0, 0.0, 1.0)

    angle = rng.uniform(0.0, math.pi)
    u = xx * math.cos(angle) + yy * math.sin(angle)
    v = -xx * math.sin(angle) + yy * math.cos(angle)

    if category == "met_busts":
        pat = 0.5 + 0.5 * np.sin(10.0 * u + 2.5 * np.sin(6.0 * v))
        tint = np.array([0.85, 0.83, 0.80]) if bright_fg else np.array([0.28, 0.24, 0.20])
    elif category == "wikiart":
        pat = 0.5 + 0.5 * np.cos(9.0 * u) * np.sin(7.0 * v)
        tint = np.array([0.80, 0.68, 0.50]) if bright_fg else np.array([0.24, 0.30, 0.38])
    elif category == "inaturalist":
        pat = 0.5 + 0.5 * np.sin(14.0 * np.hypot(0.8 * u, 1.2 * v))
        tint = np.array([0.88, 0.60, 0.32]) if bright_fg else np.array([0.18, 0.32, 0.34])
    elif category == "unsplash":
        pat = 0.5 + 0.5 * np.cos(8.0 * yy + 3.0 * xx)
        tint = np.array([0.78, 0.84, 0.88]) if bright_fg else np.array([0.22, 0.28, 0.36])
    else:  # dtd
        pat = 0.5 + 0.5 * np.sin(16.0 * u) * np.sin(16.0 * v)
        tint = np.array([0.76, 0.78, 0.72]) if bright_fg else np.array([0.26, 0.28, 0.24])

    if bright_fg:
        fg = np.clip(tint[None, None, :] * (0.78 + 0.22 * pat[:, :, None]), 0.0, 1.0)
        bg = np.array([0.18, 0.20, 0.24], dtype=np.float64)
    else:
        fg = np.clip(tint[None, None, :] * (0.65 + 0.35 * pat[:, :, None]), 0.0, 1.0)
        bg = np.array([0.78, 0.76, 0.72], dtype=np.float64)

    img = bg[None, None, :] * (1.0 - obj_mask[:, :, None]) + fg * obj_mask[:, :, None]
    u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    ensure_dir(dest_path.parent)
    out = Image.fromarray(u8, mode="RGB")
    out.save(dest_path, format="PNG", compress_level=1)
    return out


def _write_synthetic_smoke(
    data_root: Path,
    categories: list[str],
    *,
    per_category: int,
    resume: bool,
) -> list[dict[str, Any]]:
    manifest_path = data_root / "manifests" / "distractors_master.jsonl"
    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume and manifest_path.is_file():
        for rec in load_jsonl(manifest_path):
            existing_by_id[str(rec["id"])] = rec

    records: list[dict[str, Any]] = []
    tasks = [(cat, idx) for cat in categories for idx in range(per_category)]
    for cat, idx in progress_iter(tasks, total=len(tasks), desc="Synthesizing smoke distractors"):
        did = f"{cat}_{idx:05d}"
        if resume and did in existing_by_id:
            try:
                validate_distractor_record(existing_by_id[did], data_root=data_root, check_files=True)
                records.append(existing_by_id[did])
                continue
            except Exception:
                pass

        out_path = data_root / "distractors" / "512" / cat / f"{did}.png"
        im_512 = _save_smoke_distractor_image(cat, idx, out_path)
        luma = compute_luma_16x16(im_512)
        rec = {
            "id": did,
            "category": cat,
            "path_512": to_relative_posix(data_root, out_path),
            "luma_16x16": luma,
        }
        validate_distractor_record(rec, data_root=data_root, check_files=True)
        records.append(rec)
    return records


def _save_distractor_from_source(
    *,
    did: str,
    category: str,
    src: Path | Image.Image,
    data_root: Path,
    min_side: int = 256,
) -> dict[str, Any]:
    clean = sanitize_to_srgb_image(src, min_side=min_side)
    im_512 = normalize_distractor_512(clean)
    out_path = data_root / "distractors" / "512" / category / f"{did}.png"
    ensure_dir(out_path.parent)
    im_512.save(out_path, format="PNG")
    luma = compute_luma_16x16(im_512)
    rec = {
        "id": did,
        "category": category,
        "path_512": to_relative_posix(data_root, out_path),
        "luma_16x16": luma,
    }
    validate_distractor_record(rec, data_root=data_root, check_files=True)
    return rec


def _acquire_met_busts(
    data_root: Path,
    target: int,
    *,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    raw_dir = ensure_dir(data_root / "distractors" / "raw" / "met_busts")
    session = build_http_session()
    limiter = RateLimiter(0.04)

    object_ids: list[int] = []
    seen_oids: set[int] = set()
    for query in MET_QUERIES:
        offset = 0
        while len(object_ids) < target * 3:
            data = fetch_json(
                MET_SEARCH_URL,
                session=session,
                params={"q": query, "hasImages": "true", "offset": offset, "limit": 200},
                rate_limiter=limiter,
            )
            batch = data.get("objectIDs") or []
            if not batch:
                break
            for oid in batch:
                ioid = int(oid)
                if ioid not in seen_oids:
                    seen_oids.add(ioid)
                    object_ids.append(ioid)
            if len(batch) < 200:
                break
            offset += 200

    records: list[dict[str, Any]] = []
    for idx, oid in enumerate(progress_iter(object_ids, desc="Met busts")):
        if len(records) >= target:
            break
        did = f"met_busts_{len(records):05d}"
        if resume and did in existing_by_id:
            try:
                validate_distractor_record(existing_by_id[did], data_root=data_root, check_files=True)
                records.append(existing_by_id[did])
                continue
            except Exception:
                pass
        try:
            obj = fetch_json(
                MET_OBJECT_URL.format(object_id=oid),
                session=session,
                rate_limiter=limiter,
            )
            if not obj.get("isPublicDomain"):
                continue
            img_url = str(obj.get("primaryImage") or "").strip()
            if not img_url:
                continue
            raw_path = raw_dir / f"met_{oid}.jpg"
            download_file(img_url, raw_path, session=session, resume=resume, rate_limiter=limiter)
            rec = _save_distractor_from_source(
                did=did, category="met_busts", src=raw_path, data_root=data_root
            )
            records.append(rec)
        except Exception:
            continue
    return records


def _acquire_wikiart(
    data_root: Path,
    target: int,
    *,
    local_dir: Path | None,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    raw_dir = ensure_dir(data_root / "distractors" / "raw" / "wikiart")
    records: list[dict[str, Any]] = []

    def _next_id() -> str:
        return f"wikiart_{len(records):05d}"

    def _try_resume(did: str) -> dict[str, Any] | None:
        if resume and did in existing_by_id:
            try:
                validate_distractor_record(existing_by_id[did], data_root=data_root, check_files=True)
                return existing_by_id[did]
            except Exception:
                return None
        return None

    if local_dir is not None:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"--wikiart-dir does not exist: {local_dir}")
        for p in progress_iter(sorted(local_dir.rglob("*")), desc="WikiArt (local)"):
            if len(records) >= target:
                break
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            if _contains_portrait_term(str(p)):
                continue
            did = _next_id()
            cached = _try_resume(did)
            if cached is not None:
                records.append(cached)
                continue
            try:
                records.append(
                    _save_distractor_from_source(
                        did=did, category="wikiart", src=p, data_root=data_root
                    )
                )
            except Exception:
                continue
        return records

    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("huggan/wikiart", split="train", streaming=True)
        genre_names = None
        if hasattr(ds, "features") and "genre" in ds.features and hasattr(ds.features["genre"], "names"):
            genre_names = ds.features["genre"].names
        for row in progress_iter(ds, total=target, desc="WikiArt (HF)"):
            if len(records) >= target:
                break
            g_val = row.get("genre")
            if genre_names is not None and isinstance(g_val, int) and 0 <= g_val < len(genre_names):
                g_str = str(genre_names[g_val])
            else:
                g_str = str(g_val or "")
            if _contains_portrait_term(g_str) or _contains_portrait_term(str(row.get("title", ""))):
                continue
            did = _next_id()
            cached = _try_resume(did)
            if cached is not None:
                records.append(cached)
                continue
            im = row.get("image")
            if not isinstance(im, Image.Image):
                continue
            try:
                raw_path = raw_dir / f"{did}.jpg"
                im.convert("RGB").save(raw_path, format="JPEG", quality=95)
                records.append(
                    _save_distractor_from_source(
                        did=did, category="wikiart", src=raw_path, data_root=data_root
                    )
                )
            except Exception:
                continue
        return records
    except ImportError:
        pass

    # Public WikiArt JSON fallback
    session = build_http_session()
    limiter = RateLimiter(0.5)
    for page in range(1, 30):
        if len(records) >= target:
            break
        data = fetch_json(
            WIKIART_API_URL,
            session=session,
            params={"json": 2, "page": page},
            rate_limiter=limiter,
        )
        items = data.get("Paintings", []) if isinstance(data, dict) else []
        if not items:
            break
        for item in items:
            if len(records) >= target:
                break
            title = str(item.get("title", ""))
            if _contains_portrait_term(title):
                continue
            img_url = str(item.get("image", ""))
            if not img_url:
                continue
            did = _next_id()
            cached = _try_resume(did)
            if cached is not None:
                records.append(cached)
                continue
            try:
                raw_path = raw_dir / f"{did}.jpg"
                download_file(img_url, raw_path, session=session, resume=resume, rate_limiter=limiter)
                records.append(
                    _save_distractor_from_source(
                        did=did, category="wikiart", src=raw_path, data_root=data_root
                    )
                )
            except Exception:
                continue
    return records


def _acquire_inaturalist(
    data_root: Path,
    target: int,
    *,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    raw_dir = ensure_dir(data_root / "distractors" / "raw" / "inaturalist")
    session = build_http_session()
    limiter = RateLimiter(1.05)  # < 60 req/min
    records: list[dict[str, Any]] = []
    per_taxon = math.ceil(target / len(INAT_TAXON_IDS))

    for taxon_id in INAT_TAXON_IDS:
        if len(records) >= target:
            break
        taxon_count = 0
        id_above = 0
        while taxon_count < per_taxon and len(records) < target:
            data = fetch_json(
                INAT_OBSERVATIONS_URL,
                session=session,
                params={
                    "taxon_id": taxon_id,
                    "photo_license": "cc0",
                    "quality_grade": "research",
                    "photos": "true",
                    "per_page": 100,
                    "order_by": "id",
                    "order": "asc",
                    "id_above": id_above,
                },
                rate_limiter=limiter,
            )
            results = data.get("results", [])
            if not results:
                break
            for obs in results:
                id_above = max(id_above, int(obs.get("id", 0)))
                if taxon_count >= per_taxon or len(records) >= target:
                    break
                for ph in obs.get("photos", []):
                    if str(ph.get("license_code", "")).lower() != "cc0":
                        continue
                    url = str(ph.get("url", "")).replace("square.", "large.")
                    if not url:
                        continue
                    did = f"inaturalist_{len(records):05d}"
                    if resume and did in existing_by_id:
                        try:
                            validate_distractor_record(
                                existing_by_id[did], data_root=data_root, check_files=True
                            )
                            records.append(existing_by_id[did])
                            taxon_count += 1
                            break
                        except Exception:
                            pass
                    try:
                        raw_path = raw_dir / f"inat_{obs['id']}_{ph.get('id', 0)}.jpg"
                        download_file(
                            url, raw_path, session=session, resume=resume, rate_limiter=None
                        )
                        rec = _save_distractor_from_source(
                            did=did, category="inaturalist", src=raw_path, data_root=data_root
                        )
                        records.append(rec)
                        taxon_count += 1
                        break
                    except Exception:
                        continue
    return records


def _acquire_unsplash(
    data_root: Path,
    target: int,
    *,
    unsplash_access_key: str | None,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    raw_dir = ensure_dir(data_root / "distractors" / "raw" / "unsplash")
    session = build_http_session()
    records: list[dict[str, Any]] = []

    def _accept_url(url: str, label: str, limiter: RateLimiter | None) -> bool:
        did = f"unsplash_{len(records):05d}"
        if resume and did in existing_by_id:
            try:
                validate_distractor_record(existing_by_id[did], data_root=data_root, check_files=True)
                records.append(existing_by_id[did])
                return True
            except Exception:
                pass
        try:
            raw_path = raw_dir / f"{label}.jpg"
            download_file(url, raw_path, session=session, resume=resume, rate_limiter=limiter)
            rec = _save_distractor_from_source(
                did=did, category="unsplash", src=raw_path, data_root=data_root
            )
            records.append(rec)
            return True
        except Exception:
            return False

    # 1. Official Unsplash API if access key provided
    if unsplash_access_key:
        limiter = RateLimiter(0.25)
        hdrs = {"Authorization": f"Client-ID {unsplash_access_key}"}
        for q in UNSPLASH_QUERIES:
            for page in range(1, 15):
                if len(records) >= target:
                    return records
                data = fetch_json(
                    UNSPLASH_API_URL,
                    session=session,
                    params={"query": q, "per_page": 30, "page": page},
                    headers=hdrs,
                    rate_limiter=limiter,
                )
                items = data.get("results", [])
                if not items:
                    break
                for ph in items:
                    if len(records) >= target:
                        return records
                    desc = str(ph.get("alt_description") or "")
                    if _contains_portrait_term(desc):
                        continue
                    url = str(ph.get("urls", {}).get("regular", ""))
                    if url:
                        _accept_url(url, f"uns_{ph['id']}", limiter)

    # 2. Zero-key HF jamescalam/unsplash-25k-photos TSV
    if len(records) < target:
        tsv_path = data_root / "cache" / "unsplash_photos.tsv000"
        try:
            download_file(UNSPLASH_HF_TSV_URL, tsv_path, session=session, resume=resume)
            keep_kws = ("vase", "ceramic", "pottery", "mannequin", "sculpture", "porcelain", "statue")
            with open(tsv_path, "r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                for row in reader:
                    if len(records) >= target:
                        break
                    desc = f"{row.get('photo_description', '')} {row.get('ai_description', '')}".lower()
                    if _contains_portrait_term(desc):
                        continue
                    if not any(kw in desc for kw in keep_kws):
                        continue
                    url = str(row.get("photo_image_url", "")).strip()
                    if url:
                        _accept_url(url, f"uhf_{row.get('photo_id', len(records))}", None)
        except Exception:
            pass

    # 3. Zero-key Openverse CC0 fallback
    if len(records) < target:
        ov_limiter = RateLimiter(3.1)
        for q in UNSPLASH_QUERIES:
            for page in range(1, 10):
                if len(records) >= target:
                    return records
                try:
                    data = fetch_json(
                        OPENVERSE_API_URL,
                        session=session,
                        params={"q": q, "license": "cc0", "page_size": 20, "page": page},
                        rate_limiter=ov_limiter,
                    )
                    results = data.get("results", [])
                    if not results:
                        break
                    for item in results:
                        if len(records) >= target:
                            return records
                        if _contains_portrait_term(str(item.get("title", ""))):
                            continue
                        url = str(item.get("url", ""))
                        if url:
                            _accept_url(url, f"ov_{item.get('id', len(records))}", None)
                except Exception:
                    break

    # 4. Zero-key Wikimedia Commons CC0 fallback (ceramic vases & mannequins)
    if len(records) < target:
        wm_limiter = RateLimiter(0.25)
        for cat_title in ("Category:Ceramic_vases", "Category:Mannequins"):
            if len(records) >= target:
                break
            try:
                data = fetch_json(
                    COMMONS_API_URL,
                    session=session,
                    params={
                        "action": "query",
                        "format": "json",
                        "generator": "categorymembers",
                        "gcmtitle": cat_title,
                        "gcmtype": "file",
                        "gcmlimit": 50,
                        "prop": "imageinfo",
                        "iiprop": "url|extmetadata",
                    },
                    rate_limiter=wm_limiter,
                )
                for page in data.get("query", {}).get("pages", {}).values():
                    if len(records) >= target:
                        break
                    infos = page.get("imageinfo", [])
                    if not infos:
                        continue
                    lic = str(
                        infos[0].get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
                    ).lower()
                    if "cc0" not in lic and "public domain" not in lic:
                        continue
                    url = str(infos[0].get("url", ""))
                    if url:
                        _accept_url(url, f"wm_{page.get('pageid', len(records))}", wm_limiter)
            except Exception:
                continue

    return records


def _acquire_dtd(
    data_root: Path,
    target: int,
    *,
    local_dir: Path | None,
    resume: bool,
    existing_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if local_dir is not None:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"--dtd-dir does not exist: {local_dir}")
        dtd_images_dir = local_dir / "images" if (local_dir / "images").is_dir() else local_dir
    else:
        tar_path = data_root / "cache" / "dtd-r1.0.1.tar.gz"
        extract_root = ensure_dir(data_root / "distractors" / "raw" / "dtd")
        dtd_images_dir = extract_root / "dtd" / "images"
        if not (resume and dtd_images_dir.is_dir()):
            download_file(
                DTD_URL,
                tar_path,
                expected_sha256=DTD_SHA256,
                resume=resume,
            )
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(extract_root, filter="data")

    # Prioritize architectural & botanical texture categories
    all_subdirs = sorted([p for p in dtd_images_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    priority_set = set(DTD_PRIORITY_CLASSES)
    ordered_dirs = [d for d in all_subdirs if d.name in priority_set] + [
        d for d in all_subdirs if d.name not in priority_set
    ]
    image_paths: list[Path] = []
    for d in ordered_dirs:
        image_paths.extend(
            p for p in sorted(d.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    if not image_paths:
        raise FileNotFoundError(f"No DTD texture images found under {dtd_images_dir}")

    records: list[dict[str, Any]] = []
    for idx in progress_iter(range(min(target, len(image_paths))), desc="DTD textures"):
        did = f"dtd_{idx:05d}"
        if resume and did in existing_by_id:
            try:
                validate_distractor_record(existing_by_id[did], data_root=data_root, check_files=True)
                records.append(existing_by_id[did])
                continue
            except Exception:
                pass
        rec = _save_distractor_from_source(
            did=did, category="dtd", src=image_paths[idx], data_root=data_root, min_side=128
        )
        records.append(rec)
    return records


def verify_distractors_manifest(data_root: Path) -> dict[str, Any]:
    """Validate manifests/distractors_master.jsonl and every 512x512 RGB file."""
    manifest_path = data_root / "manifests" / "distractors_master.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing distractors manifest: {manifest_path}")

    rows = load_jsonl(manifest_path)
    seen_ids: set[str] = set()
    by_cat: Counter[str] = Counter()
    for raw in rows:
        rec = validate_distractor_record(raw, data_root=data_root, check_files=True)
        if rec.id in seen_ids:
            raise ValueError(f"Duplicate distractor id in manifest: {rec.id}")
        seen_ids.add(rec.id)
        by_cat[rec.category] += 1

    return {
        "total_distractors": len(rows),
        "by_category": dict(sorted(by_cat.items())),
    }


def _resolve_categories(raw_cats: list[str]) -> list[str]:
    if "all" in raw_cats:
        return list(VALID_DISTRACTOR_CATEGORIES)
    resolved: list[str] = []
    for c in raw_cats:
        if c not in resolved:
            resolved.append(c)
    return resolved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, normalize (512x512), and index Cloak non-living distractors."
    )
    parser.add_argument(
        "--target-per-category",
        type=int,
        default=800,
        help="Target count per distractor category (default: 800 -> 4,000 total).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=(*VALID_DISTRACTOR_CATEGORIES, "all"),
        default=["all"],
    )
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Generate deterministic synthetic 512x512 distractors using NumPy + Pillow.",
    )
    parser.add_argument(
        "--smoke-per-category",
        type=int,
        default=6,
        help="Count per category in --synthetic-smoke (default: 6 -> 30 total).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--unsplash-access-key", type=str, default=os.environ.get("UNSPLASH_ACCESS_KEY")
    )
    parser.add_argument("--dtd-dir", type=Path, default=None)
    parser.add_argument("--wikiart-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = args.data_root.resolve()
    ensure_dir(data_root / "manifests")
    ensure_dir(data_root / "cache")

    if args.verify_only:
        summary = verify_distractors_manifest(data_root)
        print(json.dumps(summary, indent=2))
        return 0

    categories = _resolve_categories(args.categories)
    manifest_path = data_root / "manifests" / "distractors_master.jsonl"
    existing_records = load_jsonl(manifest_path) if (args.resume and manifest_path.is_file()) else []
    existing_by_id = {str(r["id"]): r for r in existing_records}

    if args.synthetic_smoke:
        new_records = _write_synthetic_smoke(
            data_root,
            categories,
            per_category=max(1, int(args.smoke_per_category)),
            resume=args.resume,
        )
    else:
        target = max(1, int(args.target_per_category))
        new_records = []
        for cat in categories:
            if cat == "met_busts":
                new_records.extend(
                    _acquire_met_busts(
                        data_root, target, resume=args.resume, existing_by_id=existing_by_id
                    )
                )
            elif cat == "wikiart":
                new_records.extend(
                    _acquire_wikiart(
                        data_root,
                        target,
                        local_dir=args.wikiart_dir,
                        resume=args.resume,
                        existing_by_id=existing_by_id,
                    )
                )
            elif cat == "inaturalist":
                new_records.extend(
                    _acquire_inaturalist(
                        data_root, target, resume=args.resume, existing_by_id=existing_by_id
                    )
                )
            elif cat == "unsplash":
                new_records.extend(
                    _acquire_unsplash(
                        data_root,
                        target,
                        unsplash_access_key=args.unsplash_access_key,
                        resume=args.resume,
                        existing_by_id=existing_by_id,
                    )
                )
            elif cat == "dtd":
                new_records.extend(
                    _acquire_dtd(
                        data_root,
                        target,
                        local_dir=args.dtd_dir,
                        resume=args.resume,
                        existing_by_id=existing_by_id,
                    )
                )

    merged = (
        merge_jsonl_by_id(existing_records, new_records, id_key="id")
        if args.resume
        else new_records
    )
    atomic_write_jsonl(manifest_path, merged)
    atomic_write_json(
        data_root / "cache" / "download_state_distractors.json",
        {"count": len(merged), "categories": categories, "synthetic_smoke": bool(args.synthetic_smoke)},
    )
    summary = verify_distractors_manifest(data_root)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
