#!/usr/bin/env python3
"""Face alignment, ArcFace/FaceNet clustering (cos > 0.45), and identity-disjoint splitting."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloak.crypto_keying import hkdf_sha256
from cloak.pipeline import elliptical_signed_distance
from scripts.datasets.common import (
    CANONICAL_5PT_512,
    MIN_12MP_ALLOWABLE_PIXELS,
    align_portrait_512,
    atomic_write_json,
    atomic_write_jsonl,
    ensure_dir,
    estimate_fitzpatrick_ita,
    load_json,
    load_jsonl,
    progress_iter,
    resolve_data_path,
    sanitize_to_srgb_image,
    to_relative_posix,
    validate_portrait_record,
    validate_splits,
)

# Standard 112x112 ArcFace 5-point reference landmarks
ARCFACE_REF_5PT_112: NDArray[np.float64] = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _l2_normalize_rows(mat: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 1e-8):
        raise ValueError("Encountered zero-norm or non-finite face embedding.")
    tol = 1e-14 if mat.dtype == np.float64 else 1e-6
    need_norm = np.abs(norms - 1.0) > tol
    return np.where(need_norm, mat / norms, mat).astype(mat.dtype, copy=False)


def _refine_component_agglomerative(
    sub_emb: NDArray[np.floating[Any]],
    cos_threshold: float,
    linkage_mode: str,
) -> list[list[int]]:
    """Refine a single connected component using average or complete linkage."""
    m = sub_emb.shape[0]
    if m <= 1:
        return [[0]] if m == 1 else []
    sim = np.clip(sub_emb @ sub_emb.T, -1.0, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    cutoff = 1.0 - cos_threshold

    try:
        from scipy.cluster.hierarchy import fcluster, linkage  # type: ignore
        from scipy.spatial.distance import squareform  # type: ignore

        condensed = squareform(dist, checks=False)
        method = "average" if linkage_mode == "agglomerative_average" else "complete"
        z = linkage(condensed, method=method)
        labels = fcluster(z, t=cutoff, criterion="distance")
        groups: dict[int, list[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            groups[int(lbl)].append(idx)
        return list(groups.values())
    except ImportError:
        # Pure-NumPy fallback for agglomerative clustering inside component
        clusters: list[list[int]] = [[i] for i in range(m)]
        while len(clusters) > 1:
            best_pair: tuple[int, int] | None = None
            best_sim = -2.0
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    block = sim[np.ix_(clusters[i], clusters[j])]
                    val = (
                        float(np.mean(block))
                        if linkage_mode == "agglomerative_average"
                        else float(np.min(block))
                    )
                    if val > best_sim:
                        best_sim = val
                        best_pair = (i, j)
            if best_pair is None or best_sim <= cos_threshold:
                break
            ci, cj = best_pair
            clusters[ci].extend(clusters[cj])
            clusters.pop(cj)
        return clusters


def cluster_embeddings(
    embeddings: NDArray[np.floating[Any]],
    portrait_ids: Sequence[str],
    *,
    cos_threshold: float = 0.45,
    method: str = "connected_components",
    block_size: int = 2048,
) -> tuple[list[int], dict[int, list[str]]]:
    """Cluster unit embeddings by strict cosine > cos_threshold using blocked GEMM + Union-Find."""
    if len(portrait_ids) == 0:
        return [], {}
    arr_in = np.asarray(embeddings)
    work_dtype = np.float64 if arr_in.dtype == np.float64 else np.float32
    emb = np.asarray(arr_in, dtype=work_dtype)
    if emb.ndim != 2 or emb.shape[0] != len(portrait_ids):
        raise ValueError(
            f"Embeddings shape {emb.shape} does not match {len(portrait_ids)} portrait_ids."
        )
    emb = _l2_normalize_rows(emb)
    n = emb.shape[0]
    uf = _UnionFind(n)

    b = max(64, int(block_size))
    for i0 in range(0, n, b):
        i1 = min(n, i0 + b)
        ei = emb[i0:i1]
        for j0 in range(i0, n, b):
            j1 = min(n, j0 + b)
            sim = ei @ emb[j0:j1].T
            rows, cols = np.where(sim > cos_threshold)
            if i0 == j0:
                mask = cols > rows
                rows = rows[mask]
                cols = cols[mask]
            for r, c in zip(rows.tolist(), cols.tolist()):
                uf.union(i0 + r, j0 + c)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_map[uf.find(idx)].append(idx)

    raw_clusters: list[list[int]] = []
    if method == "connected_components":
        raw_clusters = list(comp_map.values())
    elif method in ("agglomerative_average", "agglomerative_complete"):
        for indices in comp_map.values():
            if len(indices) == 1:
                raw_clusters.append(indices)
            else:
                sub_groups = _refine_component_agglomerative(
                    emb[indices], cos_threshold, method
                )
                if len(sub_groups) > 1:
                    print(
                        f"WARNING: {method} split a connected component of size {len(indices)} "
                        f"into {len(sub_groups)} clusters; pairs > {cos_threshold} may span clusters.",
                        file=sys.stderr,
                    )
                for grp in sub_groups:
                    raw_clusters.append([indices[g] for g in grp])
    else:
        raise ValueError(f"Unsupported cluster method: {method!r}")

    # Deterministic cluster numbering: sort members lexicographically, sort clusters by min member ID
    sorted_groups: list[list[tuple[str, int]]] = []
    for idxs in raw_clusters:
        members = sorted([(str(portrait_ids[k]), k) for k in idxs], key=lambda item: item[0])
        sorted_groups.append(members)
    sorted_groups.sort(key=lambda grp: grp[0][0])

    cluster_of_idx = [-1] * n
    clusters_by_id: dict[int, list[str]] = {}
    for cid, grp in enumerate(sorted_groups):
        pids: list[str] = []
        for pid, orig_idx in grp:
            cluster_of_idx[orig_idx] = cid
            pids.append(pid)
        clusters_by_id[cid] = pids

    return cluster_of_idx, clusters_by_id


def _load_real_detector(detector_name: str, device: str, models_dir: Path) -> tuple[Any, Any]:
    """Load real MTCNN and/or SegFormer/InsightFace detectors. Never falls back to synthetic."""
    mtcnn = None
    segformer = None
    insight_app = None

    if detector_name in ("auto", "mtcnn", "segformer"):
        try:
            import torch
            from facenet_pytorch import MTCNN  # type: ignore

            dev = (
                "cuda"
                if (device == "auto" and torch.cuda.is_available())
                else ("cpu" if device == "auto" else device)
            )
            mtcnn = MTCNN(keep_all=True, post_process=False, device=dev)
        except ImportError as exc:
            if detector_name == "mtcnn":
                raise RuntimeError(
                    "MTCNN detector requested but `facenet-pytorch` / `torch` is not installed. "
                    "Install requirements-train.txt or pass --synthetic-smoke for smoke testing."
                ) from exc

    if detector_name in ("auto", "segformer"):
        try:
            import torch
            from transformers import (  # type: ignore
                SegformerForSemanticSegmentation,
                SegformerImageProcessor,
            )

            local_seg = models_dir / "segformer"
            model_ref = str(local_seg) if local_seg.is_dir() else "jonathandinu/face-parsing"
            proc = SegformerImageProcessor.from_pretrained(model_ref)
            model = SegformerForSemanticSegmentation.from_pretrained(model_ref)
            dev = (
                "cuda"
                if (device == "auto" and torch.cuda.is_available())
                else ("cpu" if device == "auto" else device)
            )
            model.to(dev).eval()
            segformer = (proc, model, dev)
        except Exception as exc:
            if detector_name == "segformer":
                raise RuntimeError(
                    "SegFormer detector requested but `transformers`/`torch` or checkpoint failed to load. "
                    "Run scripts/download_models.py or pass --synthetic-smoke for smoke testing."
                ) from exc

    if detector_name in ("auto", "segformer") and mtcnn is None:
        try:
            from insightface.app import FaceAnalysis  # type: ignore

            app = FaceAnalysis(name="buffalo_l", root=str(models_dir))
            app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))
            insight_app = app
        except Exception as exc:
            if detector_name == "auto" and segformer is None:
                raise RuntimeError(
                    "No real face detector (MTCNN, SegFormer, or InsightFace) is available in this Python environment. "
                    "Install ML dependencies on the GPU machine or explicitly pass --synthetic-smoke."
                ) from exc

    return (mtcnn or insight_app), segformer


def _segformer_predict_labels(
    im_rgb: Image.Image,
    real_seg: tuple[Any, Any, str],
) -> NDArray[np.int64]:
    """Run SegFormer semantic face-parsing model and return (H, W) integer label map."""
    import torch

    proc, seg_model, seg_dev = real_seg
    inputs = proc(images=im_rgb, return_tensors="pt")
    if hasattr(inputs, "to"):
        inputs = inputs.to(seg_dev)
    elif isinstance(inputs, dict):
        inputs = {
            k: (v.to(seg_dev) if hasattr(v, "to") else v) for k, v in inputs.items()
        }
    w, h = im_rgb.size
    with torch.no_grad():
        logits = seg_model(**inputs).logits
        up = torch.nn.functional.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False
        )
        pred = up.argmax(dim=1)[0].cpu().numpy()
    return np.asarray(pred, dtype=np.int64)


def _detect_bbox_landmarks_from_segformer(
    proxy: Image.Image,
    real_seg: tuple[Any, Any, str],
    inv_scale: float,
) -> tuple[list[float] | None, list[list[float]] | None]:
    """Derive face bbox and 5-point anatomical landmarks from SegFormer facial-part classes."""
    pred = _segformer_predict_labels(proxy, real_seg)
    _, seg_model, _ = real_seg
    id2label_raw = getattr(getattr(seg_model, "config", None), "id2label", None)

    # Resolve semantic class IDs from id2label if meaningful names are present,
    # otherwise fall back to standard CelebAMask-HQ (jonathandinu/face-parsing) indices.
    id2name: dict[int, str] = {}
    if isinstance(id2label_raw, dict):
        for k, v in id2label_raw.items():
            try:
                id2name[int(k)] = str(v).strip().lower()
            except (TypeError, ValueError):
                continue

    has_semantic_names = any(
        any(tok in name for tok in ("skin", "nose", "eye", "mouth", "lip", "brow"))
        for name in id2name.values()
    )

    if has_semantic_names:
        face_ids = {
            cid
            for cid, name in id2name.items()
            if any(
                tok in name
                for tok in ("skin", "nose", "eye", "brow", "mouth", "lip", "u_lip", "l_lip")
            )
            and "eyeglass" not in name
        }
        # Include eye_g / eyeglasses in face region for bbox if present
        face_bbox_ids = face_ids | {
            cid for cid, name in id2name.items() if "eye_g" in name or "glass" in name
        }
        l_eye_ids = {cid for cid, name in id2name.items() if name in ("l_eye", "left_eye")}
        r_eye_ids = {cid for cid, name in id2name.items() if name in ("r_eye", "right_eye")}
        eye_ids = l_eye_ids | r_eye_ids | {
            cid for cid, name in id2name.items() if "eye" in name and "brow" not in name and "glass" not in name and "eye_g" not in name
        }
        brow_ids = {cid for cid, name in id2name.items() if "brow" in name}
        nose_ids = {cid for cid, name in id2name.items() if "nose" in name}
        mouth_ids = {
            cid for cid, name in id2name.items() if any(t in name for t in ("mouth", "lip"))
        }
    else:
        # CelebAMask-HQ 19-class schema: 1=skin, 2=nose, 3=eye_g, 4=l_eye, 5=r_eye,
        # 6=l_brow, 7=r_brow, 10=mouth, 11=u_lip, 12=l_lip
        face_bbox_ids = {1, 2, 3, 4, 5, 6, 7, 10, 11, 12}
        l_eye_ids = {4}
        r_eye_ids = {5}
        eye_ids = {4, 5}
        brow_ids = {6, 7}
        nose_ids = {2}
        mouth_ids = {10, 11, 12}

    face_mask = np.isin(pred, list(face_bbox_ids))
    if int(np.sum(face_mask)) < 64:
        # Fallback if a minimal segmentation checkpoint outputs generic foreground (>0)
        fg_mask = pred > 0
        if int(np.sum(fg_mask)) < 64:
            return None, None
        face_mask = fg_mask

    ys, xs = np.where(face_mask)
    x1 = float(np.min(xs))
    x2 = float(np.max(xs) + 1)
    y1 = float(np.min(ys))
    y2 = float(np.max(ys) + 1)
    bw = x2 - x1
    bh = y2 - y1
    if bw < 16.0 or bh < 16.0:
        return None, None

    # 1. Eyes (left_eye has smaller x in image coordinates than right_eye)
    le_pt: list[float] | None = None
    re_pt: list[float] | None = None
    m_le = face_mask & np.isin(pred, list(l_eye_ids)) if l_eye_ids else np.zeros_like(face_mask)
    m_re = face_mask & np.isin(pred, list(r_eye_ids)) if r_eye_ids else np.zeros_like(face_mask)
    if int(np.sum(m_le)) >= 2 and int(np.sum(m_re)) >= 2:
        ley, lex = np.where(m_le)
        rey, rex = np.where(m_re)
        p_a = [float(np.mean(lex)), float(np.mean(ley))]
        p_b = [float(np.mean(rex)), float(np.mean(rey))]
        if p_a[0] <= p_b[0]:
            le_pt, re_pt = p_a, p_b
        else:
            le_pt, re_pt = p_b, p_a
    else:
        m_eyes = face_mask & np.isin(pred, list(eye_ids)) if eye_ids else np.zeros_like(face_mask)
        if int(np.sum(m_eyes)) >= 4:
            ey, ex = np.where(m_eyes)
            x_mid = 0.5 * (x1 + x2)
            left_sel = ex < x_mid
            right_sel = ex >= x_mid
            if int(np.sum(left_sel)) >= 2 and int(np.sum(right_sel)) >= 2:
                le_pt = [float(np.mean(ex[left_sel])), float(np.mean(ey[left_sel]))]
                re_pt = [float(np.mean(ex[right_sel])), float(np.mean(ey[right_sel]))]
        if le_pt is None or re_pt is None:
            m_brows = face_mask & np.isin(pred, list(brow_ids)) if brow_ids else np.zeros_like(face_mask)
            if int(np.sum(m_brows)) >= 4:
                by, bx = np.where(m_brows)
                x_mid = 0.5 * (x1 + x2)
                left_sel = bx < x_mid
                right_sel = bx >= x_mid
                if int(np.sum(left_sel)) >= 2 and int(np.sum(right_sel)) >= 2:
                    le_pt = [float(np.mean(bx[left_sel])), float(np.mean(by[left_sel]) + 0.06 * bh)]
                    re_pt = [float(np.mean(bx[right_sel])), float(np.mean(by[right_sel]) + 0.06 * bh)]

    if le_pt is None or re_pt is None:
        le_pt = [x1 + 0.31 * bw, y1 + 0.36 * bh]
        re_pt = [x1 + 0.69 * bw, y1 + 0.36 * bh]

    # 2. Nose
    m_nose = face_mask & np.isin(pred, list(nose_ids)) if nose_ids else np.zeros_like(face_mask)
    if int(np.sum(m_nose)) >= 2:
        ny, nx = np.where(m_nose)
        nose_pt = [float(np.mean(nx)), float(np.mean(ny))]
    else:
        nose_pt = [x1 + 0.50 * bw, y1 + 0.54 * bh]

    # 3. Mouth corners
    m_mouth = face_mask & np.isin(pred, list(mouth_ids)) if mouth_ids else np.zeros_like(face_mask)
    if int(np.sum(m_mouth)) >= 4:
        my, mx = np.where(m_mouth)
        mx_min = float(np.percentile(mx, 10.0))
        mx_max = float(np.percentile(mx, 90.0))
        my_mean = float(np.mean(my))
        if (mx_max - mx_min) >= 4.0:
            lm_pt = [mx_min, my_mean]
            rm_pt = [mx_max, my_mean]
        else:
            cx_m = float(np.mean(mx))
            lm_pt = [cx_m - 0.12 * bw, my_mean]
            rm_pt = [cx_m + 0.12 * bw, my_mean]
    else:
        lm_pt = [x1 + 0.37 * bw, y1 + 0.72 * bh]
        rm_pt = [x1 + 0.63 * bw, y1 + 0.72 * bh]

    bbox_orig = [x1 * inv_scale, y1 * inv_scale, x2 * inv_scale, y2 * inv_scale]
    lms_orig = [
        [le_pt[0] * inv_scale, le_pt[1] * inv_scale],
        [re_pt[0] * inv_scale, re_pt[1] * inv_scale],
        [nose_pt[0] * inv_scale, nose_pt[1] * inv_scale],
        [lm_pt[0] * inv_scale, lm_pt[1] * inv_scale],
        [rm_pt[0] * inv_scale, rm_pt[1] * inv_scale],
    ]
    return bbox_orig, lms_orig


def _extract_valid_row_bbox_landmarks(
    row: dict[str, Any],
    orig_w: int,
    orig_h: int,
) -> tuple[list[float] | None, list[list[float]] | None]:
    """Validate and return pre-populated bbox/landmarks from raw manifest if usable."""
    raw_bbox = row.get("bbox")
    raw_lms = row.get("landmarks")
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return None, None
    if not isinstance(raw_lms, list) or len(raw_lms) < 5:
        return None, None
    try:
        bx = [float(v) for v in raw_bbox]
        lms = [[float(p[0]), float(p[1])] for p in raw_lms[:5]]
    except (TypeError, ValueError, IndexError):
        return None, None
    if not all(np.isfinite(bx)) or not all(np.isfinite(v) for pt in lms for v in pt):
        return None, None
    if bx[2] <= bx[0] or bx[3] <= bx[1] or (bx[2] - bx[0]) < 8.0 or (bx[3] - bx[1]) < 8.0:
        return None, None
    if bx[2] <= 0.0 or bx[3] <= 0.0 or bx[0] >= float(orig_w) or bx[1] >= float(orig_h):
        return None, None
    return bx, lms


def _load_real_embedding_backend(
    backend_name: str,
    device: str,
    models_dir: Path,
) -> tuple[str, Any]:
    """Load real ArcFace or FaceNet embedding backend. Never falls back to synthetic."""
    if backend_name == "arcface":
        try:
            import insightface  # type: ignore
            from insightface.app import FaceAnalysis  # type: ignore

            app = FaceAnalysis(name="buffalo_l", root=str(models_dir))
            app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))
            return "insightface", app
        except ImportError:
            pass

        try:
            import onnxruntime as ort  # type: ignore

            onnx_candidates = list(models_dir.rglob("*arcface*.onnx")) + list(
                models_dir.rglob("*w600k*.onnx")
            ) + list((Path.home() / ".insightface").rglob("*w600k*.onnx"))
            if not onnx_candidates:
                raise RuntimeError(
                    "ArcFace backend requested: `onnxruntime` is installed, but no ArcFace ONNX model "
                    f"was found under {models_dir} or ~/.insightface. Run scripts/download_models.py."
                )
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device != "cpu"
                else ["CPUExecutionProvider"]
            )
            sess = ort.InferenceSession(str(onnx_candidates[0]), providers=providers)
            return "onnx_arcface", sess
        except ImportError as exc:
            raise RuntimeError(
                "ArcFace embedding backend requires `insightface` or `onnxruntime` plus pretrained ArcFace weights. "
                "Install them (see docs/TRAINING_RUNBOOK_4080TI.md) or pass --synthetic-smoke explicitly."
            ) from exc

    if backend_name == "facenet":
        try:
            import torch
            from facenet_pytorch import InceptionResnetV1  # type: ignore

            dev = (
                "cuda"
                if (device == "auto" and torch.cuda.is_available())
                else ("cpu" if device == "auto" else device)
            )
            net = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
            return "facenet", (net, dev)
        except ImportError as exc:
            raise RuntimeError(
                "FaceNet embedding backend requires `torch` and `facenet-pytorch`. "
                "Install them or pass --synthetic-smoke explicitly."
            ) from exc

    raise ValueError(f"Unknown embedding backend: {backend_name!r}")


def _crop_face_112_or_160(
    rgb: Image.Image,
    landmarks: Sequence[Sequence[float]],
    size: int,
) -> Image.Image:
    from scripts.datasets.common import fit_similarity_transform_2d

    ref = ARCFACE_REF_5PT_112 * (float(size) / 112.0)
    coeffs = fit_similarity_transform_2d(np.asarray(landmarks[:5], dtype=np.float64), ref)
    return rgb.transform(
        (size, size),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
    )


def _extract_smoke_embedding(
    pid: str,
    aligned_im: Image.Image,
    subject_id: str | None,
) -> NDArray[np.float32]:
    """Deterministic 128-D L2-normalized embedding for --synthetic-smoke ONLY."""
    dim = 128
    # Spatial-gradient descriptor from downsampled 8x8 grayscale + color means
    small = aligned_im.resize((16, 16), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    gx = np.diff(luma, axis=1, prepend=luma[:, :1])
    gy = np.diff(luma, axis=0, prepend=luma[:1, :])
    feats = np.concatenate(
        [
            luma[::2, ::2].ravel(),  # 64
            gx[::4, ::4].ravel(),  # 16
            gy[::4, ::4].ravel(),  # 16
            arr[::4, ::4, 0].ravel(),  # 16
            arr[::4, ::4, 1].ravel(),  # 16
        ]
    )[:dim]
    feats = feats - float(np.mean(feats))
    u_pix = feats / max(1e-8, float(np.linalg.norm(feats)))

    if subject_id is not None:
        raw_bytes = hkdf_sha256(
            b"aegis-triad-v5.1-smoke-identity",
            dim * 4,
            salt=subject_id.encode("utf-8"),
            info=b"synthetic-arcface-anchor",
        )
        ints = np.frombuffer(raw_bytes, dtype=np.uint32).astype(np.float64)
        # Map uniform uint32 -> pseudo-Gaussian via Box-Muller on pairs
        u1 = np.clip((ints[0::2] + 0.5) / 4294967296.0, 1e-7, 1.0 - 1e-7)
        u2 = (ints[1::2] + 0.5) / 4294967296.0
        z0 = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
        z1 = np.sqrt(-2.0 * np.log(u1)) * np.sin(2.0 * np.pi * u2)
        u_subj = np.empty(dim, dtype=np.float32)
        u_subj[0::2] = z0.astype(np.float32)
        u_subj[1::2] = z1.astype(np.float32)
        u_subj /= max(1e-8, float(np.linalg.norm(u_subj)))
        vec = u_subj + 0.22 * u_pix.astype(np.float32)
        vec /= max(1e-8, float(np.linalg.norm(vec)))
        return vec.astype(np.float32)

    return u_pix.astype(np.float32)


def _detect_smoke_face(rgb: Image.Image) -> tuple[list[float], list[list[float]]]:
    """Pure-NumPy foreground ellipse detector for --synthetic-smoke."""
    orig_w, orig_h = rgb.size
    small_w = min(256, orig_w)
    small_h = max(32, int(round(orig_h * (small_w / float(orig_w)))))
    small = rgb.resize((small_w, small_h), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg_med[None, None, :], axis=2)
    thr = max(12.0, float(np.percentile(dist, 60.0)))
    ys, xs = np.where(dist > thr)
    if len(xs) >= 16:
        x1 = float(np.percentile(xs, 3.0)) * (orig_w / float(small_w))
        x2 = float(np.percentile(xs, 97.0)) * (orig_w / float(small_w))
        y1 = float(np.percentile(ys, 3.0)) * (orig_h / float(small_h))
        y2 = float(np.percentile(ys, 97.0)) * (orig_h / float(small_h))
    else:
        x1, y1, x2, y2 = 0.20 * orig_w, 0.16 * orig_h, 0.80 * orig_w, 0.84 * orig_h

    bw = max(16.0, x2 - x1)
    bh = max(16.0, y2 - y1)
    lms = [
        [round(x1 + 0.31 * bw, 2), round(y1 + 0.36 * bh, 2)],
        [round(x1 + 0.69 * bw, 2), round(y1 + 0.36 * bh, 2)],
        [round(x1 + 0.50 * bw, 2), round(y1 + 0.54 * bh, 2)],
        [round(x1 + 0.37 * bw, 2), round(y1 + 0.72 * bh, 2)],
        [round(x1 + 0.63 * bw, 2), round(y1 + 0.72 * bh, 2)],
    ]
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)], lms


def _extract_real_embedding(
    backend_kind: str,
    backend_obj: Any,
    raw_rgb: Image.Image,
    landmarks: Sequence[Sequence[float]],
) -> NDArray[np.float32]:
    if backend_kind == "insightface":
        crop = _crop_face_112_or_160(raw_rgb, landmarks, 112)
        bgr = np.asarray(crop, dtype=np.uint8)[:, :, ::-1]
        rec_model = None
        for model in getattr(backend_obj, "models", {}).values():
            if hasattr(model, "get_feat"):
                rec_model = model
                break
        if rec_model is not None:
            feat = np.asarray(rec_model.get_feat(bgr), dtype=np.float32).reshape(-1)
        else:
            faces = backend_obj.get(np.asarray(raw_rgb, dtype=np.uint8)[:, :, ::-1])
            if not faces:
                raise ValueError("InsightFace could not extract embedding for portrait.")
            feat = np.asarray(faces[0].normed_embedding, dtype=np.float32).reshape(-1)
        feat /= max(1e-8, float(np.linalg.norm(feat)))
        return feat

    if backend_kind == "onnx_arcface":
        crop = _crop_face_112_or_160(raw_rgb, landmarks, 112)
        arr = (np.asarray(crop, dtype=np.float32) - 127.5) / 127.5
        inp = np.transpose(arr, (2, 0, 1))[None, ...]
        in_name = backend_obj.get_inputs()[0].name
        out = backend_obj.run(None, {in_name: inp})[0].reshape(-1).astype(np.float32)
        out /= max(1e-8, float(np.linalg.norm(out)))
        return out

    if backend_kind == "facenet":
        import torch

        net, dev = backend_obj
        crop = _crop_face_112_or_160(raw_rgb, landmarks, 160)
        arr = (np.asarray(crop, dtype=np.float32) - 127.5) / 128.0
        t = torch.from_numpy(np.transpose(arr, (2, 0, 1))[None, ...]).to(dev)
        with torch.no_grad():
            emb = net(t).cpu().numpy().reshape(-1).astype(np.float32)
        emb /= max(1e-8, float(np.linalg.norm(emb)))
        return emb

    raise RuntimeError(f"Unsupported backend_kind: {backend_kind}")


def _build_disjoint_splits(
    records: list[dict[str, Any]],
    clusters_by_id: dict[int, list[str]],
    *,
    synthetic_smoke: bool,
    smoke_scale: float,
    seed: int,
    overrides: dict[str, int | None],
) -> dict[str, Any]:
    """Allocate whole identity clusters into strictly disjoint splits."""
    rng = random.Random(seed)
    by_id = {str(r["id"]): r for r in records}

    # Resolve targets
    if not synthetic_smoke:
        p5_target = overrides["phase5_identities"] or 200
        p5_min_photos = overrides["phase5_min_photos"] or 5
        p5_max_photos = overrides["phase5_max_photos"] or 10
        s3_12mp_min = overrides["stage3_12mp_min"] or 200
        s2_train_target = overrides["stage2_train"] or 8500
        s2_val_target = overrides["stage2_val"] or 1500
        s1_train_target = overrides["stage1_train"] or 400
        s1_val_target = overrides["stage1_val"] or 100
        s3_train_min = overrides["stage3_train_min"] or 30000
        s3_train_max = overrides["stage3_train_max"] or 70000
    else:
        s = max(0.25, float(smoke_scale))
        p5_target = overrides["phase5_identities"] or max(2, round(6 * s))
        p5_min_photos = overrides["phase5_min_photos"] or 5
        p5_max_photos = overrides["phase5_max_photos"] or 10
        s3_12mp_min = overrides["stage3_12mp_min"] or max(1, round(6 * s))
        s2_train_target = overrides["stage2_train"] or max(5, round(50 * s))
        s2_val_target = overrides["stage2_val"] or max(5, round(10 * s))
        s1_train_target = overrides["stage1_train"] or max(4, round(16 * s))
        s1_val_target = overrides["stage1_val"] or max(1, round(4 * s))
        s3_train_min = overrides["stage3_train_min"] or max(4, round(15 * s))
        s3_train_max = overrides["stage3_train_max"] or max(30, round(70 * s))

    unused_clusters: set[int] = set(clusters_by_id.keys())

    # Helper checks
    def _has_12mp(cid: int) -> bool:
        return any(bool(by_id[pid]["is_12mp"]) for pid in clusters_by_id[cid])

    # 1. phase5_test_identities (multi-photo clusters, 5-10 photos each, no 12MP)
    eligible_exact = [
        cid
        for cid in sorted(unused_clusters)
        if not _has_12mp(cid) and p5_min_photos <= len(clusters_by_id[cid]) <= p5_max_photos
    ]
    eligible_large = [
        cid
        for cid in sorted(unused_clusters)
        if not _has_12mp(cid) and len(clusters_by_id[cid]) > p5_max_photos
    ]
    rng.shuffle(eligible_exact)
    rng.shuffle(eligible_large)
    chosen_p5 = eligible_exact[:p5_target]
    if len(chosen_p5) < p5_target:
        chosen_p5.extend(eligible_large[: (p5_target - len(chosen_p5))])

    if not synthetic_smoke and len(chosen_p5) < p5_target:
        raise ValueError(
            f"Insufficient Phase 5 test identity clusters: found {len(chosen_p5)}, need >= {p5_target}."
        )
    if len(chosen_p5) == 0:
        # Extreme fallback for tiny synthetic tests: allow any multi-photo clusters >= 2
        fallback_multi = [
            cid
            for cid in sorted(unused_clusters)
            if not _has_12mp(cid) and len(clusters_by_id[cid]) >= 2
        ]
        if not fallback_multi:
            fallback_multi = [cid for cid in sorted(unused_clusters) if not _has_12mp(cid)]
        rng.shuffle(fallback_multi)
        chosen_p5 = fallback_multi[: max(1, min(p5_target, len(fallback_multi)))]

    phase5_test_identities: dict[str, list[str]] = {}
    for cid in chosen_p5:
        unused_clusters.remove(cid)
        pids = list(clusters_by_id[cid])
        if len(pids) > p5_max_photos:
            rng.shuffle(pids)
            pids = sorted(pids[:p5_max_photos])
        phase5_test_identities[str(cid)] = pids

    # 2. stage3_12mp (entire clusters containing 12MP portraits consumed)
    cids_12mp = [cid for cid in sorted(unused_clusters) if _has_12mp(cid)]
    stage3_12mp: list[str] = []
    for cid in cids_12mp:
        unused_clusters.remove(cid)
        for pid in clusters_by_id[cid]:
            if by_id[pid]["is_12mp"]:
                stage3_12mp.append(pid)
    if not synthetic_smoke and len(stage3_12mp) < s3_12mp_min:
        raise ValueError(
            f"Insufficient 12MP portraits in stage3_12mp: {len(stage3_12mp)} < {s3_12mp_min}."
        )

    # Adaptive smoke scaling if user supplied a smaller custom corpus without explicit overrides
    if synthetic_smoke:
        rem_ffhq = sum(
            len(clusters_by_id[c])
            for c in unused_clusters
            if all(by_id[p]["source"] == "ffhq" for p in clusters_by_id[c])
        )
        rem_fair = sum(
            len(clusters_by_id[c])
            for c in unused_clusters
            if all(by_id[p]["source"] == "fairface" for p in clusters_by_id[c])
        )
        rem_total = sum(len(clusters_by_id[c]) for c in unused_clusters)
        need_s2_ffhq = int(round(0.6 * (s2_train_target + s2_val_target)))
        need_s2_fair = int(round(0.4 * (s2_train_target + s2_val_target)))
        if (
            overrides["stage2_train"] is None
            and overrides["stage2_val"] is None
            and (rem_ffhq < need_s2_ffhq or rem_fair < need_s2_fair)
            and rem_total > 0
        ):
            # Scale down Stage 2 and Stage 1 gracefully while keeping 60/40 and non-empty buckets
            reserve_for_s1_s3 = max(3, min(6, rem_total // 4))
            max_s2_cap = max(0, rem_total - reserve_for_s1_s3)
            max_s2_total = (
                min(int(rem_ffhq / 0.6), int(rem_fair / 0.4), max_s2_cap)
                if (rem_ffhq and rem_fair)
                else 0
            )
            if max_s2_total >= 10:
                s2_val_target = max(5, round(max_s2_total * (1 / 6) / 5) * 5)
                s2_train_target = max(5, round((max_s2_total - s2_val_target - 2) / 5) * 5)
                if s2_train_target + s2_val_target > max_s2_total:
                    s2_train_target = max(5, max_s2_total - s2_val_target)
            elif max_s2_total >= 5:
                s2_val_target = 2
                s2_train_target = max_s2_total - s2_val_target
            rem_after_s2 = max(0, rem_total - (s2_train_target + s2_val_target))
            if overrides["stage1_train"] is None and overrides["stage1_val"] is None and rem_after_s2 < (s1_train_target + s1_val_target + 1):
                s1_val_target = max(1, rem_after_s2 // 8)
                s1_train_target = max(1, min(s1_train_target, rem_after_s2 - s1_val_target - 1))

    # 3. stage2_val & stage2_train (60% FFHQ + 40% FairFace, Fitzpatrick I-VI balanced)
    def _pure_source(cid: int) -> str | None:
        srcs = {by_id[p]["source"] for p in clusters_by_id[cid]}
        return next(iter(srcs)) if len(srcs) == 1 else None

    ffhq_pool = [cid for cid in sorted(unused_clusters) if _pure_source(cid) == "ffhq"]
    fair_pool = [cid for cid in sorted(unused_clusters) if _pure_source(cid) == "fairface"]
    rng.shuffle(ffhq_pool)
    rng.shuffle(fair_pool)

    # Group FairFace clusters by primary Fitzpatrick phototype 1..6 for round-robin balance
    fair_buckets: dict[int, list[int]] = {i: [] for i in range(1, 8)}
    for cid in fair_pool:
        ft = by_id[clusters_by_id[cid][0]]["fitzpatrick"]
        b_key = int(ft) if (isinstance(ft, int) and 1 <= ft <= 6) else 7
        fair_buckets[b_key].append(cid)

    def _take_ffhq(target_n: int) -> list[str]:
        picked: list[str] = []
        # Two passes: prefer clusters that do not overshoot target_n
        remaining: list[int] = []
        for cid in ffhq_pool:
            sz = len(clusters_by_id[cid])
            if len(picked) + sz <= target_n:
                picked.extend(clusters_by_id[cid])
                unused_clusters.discard(cid)
            else:
                remaining.append(cid)
        ffhq_pool[:] = remaining
        return picked

    def _take_fairface(target_n: int) -> list[str]:
        picked: list[str] = []
        made_progress = True
        while len(picked) < target_n and made_progress:
            made_progress = False
            for b_key in (1, 2, 3, 4, 5, 6, 7):
                if len(picked) >= target_n:
                    break
                bucket = fair_buckets[b_key]
                for idx, cid in enumerate(bucket):
                    sz = len(clusters_by_id[cid])
                    if len(picked) + sz <= target_n:
                        picked.extend(clusters_by_id[cid])
                        unused_clusters.discard(cid)
                        bucket.pop(idx)
                        made_progress = True
                        break
        return picked

    s2_val_ffhq_t = int(round(0.60 * s2_val_target))
    s2_val_fair_t = s2_val_target - s2_val_ffhq_t
    stage2_val = _take_ffhq(s2_val_ffhq_t) + _take_fairface(s2_val_fair_t)

    s2_train_ffhq_t = int(round(0.60 * s2_train_target))
    s2_train_fair_t = s2_train_target - s2_train_ffhq_t
    stage2_train = _take_ffhq(s2_train_ffhq_t) + _take_fairface(s2_train_fair_t)

    if not synthetic_smoke:
        if len(stage2_train) < int(0.95 * s2_train_target) or len(stage2_val) < int(0.95 * s2_val_target):
            raise ValueError(
                f"Insufficient FFHQ/FairFace clusters for Stage 2: train={len(stage2_train)}, val={len(stage2_val)}"
            )

    # 4. stage1_val & stage1_train (Fitzpatrick-balanced across remaining clusters)
    rem_clusters = sorted(unused_clusters)
    rng.shuffle(rem_clusters)
    rem_by_fitz: dict[int, list[int]] = {i: [] for i in range(1, 8)}
    for cid in rem_clusters:
        ft = by_id[clusters_by_id[cid][0]]["fitzpatrick"]
        b_key = int(ft) if (isinstance(ft, int) and 1 <= ft <= 6) else 7
        rem_by_fitz[b_key].append(cid)

    def _take_balanced(target_n: int) -> list[str]:
        picked: list[str] = []
        made_progress = True
        while len(picked) < target_n and made_progress:
            made_progress = False
            for b_key in (1, 2, 3, 4, 5, 6, 7):
                if len(picked) >= target_n:
                    break
                bucket = rem_by_fitz[b_key]
                for idx, cid in enumerate(bucket):
                    sz = len(clusters_by_id[cid])
                    if len(picked) + sz <= target_n:
                        picked.extend(clusters_by_id[cid])
                        unused_clusters.discard(cid)
                        bucket.pop(idx)
                        made_progress = True
                        break
        return picked

    stage1_val = _take_balanced(s1_val_target)
    stage1_train = _take_balanced(s1_train_target)

    def _take_smallest_unused() -> list[str]:
        if not unused_clusters:
            return []
        smallest_cid = min(sorted(unused_clusters), key=lambda c: len(clusters_by_id[c]))
        unused_clusters.discard(smallest_cid)
        for b_list in rem_by_fitz.values():
            if smallest_cid in b_list:
                b_list.remove(smallest_cid)
        return list(clusters_by_id[smallest_cid])

    if not stage1_val:
        stage1_val = _take_smallest_unused()
    if not stage1_train:
        stage1_train = _take_smallest_unused()

    # 5. stage3_train (remaining unused clusters up to s3_train_max)
    leftover = sorted(unused_clusters)
    rng.shuffle(leftover)
    stage3_train: list[str] = []
    for cid in leftover:
        if len(stage3_train) + len(clusters_by_id[cid]) <= s3_train_max:
            stage3_train.extend(clusters_by_id[cid])
            unused_clusters.discard(cid)
    if not stage3_train:
        stage3_train = _take_smallest_unused()

    if not synthetic_smoke and len(stage3_train) < s3_train_min:
        raise ValueError(
            f"Insufficient remaining portraits for stage3_train: {len(stage3_train)} < {s3_train_min}"
        )

    splits = {
        "stage1_train": sorted(stage1_train),
        "stage1_val": sorted(stage1_val),
        "stage2_train": sorted(stage2_train),
        "stage2_val": sorted(stage2_val),
        "stage3_train": sorted(stage3_train),
        "stage3_12mp": sorted(stage3_12mp),
        "phase5_test_identities": {k: sorted(v) for k, v in sorted(phase5_test_identities.items())},
    }
    validate_splits(splits)

    if len(records) >= 15:
        for bname in (
            "stage1_train",
            "stage1_val",
            "stage2_train",
            "stage2_val",
            "stage3_train",
            "stage3_12mp",
        ):
            if not splits[bname]:
                raise ValueError(f"Split bucket {bname!r} ended up empty.")
        if not splits["phase5_test_identities"]:
            raise ValueError("Split bucket 'phase5_test_identities' ended up empty.")

    # Hard post-split assertion: 100% ID and identity_cluster disjointness
    bucket_id_sets: dict[str, set[str]] = {
        "stage1_train": set(splits["stage1_train"]),
        "stage1_val": set(splits["stage1_val"]),
        "stage2_train": set(splits["stage2_train"]),
        "stage2_val": set(splits["stage2_val"]),
        "stage3_train": set(splits["stage3_train"]),
        "stage3_12mp": set(splits["stage3_12mp"]),
        "phase5_test_identities": {
            pid for plist in splits["phase5_test_identities"].values() for pid in plist
        },
    }
    bucket_names = list(bucket_id_sets.keys())
    for i in range(len(bucket_names)):
        for j in range(i + 1, len(bucket_names)):
            b1, b2 = bucket_names[i], bucket_names[j]
            id_overlap = bucket_id_sets[b1] & bucket_id_sets[b2]
            if id_overlap:
                raise AssertionError(f"Portrait ID overlap between {b1} and {b2}: {id_overlap}")
            c1 = {by_id[pid]["identity_cluster"] for pid in bucket_id_sets[b1]}
            c2 = {by_id[pid]["identity_cluster"] for pid in bucket_id_sets[b2]}
            c_overlap = c1 & c2
            if c_overlap:
                raise AssertionError(
                    f"Identity cluster overlap between {b1} and {b2}: {c_overlap}"
                )

    return splits


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align portraits, cluster by face embeddings (cos > 0.45), and generate disjoint splits."
    )
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--input-manifest", type=Path, default=None)
    parser.add_argument(
        "--detector",
        choices=("auto", "mtcnn", "segformer", "synthetic_smoke"),
        default="auto",
    )
    parser.add_argument(
        "--embedding-backend",
        choices=("arcface", "facenet", "synthetic_smoke"),
        default=None,
    )
    parser.add_argument("--models-dir", type=Path, default=Path("./models"))
    parser.add_argument("--cos-threshold", type=float, default=0.45)
    parser.add_argument(
        "--cluster-method",
        choices=("connected_components", "agglomerative_average", "agglomerative_complete"),
        default="connected_components",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--smoke-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)

    # Split target overrides
    parser.add_argument("--stage1-train", type=int, default=None)
    parser.add_argument("--stage1-val", type=int, default=None)
    parser.add_argument("--stage2-train", type=int, default=None)
    parser.add_argument("--stage2-val", type=int, default=None)
    parser.add_argument("--stage3-train-min", type=int, default=None)
    parser.add_argument("--stage3-train-max", type=int, default=None)
    parser.add_argument("--stage3-12mp-min", type=int, default=None)
    parser.add_argument("--phase5-identities", type=int, default=None)
    parser.add_argument("--phase5-min-photos", type=int, default=None)
    parser.add_argument("--phase5-max-photos", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Mandatory safety guardrail: NEVER silently fall back to synthetic_smoke
    if not args.synthetic_smoke:
        if args.detector == "synthetic_smoke":
            raise ValueError("--detector synthetic_smoke requires --synthetic-smoke.")
        if args.embedding_backend == "synthetic_smoke":
            raise ValueError("--embedding-backend synthetic_smoke requires --synthetic-smoke.")

    resolved_backend = args.embedding_backend or (
        "synthetic_smoke" if args.synthetic_smoke else "arcface"
    )
    resolved_detector = (
        "synthetic_smoke"
        if (args.synthetic_smoke and args.detector == "auto")
        else args.detector
    )

    data_root = args.data_root.resolve()
    ensure_dir(data_root / "manifests")
    ensure_dir(data_root / "cache")

    if args.input_manifest is not None:
        in_manifest = args.input_manifest
    elif (data_root / "manifests" / "portraits_raw.jsonl").is_file():
        in_manifest = data_root / "manifests" / "portraits_raw.jsonl"
    else:
        in_manifest = data_root / "manifests" / "portraits_master.jsonl"

    if not in_manifest.is_file():
        raise FileNotFoundError(f"Input portrait manifest not found: {in_manifest}")

    raw_rows = load_jsonl(in_manifest)
    if not raw_rows:
        raise ValueError(f"Input manifest {in_manifest} is empty.")

    # Load real models up front in real mode (fails loudly if missing)
    real_det = None
    real_seg = None
    real_emb_kind = None
    real_emb_obj = None
    if not args.synthetic_smoke:
        real_det, real_seg = _load_real_detector(
            resolved_detector, args.device, args.models_dir
        )
        real_emb_kind, real_emb_obj = _load_real_embedding_backend(
            resolved_backend, args.device, args.models_dir
        )

    # Load optional synthetic subject hints if present
    subj_cache_path = data_root / "cache" / "synthetic_subjects.json"
    synthetic_subjects: dict[str, str] = {}
    if args.synthetic_smoke and subj_cache_path.is_file():
        loaded_subj = load_json(subj_cache_path)
        if isinstance(loaded_subj, dict):
            synthetic_subjects = {str(k): str(v) for k, v in loaded_subj.items()}

    # Optional embedding cache for --resume
    emb_cache_path = data_root / "cache" / f"embeddings_{resolved_backend}.npz"
    cached_embs: dict[str, NDArray[np.float32]] = {}
    if args.resume and emb_cache_path.is_file():
        npz = np.load(emb_cache_path, allow_pickle=False)
        for pid, vec in zip(npz["ids"].tolist(), npz["embeddings"]):
            cached_embs[str(pid)] = vec.astype(np.float32)

    curated_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    emb_vectors: list[NDArray[np.float32]] = []

    for row in progress_iter(raw_rows, total=len(raw_rows), desc="Aligning & embedding"):
        pid = str(row["id"])
        src = str(row["source"])
        raw_rel = str(row["path"])
        raw_path = resolve_data_path(data_root, raw_rel)
        if not raw_path.is_file():
            rejected_records.append({"id": pid, "path": raw_rel, "reason": "missing_raw_file"})
            continue

        try:
            with Image.open(raw_path) as opened:
                im_oriented = ImageOps.exif_transpose(opened)
                orig_w, orig_h = im_oriented.size
                raw_rgb = im_oriented.convert("RGB")
        except Exception as exc:
            rejected_records.append({"id": pid, "path": raw_rel, "reason": f"corrupt:{exc}"})
            continue

        # Validate actual 12 MP pixel count from decoded image
        actual_is_12mp = (orig_w * orig_h) >= MIN_12MP_ALLOWABLE_PIXELS

        aligned_rel = row.get("aligned_512_path") or f"portraits/aligned_512/{src}/{pid}.png"
        aligned_path = resolve_data_path(data_root, str(aligned_rel))
        mask_rel = row.get("mask_path")

        if args.synthetic_smoke:
            if (
                args.resume
                and aligned_path.is_file()
                and row.get("bbox")
                and row.get("landmarks")
            ):
                bbox = [float(v) for v in row["bbox"]]
                landmarks = [[float(p[0]), float(p[1])] for p in row["landmarks"]]
                with Image.open(aligned_path) as im_al:
                    aligned_im = im_al.convert("RGB")
            else:
                if row.get("bbox") and row.get("landmarks") and len(row["landmarks"]) >= 5:
                    bbox = [float(v) for v in row["bbox"]]
                    landmarks = [[float(p[0]), float(p[1])] for p in row["landmarks"][:5]]
                else:
                    bbox, landmarks = _detect_smoke_face(raw_rgb)
                aligned_im, bbox, landmarks = align_portrait_512(raw_rgb, bbox, landmarks)
                ensure_dir(aligned_path.parent)
                aligned_im.save(aligned_path, format="PNG", compress_level=1)

            if not mask_rel or not resolve_data_path(data_root, str(mask_rel)).is_file():
                mask_rel = f"portraits/masks/{src}/{pid}.png"
                mask_p = resolve_data_path(data_root, mask_rel)
                ensure_dir(mask_p.parent)
                sd = elliptical_signed_distance(512, 512)
                alpha = np.clip((sd + 2.0) / 4.0, 0.0, 1.0)
                Image.fromarray(np.rint(alpha * 255.0).astype(np.uint8), mode="L").save(
                    mask_p, format="PNG", compress_level=1
                )

            fitz = row.get("fitzpatrick")
            if fitz is None:
                fitz = estimate_fitzpatrick_ita(raw_rgb, bbox=bbox, landmarks=landmarks)

            if args.resume and pid in cached_embs:
                vec = cached_embs[pid]
            else:
                subj_hint = row.get("synthetic_subject_id") or synthetic_subjects.get(pid)
                vec = _extract_smoke_embedding(pid, aligned_im, subj_hint)
        else:
            # Real detector & embedding path
            clean = sanitize_to_srgb_image(raw_path, min_side=128)
            max_side = max(orig_w, orig_h)
            scale = 1024.0 / float(max_side) if max_side > 1600 else 1.0
            proxy = (
                clean.resize(
                    (max(64, int(round(orig_w * scale))), max(64, int(round(orig_h * scale)))),
                    Image.Resampling.BILINEAR,
                )
                if scale < 1.0
                else clean
            )
            inv_scale = 1.0 / scale

            bbox = None
            landmarks = None
            if real_det is not None and hasattr(real_det, "detect"):
                boxes, probs, points = real_det.detect(proxy, landmarks=True)
                if boxes is None and min(proxy.size) <= 1024:
                    # Retry with 25% reflect pad for tightly cropped FFHQ/CelebA faces
                    arr_p = np.asarray(proxy, dtype=np.uint8)
                    pad_y = max(16, arr_p.shape[0] // 4)
                    pad_x = max(16, arr_p.shape[1] // 4)
                    padded = Image.fromarray(
                        np.pad(arr_p, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect"),
                        mode="RGB",
                    )
                    boxes, probs, points = real_det.detect(padded, landmarks=True)
                    if boxes is not None:
                        boxes = boxes - np.array([pad_x, pad_y, pad_x, pad_y])
                        points = points - np.array([pad_x, pad_y])
                if boxes is not None and probs is not None and points is not None:
                    best_i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
                    if probs[best_i] is not None and float(probs[best_i]) >= 0.4:
                        bbox = [float(v) * inv_scale for v in boxes[best_i]]
                        landmarks = [
                            [float(p[0]) * inv_scale, float(p[1]) * inv_scale]
                            for p in points[best_i]
                        ]
            elif real_det is not None and hasattr(real_det, "get"):
                faces = real_det.get(np.asarray(proxy, dtype=np.uint8)[:, :, ::-1])
                if faces:
                    f0 = max(
                        faces,
                        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    )
                    bbox = [float(v) * inv_scale for v in f0.bbox[:4]]
                    landmarks = [
                        [float(p[0]) * inv_scale, float(p[1]) * inv_scale] for p in f0.kps[:5]
                    ]

            if (bbox is None or landmarks is None) and real_seg is not None:
                seg_bbox, seg_lms = _detect_bbox_landmarks_from_segformer(
                    proxy, real_seg, inv_scale
                )
                if seg_bbox is not None and seg_lms is not None:
                    bbox, landmarks = seg_bbox, seg_lms
                else:
                    row_bbox, row_lms = _extract_valid_row_bbox_landmarks(row, orig_w, orig_h)
                    if row_bbox is not None and row_lms is not None:
                        bbox, landmarks = row_bbox, row_lms

            if bbox is None or landmarks is None:
                rejected_records.append({"id": pid, "path": raw_rel, "reason": "no_face_detected"})
                continue

            aligned_im, bbox, landmarks = align_portrait_512(clean, bbox, landmarks)
            ensure_dir(aligned_path.parent)
            aligned_im.save(aligned_path, format="PNG")

            if real_seg is not None:
                pred = _segformer_predict_labels(aligned_im, real_seg)
                fg = (pred > 0).astype(np.uint8) * 255
                mask_rel = f"portraits/masks/{src}/{pid}.png"
                mask_p = resolve_data_path(data_root, mask_rel)
                ensure_dir(mask_p.parent)
                Image.fromarray(fg, mode="L").save(mask_p, format="PNG")
            elif resolved_detector == "mtcnn":
                mask_rel = None

            fitz = row.get("fitzpatrick")
            if fitz is None:
                fitz = estimate_fitzpatrick_ita(clean, bbox=bbox, landmarks=landmarks)

            if args.resume and pid in cached_embs:
                vec = cached_embs[pid]
            else:
                vec = _extract_real_embedding(real_emb_kind, real_emb_obj, clean, landmarks)

        # Build strict Interface Contracts 4 record (no extra keys!)
        rec = {
            "id": pid,
            "source": src,
            "path": to_relative_posix(data_root, raw_path),
            "aligned_512_path": to_relative_posix(data_root, aligned_path),
            "fitzpatrick": int(fitz) if fitz is not None else None,
            "identity_cluster": -1,
            "is_12mp": bool(actual_is_12mp),
            "bbox": [round(float(v), 2) for v in bbox],
            "landmarks": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in landmarks[:5]],
            "mask_path": to_relative_posix(data_root, resolve_data_path(data_root, str(mask_rel)))
            if mask_rel
            else None,
        }
        curated_records.append(rec)
        emb_vectors.append(vec)

    if rejected_records:
        atomic_write_jsonl(data_root / "manifests" / "rejected_portraits.jsonl", rejected_records)
        if not args.synthetic_smoke and (len(rejected_records) / len(raw_rows)) > 0.25:
            raise RuntimeError(
                f"Rejection rate too high ({len(rejected_records)}/{len(raw_rows)} > 25%)."
            )

    if not curated_records:
        raise RuntimeError("No valid portraits remained after detection/alignment.")

    emb_mat = np.stack(emb_vectors, axis=0).astype(np.float32)
    np.savez_compressed(
        emb_cache_path,
        ids=np.array([r["id"] for r in curated_records]),
        embeddings=emb_mat,
    )

    portrait_ids = [r["id"] for r in curated_records]
    cluster_of_idx, clusters_by_id = cluster_embeddings(
        emb_mat,
        portrait_ids,
        cos_threshold=float(args.cos_threshold),
        method=args.cluster_method,
    )

    for rec, cid in zip(curated_records, cluster_of_idx):
        rec["identity_cluster"] = int(cid)
        validate_portrait_record(rec, data_root=data_root, check_files=True)

    atomic_write_jsonl(data_root / "manifests" / "portraits_master.jsonl", curated_records)

    overrides = {
        "stage1_train": args.stage1_train,
        "stage1_val": args.stage1_val,
        "stage2_train": args.stage2_train,
        "stage2_val": args.stage2_val,
        "stage3_train_min": args.stage3_train_min,
        "stage3_train_max": args.stage3_train_max,
        "stage3_12mp_min": args.stage3_12mp_min,
        "phase5_identities": args.phase5_identities,
        "phase5_min_photos": args.phase5_min_photos,
        "phase5_max_photos": args.phase5_max_photos,
    }
    splits = _build_disjoint_splits(
        curated_records,
        clusters_by_id,
        synthetic_smoke=args.synthetic_smoke,
        smoke_scale=args.smoke_scale,
        seed=args.seed,
        overrides=overrides,
    )
    atomic_write_json(data_root / "manifests" / "splits.json", splits)

    summary = {
        "total_portraits": len(curated_records),
        "rejected_portraits": len(rejected_records),
        "total_clusters": len(clusters_by_id),
        "multi_photo_clusters": sum(1 for v in clusters_by_id.values() if len(v) >= 2),
        "split_sizes": {
            "stage1_train": len(splits["stage1_train"]),
            "stage1_val": len(splits["stage1_val"]),
            "stage2_train": len(splits["stage2_train"]),
            "stage2_val": len(splits["stage2_val"]),
            "stage3_train": len(splits["stage3_train"]),
            "stage3_12mp": len(splits["stage3_12mp"]),
            "phase5_clusters": len(splits["phase5_test_identities"]),
            "phase5_portraits": sum(len(v) for v in splits["phase5_test_identities"].values()),
        },
        "embedding_backend": resolved_backend,
        "detector": resolved_detector,
        "cos_threshold": args.cos_threshold,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
