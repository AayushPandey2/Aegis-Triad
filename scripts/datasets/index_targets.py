#!/usr/bin/env python3
"""Pre-index top-10 silhouette-matched distractors (T_sem) and keyed phantoms (P_u)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloak.crypto_keying import hkdf_sha256
from scripts.datasets.common import (
    atomic_write_jsonl,
    compute_luma_16x16,
    ensure_dir,
    load_json,
    load_jsonl,
    progress_iter,
    resolve_data_path,
    validate_distractor_record,
    validate_target_index_record,
)


def _normalize_rows_safe(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = np.where(norms > 1e-12, mat / safe, 0.0)
    return out


def _serialize_cosine(val: float, threshold: float) -> float:
    """Round cosine to 7 decimals when strictly > threshold, else preserve finer precision."""
    r7 = round(val, 7)
    if r7 > threshold:
        return r7
    for decimals in (8, 9, 10, 12):
        r = round(val, decimals)
        if r > threshold:
            return r
    return float(val)


def _resolve_master_ikm(master_key_hex: str | None, master_seed: str) -> bytes:
    raw_hex = master_key_hex or os.environ.get("CLOAK_INDEX_MASTER_KEY_HEX")
    if raw_hex:
        try:
            ikm = bytes.fromhex(raw_hex.strip())
        except ValueError as exc:
            raise ValueError("Invalid hex in --master-key-hex / CLOAK_INDEX_MASTER_KEY_HEX") from exc
        if len(ikm) < 16:
            raise ValueError(f"Master IKM must be at least 16 bytes, got {len(ikm)}")
        return ikm
    return hashlib.sha256(master_seed.encode("utf-8")).digest()


def _select_phantom_p_u(
    portrait_id: str,
    key_bytes: bytes,
    pool: list[str],
    cluster_of: dict[str, int],
) -> str:
    """Deterministically select phantom P_u != portrait_id with distinct identity_cluster."""
    own_cluster = cluster_of[portrait_id]
    n_pool = len(pool)
    if n_pool == 0:
        raise ValueError(f"Empty candidate pool for portrait {portrait_id}")

    for counter in range(64):
        sel = hkdf_sha256(
            key_bytes,
            8,
            salt=b"phantom_p_u",
            info=f"aegis-triad:v5.1:phantom-select:{counter}".encode("utf-8"),
        )
        cand = pool[int.from_bytes(sel, "big") % n_pool]
        if cand != portrait_id and cluster_of[cand] != own_cluster:
            return cand

    eligible = [
        cid for cid in pool if cid != portrait_id and cluster_of[cid] != own_cluster
    ]
    if not eligible:
        raise ValueError(
            f"No distinct-identity phantom candidate available for portrait {portrait_id}"
        )
    sel = hkdf_sha256(
        key_bytes,
        8,
        salt=b"phantom_p_u",
        info=b"aegis-triad:v5.1:phantom-fallback",
    )
    return eligible[int.from_bytes(sel, "big") % len(eligible)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index top-10 BT.709 16x16 silhouette-matched T_sem and keyed phantom P_u."
    )
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--luma-cos-threshold", type=float, default=0.60)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--min-targets", type=int, default=1)
    parser.add_argument("--strict-top-k", action="store_true")
    parser.add_argument("--recompute-luma", action="store_true")
    parser.add_argument("--master-key-hex", type=str, default=None)
    parser.add_argument("--master-seed", type=str, default="aegis-triad-v5.1-dataset-index")
    parser.add_argument("--batch-size", type=int, default=1024)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = args.data_root.resolve()
    ensure_dir(data_root / "manifests")

    portraits_path = data_root / "manifests" / "portraits_master.jsonl"
    distractors_path = data_root / "manifests" / "distractors_master.jsonl"
    splits_path = data_root / "manifests" / "splits.json"

    if not portraits_path.is_file():
        raise FileNotFoundError(f"Missing portrait manifest: {portraits_path}")
    if not distractors_path.is_file():
        raise FileNotFoundError(f"Missing distractor manifest: {distractors_path}")

    portraits = load_jsonl(portraits_path)
    distractors = load_jsonl(distractors_path)
    if not portraits:
        raise ValueError("portraits_master.jsonl is empty.")
    if not distractors:
        raise ValueError("distractors_master.jsonl is empty.")

    # Compute/backfill distractor luma_16x16
    distractor_updated = False
    for d in progress_iter(distractors, total=len(distractors), desc="Checking distractor luma"):
        cur_luma = d.get("luma_16x16")
        if args.recompute_luma or not isinstance(cur_luma, list) or len(cur_luma) != 256:
            d_path = resolve_data_path(data_root, str(d["path_512"]))
            d["luma_16x16"] = compute_luma_16x16(d_path)
            distractor_updated = True
        validate_distractor_record(d)

    if distractor_updated:
        atomic_write_jsonl(distractors_path, distractors)

    d_ids = [str(d["id"]) for d in distractors]
    d_mat = np.asarray([d["luma_16x16"] for d in distractors], dtype=np.float64)
    d_unit = _normalize_rows_safe(d_mat)

    # Compute portrait 16x16 BT.709 luminance vectors
    p_vecs: list[list[float]] = []
    for p in progress_iter(portraits, total=len(portraits), desc="Computing portrait luma"):
        p_path = resolve_data_path(data_root, str(p["aligned_512_path"]))
        p_vecs.append(compute_luma_16x16(p_path))
    p_mat = np.asarray(p_vecs, dtype=np.float64)
    p_unit = _normalize_rows_safe(p_mat)

    # Identity cluster map & Phase-5 isolation pools
    cluster_of = {str(p["id"]): int(p["identity_cluster"]) for p in portraits}
    distinct_clusters = set(cluster_of.values())
    if len(distinct_clusters) < 2:
        raise ValueError(
            f"At least 2 distinct identity_cluster values are required to assign phantom P_u, got {len(distinct_clusters)}"
        )

    phase5_ids: set[str] = set()
    phase5_clusters: set[int] = set()
    if splits_path.is_file():
        splits = load_json(splits_path)
        for pids in splits.get("phase5_test_identities", {}).values():
            for pid in pids:
                phase5_ids.add(str(pid))
                if str(pid) in cluster_of:
                    phase5_clusters.add(cluster_of[str(pid)])

    all_sorted_ids = sorted(cluster_of.keys())
    non_phase5_pool = sorted(
        [pid for pid in all_sorted_ids if cluster_of[pid] not in phase5_clusters]
    )
    phase5_pool = sorted([pid for pid in all_sorted_ids if pid in phase5_ids])

    non_p5_clusters = {cluster_of[pid] for pid in non_phase5_pool}
    p5_clusters = {cluster_of[pid] for pid in phase5_pool}

    master_ikm = _resolve_master_ikm(args.master_key_hex, args.master_seed)
    threshold = float(args.luma_cos_threshold)
    top_k = int(args.top_k)
    min_targets = int(args.min_targets)

    index_records: list[dict[str, Any]] = []
    all_cosines: list[float] = []
    below_top_k_count = 0

    bs = max(1, int(args.batch_size))
    n_p = len(portraits)
    for i0 in progress_iter(range(0, n_p, bs), desc="Indexing T_sem & P_u"):
        i1 = min(n_p, i0 + bs)
        cos_block = np.clip(p_unit[i0:i1] @ d_unit.T, -1.0, 1.0)

        for local_i, row_cos in enumerate(cos_block):
            p = portraits[i0 + local_i]
            pid = str(p["id"])

            qual_idx = np.where(row_cos > threshold)[0]
            candidates: list[tuple[str, float, float]] = []
            for idx in qual_idx.tolist():
                raw_val = float(row_cos[idx])
                ser_val = _serialize_cosine(raw_val, threshold)
                if raw_val > threshold and ser_val > threshold:
                    candidates.append((d_ids[idx], ser_val, raw_val))
            candidates.sort(key=lambda pair: (-pair[2], pair[0]))
            selected = candidates[:top_k]
            selected.sort(key=lambda pair: (-pair[1], -pair[2], pair[0]))

            if len(selected) < min_targets or (args.strict_top_k and len(selected) < top_k):
                max_cos = float(np.max(row_cos)) if row_cos.size else float("-inf")
                raise RuntimeError(
                    f"Portrait {pid} has only {len(selected)} distractors with 16x16 luma cosine > {threshold} "
                    f"(max_cos={max_cos:.4f}, required>={top_k if args.strict_top_k else min_targets})."
                )
            if len(selected) < top_k:
                below_top_k_count += 1
                print(
                    f"WARNING: portrait {pid} matched {len(selected)}/{top_k} distractors > {threshold}.",
                    file=sys.stderr,
                )

            key_bytes = hkdf_sha256(
                master_ikm,
                32,
                salt=pid.encode("utf-8"),
                info=b"aegis-triad:v5.1:portrait-key",
            )
            key_hex = key_bytes.hex()

            if pid in phase5_ids and len(p5_clusters) >= 2:
                pool = phase5_pool
            elif cluster_of[pid] not in phase5_clusters and len(non_p5_clusters) >= 2:
                pool = non_phase5_pool
            else:
                pool = all_sorted_ids

            p_u_id = _select_phantom_p_u(pid, key_bytes, pool, cluster_of)
            t_ids = [pair[0] for pair in selected]
            t_cos = [pair[1] for pair in selected]
            all_cosines.extend(t_cos)

            rec = {
                "portrait_id": pid,
                "t_sem_ids": t_ids,
                "t_sem_cosines": t_cos,
                "phantom_p_u_id": p_u_id,
                "key_hex": key_hex,
            }
            validate_target_index_record(rec, min_cosine=threshold, max_targets=top_k)
            index_records.append(rec)

    atomic_write_jsonl(data_root / "manifests" / "target_index.jsonl", index_records)

    summary = {
        "indexed_portraits": len(index_records),
        "distractor_count": len(distractors),
        "luma_cos_threshold": threshold,
        "below_top_k_count": below_top_k_count,
        "t_sem_cos_min": min(all_cosines) if all_cosines else None,
        "t_sem_cos_median": statistics.median(all_cosines) if all_cosines else None,
        "t_sem_cos_max": max(all_cosines) if all_cosines else None,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
