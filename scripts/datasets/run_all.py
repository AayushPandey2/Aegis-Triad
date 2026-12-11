#!/usr/bin/env python3
"""End-to-end orchestrator and manifest validator for the Cloak dataset pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets import (
    cluster_and_split,
    download_distractors,
    download_portraits,
    index_targets,
)
from scripts.datasets.common import (
    MIN_12MP_ALLOWABLE_PIXELS,
    atomic_write_json,
    load_json,
    load_jsonl,
    validate_distractor_record,
    validate_portrait_record,
    validate_splits,
    validate_target_index_record,
)


def validate_all_manifests(
    data_root: Path,
    *,
    synthetic_smoke: bool = False,
    cos_threshold: float = 0.45,
    luma_cos_threshold: float = 0.60,
    min_12mp_pixels: int = MIN_12MP_ALLOWABLE_PIXELS,
) -> dict[str, Any]:
    """Verify every manifest, file invariant, cluster disjointness, and indexing invariant."""
    manifests_dir = data_root / "manifests"
    p_path = manifests_dir / "portraits_master.jsonl"
    d_path = manifests_dir / "distractors_master.jsonl"
    s_path = manifests_dir / "splits.json"
    t_path = manifests_dir / "target_index.jsonl"

    for req in (p_path, d_path, s_path, t_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required manifest file: {req}")

    portraits_raw = load_jsonl(p_path)
    distractors_raw = load_jsonl(d_path)
    splits_raw = load_json(s_path)
    targets_raw = load_jsonl(t_path)

    portraits_by_id: dict[str, dict[str, Any]] = {}
    source_counts: Counter[str] = Counter()
    fitz_counts: Counter[str] = Counter()
    clusters: set[int] = set()
    n_12mp = 0

    for raw in portraits_raw:
        rec = validate_portrait_record(
            raw, data_root=data_root, check_files=True, min_12mp_pixels=min_12mp_pixels
        )
        if rec.id in portraits_by_id:
            raise ValueError(f"Duplicate portrait id: {rec.id}")
        if rec.identity_cluster < 0:
            raise ValueError(f"Unclustered portrait {rec.id} has identity_cluster={rec.identity_cluster}")
        portraits_by_id[rec.id] = raw
        source_counts[rec.source] += 1
        fitz_counts[str(rec.fitzpatrick)] += 1
        clusters.add(rec.identity_cluster)
        if rec.is_12mp:
            n_12mp += 1

    distractors_by_id: dict[str, dict[str, Any]] = {}
    cat_counts: Counter[str] = Counter()
    for raw in distractors_raw:
        rec = validate_distractor_record(raw, data_root=data_root, check_files=True)
        if rec.id in distractors_by_id:
            raise ValueError(f"Duplicate distractor id: {rec.id}")
        distractors_by_id[rec.id] = raw
        cat_counts[rec.category] += 1

    splits = validate_splits(splits_raw)

    # Check ID existence & zero overlap across all 7 split buckets
    buckets: dict[str, list[str]] = {
        "stage1_train": splits.stage1_train,
        "stage1_val": splits.stage1_val,
        "stage2_train": splits.stage2_train,
        "stage2_val": splits.stage2_val,
        "stage3_train": splits.stage3_train,
        "stage3_12mp": splits.stage3_12mp,
        "phase5_test_identities": [
            pid for plist in splits.phase5_test_identities.values() for pid in plist
        ],
    }

    for pid in splits.stage3_12mp:
        if pid not in portraits_by_id:
            raise ValueError(f"Unknown portrait id {pid} in stage3_12mp")
        if not portraits_by_id[pid]["is_12mp"]:
            raise ValueError(f"Portrait {pid} in stage3_12mp is not marked is_12mp=True")

    for bname, plist in buckets.items():
        if not plist:
            raise ValueError(f"Split bucket {bname!r} must not be empty")

    for cid_str, plist in splits.phase5_test_identities.items():
        if not synthetic_smoke and not (5 <= len(plist) <= 10):
            raise ValueError(
                f"Phase 5 cluster {cid_str} must have 5-10 photos, got {len(plist)}"
            )
        if synthetic_smoke and len(plist) < 2:
            raise ValueError(
                f"Smoke Phase 5 cluster {cid_str} must have >= 2 photos, got {len(plist)}"
            )
        for pid in plist:
            if pid not in portraits_by_id:
                raise ValueError(f"Unknown portrait id {pid} in phase5_test_identities")
            if str(portraits_by_id[pid]["identity_cluster"]) != cid_str:
                raise ValueError(
                    f"Phase 5 portrait {pid} has cluster {portraits_by_id[pid]['identity_cluster']} != key {cid_str}"
                )

    bucket_names = list(buckets.keys())
    for i, bname in enumerate(bucket_names):
        for pid in buckets[bname]:
            if pid not in portraits_by_id:
                raise ValueError(f"Unknown portrait id {pid} in split {bname}")
        if len(set(buckets[bname])) != len(buckets[bname]):
            raise ValueError(f"Duplicate portrait IDs inside split {bname}")

    for i in range(len(bucket_names)):
        for j in range(i + 1, len(bucket_names)):
            b1, b2 = bucket_names[i], bucket_names[j]
            s1, s2 = set(buckets[b1]), set(buckets[b2])
            if s1 & s2:
                raise ValueError(f"Portrait ID overlap between {b1} and {b2}")
            c1 = {portraits_by_id[p]["identity_cluster"] for p in s1}
            c2 = {portraits_by_id[p]["identity_cluster"] for p in s2}
            if c1 & c2:
                raise ValueError(f"Identity cluster overlap between {b1} and {b2}: {c1 & c2}")

    # Stage 2 FFHQ/FairFace ratio check (when both sources appear)
    s2_all = splits.stage2_train + splits.stage2_val
    s2_ffhq = sum(1 for p in s2_all if portraits_by_id[p]["source"] == "ffhq")
    s2_fair = sum(1 for p in s2_all if portraits_by_id[p]["source"] == "fairface")
    s2_ffhq_ratio = (s2_ffhq / len(s2_all)) if s2_all else 0.0

    if not synthetic_smoke:
        if len(splits.phase5_test_identities) < 200:
            raise ValueError(
                f"Real mode requires >= 200 phase5_test_identities, got {len(splits.phase5_test_identities)}"
            )
        if len(splits.stage3_12mp) < 200:
            raise ValueError(f"Real mode requires >= 200 stage3_12mp, got {len(splits.stage3_12mp)}")
        if len(splits.stage1_train) != 400 or len(splits.stage1_val) != 100:
            raise ValueError(
                f"Real mode requires stage1 400/100, got {len(splits.stage1_train)}/{len(splits.stage1_val)}"
            )
        if not (8075 <= len(splits.stage2_train) <= 8500) or not (1425 <= len(splits.stage2_val) <= 1500):
            raise ValueError(
                f"Real mode requires stage2 ~8500/1500, got {len(splits.stage2_train)}/{len(splits.stage2_val)}"
            )
        if abs(s2_ffhq_ratio - 0.60) > 0.02:
            raise ValueError(f"Stage 2 FFHQ ratio must be 0.60 +/- 0.02, got {s2_ffhq_ratio:.4f}")
        if not (30_000 <= len(splits.stage3_train) <= 70_000):
            raise ValueError(
                f"Real mode requires 30k-70k stage3_train, got {len(splits.stage3_train)}"
            )
    else:
        if s2_ffhq <= 0 or s2_fair <= 0:
            raise ValueError(
                f"Smoke Stage 2 must include both FFHQ and FairFace portraits, got ffhq={s2_ffhq}, fairface={s2_fair}"
            )
        if abs(s2_ffhq_ratio - 0.60) > 0.10:
            raise ValueError(
                f"Smoke Stage 2 FFHQ ratio must be ~0.60 +/- 0.10, got {s2_ffhq_ratio:.4f}"
            )

    # Validate target_index.jsonl
    indexed_ids: set[str] = set()
    all_cos: list[float] = []
    for raw in targets_raw:
        trec = validate_target_index_record(raw, min_cosine=luma_cos_threshold)
        if trec.portrait_id not in portraits_by_id:
            raise ValueError(f"Unknown portrait_id in target_index: {trec.portrait_id}")
        if trec.phantom_p_u_id not in portraits_by_id:
            raise ValueError(f"Unknown phantom_p_u_id in target_index: {trec.phantom_p_u_id}")
        if (
            portraits_by_id[trec.phantom_p_u_id]["identity_cluster"]
            == portraits_by_id[trec.portrait_id]["identity_cluster"]
        ):
            raise ValueError(
                f"Phantom P_u {trec.phantom_p_u_id} shares identity_cluster with {trec.portrait_id}"
            )
        for did in trec.t_sem_ids:
            if did not in distractors_by_id:
                raise ValueError(f"Unknown distractor {did} in target_index for {trec.portrait_id}")
        indexed_ids.add(trec.portrait_id)
        all_cos.extend(trec.t_sem_cosines)

    if indexed_ids != set(portraits_by_id.keys()):
        raise ValueError(
            f"target_index.jsonl covers {len(indexed_ids)} portraits vs {len(portraits_by_id)} in portraits_master.jsonl"
        )

    return {
        "synthetic_smoke": bool(synthetic_smoke),
        "portraits": {
            "total": len(portraits_by_id),
            "by_source": dict(sorted(source_counts.items())),
            "by_fitzpatrick": dict(sorted(fitz_counts.items())),
            "is_12mp_count": n_12mp,
            "total_clusters": len(clusters),
        },
        "distractors": {
            "total": len(distractors_by_id),
            "by_category": dict(sorted(cat_counts.items())),
        },
        "splits": {
            "stage1_train": len(splits.stage1_train),
            "stage1_val": len(splits.stage1_val),
            "stage2_train": len(splits.stage2_train),
            "stage2_val": len(splits.stage2_val),
            "stage3_train": len(splits.stage3_train),
            "stage3_12mp": len(splits.stage3_12mp),
            "phase5_clusters": len(splits.phase5_test_identities),
            "phase5_portraits": len(buckets["phase5_test_identities"]),
            "stage2_ffhq_ratio": round(s2_ffhq_ratio, 4),
            "stage2_fairface_count": s2_fair,
        },
        "target_index": {
            "total_indexed": len(targets_raw),
            "luma_cos_threshold": luma_cos_threshold,
            "cos_min": min(all_cos) if all_cos else None,
            "cos_median": round(statistics.median(all_cos), 6) if all_cos else None,
            "cos_max": max(all_cos) if all_cos else None,
        },
        "cos_threshold": cos_threshold,
    }


def _print_summary_table(summary: dict[str, Any], step_timings: dict[str, float]) -> None:
    p = summary["portraits"]
    d = summary["distractors"]
    s = summary["splits"]
    ti = summary["target_index"]
    print("\n=== Cloak Dataset Pipeline Summary ===")
    print(f"Portraits total     : {p['total']} (clusters={p['total_clusters']}, 12MP={p['is_12mp_count']})")
    print(f"  By source         : {p['by_source']}")
    print(f"  By Fitzpatrick    : {p['by_fitzpatrick']}")
    print(f"Distractors total   : {d['total']}")
    print(f"  By category       : {d['by_category']}")
    print(
        f"Splits              : S1({s['stage1_train']}/{s['stage1_val']}), "
        f"S2({s['stage2_train']}/{s['stage2_val']}, ffhq={s['stage2_ffhq_ratio']:.2%}), "
        f"S3({s['stage3_train']}, 12MP={s['stage3_12mp']}), "
        f"Phase5({s['phase5_clusters']} clusters / {s['phase5_portraits']} imgs)"
    )
    print(
        f"Target Index        : {ti['total_indexed']} portraits "
        f"(T_sem cos min={ti['cos_min']}, median={ti['cos_median']}, max={ti['cos_max']})"
    )
    if step_timings:
        fmt = ", ".join(f"{k}={v:.2f}s" for k, v in step_timings.items())
        print(f"Step Timings        : {fmt}")
    print("======================================\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete Cloak dataset curation pipeline end-to-end."
    )
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--steps",
        type=str,
        default="all",
        help="Comma-separated steps from {portraits,distractors,cluster,index} or 'all'.",
    )
    parser.add_argument("--sources", nargs="+", default=["all"])
    parser.add_argument("--target-per-category", type=int, default=800)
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
    parser.add_argument("--cos-threshold", type=float, default=0.45)
    parser.add_argument("--luma-cos-threshold", type=float, default=0.60)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--master-key-hex", type=str, default=None)
    parser.add_argument("--master-seed", type=str, default="aegis-triad-v5.1-dataset-index")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--smoke-scale", type=float, default=1.0)
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = args.data_root.resolve()
    summary_path = (
        args.summary_json
        if args.summary_json is not None
        else data_root / "manifests" / "pipeline_summary.json"
    )

    if not args.synthetic_smoke:
        if args.detector == "synthetic_smoke":
            raise ValueError("--detector synthetic_smoke requires --synthetic-smoke.")
        if args.embedding_backend == "synthetic_smoke":
            raise ValueError("--embedding-backend synthetic_smoke requires --synthetic-smoke.")

    step_timings: dict[str, float] = {}

    if not args.validate_only:
        if args.steps == "all":
            steps = ["portraits", "distractors", "cluster", "index"]
        else:
            steps = [s.strip() for s in args.steps.split(",") if s.strip()]

        if args.skip_download:
            steps = [s for s in steps if s not in ("portraits", "distractors")]

        if "portraits" in steps:
            t0 = time.perf_counter()
            p_argv = [
                "--data-root",
                str(data_root),
                "--sources",
                *args.sources,
                "--resume" if args.resume else "--no-resume",
            ]
            if args.synthetic_smoke:
                p_argv.extend(["--synthetic-smoke", "--smoke-scale", str(args.smoke_scale)])
            rc = download_portraits.main(p_argv)
            if rc != 0:
                return rc
            step_timings["portraits"] = round(time.perf_counter() - t0, 3)

        if "distractors" in steps:
            t0 = time.perf_counter()
            d_argv = [
                "--data-root",
                str(data_root),
                "--target-per-category",
                str(args.target_per_category),
                "--resume" if args.resume else "--no-resume",
            ]
            if args.synthetic_smoke:
                d_argv.append("--synthetic-smoke")
            rc = download_distractors.main(d_argv)
            if rc != 0:
                return rc
            step_timings["distractors"] = round(time.perf_counter() - t0, 3)

        if "cluster" in steps:
            t0 = time.perf_counter()
            c_argv = [
                "--data-root",
                str(data_root),
                "--detector",
                args.detector,
                "--cos-threshold",
                str(args.cos_threshold),
            ]
            if args.embedding_backend is not None:
                c_argv.extend(["--embedding-backend", args.embedding_backend])
            if args.resume:
                c_argv.append("--resume")
            if args.synthetic_smoke:
                c_argv.extend(["--synthetic-smoke", "--smoke-scale", str(args.smoke_scale)])
            rc = cluster_and_split.main(c_argv)
            if rc != 0:
                return rc
            step_timings["cluster"] = round(time.perf_counter() - t0, 3)

        if "index" in steps:
            t0 = time.perf_counter()
            i_argv = [
                "--data-root",
                str(data_root),
                "--luma-cos-threshold",
                str(args.luma_cos_threshold),
                "--top-k",
                str(args.top_k),
                "--master-seed",
                args.master_seed,
            ]
            if args.master_key_hex:
                i_argv.extend(["--master-key-hex", args.master_key_hex])
            rc = index_targets.main(i_argv)
            if rc != 0:
                return rc
            step_timings["index"] = round(time.perf_counter() - t0, 3)

    summary = validate_all_manifests(
        data_root,
        synthetic_smoke=args.synthetic_smoke,
        cos_threshold=args.cos_threshold,
        luma_cos_threshold=args.luma_cos_threshold,
    )
    summary["step_timings_s"] = step_timings
    atomic_write_json(summary_path, summary)
    _print_summary_table(summary, step_timings)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
