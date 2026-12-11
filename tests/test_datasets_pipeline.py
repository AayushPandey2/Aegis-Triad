"""Tests for the M3 Cloak dataset gathering, curation, clustering, and indexing pipeline."""

from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from cloak.color import BT709_WEIGHTS
from cloak.crypto_keying import hkdf_sha256
from cloak.portraits import generate_fitzpatrick_portrait
from scripts.datasets import cluster_and_split, download_distractors, download_portraits, index_targets, run_all
from scripts.datasets.common import (
    DISTRACTOR_RECORD_KEYS,
    PORTRAIT_RECORD_KEYS,
    SPLITS_KEYS,
    TARGET_INDEX_KEYS,
    FaceDetector,
    compute_luma_16x16,
    load_json,
    load_jsonl,
    sanitize_to_srgb_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestDatasetsPipeline(unittest.TestCase):
    def test_refuse_synthetic_backend_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            with self.assertRaises(ValueError):
                cluster_and_split.main(
                    ["--data-root", str(tmp), "--embedding-backend", "synthetic_smoke"]
                )
            with self.assertRaises(ValueError):
                cluster_and_split.main(
                    ["--data-root", str(tmp), "--detector", "synthetic_smoke"]
                )
            with self.assertRaises(ValueError):
                run_all.main(
                    ["--data-root", str(tmp), "--embedding-backend", "synthetic_smoke"]
                )
            with self.assertRaises(ValueError):
                run_all.main(
                    ["--data-root", str(tmp), "--detector", "synthetic_smoke"]
                )

            # Prepare a minimal raw manifest and verify real mode refuses to fall back silently
            raw_dir = tmp / "portraits" / "raw" / "ffhq"
            raw_dir.mkdir(parents=True, exist_ok=True)
            img_path = raw_dir / "ffhq_00000.png"
            Image.fromarray(np.full((128, 128, 3), 120, dtype=np.uint8), mode="RGB").save(img_path)
            manifests = tmp / "manifests"
            manifests.mkdir(parents=True, exist_ok=True)
            (manifests / "portraits_raw.jsonl").write_text(
                json.dumps(
                    {
                        "id": "ffhq_00000",
                        "source": "ffhq",
                        "path": "portraits/raw/ffhq/ffhq_00000.png",
                        "aligned_512_path": "portraits/aligned_512/ffhq/ffhq_00000.png",
                        "fitzpatrick": 2,
                        "identity_cluster": -1,
                        "is_12mp": False,
                        "bbox": [10.0, 10.0, 100.0, 110.0],
                        "landmarks": [[30, 40], [70, 40], [50, 60], [35, 85], [65, 85]],
                        "mask_path": None,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            blocked_mods = {
                "insightface": None,
                "insightface.app": None,
                "onnxruntime": None,
                "facenet_pytorch": None,
                "transformers": None,
                "torch": None,
            }
            with mock.patch.dict(sys.modules, blocked_mods):
                with self.assertRaises(RuntimeError):
                    cluster_and_split.main(
                        ["--data-root", str(tmp), "--embedding-backend", "arcface"]
                    )
                det = FaceDetector(backend="auto", allow_heuristic=False)
                with self.assertRaises(RuntimeError):
                    det.detect(Image.new("RGB", (128, 128), (120, 110, 100)))

    def test_cosine_045_clustering_threshold_and_transitivity(self) -> None:
        # Construct 5 unit vectors in R^5:
        # cos(e0, e1) = 0.46 > 0.45 -> merge
        # cos(e1, e2) = 0.46 > 0.45 and cos(e0, e2) = 0.0 < 0.45 -> transitive merge
        # cos(e0, e3) = 0.44 < 0.45, cos(e1, e3) = 0.2024 -> separate
        # cos(e0, e4) = 0.45 (exact boundary; strict > 0.45 must NOT merge)
        e0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        s1 = float(np.sqrt(1.0 - 0.46**2))
        e1 = np.array([0.46, s1, 0.0, 0.0, 0.0], dtype=np.float32)
        c2_y = 0.46 / s1
        e2 = np.array([0.0, c2_y, float(np.sqrt(1.0 - c2_y**2)), 0.0, 0.0], dtype=np.float32)
        e3 = np.array([0.44, 0.0, 0.0, float(np.sqrt(1.0 - 0.44**2)), 0.0], dtype=np.float32)
        e4 = np.array([0.45, 0.0, 0.0, 0.0, float(np.sqrt(1.0 - 0.45**2))], dtype=np.float32)

        emb = np.stack([e0, e1, e2, e3, e4], axis=0)
        pids = ["p0", "p1", "p2", "p3", "p4"]
        cluster_of_idx, clusters_by_id = cluster_and_split.cluster_embeddings(
            emb, pids, cos_threshold=0.45, method="connected_components"
        )

        self.assertEqual(len(clusters_by_id), 3)
        self.assertEqual(cluster_of_idx[0], cluster_of_idx[1])
        self.assertEqual(cluster_of_idx[1], cluster_of_idx[2])
        self.assertNotEqual(cluster_of_idx[0], cluster_of_idx[3])
        self.assertNotEqual(cluster_of_idx[0], cluster_of_idx[4])
        self.assertNotEqual(cluster_of_idx[3], cluster_of_idx[4])

        # Verify zero inter-cluster pairs exceed 0.45
        sim = emb @ emb.T
        for i in range(5):
            for j in range(i + 1, 5):
                if cluster_of_idx[i] != cluster_of_idx[j]:
                    self.assertLessEqual(float(sim[i, j]), 0.45 + 1e-6)

    def test_splits_disjoint_and_ratios_and_12mp_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            rc = download_portraits.main(
                ["--data-root", str(tmp), "--synthetic-smoke"]
            )
            self.assertEqual(rc, 0)

            # Corrupt is_12mp on one 512x512 portrait in portraits_raw.jsonl to confirm
            # cluster_and_split validates actual image pixel count rather than trusting metadata.
            raw_manifest = tmp / "manifests" / "portraits_raw.jsonl"
            raw_rows = load_jsonl(raw_manifest)
            for row in raw_rows:
                if row["source"] == "ffhq":
                    row["is_12mp"] = True
                    corrupted_id = row["id"]
                    break
            else:
                self.fail("Expected at least one ffhq record")
            raw_manifest.write_text(
                "\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8"
            )

            rc = cluster_and_split.main(
                ["--data-root", str(tmp), "--synthetic-smoke"]
            )
            self.assertEqual(rc, 0)

            master_rows = load_jsonl(tmp / "manifests" / "portraits_master.jsonl")
            by_id = {r["id"]: r for r in master_rows}
            self.assertFalse(by_id[corrupted_id]["is_12mp"])

            # Verify strict schema keys on every record
            for r in master_rows:
                self.assertEqual(set(r.keys()), PORTRAIT_RECORD_KEYS)
                self.assertGreaterEqual(r["identity_cluster"], 0)
                if r["source"] == "raw12mp":
                    self.assertTrue(r["is_12mp"])
                    with Image.open(tmp / r["path"]) as im_raw:
                        self.assertGreaterEqual(im_raw.size[0] * im_raw.size[1], 12_000_000)
                else:
                    self.assertFalse(r["is_12mp"])

            splits = load_json(tmp / "manifests" / "splits.json")
            self.assertEqual(set(splits.keys()), SPLITS_KEYS)

            buckets = {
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
            for name, pids in buckets.items():
                self.assertGreater(len(pids), 0, f"Split {name} must not be empty")

            names = list(buckets.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    b1, b2 = names[i], names[j]
                    self.assertFalse(buckets[b1] & buckets[b2])
                    c1 = {by_id[p]["identity_cluster"] for p in buckets[b1]}
                    c2 = {by_id[p]["identity_cluster"] for p in buckets[b2]}
                    self.assertFalse(c1 & c2)

            for cid_str, plist in splits["phase5_test_identities"].items():
                self.assertGreaterEqual(len(plist), 5)
                self.assertLessEqual(len(plist), 10)
                for pid in plist:
                    self.assertEqual(str(by_id[pid]["identity_cluster"]), cid_str)

            s2_all = splits["stage2_train"] + splits["stage2_val"]
            ffhq_frac = sum(1 for p in s2_all if by_id[p]["source"] == "ffhq") / len(s2_all)
            self.assertAlmostEqual(ffhq_frac, 0.60, delta=0.02)

            for pid in splits["stage3_12mp"]:
                self.assertTrue(by_id[pid]["is_12mp"])

    def test_compute_luma_16x16_bt709_and_image_sanitization(self) -> None:
        # Exact BT.709 32x32 block average parity check
        rng = np.random.default_rng(42)
        arr_u8 = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        im = Image.fromarray(arr_u8, mode="RGB")
        got = np.asarray(compute_luma_16x16(im), dtype=np.float64)
        self.assertEqual(got.shape, (256,))
        expected_y = (arr_u8.astype(np.float64) / 255.0) @ BT709_WEIGHTS
        expected_grid = expected_y.reshape(16, 32, 16, 32).mean(axis=(1, 3)).reshape(256)
        np.testing.assert_allclose(got, expected_grid, atol=1e-6)

        # Non-512 image resize path
        im_small = Image.fromarray(arr_u8[:256, :256], mode="RGB")
        got_small = compute_luma_16x16(im_small)
        self.assertEqual(len(got_small), 256)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in got_small))

        # EXIF orientation=6 transpose + RGBA alpha compositing + constant image rejection
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            grad = np.zeros((80, 120, 3), dtype=np.uint8)
            grad[:, :, 0] = np.arange(120, dtype=np.uint8)[None, :]
            grad[:, :, 1] = np.arange(80, dtype=np.uint8)[:, None]
            exif = Image.Exif()
            exif[274] = 6  # Rotate 90 CW -> display size becomes (80, 120)
            exif_path = tmp / "oriented.jpg"
            Image.fromarray(grad, mode="RGB").save(exif_path, format="JPEG", exif=exif.tobytes())
            clean = sanitize_to_srgb_image(exif_path, min_side=64)
            self.assertEqual(clean.size, (80, 120))
            self.assertEqual(clean.mode, "RGB")
            self.assertEqual(len(clean.getexif()), 0)

            rgba = np.zeros((96, 96, 4), dtype=np.uint8)
            rgba[:, :, :3] = 40
            rgba[:, :48, 3] = 255
            rgba[:, 48:, 3] = 0
            rgba_path = tmp / "alpha.png"
            Image.fromarray(rgba, mode="RGBA").save(rgba_path)
            clean_rgba = sanitize_to_srgb_image(rgba_path, min_side=64)
            self.assertEqual(clean_rgba.mode, "RGB")
            arr_out = np.asarray(clean_rgba)
            self.assertGreater(int(arr_out[48, 72, 0]), 240)  # White background where alpha=0

            const_path = tmp / "const.png"
            Image.fromarray(np.full((96, 96, 3), 128, dtype=np.uint8), mode="RGB").save(const_path)
            with self.assertRaises(ValueError):
                sanitize_to_srgb_image(const_path, min_side=64)

    def test_index_targets_luma_cosine_threshold_and_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            (tmp / "manifests").mkdir(parents=True, exist_ok=True)
            (tmp / "portraits" / "aligned_512" / "ffhq").mkdir(parents=True, exist_ok=True)
            (tmp / "distractors" / "512" / "dtd").mkdir(parents=True, exist_ok=True)

            # Create two portraits with distinct identity_clusters
            syn1 = generate_fitzpatrick_portrait(2, 0, size=512)
            syn2 = generate_fitzpatrick_portrait(5, 0, size=512)
            p1_u8 = np.clip(np.rint(syn1.srgb * 255.0), 0, 255).astype(np.uint8)
            p2_u8 = np.clip(np.rint(syn2.srgb * 255.0), 0, 255).astype(np.uint8)
            p1_path = tmp / "portraits" / "aligned_512" / "ffhq" / "p1.png"
            p2_path = tmp / "portraits" / "aligned_512" / "ffhq" / "p2.png"
            Image.fromarray(p1_u8, mode="RGB").save(p1_path)
            Image.fromarray(p2_u8, mode="RGB").save(p2_path)

            portraits = [
                {
                    "id": "p1",
                    "source": "ffhq",
                    "path": "portraits/aligned_512/ffhq/p1.png",
                    "aligned_512_path": "portraits/aligned_512/ffhq/p1.png",
                    "fitzpatrick": 2,
                    "identity_cluster": 0,
                    "is_12mp": False,
                    "bbox": [100.0, 80.0, 412.0, 440.0],
                    "landmarks": [[200, 200], [310, 200], [256, 260], [210, 320], [300, 320]],
                    "mask_path": None,
                },
                {
                    "id": "p2",
                    "source": "ffhq",
                    "path": "portraits/aligned_512/ffhq/p2.png",
                    "aligned_512_path": "portraits/aligned_512/ffhq/p2.png",
                    "fitzpatrick": 5,
                    "identity_cluster": 1,
                    "is_12mp": False,
                    "bbox": [100.0, 80.0, 412.0, 440.0],
                    "landmarks": [[200, 200], [310, 200], [256, 260], [210, 320], [300, 320]],
                    "mask_path": None,
                },
            ]
            (tmp / "manifests" / "portraits_master.jsonl").write_text(
                "\n".join(json.dumps(r) for r in portraits) + "\n", encoding="utf-8"
            )

            # Edge case A: 3 distractors with cos > 0.60 (bright top-half / portrait-like),
            # and 10 orthogonal/low-cosine distractors (cos <= 0.60) using checkerboard/inverted luma.
            # Actually construct exact 512x512 RGB images whose 16x16 luma has known high vs low cosine.
            distractors = []
            for k in range(3):
                # Identical silhouette to p1 blended with slight tint -> cos > 0.90
                d_arr = np.clip(p1_u8.astype(np.float32) * (0.95 - 0.05 * k), 0, 255).astype(np.uint8)
                dp = tmp / "distractors" / "512" / "dtd" / f"good_{k}.png"
                Image.fromarray(d_arr, mode="RGB").save(dp)
                distractors.append(
                    {
                        "id": f"good_{k}",
                        "category": "dtd",
                        "path_512": f"distractors/512/dtd/good_{k}.png",
                        "luma_16x16": compute_luma_16x16(dp),
                    }
                )
            for k in range(10):
                # Put all luminance in a single corner 32x32 block -> cos ~ 1/16 << 0.60
                d_arr = np.zeros((512, 512, 3), dtype=np.uint8)
                r0 = (k % 4) * 32
                c0 = (k // 4) * 32
                d_arr[r0 : r0 + 32, c0 : c0 + 32] = 255
                dp = tmp / "distractors" / "512" / "dtd" / f"bad_{k}.png"
                Image.fromarray(d_arr, mode="RGB").save(dp)
                distractors.append(
                    {
                        "id": f"bad_{k}",
                        "category": "dtd",
                        "path_512": f"distractors/512/dtd/bad_{k}.png",
                        "luma_16x16": compute_luma_16x16(dp),
                    }
                )

            (tmp / "manifests" / "distractors_master.jsonl").write_text(
                "\n".join(json.dumps(r) for r in distractors) + "\n", encoding="utf-8"
            )

            rc = index_targets.main(["--data-root", str(tmp)])
            self.assertEqual(rc, 0)
            idx_rows = load_jsonl(tmp / "manifests" / "target_index.jsonl")
            self.assertEqual(len(idx_rows), 2)
            for rec in idx_rows:
                self.assertEqual(set(rec.keys()), TARGET_INDEX_KEYS)
                self.assertEqual(len(rec["t_sem_ids"]), 3)
                self.assertTrue(all(c > 0.60 for c in rec["t_sem_cosines"]))
                self.assertTrue(all(tid.startswith("good_") for tid in rec["t_sem_ids"]))

            # Edge case C: --strict-top-k fails when < 10 qualifying targets exist
            with self.assertRaises(RuntimeError):
                index_targets.main(["--data-root", str(tmp), "--strict-top-k"])

            # Edge case B: 0 distractors > 0.60 fails cleanly
            bad_only = [d for d in distractors if d["id"].startswith("bad_")]
            (tmp / "manifests" / "distractors_master.jsonl").write_text(
                "\n".join(json.dumps(r) for r in bad_only) + "\n", encoding="utf-8"
            )
            with self.assertRaises(RuntimeError):
                index_targets.main(["--data-root", str(tmp)])

    def test_key_hex_and_phantom_p_u_determinism_and_phase5_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            self.assertEqual(
                download_portraits.main(["--data-root", str(tmp), "--synthetic-smoke"]), 0
            )
            self.assertEqual(
                download_distractors.main(["--data-root", str(tmp), "--synthetic-smoke"]), 0
            )
            self.assertEqual(
                cluster_and_split.main(["--data-root", str(tmp), "--synthetic-smoke"]), 0
            )

            master_key_hex = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"
            self.assertEqual(
                index_targets.main(["--data-root", str(tmp), "--master-key-hex", master_key_hex]),
                0,
            )
            first_bytes = (tmp / "manifests" / "target_index.jsonl").read_bytes()

            self.assertEqual(
                index_targets.main(["--data-root", str(tmp), "--master-key-hex", master_key_hex]),
                0,
            )
            second_bytes = (tmp / "manifests" / "target_index.jsonl").read_bytes()
            self.assertEqual(first_bytes, second_bytes)

            portraits = {r["id"]: r for r in load_jsonl(tmp / "manifests" / "portraits_master.jsonl")}
            splits = load_json(tmp / "manifests" / "splits.json")
            p5_ids = {pid for plist in splits["phase5_test_identities"].values() for pid in plist}
            p5_clusters = {portraits[pid]["identity_cluster"] for pid in p5_ids}

            master_ikm = bytes.fromhex(master_key_hex)
            for rec in load_jsonl(tmp / "manifests" / "target_index.jsonl"):
                pid = rec["portrait_id"]
                pu = rec["phantom_p_u_id"]
                expected_key = hkdf_sha256(
                    master_ikm,
                    32,
                    salt=pid.encode("utf-8"),
                    info=b"aegis-triad:v5.1:portrait-key",
                ).hex()
                self.assertEqual(rec["key_hex"], expected_key)
                self.assertNotEqual(pu, pid)
                self.assertNotEqual(
                    portraits[pu]["identity_cluster"],
                    portraits[pid]["identity_cluster"],
                )
                if portraits[pid]["identity_cluster"] not in p5_clusters:
                    self.assertNotIn(pu, p5_ids)
                else:
                    self.assertIn(pu, p5_ids)

    def test_dual_invocation_guard(self) -> None:
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        scripts_to_check = (
            "download_portraits",
            "download_distractors",
            "cluster_and_split",
            "index_targets",
            "run_all",
        )
        for mod in scripts_to_check:
            p1 = subprocess.run(
                [sys.executable, f"scripts/datasets/{mod}.py", "--help"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, f"Direct invocation failed for {mod}: {p1.stderr}")

            p2 = subprocess.run(
                [sys.executable, "-m", f"scripts.datasets.{mod}", "--help"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, f"Module invocation failed for {mod}: {p2.stderr}")

    def test_run_all_synthetic_smoke_and_resume_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            self.assertEqual(
                run_all.main(["--data-root", str(tmp), "--synthetic-smoke"]), 0
            )
            summary1 = run_all.validate_all_manifests(tmp, synthetic_smoke=True)
            self.assertEqual(summary1["portraits"]["is_12mp_count"], 6)
            self.assertEqual(summary1["distractors"]["total"], 30)
            self.assertEqual(summary1["target_index"]["total_indexed"], summary1["portraits"]["total"])
            self.assertGreater(summary1["target_index"]["cos_min"], 0.60)
            self.assertTrue((tmp / "manifests" / "portraits_raw.jsonl").is_file())
            self.assertTrue((tmp / "manifests" / "pipeline_summary.json").is_file())

            # --validate-only must succeed
            self.assertEqual(
                run_all.main(["--data-root", str(tmp), "--validate-only", "--synthetic-smoke"]),
                0,
            )

            # --resume must be deterministic and preserve counts/splits
            splits_before = (tmp / "manifests" / "splits.json").read_bytes()
            target_before = (tmp / "manifests" / "target_index.jsonl").read_bytes()
            self.assertEqual(
                run_all.main(["--data-root", str(tmp), "--synthetic-smoke", "--resume"]), 0
            )
            self.assertEqual((tmp / "manifests" / "splits.json").read_bytes(), splits_before)
            self.assertEqual((tmp / "manifests" / "target_index.jsonl").read_bytes(), target_before)

    def test_segformer_detector_real_mode_mocked(self) -> None:
        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self.arr = np.asarray(arr)

            def to(self, _dev: str) -> "_FakeTensor":
                return self

            def cpu(self) -> "_FakeTensor":
                return self

            def numpy(self) -> np.ndarray:
                return self.arr

            def argmax(self, dim: int = 1) -> "_FakeTensor":
                return _FakeTensor(np.argmax(self.arr, axis=dim))

            def __getitem__(self, item: object) -> "_FakeTensor":
                return _FakeTensor(self.arr[item])

        class _FakeModelOutput:
            def __init__(self, logits: _FakeTensor) -> None:
                self.logits = logits

        def _fake_interpolate(
            logits: _FakeTensor,
            size: tuple[int, int],
            mode: str = "bilinear",
            align_corners: bool = False,
        ) -> _FakeTensor:
            del mode, align_corners
            arr = logits.arr
            b, c, h0, w0 = arr.shape
            h1, w1 = size
            yi = np.clip((np.arange(h1) * h0) // h1, 0, h0 - 1)
            xi = np.clip((np.arange(w1) * w0) // w1, 0, w0 - 1)
            out = arr[:, :, yi[:, None], xi[None, :]]
            return _FakeTensor(out)

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.no_grad = contextlib.nullcontext
        fake_torch.from_numpy = lambda arr: _FakeTensor(arr)
        fake_torch.nn = types.SimpleNamespace(
            functional=types.SimpleNamespace(interpolate=_fake_interpolate)
        )

        class _FakeSegProcessor:
            @classmethod
            def from_pretrained(cls, _ref: str) -> "_FakeSegProcessor":
                return cls()

            def __call__(self, images: Image.Image, return_tensors: str = "pt") -> dict[str, _FakeTensor]:
                del return_tensors
                arr = np.asarray(images.convert("RGB"), dtype=np.float32)
                return {"pixel_values": _FakeTensor(arr[None, ...])}

        class _FakeSegModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(
                    id2label={
                        0: "background",
                        1: "skin",
                        2: "nose",
                        4: "l_eye",
                        5: "r_eye",
                        10: "mouth",
                    }
                )

            @classmethod
            def from_pretrained(cls, _ref: str) -> "_FakeSegModel":
                return cls()

            def to(self, _dev: str) -> "_FakeSegModel":
                return self

            def eval(self) -> "_FakeSegModel":
                return self

            def __call__(self, pixel_values: _FakeTensor, **_kw: object) -> _FakeModelOutput:
                # Build synthetic 64x64 CelebAMask-HQ semantic logits matching the portrait ellipse
                h, w = 64, 64
                logits = np.full((1, 19, h, w), -5.0, dtype=np.float32)
                logits[0, 0, :, :] = 1.0  # background
                yy, xx = np.mgrid[0:h, 0:w]
                skin = ((yy - 32.0) / 20.0) ** 2 + ((xx - 32.0) / 16.0) ** 2 <= 1.0
                logits[0, 1, skin] = 5.0
                logits[0, 4, 23:27, 23:27] = 8.0  # l_eye
                logits[0, 5, 23:27, 37:41] = 8.0  # r_eye
                logits[0, 2, 30:36, 30:34] = 8.0  # nose
                logits[0, 10, 40:44, 26:38] = 8.0  # mouth
                del pixel_values
                return _FakeModelOutput(_FakeTensor(logits))

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.SegformerImageProcessor = _FakeSegProcessor
        fake_transformers.SegformerForSemanticSegmentation = _FakeSegModel

        class _FakeInceptionResnetV1:
            def __init__(self, pretrained: str = "vggface2") -> None:
                del pretrained

            def eval(self) -> "_FakeInceptionResnetV1":
                return self

            def to(self, _dev: str) -> "_FakeInceptionResnetV1":
                return self

            def __call__(self, tensor: _FakeTensor) -> _FakeTensor:
                # Deterministic embedding per image mean color so distinct portraits stay separated
                # while identical images cluster together
                arr = tensor.arr[0]
                ch_means = np.mean(arr, axis=(1, 2))
                rng_seed = int(abs(float(np.sum(ch_means)) * 1000.0)) % (2**31 - 1)
                vec = np.random.default_rng(rng_seed).normal(size=(1, 512)).astype(np.float32)
                return _FakeTensor(vec)

        fake_facenet = types.ModuleType("facenet_pytorch")
        fake_facenet.InceptionResnetV1 = _FakeInceptionResnetV1
        # Deliberately omit MTCNN so SegFormer must derive bbox & 5-point landmarks itself

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            manifests = tmp / "manifests"
            manifests.mkdir(parents=True, exist_ok=True)

            # Create 10 raw portraits WITHOUT bbox/landmarks so SegFormer derivation is exercised
            # (2 identical celebahq for Phase 5, 1 raw12mp, 3 ffhq, 3 fairface, 1 celebahq)
            raw_rows: list[dict[str, object]] = []
            specs = [
                ("celebahq_00000", "celebahq", 2, 0, False),
                ("celebahq_00001", "celebahq", 2, 0, False),  # identical -> merges for Phase 5
                ("celebahq_00002", "celebahq", 4, 1, False),
                ("ffhq_00000", "ffhq", 1, 0, False),
                ("ffhq_00001", "ffhq", 3, 1, False),
                ("ffhq_00002", "ffhq", 5, 2, False),
                ("fairface_00000", "fairface", 2, 1, False),
                ("fairface_00001", "fairface", 4, 2, False),
                ("fairface_00002", "fairface", 6, 3, False),
                ("raw12mp_00000", "raw12mp", 3, 0, True),
            ]
            for idx, (pid, src, ftype, var, is_12mp) in enumerate(specs):
                raw_dir = tmp / "portraits" / "raw" / src
                raw_dir.mkdir(parents=True, exist_ok=True)
                syn = generate_fitzpatrick_portrait(ftype, var, size=128)
                u8 = np.clip(np.rint(syn.srgb * 255.0), 0, 255).astype(np.uint8)
                # Shift background tint per distinct identity so fake FaceNet embeds uniquely
                if pid != "celebahq_00001":
                    u8[0:4, 0:4, 0] = (idx * 29) % 256
                im = Image.fromarray(u8, mode="RGB")
                if is_12mp:
                    im = im.resize((4000, 3000), Image.Resampling.BILINEAR)
                    raw_path = raw_dir / f"{pid}.jpg"
                    im.save(raw_path, format="JPEG", quality=85)
                else:
                    im = im.resize((512, 512), Image.Resampling.BILINEAR)
                    raw_path = raw_dir / f"{pid}.png"
                    im.save(raw_path, format="PNG")
                raw_rows.append(
                    {
                        "id": pid,
                        "source": src,
                        "path": f"portraits/raw/{src}/{raw_path.name}",
                        "fitzpatrick": ftype,
                        "is_12mp": is_12mp,
                    }
                )

            (manifests / "portraits_raw.jsonl").write_text(
                "\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8"
            )

            # First verify --detector segformer fails loudly if torch/transformers are absent
            with mock.patch.dict(
                sys.modules,
                {
                    "torch": None,
                    "transformers": None,
                    "facenet_pytorch": None,
                    "insightface": None,
                    "insightface.app": None,
                },
            ):
                with self.assertRaises(RuntimeError):
                    cluster_and_split.main(
                        ["--data-root", str(tmp), "--detector", "segformer", "--embedding-backend", "facenet"]
                    )

            # Now run real-mode --detector segformer with mocked torch + transformers + facenet (no MTCNN)
            with mock.patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "transformers": fake_transformers,
                    "facenet_pytorch": fake_facenet,
                    "insightface": None,
                    "insightface.app": None,
                },
            ):
                rc = cluster_and_split.main(
                    [
                        "--data-root",
                        str(tmp),
                        "--detector",
                        "segformer",
                        "--embedding-backend",
                        "facenet",
                        "--phase5-identities",
                        "1",
                        "--phase5-min-photos",
                        "2",
                        "--stage3-12mp-min",
                        "1",
                        "--stage2-train",
                        "2",
                        "--stage2-val",
                        "2",
                        "--stage1-train",
                        "1",
                        "--stage1-val",
                        "1",
                        "--stage3-train-min",
                        "1",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertFalse((manifests / "rejected_portraits.jsonl").exists())

            master = load_jsonl(manifests / "portraits_master.jsonl")
            self.assertEqual(len(master), 10)
            for rec in master:
                self.assertEqual(set(rec.keys()), PORTRAIT_RECORD_KEYS)
                self.assertIsNotNone(rec["mask_path"])
                with Image.open(tmp / rec["aligned_512_path"]) as al:
                    self.assertEqual(al.size, (512, 512))
                    self.assertEqual(al.mode, "RGB")
                with Image.open(tmp / rec["mask_path"]) as mk:
                    self.assertEqual(mk.size, (512, 512))
                    self.assertGreater(int(np.sum(np.asarray(mk) > 0)), 100)

    def test_index_targets_boundary_06000001_and_06000000(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            (tmp / "manifests").mkdir(parents=True, exist_ok=True)
            (tmp / "portraits" / "aligned_512" / "ffhq").mkdir(parents=True, exist_ok=True)
            (tmp / "distractors" / "512" / "dtd").mkdir(parents=True, exist_ok=True)

            # Create two valid 512x512 RGB images:
            # p0 has all luminance in top-left 32x32 block -> luma_16x16 = [1, 0, ...] (or exact [v0, 0, ...])
            # Wait: index_targets recomputes portrait luma_16x16 from aligned_512_path!
            # Putting value 255 ONLY in block (0, 0) yields exact unit vector e_0 = [1, 0, 0, ...]!
            p0_arr = np.zeros((512, 512, 3), dtype=np.uint8)
            p0_arr[0:32, 0:32, :] = 255
            p1_arr = np.zeros((512, 512, 3), dtype=np.uint8)
            p1_arr[0:32, 32:64, :] = 255
            Image.fromarray(p0_arr, mode="RGB").save(
                tmp / "portraits" / "aligned_512" / "ffhq" / "p0.png"
            )
            Image.fromarray(p1_arr, mode="RGB").save(
                tmp / "portraits" / "aligned_512" / "ffhq" / "p1.png"
            )

            portraits = [
                {
                    "id": "p0",
                    "source": "ffhq",
                    "path": "portraits/aligned_512/ffhq/p0.png",
                    "aligned_512_path": "portraits/aligned_512/ffhq/p0.png",
                    "fitzpatrick": 2,
                    "identity_cluster": 0,
                    "is_12mp": False,
                    "bbox": [10.0, 10.0, 500.0, 500.0],
                    "landmarks": [[200, 200], [310, 200], [256, 260], [210, 320], [300, 320]],
                    "mask_path": None,
                },
                {
                    "id": "p1",
                    "source": "ffhq",
                    "path": "portraits/aligned_512/ffhq/p1.png",
                    "aligned_512_path": "portraits/aligned_512/ffhq/p1.png",
                    "fitzpatrick": 4,
                    "identity_cluster": 1,
                    "is_12mp": False,
                    "bbox": [10.0, 10.0, 500.0, 500.0],
                    "landmarks": [[200, 200], [310, 200], [256, 260], [210, 320], [300, 320]],
                    "mask_path": None,
                },
            ]
            (tmp / "manifests" / "portraits_master.jsonl").write_text(
                "\n".join(json.dumps(r) for r in portraits) + "\n", encoding="utf-8"
            )

            dummy_d = tmp / "distractors" / "512" / "dtd" / "d.png"
            Image.fromarray(p0_arr, mode="RGB").save(dummy_d)

            def _vec(c0: float, c1: float) -> list[float]:
                v = [0.0] * 256
                v[0] = c0
                v[1] = c1
                return v

            # For p0 (unit [1, 0, ...]):
            # - d_exact_060 has cos == 0.60000000 -> MUST be excluded
            # - d_boundary has cos == 0.60000001 -> MUST be included without ValueError crash
            # - d_p1 matches p1 cleanly (cos(p0, d_p1) == 0.0)
            distractors = [
                {
                    "id": "d_exact_060",
                    "category": "dtd",
                    "path_512": "distractors/512/dtd/d.png",
                    "luma_16x16": _vec(0.60, math.sqrt(1.0 - 0.60**2)),
                },
                {
                    "id": "d_boundary",
                    "category": "dtd",
                    "path_512": "distractors/512/dtd/d.png",
                    "luma_16x16": _vec(0.60000001, math.sqrt(1.0 - 0.60000001**2)),
                },
                {
                    "id": "d_p1",
                    "category": "dtd",
                    "path_512": "distractors/512/dtd/d.png",
                    "luma_16x16": _vec(0.0, 1.0),
                },
            ]
            (tmp / "manifests" / "distractors_master.jsonl").write_text(
                "\n".join(json.dumps(r) for r in distractors) + "\n", encoding="utf-8"
            )

            rc = index_targets.main(["--data-root", str(tmp)])
            self.assertEqual(rc, 0)
            rows = {r["portrait_id"]: r for r in load_jsonl(tmp / "manifests" / "target_index.jsonl")}
            self.assertEqual(rows["p0"]["t_sem_ids"], ["d_boundary"])
            self.assertGreater(rows["p0"]["t_sem_cosines"][0], 0.60)
            self.assertNotIn("d_exact_060", rows["p0"]["t_sem_ids"])

    def test_run_all_smoke_scale_025_splits_and_ratios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            rc = run_all.main(["--data-root", str(tmp), "--synthetic-smoke", "--smoke-scale", "0.25"])
            self.assertEqual(rc, 0)

            summary = run_all.validate_all_manifests(tmp, synthetic_smoke=True)
            splits = load_json(tmp / "manifests" / "splits.json")
            by_id = {r["id"]: r for r in load_jsonl(tmp / "manifests" / "portraits_master.jsonl")}

            buckets = {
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
            for name, pids in buckets.items():
                self.assertGreater(len(pids), 0, f"Scale 0.25 split {name} must not be empty")

            s2_all = splits["stage2_train"] + splits["stage2_val"]
            s2_ffhq = sum(1 for p in s2_all if by_id[p]["source"] == "ffhq")
            s2_fair = sum(1 for p in s2_all if by_id[p]["source"] == "fairface")
            self.assertGreater(s2_fair, 0)
            self.assertGreater(s2_ffhq, 0)
            self.assertAlmostEqual(s2_ffhq / len(s2_all), 0.60, delta=0.10)
            self.assertGreater(summary["splits"]["stage2_fairface_count"], 0)

            names = list(buckets.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    b1, b2 = names[i], names[j]
                    self.assertFalse(buckets[b1] & buckets[b2])
                    c1 = {by_id[p]["identity_cluster"] for p in buckets[b1]}
                    c2 = {by_id[p]["identity_cluster"] for p in buckets[b2]}
                    self.assertFalse(c1 & c2)

    def test_cluster_embeddings_float64_exact_045_boundary(self) -> None:
        rng = np.random.default_rng(2026)
        tested = 0
        merged = 0
        while tested < 50:
            u = rng.normal(size=128).astype(np.float64)
            u /= np.linalg.norm(u)
            v = rng.normal(size=128).astype(np.float64)
            v -= float(u @ v) * u
            v /= np.linalg.norm(v)
            w = 0.45 * u + math.sqrt(1.0 - 0.45**2) * v
            w /= np.linalg.norm(w)
            if float(u @ w) > 0.45:
                continue
            tested += 1
            emb = np.stack([u, w], axis=0)
            _, clusters = cluster_and_split.cluster_embeddings(
                emb, ["p0", "p1"], cos_threshold=0.45
            )
            if len(clusters) != 2:
                merged += 1

        self.assertEqual(merged, 0, f"{merged}/50 exact float64 cos<=0.45 pairs falsely merged")

        # Verify strict > 0.45 in float64 still merges cleanly
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        w_gt = np.array([0.450001, math.sqrt(1.0 - 0.450001**2), 0.0], dtype=np.float64)
        _, clusters_gt = cluster_and_split.cluster_embeddings(
            np.stack([u, w_gt], axis=0), ["p0", "p1"], cos_threshold=0.45
        )
        self.assertEqual(len(clusters_gt), 1)

    def test_download_portraits_fairface_dedup_and_verify_only_12mp(self) -> None:
        from scripts.datasets.common import DetectedFace

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            ff_dir = tmp / "fairface_local"
            ff_dir.mkdir(parents=True, exist_ok=True)
            syn = generate_fitzpatrick_portrait(3, 0, size=256)
            u8 = np.clip(np.rint(syn.srgb * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8, mode="RGB").save(ff_dir / "img_0.png")

            detect_calls = 0

            class _CountingDetector(FaceDetector):
                def detect(self, im: Image.Image) -> list[DetectedFace]:
                    nonlocal detect_calls
                    detect_calls += 1
                    return [
                        DetectedFace(
                            bbox=[50.0, 40.0, 206.0, 216.0],
                            landmarks=[[95.0, 100.0], [160.0, 100.0], [128.0, 130.0], [105.0, 170.0], [150.0, 170.0]],
                            confidence=0.99,
                        )
                    ]

            ita_calls = 0
            orig_ita = download_portraits.estimate_fitzpatrick_ita

            def _counting_ita(*args: object, **kwargs: object) -> int:
                nonlocal ita_calls
                ita_calls += 1
                return orig_ita(*args, **kwargs)  # type: ignore[arg-type]

            with mock.patch.object(download_portraits, "estimate_fitzpatrick_ita", side_effect=_counting_ita):
                recs = download_portraits._acquire_fairface(
                    tmp / "data",
                    1,
                    local_dir=ff_dir,
                    detector=_CountingDetector(backend="heuristic", allow_heuristic=True),
                    balanced=True,
                    resume=False,
                    existing_by_id={},
                    min_12mp_pixels=12_000_000,
                )
            self.assertEqual(len(recs), 1)
            self.assertEqual(detect_calls, 1)
            self.assertEqual(ita_calls, 1)

            # Verify --verify-only honors --min-12mp-pixels directly (11 MP fails 12 MP threshold)
            data_11mp = tmp / "data_11mp"
            (data_11mp / "manifests").mkdir(parents=True, exist_ok=True)
            (data_11mp / "portraits" / "raw" / "raw12mp").mkdir(parents=True, exist_ok=True)
            (data_11mp / "portraits" / "aligned_512" / "raw12mp").mkdir(parents=True, exist_ok=True)
            raw_11mp = data_11mp / "portraits" / "raw" / "raw12mp" / "r0.jpg"
            al_512 = data_11mp / "portraits" / "aligned_512" / "raw12mp" / "r0.png"
            # 3500 x 3150 = 11,025,000 pixels (between 10M and 12M)
            grad = np.zeros((315, 350, 3), dtype=np.uint8)
            grad[:, :, 0] = np.linspace(0, 255, 350, dtype=np.uint8)[None, :]
            Image.fromarray(grad, mode="RGB").resize((3500, 3150), Image.Resampling.BILINEAR).save(
                raw_11mp, format="JPEG", quality=80
            )
            Image.fromarray(grad, mode="RGB").resize((512, 512), Image.Resampling.BILINEAR).save(al_512)
            (data_11mp / "manifests" / "portraits_master.jsonl").write_text(
                json.dumps(
                    {
                        "id": "r0",
                        "source": "raw12mp",
                        "path": "portraits/raw/raw12mp/r0.jpg",
                        "aligned_512_path": "portraits/aligned_512/raw12mp/r0.png",
                        "fitzpatrick": 3,
                        "identity_cluster": -1,
                        "is_12mp": True,
                        "bbox": [500.0, 400.0, 2500.0, 2500.0],
                        "landmarks": [[1200, 1200], [1800, 1200], [1500, 1500], [1300, 1900], [1700, 1900]],
                        "mask_path": None,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                download_portraits.main(
                    ["--data-root", str(data_11mp), "--verify-only", "--min-12mp-pixels", "12000000"]
                )
            self.assertEqual(
                download_portraits.main(
                    ["--data-root", str(data_11mp), "--verify-only", "--min-12mp-pixels", "10000000"]
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
