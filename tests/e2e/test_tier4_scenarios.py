"""Tier 4: Opaque-box real-world application scenario tests (T4-01 .. T4-10) for Cloak."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

import numpy as np
from PIL import Image

from tests.e2e.harness import (
    DISTRACTOR_CATEGORIES,
    MODEL_SPEC_KEYS,
    PORTRAIT_SOURCES,
    STANDARD_VRAM_CLI_FLAGS,
    assert_module_source_exists,
    assert_no_placeholders,
    assert_path_exists,
    build_synthetic_12mp_fixture,
    build_synthetic_data_root,
    extract_cli_flags_from_help,
    make_temp_dir,
    run_cli,
    run_cli_ok,
    run_torch_code,
    validate_distractors_manifest,
    validate_portraits_manifest,
    validate_pyproject_toml,
    validate_requirements_train,
    validate_runbook,
    validate_splits_json,
    validate_target_index,
)

_CKPT_SUFFIXES: tuple[str, ...] = (".pt", ".pth", ".ckpt", ".safetensors")
_VLM_KEYS: tuple[str, ...] = (
    "clip_l14_336",
    "eva02_clip_l14_336",
    "siglip_so400m_384",
    "dinov2_b14",
)
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
)


def _find_latest_checkpoint(output_dir: Path, label: str) -> Path:
    """Locate the newest non-empty checkpoint artifact under ``output_dir``."""
    candidates = [
        p
        for p in output_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _CKPT_SUFFIXES and p.stat().st_size > 0
    ]
    if not candidates:
        raise AssertionError(
            f"Expected {label} checkpoint artifact ({_CKPT_SUFFIXES}) under {output_dir}, found none."
        )
    candidates.sort(key=lambda p: (p.stat().st_mtime, str(p)))
    return candidates[-1]


def _find_json_reports(output_dir: Path) -> list[Path]:
    """Return all non-empty JSON report files under ``output_dir``."""
    reports = [
        p
        for p in sorted(output_dir.rglob("*.json"))
        if p.is_file() and p.stat().st_size > 0
    ]
    if not reports:
        raise AssertionError(f"Expected JSON report artifact under {output_dir}, found none.")
    return reports


def _load_all_json_text(output_dir: Path) -> tuple[list[dict[str, object]], str]:
    """Parse all JSON files in ``output_dir`` and return combined text for inspection."""
    parsed: list[dict[str, object]] = []
    chunks: list[str] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in (".json", ".jsonl", ".md", ".txt"):
            text = path.read_text(encoding="utf-8", errors="replace")
            chunks.append(text)
            if path.suffix.lower() == ".json":
                obj = json.loads(text)
                if isinstance(obj, dict):
                    parsed.append(obj)
    return parsed, "\n".join(chunks)


def _assert_zero_outside_48px(
    orig_path: Path,
    cloaked_path: Path,
    signed_distance: np.ndarray,
) -> None:
    """Assert exact zero pixel difference outside 48 px F_geo (signed_distance <= 0.0)."""
    if not cloaked_path.is_file():
        raise AssertionError(f"Missing cloaked output image: {cloaked_path}")
    with Image.open(orig_path) as im_orig:
        orig_arr = np.asarray(im_orig.convert("RGB"), dtype=np.int16)
    with Image.open(cloaked_path) as im_out:
        if im_out.size != (orig_arr.shape[1], orig_arr.shape[0]):
            raise AssertionError(
                f"Output size {im_out.size} does not match input {(orig_arr.shape[1], orig_arr.shape[0])}"
            )
        out_arr = np.asarray(im_out.convert("RGB"), dtype=np.int16)

    outside = signed_distance <= 0.0
    if not np.any(outside):
        raise AssertionError("Fixture signed_distance has no exterior (<= 0.0) pixels.")
    outside_diff = np.abs(out_arr[outside] - orig_arr[outside])
    max_diff = int(np.max(outside_diff))
    if max_diff != 0:
        raise AssertionError(
            f"Non-zero outside-48px modification detected: max |out - orig| = {max_diff} (expected 0)"
        )


class TestTier4RealWorldScenarios(unittest.TestCase):
    """Opaque-box Tier 4 real-world end-to-end application scenarios (T4-01 .. T4-10)."""

    def test_t4_01_f05_rtx4080ti_e2e_smoke_pipeline(self) -> None:
        """T4-01: RTX 4080 Ti E2E smoke pipeline (Phase 0 -> Stage 1 -> 2 -> 3 -> Phase 5 -> Infer)."""
        tmp = make_temp_dir(self, "cloak_t4_01_")
        data_root = tmp / "data"

        # 1. Phase 0 Dataset Curation (M3 live)
        run_cli_ok(
            "scripts/datasets/run_all.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
                "--cos-threshold",
                "0.45",
                "--luma-cos-threshold",
                "0.60",
            ],
            timeout=120.0,
        )
        portraits = validate_portraits_manifest(
            data_root / "manifests" / "portraits_master.jsonl", min_records=12
        )
        distractors = validate_distractors_manifest(
            data_root / "manifests" / "distractors_master.jsonl", min_records=10
        )
        p_ids = {r["id"] for r in portraits}
        p_clusters = {r["id"]: int(r["identity_cluster"]) for r in portraits}
        d_ids = {r["id"] for r in distractors}
        validate_splits_json(
            data_root / "manifests" / "splits.json",
            known_portrait_ids=p_ids,
            portrait_clusters=p_clusters,
        )
        validate_target_index(
            data_root / "manifests" / "target_index.jsonl",
            known_portrait_ids=p_ids,
            known_distractor_ids=d_ids,
            portrait_clusters=p_clusters,
            min_cos=0.60,
            min_records=len(portraits),
        )

        # 2. Guard all Phase 0/Stage 1-3/Phase 5/Infer scripts before any Torch-requiring call
        assert_path_exists("scripts/download_models.py")
        assert_path_exists("scripts/train_stage1.py")
        assert_path_exists("scripts/train_stage2.py")
        assert_path_exists("scripts/train_stage3.py")
        assert_path_exists("scripts/eval_phase5.py")
        assert_path_exists("scripts/infer.py")

        # 3. Phase 0 Model Registry Dry-Run (M2)
        run_cli_ok(
            "scripts/download_models.py",
            ["--dry-run", "--cache-dir", str(tmp / "model_cache")],
            testcase=self,
            needs_torch=True,
            timeout=90.0,
        )

        # 3. Stage 1 Dry-Run (M4)
        s1_dir = tmp / "ckpt_stage1"
        run_cli_ok(
            "scripts/train_stage1.py",
            [
                "--phase",
                "all",
                "--dry-run",
                "--synthetic",
                "--data-root",
                str(data_root),
                "--output-dir",
                str(s1_dir),
                "--batch-size",
                "4",
                "--grad-accum",
                "2",
                "--amp-dtype",
                "bf16",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s1_ckpt = _find_latest_checkpoint(s1_dir, "Stage 1")

        # 4. Stage 2 Dry-Run (M4)
        s2_dir = tmp / "ckpt_stage2"
        run_cli_ok(
            "scripts/train_stage2.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                str(data_root),
                "--stage1-ckpt",
                str(s1_ckpt),
                "--output-dir",
                str(s2_dir),
                "--batch-size",
                "4",
                "--grad-accum",
                "2",
                "--amp-dtype",
                "bf16",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s2_ckpt = _find_latest_checkpoint(s2_dir, "Stage 2")

        # 5. Stage 3 Dry-Run (M4)
        s3_dir = tmp / "ckpt_stage3"
        run_cli_ok(
            "scripts/train_stage3.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                str(data_root),
                "--stage2-ckpt",
                str(s2_ckpt),
                "--output-dir",
                str(s3_dir),
                "--batch-size",
                "4",
                "--grad-accum",
                "2",
                "--amp-dtype",
                "bf16",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        s3_ckpt = _find_latest_checkpoint(s3_dir, "Stage 3")

        # 6. Phase 5 Eval Dry-Run (M5)
        eval_dir = tmp / "eval_phase5"
        run_cli_ok(
            "scripts/eval_phase5.py",
            [
                "--dry-run",
                "--synthetic",
                "--ckpt",
                str(s3_ckpt),
                "--data-root",
                str(data_root),
                "--output-dir",
                str(eval_dir),
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        _find_json_reports(eval_dir)

        # 7. Native 12 MP Instant Inference (M5)
        fix_12mp = build_synthetic_12mp_fixture(tmp / "infer_12mp", seed=41)
        out_12mp = tmp / "cloaked_12mp.png"
        run_cli_ok(
            "scripts/infer.py",
            [
                "--mode",
                "instant",
                "--synthetic",
                "--ckpt",
                str(s3_ckpt),
                "--input",
                str(fix_12mp["image_path"]),
                "--output",
                str(out_12mp),
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )
        _assert_zero_outside_48px(
            Path(fix_12mp["image_path"]),
            out_12mp,
            fix_12mp["signed_distance"],
        )

    def test_t4_02_f05_stage2_validation_gate_enforcement(self) -> None:
        """T4-02: Stage 2 validation gate pass/fail enforcement (72% VLM, <0.28 ArcFace, <1.8 dE, >0.985 MS-SSIM)."""
        tmp = make_temp_dir(self, "cloak_t4_02_")
        assert_module_source_exists("cloak_torch.vram")
        assert_path_exists("scripts/train_stage2.py")

        help_flags = extract_cli_flags_from_help(
            "scripts/train_stage2.py", needs_torch=True, testcase=self
        )
        for req_flag in STANDARD_VRAM_CLI_FLAGS:
            self.assertIn(req_flag, help_flags)
        self.assertIn("--stage1-ckpt", help_flags)

        data_bundle = build_synthetic_data_root(tmp / "data", n_portraits=12, n_distractors=10)
        s2_dir = tmp / "s2_out"
        proc = run_cli_ok(
            "scripts/train_stage2.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                str(data_bundle["data_root"]),
                "--output-dir",
                str(s2_dir),
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )
        _find_latest_checkpoint(s2_dir, "Stage 2")
        cli_log = f"{proc.stdout}\n{proc.stderr}"

        run_torch_code(
            self,
            f"""
            import inspect
            import json
            from pathlib import Path
            import re
            import torch
            import scripts.train_stage2 as s2
            from cloak_torch.color import ciede2000, srgb_to_lab
            from cloak_torch.metrics import cosine_similarity, ms_ssim
            from cloak_torch.vram import preflight_vram_check

            info = preflight_vram_check(required_gb=12.0, allow_cpu=True)
            assert isinstance(info, dict) and len(info) > 0

            gate_fn = None
            for cand in (
                "evaluate_stage2_gate",
                "validate_stage2_gate",
                "check_stage2_gate",
                "check_stage2_validation_gate",
                "evaluate_validation_gate",
                "stage2_validation_gate",
            ):
                fn = getattr(s2, cand, None)
                if callable(fn):
                    gate_fn = fn
                    break

            if gate_fn is not None:
                def _call_gate(vlm_win, arcface, dE, msssim):
                    sig = inspect.signature(gate_fn)
                    params = list(sig.parameters.keys())
                    if len(params) == 1:
                        res = gate_fn({{
                            "vlm_tsem_win_rate": vlm_win,
                            "arcface_cos": arcface,
                            "ciede2000": dE,
                            "ms_ssim": msssim,
                        }})
                    else:
                        res = gate_fn(
                            vlm_tsem_win_rate=vlm_win,
                            arcface_cos=arcface,
                            ciede2000=dE,
                            ms_ssim=msssim,
                        )
                    if isinstance(res, dict):
                        return bool(res.get("passed", res.get("overall_pass", res.get("ok"))))
                    if hasattr(res, "passed"):
                        return bool(res.passed)
                    if isinstance(res, tuple):
                        return bool(res[0])
                    return bool(res)

                # Passing metrics -> True
                assert _call_gate(0.74, 0.24, 1.45, 0.989) is True
                # Exact passing boundary for VLM win rate (>= 0.72)
                assert _call_gate(0.72, 0.24, 1.45, 0.989) is True
                # Single-metric failures -> False
                assert _call_gate(0.71, 0.24, 1.45, 0.989) is False
                assert _call_gate(0.74, 0.29, 1.45, 0.989) is False
                assert _call_gate(0.74, 0.24, 1.90, 0.989) is False
                assert _call_gate(0.74, 0.24, 1.45, 0.980) is False
                # Strict inequality boundaries (< 0.28, < 1.8, > 0.985) must fail on equality
                assert _call_gate(0.74, 0.28, 1.45, 0.989) is False
                assert _call_gate(0.74, 0.24, 1.80, 0.989) is False
                assert _call_gate(0.74, 0.24, 1.45, 0.985) is False
            else:
                # Fallback: verify emitted JSON gate artifact + train_stage2.py thresholds + cloak_torch.metrics
                s2_out = Path({str(s2_dir)!r})
                json_files = [p for p in sorted(s2_out.rglob("*.json")) if p.is_file() and p.stat().st_size > 0]
                assert len(json_files) > 0, f"Expected Stage 2 JSON gate artifact under {{s2_out}}, found none."
                json_chunks = []
                for jf in json_files:
                    obj = json.loads(jf.read_text(encoding="utf-8"))
                    assert isinstance(obj, (dict, list)) and len(obj) > 0
                    json_chunks.append(json.dumps(obj))
                combined_gate = ("\\n".join(json_chunks) + "\\n" + {cli_log!r}).lower()
                assert ("vlm" in combined_gate or "tsem" in combined_gate), "Missing VLM gate field in Stage 2 output"
                assert "arcface" in combined_gate, "Missing ArcFace gate field in Stage 2 output"
                assert ("ciede" in combined_gate or "delta_e" in combined_gate or "de2000" in combined_gate), (
                    "Missing CIEDE2000 gate field in Stage 2 output"
                )
                assert ("ms_ssim" in combined_gate or "msssim" in combined_gate), "Missing MS-SSIM gate field in Stage 2 output"
                assert ("gate" in combined_gate or "pass" in combined_gate), "Missing gate status in Stage 2 output"

                s2_src = Path("scripts/train_stage2.py").read_text(encoding="utf-8")
                assert re.search(r"(0\\.72|72)", s2_src) is not None, "train_stage2.py missing 0.72/72 VLM gate threshold"
                for tok in ("0.28", "1.8", "0.985"):
                    assert tok in s2_src, f"train_stage2.py missing Stage 2 gate threshold {{tok}}"

                lab_a = srgb_to_lab(torch.full((1, 1, 3), 0.5, dtype=torch.float64))
                lab_b = srgb_to_lab(torch.full((1, 1, 3), 0.7, dtype=torch.float64))
                assert float(ciede2000(lab_a, lab_a).item()) == 0.0
                assert float(ciede2000(lab_a, lab_b).item()) > 1.8

                img_a = torch.linspace(0.1, 0.9, 1 * 3 * 256 * 256, dtype=torch.float64).reshape(1, 3, 256, 256)
                assert float(ms_ssim(img_a, img_a).item()) > 0.985
                assert float(ms_ssim(img_a, 1.0 - img_a).item()) < 0.985

                v1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
                v2 = torch.tensor([0.2, 0.98, 0.0], dtype=torch.float64)
                assert float(cosine_similarity(v1, v2).item()) < 0.28
            """,
            required_modules=("cloak_torch.vram", "cloak_torch.metrics", "cloak_torch.color"),
            timeout=90.0,
        )

    def test_t4_03_f05_rotating_vlm_pool_memory_cap(self) -> None:
        """T4-03: Rotating 2-of-4 Pre-LN VLM memory cap simulation (~3.1 GB active, 2 GPU + 2 CPU)."""
        assert_path_exists("scripts/train_stage1.py")
        assert_path_exists("scripts/train_stage2.py")
        run_torch_code(
            self,
            f"""
            import inspect
            import torch
            import torch.nn as nn
            from cloak_torch.vram import preflight_vram_check
            from cloak_torch.registry import MODEL_SPECS, RotatingVLMPool

            expected_keys = {MODEL_SPEC_KEYS!r}
            for k in expected_keys:
                assert k in MODEL_SPECS, f"Missing MODEL_SPECS key: {{k}}"

            vram_info = preflight_vram_check(required_gb=12.0, allow_cpu=True)
            assert isinstance(vram_info, dict)

            vlm_keys = {list(_VLM_KEYS)!r}
            # Build lightweight synthetic Pre-LN VLM stand-ins to exercise pool rotation
            class TinyVLM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.proj = nn.Linear(16, 16)
                def forward(self, x):
                    return self.proj(x)

            stubs = {{k: TinyVLM() for k in vlm_keys}}
            init_sig = inspect.signature(RotatingVLMPool.__init__)
            init_params = init_sig.parameters
            pool_kwargs = {{}}
            if "models" in init_params:
                pool_kwargs["models"] = stubs
            elif "model_map" in init_params:
                pool_kwargs["model_map"] = stubs
            elif "vlm_models" in init_params:
                pool_kwargs["vlm_models"] = stubs
            elif "model_keys" in init_params:
                pool_kwargs["model_keys"] = vlm_keys
            elif "keys" in init_params:
                pool_kwargs["keys"] = vlm_keys

            if "active_count" in init_params:
                pool_kwargs["active_count"] = 2
            for dev_kw in ("active_device", "offload_device", "compute_device", "target_device", "device"):
                if dev_kw in init_params:
                    pool_kwargs[dev_kw] = "cpu"
            if "offload_frozen" in init_params:
                pool_kwargs["offload_frozen"] = True
            if "synthetic" in init_params:
                pool_kwargs["synthetic"] = True

            if not any(k in pool_kwargs for k in ("models", "model_map", "vlm_models", "model_keys", "keys")):
                non_self = [
                    p for name, p in init_params.items()
                    if name != "self" and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                ]
                first_arg = vlm_keys if (non_self and "key" in non_self[0].name) else stubs
                pool = RotatingVLMPool(first_arg, **pool_kwargs)
            else:
                pool = RotatingVLMPool(**pool_kwargs)

            def _read_pool_attr(obj, candidates):
                for attr in candidates:
                    val = getattr(obj, attr, None)
                    if callable(val):
                        return val()
                    if val is not None:
                        return val
                raise AttributeError(f"RotatingVLMPool missing any of {{candidates}}")

            def _parse_entries(entries):
                if isinstance(entries, dict):
                    return list(entries.keys()), entries
                items = list(entries)
                if items and isinstance(items[0], (tuple, list)):
                    return [it[0] for it in items], {{it[0]: it[1] for it in items}}
                return [str(it) for it in items], {{}}

            seen_counts = {{k: 0 for k in vlm_keys}}
            for step in range(8):
                active_raw = _read_pool_attr(pool, ("active_models", "get_active_models", "active_keys"))
                active_keys, active_mods = _parse_entries(active_raw)
                assert len(active_keys) == 2, f"Step {{step}}: expected 2 active VLMs, got {{len(active_keys)}}"

                offloaded_raw = _read_pool_attr(pool, ("offloaded_models", "get_offloaded_models", "offloaded_keys"))
                offloaded_keys, _ = _parse_entries(offloaded_raw)
                assert len(offloaded_keys) == 2, f"Step {{step}}: expected 2 offloaded VLMs, got {{len(offloaded_keys)}}"
                assert set(active_keys) | set(offloaded_keys) == set(vlm_keys)
                assert not (set(active_keys) & set(offloaded_keys))

                for k in active_keys:
                    seen_counts[k] += 1
                    mod = active_mods.get(k, stubs[k])
                    target_mod = mod if isinstance(mod, TinyVLM) else stubs[k]
                    x = torch.randn(2, 16, requires_grad=True)
                    y = target_mod(x).sum()
                    y.backward()

                if hasattr(pool, "estimated_active_vram_gb"):
                    gb = float(pool.estimated_active_vram_gb() if callable(pool.estimated_active_vram_gb) else pool.estimated_active_vram_gb)
                    assert 0.0 < gb <= 3.5, f"Active VLM VRAM estimate {{gb}} exceeds 3.5 GB cap"

                pool.rotate()

            assert all(c == 4 for c in seen_counts.values()), f"Non-uniform VLM rotation counts: {{seen_counts}}"
            """,
            required_modules=("cloak_torch.vram", "cloak_torch.registry", "cloak_torch.objectives"),
            timeout=90.0,
        )

    def test_t4_04_f01_12mp_multi_identity_zero_outside_48px(self) -> None:
        """T4-04: 12 MP multi-identity Fitzpatrick I/IV/VI protection & zero outside-48px preservation."""
        from cloak.portraits import generate_fitzpatrick_portrait

        tmp = make_temp_dir(self, "cloak_t4_04_")
        fitz_types = (1, 4, 6)

        # Verify Phase 1 Fitzpatrick synthesis & M1 Tier 0 primitives (color, spatial, hkdf) live
        for ft in fitz_types:
            syn = generate_fitzpatrick_portrait(ft, 0, size=64)
            self.assertEqual(syn.srgb.shape, (64, 64, 3))
            self.assertEqual(syn.signed_distance.shape, (64, 64))

        # Guard unimplemented M2/M5 deliverables before M1-T0/T1 Torch execution
        assert_module_source_exists("cloak_torch.blendback")
        assert_path_exists("scripts/infer.py")

        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.color import bt709_orthonormal_basis, srgb_to_linear
            from cloak_torch.crypto_keying import hkdf_sha256
            from cloak_torch.spatial import raised_cosine_taper

            m_iso = bt709_orthonormal_basis(dtype=torch.float64)
            err = torch.max(torch.abs(m_iso @ m_iso.T - torch.eye(3, dtype=torch.float64))).item()
            assert err < 1e-14
            sd = torch.tensor([-10.0, 0.0, 24.0, 48.0, 60.0], dtype=torch.float64)
            taper = raised_cosine_taper(sd, skirt_width=48.0)
            assert float(taper[0]) == 0.0 and float(taper[1]) == 0.0
            assert abs(float(taper[2]) - 0.5) < 1e-12
            assert float(taper[3]) == 1.0 and float(taper[4]) == 1.0
            k1 = hkdf_sha256(b"identity-fitz-1", 32, info=b"cloak-t4-04")
            k4 = hkdf_sha256(b"identity-fitz-4", 32, info=b"cloak-t4-04")
            k6 = hkdf_sha256(b"identity-fitz-6", 32, info=b"cloak-t4-04")
            assert len({k1, k4, k6}) == 3
            """,
            required_modules=("cloak_torch.color", "cloak_torch.spatial", "cloak_torch.crypto_keying"),
            timeout=60.0,
        )

        # Verify M2 12 MP linear-light blend-back contract directly
        fix_blend = build_synthetic_12mp_fixture(
            tmp / "blend_probe", seed=99, filename="probe_12mp.png"
        )
        sd_npy_path = tmp / "probe_sd.npy"
        np.save(sd_npy_path, fix_blend["signed_distance"])
        run_torch_code(
            self,
            f"""
            import numpy as np
            import torch
            from PIL import Image
            from cloak_torch.blendback import extract_aligned_face_roi, blendback_12mp_linear_light

            with Image.open({str(fix_blend["image_path"])!r}) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            img_12mp = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            with Image.open({str(fix_blend["mask_path"])!r}) as mk:
                mask_arr = (np.asarray(mk.convert("L"), dtype=np.float32) > 127.5).astype(np.float32)
            mask_t = torch.from_numpy(mask_arr).unsqueeze(0).unsqueeze(0)

            roi = extract_aligned_face_roi(
                img_12mp,
                {fix_blend["bbox"]!r},
                mask_t,
                size=512,
            )
            roi_tensor = roi.image if hasattr(roi, "image") else roi.aligned_512
            perturbed_roi = torch.clamp(roi_tensor + 0.04, 0.0, 1.0)
            cloaked_12mp, _ = blendback_12mp_linear_light(
                img_12mp, perturbed_roi, roi, skirt_width=48.0
            )
            assert cloaked_12mp.shape == img_12mp.shape
            sd = torch.from_numpy(np.load({str(sd_npy_path)!r}))
            outside = sd <= 0.0
            max_out_diff = float(torch.max(torch.abs(cloaked_12mp[0, :, outside] - img_12mp[0, :, outside])).item())
            assert max_out_diff == 0.0, f"Expected 0.0 outside-48px diff, got {{max_out_diff}}"
            """,
            required_modules=("cloak_torch.blendback", "cloak_torch.color", "cloak_torch.spatial"),
            timeout=90.0,
        )

        # Generate 3 distinct 12 MP portraits (Fitzpatrick I, IV, VI) and run Instant inference
        fixtures = []
        ikms = []
        outputs = []
        for idx, ft in enumerate(fitz_types):
            fix = build_synthetic_12mp_fixture(
                tmp / f"p_fitz_{ft}",
                seed=100 + ft,
                filename=f"fitz_{ft}_12mp.png",
            )
            ikm_hex = f"{(0xA1 + idx):02x}" * 32
            out_path = tmp / f"cloaked_fitz_{ft}_12mp.png"
            run_cli_ok(
                "scripts/infer.py",
                [
                    "--mode",
                    "instant",
                    "--synthetic",
                    "--input",
                    str(fix["image_path"]),
                    "--output",
                    str(out_path),
                    "--ikm",
                    ikm_hex,
                    "--device",
                    "cpu",
                ],
                testcase=self,
                needs_torch=True,
                timeout=120.0,
            )
            _assert_zero_outside_48px(
                Path(fix["image_path"]),
                out_path,
                fix["signed_distance"],
            )
            fixtures.append(fix)
            ikms.append(ikm_hex)
            outputs.append(out_path)

        # Distinct IKM keys on identical portrait must yield distinct ROI perturbations
        alt_out = tmp / "cloaked_fitz_1_alt_key.png"
        run_cli_ok(
            "scripts/infer.py",
            [
                "--mode",
                "instant",
                "--synthetic",
                "--input",
                str(fixtures[0]["image_path"]),
                "--output",
                str(alt_out),
                "--ikm",
                ikms[2],
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )
        _assert_zero_outside_48px(
            Path(fixtures[0]["image_path"]),
            alt_out,
            fixtures[0]["signed_distance"],
        )
        with Image.open(outputs[0]) as im_a, Image.open(alt_out) as im_b:
            arr_a = np.asarray(im_a.convert("RGB"), dtype=np.int16)
            arr_b = np.asarray(im_b.convert("RGB"), dtype=np.int16)
            inside = fixtures[0]["signed_distance"] > 0.0
            roi_diff = int(np.max(np.abs(arr_a[inside] - arr_b[inside])))
            self.assertGreater(
                roi_diff,
                0,
                "Distinct --ikm keys produced identical cloaked ROI outputs.",
            )

    def test_t4_05_f02_stage3_fomaml_and_hard_negative_oversampling(self) -> None:
        """T4-05: Stage 3 FOMAML (K_meta=1, 50% outer batches) + 2x hard-negative oversampling (final 5 epochs)."""
        tmp = make_temp_dir(self, "cloak_t4_05_")

        # 1. Guard M2/M4 deliverables before M1 Torch execution
        assert_module_source_exists("cloak_torch.data")
        assert_module_source_exists("cloak_torch.blendback")
        assert_path_exists("scripts/train_stage3.py")

        # 2. Verify M1 live FOMAML primitive
        run_torch_code(
            self,
            """
            import torch
            from cloak_torch.optimization import one_step_fomaml

            theta = torch.tensor([3.0, -2.0], dtype=torch.float64, requires_grad=True)
            a = torch.tensor([2.0, 4.0], dtype=torch.float64)
            support_grad = a * theta
            g_fomaml, adapted = one_step_fomaml(
                theta,
                [support_grad],
                lambda _idx, th_p: a * th_p,
                alpha=0.1,
            )
            expected_adapted = (1.0 - 0.1 * a) * theta
            expected_grad = a * expected_adapted
            assert torch.allclose(adapted[0], expected_adapted, atol=1e-12)
            assert torch.allclose(g_fomaml, expected_grad, atol=1e-12)
            """,
            required_modules=("cloak_torch.optimization",),
            timeout=60.0,
        )

        # 3. Verify Stage 3 training CLI with FOMAML & hard-negative oversampling

        data_bundle = build_synthetic_data_root(
            tmp / "data", n_portraits=20, n_distractors=12, include_12mp=True
        )
        s3_dir = tmp / "ckpt_s3"
        proc = run_cli_ok(
            "scripts/train_stage3.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                str(data_bundle["data_root"]),
                "--output-dir",
                str(s3_dir),
                "--epochs",
                "15",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        _find_latest_checkpoint(s3_dir, "Stage 3")
        _, combined_artifacts = _load_all_json_text(s3_dir)
        combined_text = f"{proc.stdout}\n{proc.stderr}\n{combined_artifacts}".lower()
        self.assertIn("fomaml", combined_text)
        self.assertTrue(
            "hard" in combined_text or "oversampl" in combined_text,
            "Stage 3 output/telemetry did not log hard-negative oversampling schedule.",
        )

    def test_t4_06_f15_phase5_7benchmark_vlm_and_2afc_audit(self) -> None:
        """T4-06: Phase 5 complete 7-benchmark + VLM API probing (Gemini/GPT/Claude) + blind 2AFC export audit."""
        tmp = make_temp_dir(self, "cloak_t4_06_")

        # Guard M5 deliverables before M1 Torch execution
        assert_path_exists("scripts/eval_phase5.py")
        assert_path_exists("docs/TRAINING_RUNBOOK_4080TI.md")

        # Live M1 metrics check for 2AFC statistics
        run_torch_code(
            self,
            """
            from cloak_torch.metrics import two_afc_accuracy, two_afc_two_sided_pvalue

            acc = float(two_afc_accuracy([1] * 52 + [0] * 48))
            pval = float(two_afc_two_sided_pvalue(52, 100))
            assert 0.48 <= acc <= 0.56, f"Expected 52/100 in [0.48, 0.56], got {acc}"
            assert pval > 0.05, f"Expected non-significant 2AFC p-value > 0.05, got {pval}"
            """,
            required_modules=("cloak_torch.metrics",),
            timeout=60.0,
        )

        data_bundle = build_synthetic_data_root(tmp / "data", n_portraits=16, n_distractors=12)
        eval_dir = tmp / "eval_phase5"
        proc = run_cli_ok(
            "scripts/eval_phase5.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                str(data_bundle["data_root"]),
                "--output-dir",
                str(eval_dir),
                "--export-2afc",
                "--export-vlm-prompts",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        _find_json_reports(eval_dir)
        _, combined_files = _load_all_json_text(eval_dir)
        combined = f"{proc.stdout}\n{proc.stderr}\n{combined_files}"
        lower = combined.lower()

        for expected_tok in (
            "glintr100",
            "facenet",
            "mobilefacenet",
            "freqpure",
            "diffpure",
            "ciede2000",
            "ms_ssim",
            "gemini",
            "gpt",
            "claude",
            "2afc",
        ):
            self.assertIn(
                expected_tok,
                lower,
                f"Phase 5 evaluation artifacts missing required benchmark/provider '{expected_tok}'.",
            )

        for secret_pat in _SECRET_PATTERNS:
            self.assertIsNone(
                secret_pat.search(combined),
                "Hardcoded API credential pattern detected in Phase 5 VLM prompt export!",
            )

        # Anti-leakage guard: overlapping cluster between stage2_train and phase5_test_identities must fail
        leaked_root = tmp / "leaked_data"
        leaked_bundle = build_synthetic_data_root(leaked_root, n_portraits=16, n_distractors=12)
        splits_obj = json.loads(leaked_bundle["splits_json"].read_text(encoding="utf-8"))
        pid_to_cluster = {r["id"]: r["identity_cluster"] for r in leaked_bundle["portraits"]}
        leaked_pid = splits_obj["stage2_train"][0]
        leaked_cluster = str(pid_to_cluster[leaked_pid])
        splits_obj["phase5_test_identities"][leaked_cluster] = [leaked_pid]
        leaked_bundle["splits_json"].write_text(json.dumps(splits_obj, indent=2), encoding="utf-8")

        leak_proc = run_cli(
            "scripts/eval_phase5.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                str(leaked_root),
                "--output-dir",
                str(tmp / "eval_leak"),
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=90.0,
            check=False,
        )
        self.assertNotEqual(
            leak_proc.returncode,
            0,
            "eval_phase5.py must reject identity cluster leakage between train and phase5_test_identities.",
        )
        validate_runbook("docs/TRAINING_RUNBOOK_4080TI.md")

    def test_t4_07_f05_hybrid_ttr_vs_instant_12mp_inference(self) -> None:
        """T4-07: Hybrid Test-Time Refinement (~2.5s) vs Instant (<80ms, <1GB) 12 MP inference workflow."""
        tmp = make_temp_dir(self, "cloak_t4_07_")
        assert_module_source_exists("cloak_torch.vram")
        assert_module_source_exists("cloak_torch.blendback")
        assert_path_exists("scripts/infer.py")

        help_flags = extract_cli_flags_from_help(
            "scripts/infer.py", needs_torch=True, testcase=self
        )
        for req_flag in ("--mode", "--input", "--output", "--device"):
            self.assertIn(req_flag, help_flags)

        fix_12mp = build_synthetic_12mp_fixture(tmp / "in_12mp", seed=77)
        out_instant = tmp / "out_instant_12mp.png"
        out_hybrid = tmp / "out_hybrid_12mp.png"

        proc_instant = run_cli_ok(
            "scripts/infer.py",
            [
                "--mode",
                "instant",
                "--synthetic",
                "--input",
                str(fix_12mp["image_path"]),
                "--output",
                str(out_instant),
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )
        proc_hybrid = run_cli_ok(
            "scripts/infer.py",
            [
                "--mode",
                "hybrid",
                "--synthetic",
                "--input",
                str(fix_12mp["image_path"]),
                "--output",
                str(out_hybrid),
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )

        _assert_zero_outside_48px(
            Path(fix_12mp["image_path"]),
            out_instant,
            fix_12mp["signed_distance"],
        )
        _assert_zero_outside_48px(
            Path(fix_12mp["image_path"]),
            out_hybrid,
            fix_12mp["signed_distance"],
        )

        inst_log = f"{proc_instant.stdout}\n{proc_instant.stderr}".lower()
        hyb_log = f"{proc_hybrid.stdout}\n{proc_hybrid.stderr}".lower()
        self.assertTrue("instant" in inst_log or "ms" in inst_log or "vram" in inst_log)
        self.assertTrue("hybrid" in hyb_log or "ttr" in hyb_log or "refine" in hyb_log)

    def test_t4_08_f05_checkpoint_preemption_and_resume_recovery(self) -> None:
        """T4-08: Checkpoint preemption & --resume recovery across Stage 1 -> Stage 2 -> Stage 3."""
        tmp = make_temp_dir(self, "cloak_t4_08_")
        assert_module_source_exists("cloak_torch.vram")
        assert_path_exists("scripts/train_stage1.py")
        assert_path_exists("scripts/train_stage2.py")
        assert_path_exists("scripts/train_stage3.py")
        data_bundle = build_synthetic_data_root(tmp / "data", n_portraits=16, n_distractors=10)
        data_root = str(data_bundle["data_root"])

        # 1. Stage 1 checkpoint & --resume
        s1_dir = tmp / "s1"
        run_cli_ok(
            "scripts/train_stage1.py",
            [
                "--phase",
                "1b",
                "--dry-run",
                "--synthetic",
                "--data-root",
                data_root,
                "--output-dir",
                str(s1_dir),
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )
        s1_ckpt = _find_latest_checkpoint(s1_dir, "Stage 1")
        run_cli_ok(
            "scripts/train_stage1.py",
            [
                "--phase",
                "1b",
                "--dry-run",
                "--synthetic",
                "--data-root",
                data_root,
                "--output-dir",
                str(s1_dir),
                "--resume",
                str(s1_ckpt),
                "--epochs",
                "2",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )

        # 2. Stage 2 mid-curriculum preemption & --resume
        s2_dir = tmp / "s2"
        run_cli_ok(
            "scripts/train_stage2.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                data_root,
                "--stage1-ckpt",
                str(s1_ckpt),
                "--output-dir",
                str(s2_dir),
                "--epochs",
                "8",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )
        s2_ckpt = _find_latest_checkpoint(s2_dir, "Stage 2")
        run_cli_ok(
            "scripts/train_stage2.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                data_root,
                "--output-dir",
                str(s2_dir),
                "--resume",
                str(s2_ckpt),
                "--epochs",
                "9",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )

        # 3. Stage 3 preemption & --resume
        s3_dir = tmp / "s3"
        run_cli_ok(
            "scripts/train_stage3.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                data_root,
                "--stage2-ckpt",
                str(s2_ckpt),
                "--output-dir",
                str(s3_dir),
                "--epochs",
                "12",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )
        s3_ckpt = _find_latest_checkpoint(s3_dir, "Stage 3")
        run_cli_ok(
            "scripts/train_stage3.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                data_root,
                "--output-dir",
                str(s3_dir),
                "--resume",
                str(s3_ckpt),
                "--epochs",
                "13",
                "--batch-size",
                "4",
                "--grad-accum",
                "1",
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=120.0,
        )

        # 4. Negative check: missing --resume checkpoint must fail non-zero
        bad_resume = run_cli(
            "scripts/train_stage1.py",
            ["--resume", str(tmp / "nonexistent_ckpt.pt"), "--dry-run", "--synthetic"],
            testcase=self,
            needs_torch=True,
            timeout=60.0,
            check=False,
        )
        self.assertNotEqual(bad_resume.returncode, 0)

    def test_t4_09_f17_runbook_command_consistency_and_completeness(self) -> None:
        """T4-09: RTX 4080 Ti Runbook command-consistency & completeness audit against script CLIs."""
        validate_pyproject_toml("pyproject.toml")
        validate_requirements_train("requirements-train.txt")
        rb = validate_runbook("docs/TRAINING_RUNBOOK_4080TI.md")

        runbook_text = Path(rb["path"]).read_text(encoding="utf-8")
        for threshold_tok in ("0.25", "72", "0.28", "1.8", "0.985", "0.22", "0.24", "0.26", "0.32", "55", "0.30", "0.36"):
            self.assertIn(
                threshold_tok,
                runbook_text,
                f"Runbook missing documented gate threshold '{threshold_tok}'.",
            )

        help_cache: dict[str, set[str]] = {}
        for cmd in rb["commands"]:
            script = str(cmd["script"])
            assert_path_exists(script)
            assert_no_placeholders(script)
            if script not in help_cache:
                needs_torch = not (
                    script.startswith("scripts/datasets/")
                    or script == "scripts/verify_all_formulas.py"
                )
                help_cache[script] = extract_cli_flags_from_help(
                    script, needs_torch=needs_torch, testcase=self, timeout=45.0
                )
            advertised = help_cache[script]
            for flag in cmd["flags"]:
                self.assertIn(
                    flag,
                    advertised,
                    f"Runbook command '{cmd['raw']}' uses flag '{flag}' not advertised by {script} --help",
                )

    def test_t4_10_f08_fitzpatrick_equity_and_unseen_holdout(self) -> None:
        """T4-10: Fitzpatrick I-VI equity, 5 distractor categories, cos>0.45 clustering, cos>0.60 T_sem, Phase 5 holdout."""
        tmp = make_temp_dir(self, "cloak_t4_10_")
        data_root = tmp / "data"

        # 1. Execute full real M3 dataset pipeline first
        run_cli_ok(
            "scripts/datasets/run_all.py",
            [
                "--data-root",
                str(data_root),
                "--synthetic-smoke",
                "--smoke-scale",
                "0.25",
                "--cos-threshold",
                "0.45",
                "--luma-cos-threshold",
                "0.60",
            ],
            timeout=120.0,
        )
        run_cli_ok(
            "scripts/datasets/run_all.py",
            [
                "--data-root",
                str(data_root),
                "--validate-only",
                "--synthetic-smoke",
            ],
            timeout=60.0,
        )

        # 2. Validate manifests & M3 equity/clustering/indexing invariants
        portraits = validate_portraits_manifest(
            data_root / "manifests" / "portraits_master.jsonl", min_records=20
        )
        distractors = validate_distractors_manifest(
            data_root / "manifests" / "distractors_master.jsonl", min_records=10
        )

        by_id = {rec["id"]: rec for rec in portraits}
        p_clusters = {rec["id"]: int(rec["identity_cluster"]) for rec in portraits}
        d_ids = {rec["id"] for rec in distractors}

        # Every portrait must be assigned a clustered identity_cluster >= 0 and resolve under data_root
        for rec in portraits:
            self.assertGreaterEqual(int(rec["identity_cluster"]), 0)
            self.assertTrue((data_root / rec["path"]).is_file())
            self.assertTrue((data_root / rec["aligned_512_path"]).is_file())

        # All 4 portrait sources & all 6 Fitzpatrick phototypes represented in corpus & FairFace & Stage 2
        self.assertEqual({r["source"] for r in portraits}, set(PORTRAIT_SOURCES))
        self.assertEqual({r["fitzpatrick"] for r in portraits}, {1, 2, 3, 4, 5, 6})
        self.assertEqual(
            {r["fitzpatrick"] for r in portraits if r["source"] == "fairface"},
            {1, 2, 3, 4, 5, 6},
        )
        self.assertEqual({d["category"] for d in distractors}, set(DISTRACTOR_CATEGORIES))

        splits = validate_splits_json(
            data_root / "manifests" / "splits.json",
            known_portrait_ids=set(by_id.keys()),
            portrait_clusters=p_clusters,
        )
        s2_ids = splits["stage2_train"] + splits["stage2_val"]
        self.assertEqual({by_id[pid]["fitzpatrick"] for pid in s2_ids}, {1, 2, 3, 4, 5, 6})
        s2_ffhq_ratio = sum(1 for pid in s2_ids if by_id[pid]["source"] == "ffhq") / len(s2_ids)
        self.assertAlmostEqual(s2_ffhq_ratio, 0.60, delta=0.10)
        self.assertGreaterEqual(len(splits["phase5_test_identities"]), 2)
        for cid_str, pids in splits["phase5_test_identities"].items():
            self.assertGreaterEqual(len(pids), 2, f"Holdout cluster {cid_str} has < 2 photos")

        validate_target_index(
            data_root / "manifests" / "target_index.jsonl",
            known_portrait_ids=set(by_id.keys()),
            known_distractor_ids=d_ids,
            portrait_clusters=p_clusters,
            min_cos=0.60,
            max_t_sem=10,
            min_records=len(portraits),
        )

        # 3. Verify Phase 5 evaluation executes cleanly on the unseen holdout split (M5 deliverable)
        eval_dir = tmp / "eval_phase5"
        run_cli_ok(
            "scripts/eval_phase5.py",
            [
                "--dry-run",
                "--synthetic",
                "--data-root",
                str(data_root),
                "--output-dir",
                str(eval_dir),
                "--device",
                "cpu",
            ],
            testcase=self,
            needs_torch=True,
            timeout=180.0,
        )
        _find_json_reports(eval_dir)


if __name__ == "__main__":
    unittest.main()
