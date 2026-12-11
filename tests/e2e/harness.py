"""Shared opaque-box E2E test harness for Cloak (Aegis-Triad v5.1).

All assertions and synthetic fixture generators derive strictly from
``ORIGINAL_REQUEST.md``, ``PROJECT.md`` Interface Contracts #1-#5, and
verified Phase 1 mathematical specifications.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import tokenize
import tomllib
from typing import Any, Callable
import unittest

import numpy as np
from PIL import Image

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cloak.portraits import (  # noqa: E402
    generate_fitzpatrick_portrait,
)

DISTRACTOR_CATEGORIES: tuple[str, ...] = (
    "met_busts",
    "wikiart",
    "inaturalist",
    "unsplash",
    "dtd",
)

PORTRAIT_SOURCES: tuple[str, ...] = (
    "ffhq",
    "fairface",
    "celebahq",
    "raw12mp",
)

STANDARD_VRAM_CLI_FLAGS: tuple[str, ...] = (
    "--batch-size",
    "--grad-accum",
    "--amp-dtype",
    "--grad-checkpoint",
    "--no-grad-checkpoint",
    "--offload-frozen",
    "--no-offload-frozen",
    "--resume",
)

MODEL_SPEC_KEYS: tuple[str, ...] = (
    "mtcnn",
    "segformer",
    "arcface_r100",
    "adaface_ir101",
    "cosface_vit_s",
    "clip_l14_336",
    "eva02_clip_l14_336",
    "siglip_so400m_384",
    "dinov2_b14",
    "sdxl_vae",
    "flux_schnell_vae",
    "sd_turbo_unet",
    "glintr100",
    "facenet",
    "mobilefacenet",
    "wavetfno",
    "d_nat",
    "a_phi",
)

_BANNED_COMMENT_MARKERS: tuple[str, ...] = ("TO" + "DO", "FIX" + "ME", "X" + "XX")
_FLAG_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(--(?:\[no-\])?[A-Za-z0-9][A-Za-z0-9_-]*)")


def _resolve_repo_path(relpath: str | Path) -> Path:
    path = Path(relpath)
    return path if path.is_absolute() else (REPO_ROOT / path)


def assert_path_exists(relpath: str | Path) -> Path:
    """Assert that a required deliverable path exists under ``REPO_ROOT``."""
    target = _resolve_repo_path(relpath)
    if not target.exists():
        raise AssertionError(
            f"Missing required target deliverable: {relpath} (expected at {target})"
        )
    return target


def assert_module_source_exists(dotted_module: str) -> Path:
    """Assert that a Python module or package source exists under ``REPO_ROOT``."""
    parts = [part for part in dotted_module.strip().split(".") if part]
    if not parts:
        raise AssertionError(f"Invalid dotted module name: {dotted_module!r}")
    base = REPO_ROOT.joinpath(*parts)
    py_file = base.with_suffix(".py")
    pkg_init = base / "__init__.py"
    if py_file.is_file():
        return py_file
    if pkg_init.is_file():
        return pkg_init
    raise AssertionError(
        f"Missing required Python module source: {dotted_module} "
        f"(checked {py_file} and {pkg_init})"
    )


def _python_has_torch(python_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [python_bin, "-c", "import torch"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@functools.lru_cache(maxsize=1)
def resolve_torch_python() -> str | None:
    """Discover a Python interpreter with working ``torch`` support.

    Search order:
    1. ``CLOAK_TORCH_PYTHON`` environment variable.
    2. Active ``sys.executable``.
    3. ``/tmp/cloak_venv/bin/python``.
    """
    candidates: list[str] = []
    env_py = os.environ.get("CLOAK_TORCH_PYTHON", "").strip()
    if env_py:
        resolved_env = shutil.which(env_py) if os.path.sep not in env_py else env_py
        if resolved_env and Path(resolved_env).exists():
            candidates.append(resolved_env)

    if sys.executable and sys.executable not in candidates:
        candidates.append(sys.executable)

    venv_py = "/tmp/cloak_venv/bin/python"
    if Path(venv_py).exists() and venv_py not in candidates:
        candidates.append(venv_py)

    for candidate in candidates:
        if _python_has_torch(candidate):
            return candidate
    return None


def require_torch_python(testcase: unittest.TestCase) -> str:
    """Return a Torch-capable Python path or skip the test with diagnostics."""
    torch_py = resolve_torch_python()
    if torch_py is None:
        testcase.skipTest(
            "PyTorch is unavailable in CLOAK_TORCH_PYTHON, active sys.executable, "
            "and /tmp/cloak_venv/bin/python; skipping PyTorch execution."
        )
    return torch_py


def _build_subprocess_env(env_extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    if existing_pp:
        parts = existing_pp.split(os.pathsep)
        if repo_str not in parts:
            env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}"
    else:
        env["PYTHONPATH"] = repo_str
    env.setdefault("OMP_NUM_THREADS", "1")
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)
    return env


def run_torch_code(
    testcase: unittest.TestCase,
    code: str,
    *,
    required_modules: tuple[str, ...] | list[str] = (),
    timeout: float = 90.0,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Verify module sources exist, then execute ``code`` under Torch Python."""
    for mod in required_modules:
        assert_module_source_exists(mod)

    torch_py = require_torch_python(testcase)
    dedented = textwrap.dedent(code).lstrip("\n")
    env = _build_subprocess_env(env_extra)
    proc = subprocess.run(
        [torch_py, "-c", dedented],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        testcase.fail(
            f"Torch snippet failed (exit={proc.returncode}, python={torch_py}).\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}"
        )
    return proc


def run_cli(
    script_relpath: str | Path,
    args: list[str] | tuple[str, ...] = (),
    *,
    testcase: unittest.TestCase | None = None,
    needs_torch: bool = False,
    timeout: float = 90.0,
    env_extra: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Assert script exists and execute it as a subprocess under ``REPO_ROOT``."""
    script_path = assert_path_exists(script_relpath)
    if needs_torch:
        if testcase is None:
            raise ValueError("testcase must be provided when needs_torch=True")
        python_bin = require_torch_python(testcase)
    else:
        python_bin = sys.executable

    env = _build_subprocess_env(env_extra)
    cmd = [python_bin, str(script_path), *[str(a) for a in args]]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"CLI command failed (exit={proc.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}"
        )
    return proc


def run_cli_ok(
    script_relpath: str | Path,
    args: list[str] | tuple[str, ...] = (),
    *,
    testcase: unittest.TestCase | None = None,
    needs_torch: bool = False,
    timeout: float = 90.0,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run CLI script and assert exit code 0 with diagnostics."""
    return run_cli(
        script_relpath,
        args,
        testcase=testcase,
        needs_torch=needs_torch,
        timeout=timeout,
        env_extra=env_extra,
        check=True,
    )


def parse_python_ast(relpath: str | Path) -> ast.Module:
    """Assert file exists and parse its Python AST."""
    target = assert_path_exists(relpath)
    source = target.read_text(encoding="utf-8")
    return ast.parse(source, filename=str(target))


def _expand_flag_token(flag: str) -> set[str]:
    if flag.startswith("--[no-]"):
        suffix = flag[len("--[no-]") :]
        return {f"--{suffix}", f"--no-{suffix}"}
    return {flag}


def extract_static_argparse_flags(relpath: str | Path) -> set[str]:
    """Extract CLI ``--flag`` strings statically from ``argparse`` AST calls."""
    tree = parse_python_ast(relpath)
    flags: set[str] = set()

    def _is_bool_opt_action(node: ast.AST) -> bool:
        if isinstance(node, ast.Attribute) and node.attr == "BooleanOptionalAction":
            return True
        if isinstance(node, ast.Name) and node.id == "BooleanOptionalAction":
            return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_argument":
                call_flags: list[str] = []
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if arg.value.startswith("-"):
                            call_flags.append(arg.value)
                            flags.add(arg.value)
                for kw in node.keywords:
                    if kw.arg == "action" and _is_bool_opt_action(kw.value):
                        for cf in call_flags:
                            if cf.startswith("--") and not cf.startswith("--no-"):
                                flags.add(f"--no-{cf[2:]}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            if val.startswith("--") and re.fullmatch(r"--[a-z0-9][a-z0-9_-]*", val):
                flags.add(val)
    return flags


def extract_cli_flags_from_help(
    script_relpath: str | Path,
    *,
    needs_torch: bool = False,
    testcase: unittest.TestCase | None = None,
    timeout: float = 30.0,
) -> set[str]:
    """Execute ``script --help`` and extract all advertised long CLI flags."""
    proc = run_cli(
        script_relpath,
        ["--help"],
        testcase=testcase,
        needs_torch=needs_torch,
        timeout=timeout,
        check=True,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    flags: set[str] = set()
    for match in _FLAG_TOKEN_RE.finditer(combined):
        flags.update(_expand_flag_token(match.group(1)))
    return flags


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_empty_stub_body(body: list[ast.stmt]) -> bool:
    meaningful = [stmt for stmt in body if not _is_docstring_expr(stmt)]
    if not meaningful:
        return True
    if len(meaningful) == 1:
        only = meaningful[0]
        if isinstance(only, ast.Pass):
            return True
        if (
            isinstance(only, ast.Expr)
            and isinstance(only.value, ast.Constant)
            and only.value.value is Ellipsis
        ):
            return True
    return False


def _has_decorator_name(node: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == name:
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == name:
            return True
    return False


def scan_python_placeholders(path: Path, *, test_only_pass_check: bool = False) -> list[str]:
    """Return placeholder / stub violation descriptions for a Python file."""
    source = path.read_text(encoding="utf-8")
    violations: list[str] = []

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError as exc:
        violations.append(f"{path}: tokenize error: {exc}")
        tokens = []

    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            upper = tok.string.upper()
            for marker in _BANNED_COMMENT_MARKERS:
                if re.search(rf"\b{marker}\b", upper):
                    violations.append(
                        f"{path}:{tok.start[0]}: banned comment marker {marker}"
                    )

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        violations.append(f"{path}:{exc.lineno}: syntax error: {exc.msg}")
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc_node = node.exc
            exc_name = None
            if isinstance(exc_node, ast.Call):
                exc_node = exc_node.func
            if isinstance(exc_node, ast.Name):
                exc_name = exc_node.id
            elif isinstance(exc_node, ast.Attribute):
                exc_name = exc_node.attr
            if exc_name == "NotImplementedError":
                violations.append(f"{path}:{node.lineno}: raises NotImplementedError")
        elif isinstance(node, ast.Assert):
            if isinstance(node.test, ast.Constant) and node.test.value is True:
                violations.append(f"{path}:{node.lineno}: trivial 'assert True'")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _has_decorator_name(node, "abstractmethod"):
                continue
            if test_only_pass_check and not node.name.startswith("test_"):
                continue
            if _is_empty_stub_body(node.body):
                violations.append(
                    f"{path}:{node.lineno}: empty stub body in '{node.name}'"
                )
    return violations


def assert_no_placeholders(relpath: str | Path) -> None:
    """Assert a Python deliverable contains no TODO/FIXME/NotImplementedError/stubs."""
    target = assert_path_exists(relpath)
    violations = scan_python_placeholders(target, test_only_pass_check=False)
    if violations:
        raise AssertionError("Placeholder violations found:\n" + "\n".join(violations))


def _matches_field_spec(value: Any, spec: Any) -> bool:
    if isinstance(spec, type):
        if spec is int and isinstance(value, bool):
            return False
        if spec is float and isinstance(value, bool):
            return False
        return isinstance(value, spec)
    if isinstance(spec, tuple):
        return any(_matches_field_spec(value, item) for item in spec)
    if callable(spec):
        return bool(spec(value))
    return True


def validate_jsonl_schema(
    path: str | Path,
    required_fields: dict[str, Any] | None = None,
    *,
    min_records: int = 1,
) -> list[dict[str, Any]]:
    """Parse a JSONL file and validate required field types/predicates."""
    target = assert_path_exists(path)
    records: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"{target}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise AssertionError(f"{target}:{lineno}: expected JSON object, got {type(obj).__name__}")
        if required_fields:
            for field_name, spec in required_fields.items():
                if field_name not in obj:
                    raise AssertionError(f"{target}:{lineno}: missing required field '{field_name}'")
                if not _matches_field_spec(obj[field_name], spec):
                    raise AssertionError(
                        f"{target}:{lineno}: field '{field_name}' failed spec {spec!r} "
                        f"(value={obj[field_name]!r})"
                    )
        records.append(obj)
    if len(records) < min_records:
        raise AssertionError(
            f"{target}: expected at least {min_records} records, found {len(records)}"
        )
    return records


def _is_valid_bbox(val: Any) -> bool:
    if not isinstance(val, list) or len(val) != 4:
        return False
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in val):
        return False
    return float(val[2]) > float(val[0]) and float(val[3]) > float(val[1])


def _is_valid_landmarks(val: Any) -> bool:
    if not isinstance(val, list) or len(val) < 1:
        return False
    for pt in val:
        if not isinstance(pt, list) or len(pt) != 2:
            return False
        if any(isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) for c in pt):
            return False
    return True


def validate_portraits_manifest(
    path: str | Path,
    *,
    min_records: int = 1,
) -> list[dict[str, Any]]:
    """Validate ``manifests/portraits_master.jsonl`` against Interface Contract #4."""
    schema: dict[str, Any] = {
        "id": lambda v: isinstance(v, str) and len(v) > 0,
        "source": lambda v: isinstance(v, str) and v in PORTRAIT_SOURCES,
        "path": lambda v: isinstance(v, str) and len(v) > 0,
        "aligned_512_path": lambda v: isinstance(v, str) and len(v) > 0,
        "fitzpatrick": lambda v: v is None or (not isinstance(v, bool) and isinstance(v, int) and 1 <= v <= 6),
        "identity_cluster": int,
        "is_12mp": bool,
        "bbox": _is_valid_bbox,
        "landmarks": _is_valid_landmarks,
        "mask_path": lambda v: v is None or (isinstance(v, str) and len(v) > 0),
    }
    return validate_jsonl_schema(path, schema, min_records=min_records)


def validate_distractors_manifest(
    path: str | Path,
    *,
    min_records: int = 1,
) -> list[dict[str, Any]]:
    """Validate ``manifests/distractors_master.jsonl`` against Interface Contract #4."""
    schema: dict[str, Any] = {
        "id": lambda v: isinstance(v, str) and len(v) > 0,
        "category": lambda v: isinstance(v, str) and v in DISTRACTOR_CATEGORIES,
        "path_512": lambda v: isinstance(v, str) and len(v) > 0,
        "luma_16x16": lambda v: (
            isinstance(v, list)
            and len(v) == 256
            and all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) for x in v)
        ),
    }
    return validate_jsonl_schema(path, schema, min_records=min_records)


def validate_splits_json(
    path: str | Path,
    *,
    known_portrait_ids: set[str] | None = None,
    portrait_clusters: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Validate ``manifests/splits.json`` schema and Phase 5 identity holdout disjointness."""
    target = assert_path_exists(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AssertionError(f"{target}: expected JSON object")

    list_keys = (
        "stage1_train",
        "stage1_val",
        "stage2_train",
        "stage2_val",
        "stage3_train",
        "stage3_12mp",
    )
    for key in list_keys:
        if key not in data:
            raise AssertionError(f"{target}: missing key '{key}'")
        val = data[key]
        if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
            raise AssertionError(f"{target}: '{key}' must be list[str]")
        if known_portrait_ids is not None:
            unknown = [pid for pid in val if pid not in known_portrait_ids]
            if unknown:
                raise AssertionError(f"{target}: '{key}' contains unknown portrait IDs: {unknown[:5]}")

    if "phase5_test_identities" not in data:
        raise AssertionError(f"{target}: missing key 'phase5_test_identities'")
    p5 = data["phase5_test_identities"]
    if not isinstance(p5, dict):
        raise AssertionError(f"{target}: 'phase5_test_identities' must be dict[str, list[str]]")
    p5_ids: list[str] = []
    for cid, pids in p5.items():
        if not isinstance(cid, str) or not isinstance(pids, list) or not all(isinstance(p, str) for p in pids):
            raise AssertionError(f"{target}: invalid phase5_test_identities entry {cid!r}: {pids!r}")
        p5_ids.extend(pids)

    if known_portrait_ids is not None:
        unknown_p5 = [pid for pid in p5_ids if pid not in known_portrait_ids]
        if unknown_p5:
            raise AssertionError(f"{target}: phase5_test_identities has unknown IDs: {unknown_p5[:5]}")

    train_val_ids = set(
        data["stage1_train"]
        + data["stage1_val"]
        + data["stage2_train"]
        + data["stage2_val"]
        + data["stage3_train"]
        + data["stage3_12mp"]
    )
    direct_overlap = train_val_ids & set(p5_ids)
    if direct_overlap:
        raise AssertionError(
            f"{target}: direct portrait ID overlap between train/val and phase5 holdout: {sorted(direct_overlap)}"
        )

    if portrait_clusters is not None:
        train_clusters = {portrait_clusters[pid] for pid in train_val_ids if pid in portrait_clusters}
        holdout_clusters = {portrait_clusters[pid] for pid in p5_ids if pid in portrait_clusters}
        overlap = train_clusters & holdout_clusters
        if overlap:
            raise AssertionError(
                f"{target}: identity cluster leakage between train/val and phase5 holdout: {sorted(overlap)}"
            )
    return data


def validate_target_index(
    path: str | Path,
    *,
    known_portrait_ids: set[str] | None = None,
    known_distractor_ids: set[str] | None = None,
    portrait_clusters: dict[str, int] | None = None,
    min_cos: float = 0.60,
    max_t_sem: int = 10,
    min_records: int = 1,
) -> list[dict[str, Any]]:
    """Validate ``manifests/target_index.jsonl`` against Interface Contract #4."""
    schema: dict[str, Any] = {
        "portrait_id": lambda v: isinstance(v, str) and len(v) > 0,
        "t_sem_ids": lambda v: isinstance(v, list) and 1 <= len(v) <= max_t_sem and all(isinstance(s, str) and s for s in v),
        "t_sem_cosines": lambda v: (
            isinstance(v, list)
            and all(not isinstance(c, bool) and isinstance(c, (int, float)) and math.isfinite(c) for c in v)
        ),
        "phantom_p_u_id": lambda v: isinstance(v, str) and len(v) > 0,
        "key_hex": lambda v: isinstance(v, str) and len(v) >= 32,
    }
    records = validate_jsonl_schema(path, schema, min_records=min_records)
    for idx, rec in enumerate(records):
        pid = rec["portrait_id"]
        t_ids = rec["t_sem_ids"]
        cosines = rec["t_sem_cosines"]
        if len(t_ids) != len(cosines):
            raise AssertionError(
                f"{path}: record {idx} ({pid}) t_sem_ids length ({len(t_ids)}) != t_sem_cosines length ({len(cosines)})"
            )
        if any(float(c) <= min_cos or float(c) > 1.0001 for c in cosines):
            raise AssertionError(
                f"{path}: record {idx} ({pid}) has cosine outside ({min_cos}, 1.0]: {cosines}"
            )
        if any(cosines[i] < cosines[i + 1] - 1e-6 for i in range(len(cosines) - 1)):
            raise AssertionError(
                f"{path}: record {idx} ({pid}) t_sem_cosines not sorted descending: {cosines}"
            )
        pu_id = rec["phantom_p_u_id"]
        if pu_id == pid:
            raise AssertionError(f"{path}: record {idx} ({pid}) phantom_p_u_id equals portrait_id")
        if known_portrait_ids is not None:
            if pid not in known_portrait_ids:
                raise AssertionError(f"{path}: unknown portrait_id {pid!r}")
            if pu_id not in known_portrait_ids:
                raise AssertionError(f"{path}: unknown phantom_p_u_id {pu_id!r}")
        if known_distractor_ids is not None:
            unknown_d = [d for d in t_ids if d not in known_distractor_ids]
            if unknown_d:
                raise AssertionError(f"{path}: unknown distractor IDs in t_sem_ids: {unknown_d}")
        if portrait_clusters is not None and pid in portrait_clusters and pu_id in portrait_clusters:
            if portrait_clusters[pid] == portrait_clusters[pu_id]:
                raise AssertionError(
                    f"{path}: record {idx} ({pid}) shares identity_cluster with phantom {pu_id}"
                )
        try:
            bytes.fromhex(rec["key_hex"])
        except ValueError as exc:
            raise AssertionError(f"{path}: record {idx} ({pid}) invalid key_hex: {exc}") from exc
    return records


def validate_requirements_train(relpath: str | Path = "requirements-train.txt") -> list[str]:
    """Validate ``requirements-train.txt`` exists and parses cleanly."""
    target = assert_path_exists(relpath)
    lines = target.read_text(encoding="utf-8").splitlines()
    reqs: list[str] = []
    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith(("-r ", "--requirement ", "--index-url ", "--extra-index-url ", "-f ", "--find-links ")):
            reqs.append(stripped)
            continue
        if not re.match(r"^[A-Za-z0-9._-]+(\[[A-Za-z0-9_,.-]+\])?([<>=!~]=?.*)?$", stripped):
            raise AssertionError(f"{target}:{lineno}: invalid requirement line: {raw!r}")
        reqs.append(stripped)
    if not reqs:
        raise AssertionError(f"{target}: contains zero package requirements")
    joined = "\n".join(reqs).lower()
    if "torch" not in joined:
        raise AssertionError(f"{target}: missing torch dependency")
    return reqs


def validate_pyproject_toml(relpath: str | Path = "pyproject.toml") -> dict[str, Any]:
    """Parse and validate ``pyproject.toml`` metadata and training extras."""
    target = assert_path_exists(relpath)
    with target.open("rb") as fh:
        data = tomllib.load(fh)
    proj = data.get("project")
    if not isinstance(proj, dict) or proj.get("name") != "cloak":
        raise AssertionError(f"{target}: missing valid [project] name='cloak'")
    deps = [str(d).lower() for d in proj.get("dependencies", [])]
    if not any("numpy" in d for d in deps) or not any("pillow" in d for d in deps):
        raise AssertionError(f"{target}: core dependencies must keep numpy and pillow")
    if any(d.startswith("torch") for d in deps):
        raise AssertionError(f"{target}: Phase 1 core dependencies must not require torch")
    extras = proj.get("optional-dependencies", {})
    if not isinstance(extras, dict) or not extras:
        raise AssertionError(f"{target}: missing [project.optional-dependencies]")
    train_extra_keys = [k for k in ("train", "cuda", "all") if k in extras]
    if not train_extra_keys:
        raise AssertionError(
            f"{target}: expected a training extra (e.g. 'train') in [project.optional-dependencies], got {list(extras)}"
        )
    has_nonempty_str_list = False
    has_torch_extra = False
    for key in train_extra_keys:
        extra_deps = extras[key]
        if isinstance(extra_deps, list) and extra_deps and all(isinstance(d, str) for d in extra_deps):
            has_nonempty_str_list = True
            if any("torch" in d.lower() for d in extra_deps):
                has_torch_extra = True
                break
    if not has_nonempty_str_list:
        raise AssertionError(
            f"{target}: optional-dependencies.{train_extra_keys[0]} must be a non-empty list of strings"
        )
    if not has_torch_extra:
        raise AssertionError(
            f"{target}: optional-dependencies.{train_extra_keys[0]} must include torch"
        )
    return data


def validate_runbook(relpath: str | Path = "docs/TRAINING_RUNBOOK_4080TI.md") -> dict[str, Any]:
    """Validate completeness and CLI command extraction for ``docs/TRAINING_RUNBOOK_4080TI.md``."""
    target = assert_path_exists(relpath)
    text = target.read_text(encoding="utf-8")
    if len(text.strip()) < 500:
        raise AssertionError(f"{target}: runbook is unexpectedly short ({len(text)} chars)")

    for marker in (*_BANNED_COMMENT_MARKERS, "TBD", "PLACEHOLDER"):
        if re.search(rf"\b{marker}\b", text):
            raise AssertionError(f"{target}: contains banned placeholder marker {marker!r}")

    lower = text.lower()
    required_terms = (
        "4080",
        "cuda",
        "requirements-train.txt",
        "pyproject.toml",
        "ffhq",
        "fairface",
        "celeba",
        "12 mp",
        "met",
        "wikiart",
        "inaturalist",
        "unsplash",
        "dtd",
        "download_models.py",
        "train_stage1.py",
        "train_stage2.py",
        "train_stage3.py",
        "eval_phase5.py",
        "infer.py",
        "--resume",
        "vram",
    )
    missing_terms = [term for term in required_terms if term not in lower]
    if missing_terms:
        raise AssertionError(f"{target}: missing required runbook coverage terms: {missing_terms}")

    cmd_re = re.compile(r"python3?\s+(scripts/[A-Za-z0-9_./-]+\.py)([^\n\\]*(?:\\\n[^\n\\]*)*)")
    commands: list[dict[str, Any]] = []
    for match in cmd_re.finditer(text):
        script = match.group(1)
        tail = match.group(2).replace("\\\n", " ")
        flags = re.findall(r"(?<![A-Za-z0-9_])(--[A-Za-z0-9][A-Za-z0-9_-]*)", tail)
        commands.append({"script": script, "flags": flags, "raw": match.group(0).strip()})

    if not commands:
        raise AssertionError(f"{target}: failed to find any 'python scripts/...py' commands")

    return {
        "path": str(target),
        "char_count": len(text),
        "commands": commands,
    }


def make_temp_dir(testcase: unittest.TestCase, prefix: str = "cloak_e2e_") -> Path:
    """Create a temporary directory automatically cleaned up after ``testcase``."""
    tmp = tempfile.TemporaryDirectory(prefix=prefix)
    testcase.addCleanup(tmp.cleanup)
    return Path(tmp.name)


def compute_luma_16x16(rgb: np.ndarray) -> list[float]:
    """Compute an L2-normalized 16x16 BT.709 luminance descriptor (256 floats)."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    luma_img = Image.fromarray(np.clip(np.round(luma * 255.0), 0, 255).astype(np.uint8), mode="L")
    small = np.asarray(luma_img.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
    vec = small.reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return [float(x) for x in vec]


def build_synthetic_12mp_fixture(
    root: str | Path,
    *,
    width: int = 4000,
    height: int = 3000,
    seed: int = 42,
    filename: str = "portrait_12mp.png",
) -> dict[str, Any]:
    """Generate a fast vectorized 12 MP (4000x3000) portrait, mask, signed distance, and metadata."""
    out_dir = Path(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    cy = height * 0.48
    cx = width * 0.50
    ry = height * 0.30
    rx = width * 0.20

    yy = np.arange(height, dtype=np.float32)[:, None]
    xx = np.arange(width, dtype=np.float32)[None, :]
    ny = (yy - np.float32(cy)) / np.float32(ry)
    nx = (xx - np.float32(cx)) / np.float32(rx)
    norm_r = np.sqrt(ny * ny + nx * nx)
    mean_r = np.float32(math.sqrt(ry * rx))
    signed_distance = (np.float32(1.0) - norm_r) * mean_r

    # Smooth studio background + skin-toned elliptical portrait
    bg_grad = np.float32(0.38) + np.float32(0.06) * (yy / np.float32(height))
    img = np.empty((height, width, 3), dtype=np.float32)
    img[..., 0] = bg_grad * np.float32(0.95)
    img[..., 1] = bg_grad * np.float32(0.98)
    img[..., 2] = bg_grad * np.float32(1.05)

    alpha = np.clip((np.float32(1.02) - norm_r) * np.float32(25.0), np.float32(0.0), np.float32(1.0))
    shade = np.clip(np.float32(0.85) - np.float32(0.18) * norm_r, np.float32(0.55), np.float32(1.0))
    skin = (
        np.float32(0.79) + np.float32(rng.uniform(-0.02, 0.02)),
        np.float32(0.63) + np.float32(rng.uniform(-0.02, 0.02)),
        np.float32(0.50) + np.float32(rng.uniform(-0.02, 0.02)),
    )
    for c in range(3):
        img[..., c] = img[..., c] * (np.float32(1.0) - alpha) + (skin[c] * shade) * alpha

    # Subtle eye and lip landmarks inside the ROI so downstream face geometry checks see facial contrast
    eyes = np.exp(-(((ny + np.float32(0.15)) ** 2) / np.float32(0.004) + ((np.abs(nx) - np.float32(0.30)) ** 2) / np.float32(0.01)))
    lips = np.exp(-(((ny - np.float32(0.34)) ** 2) / np.float32(0.006) + (nx ** 2) / np.float32(0.03)))
    img[..., 0] = np.clip(img[..., 0] - np.float32(0.45) * eyes + np.float32(0.06) * lips, 0.0, 1.0)
    img[..., 1] = np.clip(img[..., 1] - np.float32(0.45) * eyes - np.float32(0.14) * lips, 0.0, 1.0)
    img[..., 2] = np.clip(img[..., 2] - np.float32(0.45) * eyes - np.float32(0.15) * lips, 0.0, 1.0)

    img_u8 = np.clip(np.rint(img * np.float32(255.0)), 0, 255).astype(np.uint8)
    mask_bool = signed_distance > np.float32(0.0)
    mask_u8 = np.where(mask_bool, np.uint8(255), np.uint8(0))

    image_path = out_dir / filename
    stem = Path(filename).stem
    mask_path = out_dir / f"{stem}_mask.png"

    Image.fromarray(img_u8, mode="RGB").save(image_path, format="PNG", compress_level=1)
    Image.fromarray(mask_u8, mode="L").save(mask_path, format="PNG", compress_level=1)

    bbox = [
        float(max(0.0, cx - rx)),
        float(max(0.0, cy - ry)),
        float(min(float(width), cx + rx)),
        float(min(float(height), cy + ry)),
    ]
    landmarks = [
        [float(cx - 0.30 * rx), float(cy - 0.15 * ry)],
        [float(cx + 0.30 * rx), float(cy - 0.15 * ry)],
        [float(cx), float(cy + 0.04 * ry)],
        [float(cx - 0.22 * rx), float(cy + 0.34 * ry)],
        [float(cx + 0.22 * rx), float(cy + 0.34 * ry)],
    ]

    return {
        "image_path": image_path,
        "mask_path": mask_path,
        "width": width,
        "height": height,
        "bbox": bbox,
        "landmarks": landmarks,
        "center_yx": (float(cy), float(cx)),
        "radii_yx": (float(ry), float(rx)),
        "signed_distance": signed_distance,
        "mask": mask_bool,
    }


def _generate_synthetic_distractor_rgb(
    category: str,
    idx: int,
    *,
    size: int = 512,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 131 * idx + 17)
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    # Centered oval silhouette matched to portrait geometry -> guarantees 16x16 luma cos > 0.60
    r_obj = np.sqrt((yy / 0.75) ** 2 + (xx / 0.62) ** 2)
    mask = np.clip((1.0 - r_obj) * 20.0, 0.0, 1.0)
    bg = np.array([0.32, 0.34, 0.38], dtype=np.float32)

    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    if category == "met_busts":
        pat = 0.5 + 0.5 * np.sin(8.0 * xx + 2.0 * yy + phase)
        fg = np.stack([0.74 - 0.14 * pat, 0.74 - 0.12 * pat, 0.76 - 0.10 * pat], axis=-1)
    elif category == "wikiart":
        pat = 0.5 + 0.5 * np.cos(7.0 * yy - 4.0 * xx + phase)
        fg = np.stack([0.62 + 0.20 * pat, 0.48 + 0.16 * pat, 0.36 + 0.22 * (1.0 - pat)], axis=-1)
    elif category == "inaturalist":
        pat = 0.5 + 0.5 * np.sin(10.0 * np.hypot(xx, yy) + phase)
        fg = np.stack([0.72 + 0.18 * pat, 0.56 - 0.14 * pat, 0.32 + 0.18 * pat], axis=-1)
    elif category == "unsplash":
        pat = 0.5 + 0.5 * np.cos(6.0 * xx + 6.0 * yy + phase)
        fg = np.stack([0.46 + 0.24 * pat, 0.64 + 0.18 * pat, 0.72 + 0.16 * pat], axis=-1)
    else:  # dtd
        pat = 0.5 + 0.5 * np.sin(12.0 * xx) * np.cos(12.0 * yy + phase)
        fg = np.stack([0.55 + 0.20 * pat, 0.58 + 0.18 * pat, 0.52 + 0.16 * pat], axis=-1)

    rgb = bg[None, None, :] * (1.0 - mask[:, :, None]) + fg * mask[:, :, None]
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def build_synthetic_data_root(
    root: str | Path,
    *,
    n_portraits: int = 12,
    n_distractors: int = 12,
    include_12mp: bool = True,
    size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a complete synthetic dataset directory matching Interface Contract #4."""
    if n_portraits < 8:
        raise ValueError(f"n_portraits must be >= 8 for full split coverage, got {n_portraits}")
    if n_distractors < 5:
        raise ValueError(f"n_distractors must be >= 5 to cover all 5 categories, got {n_distractors}")
    if size < 64:
        raise ValueError(f"size must be >= 64, got {size}")

    data_root = Path(root)
    manifests_dir = data_root / "manifests"
    portraits_dir = data_root / "portraits"
    aligned_dir = data_root / "aligned_512"
    masks_dir = data_root / "masks"
    distractors_dir = data_root / "distractors_512"
    for d in (manifests_dir, portraits_dir, aligned_dir, masks_dir, distractors_dir):
        d.mkdir(parents=True, exist_ok=True)

    n_holdout = max(2, n_portraits // 4)
    n_train_pool = n_portraits - n_holdout
    fixture_12mp: dict[str, Any] | None = None
    if include_12mp:
        fixture_12mp = build_synthetic_12mp_fixture(
            portraits_dir,
            width=4000,
            height=3000,
            seed=seed + 999,
            filename="raw12mp_0000.png",
        )

    portrait_records: list[dict[str, Any]] = []
    portrait_lumas: dict[str, np.ndarray] = {}
    portrait_clusters: dict[str, int] = {}

    non_12mp_sources = ("ffhq", "fairface", "celebahq")
    raw12mp_idx = min(3, n_train_pool - 1) if include_12mp else -1

    for i in range(n_portraits):
        pid = f"p_{i:04d}"
        fitz = (i % 6) + 1
        var = i // 6
        is_12mp = i == raw12mp_idx
        source = "raw12mp" if is_12mp else non_12mp_sources[i % len(non_12mp_sources)]
        cluster_id = i + 1

        syn = generate_fitzpatrick_portrait(fitz, var, size=size, index=i)
        rgb_u8 = np.clip(np.rint(syn.srgb * 255.0), 0, 255).astype(np.uint8)
        aligned_path = aligned_dir / f"{pid}.png"
        Image.fromarray(rgb_u8, mode="RGB").save(aligned_path, format="PNG", compress_level=1)

        mask_u8 = np.where(syn.signed_distance > 0.0, np.uint8(255), np.uint8(0))
        mask_path = masks_dir / f"{pid}.png"
        Image.fromarray(mask_u8, mode="L").save(mask_path, format="PNG", compress_level=1)

        if is_12mp and fixture_12mp is not None:
            raw_path = fixture_12mp["image_path"]
            bbox = fixture_12mp["bbox"]
            landmarks = fixture_12mp["landmarks"]
            mask_rel_or_abs = str(fixture_12mp["mask_path"])
        else:
            raw_path = portraits_dir / f"{pid}.png"
            Image.fromarray(rgb_u8, mode="RGB").save(raw_path, format="PNG", compress_level=1)
            cy, cx = syn.center_yx
            ry, rx = syn.radii_yx
            bbox = [
                float(max(0.0, cx - rx)),
                float(max(0.0, cy - ry)),
                float(min(float(size), cx + rx)),
                float(min(float(size), cy + ry)),
            ]
            landmarks = [
                [float(cx - 0.30 * rx), float(cy - 0.14 * ry)],
                [float(cx + 0.30 * rx), float(cy - 0.14 * ry)],
                [float(cx), float(cy + 0.04 * ry)],
                [float(cx - 0.22 * rx), float(cy + 0.34 * ry)],
                [float(cx + 0.22 * rx), float(cy + 0.34 * ry)],
            ]
            mask_rel_or_abs = str(mask_path)

        portrait_lumas[pid] = np.asarray(compute_luma_16x16(rgb_u8), dtype=np.float64)
        portrait_clusters[pid] = cluster_id
        portrait_records.append(
            {
                "id": pid,
                "source": source,
                "path": str(raw_path),
                "aligned_512_path": str(aligned_path),
                "fitzpatrick": fitz,
                "identity_cluster": cluster_id,
                "is_12mp": is_12mp,
                "bbox": bbox,
                "landmarks": landmarks,
                "mask_path": mask_rel_or_abs,
            }
        )

    distractor_records: list[dict[str, Any]] = []
    distractor_lumas: dict[str, np.ndarray] = {}
    for j in range(n_distractors):
        did = f"d_{j:04d}"
        cat = DISTRACTOR_CATEGORIES[j % len(DISTRACTOR_CATEGORIES)]
        rgb_u8 = _generate_synthetic_distractor_rgb(cat, j, size=512, seed=seed)
        d_path = distractors_dir / f"{did}.png"
        Image.fromarray(rgb_u8, mode="RGB").save(d_path, format="PNG", compress_level=1)
        luma_vec = compute_luma_16x16(rgb_u8)
        distractor_lumas[did] = np.asarray(luma_vec, dtype=np.float64)
        distractor_records.append(
            {
                "id": did,
                "category": cat,
                "path_512": str(d_path),
                "luma_16x16": luma_vec,
            }
        )

    train_pool_ids = [rec["id"] for rec in portrait_records[:n_train_pool]]
    holdout_recs = portrait_records[n_train_pool:]
    n_s1_train = max(2, int(round(0.75 * len(train_pool_ids))))
    if n_s1_train >= len(train_pool_ids):
        n_s1_train = len(train_pool_ids) - 1

    splits: dict[str, Any] = {
        "stage1_train": train_pool_ids[:n_s1_train],
        "stage1_val": train_pool_ids[n_s1_train:],
        "stage2_train": train_pool_ids[:n_s1_train],
        "stage2_val": train_pool_ids[n_s1_train:],
        "stage3_train": list(train_pool_ids),
        "stage3_12mp": [rec["id"] for rec in portrait_records[:n_train_pool] if rec["is_12mp"]],
        "phase5_test_identities": {
            str(rec["identity_cluster"]): [rec["id"]] for rec in holdout_recs
        },
    }

    target_index_records: list[dict[str, Any]] = []
    all_pids = [rec["id"] for rec in portrait_records]
    for idx, rec in enumerate(portrait_records):
        pid = rec["id"]
        p_vec = portrait_lumas[pid]
        scored = []
        for drec in distractor_records:
            did = drec["id"]
            cos = float(np.dot(p_vec, distractor_lumas[did]))
            if cos > 0.60:
                scored.append((cos, did))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        top = scored[:10]
        if not top:
            raise AssertionError(
                f"Internal fixture error: portrait {pid} had no distractor with cos > 0.60"
            )

        phantom_pid = all_pids[(idx + 1) % len(all_pids)]
        if portrait_clusters[phantom_pid] == portrait_clusters[pid]:
            for cand in all_pids:
                if portrait_clusters[cand] != portrait_clusters[pid]:
                    phantom_pid = cand
                    break

        key_hex = hashlib.sha256(f"cloak_e2e_key:{seed}:{pid}".encode("utf-8")).hexdigest()
        target_index_records.append(
            {
                "portrait_id": pid,
                "t_sem_ids": [did for _, did in top],
                "t_sem_cosines": [round(cos, 6) for cos, _ in top],
                "phantom_p_u_id": phantom_pid,
                "key_hex": key_hex,
            }
        )

    portraits_path = manifests_dir / "portraits_master.jsonl"
    distractors_path = manifests_dir / "distractors_master.jsonl"
    splits_path = manifests_dir / "splits.json"
    target_index_path = manifests_dir / "target_index.jsonl"

    portraits_path.write_text(
        "\n".join(json.dumps(r) for r in portrait_records) + "\n",
        encoding="utf-8",
    )
    distractors_path.write_text(
        "\n".join(json.dumps(r) for r in distractor_records) + "\n",
        encoding="utf-8",
    )
    splits_path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    target_index_path.write_text(
        "\n".join(json.dumps(r) for r in target_index_records) + "\n",
        encoding="utf-8",
    )

    return {
        "data_root": data_root,
        "portraits_manifest": portraits_path,
        "distractors_manifest": distractors_path,
        "splits_json": splits_path,
        "target_index_manifest": target_index_path,
        "portraits": portrait_records,
        "distractors": distractor_records,
        "splits": splits,
        "target_index": target_index_records,
        "fixture_12mp": fixture_12mp,
    }
