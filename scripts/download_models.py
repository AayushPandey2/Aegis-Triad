#!/usr/bin/env python3
"""Download, SHA-256 verify, and cache the 13-model Aegis-Triad v5.1 roster."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloak_torch.registry import MODEL_SPECS, ModelRegistry, verify_file_sha256


def _download_with_resume(url: str, dest: Path, *, hf_token: str | None = None, force: bool = False) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 0:
        h = hashlib.sha256()
        with dest.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    part = dest.with_suffix(dest.suffix + ".part")
    resume_pos = 0 if force or not part.exists() else part.stat().st_size
    headers = {"User-Agent": "AegisTriadModelDownloader/1.0"}
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            mode = "ab" if status == 206 and resume_pos > 0 else "wb"
            with part.open(mode) as out_fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} downloading {url}: {exc.reason}") from exc

    os.replace(part, dest)
    h = hashlib.sha256()
    with dest.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and verify Aegis-Triad v5.1 pretrained models.")
    parser.add_argument("--cache-dir", type=str, default="./models_cache", help="Target model cache directory.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of model keys from MODEL_SPECS to download/verify.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print resolved model roster, URLs, and VRAM budget without downloading.")
    parser.add_argument("--verify-only", action="store_true", help="Verify cached weights and exit non-zero if any are missing/corrupt.")
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN"), help="Optional HuggingFace token for gated repos (e.g., FLUX.1-schnell).")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    registry = ModelRegistry(args.cache_dir)
    selected = args.models if args.models else list(MODEL_SPECS.keys())
    unknown = [k for k in selected if k not in MODEL_SPECS]
    if unknown:
        print(f"Unknown model keys: {unknown}", file=sys.stderr)
        return 2

    if args.dry_run:
        total_vram = sum(MODEL_SPECS[k].vram_gb for k in selected)
        print(f"Aegis-Triad v5.1 Model Roster ({len(selected)} entries, nominal {total_vram:.2f} GB):")
        for k in selected:
            spec = MODEL_SPECS[k]
            dest = registry.weight_path(k)
            tag = "trainable" if spec.trainable else f"url={spec.url or 'local'}"
            print(f"  - {spec.key:22s} [{spec.role:22s}] {spec.vram_gb:4.2f} GB  -> {dest} ({tag})")
        return 0

    if args.verify_only:
        status = registry.verify_cache(selected)
        print(json.dumps(status, indent=2))
        return 0 if status["ok"] else 1

    manifest_path = Path(args.cache_dir) / "model_cache_manifest.json"
    manifest: dict[str, dict[str, str]] = {"sha256": {}}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {"sha256": {}}
    sha_map = manifest.setdefault("sha256", {})

    for k in selected:
        spec = MODEL_SPECS[k]
        if spec.trainable or not spec.url:
            print(f"[skip-local] {spec.key} ({spec.role})")
            continue
        dest = registry.weight_path(k)
        print(f"[download] {spec.key} <- {spec.url}")
        digest = _download_with_resume(spec.url, dest, hf_token=args.hf_token, force=args.force)
        if spec.sha256 and not verify_file_sha256(dest, spec.sha256):
            print(f"[error] SHA-256 mismatch for {spec.key}: got {digest}, expected {spec.sha256}", file=sys.stderr)
            return 1
        sha_map[k] = digest
        print(f"[ok] {spec.key} sha256={digest[:16]}...")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
