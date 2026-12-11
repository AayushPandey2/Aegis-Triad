"""Shared schemas, atomic I/O, resumable HTTP downloads, and image utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Iterable, Iterator, Sequence, TypeVar

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError
import requests

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloak.color import BT709_WEIGHTS, srgb_to_lab

T = TypeVar("T")

VALID_PORTRAIT_SOURCES: tuple[str, ...] = ("ffhq", "fairface", "celebahq", "raw12mp")
VALID_DISTRACTOR_CATEGORIES: tuple[str, ...] = (
    "met_busts",
    "wikiart",
    "inaturalist",
    "unsplash",
    "dtd",
)
MIN_12MP_PIXELS: int = 12_000_000
MIN_12MP_ALLOWABLE_PIXELS: int = 10_000_000
DEFAULT_USER_AGENT: str = (
    "CloakDatasetCurator/1.0 (+https://github.com/cloak-project; research-pipeline)"
)

# Canonical 5-point landmarks in 512x512 FFHQ-compatible framing preserving >= 64 px
# outer margin for the 48 px raised-cosine F_geo taper.
CANONICAL_5PT_512: tuple[tuple[float, float], ...] = (
    (203.7, 204.2),  # left_eye
    (307.7, 203.6),  # right_eye
    (256.0, 263.3),  # nose
    (213.3, 324.2),  # left_mouth
    (299.4, 323.7),  # right_mouth
)

PORTRAIT_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "source",
        "path",
        "aligned_512_path",
        "fitzpatrick",
        "identity_cluster",
        "is_12mp",
        "bbox",
        "landmarks",
        "mask_path",
    }
)
DISTRACTOR_RECORD_KEYS: frozenset[str] = frozenset(
    {"id", "category", "path_512", "luma_16x16"}
)
SPLITS_KEYS: frozenset[str] = frozenset(
    {
        "stage1_train",
        "stage1_val",
        "stage2_train",
        "stage2_val",
        "stage3_train",
        "stage3_12mp",
        "phase5_test_identities",
    }
)
TARGET_INDEX_KEYS: frozenset[str] = frozenset(
    {"portrait_id", "t_sem_ids", "t_sem_cosines", "phantom_p_u_id", "key_hex"}
)

_SRGB_PROFILE = ImageCms.createProfile("sRGB")


class ChecksumMismatchError(ValueError):
    """Raised when a downloaded file fails SHA-256 verification."""


@dataclass(frozen=True, slots=True)
class PortraitRecord:
    """Schema-compliant record for manifests/portraits_master.jsonl."""

    id: str
    source: str
    path: str
    aligned_512_path: str
    fitzpatrick: int | None
    identity_cluster: int
    is_12mp: bool
    bbox: list[float]
    landmarks: list[list[float]]
    mask_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, rec: dict[str, Any]) -> "PortraitRecord":
        return validate_portrait_record(rec)


@dataclass(frozen=True, slots=True)
class DistractorRecord:
    """Schema-compliant record for manifests/distractors_master.jsonl."""

    id: str
    category: str
    path_512: str
    luma_16x16: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, rec: dict[str, Any]) -> "DistractorRecord":
        return validate_distractor_record(rec)


@dataclass(frozen=True, slots=True)
class SplitsManifest:
    """Schema-compliant record for manifests/splits.json."""

    stage1_train: list[str]
    stage1_val: list[str]
    stage2_train: list[str]
    stage2_val: list[str]
    stage3_train: list[str]
    stage3_12mp: list[str]
    phase5_test_identities: dict[str, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SplitsManifest":
        return validate_splits(data)


@dataclass(frozen=True, slots=True)
class TargetIndexRecord:
    """Schema-compliant record for manifests/target_index.jsonl."""

    portrait_id: str
    t_sem_ids: list[str]
    t_sem_cosines: list[float]
    phantom_p_u_id: str
    key_hex: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, rec: dict[str, Any]) -> "TargetIndexRecord":
        return validate_target_index_record(rec)


@dataclass(frozen=True, slots=True)
class DetectedFace:
    """Detected bounding box and 5-point landmarks in image pixel coordinates."""

    bbox: list[float]
    landmarks: list[list[float]]
    confidence: float


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_data_path(data_root: Path | str, path_str: str) -> Path:
    """Resolve a manifest path relative to data_root, passing absolute paths through."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return Path(data_root) / p


def to_relative_posix(data_root: Path | str, target_path: Path | str) -> str:
    """Convert target_path under data_root into a normalized POSIX relative path."""
    root = Path(data_root).resolve()
    target = Path(target_path).resolve()
    try:
        rel = target.relative_to(root)
        return rel.as_posix()
    except ValueError:
        return target.as_posix()


def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    """Atomically write JSON via temp file + flush + fsync + os.replace."""
    ensure_dir(path.parent)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=indent, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    """Atomically write JSONL via temp file + flush + fsync + os.replace."""
    ensure_dir(path.parent)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_json(path: Path) -> Any:
    """Load and parse a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load all records from a JSONL file."""
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object, got {type(obj).__name__}")
            records.append(obj)
    return records


def merge_jsonl_by_id(
    existing: Sequence[dict[str, Any]],
    new_records: Sequence[dict[str, Any]],
    id_key: str = "id",
) -> list[dict[str, Any]]:
    """Deterministic insertion-ordered upsert keyed by id_key."""
    merged: dict[str, dict[str, Any]] = {}
    for rec in existing:
        key = str(rec[id_key])
        merged[key] = rec
    for rec in new_records:
        key = str(rec[id_key])
        merged[key] = rec
    return list(merged.values())


def progress_iter(
    iterable: Iterable[T],
    *,
    total: int | None = None,
    desc: str = "",
    disable: bool = False,
) -> Iterator[T]:
    """Iterate with tqdm if installed, else yield directly."""
    if disable:
        yield from iterable
        return
    try:
        from tqdm import tqdm

        yield from tqdm(iterable, total=total, desc=desc, dynamic_ncols=True)
    except ImportError:
        yield from iterable


def validate_portrait_record(
    rec: dict[str, Any],
    *,
    data_root: Path | None = None,
    check_files: bool = False,
    min_12mp_pixels: int = MIN_12MP_ALLOWABLE_PIXELS,
) -> PortraitRecord:
    """Validate a manifests/portraits_master.jsonl record against Interface Contracts 4."""
    if not isinstance(rec, dict):
        raise ValueError(f"Expected dict for PortraitRecord, got {type(rec).__name__}")
    missing = PORTRAIT_RECORD_KEYS - set(rec.keys())
    extra = set(rec.keys()) - PORTRAIT_RECORD_KEYS
    if missing or extra:
        raise ValueError(
            f"PortraitRecord schema key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )

    pid = rec["id"]
    if not isinstance(pid, str) or not pid.strip():
        raise ValueError(f"Invalid portrait id: {pid!r}")

    source = rec["source"]
    if source not in VALID_PORTRAIT_SOURCES:
        raise ValueError(f"Invalid portrait source {source!r}; expected one of {VALID_PORTRAIT_SOURCES}")

    path_str = rec["path"]
    aligned_str = rec["aligned_512_path"]
    if not isinstance(path_str, str) or not path_str:
        raise ValueError(f"Invalid path for {pid}: {path_str!r}")
    if not isinstance(aligned_str, str) or not aligned_str:
        raise ValueError(f"Invalid aligned_512_path for {pid}: {aligned_str!r}")

    fitz = rec["fitzpatrick"]
    if fitz is not None:
        if not _is_strict_int(fitz) or not (1 <= fitz <= 6):
            raise ValueError(f"Invalid fitzpatrick for {pid}: {fitz!r}")

    cluster_id = rec["identity_cluster"]
    if not _is_strict_int(cluster_id):
        raise ValueError(f"Invalid identity_cluster for {pid}: {cluster_id!r}")

    is_12mp = rec["is_12mp"]
    if not isinstance(is_12mp, bool):
        raise ValueError(f"Invalid is_12mp for {pid}: {is_12mp!r}")

    bbox_raw = rec["bbox"]
    if not isinstance(bbox_raw, list) or len(bbox_raw) != 4:
        raise ValueError(f"Invalid bbox for {pid}: {bbox_raw!r}")
    if not all(_is_finite_number(v) for v in bbox_raw):
        raise ValueError(f"Non-finite bbox values for {pid}: {bbox_raw!r}")
    bbox = [float(v) for v in bbox_raw]
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError(f"Degenerate bbox for {pid}: {bbox!r}")

    lm_raw = rec["landmarks"]
    if not isinstance(lm_raw, list) or len(lm_raw) < 5:
        raise ValueError(f"Invalid landmarks for {pid}: expected >= 5 points")
    landmarks: list[list[float]] = []
    for pt in lm_raw:
        if not isinstance(pt, list) or len(pt) != 2 or not all(_is_finite_number(v) for v in pt):
            raise ValueError(f"Invalid landmark point for {pid}: {pt!r}")
        landmarks.append([float(pt[0]), float(pt[1])])

    mask_path = rec["mask_path"]
    if mask_path is not None and (not isinstance(mask_path, str) or not mask_path):
        raise ValueError(f"Invalid mask_path for {pid}: {mask_path!r}")

    if check_files:
        if data_root is None:
            raise ValueError("data_root is required when check_files=True")
        raw_file = resolve_data_path(data_root, path_str)
        if not raw_file.is_file():
            raise FileNotFoundError(f"Missing raw portrait file for {pid}: {raw_file}")
        with Image.open(raw_file) as im_raw:
            im_raw = ImageOps.exif_transpose(im_raw)
            rw, rh = im_raw.size
        if is_12mp and (rw * rh) < min_12mp_pixels:
            raise ValueError(
                f"Portrait {pid} marked is_12mp=True but has {rw}x{rh}={rw * rh} < {min_12mp_pixels} px"
            )
        if not is_12mp and (rw * rh) >= min_12mp_pixels:
            raise ValueError(
                f"Portrait {pid} has {rw}x{rh}={rw * rh} >= {min_12mp_pixels} px but is_12mp=False"
            )

        aligned_file = resolve_data_path(data_root, aligned_str)
        if not aligned_file.is_file():
            raise FileNotFoundError(f"Missing aligned_512 file for {pid}: {aligned_file}")
        with Image.open(aligned_file) as im_al:
            if im_al.size != (512, 512) or im_al.mode != "RGB":
                raise ValueError(
                    f"Aligned portrait {pid} must be (512, 512) RGB, got {im_al.size} {im_al.mode}"
                )

        if mask_path is not None:
            mask_file = resolve_data_path(data_root, mask_path)
            if not mask_file.is_file():
                raise FileNotFoundError(f"Missing mask file for {pid}: {mask_file}")
            with Image.open(mask_file) as im_mask:
                if im_mask.size[0] <= 0 or im_mask.size[1] <= 0:
                    raise ValueError(f"Invalid mask dimensions for {pid}: {im_mask.size}")

    return PortraitRecord(
        id=pid,
        source=source,
        path=path_str,
        aligned_512_path=aligned_str,
        fitzpatrick=fitz,
        identity_cluster=cluster_id,
        is_12mp=is_12mp,
        bbox=bbox,
        landmarks=landmarks,
        mask_path=mask_path,
    )


def validate_distractor_record(
    rec: dict[str, Any],
    *,
    data_root: Path | None = None,
    check_files: bool = False,
) -> DistractorRecord:
    """Validate a manifests/distractors_master.jsonl record against Interface Contracts 4."""
    if not isinstance(rec, dict):
        raise ValueError(f"Expected dict for DistractorRecord, got {type(rec).__name__}")
    missing = DISTRACTOR_RECORD_KEYS - set(rec.keys())
    extra = set(rec.keys()) - DISTRACTOR_RECORD_KEYS
    if missing or extra:
        raise ValueError(
            f"DistractorRecord schema key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )

    did = rec["id"]
    if not isinstance(did, str) or not did.strip():
        raise ValueError(f"Invalid distractor id: {did!r}")

    cat = rec["category"]
    if cat not in VALID_DISTRACTOR_CATEGORIES:
        raise ValueError(
            f"Invalid distractor category {cat!r}; expected one of {VALID_DISTRACTOR_CATEGORIES}"
        )

    path_512 = rec["path_512"]
    if not isinstance(path_512, str) or not path_512:
        raise ValueError(f"Invalid path_512 for {did}: {path_512!r}")

    luma_raw = rec["luma_16x16"]
    if not isinstance(luma_raw, list) or len(luma_raw) != 256:
        raise ValueError(f"luma_16x16 for {did} must have length 256")
    luma: list[float] = []
    for v in luma_raw:
        if not _is_finite_number(v):
            raise ValueError(f"Non-finite luma value in {did}: {v!r}")
        fv = float(v)
        if fv < -1e-6 or fv > 1.0 + 1e-6:
            raise ValueError(f"Out-of-range luma value in {did}: {fv}")
        luma.append(min(1.0, max(0.0, fv)))

    if check_files:
        if data_root is None:
            raise ValueError("data_root is required when check_files=True")
        fpath = resolve_data_path(data_root, path_512)
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing distractor file for {did}: {fpath}")
        with Image.open(fpath) as im:
            if im.size != (512, 512) or im.mode != "RGB":
                raise ValueError(
                    f"Distractor {did} must be (512, 512) RGB, got {im.size} {im.mode}"
                )

    return DistractorRecord(id=did, category=cat, path_512=path_512, luma_16x16=luma)


def validate_splits(data: dict[str, Any]) -> SplitsManifest:
    """Validate manifests/splits.json against Interface Contracts 4."""
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict for SplitsManifest, got {type(data).__name__}")
    missing = SPLITS_KEYS - set(data.keys())
    extra = set(data.keys()) - SPLITS_KEYS
    if missing or extra:
        raise ValueError(
            f"SplitsManifest key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )

    list_fields = (
        "stage1_train",
        "stage1_val",
        "stage2_train",
        "stage2_val",
        "stage3_train",
        "stage3_12mp",
    )
    parsed_lists: dict[str, list[str]] = {}
    for key in list_fields:
        val = data[key]
        if not isinstance(val, list) or not all(isinstance(x, str) and x for x in val):
            raise ValueError(f"splits.{key} must be a list of non-empty strings")
        parsed_lists[key] = list(val)

    p5 = data["phase5_test_identities"]
    if not isinstance(p5, dict):
        raise ValueError("splits.phase5_test_identities must be a dict")
    parsed_p5: dict[str, list[str]] = {}
    for cid, pids in p5.items():
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"Invalid phase5 cluster key: {cid!r}")
        if not isinstance(pids, list) or not pids or not all(isinstance(x, str) and x for x in pids):
            raise ValueError(f"Invalid portrait list for phase5 cluster {cid}: {pids!r}")
        parsed_p5[cid] = list(pids)

    return SplitsManifest(
        stage1_train=parsed_lists["stage1_train"],
        stage1_val=parsed_lists["stage1_val"],
        stage2_train=parsed_lists["stage2_train"],
        stage2_val=parsed_lists["stage2_val"],
        stage3_train=parsed_lists["stage3_train"],
        stage3_12mp=parsed_lists["stage3_12mp"],
        phase5_test_identities=parsed_p5,
    )


def validate_target_index_record(
    rec: dict[str, Any],
    *,
    min_cosine: float = 0.60,
    max_targets: int = 10,
) -> TargetIndexRecord:
    """Validate a manifests/target_index.jsonl record against Interface Contracts 4."""
    if not isinstance(rec, dict):
        raise ValueError(f"Expected dict for TargetIndexRecord, got {type(rec).__name__}")
    missing = TARGET_INDEX_KEYS - set(rec.keys())
    extra = set(rec.keys()) - TARGET_INDEX_KEYS
    if missing or extra:
        raise ValueError(
            f"TargetIndexRecord key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )

    pid = rec["portrait_id"]
    if not isinstance(pid, str) or not pid.strip():
        raise ValueError(f"Invalid portrait_id: {pid!r}")

    t_ids = rec["t_sem_ids"]
    t_cos = rec["t_sem_cosines"]
    if (
        not isinstance(t_ids, list)
        or not (1 <= len(t_ids) <= max_targets)
        or not all(isinstance(x, str) and x for x in t_ids)
    ):
        raise ValueError(f"Invalid t_sem_ids for {pid}: {t_ids!r}")
    if len(set(t_ids)) != len(t_ids):
        raise ValueError(f"Duplicate distractor IDs in t_sem_ids for {pid}: {t_ids!r}")

    if not isinstance(t_cos, list) or len(t_cos) != len(t_ids):
        raise ValueError(f"t_sem_cosines length mismatch for {pid}")
    cosines: list[float] = []
    for c in t_cos:
        if not _is_finite_number(c):
            raise ValueError(f"Non-finite cosine for {pid}: {c!r}")
        fc = float(c)
        if fc <= min_cosine:
            raise ValueError(
                f"Cosine {fc} <= {min_cosine} for {pid}; padding below threshold is forbidden"
            )
        cosines.append(fc)

    for prev, nxt in zip(cosines, cosines[1:]):
        if prev < nxt - 1e-12:
            raise ValueError(f"t_sem_cosines must be sorted descending for {pid}: {cosines}")

    pu = rec["phantom_p_u_id"]
    if not isinstance(pu, str) or not pu.strip() or pu == pid:
        raise ValueError(f"Invalid phantom_p_u_id for {pid}: {pu!r}")

    key_hex = rec["key_hex"]
    if not isinstance(key_hex, str) or len(key_hex) < 32:
        raise ValueError(f"Invalid key_hex length for {pid}")
    try:
        bytes.fromhex(key_hex)
    except ValueError as exc:
        raise ValueError(f"Invalid hex in key_hex for {pid}") from exc

    return TargetIndexRecord(
        portrait_id=pid,
        t_sem_ids=list(t_ids),
        t_sem_cosines=cosines,
        phantom_p_u_id=pu,
        key_hex=key_hex,
    )


class RateLimiter:
    """Thread-safe minimum-interval rate limiter for external APIs."""

    def __init__(self, min_interval_s: float) -> None:
        if min_interval_s < 0.0:
            raise ValueError("min_interval_s must be >= 0")
        self.min_interval_s = float(min_interval_s)
        self._lock = threading.Lock()
        self._last_ts = 0.0

    def wait(self) -> None:
        if self.min_interval_s <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = (self._last_ts + self.min_interval_s) - now
            if sleep_for > 0.0:
                time.sleep(sleep_for)
            self._last_ts = time.monotonic()


def build_http_session(user_agent: str = DEFAULT_USER_AGENT) -> requests.Session:
    """Create a pooled requests.Session with a research User-Agent."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "*/*",
        }
    )
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_retry_after(resp: requests.Response) -> float:
    raw = resp.headers.get("Retry-After")
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return 0.0


def _backoff_delay(attempt: int, base: float, cap: float, retry_after: float = 0.0) -> float:
    exp = min(cap, base * (2.0**attempt))
    jitter = random.uniform(0.0, 0.25 * exp)
    return max(retry_after, exp + jitter)


def download_file(
    url: str,
    dest_path: Path,
    *,
    session: requests.Session | None = None,
    expected_sha256: str | None = None,
    resume: bool = True,
    max_retries: int = 5,
    connect_timeout: float = 15.0,
    read_timeout: float = 60.0,
    backoff_base: float = 1.5,
    backoff_max: float = 60.0,
    headers: dict[str, str] | None = None,
    rate_limiter: RateLimiter | None = None,
) -> Path:
    """Stream-download a URL with Range-resume, retries, optional SHA-256 check, and atomic replace."""
    ensure_dir(dest_path.parent)
    expected_lower = expected_sha256.lower() if expected_sha256 else None

    if dest_path.exists() and dest_path.stat().st_size > 0:
        if expected_lower is None or sha256_file(dest_path) == expected_lower:
            return dest_path
        dest_path.unlink()

    sess = session or build_http_session()
    part_path = dest_path.with_name(dest_path.name + ".part")
    retryable_codes = {429, 500, 502, 503, 504}
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        if rate_limiter is not None:
            rate_limiter.wait()

        offset = part_path.stat().st_size if (resume and part_path.exists()) else 0
        req_headers = dict(headers) if headers else {}
        if offset > 0:
            req_headers["Range"] = f"bytes={offset}-"

        try:
            with sess.get(
                url,
                stream=True,
                timeout=(connect_timeout, read_timeout),
                headers=req_headers,
            ) as resp:
                status = resp.status_code

                if status == 416:
                    content_range = resp.headers.get("Content-Range", "")
                    total_bytes: int | None = None
                    if "/" in content_range:
                        tail = content_range.rsplit("/", 1)[-1].strip()
                        if tail.isdigit():
                            total_bytes = int(tail)
                    if total_bytes is not None and offset == total_bytes:
                        break
                    part_path.unlink(missing_ok=True)
                    continue

                if status in retryable_codes:
                    delay = _backoff_delay(
                        attempt, backoff_base, backoff_max, _parse_retry_after(resp)
                    )
                    if attempt < max_retries:
                        time.sleep(delay)
                        continue
                    resp.raise_for_status()

                if status == 206:
                    mode = "ab"
                elif status == 200:
                    mode = "wb"
                else:
                    resp.raise_for_status()
                    mode = "wb"

                expected_chunk_total: int | None = None
                cl_hdr = resp.headers.get("Content-Length")
                if cl_hdr and cl_hdr.isdigit():
                    expected_chunk_total = int(cl_hdr)

                written = 0
                with open(part_path, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
                            written += len(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())

                if expected_chunk_total is not None and written < expected_chunk_total:
                    raise EOFError(
                        f"Incomplete download for {url}: got {written}/{expected_chunk_total} bytes"
                    )
                break

        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
            EOFError,
        ) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(_backoff_delay(attempt, backoff_base, backoff_max))
    else:
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Download failed after {max_retries} retries: {url}")

    if expected_lower is not None:
        actual = sha256_file(part_path)
        if actual != expected_lower:
            part_path.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {dest_path.name}: expected {expected_lower}, got {actual}"
            )

    os.replace(part_path, dest_path)
    return dest_path


def fetch_json(
    url: str,
    *,
    session: requests.Session | None = None,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 5,
    timeout: float = 30.0,
    backoff_base: float = 1.5,
    backoff_max: float = 60.0,
    rate_limiter: RateLimiter | None = None,
) -> Any:
    """Fetch JSON from a URL with rate-limiting and retry/backoff on 429/5xx."""
    sess = session or build_http_session()
    retryable_codes = {429, 500, 502, 503, 504}
    for attempt in range(max_retries + 1):
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            resp = sess.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in retryable_codes:
                if attempt < max_retries:
                    time.sleep(
                        _backoff_delay(
                            attempt, backoff_base, backoff_max, _parse_retry_after(resp)
                        )
                    )
                    continue
                resp.raise_for_status()
            resp.raise_for_status()
            return resp.json()
        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
            ValueError,
        ):
            if attempt >= max_retries:
                raise
            time.sleep(_backoff_delay(attempt, backoff_base, backoff_max))
    raise RuntimeError(f"Failed to fetch JSON from {url}")


def _apply_icc_to_srgb(im: Image.Image, icc_bytes: bytes | None) -> Image.Image:
    if not icc_bytes:
        return im.convert("RGB") if im.mode != "RGB" else im
    try:
        src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        if im.mode == "CMYK":
            return ImageCms.profileToProfile(
                im, src_profile, _SRGB_PROFILE, outputMode="RGB"
            )
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        return ImageCms.profileToProfile(
            im, src_profile, _SRGB_PROFILE, outputMode="RGB"
        )
    except (ImageCms.PyCMSError, ValueError, OSError):
        return im.convert("RGB")


def sanitize_to_srgb_image(
    src: Path | str | Image.Image,
    *,
    min_side: int = 64,
    min_std: float = 1e-3,
    max_pixels: int = 178_956_970,
) -> Image.Image:
    """Decode, EXIF-transpose, convert ICC profile to IEC sRGB 8-bit RGB, and validate."""
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        if isinstance(src, Image.Image):
            im = src.copy()
            src_label = "<in-memory>"
        else:
            src_label = str(src)
            try:
                with Image.open(src) as opened:
                    opened.load()
                    im = opened.copy()
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
                raise ValueError(f"Corrupt or unreadable image: {src_label}") from exc

        im = ImageOps.exif_transpose(im)
        w, h = im.size
        if min(w, h) < min_side:
            raise ValueError(
                f"Image {src_label} too small ({w}x{h} < min_side={min_side})"
            )

        icc = im.info.get("icc_profile")

        if im.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
            arr = np.asarray(im, dtype=np.float32)
            max_val = float(np.max(arr)) if arr.size else 0.0
            min_val = float(np.min(arr)) if arr.size else 0.0
            if im.mode == "F":
                if max_val <= 1.0 and min_val >= 0.0:
                    arr = arr * 255.0
                elif max_val > min_val:
                    arr = (arr - min_val) * (255.0 / (max_val - min_val))
            elif max_val > 255.0:
                arr = arr * (255.0 / 65535.0)
            u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
            im = Image.fromarray(u8).convert("RGB")
        elif im.mode == "P":
            if "transparency" in im.info:
                im = im.convert("RGBA")
            else:
                im = im.convert("RGB")

        if im.mode in ("RGBA", "LA", "PA"):
            rgba = im.convert("RGBA")
            rgb_part = _apply_icc_to_srgb(rgba.convert("RGB"), icc)
            alpha = rgba.getchannel("A")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgb_part, mask=alpha)
            out = bg
        elif im.mode == "CMYK":
            out = _apply_icc_to_srgb(im, icc)
        else:
            out = _apply_icc_to_srgb(im, icc)

        if out.mode != "RGB":
            out = out.convert("RGB")

        std_val = float(np.std(np.asarray(out, dtype=np.float32)))
        if not math.isfinite(std_val) or std_val < min_std:
            raise ValueError(f"Degenerate constant image: {src_label} (std={std_val:.4e})")

        clean = Image.frombytes("RGB", out.size, out.tobytes())
        return clean
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


def normalize_distractor_512(im: Image.Image) -> Image.Image:
    """Center-crop largest square and resize with Lanczos to (512, 512) RGB."""
    rgb = im.convert("RGB") if im.mode != "RGB" else im
    w, h = rgb.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = rgb.crop((left, top, left + side, top + side))
    return cropped.resize((512, 512), Image.Resampling.LANCZOS)


def fit_similarity_transform_2d(
    src_pts: Sequence[Sequence[float]] | NDArray[np.float64],
    dst_pts: Sequence[Sequence[float]] | NDArray[np.float64],
) -> tuple[float, float, float, float, float, float]:
    """Fit 4-DOF similarity transform dst = s*R*src + t and return inverse PIL AFFINE 6-tuple."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise ValueError(f"Invalid point sets for similarity fit: {src.shape} vs {dst.shape}")

    n = src.shape[0]
    a_mat = np.zeros((2 * n, 4), dtype=np.float64)
    b_vec = np.zeros((2 * n,), dtype=np.float64)
    for i in range(n):
        x, y = src[i]
        u, v = dst[i]
        a_mat[2 * i] = [x, -y, 1.0, 0.0]
        a_mat[2 * i + 1] = [y, x, 0.0, 1.0]
        b_vec[2 * i] = u
        b_vec[2 * i + 1] = v

    params, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    a, b, tx, ty = [float(p) for p in params]
    det = a * a + b * b
    if det <= 1e-12:
        raise ValueError("Degenerate similarity transform (zero scale).")

    inv_a = a / det
    inv_b = b / det
    inv_tx = -(inv_a * tx + inv_b * ty)
    inv_ty = -(-inv_b * tx + inv_a * ty)
    return (inv_a, inv_b, inv_tx, -inv_b, inv_a, inv_ty)


def _crop_with_edge_pad(im: Image.Image, x0: int, y0: int, x1: int, y1: int) -> Image.Image:
    """Extract box [x0, y0, x1, y1) from im, replicating border pixels if outside bounds."""
    w, h = im.size
    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        return im.crop((x0, y0, x1, y1))

    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(w, x1)
    iy1 = min(h, y1)
    if ix1 <= ix0 or iy1 <= iy0:
        # Fallback if completely outside: resize full image
        return im.resize((max(1, x1 - x0), max(1, y1 - y0)), Image.Resampling.BILINEAR)

    sub = np.asarray(im.crop((ix0, iy0, ix1, iy1)), dtype=np.uint8)
    pad_left = ix0 - x0
    pad_top = iy0 - y0
    pad_right = x1 - ix1
    pad_bottom = y1 - iy1
    padded = np.pad(
        sub,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="edge",
    )
    return Image.fromarray(padded, mode="RGB")


def align_portrait_512(
    im: Image.Image,
    bbox: Sequence[float] | None,
    landmarks: Sequence[Sequence[float]] | None,
) -> tuple[Image.Image, list[float], list[list[float]]]:
    """Align a portrait to 512x512 FFHQ-compatible framing preserving >= 48 px F_geo skirt."""
    rgb = im.convert("RGB") if im.mode != "RGB" else im
    w, h = rgb.size

    resolved_bbox: list[float]
    if bbox is not None and len(bbox) == 4:
        resolved_bbox = [float(v) for v in bbox]
    else:
        resolved_bbox = [0.2 * w, 0.18 * h, 0.8 * w, 0.85 * h]

    resolved_landmarks: list[list[float]]
    if landmarks is not None and len(landmarks) >= 5:
        resolved_landmarks = [[float(p[0]), float(p[1])] for p in landmarks[:5]]
        src_pts = np.asarray(resolved_landmarks, dtype=np.float64)
        dst_pts = np.asarray(CANONICAL_5PT_512, dtype=np.float64)

        inv_coeffs = fit_similarity_transform_2d(src_pts, dst_pts)
        ia, ib, itx, _, _, ity = inv_coeffs

        # Compute bounding region in source image needed for all 4 corners of 512x512 output
        corners_out = np.array(
            [[0.0, 0.0], [512.0, 0.0], [0.0, 512.0], [512.0, 512.0]], dtype=np.float64
        )
        xs_in = ia * corners_out[:, 0] + ib * corners_out[:, 1] + itx
        ys_in = -ib * corners_out[:, 0] + ia * corners_out[:, 1] + ity
        margin = 8
        cx0 = int(math.floor(float(np.min(xs_in)))) - margin
        cy0 = int(math.floor(float(np.min(ys_in)))) - margin
        cx1 = int(math.ceil(float(np.max(xs_in)))) + margin
        cy1 = int(math.ceil(float(np.max(ys_in)))) + margin

        patch = _crop_with_edge_pad(rgb, cx0, cy0, cx1, cy1)
        shifted_src = src_pts - np.array([float(cx0), float(cy0)], dtype=np.float64)
        local_coeffs = fit_similarity_transform_2d(shifted_src, dst_pts)
        aligned = patch.transform(
            (512, 512),
            Image.Transform.AFFINE,
            local_coeffs,
            resample=Image.Resampling.BICUBIC,
        )
        return aligned, resolved_bbox, resolved_landmarks

    # BBox-only fallback: 1.55x square crop centered slightly above midpoint
    x1, y1, x2, y2 = resolved_bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    side = 1.55 * max(bw, bh)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) - 0.04 * bh
    half = 0.5 * side
    patch = _crop_with_edge_pad(
        rgb,
        int(round(cx - half)),
        int(round(cy - half)),
        int(round(cx + half)),
        int(round(cy + half)),
    )
    aligned = patch.resize((512, 512), Image.Resampling.LANCZOS)
    resolved_landmarks = [
        [x1 + 0.32 * bw, y1 + 0.36 * bh],
        [x1 + 0.68 * bw, y1 + 0.36 * bh],
        [x1 + 0.50 * bw, y1 + 0.55 * bh],
        [x1 + 0.36 * bw, y1 + 0.74 * bh],
        [x1 + 0.64 * bw, y1 + 0.74 * bh],
    ]
    return aligned, resolved_bbox, resolved_landmarks


def compute_luma_16x16(img_or_path: Image.Image | Path | str) -> list[float]:
    """Compute exact 16x16 BT.709 luminance vector (256 floats in [0, 1]) via 32x32 block mean."""
    if isinstance(img_or_path, Image.Image):
        im = img_or_path
        rgb = im.convert("RGB") if im.mode != "RGB" else im
        if rgb.size != (512, 512):
            rgb = rgb.resize((512, 512), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float64) / 255.0
    else:
        with Image.open(img_or_path) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
            if rgb.size != (512, 512):
                rgb = rgb.resize((512, 512), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float64) / 255.0

    y = arr @ BT709_WEIGHTS
    grid = y.reshape(16, 32, 16, 32).mean(axis=(1, 3)).reshape(256)
    grid = np.clip(grid, 0.0, 1.0)
    return [round(float(v), 7) for v in grid]


def _ita_to_fitzpatrick(ita_deg: float) -> int:
    if ita_deg > 55.0:
        return 1
    if ita_deg > 41.0:
        return 2
    if ita_deg > 28.0:
        return 3
    if ita_deg > 10.0:
        return 4
    if ita_deg > -30.0:
        return 5
    return 6


def estimate_fitzpatrick_ita(
    img_rgb: Image.Image,
    bbox: Sequence[float] | None = None,
    landmarks: Sequence[Sequence[float]] | None = None,
) -> int:
    """Estimate Fitzpatrick skin phototype (1..6) using Individual Typology Angle (ITA deg)."""
    rgb = img_rgb.convert("RGB") if img_rgb.mode != "RGB" else img_rgb
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.float64) / 255.0

    samples: list[NDArray[np.float64]] = []
    if landmarks is not None and len(landmarks) >= 5:
        le = np.asarray(landmarks[0], dtype=np.float64)
        re = np.asarray(landmarks[1], dtype=np.float64)
        nose = np.asarray(landmarks[2], dtype=np.float64)
        inter_eye = max(12.0, float(np.linalg.norm(re - le)))
        r = max(4, int(round(0.22 * inter_eye)))

        # Left cheek, right cheek, and forehead skin patches
        centers = [
            (0.55 * le[0] + 0.45 * nose[0] - 0.18 * inter_eye, 0.35 * le[1] + 0.65 * nose[1]),
            (0.55 * re[0] + 0.45 * nose[0] + 0.18 * inter_eye, 0.35 * re[1] + 0.65 * nose[1]),
            (0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1]) - 0.42 * inter_eye),
        ]
        for cx, cy in centers:
            x0 = max(0, int(round(cx - r)))
            x1 = min(w, int(round(cx + r)))
            y0 = max(0, int(round(cy - r)))
            y1 = min(h, int(round(cy + r)))
            if x1 > x0 and y1 > y0:
                samples.append(arr[y0:y1, x0:x1].reshape(-1, 3))

    if not samples:
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        else:
            x1, y1, x2, y2 = 0.25 * w, 0.20 * h, 0.75 * w, 0.80 * h
        bw = max(8.0, x2 - x1)
        bh = max(8.0, y2 - y1)
        cx0 = max(0, int(round(x1 + 0.27 * bw)))
        cx1 = min(w, int(round(x1 + 0.73 * bw)))
        cy0 = max(0, int(round(y1 + 0.28 * bh)))
        cy1 = min(h, int(round(y1 + 0.72 * bh)))
        if cx1 <= cx0 or cy1 <= cy0:
            cx0, cy0, cx1, cy1 = 0, 0, w, h
        samples.append(arr[cy0:cy1, cx0:cx1].reshape(-1, 3))

    pixels = np.concatenate(samples, axis=0)
    if pixels.shape[0] > 4096:
        step = max(1, pixels.shape[0] // 4096)
        pixels = pixels[::step]

    lab = srgb_to_lab(pixels, clip=True)
    l_star = lab[:, 0]
    a_star = lab[:, 1]
    b_star = lab[:, 2]

    skin_mask = (a_star > 0.0) & (b_star > 2.0) & (l_star > 8.0) & (l_star < 96.0)
    if int(np.sum(skin_mask)) >= 16:
        l_sel = l_star[skin_mask]
        b_sel = b_star[skin_mask]
    else:
        l_sel = l_star
        b_sel = b_star

    q15, q85 = np.percentile(l_sel, [15.0, 85.0])
    mid_mask = (l_sel >= q15) & (l_sel <= q85)
    if int(np.sum(mid_mask)) >= 8:
        l_sel = l_sel[mid_mask]
        b_sel = b_sel[mid_mask]

    l_med = float(np.median(l_sel))
    b_med = float(np.median(b_sel))
    ita = math.degrees(math.atan2(l_med - 50.0, max(b_med, 1e-3)))
    return _ita_to_fitzpatrick(ita)


class FaceDetector:
    """Lazy face detector supporting MTCNN, InsightFace, and opt-in heuristic fallback."""

    def __init__(
        self,
        backend: str = "auto",
        *,
        device: str = "auto",
        allow_heuristic: bool = False,
        models_dir: Path | None = None,
    ) -> None:
        self.requested_backend = backend
        self.device = device
        self.allow_heuristic = allow_heuristic
        self.models_dir = models_dir
        self._resolved_backend: str | None = None
        self._detector: Any = None

    def _resolve(self) -> str:
        if self._resolved_backend is not None:
            return self._resolved_backend

        order = (
            ["mtcnn", "insightface"]
            if self.requested_backend == "auto"
            else [self.requested_backend]
        )

        for name in order:
            if name == "mtcnn":
                try:
                    import torch
                    from facenet_pytorch import MTCNN

                    dev = (
                        "cuda"
                        if (self.device == "auto" and torch.cuda.is_available())
                        else ("cpu" if self.device == "auto" else self.device)
                    )
                    self._detector = MTCNN(keep_all=True, post_process=False, device=dev)
                    self._resolved_backend = "mtcnn"
                    return "mtcnn"
                except ImportError:
                    continue
            elif name == "insightface":
                try:
                    from insightface.app import FaceAnalysis

                    root = str(self.models_dir) if self.models_dir else None
                    kwargs: dict[str, Any] = {"name": "buffalo_l"}
                    if root is not None:
                        kwargs["root"] = root
                    app = FaceAnalysis(**kwargs)
                    ctx_id = 0 if self.device == "cuda" else -1
                    app.prepare(ctx_id=ctx_id, det_size=(640, 640))
                    self._detector = app
                    self._resolved_backend = "insightface"
                    return "insightface"
                except Exception:
                    continue
            elif name == "heuristic":
                if not self.allow_heuristic:
                    raise RuntimeError(
                        "Heuristic detector requested without allow_heuristic=True."
                    )
                self._resolved_backend = "heuristic"
                return "heuristic"

        if self.allow_heuristic:
            self._resolved_backend = "heuristic"
            return "heuristic"

        raise RuntimeError(
            "No real face detector (facenet_pytorch MTCNN or insightface) is available. "
            "Install facenet-pytorch / insightface or pass --allow-heuristic-bbox."
        )

    def detect(self, im: Image.Image) -> list[DetectedFace]:
        """Detect faces in an RGB image, scaling large images down safely for inference."""
        backend = self._resolve()
        rgb = im.convert("RGB") if im.mode != "RGB" else im
        orig_w, orig_h = rgb.size
        max_side = max(orig_w, orig_h)
        scale = 1.0
        if max_side > 1600:
            scale = 1024.0 / float(max_side)
            proxy = rgb.resize(
                (max(64, int(round(orig_w * scale))), max(64, int(round(orig_h * scale)))),
                Image.Resampling.BILINEAR,
            )
        else:
            proxy = rgb
        inv_scale = 1.0 / scale

        if backend == "mtcnn":
            boxes, probs, points = self._detector.detect(proxy, landmarks=True)
            if boxes is None or probs is None or points is None:
                return []
            faces: list[DetectedFace] = []
            for box, prob, pts in zip(boxes, probs, points):
                if prob is None or float(prob) < 0.5:
                    continue
                faces.append(
                    DetectedFace(
                        bbox=[float(v) * inv_scale for v in box],
                        landmarks=[[float(p[0]) * inv_scale, float(p[1]) * inv_scale] for p in pts],
                        confidence=float(prob),
                    )
                )
            faces.sort(
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True,
            )
            return faces

        if backend == "insightface":
            arr_bgr = np.asarray(proxy, dtype=np.uint8)[:, :, ::-1]
            raw_faces = self._detector.get(arr_bgr)
            faces = []
            for f in raw_faces:
                kps = getattr(f, "kps", None)
                bbox_arr = getattr(f, "bbox", None)
                if bbox_arr is None:
                    continue
                bx = [float(v) * inv_scale for v in bbox_arr[:4]]
                if kps is not None and len(kps) >= 5:
                    lms = [[float(p[0]) * inv_scale, float(p[1]) * inv_scale] for p in kps[:5]]
                else:
                    bw = bx[2] - bx[0]
                    bh = bx[3] - bx[1]
                    lms = [
                        [bx[0] + 0.32 * bw, bx[1] + 0.36 * bh],
                        [bx[0] + 0.68 * bw, bx[1] + 0.36 * bh],
                        [bx[0] + 0.50 * bw, bx[1] + 0.55 * bh],
                        [bx[0] + 0.36 * bw, bx[1] + 0.74 * bh],
                        [bx[0] + 0.64 * bw, bx[1] + 0.74 * bh],
                    ]
                faces.append(
                    DetectedFace(
                        bbox=bx,
                        landmarks=lms,
                        confidence=float(getattr(f, "det_score", 0.99)),
                    )
                )
            faces.sort(
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True,
            )
            return faces

        # Heuristic pure-NumPy/Pillow fallback (border-distance foreground silhouette)
        small_w = min(256, orig_w)
        small_h = max(32, int(round(orig_h * (small_w / float(orig_w)))))
        small = proxy.resize((small_w, small_h), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32)
        border = np.concatenate(
            [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
        )
        bg_med = np.median(border, axis=0)
        dist = np.linalg.norm(arr - bg_med[None, None, :], axis=2)
        thr = max(12.0, float(np.percentile(dist, 60.0)))
        mask = dist > thr
        ys, xs = np.where(mask)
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
            [x1 + 0.31 * bw, y1 + 0.36 * bh],
            [x1 + 0.69 * bw, y1 + 0.36 * bh],
            [x1 + 0.50 * bw, y1 + 0.54 * bh],
            [x1 + 0.37 * bw, y1 + 0.72 * bh],
            [x1 + 0.63 * bw, y1 + 0.72 * bh],
        ]
        return [DetectedFace(bbox=[x1, y1, x2, y2], landmarks=lms, confidence=0.80)]
