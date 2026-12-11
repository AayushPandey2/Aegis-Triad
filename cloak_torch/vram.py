"""VRAM preflight, mixed-precision AMP islands, offloading, and shared CLI flags (12-16 GB RTX 4080 Ti)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from typing import Any

import torch
from torch import nn


def resolve_device(device: str | torch.device | None = None, *, allow_cpu: bool = True) -> torch.device:
    """Resolve compute device ('auto', 'cuda', 'cuda:0', or 'cpu')."""
    if isinstance(device, torch.device):
        return device
    req = "auto" if device is None else str(device).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if allow_cpu:
            return torch.device("cpu")
        raise RuntimeError("CUDA GPU requested (allow_cpu=False), but torch.cuda.is_available() is False.")
    if req.startswith("cuda") and not torch.cuda.is_available():
        if allow_cpu:
            return torch.device("cpu")
        raise RuntimeError(f"Requested CUDA device {device!r}, but CUDA is not available.")
    return torch.device(req)


def preflight_vram_check(
    *,
    required_gb: float = 12.0,
    allow_cpu: bool = False,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Inspect GPU VRAM and return safe batch/grad_accum/AMP recommendations."""
    dev = resolve_device(device, allow_cpu=allow_cpu)
    if dev.type != "cuda":
        if not allow_cpu:
            raise RuntimeError("CUDA GPU required for preflight_vram_check(allow_cpu=False).")
        return {
            "device": str(dev),
            "device_name": "CPU",
            "total_vram_gb": 0.0,
            "free_vram_gb": 0.0,
            "required_gb": float(required_gb),
            "ok": True,
            "cpu_fallback": True,
            "recommended_batch_size": 2,
            "recommended_grad_accum": 8,
            "amp_dtype": "fp32",
        }

    idx = dev.index if dev.index is not None else 0
    props = torch.cuda.get_device_properties(idx)
    total_gb = float(props.total_memory) / (1024.0**3)
    try:
        free_bytes, _ = torch.cuda.mem_get_info(idx)
        free_gb = float(free_bytes) / (1024.0**3)
    except RuntimeError:
        free_gb = total_gb

    ok = total_gb >= float(required_gb)
    if total_gb >= 15.0:
        rec_b, rec_acc = 4, 4
    elif total_gb >= 11.5:
        rec_b, rec_acc = 2, 8
    else:
        rec_b, rec_acc = 1, 16

    amp_dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return {
        "device": str(dev),
        "device_name": str(props.name),
        "total_vram_gb": round(total_gb, 3),
        "free_vram_gb": round(free_gb, 3),
        "required_gb": float(required_gb),
        "ok": ok,
        "cpu_fallback": False,
        "recommended_batch_size": rec_b,
        "recommended_grad_accum": rec_acc,
        "amp_dtype": amp_dtype,
    }


def resolve_amp_dtype(amp_dtype: str, device: torch.device | str) -> torch.dtype | None:
    """Map CLI AMP dtype string ('bf16', 'fp16', 'fp32') to torch.dtype or None."""
    dev = resolve_device(device, allow_cpu=True)
    key = str(amp_dtype).strip().lower()
    if key == "fp32":
        return None
    if key == "bf16":
        return torch.bfloat16
    if key == "fp16":
        return torch.float16 if dev.type == "cuda" else torch.bfloat16
    raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}; choose from 'bf16', 'fp16', 'fp32'.")


def amp_autocast(device: torch.device | str, amp_dtype: str) -> Any:
    """Return a torch.amp.autocast context manager or nullcontext for fp32."""
    dev = resolve_device(device, allow_cpu=True)
    dt = resolve_amp_dtype(amp_dtype, dev)
    if dt is None:
        return nullcontext()
    return torch.amp.autocast(device_type=dev.type, dtype=dt)


def create_grad_scaler(device: torch.device | str, amp_dtype: str) -> torch.amp.GradScaler:
    """Create a GradScaler enabled only for CUDA float16 training."""
    dev = resolve_device(device, allow_cpu=True)
    dt = resolve_amp_dtype(amp_dtype, dev)
    enabled = dev.type == "cuda" and dt == torch.float16
    return torch.amp.GradScaler(dev.type, enabled=enabled)


def offload_module(module: nn.Module, device: torch.device | str) -> nn.Module:
    """Move a module to `device` and clear CUDA cache when offloading to CPU."""
    target = torch.device(device)
    module.to(target)
    if target.type == "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return module


class OffloadContext:
    """Temporarily stage an offloaded frozen surrogate onto compute_device inside a `with` block."""

    def __init__(
        self,
        module: nn.Module,
        compute_device: torch.device | str,
        *,
        offload_device: torch.device | str = "cpu",
        enabled: bool = True,
    ) -> None:
        self.module = module
        self.compute_device = torch.device(compute_device)
        self.offload_device = torch.device(offload_device)
        self.enabled = bool(enabled) and (self.compute_device != self.offload_device)

    def __enter__(self) -> nn.Module:
        if self.enabled:
            self.module.to(self.compute_device)
        return self.module

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.enabled:
            offload_module(self.module, self.offload_device)


def add_vram_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register standard 12-16 GB VRAM-safe training and runtime CLI flags."""
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size per step (default: 2 for 12-16 GB VRAM).")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (default: 8 -> effective B=16).")
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="bf16",
        choices=("bf16", "fp16", "fp32"),
        help="Mixed-precision dtype (Dual-VAE logvar tanh stays strictly fp32).",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable activation gradient checkpointing in WaveTFNO blocks.",
    )
    parser.add_argument(
        "--offload-frozen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep non-active frozen models offloaded to CPU RAM.",
    )
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cuda', or 'cpu').")
    parser.add_argument("--dry-run", action="store_true", help="Run fast validation/smoke pass without full dataset/weights.")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic portraits/surrogates.")
    return parser
