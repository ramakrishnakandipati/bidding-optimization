"""Device selection, AMP helpers, safe torch.compile, CuPy/NumPy array-module shim, config + output tree."""
from __future__ import annotations

import importlib.util
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_SUBDIRS = ("data", "models", "metrics", "plots", "screenshots", "logs")


def get_device() -> torch.device:
    """Enforce GPU execution whenever CUDA is present."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_info() -> dict[str, Any]:
    dev = get_device()
    info: dict[str, Any] = {"device": str(dev), "cuda_available": torch.cuda.is_available(), "torch": torch.__version__}
    if dev.type == "cuda":
        info.update(name=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                    total_memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    else:
        info["name"] = "CPU"
    return info


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | os.PathLike | None = None) -> dict:
    with open(path or ROOT / "config" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir(sub: str | None = None) -> Path:
    p = ROOT / "output" / sub if sub else ROOT / "output"
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_output_tree() -> dict[str, Path]:
    return {s: out_dir(s) for s in OUTPUT_SUBDIRS}


def make_amp(device: torch.device, enabled: bool = True):
    """Return (autocast_ctx_factory, GradScaler). AMP is a no-op on CPU."""
    use = enabled and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use)

    def ctx():
        return torch.amp.autocast("cuda", enabled=use)
    return ctx, scaler


def maybe_compile(module: torch.nn.Module, mode: str | bool = "auto") -> torch.nn.Module:
    """torch.compile with a safe fallback. 'auto' compiles only where Triton exists (never on stock Windows)."""
    if mode in (False, "false", "False"):
        return module
    if mode == "auto" and (sys.platform == "win32" or importlib.util.find_spec("triton") is None):
        return module
    try:
        return torch.compile(module)  # type: ignore[return-value]
    except Exception:  # pragma: no cover - environment dependent
        return module


def get_array_module(prefer_cupy: str | bool = "auto"):
    """CuPy when importable (and enabled), else NumPy. Returns (xp, name)."""
    if prefer_cupy not in (False, "false", "False") and torch.cuda.is_available() and importlib.util.find_spec("cupy"):
        try:
            import cupy as cp  # type: ignore
            cp.zeros(1)
            return cp, "cupy"
        except Exception:  # pragma: no cover
            pass
    return np, "numpy"
