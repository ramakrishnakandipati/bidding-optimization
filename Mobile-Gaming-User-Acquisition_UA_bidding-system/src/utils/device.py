"""CUDA detection, seeding, AMP context, GPU telemetry, config + output helpers, latency timing."""
from __future__ import annotations

import contextlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .logger import LOG_DIR, append_jsonl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"
SUBDIRS = ("data", "models", "metrics", "plots", "logs", "screenshots")


def load_config(path: str | Path | None = None) -> dict:
    with open(Path(path) if path else ROOT / "config" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir(*parts: str) -> Path:
    p = OUT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_output_tree() -> None:
    for s in SUBDIRS:
        out_dir(s)


def save_json(obj, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def seed_everything(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(cfg: dict | None = None) -> torch.device:
    want = True if cfg is None else bool(cfg.get("cuda", {}).get("enabled", True))
    return torch.device("cuda" if want and torch.cuda.is_available() else "cpu")


def xgb_device(cfg: dict | None = None) -> str:
    pref = "cuda" if cfg is None else cfg.get("cuda", {}).get("xgb_device", "cuda")
    return "cuda" if pref == "cuda" and torch.cuda.is_available() else "cpu"


def amp_ctx(device: torch.device, enabled: bool = True, dtype: torch.dtype = torch.float16, cache: bool = True):
    """Autocast context on CUDA; no-op on CPU. cache=False is required when capturing CUDA graphs."""
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=dtype, cache_enabled=cache)
    return contextlib.nullcontext()


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu", "torch": torch.__version__}
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {"cuda_available": True, "device": p.name, "compute_capability": f"{p.major}.{p.minor}",
            "cuda_runtime": torch.version.cuda, "torch": torch.__version__,
            "total_vram_mb": round(total / 2**20, 1), "free_vram_mb": round(free / 2**20, 1),
            "used_vram_mb": round((total - free) / 2**20, 1),
            "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1)}


def log_gpu_telemetry(tag: str, **extra) -> dict:
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": tag, **gpu_info(), **extra}
    append_jsonl(LOG_DIR / "gpu_telemetry.jsonl", rec)
    return rec


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class LatencyTimer:
    """Wall-clock timer that synchronises CUDA so GPU work is fully counted (ms)."""
    ms = 0.0

    def __enter__(self):
        cuda_sync()
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        cuda_sync()
        self.ms = (time.perf_counter() - self._t) * 1000.0
        return False


def latency_percentiles(samples_ms) -> dict:
    a = np.asarray(samples_ms, dtype=float)
    if a.size == 0:
        return {}
    return {"n": int(a.size), "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max())}
