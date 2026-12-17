"""CUDA verification, seeding, VRAM monitor, latency timer, config loading."""
from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

from .logger import LOG_DIR, append_jsonl

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir(*parts: str) -> Path:
    p = ROOT / "output"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(cfg: dict | None = None) -> torch.device:
    want = True if cfg is None else bool(cfg.get("cuda", {}).get("enabled", True))
    return torch.device("cuda" if want and torch.cuda.is_available() else "cpu")


def xgb_device(cfg: dict | None = None) -> str:
    pref = "cuda" if cfg is None else cfg.get("cuda", {}).get("xgb_device", "cuda")
    return "cuda" if pref == "cuda" and torch.cuda.is_available() else "cpu"


def get_xp(cfg: dict | None = None):
    """Return cupy when installed and enabled, else numpy (optional GPU array shim)."""
    if cfg is None or cfg.get("cuda", {}).get("use_cupy", True):
        try:
            import cupy as cp  # type: ignore
            return cp
        except Exception:
            pass
    return np


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu", "torch": torch.__version__}
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {
        "cuda_available": True,
        "device": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "cuda_runtime": torch.version.cuda,
        "torch": torch.__version__,
        "total_vram_mb": round(total / 2**20, 1),
        "free_vram_mb": round(free / 2**20, 1),
        "allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
    }


def log_gpu_telemetry(tag: str, **extra) -> dict:
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": tag, **gpu_info(), **extra}
    append_jsonl(LOG_DIR / "gpu_telemetry.jsonl", rec)
    return rec


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class LatencyTimer:
    """Wall-clock timer that synchronises CUDA so GPU work is fully counted (ms)."""

    def __init__(self) -> None:
        self.ms = 0.0

    def __enter__(self):
        cuda_sync()
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        cuda_sync()
        self.ms = (time.perf_counter() - self._t) * 1000.0
        return False


@contextmanager
def latency_timer():
    t = LatencyTimer()
    with t:
        yield t
