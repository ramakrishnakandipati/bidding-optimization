"""CUDA device manager, VRAM logging, deterministic seeding."""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "config" / "settings.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir(cfg: dict, key: str) -> Path:
    d = ROOT / cfg["paths"][key]
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_device(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def device_info() -> dict:
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"cuda": True, "device_name": p.name, "total_vram_gb": round(p.total_memory / 2**30, 2),
                "torch": torch.__version__, "cuda_version": torch.version.cuda,
                "vram_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1)}
    return {"cuda": False, "device_name": "cpu", "torch": torch.__version__}


def log_vram(logger=None, tag: str = "") -> float:
    mb = torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    if logger:
        logger.info("VRAM[%s] allocated=%.1f MB", tag, mb)
    return mb


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
