"""Device detection, VRAM logging and deterministic seeding."""
from __future__ import annotations
import os, random
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"


def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path) if path else ROOT / "config" / "settings.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda" if (prefer_cuda and torch.cuda.is_available()) else "cpu")


def xgb_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gpu_info() -> dict:
    info = {"device": "cuda" if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu_name=p.name, vram_total_gb=round(p.total_memory / 1e9, 2),
                    vram_allocated_mb=round(torch.cuda.memory_allocated(0) / 1e6, 1),
                    vram_reserved_mb=round(torch.cuda.memory_reserved(0) / 1e6, 1))
    else:
        info.update(gpu_name=None, vram_total_gb=0.0, vram_allocated_mb=0.0, vram_reserved_mb=0.0)
    return info


def ensure_dirs() -> None:
    for d in ("models", "data", "plots", "metrics", "screenshots", "logs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
