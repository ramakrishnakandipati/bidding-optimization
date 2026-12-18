"""Device selection, VRAM logging and deterministic seeding."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    with open(path or ROOT / "config" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir(cfg: dict, key: str) -> Path:
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and not os.environ.get("VBB_FORCE_CPU") and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def xgb_device(device: torch.device) -> str:
    return "cuda" if device.type == "cuda" else "cpu"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gpu_memory(device: torch.device) -> dict:
    """VRAM stats in MiB (zeros on CPU)."""
    if device.type != "cuda":
        return {"device": "cpu", "allocated_mib": 0.0, "reserved_mib": 0.0, "total_mib": 0.0}
    props = torch.cuda.get_device_properties(device)
    return {
        "device": str(device),
        "name": props.name,
        "allocated_mib": round(torch.cuda.memory_allocated(device) / 2**20, 1),
        "reserved_mib": round(torch.cuda.memory_reserved(device) / 2**20, 1),
        "total_mib": round(props.total_memory / 2**20, 1),
    }
