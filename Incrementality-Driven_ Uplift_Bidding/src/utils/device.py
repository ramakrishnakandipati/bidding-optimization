"""CUDA detection, VRAM logging and deterministic seeding."""
import os
import random
import numpy as np
import torch


def get_device(log=None):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    msg = f"Compute device: {dev}"
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        msg += f" | {p.name} | VRAM {p.total_memory / 2**30:.1f} GiB | torch {torch.__version__}"
    else:
        msg += " (CUDA unavailable, CPU fallback)"
    (log.info if log else print)(msg)
    return dev


def xgb_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def vram_info():
    if not torch.cuda.is_available():
        return {"cuda": False}
    free, total = torch.cuda.mem_get_info()
    return {"cuda": True, "device": torch.cuda.get_device_name(0),
            "total_gb": round(total / 2**30, 2), "used_gb": round((total - free) / 2**30, 2),
            "allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 3)}


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
