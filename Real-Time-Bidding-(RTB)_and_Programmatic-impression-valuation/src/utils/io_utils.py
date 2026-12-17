"""Output directory management and standardized save helpers."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_SUBDIRS = ["models", "feature_visualizations", "plots", "screenshots", "metrics", "logs"]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir(sub: str = "") -> Path:
    p = ROOT / "output" / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir() -> Path:
    p = ROOT / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_output_dirs() -> dict[str, Path]:
    data_dir()
    return {s: out_dir(s) for s in OUTPUT_SUBDIRS}


class _Enc(json.JSONEncoder):
    def default(self, o):  # numpy-safe
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_Enc)
    return path


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def save_fig(fig, name: str, sub: str, dpi: int = 300) -> Path:
    p = out_dir(sub) / name
    fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return p
