"""Shared dataset loading (GPU-resident tensors) for training / evaluation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
import torch
from src.data import features as F
from src.utils.io_utils import data_dir, load_json, out_dir


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_meta() -> dict[str, Any]:
    return load_json(out_dir("models") / "feature_metadata.json")


def load_frame() -> pd.DataFrame:
    return pd.read_parquet(data_dir() / "rtb_logs.parquet")


@dataclass
class Tensors:
    cat: torch.Tensor
    cont: torch.Tensor
    y: dict[str, torch.Tensor]

    def __len__(self) -> int:
        return self.cat.shape[0]

    def batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        return self.cat[idx], self.cont[idx], {k: v[idx] for k, v in self.y.items()}


def to_tensors(df: pd.DataFrame, meta: dict[str, Any], device: torch.device) -> Tensors:
    """Pinned host memory -> async copy to GPU; whole split stays GPU-resident (datasets are small)."""
    cat, cont = F.encode_frame(df, meta)
    pin = device.type == "cuda"
    mk = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).pin_memory().to(device, non_blocking=True) if pin else torch.as_tensor(a, dtype=dt)  # noqa: E731
    price = df.clearing_price.fillna(df.min_bid_to_win).fillna(1.0).to_numpy()
    y = {
        "click": mk(df.click.to_numpy(), torch.float32),
        "conv": mk(df.converted.to_numpy(), torch.float32),
        "log_value": mk(np.log(df.booking_value.to_numpy()), torch.float32),
        "won": mk(df.won.to_numpy(), torch.float32),
        "price": mk(price, torch.float32),
        "signal": mk(df.min_bid_to_win.notna().to_numpy(), torch.float32),
        "censor": mk(df.floor_or_bid.fillna(df.hist_bid).to_numpy(), torch.float32),
    }
    return Tensors(mk(cat, torch.int64), mk(cont, torch.float32), y)


def split_tensors(meta: dict[str, Any], device: torch.device) -> tuple[pd.DataFrame, dict[str, Tensors]]:
    df = load_frame()
    return df, {s: to_tensors(df[df.split == s].reset_index(drop=True), meta, device) for s in ("train", "val", "test")}


def cardinalities(meta: dict[str, Any]) -> list[int]:
    return [meta["cat"][c]["cardinality"] for c in meta["cat_features"]]
