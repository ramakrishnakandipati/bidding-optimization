"""Baseline bidding strategies for counterfactual comparison."""
from __future__ import annotations
import numpy as np
import pandas as pd


class StaticSegmentBidder:
    """Static audience bidding: fixed CPM per (destination x loyalty) = mean observed winning price in train."""

    def __init__(self) -> None:
        self.table: dict[tuple[str, str], float] = {}
        self.default = 8.0

    def fit(self, train: pd.DataFrame) -> "StaticSegmentBidder":
        won = train[train.won == 1]
        self.default = float(won.clearing_price.mean())
        g = won.groupby(["searched_destination", "loyalty_tier"]).clearing_price.mean()
        self.table = {k: float(v) for k, v in g.items()}
        return self

    def bid(self, df: pd.DataFrame) -> np.ndarray:
        keys = zip(df.searched_destination, df.loyalty_tier)
        return np.array([self.table.get(k, self.default) for k in keys])

    def to_dict(self) -> dict:
        return {"default": self.default, "table": {f"{a}|{b}": v for (a, b), v in self.table.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "StaticSegmentBidder":
        o = cls()
        o.default = d["default"]
        o.table = {tuple(k.split("|")): v for k, v in d["table"].items()}  # type: ignore[misc]
        return o


def truth_telling_bid(value_cpm: np.ndarray, reserve: float = 0.0, cap: float = 1e9) -> np.ndarray:
    """Unshaded: bid the full ML value (what a second-price-style DSP would do)."""
    return np.clip(value_cpm, reserve, cap)
