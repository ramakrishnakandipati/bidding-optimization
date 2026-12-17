"""Feature encoding shared by training, API and shader: categorical ids + continuous block."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

CAT_COLS = ["publisher_bundle_id", "creative_id", "device_tier", "publisher_genre", "ad_format",
            "os", "skan_privacy_flag", "connection_type", "country_tier"]
HIGH_CARD = ["publisher_bundle_id", "creative_id"]
CONT_COLS = ["hour_sin", "hour_cos", "log_floor", "floor_z"]
TELEMETRY_COLS = ["tutorial_completed", "tutorial_duration_sec", "d0_sessions", "d1_retained",
                  "d1_level_reached", "d0_ad_views", "d0_iap_count"]
LOW_CARD = [c for c in CAT_COLS if c not in HIGH_CARD]


class FeatureEncoder:
    """Index 0 is reserved for unknown / unseen values."""

    def __init__(self) -> None:
        self.vocab: dict[str, dict[str, int]] = {}
        self.floor_mu = 0.0
        self.floor_sd = 1.0

    def fit(self, df: pd.DataFrame) -> "FeatureEncoder":
        for c in CAT_COLS:
            vals = sorted(df[c].astype(str).unique())
            self.vocab[c] = {v: i + 1 for i, v in enumerate(vals)}
        lf = np.log(df["floor_price_ecpm"].clip(lower=1e-3))
        self.floor_mu, self.floor_sd = float(lf.mean()), float(lf.std() + 1e-6)
        return self

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocab[c]) + 1 for c in CAT_COLS]

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        cat = np.stack([df[c].astype(str).map(self.vocab[c]).fillna(0).astype(np.int64).to_numpy() for c in CAT_COLS], axis=1)
        h = df["hour_of_day"].to_numpy(dtype=np.float32)
        lf = np.log(np.clip(df["floor_price_ecpm"].to_numpy(dtype=np.float64), 1e-3, None))
        cont = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), lf / 5.0, (lf - self.floor_mu) / self.floor_sd], axis=1)
        return cat, cont.astype(np.float32)

    def transform_records(self, recs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """Fast path for API: list of dicts -> arrays without pandas."""
        n = len(recs)
        cat = np.zeros((n, len(CAT_COLS)), dtype=np.int64)
        cont = np.zeros((n, len(CONT_COLS)), dtype=np.float32)
        for i, r in enumerate(recs):
            for j, c in enumerate(CAT_COLS):
                cat[i, j] = self.vocab[c].get(str(r[c]), 0)
            h = float(r["hour_of_day"])
            lf = math.log(max(float(r["floor_price_ecpm"]), 1e-3))
            cont[i] = (math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24), lf / 5.0, (lf - self.floor_mu) / self.floor_sd)
        return cat, cont

    def to_dict(self) -> dict:
        return {"vocab": self.vocab, "floor_mu": self.floor_mu, "floor_sd": self.floor_sd}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureEncoder":
        e = cls()
        e.vocab, e.floor_mu, e.floor_sd = d["vocab"], d["floor_mu"], d["floor_sd"]
        return e


def assign_split(n: int, val_frac: float, test_frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 7)
    u = rng.random(n)
    return np.where(u < test_frac, "test", np.where(u < test_frac + val_frac, "val", "train"))
