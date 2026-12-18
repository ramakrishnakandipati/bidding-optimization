"""Feature engineering: embeddings indices + standardized numerics + censoring weights."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .generator import CHANNELS, DEVICES, GEO_TIERS, LOYALTY, TIERS, VERTICALS

CAT_COLS = ["vertical", "channel", "device", "geo_tier", "room_or_sku_tier", "loyalty_tier"]
CAT_VOCAB = {
    "vertical": VERTICALS, "channel": CHANNELS, "device": DEVICES,
    "geo_tier": GEO_TIERS, "room_or_sku_tier": TIERS, "loyalty_tier": LOYALTY,
}
RAW_NUM = ["gross_value", "tier_margin_rate", "promo_discount_pct", "variable_fulfillment_cost",
           "length_of_stay_or_units", "lead_time_days", "is_refundable", "is_new_customer"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise engineered numerics (no fitting)."""
    out = pd.DataFrame(index=df.index)
    g = df["gross_value"].astype(float)
    out["log_gross"] = np.log1p(g)
    out["log_lead"] = np.log1p(df["lead_time_days"].astype(float))
    out["lead_gt_60"] = (df["lead_time_days"] > 60).astype(float)
    out["immediate_margin"] = g * df["tier_margin_rate"] - df["variable_fulfillment_cost"]
    out["margin_ratio"] = out["immediate_margin"] / g.clip(lower=1.0)          # margin erosion
    out["cost_ratio"] = df["variable_fulfillment_cost"] / g.clip(lower=1.0)
    out["promo_x_refundable"] = df["promo_discount_pct"] * df["is_refundable"]  # promo impact
    out["promo_x_lead"] = df["promo_discount_pct"] * out["log_lead"]
    out["gross_per_unit"] = g / df["length_of_stay_or_units"].clip(lower=1)
    ts = pd.to_datetime(df.get("conversion_timestamp", pd.Timestamp("2025-01-01")))
    if not isinstance(ts, pd.Series):
        ts = pd.Series(ts, index=df.index)
    out["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    out["month_sin"] = np.sin(2 * np.pi * ts.dt.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * ts.dt.month / 12)
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float)
    return out


class FeatureTransformer:
    """Fit on train only; transform -> (cat int64 [N,6], num float32 [N,k])."""

    def fit(self, df: pd.DataFrame) -> "FeatureTransformer":
        num = self._numeric_frame(df)
        self.num_cols = list(num.columns)
        self.mean_ = num.mean().to_dict()
        self.std_ = num.std().replace(0, 1.0).fillna(1.0).to_dict()
        self.cat_cardinality = [len(CAT_VOCAB[c]) + 1 for c in CAT_COLS]  # +1 unknown bucket (idx 0)
        return self

    @staticmethod
    def _numeric_frame(df):
        return pd.concat([df[RAW_NUM].astype(float), engineer(df)], axis=1)

    def transform(self, df: pd.DataFrame) -> dict:
        cats = np.stack([df[c].map({v: i + 1 for i, v in enumerate(CAT_VOCAB[c])}).fillna(0).astype(np.int64).to_numpy()
                         for c in CAT_COLS], axis=1)
        num = self._numeric_frame(df)[self.num_cols]
        z = ((num - pd.Series(self.mean_)) / pd.Series(self.std_)).to_numpy(dtype=np.float32)
        return {"cat": cats, "num": z}

    def tabular(self, df: pd.DataFrame) -> np.ndarray:
        """Flat float32 matrix for tree models (cat codes + standardized numerics)."""
        t = self.transform(df)
        return np.concatenate([t["cat"].astype(np.float32), t["num"]], axis=1)

    @property
    def feature_names(self) -> list[str]:
        return CAT_COLS + self.num_cols

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "FeatureTransformer":
        return joblib.load(path)


def censoring_weights(df: pd.DataFrame, window: int = 90) -> np.ndarray:
    """Repeat-head weight = observed fraction of the repeat window (floored); 1.0 when matured."""
    if "observation_days" not in df:
        return np.ones(len(df), dtype=np.float32)
    return np.clip(df["observation_days"].to_numpy() / window, 0.1, 1.0).astype(np.float32)
