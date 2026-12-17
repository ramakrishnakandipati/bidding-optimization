"""Feature schema + encoder shared by training, serving and the ECOA audit.

The protected attribute (`shadow_protected_group`) is *not* part of any schema here; the audit asserts that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PUBLISHERS = ["Travel_Rewards", "Personal_Finance", "Mainstream_News", "Cash_Advance_Subprime", "Gaming_Casual"]
SSPS = ["ssp_alpha", "ssp_beta", "ssp_gamma", "ssp_delta", "ssp_epsilon", "ssp_zeta"]
SLOTS = ["above_fold", "below_fold", "sidebar", "interstitial"]
DEVICES = ["low", "mid", "high"]
OSES = ["ios", "android", "windows", "macos"]
LIQUIDITY = ["low", "medium", "high", "prime"]
BOUNTY_TIERS = [150.0, 300.0, 450.0]
PROTECTED_COLS = ["shadow_protected_group"]
PROTECTED_GROUPS = ["Cohort_A", "Cohort_B", "Cohort_C"]

# categorical columns -> vocabulary (index 0 is reserved for unknown / OOV)
CAT_VOCAB: dict[str, list] = {
    "publisher_category": PUBLISHERS,
    "ssp_id": SSPS,
    "ad_slot_position": SLOTS,
    "device_tier": DEVICES,
    "os_type": OSES,
    "estimated_liquidity_bucket": LIQUIDITY,
    "clean_room_match_flag": [0, 1],
    "hour_of_day": list(range(24)),
    "is_weekend": [0, 1],
}
CAT_COLS = list(CAT_VOCAB)
CONT_COLS = ["content_credit_intent_score", "in_market_travel_propensity", "historical_publisher_approval_index",
             "hour_sin", "hour_cos"]
FEATURE_COLS = CAT_COLS + ["content_credit_intent_score", "in_market_travel_propensity", "historical_publisher_approval_index"]
CARDINALITIES = [len(v) + 1 for v in CAT_VOCAB.values()]
_LOOKUP = {c: {v: i + 1 for i, v in enumerate(vs)} for c, vs in CAT_VOCAB.items()}

RAW_REQUEST_FIELDS = CAT_COLS + ["content_credit_intent_score", "in_market_travel_propensity",
                                 "historical_publisher_approval_index"]


def encode_frame(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """DataFrame -> (cat int64 [N,len(CAT_COLS)], cont float32 [N,len(CONT_COLS)])."""
    cat = np.stack([df[c].map(_LOOKUP[c]).fillna(0).astype(np.int64).to_numpy() for c in CAT_COLS], axis=1)
    hr = df["hour_of_day"].to_numpy(dtype=np.float32)
    cont = np.stack([df["content_credit_intent_score"].to_numpy(np.float32),
                     df["in_market_travel_propensity"].to_numpy(np.float32),
                     df["historical_publisher_approval_index"].to_numpy(np.float32),
                     np.sin(2 * np.pi * hr / 24).astype(np.float32),
                     np.cos(2 * np.pi * hr / 24).astype(np.float32)], axis=1)
    return cat, cont


def encode_records(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Fast path for serving: list of dicts -> encoded arrays (no pandas)."""
    n = len(records)
    cat = np.zeros((n, len(CAT_COLS)), dtype=np.int64)
    cont = np.zeros((n, len(CONT_COLS)), dtype=np.float32)
    for i, r in enumerate(records):
        for j, c in enumerate(CAT_COLS):
            cat[i, j] = _LOOKUP[c].get(r[c], 0)
        hr = float(r["hour_of_day"])
        cont[i] = (r["content_credit_intent_score"], r["in_market_travel_propensity"],
                   r["historical_publisher_approval_index"], np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24))
    return cat, cont


def xgb_matrix(cat: np.ndarray, cont: np.ndarray) -> np.ndarray:
    return np.concatenate([cat.astype(np.float32), cont], axis=1)


XGB_COLS = CAT_COLS + CONT_COLS
