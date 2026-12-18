"""Synthetic multi-vertical (Hospitality + High-Ticket Retail) conversion generator.

Outcomes are driven by observed features plus unobserved latent noise so that models
cannot recover the generating process exactly.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

CHANNELS = ["Paid Search Brand", "Paid Search Non-Brand", "Meta Prospecting", "Meta Retargeting", "Performance Max"]
DEVICES = ["Mobile", "Desktop", "Tablet"]
GEO_TIERS = ["Tier 1", "Tier 2", "Tier 3"]
VERTICALS = ["Hospitality", "High-Ticket Retail"]
LOYALTY = ["None", "Silver", "Gold", "Platinum"]
TIER_NAMES = {
    "Hospitality": ["Standard", "Deluxe", "Suite", "Penthouse"],
    "High-Ticket Retail": ["Base", "Mid", "Pro", "Flagship"],
}
# unified tier labels used as a categorical feature (0..3 position inside each vertical)
TIERS = ["Standard/Base", "Deluxe/Mid", "Suite/Pro", "Penthouse/Flagship"]

_CH_CANCEL = np.array([-0.45, 0.10, 0.30, -0.25, 0.15])
_CH_REPEAT = np.array([0.45, -0.05, -0.25, 0.30, 0.0])
_CH_P = [0.20, 0.25, 0.20, 0.15, 0.20]


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def sha256(s: str) -> str:
    return hashlib.sha256(s.strip().lower().encode()).hexdigest()


def generate(n: int = 120_000, seed: int = 42, start_date: str = "2024-01-01", n_days: int = 420,
             repeat_window_days: int = 90, extraction_lag_days: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vert = rng.choice(2, n, p=[0.55, 0.45])               # 0 hospitality, 1 retail
    channel = rng.choice(5, n, p=_CH_P)
    device = rng.choice(3, n, p=[0.55, 0.35, 0.10])
    geo = rng.choice(3, n, p=[0.45, 0.35, 0.20])
    is_new = (rng.random(n) < np.where(channel == 3, 0.25, np.where(channel == 0, 0.35, 0.70))).astype(int)
    loy_p = np.where(is_new[:, None] == 1, [0.80, 0.14, 0.05, 0.01], [0.30, 0.30, 0.25, 0.15])
    loyalty = (rng.random(n)[:, None] > loy_p.cumsum(1)).sum(1).clip(0, 3)
    tier_p = np.where(vert[:, None] == 0, [0.40, 0.33, 0.20, 0.07], [0.35, 0.33, 0.22, 0.10])
    tier = (rng.random(n)[:, None] > tier_p.cumsum(1)).sum(1).clip(0, 3)

    # promo: heavier on prospecting / non-brand / new customers
    promo_base = np.array([0.03, 0.10, 0.14, 0.07, 0.11])[channel] + 0.04 * is_new
    promo = np.clip(rng.gamma(2.0, promo_base / 2.0), 0, 0.45)
    promo = np.where(rng.random(n) < 0.35, 0.0, promo).round(3)

    lead = np.where(vert == 0, rng.gamma(1.6, 22, n), rng.gamma(1.2, 5, n)).astype(int).clip(0, 330)
    los = np.where(vert == 0, rng.choice([1, 2, 3, 4, 5, 7], n, p=[.22, .28, .22, .12, .10, .06]),
                   rng.choice([1, 2, 3], n, p=[.72, .20, .08]))
    refundable = (rng.random(n) < np.where(vert == 0, 0.55, 0.40) - 0.2 * promo).astype(int)

    unit_price = np.where(vert == 0, np.array([140, 235, 430, 920])[tier], np.array([95, 260, 720, 1850])[tier])
    unit_price = unit_price * rng.lognormal(0, 0.22, n)
    gross = (unit_price * los * (1 - promo)).round(2)

    m_base = np.where(vert == 0, np.array([0.30, 0.42, 0.54, 0.64])[tier], np.array([0.14, 0.26, 0.38, 0.52])[tier])
    margin_rate = np.clip(m_base + rng.normal(0, 0.04, n) - 0.55 * promo + 0.02 * (loyalty > 1)
                          + np.where(channel == 3, 0.02, 0.0), 0.12, 0.72).round(4)
    c_var = np.where(vert == 0, 16 * los + 0.025 * gross, 11 * los + 0.045 * gross)
    c_var = (c_var * rng.lognormal(0, 0.15, n)).round(2)

    # ---- timestamps (seasonality: weekends + summer / Q4 peaks)
    start = pd.Timestamp(start_date)
    day = rng.integers(0, n_days, n)
    doy = (day + start.dayofyear) % 365
    w = 1 + 0.25 * np.sin(2 * np.pi * (doy - 120) / 365) + 0.15 * (doy > 300)
    keep = rng.random(n) < w / w.max()
    day = np.where(keep, day, rng.integers(0, n_days, n))
    secs = rng.integers(0, 86400, n)
    ts = start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(secs, unit="s")

    # ---- latent (unobserved) traits
    z_cancel = rng.normal(0, 0.6, n)
    z_repeat = rng.normal(0, 0.7, n)

    cancel_logit = (-2.85 + 0.0125 * lead + 0.95 * refundable + 3.2 * promo + _CH_CANCEL[channel]
                    + 0.30 * is_new - 0.28 * loyalty + 0.55 * (vert == 0) - 0.08 * tier + 0.10 * (device == 0)
                    + 0.0004 * np.minimum(gross, 2000) + z_cancel)
    p_cancel_true = _sig(cancel_logit)
    cancelled = (rng.random(n) < p_cancel_true).astype(int)

    repeat_logit = (-2.45 + 0.50 * loyalty + 0.30 * tier - 3.8 * promo + _CH_REPEAT[channel]
                    - 0.45 * is_new + 0.25 * (vert == 0) + 0.15 * (geo == 0) + z_repeat)
    has_repeat = ((rng.random(n) < _sig(repeat_logit)) & (cancelled == 0)).astype(int)
    repeat_day = rng.integers(5, repeat_window_days + 1, n)

    # repeat margin: lognormal around a share of the original margin, zero-inflated by hurdle
    base_m = np.maximum(gross * margin_rate - c_var, 20.0)
    mu = np.log(0.55 * base_m) + 0.12 * loyalty + 0.10 * tier + z_repeat * 0.25
    rep_margin = np.where(has_repeat == 1, rng.lognormal(mu, 0.65), 0.0).round(2)

    # ---- censoring: repeats landing after the extraction date are unobserved
    last_ts = ts.max()
    extraction = last_ts + pd.Timedelta(days=int(extraction_lag_days))
    obs_days = np.clip((extraction - ts).days.to_numpy(), 0, repeat_window_days)
    censored = (has_repeat == 1) & (repeat_day > obs_days)
    has_repeat = np.where(censored, 0, has_repeat)
    rep_margin = np.where(censored, 0.0, rep_margin)

    v_actual = ((1 - cancelled) * (gross * margin_rate - c_var) + rep_margin).round(2)

    idx = np.arange(n)
    emails = [f"user{i}-{rng.integers(1e9)}@example.com" for i in idx]
    df = pd.DataFrame({
        "conversion_id": [f"CNV-{i:08d}" for i in idx],
        "conversion_timestamp": ts,
        "vertical": np.array(VERTICALS)[vert],
        "channel": np.array(CHANNELS)[channel],
        "device": np.array(DEVICES)[device],
        "geo_tier": np.array(GEO_TIERS)[geo],
        "gclid": [f"Cj0KCQ{rng.integers(1e12):012d}" if c in (0, 1, 4) else "" for c in channel],
        "fbclid": [f"IwAR{rng.integers(1e12):012d}" if c in (2, 3) else "" for c in channel],
        "hashed_email": [sha256(e) for e in emails],
        "gross_value": gross,
        "room_or_sku_tier": np.array(TIERS)[tier],
        "tier_margin_rate": margin_rate,
        "promo_discount_pct": promo,
        "variable_fulfillment_cost": c_var,
        "length_of_stay_or_units": los,
        "lead_time_days": lead,
        "is_refundable": refundable,
        "is_new_customer": is_new,
        "loyalty_tier": np.array(LOYALTY)[loyalty],
        "is_cancelled": cancelled,
        "has_repeat_90d": has_repeat,
        "realized_repeat_margin_90d": rep_margin,
        "observation_days": obs_days.astype(int),
        "realized_total_net_margin": v_actual,
    })
    return df.sort_values("conversion_timestamp").reset_index(drop=True)


def time_split(df: pd.DataFrame, split: dict) -> dict[str, pd.DataFrame]:
    n = len(df)
    a = int(n * split["train"])
    b = a + int(n * split["val"])
    return {"train": df.iloc[:a].copy(), "val": df.iloc[a:b].copy(), "holdout": df.iloc[b:].copy()}
