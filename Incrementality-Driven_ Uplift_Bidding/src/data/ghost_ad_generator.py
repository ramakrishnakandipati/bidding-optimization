"""Synthetic RTB Ghost-Ad / PSA holdout log generator with 4 latent behavioural quadrants."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from ..utils.config import load_config, out_dir
from ..utils.logger import get_logger

QUADRANTS = ["SURE_THING", "PERSUADABLE", "LOST_CAUSE", "SLEEPING_DOG"]
INTENT_FEATURES = ["days_since_last_visit", "cart_abandonment_value", "prior_orders_90d",
                   "loyalty_tier", "is_branded_search_user", "organic_pageviews_7d"]
FATIGUE_FEATURES = ["ad_impressions_7d", "ad_clicks_30d", "hours_since_last_ad"]
CONTEXT_FEATURES = ["device_type", "publisher_quality_score", "hour_of_day", "geo_tier",
                    "market_clearing_cpm", "predicted_margin_rate"]
FEATURES = INTENT_FEATURES + FATIGUE_FEATURES + CONTEXT_FEATURES
GROUND_TRUTH = ["quadrant", "p0_true", "tau_true"]


def _intent_fatigue(q, rng):
    """Sample intent/fatigue features for quadrant index array q (0..3)."""
    n = len(q)
    out = {k: np.zeros(n) for k in INTENT_FEATURES + FATIGUE_FEATURES}

    def put(mask, **vals):
        m = int(mask.sum())
        if m == 0:
            return
        for k, fn in vals.items():
            out[k][mask] = fn(m)

    # SURE_THING: recent, high cart, many orders, branded, loyal
    put(q == 0,
        days_since_last_visit=lambda m: rng.exponential(2.0, m),
        cart_abandonment_value=lambda m: rng.lognormal(4.6, 0.5, m),
        prior_orders_90d=lambda m: rng.poisson(4.0, m),
        loyalty_tier=lambda m: rng.choice(4, m, p=[.05, .15, .35, .45]),
        is_branded_search_user=lambda m: rng.binomial(1, .8, m),
        organic_pageviews_7d=lambda m: rng.poisson(14, m),
        ad_impressions_7d=lambda m: rng.poisson(2.5, m),
        ad_clicks_30d=lambda m: rng.poisson(1.2, m),
        hours_since_last_ad=lambda m: rng.exponential(30, m))
    # PERSUADABLE: lapsed, moderate interest
    put(q == 1,
        days_since_last_visit=lambda m: rng.gamma(3.0, 5.0, m),
        cart_abandonment_value=lambda m: rng.lognormal(3.6, 0.7, m) * rng.binomial(1, .5, m),
        prior_orders_90d=lambda m: rng.poisson(1.2, m),
        loyalty_tier=lambda m: rng.choice(4, m, p=[.30, .35, .25, .10]),
        is_branded_search_user=lambda m: rng.binomial(1, .3, m),
        organic_pageviews_7d=lambda m: rng.poisson(6, m),
        ad_impressions_7d=lambda m: rng.poisson(2.5, m),
        ad_clicks_30d=lambda m: rng.poisson(.5, m),
        hours_since_last_ad=lambda m: rng.exponential(48, m))
    # LOST_CAUSE: cold, low intent
    put(q == 2,
        days_since_last_visit=lambda m: rng.gamma(4.0, 10.0, m),
        cart_abandonment_value=lambda m: rng.lognormal(3.0, 0.8, m) * rng.binomial(1, .15, m),
        prior_orders_90d=lambda m: rng.poisson(.2, m),
        loyalty_tier=lambda m: rng.choice(4, m, p=[.70, .20, .08, .02]),
        is_branded_search_user=lambda m: rng.binomial(1, .05, m),
        organic_pageviews_7d=lambda m: rng.poisson(2, m),
        ad_impressions_7d=lambda m: rng.poisson(1.5, m),
        ad_clicks_30d=lambda m: rng.poisson(.1, m),
        hours_since_last_ad=lambda m: rng.exponential(96, m))
    # SLEEPING_DOG: over-exposed, fatigued
    put(q == 3,
        days_since_last_visit=lambda m: rng.gamma(2.5, 4.0, m),
        cart_abandonment_value=lambda m: rng.lognormal(3.8, 0.7, m) * rng.binomial(1, .4, m),
        prior_orders_90d=lambda m: rng.poisson(1.0, m),
        loyalty_tier=lambda m: rng.choice(4, m, p=[.30, .30, .25, .15]),
        is_branded_search_user=lambda m: rng.binomial(1, .2, m),
        organic_pageviews_7d=lambda m: rng.poisson(5, m),
        ad_impressions_7d=lambda m: 7 + rng.poisson(3, m),
        ad_clicks_30d=lambda m: rng.poisson(.3, m),
        hours_since_last_ad=lambda m: rng.exponential(4, m) + 0.2)
    # only sleeping dogs exceed 6 impressions per week
    non = q != 3
    out["ad_impressions_7d"][non] = np.minimum(out["ad_impressions_7d"][non], 6)
    return out


def generate_dataset(n_rows=120000, treat_frac=0.85, mix=None, seed=42, contamination=0.08):
    rng = np.random.default_rng(seed)
    mix = mix or {"sure_thing": .20, "persuadable": .35, "lost_cause": .35, "sleeping_dog": .10}
    p = np.array([mix["sure_thing"], mix["persuadable"], mix["lost_cause"], mix["sleeping_dog"]])
    q = rng.choice(4, n_rows, p=p / p.sum())

    # features are drawn from the true quadrant, except a contaminated share drawn from a random one
    qf = q.copy()
    flip = rng.random(n_rows) < contamination
    qf[flip] = rng.integers(0, 4, flip.sum())
    feats = _intent_fatigue(qf, rng)
    # sleeping dog definition requires fatigue: keep ground-truth consistent
    sd = q == 3
    feats["ad_impressions_7d"][sd] = np.maximum(feats["ad_impressions_7d"][sd], 7)

    p0 = np.zeros(n_rows)
    tau = np.zeros(n_rows)
    m = q == 0
    p0[m] = rng.uniform(.36, .70, m.sum()); tau[m] = rng.normal(.002, .0005, m.sum())
    m = q == 1
    p0[m] = rng.uniform(.05, .20, m.sum()); tau[m] = rng.uniform(.04, .14, m.sum())
    m = q == 2
    p0[m] = rng.uniform(.002, .03, m.sum()); tau[m] = 0.0
    m = q == 3
    p0[m] = rng.uniform(.08, .20, m.sum()); tau[m] = rng.uniform(-.08, -.01, m.sum())

    # context / auction features (weakly tied to intent so bidding economics are realistic)
    device = rng.choice(3, n_rows, p=[.55, .35, .10])
    pub = np.clip(rng.beta(4, 2.5, n_rows), 0.02, 1)
    hour = rng.integers(0, 24, n_rows)
    geo = rng.choice([1, 2, 3], n_rows, p=[.3, .45, .25])
    base = 3.0 + 3.0 * pub + 1.2 * (geo == 1) + 2.0 * (p0 > .3) + 0.6 * np.sin((hour - 6) / 24 * 2 * np.pi)
    clearing = np.clip(base * rng.lognormal(0, .25, n_rows), 0.3, 20)
    margin = np.clip(rng.beta(4, 7, n_rows) + .05 * (feats["loyalty_tier"] / 3), 0.08, 0.7)

    T = (rng.random(n_rows) < treat_frac).astype(int)
    y = (rng.random(n_rows) < np.clip(p0 + T * tau, 0, 1)).astype(int)

    df = pd.DataFrame(feats)
    df["days_since_last_visit"] = df["days_since_last_visit"].round(2)
    df["cart_abandonment_value"] = df["cart_abandonment_value"].round(2)
    for c in ["prior_orders_90d", "loyalty_tier", "is_branded_search_user", "organic_pageviews_7d",
              "ad_impressions_7d", "ad_clicks_30d"]:
        df[c] = df[c].astype(int)
    df["hours_since_last_ad"] = df["hours_since_last_ad"].round(2)
    df["device_type"] = device
    df["publisher_quality_score"] = pub.round(4)
    df["hour_of_day"] = hour
    df["geo_tier"] = geo
    df["market_clearing_cpm"] = clearing.round(3)
    df["predicted_margin_rate"] = margin.round(4)
    df["treatment"] = T
    df["converted"] = y
    df["quadrant"] = np.array(QUADRANTS)[q]
    df["p0_true"] = p0.round(5)
    df["tau_true"] = tau.round(5)
    return df


def split_dataset(df, fracs, seed=42):
    rng = np.random.default_rng(seed)
    strat = df["quadrant"] + "_" + df["treatment"].astype(str)
    idx = {"train": [], "val": [], "test": []}
    for _, g in df.groupby(strat):
        ii = rng.permutation(g.index.values)
        a = int(len(ii) * fracs["train"]); b = a + int(len(ii) * fracs["val"])
        idx["train"].append(ii[:a]); idx["val"].append(ii[a:b]); idx["test"].append(ii[b:])
    return {k: df.loc[np.sort(np.concatenate(v))].reset_index(drop=True) for k, v in idx.items()}


def load_splits(cfg=None):
    cfg = cfg or load_config()
    d = out_dir(cfg, "data")
    return {k: pd.read_parquet(d / f"{k}.parquet") for k in ["train", "val", "test"]}


def run(cfg=None, n_rows=None, out=None):
    cfg = cfg or load_config()
    log = get_logger("data")
    d = Path(out) if out else out_dir(cfg, "data")
    d.mkdir(parents=True, exist_ok=True)
    n = n_rows or cfg["data"]["n_rows"]
    df = generate_dataset(n, cfg["data"]["treat_frac"], cfg["data"]["quadrant_mix"], cfg["seed"])
    splits = split_dataset(df, cfg["data"]["splits"], cfg["seed"])
    for k, v in splits.items():
        v.to_parquet(d / f"{k}.parquet", index=False)
        log.info(f"Wrote {k}.parquet shape={v.shape}")
    ctrl = df[df.treatment == 0]; trt = df[df.treatment == 1]
    summary = {
        "n_rows": int(len(df)), "splits": {k: int(len(v)) for k, v in splits.items()},
        "treatment_share": float(df.treatment.mean()),
        "features": FEATURES, "ground_truth_columns_not_for_training": GROUND_TRUTH,
        "outcome": "converted", "treatment": "treatment",
        "quadrant_share": df.quadrant.value_counts(normalize=True).round(4).to_dict(),
        "conv_rate_treated": float(trt.converted.mean()), "conv_rate_control": float(ctrl.converted.mean()),
        "observed_ate": float(trt.converted.mean() - ctrl.converted.mean()),
        "true_ate": float(df.tau_true.mean()),
        "per_quadrant": {q: {"p0_mean": float(g.p0_true.mean()), "tau_mean": float(g.tau_true.mean()),
                              "n": int(len(g))} for q, g in df.groupby("quadrant")},
    }
    (d / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(f"Dataset summary: ATE observed={summary['observed_ate']:.4f} true={summary['true_ate']:.4f}")
    return splits
