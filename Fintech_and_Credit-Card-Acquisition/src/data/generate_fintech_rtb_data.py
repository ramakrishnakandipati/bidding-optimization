"""Synthetic credit-card-acquisition RTB log (150k bid requests) with adverse-selection dynamics.

Ground-truth design
-------------------
* Cash_Advance_Subprime : CTR ~2.2 %, CVR(app|click) ~25 %, approval(approve|app) ~2.5 %  -> the classic CPA trap.
* Travel_Rewards / Personal_Finance : moderate CTR/CVR, approval ~38-52 %, bounty tiers {150,300,450} USD.
* Delayed underwriting: approved applications take far longer (manual KYC) than declines, so "pending" must not be
  treated as "rejected" -> `underwriting_delay_hours`, `is_decision_observed`.
* First-price market: clearing price z ~ LogNormal(mu(x), sigma(x)); the log is right-censored: win = (logged_bid >= z)
  and z is only observed on wins.
* `shadow_protected_group` lives in a SEPARATE audit file and is never a model feature (ECOA).
* Columns prefixed `truth_` / `eval_` are simulator ground truth used ONLY for evaluation and counterfactual replay.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.features import (BOUNTY_TIERS, CAT_COLS, CAT_VOCAB, CONT_COLS, DEVICES, LIQUIDITY, OSES, PROTECTED_COLS,  # noqa: E402
                               PROTECTED_GROUPS, PUBLISHERS, SLOTS, SSPS)
from src.utils.gpu_utils import ensure_output_tree, load_config, out_dir  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("fintech.datagen")

PUB = {
    "Travel_Rewards":        dict(share=.22, ctr=.020, cvr=.28, appr=.45, cpm=120., intent=(4, 3), travel=(5, 2), bounty=[.20, .45, .35], cr=.45),
    "Personal_Finance":      dict(share=.24, ctr=.018, cvr=.26, appr=.42, cpm=100., intent=(6, 2.5), travel=(2, 5), bounty=[.30, .45, .25], cr=.45),
    "Mainstream_News":       dict(share=.30, ctr=.009, cvr=.08, appr=.20, cpm=20., intent=(2, 5), travel=(2, 4), bounty=[.60, .30, .10], cr=.25),
    "Cash_Advance_Subprime": dict(share=.16, ctr=.022, cvr=.25, appr=.025, cpm=140., intent=(5, 2), travel=(1.5, 6), bounty=[.90, .09, .01], cr=.30),
    "Gaming_Casual":         dict(share=.08, ctr=.008, cvr=.06, appr=.10, cpm=10., intent=(1.5, 5), travel=(2, 4), bounty=[.70, .25, .05], cr=.15),
}
SLOT_CLICK = {"above_fold": .35, "below_fold": -.10, "sidebar": -.30, "interstitial": .05}
SLOT_PRICE = {"above_fold": .20, "below_fold": 0., "sidebar": -.15, "interstitial": .10}
DEV_CVR = {"low": -.25, "mid": 0., "high": .20}
DEV_PRICE = {"low": -.10, "mid": 0., "high": .12}
SSP_PRICE = dict(zip(SSPS, [.10, .05, 0., -.05, -.10, -.15]))
# SSP traffic skew per publisher (bottom-tier SSPs carry more subprime / gaming inventory)
SSP_PROB = {
    "Travel_Rewards": [.30, .25, .20, .12, .08, .05], "Personal_Finance": [.28, .24, .20, .13, .09, .06],
    "Mainstream_News": [.20, .20, .20, .16, .13, .11], "Cash_Advance_Subprime": [.06, .08, .12, .20, .27, .27],
    "Gaming_Casual": [.10, .12, .15, .20, .21, .22],
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    return np.log(p / (1.0 - p))


def _match_mean(base_logit: float, eff: np.ndarray, target: float) -> np.ndarray:
    """Shift logits by a scalar so that mean(sigmoid(.)) == target (keeps heterogeneity, pins the publisher mean)."""
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(base_logit + eff + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    return _sigmoid(base_logit + eff + (lo + hi) / 2)


def generate(n: int, n_days: int, seed: int, max_uw_hours: int = 168) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    pub = rng.choice(PUBLISHERS, size=n, p=[PUB[p]["share"] for p in PUBLISHERS])
    day = rng.integers(0, n_days, n)
    hour = rng.choice(24, size=n, p=_hour_probs())
    ts_hours = day * 24 + hour + rng.random(n)
    d = pd.DataFrame({"request_id": np.arange(n), "publisher_category": pub, "event_day": day,
                      "hour_of_day": hour, "event_ts_hours": ts_hours})
    d["is_weekend"] = ((day % 7) >= 5).astype(int)
    d["ssp_id"] = [SSPS[i] for i in _pick_rows(rng, pub, SSP_PROB)]
    d["ad_slot_position"] = rng.choice(SLOTS, n, p=[.30, .30, .25, .15])
    d["device_tier"] = rng.choice(DEVICES, n, p=[.25, .45, .30])
    d["os_type"] = rng.choice(OSES, n, p=[.38, .47, .08, .07])

    intent = np.zeros(n); travel = np.zeros(n); cr = np.zeros(n); liq_idx = np.zeros(n, dtype=int)
    liq_p = {"Travel_Rewards": [.10, .30, .35, .25], "Personal_Finance": [.12, .30, .33, .25],
             "Mainstream_News": [.25, .35, .27, .13], "Cash_Advance_Subprime": [.55, .30, .12, .03],
             "Gaming_Casual": [.35, .35, .20, .10]}
    for p in PUBLISHERS:
        m = pub == p
        k = int(m.sum())
        intent[m] = rng.beta(*PUB[p]["intent"], k)
        travel[m] = rng.beta(*PUB[p]["travel"], k)
        cr[m] = rng.random(k) < PUB[p]["cr"]
        liq_idx[m] = rng.choice(4, k, p=liq_p[p])
    d["content_credit_intent_score"] = intent.round(4)
    d["in_market_travel_propensity"] = travel.round(4)
    d["clean_room_match_flag"] = cr.astype(int)
    d["estimated_liquidity_bucket"] = [LIQUIDITY[i] for i in liq_idx]

    # fixed (publisher, ssp) historical quality -> observable `historical_publisher_approval_index`
    quality = {(p, s): rng.normal(0, .25) for p in PUBLISHERS for s in SSPS}
    q = np.array([quality[(p, s)] for p, s in zip(pub, d["ssp_id"])])

    slot_c = d["ad_slot_position"].map(SLOT_CLICK).to_numpy()
    dev_c = d["device_tier"].map(DEV_CVR).to_numpy()
    hr_eff = .25 * np.cos(2 * np.pi * (hour - 20) / 24)

    p_ctr = np.zeros(n); p_cvr = np.zeros(n); p_apr = np.zeros(n); hist = np.zeros(n)
    exp_bounty = np.zeros(n); bounty_probs = np.zeros((n, 3))
    for p in PUBLISHERS:
        m = pub == p
        k = int(m.sum())
        e_click = 1.6 * (intent[m] - .5) + slot_c[m] + hr_eff[m] + .3 * cr[m] + rng.normal(0, .15, k)
        p_ctr[m] = _match_mean(_logit(PUB[p]["ctr"]), e_click, PUB[p]["ctr"])
        travel_gain = 1.0 * (travel[m] - .5) if p == "Travel_Rewards" else 0.
        e_cvr = 1.2 * (intent[m] - .5) + .35 * cr[m] + travel_gain + dev_c[m] + (d["ad_slot_position"].to_numpy()[m] == "interstitial") * -.3 + rng.normal(0, .15, k)
        p_cvr[m] = _match_mean(_logit(PUB[p]["cvr"]), e_cvr, PUB[p]["cvr"])
        e_apr = .45 * (liq_idx[m] - 1.5) + .35 * cr[m] + .4 * (intent[m] - .5) + q[m] + rng.normal(0, .10, k)
        p_apr[m] = _match_mean(_logit(PUB[p]["appr"]), e_apr, PUB[p]["appr"])
        hist[m] = np.clip(_sigmoid(_logit(PUB[p]["appr"]) + q[m] + rng.normal(0, .12, k)), 0.005, 0.95)
        lg = np.log(np.array(PUB[p]["bounty"]) + 1e-9)[None, :] + (liq_idx[m][:, None] - 1.5) * .35 * np.array([-1, 0, 1])[None, :]
        pr = np.exp(lg - lg.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
        bounty_probs[m] = pr
        exp_bounty[m] = pr @ np.array(BOUNTY_TIERS)
    d["historical_publisher_approval_index"] = hist.round(4)

    # --- realised funnel (latent counterfactual outcomes drawn for every row) ---
    click = rng.random(n) < p_ctr
    app_latent = rng.random(n) < p_cvr
    apr_latent = rng.random(n) < p_apr
    u = rng.random(n)
    tier_idx = (u[:, None] > bounty_probs.cumsum(1)).sum(1).clip(0, 2)
    bounty_latent = np.array(BOUNTY_TIERS)[tier_idx]
    application = click & app_latent
    approved = application & apr_latent

    # --- delayed underwriting feedback ---
    instant = rng.random(n) < .20
    d_appr = np.where(instant, rng.uniform(0, 2, n), np.minimum(rng.lognormal(np.log(84), .9, n), max_uw_hours))
    d_rej = np.minimum(rng.lognormal(np.log(4), 1.0, n), max_uw_hours)
    delay = np.where(approved, d_appr, d_rej)
    snapshot = float(n_days * 24)
    age = snapshot - ts_hours
    observed = (~application) | (delay <= age)
    d["click"] = click.astype(int)
    d["application"] = application.astype(int)
    d["underwriting_delay_hours"] = np.where(application, delay, np.nan).round(2)
    d["observation_age_hours"] = age.round(2)
    d["is_decision_observed"] = observed.astype(int)
    d["approved_observed"] = np.where(application & observed, approved.astype(float), np.where(~application, 0.0, np.nan))
    d["bounty_usd_observed"] = np.where(approved & observed, bounty_latent, np.nan)

    # --- first-price market with right-censored log ---
    mu = (np.log(np.array([PUB[p]["cpm"] for p in pub])) + .20 * (intent - .5) + d["ad_slot_position"].map(SLOT_PRICE).to_numpy()
          + d["device_tier"].map(DEV_PRICE).to_numpy() + d["ssp_id"].map(SSP_PRICE).to_numpy() + .15 * cr
          + .12 * np.cos(2 * np.pi * (hour - 19) / 24))
    sigma = .30 + .08 * (d["ad_slot_position"].to_numpy() == "above_fold") + .05 * (pub == "Cash_Advance_Subprime")
    z = np.exp(mu + sigma * rng.normal(size=n))
    b_hist = np.exp(mu + .10 + .50 * rng.normal(size=n))
    won = b_hist >= z
    d["logged_bid_cpm"] = b_hist.round(4)
    d["won"] = won.astype(int)
    d["clearing_price_cpm_observed"] = np.where(won, z, np.nan).round(4)

    # --- simulator truth (evaluation / counterfactual replay only) ---
    d["truth_p_ctr"] = p_ctr; d["truth_p_cvr"] = p_cvr; d["truth_p_approval"] = p_apr; d["truth_exp_bounty"] = exp_bounty
    d["truth_mu"] = mu; d["truth_sigma"] = sigma; d["truth_clearing_price_cpm"] = z
    d["truth_approved"] = approved.astype(int)
    d["truth_bounty_usd"] = np.where(approved, bounty_latent, 0.0)
    d["eval_app_latent"] = app_latent.astype(int)       # would the user apply if they clicked? (counterfactual)
    d["eval_approval_latent"] = apr_latent.astype(int)  # would underwriting approve if they applied?
    d["eval_bounty_latent"] = bounty_latent

    # --- audit-only shadow attribute: mild correlation with liquidity & inventory mix (a proxy risk to monitor) ---
    base = np.log(np.array([.58, .26, .16]))[None, :] + np.zeros((n, 3))
    base[:, 1] += .20 * (1.5 - liq_idx) + .15 * (pub == "Cash_Advance_Subprime")
    base[:, 2] += .20 * (1.5 - liq_idx) + .20 * (pub == "Cash_Advance_Subprime")
    pr = np.exp(base - base.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    g = (rng.random(n)[:, None] > pr.cumsum(1)).sum(1).clip(0, 2)
    audit = pd.DataFrame({"request_id": d["request_id"], PROTECTED_COLS[0]: [PROTECTED_GROUPS[i] for i in g]})

    meta = {"n_rows": n, "n_days": n_days, "snapshot_hours": snapshot, "cat_cols": CAT_COLS, "cont_cols": CONT_COLS,
            "cat_vocab": {k: [str(x) for x in v] for k, v in CAT_VOCAB.items()},
            "excluded_from_training": PROTECTED_COLS + [c for c in d.columns if c.startswith(("truth_", "eval_"))],
            "publisher_ground_truth": {p: {k: v for k, v in PUB[p].items() if k in ("ctr", "cvr", "appr", "cpm", "bounty")} for p in PUBLISHERS},
            "bounty_tiers_usd": BOUNTY_TIERS}
    return d, audit, meta


def _hour_probs() -> np.ndarray:
    h = np.arange(24)
    w = 1.0 + .6 * np.cos(2 * np.pi * (h - 20) / 24) + .2 * np.cos(2 * np.pi * (h - 12) / 12)
    return w / w.sum()


def _pick_rows(rng, pub, table) -> np.ndarray:
    out = np.zeros(len(pub), dtype=int)
    for p, probs in table.items():
        m = pub == p
        out[m] = rng.choice(len(probs), int(m.sum()), p=np.array(probs) / np.sum(probs))
    return out


def main() -> None:
    cfg = load_config()
    ensure_output_tree()
    d, audit, meta = generate(cfg["data"]["n_rows"], cfg["data"]["n_days"], cfg["seed"], cfg["data"]["max_underwriting_hours"])
    od = out_dir("data")
    d.to_parquet(od / "bid_requests.parquet", index=False)
    audit.to_parquet(od / "audit_shadow_attributes.parquet", index=False)
    d.head(500).to_csv(od / "bid_requests_sample.csv", index=False)
    (od / "feature_meta.json").write_text(json.dumps(meta, indent=2))
    summ = d.groupby("publisher_category").agg(rows=("request_id", "size"), ctr=("click", "mean"),
                                               applications=("application", "sum"), approved=("truth_approved", "sum"),
                                               win_rate=("won", "mean"), pending=("is_decision_observed", lambda s: 1 - s.mean()))
    summ["cvr_app_per_click"] = summ["applications"] / d.groupby("publisher_category")["click"].sum()
    summ["approval_per_app"] = summ["approved"] / summ["applications"]
    log.info("generated %d rows\n%s", len(d), summ.round(4).to_string())
    summ.round(5).to_csv(out_dir("metrics") / "data_summary.csv")


if __name__ == "__main__":
    main()
