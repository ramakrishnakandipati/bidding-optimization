"""Synthetic mobile-gaming UA RTB data: impressions, MMP postbacks, D0/D1 telemetry.

Key properties
- Zero-inflated heavy-tailed LTV: ~94% non-payers (IAA only), ~5% minnows/dolphins, ~1% whales.
- Whales concentrate in Flagship GPU x (4X Strategy / RPG) x Playable segments.
- iOS SKAN (ATT opt-out) rows have coarsened device_tier; Android is GAID based.
- Creative / publisher drift: "fresh" creatives only appear in the recent window, so a student trained on
  mature cohorts alone cannot know them (this is what teacher distillation fixes).
- First-price clearing price: observed when won, right-censored at our logged bid when lost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..utils.device import load_config, out_dir, seed_everything
from ..utils.logger import get_logger

log = get_logger("ua.data")

GENRES = ["Hyper-Casual", "Puzzle", "RPG", "4X Strategy", "Casino"]
FORMATS = ["Playable", "Rewarded Video", "Interstitial"]
TIERS = ["Flagship GPU", "Mid-Range", "Budget"]
OSES = ["iOS", "Android"]
CONNS = ["Wi-Fi", "5G", "4G"]

GENRE_CTR = {"Hyper-Casual": 0.35, "Puzzle": 0.1, "RPG": 0.0, "4X Strategy": -0.1, "Casino": 0.05}
GENRE_CTI = {"Hyper-Casual": 0.1, "Puzzle": 0.0, "RPG": 0.15, "4X Strategy": 0.2, "Casino": -0.05}
GENRE_WHALE = {"Hyper-Casual": -1.0, "Puzzle": -0.3, "RPG": 0.8, "4X Strategy": 1.1, "Casino": 0.3}
FORMAT_CTR = {"Playable": 0.45, "Rewarded Video": 0.25, "Interstitial": -0.2}
FORMAT_CTI = {"Playable": 0.65, "Rewarded Video": 0.0, "Interstitial": -0.2}
FORMAT_WHALE = {"Playable": 0.6, "Rewarded Video": 0.05, "Interstitial": -0.2}
TIER_CTR = {"Flagship GPU": 0.1, "Mid-Range": 0.0, "Budget": -0.1}
TIER_CTI = {"Flagship GPU": 0.25, "Mid-Range": 0.0, "Budget": -0.35}
TIER_WHALE = {"Flagship GPU": 1.1, "Mid-Range": 0.2, "Budget": -0.6}
CONN_CTI = {"Wi-Fi": 0.3, "5G": 0.1, "4G": -0.3}
COUNTRY_WHALE = {1: 0.6, 2: 0.0, 3: -0.7}
COUNTRY_PRICE = {1: 0.35, 2: 0.0, 3: -0.45}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _fit_intercept(logit: np.ndarray, target: float) -> np.ndarray:
    f = lambda b: _sigmoid(logit + b).mean() - target
    return _sigmoid(logit + brentq(f, -12, 12))


def _normalise_prob(raw: np.ndarray, mean: float, cap: float = 0.45) -> np.ndarray:
    p = raw * mean / raw.mean()
    for _ in range(5):                      # re-normalise after capping
        p = np.clip(p, 0, cap)
        p = p * mean / p.mean()
    return np.clip(p, 0, cap)


def generate(cfg: dict | None = None, save: bool = True) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    dc = cfg["data"]
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    N = dc["n_impressions"]
    P, C, F = dc["n_publishers"], dc["n_creatives"], dc["n_fresh_creatives"]

    # ---------------- latent publisher / creative effects ----------------
    pub_genre = rng.choice(GENRES, size=P, p=[0.30, 0.20, 0.20, 0.15, 0.15])
    pub_q = rng.normal(0, 1, P)                       # traffic quality
    pub_whale = rng.normal(0, 0.5, P)
    pub_w = 1.0 / np.arange(1, P + 1) ** 0.7
    pub_w = pub_w[rng.permutation(P)]
    pub_w /= pub_w.sum()
    cre_ctr = rng.normal(0, 0.45, C)
    cre_cti = rng.normal(0, 0.40, C)
    cre_whale = rng.normal(0, 0.35, C)
    fresh_ids = np.arange(C - F, C)                   # creatives launched only in the recent window
    cre_whale[fresh_ids] += rng.normal(0.7, 0.4, F)   # fresh creatives skew to higher-value players
    cre_ctr[fresh_ids] += 0.25

    # ---------------- impression-time context ----------------
    event_day = rng.integers(0, dc["horizon_days"], N)
    hour_w = np.array([1, 1, 1, 1, 1, 2, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 7, 9, 10, 10, 9, 6, 3], float)
    hour = rng.choice(24, size=N, p=hour_w / hour_w.sum())
    pub = rng.choice(P, size=N, p=pub_w)
    genre = pub_genre[pub]
    ad_format = rng.choice(FORMATS, size=N, p=[0.30, 0.45, 0.25])
    os_ = rng.choice(OSES, size=N, p=[0.45, 0.55])
    tier_true = np.where(os_ == "iOS", rng.choice(TIERS, N, p=[0.40, 0.45, 0.15]), rng.choice(TIERS, N, p=[0.15, 0.45, 0.40]))
    skan = np.where(os_ == "iOS", rng.random(N) < 0.75, rng.random(N) < 0.08).astype(int)   # ATT opt-out / LAT
    # SKAN privacy: device tier coarsened to Mid-Range 40% of the time
    tier_obs = np.where((skan == 1) & (os_ == "iOS") & (rng.random(N) < 0.4), "Mid-Range", tier_true)
    conn = rng.choice(CONNS, N, p=[0.45, 0.20, 0.35])
    country = rng.choice([1, 2, 3], N, p=[0.30, 0.35, 0.35])
    # creatives: fresh ones only appear in the recent window
    recent = event_day >= dc["fresh_creative_start_day"]
    cre = np.where(recent & (rng.random(N) < 0.40), rng.choice(fresh_ids, N), rng.integers(0, C - F, N))

    is_flag = tier_true == "Flagship GPU"
    is_strat = np.isin(genre, ["4X Strategy", "RPG"])
    is_play = ad_format == "Playable"
    g = lambda d, arr: np.vectorize(d.get)(arr).astype(float)
    hour_eff = 0.15 * np.sin(2 * np.pi * (hour - 14) / 24)

    # ---------------- click / install (ESMM chain) ----------------
    ctr_logit = (g(GENRE_CTR, genre) + g(FORMAT_CTR, ad_format) + g(TIER_CTR, tier_true) + 0.5 * pub_q[pub] + cre_ctr[cre]
                 + hour_eff + rng.normal(0, 0.25, N))
    pctr = _fit_intercept(ctr_logit, dc["target_ctr"])
    cti_logit = (g(GENRE_CTI, genre) + g(FORMAT_CTI, ad_format) + g(TIER_CTI, tier_true) + g(CONN_CTI, conn)
                 + cre_cti[cre] + 0.3 * pub_q[pub] - 0.25 * skan + rng.normal(0, 0.25, N))
    pcti = _fit_intercept(cti_logit, dc["target_cti"])
    clicked = (rng.random(N) < pctr).astype(int)
    installed = (clicked * (rng.random(N) < pcti)).astype(int)
    pipm = pctr * pcti

    # ---------------- player value tiers (zero-inflated) ----------------
    ws = (g(GENRE_WHALE, genre) + g(FORMAT_WHALE, ad_format) + g(TIER_WHALE, tier_true) + g(COUNTRY_WHALE, country)
          + 0.4 * (os_ == "iOS") + pub_whale[pub] + cre_whale[cre] + 0.9 * (is_flag & is_strat & is_play)
          + 0.6 * np.sin(2 * np.pi * (hour - 14) / 24) + rng.normal(0, 0.4, N))
    p_whale = _normalise_prob(np.exp(1.1 * ws)[installed == 1], dc["whale_rate"])
    p_minnow = _normalise_prob(np.exp(0.7 * ws)[installed == 1], dc["minnow_rate"])
    pw_all = np.zeros(N); pm_all = np.zeros(N)
    pw_all[installed == 1] = p_whale
    pm_all[installed == 1] = p_minnow
    u = rng.random(N)
    ptype = np.where(u < pw_all, 2, np.where(u < pw_all + pm_all, 1, 0)) * installed   # 0 non-payer / 1 minnow / 2 whale

    # engagement latent drives telemetry and spend amount
    eng = rng.normal(0, 1, N) + 0.5 * (ptype > 0) + 0.3 * (ptype == 2)
    z = rng.normal(0, 1, N) * 0.2 + 0.8 * eng              # standardised spend driver
    iap30 = np.zeros(N)
    w_m, m_m = ptype == 2, ptype == 1
    iap30[w_m] = np.clip(np.exp(np.log(320) + 0.65 * z[w_m]), 100, 2500)
    iap30[m_m] = np.clip(np.exp(np.log(9) + 0.7 * z[m_m]), 2, 50)
    iaa30 = (rng.uniform(0.05, 0.40, N) * (1 + 0.15 * np.clip(eng, -1, 2))) * installed
    # D7 shares: some payers convert late (zero by D7)
    frac7 = rng.beta(3, 3, N)
    late = rng.random(N) < np.where(ptype == 2, 0.10, 0.22)
    iap7 = np.where(late, 0.0, iap30 * frac7) * (ptype > 0)
    iaa7 = iaa30 * rng.uniform(0.30, 0.50, N)
    ltv30, ltv7 = iap30 + iaa30, iap7 + iaa7

    # ---------------- D0 / D1 telemetry (training-only) ----------------
    zc = np.clip(z, -2.5, 2.5)
    lam_iap = np.where(ptype == 2, 4.0 * np.exp(0.8 * zc), np.where(ptype == 1, 0.7 * np.exp(0.6 * zc), 0.015))
    d0_iap = rng.poisson(lam_iap) * installed
    d0_sessions = (1 + rng.poisson(np.clip(2.2 + 1.3 * eng + 1.6 * (ptype > 0), 0.3, None))) * installed
    tut_done = ((rng.random(N) < _sigmoid(0.9 + 0.5 * eng + 0.3 * (ptype > 0))) * installed).astype(int)
    tut_dur = np.clip(rng.normal(240 - 35 * eng - 30 * (ptype > 0), 50, N), 40, 900) * installed
    d1_ret = ((rng.random(N) < _sigmoid(-0.4 + 0.9 * eng + 1.0 * (ptype > 0))) * installed).astype(int)
    d1_level = np.clip(np.round(4 + 2.0 * eng + 3 * np.exp(0.35 * eng) + 4 * (ptype > 0) + 3 * (ptype == 2) + rng.normal(0, 0.8, N)), 1, None) * installed
    d0_ads = rng.poisson(np.clip(4.5 - 1.0 * (ptype > 0) + 0.6 * eng - 1.5 * (ptype == 2), 0.3, None)) * installed

    # ---------------- first-price auction ----------------
    # True expected D30 value per impression (generator ground truth)
    e_iap = pw_all * 330.0 + pm_all * 10.5
    e_ltv30 = e_iap + 0.23 * installed
    # impression value uses model-free proxy: pipm * E[ltv | segment]; for non-installers fall back to population mean
    seg_whale = np.exp(1.1 * ws)
    seg_p_w = _normalise_prob(seg_whale, dc["whale_rate"])
    seg_p_m = _normalise_prob(np.exp(0.7 * ws), dc["minnow_rate"])
    gt_ltv30_exp = seg_p_w * 330.0 + seg_p_m * 10.5 + 0.23
    gt_ev = pipm * gt_ltv30_exp * 1000.0                      # eCPM of expected revenue (before ROAS)
    log_ev = np.log(gt_ev)
    med_ev = float(np.median(gt_ev))
    alpha = np.log(dc["clearing_kappa"] * med_ev)
    price_tilt = g(COUNTRY_PRICE, country) * 0.4
    mkt_mu = alpha + dc["clearing_beta"] * (log_ev - np.median(log_ev)) + price_tilt
    clearing = np.exp(mkt_mu + rng.normal(0, dc["clearing_sigma"], N))
    floor = np.exp(np.log(0.22 * med_ev) + 0.5 * g(COUNTRY_PRICE, country) + rng.normal(0, 0.35, N))
    clearing = np.maximum(clearing, floor)
    # logging policy: exploratory bid independent of the realised clearing noise
    logged_bid = np.exp(mkt_mu + rng.normal(0.15, 0.70, N))
    logged_bid = np.maximum(logged_bid, floor * 0.9)
    won = (logged_bid >= clearing).astype(int)
    mkt_obs = np.where(won == 1, clearing, logged_bid)         # right-censored at bid on losses

    imp = pd.DataFrame({
        "imp_id": np.arange(N),
        "event_day": event_day, "hour_of_day": hour,
        "publisher_bundle_id": np.char.add("com.studio", np.char.zfill(pub.astype(str), 4)),
        "publisher_genre": genre, "ad_format": ad_format,
        "creative_id": np.char.add("cr_", np.char.zfill(cre.astype(str), 3)),
        "device_tier": tier_obs, "os": os_, "skan_privacy_flag": skan, "connection_type": conn,
        "country_tier": country, "floor_price_ecpm": floor.round(4),
        "clicked": clicked, "installed": installed,
        "logged_bid_ecpm": logged_bid.round(4), "won": won, "market_clearing_ecpm": mkt_obs.round(4),
        # ground truth (never fed to models; used for simulation / evaluation only)
        "gt_clearing_ecpm": clearing.round(4), "gt_pctr": pctr, "gt_pcti": pcti, "gt_ev_ecpm": gt_ev,
        "gt_device_tier": tier_true, "gt_payer_type": ptype.astype(int),
    })
    inst = installed == 1
    post = pd.DataFrame({
        "imp_id": imp.imp_id[inst].values,
        "attribution": np.where(skan[inst] == 1, np.where(os_[inst] == "iOS", "SKAN4", "GAID_LAT"), np.where(os_[inst] == "iOS", "IDFA", "GAID")),
        "iap_d7": iap7[inst], "iaa_d7": iaa7[inst], "ltv_d7": ltv7[inst],
        "iap_d30": iap30[inst], "iaa_d30": iaa30[inst], "ltv_d30": ltv30[inst],
        "d30_matured": (event_day[inst] < dc["mature_cutoff_day"]).astype(int),
    })
    tele = pd.DataFrame({
        "imp_id": imp.imp_id[inst].values,
        "tutorial_completed": tut_done[inst], "tutorial_duration_sec": tut_dur[inst].round(1),
        "d0_sessions": d0_sessions[inst].astype(int), "d1_retained": d1_ret[inst],
        "d1_level_reached": d1_level[inst].astype(int), "d0_ad_views": d0_ads[inst].astype(int),
        "d0_iap_count": d0_iap[inst].astype(int),
    })
    stats = {"n_impressions": N, "ctr": float(clicked.mean()), "ipm_per_1000": float(installed.mean() * 1000),
             "n_installers": int(inst.sum()), "payer_share": float((ptype[inst] > 0).mean()),
             "whale_share": float((ptype[inst] == 2).mean()), "minnow_share": float((ptype[inst] == 1).mean()),
             "mean_ltv30": float(ltv30[inst].mean()), "max_ltv30": float(ltv30[inst].max()),
             "whale_revenue_share": float(ltv30[inst & (ptype == 2)].sum() / ltv30[inst].sum()),
             "win_rate_logged": float(won.mean()), "median_ev_ecpm": med_ev}
    log.info("generated %s", stats)
    if save:
        d = out_dir("data")
        imp.to_parquet(d / "impressions.parquet", index=False)
        post.to_parquet(d / "mmp_postbacks.parquet", index=False)
        tele.to_parquet(d / "d0d1_telemetry.parquet", index=False)
        from ..utils.device import save_json
        save_json(stats, out_dir("metrics") / "data_summary.json")
    return {"impressions": imp, "postbacks": post, "telemetry": tele, "stats": stats}


def load_dataset() -> pd.DataFrame:
    """Impressions + postback LTVs (0 for non-installers) + telemetry (NaN for non-installers)."""
    d = out_dir("data")
    imp = pd.read_parquet(d / "impressions.parquet")
    post = pd.read_parquet(d / "mmp_postbacks.parquet")
    tele = pd.read_parquet(d / "d0d1_telemetry.parquet")
    df = imp.merge(post, on="imp_id", how="left").merge(tele, on="imp_id", how="left")
    for c in ["iap_d7", "iaa_d7", "ltv_d7", "iap_d30", "iaa_d30", "ltv_d30"]:
        df[c] = df[c].fillna(0.0)
    df["d30_matured"] = df["d30_matured"].fillna(0).astype(int)
    return df


if __name__ == "__main__":
    generate()
