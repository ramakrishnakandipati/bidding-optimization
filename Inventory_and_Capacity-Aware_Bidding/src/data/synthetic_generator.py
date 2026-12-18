"""Synthetic hospitality + e-commerce auction / inventory / parity dataset.

Each row is one auction opportunity for an (item, expiration-date) pair observed
``days_to_expiration`` days before the stock perishes.  Ground truth is generated
from a latent booking-curve / Negative-Binomial organic-demand process so that the
shadow price, the parity collapse and the cannibalisation are all *measurable*.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

from ..utils.gpu_utils import OUT, load_config, ensure_dirs
from ..utils.logger import get_logger

log = get_logger("data")

TAU = {"hospitality_room": 22.0, "ecommerce_sku": 18.0}   # booking-curve time constants (days)
BASE_CANNIBAL = 0.20                                       # share of paid buyers who'd have bought direct anyway


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def booking_share(t, tau):
    """Share of total demand still to arrive within the last ``t`` days before expiry."""
    return 1.0 - np.exp(-(np.asarray(t, dtype=float) + 0.5) / tau)


def true_cvr_logit(gap, load, t, remaining, hosp):
    """Ground-truth conversion-per-click logit. Monotone decreasing in ``gap``."""
    gap = np.asarray(gap, float)
    base = -2.3 + 0.3 * hosp
    undercut = 38.0 * np.maximum(gap, 0) + 1.6 * _sig((gap - 0.02) / 0.008)
    leader = 5.0 * np.maximum(-gap, 0)
    w_par = _sig(-(gap - 0.01) / 0.01)                       # only at parity / better
    urgency = 0.9 * w_par * np.exp(-t / 12.0) * (0.5 + load)
    return base - undercut + np.minimum(leader, 0.6) + urgency


def generate(cfg: dict | None = None, save: bool = True) -> pd.DataFrame:
    cfg = cfg or load_config()
    d = cfg["data"]
    rng = np.random.default_rng(cfg["seed"])
    n_items, n_days, rpd = d["n_items"], d["n_days"], d["rows_per_item_day"]

    hosp_mask = rng.random(n_items) < d["hospitality_share"]
    vertical = np.where(hosp_mask, "hospitality_room", "ecommerce_sku")
    capacity = np.where(hosp_mask, rng.integers(20, 200, n_items), rng.integers(60, 600, n_items))
    base_price = np.where(hosp_mask, np.clip(rng.lognormal(np.log(180), 0.45, n_items), 70, 600),
                          np.clip(rng.lognormal(np.log(60), 0.7, n_items), 15, 400))
    mfrac = np.where(hosp_mask, rng.uniform(0.30, 0.50, n_items), rng.uniform(0.18, 0.38, n_items))
    ratio = np.clip(rng.lognormal(0.0, 0.35, n_items), 0.35, 2.4)
    alpha = rng.uniform(0.10, 0.45, n_items)
    event = np.where(rng.random(n_days) < 0.10, 1.5, 1.0)
    dow = 1 + 0.25 * np.sin(2 * np.pi * np.arange(n_days) / 7)

    n = n_items * n_days * rpd
    item = np.repeat(np.arange(n_items), n_days * rpd)
    day = np.tile(np.repeat(np.arange(n_days), rpd), n_items)
    t = rng.integers(0, 91, n)
    hosp = hosp_mask[item].astype(float)
    cap = capacity[item].astype(float)
    ratio_id = np.clip(ratio[item] * dow[day] * event[day], 0.3, 3.0)
    lam = cap * ratio_id
    tau = np.where(hosp_mask[item], TAU["hospitality_room"], TAU["ecommerce_sku"])

    g = booking_share(t, tau)
    sold = np.minimum(cap, rng.poisson(lam * (1 - g))).astype(float)
    remaining = cap - sold
    load = sold / cap
    mu_true = lam * g
    a_true = alpha[item]
    shape = 1.0 / a_true
    d_future = rng.poisson(rng.gamma(shape, a_true * mu_true + 1e-9))
    organic_sellout = (d_future >= remaining).astype(int)
    forecast = mu_true * np.exp(rng.normal(0, 0.12, n))
    pickup7 = rng.poisson(lam * np.clip(booking_share(t + 7, tau) - g, 0, 1)).astype(float)
    hist_pickup = cap * ratio[item] * np.clip(booking_share(t + 7, tau) - g, 0, 1) * rng.uniform(0.9, 1.1, n)

    # ---- prices & parity -------------------------------------------------
    self_price = base_price[item] * (1 + 0.20 * (load - 0.5) * hosp) * np.exp(rng.normal(0, 0.05, n))
    u = rng.random(n)
    gap = np.where(u < 0.30, -rng.uniform(0.005, 0.12, n),
                   np.where(u < 0.60, rng.normal(0.0, 0.008, n), rng.uniform(0.012, 0.15, n)))
    low = self_price * (1 - gap)
    steps = rng.uniform(0.005, 0.06, (n, 3))
    comps = np.column_stack([low, low * (1 + steps[:, 0]),
                             low * (1 + steps[:, 0] + steps[:, 1]),
                             low * (1 + steps[:, 0] + steps[:, 1] + steps[:, 2])])
    second = comps[:, 1]
    rank = 1 + (comps < self_price[:, None]).sum(1)
    rank = np.clip(rank, 1, 5)
    gap = (self_price - low) / self_price
    is_leader = (self_price <= low).astype(int)
    margin = self_price * mfrac[item]

    # ---- behaviour ---------------------------------------------------------
    ctr_logit = (-2.0 + 0.5 * hosp + 0.35 * is_leader - 0.3 * (rank - 1) - 3.0 * np.maximum(gap, 0)
                 + 0.4 * load ** 2)
    ctr = _sig(ctr_logit)
    cvr = _sig(true_cvr_logit(gap, load, t, remaining, hosp))
    cvr = np.where(remaining <= 0, 0.0, cvr)
    clicked = (rng.random(n) < ctr).astype(int)
    converted = (clicked * (rng.random(n) < cvr)).astype(int)
    p_sellout_true = np.where(remaining <= 0, 1.0,
                              stats.nbinom.sf(remaining - 1, 1 / a_true, (1 / a_true) / (1 / a_true + mu_true + 1e-9)))
    would_organic = np.maximum(organic_sellout, (rng.random(n) < BASE_CANNIBAL).astype(int))
    cvr_market = _sig(-2.3 + 0.3 * hosp)
    cpc = np.maximum(0.05, margin * cvr_market * rng.lognormal(np.log(0.5), 0.4, n))

    df = pd.DataFrame({
        "item_id": item, "vertical": vertical[item], "expiry_date_idx": day,
        "total_capacity": cap.astype(int), "remaining_units": remaining.astype(int),
        "load_factor": load, "days_to_expiration": t, "pickup_last_7d": pickup7,
        "historical_avg_pickup": hist_pickup, "organic_demand_forecast": forecast,
        "self_price": self_price, "lowest_competitor_price": low, "second_lowest_price": second,
        "price_gap_pct": gap, "is_price_leader": is_leader, "auction_price_rank": rank,
        "unit_net_margin": margin,
        "clicked": clicked, "converted": converted, "clearing_cpc": cpc,
        "organic_demand_future": d_future, "organic_sellout": organic_sellout,
        "would_convert_organically": would_organic,
        "true_pctr": ctr, "true_pcvr": cvr, "true_sellout_prob": p_sellout_true,
        "true_mu": mu_true, "true_alpha": a_true,
        "auction_weight": 100.0,
    })
    n_test = int(round(n_days * d["test_frac_days"])); n_val = int(round(n_days * d["val_frac_days"]))
    df["split"] = np.where(df.expiry_date_idx >= n_days - n_test, "test",
                           np.where(df.expiry_date_idx >= n_days - n_test - n_val, "val", "train"))
    log.info("generated %d rows | items=%d dates=%d | CTR=%.3f CVR|click=%.3f sellout=%.2f",
             len(df), n_items, n_days, df.clicked.mean(), df.converted.sum() / max(df.clicked.sum(), 1),
             df.organic_sellout.mean())
    if save:
        ensure_dirs()
        df.to_parquet(OUT / "data" / "auctions.parquet", index=False)
        df.sample(5000, random_state=0).to_csv(OUT / "data" / "auctions_sample.csv", index=False)
    return df


def load_dataset() -> pd.DataFrame:
    p = OUT / "data" / "auctions.parquet"
    return pd.read_parquet(p) if p.exists() else generate()


if __name__ == "__main__":
    print(generate().describe().T.to_string())
