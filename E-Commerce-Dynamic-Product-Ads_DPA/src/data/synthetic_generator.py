"""Synthetic e-commerce catalog, user base and RTB impression/click/purchase/return logs.

Ground-truth latent probabilities are kept in the event table (columns prefixed ``true_``)
so the offline counterfactual auction replay can draw unbiased outcomes.

Engagement rates are intentionally inflated versus production retargeting (CTR ~6%,
CVR|click ~12%) so that 250k events yield enough purchase/return labels for training;
CPM units scale accordingly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.gpu_utils import SEED, load_config, out_dir
from ..utils.logger import get_logger

log = get_logger("dpa.data")

CATEGORIES = ["Electronics", "Apparel", "Luxury Goods", "Accessories", "Home"]
DEVICES = ["mobile", "desktop", "tablet"]
EXCHANGES = ["ex_alpha", "ex_beta", "ex_gamma"]
EXCH_MULT = {"ex_alpha": 1.00, "ex_beta": 1.25, "ex_gamma": 0.80}   # exchange price level
PERSONAS = ["luxury_buyer", "bargain_hunter", "frequent_returner", "general"]
HALO_REF_PROFIT = 20.0          # $ cross-sell profit per +1.0 of halo multiplier
HALO_ATTACH_PROFIT = 80.0       # realised profit when an accessory attaches
COMP_ROAS = 12.0                # implied revenue ROAS of competing bidders
SHIFTS: dict = {}               # logit calibration shifts of the latent truth model


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate(logit: np.ndarray, target: float):
    """Shift logits by bisection so that mean(sigmoid) == target. Returns (probs, shift)."""
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(logit + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    shift = (lo + hi) / 2
    return _sigmoid(logit + shift), shift


def true_logits(users: pd.DataFrame, skus: pd.DataFrame, uid, sid, device, recency, freq7, abandons):
    """Latent ground-truth click/conversion logits (uncalibrated) and return probability for (user, sku, context)."""
    u = users.iloc[uid] if not isinstance(uid, pd.Series) else users.iloc[uid.values]
    sk = skus.iloc[sid]
    price = sk.retail_price.values
    lnp = np.log(price)
    intent, pref, sens = u.true_intent.values, u.true_price_pref.values, u.true_price_sens.values
    aff = u[[f"true_aff_{j}" for j in range(5)]].values
    cat_idx = sk.category.map({c: i for i, c in enumerate(CATEGORIES)}).values
    cat_aff_j = aff[np.arange(len(sk)), cat_idx]
    device = np.asarray(device)
    l_ctr = (sk.true_appeal.values + 0.5 * intent + 3.0 * (cat_aff_j - 0.2) - 0.5 * np.abs(lnp - pref)
             + np.array([0.15, 0.0, -0.1])[device] - 0.04 * recency + 0.12 * np.log1p(freq7))
    l_cvr = (sk.true_conv_quality.values + 0.7 * intent + 0.30 * np.minimum(abandons, 4)
             - 0.45 * sens * np.maximum(lnp - pref, -1.0) + 0.1 * (device == 1))
    p_ret = np.clip(sk.base_return_rate.values * u.true_ret_mult.values, 0.005, 0.75)
    return l_ctr, l_cvr, p_ret


def true_probabilities(users, skus, uid, sid, device, recency, freq7, abandons, shifts: dict):
    """Ground-truth (pCTR, pCVR, pReturn, expected net basket margin) for arbitrary user/sku/context rows."""
    l_ctr, l_cvr, p_ret = true_logits(users, skus, uid, sid, device, recency, freq7, abandons)
    p_ctr, p_cvr = _sigmoid(l_ctr + shifts["ctr"]), _sigmoid(l_cvr + shifts["cvr"])
    sk = skus.iloc[sid]
    exp_margin = sk.retail_price.values - sk.cogs.values - sk.shipping_cost.values - sk.retail_price.values * p_ret + sk.halo_profit.values
    return p_ctr, p_cvr, p_ret, exp_margin


def true_market_cpm(true_ctcvr, price, exchange, floor, noise):
    """Competing top bid (first-price): revenue-driven ROAS bidders, exchange-specific price level."""
    exch_mult = np.array([EXCH_MULT[e] for e in EXCHANGES])[np.asarray(exchange)]
    rev_cpm = 1000.0 * true_ctcvr * price
    return np.maximum(exch_mult * rev_cpm / COMP_ROAS * noise, floor * 0.9)


# ----------------------------------------------------------------------------- catalog
def generate_catalog(n_skus: int, rng: np.random.Generator) -> pd.DataFrame:
    counts = {"Electronics": 0.30, "Apparel": 0.24, "Luxury Goods": 0.08, "Accessories": 0.22, "Home": 0.16}
    cat_list = []
    for c, f in counts.items():
        cat_list += [c] * int(round(n_skus * f))
    cat_list = (cat_list + ["Home"] * n_skus)[:n_skus]
    rows = []
    for i, cat in enumerate(cat_list):
        u = rng.random()
        r = {"sku_id": i, "category": cat}
        if cat == "Electronics":
            if u < 0.35:       # Revenue Trap: high price, high CTR, razor-thin margin / high returns
                price = float(np.clip(rng.lognormal(6.7, 0.45), 350, 3200))
                if rng.random() < 0.5:
                    cogs_f, ret = rng.uniform(0.80, 0.86), rng.uniform(0.04, 0.09)
                else:
                    cogs_f, ret = rng.uniform(0.74, 0.80), rng.uniform(0.14, 0.20)
                r.update(archetype="revenue_trap", private_label=0, cogs=price * cogs_f,
                         shipping_cost=rng.uniform(18, 45), base_return_rate=ret,
                         halo=rng.uniform(1.0, 1.25), appeal=rng.normal(0.9, 0.3), conv_q=rng.normal(-0.15, 0.3))
            else:
                price = float(np.clip(rng.lognormal(5.0, 0.6), 40, 900))
                r.update(archetype="standard", private_label=0, cogs=price * rng.uniform(0.62, 0.78),
                         shipping_cost=rng.uniform(8, 30), base_return_rate=rng.uniform(0.05, 0.13),
                         halo=rng.uniform(1.0, 1.4), appeal=rng.normal(0.1, 0.35), conv_q=rng.normal(0.0, 0.3))
        elif cat == "Apparel":
            if u < 0.30:       # Profit Gem: private-label apparel
                price = float(np.clip(rng.lognormal(4.9, 0.4), 60, 380))
                r.update(archetype="profit_gem", private_label=1, cogs=price * rng.uniform(0.30, 0.42),
                         shipping_cost=rng.uniform(5, 11), base_return_rate=rng.uniform(0.03, 0.08),
                         halo=rng.uniform(1.0, 1.3), appeal=rng.normal(0.15, 0.3), conv_q=rng.normal(0.45, 0.3))
            else:
                price = float(np.clip(rng.lognormal(4.1, 0.5), 18, 220))
                r.update(archetype="standard", private_label=0, cogs=price * rng.uniform(0.42, 0.60),
                         shipping_cost=rng.uniform(4, 10), base_return_rate=rng.uniform(0.14, 0.28),
                         halo=rng.uniform(1.0, 1.2), appeal=rng.normal(0.0, 0.35), conv_q=rng.normal(0.0, 0.3))
        elif cat == "Luxury Goods":
            if u < 0.50:       # Profit Gem: private-label leather goods
                price = float(np.clip(rng.lognormal(5.9, 0.45), 200, 1800))
                r.update(archetype="profit_gem", private_label=1, cogs=price * rng.uniform(0.28, 0.40),
                         shipping_cost=rng.uniform(8, 18), base_return_rate=rng.uniform(0.03, 0.07),
                         halo=rng.uniform(1.0, 1.3), appeal=rng.normal(0.1, 0.3), conv_q=rng.normal(0.4, 0.3))
            else:
                price = float(np.clip(rng.lognormal(6.1, 0.5), 250, 3000))
                r.update(archetype="standard", private_label=0, cogs=price * rng.uniform(0.55, 0.68),
                         shipping_cost=rng.uniform(10, 25), base_return_rate=rng.uniform(0.05, 0.12),
                         halo=rng.uniform(1.0, 1.2), appeal=rng.normal(0.2, 0.35), conv_q=rng.normal(0.0, 0.3))
        elif cat == "Accessories":
            if u < 0.40:       # Loss leader: cheap case/cable that drives accessory attach
                price = float(np.clip(rng.lognormal(2.7, 0.4), 7, 40))
                r.update(archetype="loss_leader", private_label=0, cogs=price * rng.uniform(0.88, 1.02),
                         shipping_cost=rng.uniform(3.5, 6.5), base_return_rate=rng.uniform(0.03, 0.08),
                         halo=rng.uniform(1.8, 3.5), appeal=rng.normal(0.5, 0.3), conv_q=rng.normal(0.6, 0.3))
            else:
                price = float(np.clip(rng.lognormal(3.8, 0.55), 12, 140))
                r.update(archetype="standard", private_label=int(rng.random() < 0.4), cogs=price * rng.uniform(0.35, 0.52),
                         shipping_cost=rng.uniform(3, 8), base_return_rate=rng.uniform(0.04, 0.10),
                         halo=rng.uniform(1.0, 1.3), appeal=rng.normal(0.0, 0.35), conv_q=rng.normal(0.1, 0.3))
        else:  # Home
            price = float(np.clip(rng.lognormal(4.6, 0.7), 20, 700))
            r.update(archetype="standard", private_label=int(rng.random() < 0.25), cogs=price * rng.uniform(0.52, 0.70),
                     shipping_cost=rng.uniform(8, 38), base_return_rate=rng.uniform(0.05, 0.12),
                     halo=rng.uniform(1.0, 1.25), appeal=rng.normal(-0.1, 0.35), conv_q=rng.normal(0.0, 0.3))
        r["retail_price"] = round(price, 2)
        r["cogs"] = round(float(r["cogs"]), 2)
        r["shipping_cost"] = round(float(r["shipping_cost"]), 2)
        r["base_return_rate"] = round(float(r["base_return_rate"]), 4)
        r["halo_basket_multiplier"] = round(float(r.pop("halo")), 3)
        r["stock_qty"] = int(0 if rng.random() < 0.05 else rng.integers(1, 800))
        r["true_appeal"] = float(r.pop("appeal"))
        r["true_conv_quality"] = float(r.pop("conv_q"))
        rows.append(r)
    df = pd.DataFrame(rows)
    df["gross_margin_pct"] = (df.retail_price - df.cogs) / df.retail_price
    df["halo_profit"] = np.minimum((df.halo_basket_multiplier - 1.0) * HALO_REF_PROFIT, 60.0)
    df["true_net_margin"] = (df.retail_price - df.cogs - df.shipping_cost
                             - df.retail_price * df.base_return_rate + df.halo_profit)
    df["net_margin_pct"] = (df.retail_price - df.cogs - df.shipping_cost
                            - df.retail_price * df.base_return_rate) / df.retail_price
    return df


# ----------------------------------------------------------------------------- users
def generate_users(n_users: int, rng: np.random.Generator) -> pd.DataFrame:
    persona = rng.choice(len(PERSONAS), size=n_users, p=[0.15, 0.30, 0.12, 0.43])
    alpha = {0: [1.5, 0.6, 4.0, 1.0, 0.8], 1: [1.0, 2.0, 0.2, 3.0, 2.0],
             2: [2.0, 3.5, 0.6, 1.0, 1.0], 3: [2.0, 2.0, 1.0, 2.0, 2.0]}
    aff = np.zeros((n_users, 5))
    for p in range(4):
        idx = np.where(persona == p)[0]
        aff[idx] = rng.dirichlet(alpha[p], size=len(idx))
    pref_mu = np.array([5.6, 3.6, 4.6, 4.4])[persona]
    price_pref = pref_mu + rng.normal(0, 0.3, n_users)
    intent = rng.normal(np.array([0.5, -0.1, 0.0, 0.0])[persona], 1.0)
    ret_mult = np.array([0.8, 1.0, 2.6, 1.0])[persona] * rng.lognormal(0, 0.15, n_users)
    price_sens = np.array([0.1, 1.0, 0.5, 0.5])[persona] * rng.uniform(0.7, 1.3, n_users)
    df = pd.DataFrame({
        "user_id": np.arange(n_users), "persona": [PERSONAS[p] for p in persona],
        "true_intent": intent, "true_price_pref": price_pref, "true_ret_mult": ret_mult,
        "true_price_sens": price_sens,
    })
    for j, c in enumerate(CATEGORIES):
        df[f"true_aff_{j}"] = aff[:, j]
        noisy = np.clip(aff[:, j] + rng.normal(0, 0.03, n_users), 0, None)
        df[f"u_view_share_{j}"] = noisy
    s = df[[f"u_view_share_{j}" for j in range(5)]].sum(axis=1).replace(0, 1)
    for j in range(5):
        df[f"u_view_share_{j}"] = df[f"u_view_share_{j}"] / s
    df["u_avg_view_price_log"] = price_pref + rng.normal(0, 0.25, n_users)
    df["u_hist_purchases"] = rng.poisson(np.exp(0.4 + 0.4 * intent))
    df["u_hist_return_rate"] = np.clip(0.07 * ret_mult + rng.normal(0, 0.03, n_users), 0, 0.9)
    df["u_pref_device"] = rng.choice(len(DEVICES), n_users, p=[0.62, 0.30, 0.08])
    return df


# ----------------------------------------------------------------------------- events
def generate_events(users: pd.DataFrame, skus: pd.DataFrame, n_events: int, rng: np.random.Generator) -> pd.DataFrame:
    n_users = len(users)
    w = np.exp(0.5 * users.true_intent.values)
    w /= w.sum()
    uid = rng.choice(n_users, size=n_events, p=w)
    aff = users[[f"true_aff_{j}" for j in range(5)]].values[uid]
    # 70% impressions are retargeted into the user's affine category; 30% are exploratory
    cdf = np.cumsum(aff, axis=1)
    cat_idx = (rng.random((n_events, 1)) > cdf).sum(axis=1).clip(0, 4)
    cat_idx = np.where(rng.random(n_events) < 0.30, rng.integers(0, 5, n_events), cat_idx)
    by_cat = [skus.index[skus.category == c].values for c in CATEGORIES]
    sku_idx = np.empty(n_events, dtype=np.int64)
    for j in range(5):
        m = cat_idx == j
        sku_idx[m] = rng.choice(by_cat[j], size=m.sum())
    sk = skus.iloc[sku_idx]
    price = sk.retail_price.values
    lnp = np.log(price)

    intent = users.true_intent.values[uid]
    pref = users.true_price_pref.values[uid]
    sens = users.true_price_sens.values[uid]
    ts = np.sort(rng.uniform(0, 30 * 24, n_events))          # hours over 30 days
    hour = (ts % 24).astype(int)
    device = rng.choice(len(DEVICES), n_events, p=[0.60, 0.32, 0.08])
    exch = rng.choice(len(EXCHANGES), n_events, p=[0.45, 0.35, 0.20])
    recency = np.clip(rng.exponential(6.0 / (1 + np.exp(intent)), n_events), 0.05, 30)
    freq7 = rng.poisson(np.exp(0.9 + 0.5 * intent))
    abandons = rng.poisson(np.exp(-0.3 + 0.45 * intent + 0.3 * (users.persona.values[uid] == "bargain_hunter")))
    floor = np.round(rng.gamma(4.0, 3.0, n_events) * np.array([EXCH_MULT[e] for e in EXCHANGES])[exch], 2) + 2.0

    l_ctr, l_cvr, p_ret = true_logits(users, skus, uid, sku_idx, device, recency, freq7, abandons)
    p_ctr, sh_ctr = _calibrate(l_ctr, 0.06)
    p_cvr, sh_cvr = _calibrate(l_cvr, 0.12)
    SHIFTS.update({"ctr": float(sh_ctr), "cvr": float(sh_cvr)})
    click = rng.random(n_events) < p_ctr
    purchase = click & (rng.random(n_events) < p_cvr)
    returned = purchase & (rng.random(n_events) < p_ret)
    mult = sk.halo_basket_multiplier.values
    attach_p = np.clip((mult - 1.0) * HALO_REF_PROFIT / HALO_ATTACH_PROFIT, 0, 0.9)
    halo_real = (rng.random(n_events) < attach_p) * HALO_ATTACH_PROFIT * purchase
    # Realised basket margin: refunds are written off at full price (matches Net SKU Margin formula in expectation)
    basket_margin = np.where(purchase, price - sk.cogs.values - sk.shipping_cost.values - returned * price + halo_real, np.nan)

    true_ctcvr = p_ctr * p_cvr
    true_exp_margin = price - sk.cogs.values - sk.shipping_cost.values - price * p_ret + sk.halo_profit.values
    rev_cpm = 1000.0 * true_ctcvr * price
    # --- first-price auction log: competing top bid is revenue-driven (ROAS bidders) and exchange-specific
    market = true_market_cpm(true_ctcvr, price, exch, floor, rng.lognormal(0.0, 0.30, n_events))
    logged_bid = np.maximum(rev_cpm / COMP_ROAS * rng.lognormal(0.0, 0.55, n_events), 0.5)
    won = (logged_bid >= market) & (logged_bid >= floor)
    # lost auctions reveal the clearing price; won auctions only reveal market < bid (censored)
    observed_market = np.where(~won, market, np.nan)

    ev = pd.DataFrame({
        "event_id": np.arange(n_events), "ts_hours": ts, "hour": hour, "dow": ((ts // 24) % 7).astype(int),
        "user_id": uid, "sku_id": sk.sku_id.values, "device": device, "exchange": exch, "floor_cpm": floor,
        "recency_days": recency, "frequency_7d": freq7, "cart_abandons_30d": abandons,
        "click": click.astype(int), "purchase": purchase.astype(int), "returned": returned.astype(int),
        "basket_margin": basket_margin, "logged_bid_cpm": logged_bid, "won": won.astype(int),
        "observed_market_cpm": observed_market,
        "true_ctr": p_ctr, "true_cvr": p_cvr, "true_ctcvr": true_ctcvr, "true_ret": p_ret,
        "true_exp_margin": true_exp_margin, "true_market_cpm": market,
    })
    return ev


def generate_all(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    rng = np.random.default_rng(SEED)
    d = cfg["data"]
    skus = generate_catalog(d["n_skus"], rng)
    users = generate_users(d["n_users"], rng)
    events = generate_events(users, skus, d["n_events"], rng)
    raw = out_dir("features", "raw")
    import json as _json
    with open(raw / "truth_params.json", "w") as f:
        _json.dump(SHIFTS, f)
    skus.to_parquet(raw / "skus.parquet")
    users.to_parquet(raw / "users.parquet")
    events.to_parquet(raw / "events.parquet")
    stats = {
        "skus": len(skus), "users": len(users), "events": len(events),
        "ctr": float(events.click.mean()), "cvr_given_click": float(events.purchase.sum() / max(events.click.sum(), 1)),
        "return_rate": float(events.returned.sum() / max(events.purchase.sum(), 1)),
        "purchases": int(events.purchase.sum()), "win_rate_logged": float(events.won.mean()),
        "archetypes": skus.archetype.value_counts().to_dict(),
        "trap_mean_net_margin_pct": float(skus[skus.archetype == "revenue_trap"].net_margin_pct.mean()),
        "gem_mean_net_margin_pct": float(skus[skus.archetype == "profit_gem"].net_margin_pct.mean()),
    }
    log.info("synthetic data generated: %s", stats)
    return {"skus": skus, "users": users, "events": events, "stats": stats}  # type: ignore[dict-item]


if __name__ == "__main__":
    generate_all()
