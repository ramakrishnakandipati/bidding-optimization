"""Offline auction replay: Static ROAS vs Heuristic rules vs GPU Capacity-Aware bidding.

Replay rule: we win a logged auction iff our CPC bid >= the logged clearing CPC (second-price: we pay it).
Two estimators are reported: ``expected`` (uses the simulator's true click/convert/sell-out probabilities;
low variance, the headline) and ``realized`` (the sampled binary outcomes).
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

from ..utils.gpu_utils import OUT
from ..utils.logger import get_logger
from ..data.synthetic_generator import BASE_CANNIBAL
from ..optimizer.capacity_bidder import CapacityBidder, BOOST, THROTTLE, SUPPRESS, STANDARD

log = get_logger("backtest")
POLICIES = ["Static_ROAS_Bidder", "Heuristic_Rule_Bidder", "GPU_Capacity_Aware_Bidder"]


def static_bids(df, item_cvr, cfg):
    pc = df["item_id"].map(item_cvr).fillna(cfg["economics"]["static_pcvr"]).values
    return pc * df["self_price"].values / cfg["bidder"]["target_roas"]


def heuristic_bids(df, base, cfg):
    b = cfg["bidder"]; load = df["load_factor"].values; gap = df["price_gap_pct"].values; t = df["days_to_expiration"].values
    bid = base.copy()
    bid = np.where(load > 0.9, 0.0, bid); bid = np.where(gap > 0.05, 0.0, bid)
    bid = np.where((t < 7) & (load < 0.5), bid * 1.3, bid)
    return np.where(df["remaining_units"].values <= 0, 0.0, bid)


def metrics_for(df, win, cfg) -> dict:
    W = df["auction_weight"].values; cpc = df["clearing_cpc"].values; m = df["unit_net_margin"].values
    gap = df["price_gap_pct"].values; rem = df["remaining_units"].values
    distressed = ((df["days_to_expiration"].values <= cfg["bidder"]["distressed_days"]) &
                  (df["load_factor"].values < cfg["bidder"]["target_load_factor"]))
    out = {}
    est = {
        "expected": dict(click=df["true_pctr"].values, conv=df["true_pctr"].values * df["true_pcvr"].values,
                         cann=BASE_CANNIBAL + (1 - BASE_CANNIBAL) * df["true_sellout_prob"].values,
                         waste=np.where((gap > cfg["bidder"]["max_parity_loss_pct"]) | (rem <= 0), 1.0, df["true_sellout_prob"].values)),
        "realized": dict(click=df["clicked"].values.astype(float), conv=df["converted"].values.astype(float),
                         cann=df["would_convert_organically"].values.astype(float),
                         waste=((gap > cfg["bidder"]["max_parity_loss_pct"]) | (rem <= 0) | (df["organic_sellout"].values == 1)).astype(float)),
    }
    cap_pairs = df.groupby(["item_id", "expiry_date_idx"]).total_capacity.first().sum()
    dist_pairs = df[distressed].groupby(["item_id", "expiry_date_idx"]).remaining_units.mean().sum()
    for k, e in est.items():
        w = win.astype(float) * W
        cost = (w * e["click"] * cpc).sum()
        conv = (w * e["conv"]); inc = conv * (1 - e["cann"])
        total_margin = (conv * m).sum() - cost; inc_margin = (inc * m).sum() - cost
        out[k] = {
            "auctions_won_pct": float(100 * win.mean()), "spend": float(cost), "paid_conversions": float(conv.sum()),
            "incremental_conversions": float(inc.sum()), "total_net_margin": float(total_margin),
            "incremental_net_margin": float(inc_margin), "wasted_spend": float((w * e["click"] * cpc * e["waste"]).sum()),
            "distressed_clearance_rate": float(inc[distressed].sum() / max(dist_pairs, 1)),
            "revpam": float(inc_margin / max(cap_pairs * 1.0, 1)), "roas_on_spend": float((conv * m).sum() / max(cost, 1e-9)),
        }
    return out


def run_backtest(df: pd.DataFrame, bidder: CapacityBidder, cfg: dict, save=True):
    train = df[df.split == "train"]; test = df[df.split == "test"].reset_index(drop=True)
    item_cvr = train[train.clicked == 1].groupby("item_id").converted.mean()
    bidder.static_pcvr = float(train[train.clicked == 1].converted.mean())
    scored = bidder.score_batch(test)
    sb = static_bids(test, item_cvr, cfg)
    bids = {"Static_ROAS_Bidder": sb, "Heuristic_Rule_Bidder": heuristic_bids(test, sb, cfg),
            "GPU_Capacity_Aware_Bidder": scored["optimal_cpc"].values}
    res = {}
    for p in POLICIES:
        bid = bids[p]; win = (bid >= test["clearing_cpc"].values) & (bid > 0)
        res[p] = metrics_for(test, win, cfg)
        log.info("%-27s inc.margin(exp)=%12.0f wasted=%11.0f won=%.1f%%", p, res[p]["expected"]["incremental_net_margin"],
                 res[p]["expected"]["wasted_spend"], res[p]["expected"]["auctions_won_pct"])
    base = res["Static_ROAS_Bidder"]["expected"]; ours = res["GPU_Capacity_Aware_Bidder"]["expected"]
    res["uplift_vs_static"] = {
        "incremental_net_margin_delta": ours["incremental_net_margin"] - base["incremental_net_margin"],
        "incremental_net_margin_pct": (100 * (ours["incremental_net_margin"] - base["incremental_net_margin"]) / base["incremental_net_margin"]) if base["incremental_net_margin"] > 1e-6 else None,
        "wasted_spend_reduction_pct": 100 * (1 - ours["wasted_spend"] / max(base["wasted_spend"], 1e-9)),
        "spend_change_pct": 100 * (ours["spend"] / max(base["spend"], 1e-9) - 1)}
    res["action_mix"] = scored["action"].value_counts(normalize=True).round(4).to_dict()
    res["n_test_rows"] = int(len(test))
    if save:
        (OUT / "metrics").mkdir(parents=True, exist_ok=True)
        (OUT / "metrics" / "backtest.json").write_text(json.dumps(res, indent=2))
        test.assign(**{f"bid_{k}": v for k, v in bids.items()}).join(scored.drop(columns=["item_id"]), rsuffix="_s").to_parquet(OUT / "data" / "test_scored.parquet", index=False)
    return res
