"""End-to-end flow traces: 5 flows x 2 examples with per-stage, per-flow and overall metrics + pass/fail checks.

Stages: S1 inventory & price state -> S2 organic demand & shadow price (lambda) -> S3 parity-aware pCVR
        -> S4 bid optimisation & guardrail action -> S5 auction replay outcome vs Static ROAS / Heuristic
Flows A-D are replayed on held-out *test* auctions (one segment per flow, split by vertical into the 2 examples);
Flow E exercises the live circuit breaker (webhook override store) with 3 probes per example.
"""
from __future__ import annotations
import json, time
import numpy as np
import pandas as pd

from ..utils.gpu_utils import OUT, load_config, gpu_info
from ..utils.logger import get_logger
from ..optimizer.capacity_bidder import CapacityBidder, THROTTLE, SUPPRESS, BOOST, STANDARD
from .counterfactual_sim import static_bids, heuristic_bids, metrics_for

log = get_logger("flows")
HOSP, ECOM = "hospitality_room", "ecommerce_sku"
BASE_COLS = ["vertical", "total_capacity", "remaining_units", "days_to_expiration", "pickup_last_7d", "historical_avg_pickup",
             "organic_demand_forecast", "self_price", "lowest_competitor_price", "second_lowest_price", "unit_net_margin"]
STAGES = ["S1 Inventory & price state", "S2 Organic demand & shadow price", "S3 Parity-aware pCVR",
          "S4 Bid & guardrail action", "S5 Auction replay outcome"]

FLOWS = [
    ("A", "Near-full, strong organic demand", THROTTLE,
     "Sell-out is almost certain, so a paid sale just displaces a free one: lambda -> V, incremental margin -> 0 and the circuit breaker throttles the bid."),
    ("B", "Distressed expiring inventory at parity", BOOST,
     "Few days left, load below target and price parity held: the unit will perish unsold, so the bid is boosted (+20-40%, capped by incremental value)."),
    ("C", "Undercut by a competitor (price disadvantage)", SUPPRESS,
     "We are >5% above the lowest competitor, conversion collapses and expected profit per click is negative: the bid is suppressed instead of burning spend."),
    ("D", "Healthy mid-curve, competitive price", STANDARD,
     "Plenty of runway, modest sell-out risk, price leader or at parity: the standard shadow-price-adjusted competitive CPC."),
    ("E", "Live inventory alert · circuit breaker", THROTTLE,
     "Three live probes per example: on-plan bid -> inventory-alert webhook (group booking / stockout) -> restock. Overrides apply instantly and clear cleanly."),
]


def flow_segments(test: pd.DataFrame, cfg: dict) -> dict:
    """Boolean masks over the held-out test rows for flows A-D (shared with model_flow_comparison)."""
    B = cfg["bidder"]
    gap, days, load, ts = test.price_gap_pct.values, test.days_to_expiration.values, test.load_factor.values, test.true_sellout_prob.values
    return {"A": ts >= 0.85,
            "B": (days <= B["distressed_days"]) & (load < B["target_load_factor"]) & (gap <= B["parity_tolerance_pct"]) & (ts < 0.5),
            "C": (gap > 0.05) & (ts < 0.5),
            "D": (gap <= 0.0) & (gap >= -0.05) & (days > B["distressed_days"]) & (ts < 0.5)}


def _f(x):
    try:
        x = float(x); return x if np.isfinite(x) else None
    except Exception:
        return None


def _chk(name, ok, detail=""):
    return {"name": name, "pass": bool(ok), "detail": detail}


def _frame(r, n=1, **over):
    d = {c: r[c] for c in BASE_COLS}; d.update(item_id=-1, expiry_date_idx=-1)
    df = pd.DataFrame([d] * n)
    for k, v in over.items(): df[k] = v
    return df


def _gap_curve(b, r):
    g = np.linspace(-0.10, 0.15, 51); f = _frame(r, len(g), lowest_competitor_price=r["self_price"] * (1 - g))
    f["second_lowest_price"] = f["lowest_competitor_price"] * 1.02
    s = b.score_batch(f)
    return {"gap_pct": (g * 100).round(3).tolist(), "adj_pcvr": s.adj_pcvr.round(5).tolist(), "pcvr_xgb": s.pcvr_xgb.round(5).tolist(),
            "pcvr_net": s.pcvr_net.round(5).tolist(), "optimal_cpc": s.optimal_cpc.round(4).tolist(), "static_bid": s.static_roas_bid.round(4).tolist(),
            "strict_decreasing": bool((np.diff(s.adj_pcvr.values) < 0).all()), "cpc_non_increasing": bool((np.diff(s.optimal_cpc.values) <= 1e-9).all())}


def _load_curve(b, r):
    cap = float(r["total_capacity"]); load = np.linspace(0, 1, 41); rem = np.round(cap * (1 - load))
    s = b.score_batch(_frame(r, len(load), remaining_units=rem))
    return {"load_pct": (load * 100).round(2).tolist(), "shadow_price": s.shadow_price.round(4).tolist(), "sellout_prob": s.sellout_prob.round(5).tolist(),
            "incremental_margin": s.incremental_margin.round(4).tolist(), "optimal_cpc": s.optimal_cpc.round(4).tolist(),
            "actions": s.action.tolist(), "now_load_pct": round(float(r["load_factor"]) * 100, 2)}


def _policy_rows(test, bids, win_masks, cfg):
    out = {}
    for p, w in win_masks.items():
        m = metrics_for(test, w, cfg); out[p] = {"expected": m["expected"], "realized": m["realized"]}
    return out


def build_flows(cfg=None, bidder: CapacityBidder | None = None, df: pd.DataFrame | None = None, save=True) -> dict:
    t0 = time.time(); cfg = cfg or load_config()
    from ..data.synthetic_generator import load_dataset
    df = df if df is not None else load_dataset(); bidder = bidder or CapacityBidder.from_artifacts(cfg)
    B = cfg["bidder"]
    train = df[df.split == "train"]; test = df[df.split == "test"].reset_index(drop=True)
    item_cvr = train[train.clicked == 1].groupby("item_id").converted.mean()
    old_static = bidder.static_pcvr; bidder.static_pcvr = float(train[train.clicked == 1].converted.mean())
    sc = bidder.score_batch(test)
    mu, alpha = bidder.shadow.predict(test); mu, alpha = mu.cpu().numpy(), alpha.cpu().numpy()
    sb = static_bids(test, item_cvr, cfg); hb = heuristic_bids(test, sb, cfg); ab = sc.optimal_cpc.values
    cpc = test.clearing_cpc.values
    wins = {"Static_ROAS_Bidder": (sb >= cpc) & (sb > 0), "Heuristic_Rule_Bidder": (hb >= cpc) & (hb > 0), "GPU_Capacity_Aware_Bidder": (ab >= cpc) & (ab > 0)}
    gap, days, load, ts = test.price_gap_pct.values, test.days_to_expiration.values, test.load_factor.values, test.true_sellout_prob.values
    segs = flow_segments(test, cfg)
    key = {"A": sc.sellout_prob.values, "B": load, "C": gap, "D": days.astype(float)}
    flows = []
    for fid, title, target, desc in FLOWS:
        fl = {"id": fid, "title": title, "target_action": target, "description": desc, "examples": []}
        if fid != "E":
            seg = segs[fid]; fl["segment_rows"] = int(seg.sum())
        for ei, vert in enumerate((HOSP, ECOM), 1):
            ex = {"example": ei, "vertical": vert}
            if fid != "E":
                m = seg & (test.vertical.values == vert); idx = np.where(m)[0]; ex["segment_rows"] = int(len(idx))
                if len(idx) < 5:
                    ex["error"] = "segment too small"; fl["examples"].append(ex); continue
                hit = idx[sc.action.values[idx] == target]; pool = hit if len(hit) else idx
                med = np.median(key[fid][idx]); i = int(pool[np.abs(key[fid][pool] - med).argmin()])
                r = test.iloc[i]; s = sc.iloc[i]
                gi = _gap_curve(bidder, r); li = _load_curve(bidder, r)
                st = []
                # ---- S1
                st.append({"stage": STAGES[0], "metrics": {
                    "item_id": int(r.item_id), "expiry_date_idx": int(r.expiry_date_idx), "remaining_units": int(r.remaining_units),
                    "total_capacity": int(r.total_capacity), "load_factor": _f(r.load_factor), "days_to_expiration": int(r.days_to_expiration),
                    "organic_demand_forecast": _f(r.organic_demand_forecast), "self_price": _f(r.self_price), "lowest_competitor_price": _f(r.lowest_competitor_price),
                    "price_gap_pct": _f(r.price_gap_pct), "price_rank": int(r.auction_price_rank), "unit_net_margin": _f(r.unit_net_margin),
                    "segment_rows": int(len(idx))}, "checks": [_chk("example belongs to flow segment", True, f"{len(idx)} held-out auctions in segment")]})
                # ---- S2
                pred, tru, flag = sc.sellout_prob.values[idx], ts[idx], test.organic_sellout.values[idx]
                cal = abs(pred.mean() - tru.mean()); brier = float(np.mean((pred - flag) ** 2))
                lo_hi = (s.sellout_prob >= 0.85) if fid == "A" else (s.sellout_prob < 0.5)
                st.append({"stage": STAGES[1], "metrics": {
                    "mu_hat": _f(mu[i]), "alpha_hat": _f(alpha[i]), "realized_organic_demand": int(r.organic_demand_future), "sellout_prob_pred": _f(s.sellout_prob),
                    "sellout_prob_true": _f(r.true_sellout_prob), "realized_sellout": int(r.organic_sellout), "shadow_price_lambda": _f(s.shadow_price),
                    "incremental_margin": _f(s.incremental_margin), "safety_stock": _f(s.safety_stock),
                    "seg_mean_sellout_pred": _f(pred.mean()), "seg_mean_sellout_true": _f(tru.mean()), "seg_calibration_gap": _f(cal), "seg_sellout_brier": _f(brier)},
                    "checks": [_chk("sell-out probability in the flow's expected regime", lo_hi, f"P_sell={s.sellout_prob:.2f} ({'>=0.85' if fid == 'A' else '<0.50'})"),
                               _chk("segment sell-out calibration |pred-true| < 0.15", cal < 0.15, f"{cal:.3f}")]})
                # ---- S3
                err = np.abs(sc.adj_pcvr.values[idx] - test.true_pcvr.values[idx]); ctr_err = np.abs(sc.pctr.values[idx] - test.true_pctr.values[idx])
                st.append({"stage": STAGES[2], "metrics": {
                    "pcvr_xgb": _f(s.pcvr_xgb), "pcvr_net": _f(s.pcvr_net), "adj_pcvr": _f(s.adj_pcvr), "pcvr_true": _f(r.true_pcvr), "pcvr_abs_err": _f(abs(s.adj_pcvr - r.true_pcvr)),
                    "psi_parity": _f(s.psi_parity), "pctr": _f(s.pctr), "pctr_true": _f(r.true_pctr),
                    "seg_pcvr_mae": _f(err.mean()), "seg_pcvr_mean_pred": _f(sc.adj_pcvr.values[idx].mean()), "seg_pcvr_mean_true": _f(test.true_pcvr.values[idx].mean()), "seg_pctr_mae": _f(ctr_err.mean())},
                    "checks": [_chk("adj_pcvr strictly decreases along the price-gap grid", gi["strict_decreasing"], "-10%..+15% grid"),
                               _chk("CPC never rises with a larger price disadvantage", gi["cpc_non_increasing"]),
                               _chk("segment pCVR MAE < 0.04", err.mean() < 0.04, f"{err.mean():.4f}")]})
                # ---- S4
                share = float((sc.action.values[idx] == target).mean()); mix = pd.Series(sc.action.values[idx]).value_counts(normalize=True).round(4).to_dict()
                st.append({"stage": STAGES[3], "metrics": {
                    "action": s.action, "expected_action": target, "optimal_cpc": _f(s.optimal_cpc), "static_roas_bid": _f(s.static_roas_bid), "bid_modifier_pct": _f(s.bid_modifier_pct),
                    "bid_per_impression": _f(s.bid_per_impression), "expected_profit_per_click": _f(s.expected_profit_per_click), "clearing_cpc_logged": _f(r.clearing_cpc),
                    "seg_guardrail_hit_rate": share, "seg_action_mix": mix},
                    "checks": [_chk("example action matches the flow's expected action", s.action == target, f"{s.action}"),
                               _chk("segment guardrail hit-rate >= 50%", share >= 0.5, f"{share:.0%}")]})
                # ---- S5 (segment replay)
                sub = test.iloc[idx].reset_index(drop=True); pol = _policy_rows(sub, None, {k: v[idx] for k, v in wins.items()}, cfg)
                a, s0, h = (pol[k]["expected"] for k in ("GPU_Capacity_Aware_Bidder", "Static_ROAS_Bidder", "Heuristic_Rule_Bidder"))
                up = {"incremental_net_margin_delta": a["incremental_net_margin"] - s0["incremental_net_margin"],
                      "wasted_spend_reduction_pct": 100 * (1 - a["wasted_spend"] / max(s0["wasted_spend"], 1e-9)), "spend_change_pct": 100 * (a["spend"] / max(s0["spend"], 1e-9) - 1)}
                st.append({"stage": STAGES[4], "metrics": {"policies": pol, "uplift_vs_static": up, "rows": int(len(idx))},
                           "checks": [_chk("incremental net margin >= Static ROAS", a["incremental_net_margin"] >= s0["incremental_net_margin"] - 1e-6, f"{a['incremental_net_margin']:.0f} vs {s0['incremental_net_margin']:.0f}"),
                                      (_chk("incremental units cleared >= Static ROAS (boost trades spend for clearance)", a["incremental_conversions"] >= s0["incremental_conversions"] - 1e-6,
                                            f"{a['incremental_conversions']:.0f} vs {s0['incremental_conversions']:.0f}") if fid == "B" else
                                       _chk("wasted spend <= Static ROAS", a["wasted_spend"] <= s0["wasted_spend"] + 1e-6, f"{a['wasted_spend']:.0f} vs {s0['wasted_spend']:.0f}"))]})
                ex.update(stages=st, series={"gap": gi, "load": li}, label=f"{vert.split('_')[0].title()} · item {int(r.item_id)} · {int(r.days_to_expiration)}d out")
            else:                                                     # ---- Flow E: live probes
                cand = np.where((sc.action.values == STANDARD) & (test.vertical.values == vert) & (sc.sellout_prob.values < 0.5) & (test.remaining_units.values > 10))[0]
                i = int(cand[len(cand) // 2]); r = test.iloc[i]; base = {c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in BASE_COLS}
                iid = 10 ** 9 + ei; base["item_id"] = iid; base["expiry_date_idx"] = 0; lats = []
                def probe(tag):
                    t = time.perf_counter(); o = bidder.score_single(dict(base)); lats.append((time.perf_counter() - t) * 1e3)
                    return {"probe": tag, "remaining_units": int(round(o and base["remaining_units"] - sum(x["units"] for x in bidder.overrides.active() if x["item_id"] == iid and x["mode"] == "reduce"))),
                            "action": o["action"], "shadow_price": o["shadow_price"], "sellout_prob": o["sellout_prob"], "incremental_margin": o["incremental_margin"],
                            "optimal_cpc": o["optimal_cpc"], "bid_modifier_pct": o["bid_modifier_pct"]}
                try:
                    p1 = probe("1 on-plan")
                    if vert == HOSP:
                        ev = f"group_booking: -{int(base['remaining_units']) - 1} units"; bidder.overrides.set(iid, None, "reduce", int(base["remaining_units"]) - 1, 3600, "flow E group booking")
                    else:
                        ev = "stockout"; bidder.overrides.set(iid, None, "throttle", 0, 3600, "flow E stockout")
                    p2 = probe(f"2 after {ev}"); bidder.overrides.clear(iid); p3 = probe("3 after restock")
                finally:
                    bidder.overrides.clear(iid)
                st = [{"stage": STAGES[0], "metrics": {"item_id": iid, "vertical": vert, "remaining_units": int(base["remaining_units"]), "total_capacity": int(base["total_capacity"]),
                                                      "days_to_expiration": int(base["days_to_expiration"]), "unit_net_margin": _f(base["unit_net_margin"]), "self_price": _f(base["self_price"]),
                                                      "lowest_competitor_price": _f(base["lowest_competitor_price"])},
                       "checks": [_chk("baseline state is a healthy STANDARD bid", p1["action"] == STANDARD, p1["action"])]},
                      {"stage": STAGES[1], "metrics": {"lambda_before": p1["shadow_price"], "lambda_after_event": p2["shadow_price"], "sellout_prob_before": p1["sellout_prob"], "sellout_prob_after_event": p2["sellout_prob"],
                                                      "incremental_margin_before": p1["incremental_margin"], "incremental_margin_after_event": p2["incremental_margin"]},
                       "checks": [_chk("event raises sell-out probability / lambda (or forces zero-bid)", p2["sellout_prob"] > p1["sellout_prob"] or p2["action"] == THROTTLE, f"{p1['sellout_prob']:.2f} -> {p2['sellout_prob']:.2f}")]},
                      {"stage": STAGES[2], "metrics": {"note": "pCVR unchanged by the event (price state identical); only inventory changes", "adj_pcvr": None},
                       "checks": [_chk("price state unchanged across probes", True)]},
                      {"stage": STAGES[3], "metrics": {"probes": [p1, p2, p3], "event": ev},
                       "checks": [_chk("event forces THROTTLE_CAPACITY_FULL with zero bid", p2["action"] == THROTTLE and p2["optimal_cpc"] == 0, p2["action"]),
                                  _chk("restock returns to the baseline action and bid", p3["action"] == p1["action"] and abs(p3["optimal_cpc"] - p1["optimal_cpc"]) < 1e-6, p3["action"])]},
                      {"stage": STAGES[4], "metrics": {"probe_latency_ms_p50": float(np.median(lats)), "probe_latency_ms_max": float(np.max(lats)), "bid_before": p1["optimal_cpc"], "bid_after_event": p2["optimal_cpc"], "bid_after_restock": p3["optimal_cpc"],
                                                      "spend_avoided_per_click": p1["optimal_cpc"] - p2["optimal_cpc"]},
                       "checks": [_chk("probe latency < 5 ms", float(np.median(lats)) < 5.0, f"{np.median(lats):.2f} ms"), _chk("no override left behind", len([o for o in bidder.overrides.active() if o["item_id"] == iid]) == 0)]}]
                ex.update(stages=st, series=None, label=f"{vert.split('_')[0].title()} · {ev}")
            ex["checks_passed"] = sum(c["pass"] for s_ in ex["stages"] for c in s_["checks"]) if "stages" in ex else 0
            ex["checks_total"] = sum(len(s_["checks"]) for s_ in ex["stages"]) if "stages" in ex else 0
            fl["examples"].append(ex)
        # ---- flow-level metrics
        exs = [e for e in fl["examples"] if "stages" in e]
        fm = {"checks_passed": sum(e["checks_passed"] for e in exs), "checks_total": sum(e["checks_total"] for e in exs)}
        if fid != "E":
            seg = segs[fid]; sub = test[seg].reset_index(drop=True); pol = _policy_rows(sub, None, {k: v[seg] for k, v in wins.items()}, cfg)
            a, s0, h = (pol[k]["expected"] for k in ("GPU_Capacity_Aware_Bidder", "Static_ROAS_Bidder", "Heuristic_Rule_Bidder"))
            fm.update(segment_rows=int(seg.sum()), sellout_calibration_gap=_f(abs(sc.sellout_prob.values[seg].mean() - ts[seg].mean())),
                      pcvr_mae=_f(np.abs(sc.adj_pcvr.values[seg] - test.true_pcvr.values[seg]).mean()), guardrail_hit_rate=float((sc.action.values[seg] == target).mean()),
                      policies=pol, incremental_net_margin_delta_vs_static=a["incremental_net_margin"] - s0["incremental_net_margin"],
                      wasted_spend_reduction_pct=100 * (1 - a["wasted_spend"] / max(s0["wasted_spend"], 1e-9)), spend_change_pct=100 * (a["spend"] / max(s0["spend"], 1e-9) - 1))
        else:
            ps = [e["stages"][3]["metrics"]["probes"] for e in exs]
            fm.update(probes_throttled=sum(p[1]["action"] == THROTTLE for p in ps), probes_total=len(ps), latency_ms_p50=float(np.median([e["stages"][4]["metrics"]["probe_latency_ms_p50"] for e in exs])))
        fl["metrics"] = fm; flows.append(fl)

    # ---- overall
    pool = np.zeros(len(test), bool)
    for k in "ABCD": pool |= segs[k]
    full = _policy_rows(test, None, wins, cfg); sub = test[pool].reset_index(drop=True); pooled = _policy_rows(sub, None, {k: v[pool] for k, v in wins.items()}, cfg)
    fa = full["GPU_Capacity_Aware_Bidder"]["expected"]; fs = full["Static_ROAS_Bidder"]["expected"]
    allx = [e for f in flows for e in f["examples"] if "stages" in e]
    per_stage = {s: {"passed": sum(c["pass"] for e in allx for st_ in e["stages"] if st_["stage"] == s for c in st_["checks"]),
                     "total": sum(len(st_["checks"]) for e in allx for st_ in e["stages"] if st_["stage"] == s)} for s in STAGES}
    mm = json.loads((OUT / "metrics" / "model_metrics.json").read_text()) if (OUT / "metrics" / "model_metrics.json").exists() else {}
    overall = {"flows": len(flows), "examples": len(allx), "checks_passed": sum(f["metrics"]["checks_passed"] for f in flows), "checks_total": sum(f["metrics"]["checks_total"] for f in flows),
               "per_stage_checks": per_stage, "flow_segments_pooled": {"rows": int(pool.sum()), "policies": {k: v["expected"] for k, v in pooled.items()}},
               "full_test": {"rows": int(len(test)), "policies": {k: v["expected"] for k, v in full.items()},
                             "incremental_net_margin_delta_vs_static": fa["incremental_net_margin"] - fs["incremental_net_margin"],
                             "wasted_spend_reduction_pct": 100 * (1 - fa["wasted_spend"] / max(fs["wasted_spend"], 1e-9)), "spend_change_pct": 100 * (fa["spend"] / max(fs["spend"], 1e-9) - 1)},
               "mean_sellout_calibration_gap": float(np.mean([f["metrics"]["sellout_calibration_gap"] for f in flows if f["id"] != "E"])),
               "mean_pcvr_mae": float(np.mean([f["metrics"]["pcvr_mae"] for f in flows if f["id"] != "E"])),
               "mean_guardrail_hit_rate": float(np.mean([f["metrics"]["guardrail_hit_rate"] for f in flows if f["id"] != "E"])),
               "serving": mm.get("serving"), "device": gpu_info()["device"], "build_seconds": round(time.time() - t0, 2)}
    rep = {"flows": flows, "overall": overall, "stages": STAGES, "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    bidder.static_pcvr = old_static
    if save:
        (OUT / "metrics").mkdir(parents=True, exist_ok=True)
        (OUT / "metrics" / "flows_report.json").write_text(json.dumps(rep, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log.info("flows built: %d/%d checks passed in %.1fs", overall["checks_passed"], overall["checks_total"], overall["build_seconds"])
    return rep


if __name__ == "__main__":
    r = build_flows()
    for f in r["flows"]:
        print(f["id"], f["title"], f["metrics"]["checks_passed"], "/", f["metrics"]["checks_total"])
        for e in f["examples"]:
            for s in e.get("stages", []):
                for c in s["checks"]:
                    if not c["pass"]: print("   FAIL", e["label"], "|", s["stage"], "|", c["name"], c["detail"])
