"""End-to-end flow traces: 5 flows x 2 real test-set examples, with per-stage, per-example, per-flow and overall metrics.

Stages: 1 Ingest & features -> 2 Causal scoring (3 GPU models) -> 3 Calibration -> 4 Quadrant decision
        -> 5 Bid valuation & shading (real engine) -> 6 Auction outcome & incrementality vs the pCVR bidder
"""
import time
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..bidding import uplift_bidder as ub
from ..data.ghost_ad_generator import FEATURES
from .uplift_metrics import CLEARING_SIGMA

FLOWS = [
    ("A", "Persuadable → BID", "PERSUADABLE",
     "A lapsed shopper whose conversion the ad genuinely causes: positive calibrated uplift, low organic baseline → value-based, shaded bid."),
    ("B", "Sure Thing → SUPPRESS", "SURE_THING",
     "A high-intent returning user who converts anyway: a pCVR bidder pays the most here; the uplift bidder suppresses and saves the spend."),
    ("C", "Sleeping Dog → HARD BLOCK", "SLEEPING_DOG",
     "A fatigued, over-exposed user whose conversion probability falls when shown the ad: hard block avoids spend AND negative incrementality."),
    ("D", "Lost Cause → NO_BID", "LOST_CAUSE",
     "A cold visitor with ~zero baseline and zero uplift: no bid; a pCVR bidder still pays the floor/CPM for nothing."),
    ("E", "Ghost-ad holdout (ε-greedy)", "PERSUADABLE",
     "A would-be BID on a Persuadable is randomly withheld (ε) to keep an unbiased control stream that feeds re-calibration; the forgone value is the price of measurement."),
]
SIGMA = CLEARING_SIGMA


def _winprob(bid, clr):
    return float(norm.cdf(np.log(max(bid, 1e-9) / clr) / SIGMA)) if bid > 0 else 0.0


def _pick(df, flow, correct, any_true):
    """Two deterministic examples per flow: different quantiles of the true effect / baseline among correct rows
    (falls back to any user of the true quadrant when the model classifies none correctly)."""
    d = df[correct if correct.sum() >= 2 else any_true].copy()
    key = {"A": "tau_true", "B": "p0_true", "C": "tau_true", "D": "market_clearing_cpm", "E": "tau_true"}[flow]
    d = d.sort_values(key).reset_index()
    qs = {"A": (.50, .85), "B": (.55, .90), "C": (.50, .15), "D": (.50, .90), "E": (.30, .70)}[flow]
    return [d.iloc[min(int(q * (len(d) - 1)), len(d) - 1)] for q in qs]


def build_flows(cfg, te, taus, tau_cal, pcvr, mu0, engine, comp, rep, reps_latency=200):
    b = cfg["bidding"]
    best = engine.serving_model
    V_all = te.predicted_margin_rate.values * b["order_value"]
    clr_all = te.market_clearing_cpm.values
    qa = ub.quadrant_aware_bids(mu0, tau_cal[best], V_all, clr_all, 1.0, b)
    std_bid = ub.standard_pcvr_bids(pcvr, V_all, clr_all, 1.0, b)
    pred_q = ub.QUAD_CODES[qa["quadrant"]]
    true_q = te.quadrant.values
    div = b["exposure_divisor"]

    def per_1k(bid_arr, idx=None):
        """Expected $ spend / incremental conversions / margin per 1000 impressions for a bid array."""
        sl = slice(None) if idx is None else idx
        bid = np.atleast_1d(bid_arr)
        z = np.where(bid > 0, np.log(np.maximum(bid, 1e-9) / clr_all[sl]) / SIGMA, -50.0)
        win = norm.cdf(z)
        spend = win * bid
        inc = win * te.tau_true.values[sl] / div * 1000
        return win, spend, inc, inc * V_all[sl]

    # latency benchmark of the real engine
    rows = te[FEATURES].head(reps_latency).to_dict("records")
    engine.score(rows[0], allow_holdout=False)
    lat = []
    for r in rows:
        t0 = time.perf_counter(); engine.score(r, allow_holdout=False); lat.append((time.perf_counter() - t0) * 1000)
    latency = {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)), "max_ms": float(np.max(lat)),
               "n": len(lat), "contract_ms": 10.0}

    flows_out, n_checks, n_pass = [], 0, 0
    for fid, title, tq, desc in FLOWS:
        correct = (true_q == tq) & (pred_q == tq)
        examples = []
        for ex_i, row in enumerate(_pick(te, fid, correct, true_q == tq), 1):
            i = int(row["index"])
            r = te.iloc[i]
            label = f"{fid}{ex_i}"
            feats = {f: r[f] for f in FEATURES}
            # engine (real serving path); flow E forces the ε-greedy holdout
            old_eps = engine.b["ghost_epsilon"]
            engine.b["ghost_epsilon"] = 1.0 if fid == "E" else old_eps
            try:
                res = engine.score({k: (v.item() if hasattr(v, "item") else v) for k, v in feats.items()}, allow_holdout=(fid == "E"))
            finally:
                engine.b["ghost_epsilon"] = old_eps
            bid_u = float(qa["shaded_cpm"][i]); rec = float(qa["recommended_cpm"][i])
            win_u, sp_u, inc_u, mg_u = (float(x[0]) for x in per_1k(np.array([bid_u]), slice(i, i + 1)))
            if fid == "E":  # the held-out impression is not bought: forgone vs the BID it would have been
                bid_eff = 0.0; fw, fs, fi, fm = win_u, sp_u, inc_u, mg_u
                win_u = sp_u = inc_u = mg_u = 0.0
            else:
                bid_eff = bid_u; fw = fs = fi = fm = 0.0
            bs = float(std_bid[i])
            win_s, sp_s, inc_s, mg_s = (float(x[0]) for x in per_1k(np.array([bs]), slice(i, i + 1)))

            stages, checks = [], []

            def stage(sid, name, metrics, chk, note):
                nonlocal n_checks, n_pass
                n_checks += len(chk); n_pass += sum(1 for _, ok in chk if ok)
                stages.append({"id": sid, "title": name, "metrics": metrics, "checks": [{"name": n, "ok": bool(ok)} for n, ok in chk], "note": note})

            stage(1, "Ingest & features",
                  {"treatment (T)": int(r.treatment), "converted (Y)": int(r.converted),
                   "days_since_last_visit": round(float(r.days_since_last_visit), 1), "cart_abandonment_value": round(float(r.cart_abandonment_value), 1),
                   "prior_orders_90d": int(r.prior_orders_90d), "ad_impressions_7d": int(r.ad_impressions_7d),
                   "hours_since_last_ad": round(float(r.hours_since_last_ad), 1), "market_clearing_cpm": round(float(r.market_clearing_cpm), 2),
                   "predicted_margin_rate": round(float(r.predicted_margin_rate), 3)},
                  [("all 15 model features present & finite", bool(np.isfinite([float(r[f]) for f in FEATURES]).all())),
                   ("fatigue flag consistent (ad_impressions_7d>6 only for Sleeping Dogs)", (int(r.ad_impressions_7d) > 6) == (tq == "SLEEPING_DOG") or tq != "SLEEPING_DOG" and int(r.ad_impressions_7d) <= 6)],
                  f"Test-set row #{i}. Ground-truth quadrant ({tq}), p0={r.p0_true:.3f}, τ={r.tau_true:+.3f} are used for evaluation only, never as model inputs.")
            tr = {m: float(taus[m][i]) for m in taus}
            stage(2, "Causal scoring (GPU models)",
                  {"μ0 organic P(Y|T=0)": round(float(mu0[i]), 4), "pCVR P(Y|T=1)": round(float(pcvr[i]), 4),
                   **{f"τ̂ raw {m}": round(v, 4) for m, v in tr.items()}, "true τ (eval only)": round(float(r.tau_true), 4),
                   "|error| serving": round(abs(tr[best] - float(r.tau_true)), 4), "serving model": best},
                  [("organic μ0 within 0.25 of true p0", abs(float(mu0[i]) - float(r.p0_true)) < .25),
                   ("serving τ̂ sign matches truth (or |τ|<0.01)", abs(float(r.tau_true)) < .01 or np.sign(tr[best]) == np.sign(float(r.tau_true)))],
                  "X-Learner, DR-Learner and DragonNet all score the same user; the best validation-Qini model serves.")
            tc = float(tau_cal[best][i])
            stage(3, "Calibration (isotonic + CACE)",
                  {"τ̂ raw": round(tr[best], 4), "τ̂ calibrated": round(tc, 4), "true τ (eval only)": round(float(r.tau_true), 4),
                   "|error| raw": round(abs(tr[best] - float(r.tau_true)), 4), "|error| calibrated": round(abs(tc - float(r.tau_true)), 4),
                   "assumed win-rate (CACE)": engine.calibrator.win_rate},
                  [("|τ_cal − τ_true| < 0.08", abs(tc - float(r.tau_true)) < .08)],
                  "Isotonic regression maps raw CATE to the observed holdout uplift; the CACE divisor converts ITT to per-exposure effect.")
            pq = str(pred_q[i])
            rule = {"PERSUADABLE": "τ_cal ≥ τ_min and μ0 ≤ p0_sure", "SURE_THING": "μ0 > p0_sure and τ_cal < τ_sure",
                    "LOST_CAUSE": "μ0 ≤ p0_sure and 0 ≤ τ_cal < τ_min", "SLEEPING_DOG": "τ_cal < τ_block (negative lift)"}[pq]
            stage(4, "Quadrant decision",
                  {"predicted quadrant": pq, "true quadrant (eval only)": tq, "rule fired": rule, "μ0": round(float(mu0[i]), 3), "τ_cal": round(tc, 4),
                   "thresholds": f"p0_sure={b['p0_sure']}, τ_min={b['tau_min']}, τ_sure={b['tau_sure']}, τ_block={b['tau_block']}"},
                  [("predicted quadrant == true quadrant", pq == tq)], "Rule-based decision on calibrated τ and organic μ0.")
            stage(5, "Bid valuation & shading (real engine)",
                  {"V = margin × AOV ($)": round(float(V_all[i]), 2), "expected incremental value τ·V ($/user)": round(float(qa["eiv"][i]), 3),
                   "recommended CPM ($)": round(rec, 2), "shaded CPM ($)": round(bid_eff, 2),
                   **({"shaded CPM if not held out ($)": round(bid_u, 2)} if fid == "E" else {}), "pacing λ": res["pacing_lambda"],
                   "predicted clearing CPM ($)": round(float(r.market_clearing_cpm), 2), "win probability": round(win_u if fid != "E" else fw, 3),
                   "engine decision": res["decision"], "engine latency (ms)": round(res["latency_ms"], 2)},
                  [("engine decision agrees with vectorised policy", (res["decision"] == "GHOST_HOLDOUT") if fid == "E" else
                    res["decision"] == {"PERSUADABLE": "BID", "SURE_THING": "SUPPRESS_SURE_THING", "LOST_CAUSE": "NO_BID", "SLEEPING_DOG": "BLOCK_SLEEPING_DOG"}[pq]),
                   ("shaded ≤ recommended CPM", bid_u <= rec + 1e-9 or bid_u == 0),
                   ("bid within [min_cpm, max_cpm] or zero", bid_u == 0 or b["min_cpm"] <= bid_u <= b["max_cpm"]),
                   ("latency < 10 ms", res["latency_ms"] < 10)],
                  "First-price shading: min(value·(1−α), 1.15·clearing); suppressed/blocked/no-bid quadrants return 0.")
            ds, di = sp_s - sp_u, inc_u - inc_s
            waste = sp_s if tq == "SURE_THING" else 0.0
            harm = -inc_s if inc_s < 0 else 0.0
            stage(6, "Auction outcome & incrementality (per 1,000 such impressions)",
                  {"uplift bidder spend ($)": round(sp_u, 3), "uplift incremental conv.": round(inc_u, 4), "uplift incremental margin ($)": round(mg_u, 3),
                   "uplift iROAS": round(mg_u / sp_u, 2) if sp_u > 0 else None,
                   "pCVR bid CPM ($)": round(bs, 2), "pCVR spend ($)": round(sp_s, 3), "pCVR incremental conv.": round(inc_s, 4),
                   "pCVR iROAS": round(mg_s / sp_s, 2) if sp_s > 0 else None,
                   "spend saved vs pCVR ($)": round(ds, 3), "incremental conv. Δ vs pCVR": round(di, 4)},
                  [("uplift bidder is not worse on spend-efficiency (spend saved ≥ 0 or incrementality gained)", ds >= -1e-9 or di >= -1e-9),
                   ("no spend on a non-incremental impression" if tq != "PERSUADABLE" and fid != "E" else "spend only where τ>0", (sp_u == 0) if tq != "PERSUADABLE" and fid != "E" else float(r.tau_true) > 0)],
                  ("Held out for measurement: the BID's value is forgone (" + f"{fm:.2f} $ margin, {fi:.4f} inc. conv. per 1k) in exchange for an unbiased control stream." if fid == "E"
                   else "Expected values over the first-price auction with a noisy clearing price (σ=0.15)."))
            ov = {"verdict": {"A": "Spend where the ad causes the sale", "B": "Saved the Sure-Thing spend", "C": "Avoided spend and negative lift",
                              "D": "No bid on zero-effect traffic", "E": "Held out for unbiased measurement"}[fid],
                  "spend saved vs pCVR per 1k ($)": round(ds, 3), "incremental conv. Δ per 1k": round(di, 4),
                  "sure-thing waste avoided per 1k ($)": round(waste, 3), "negative-lift harm avoided per 1k (conv.)": round(harm, 4),
                  "forgone incremental margin per 1k ($)": round(fm, 3), "decision": res["decision"],
                  "checks passed": f"{sum(c['ok'] for s in stages for c in s['checks'])}/{sum(len(s['checks']) for s in stages)}"}
            examples.append({"label": label, "row_index": i, "stages": stages, "overall": ov})

        m = true_q == tq
        win_u, sp_u, inc_u, mg_u = per_1k(qa["shaded_cpm"][m], np.where(m)[0])
        win_s, sp_s, inc_s, mg_s = per_1k(std_bid[m], np.where(m)[0])
        dec = pd.Series(pd.Series(pred_q[m]).map({"PERSUADABLE": "BID", "SURE_THING": "SUPPRESS_SURE_THING", "LOST_CAUSE": "NO_BID", "SLEEPING_DOG": "BLOCK_SLEEPING_DOG"})).value_counts(normalize=True).round(4).to_dict()
        eps = b["ghost_epsilon"]
        fl = {"n_rows": int(m.sum()), "classified_correctly_pct": float(100 * (pred_q[m] == tq).mean()),
              "decision_share": dec,
              "uplift_spend_per_1k": float(sp_u.mean()), "pcvr_spend_per_1k": float(sp_s.mean()),
              "uplift_incremental_conv_per_1k": float(inc_u.mean()), "pcvr_incremental_conv_per_1k": float(inc_s.mean()),
              "uplift_iROAS": float(mg_u.sum() / sp_u.sum()) if sp_u.sum() > 0 else None,
              "pcvr_iROAS": float(mg_s.sum() / sp_s.sum()) if sp_s.sum() > 0 else None,
              "spend_saved_pct": float(100 * (1 - sp_u.sum() / sp_s.sum())) if sp_s.sum() > 0 else None}
        if fid == "E":
            bid_share = float((pred_q[m] == "PERSUADABLE").mean())
            fl.update({"epsilon": eps, "expected_holdout_share_of_persuadables_pct": 100 * eps,
                       "forgone_incremental_conv_per_1k_at_eps": float(eps * inc_u.mean()),
                       "persuadable_bid_share_pct": 100 * bid_share})
        flows_out.append({"id": fid, "title": title, "true_quadrant": tq, "description": desc, "examples": examples, "flow_metrics": fl})

    allm = {"serving_model": best, "n_test_rows": int(len(te)),
            "quadrant_accuracy_pct": 100 * rep["quadrant_accuracy"],
            "iROAS_lift_pct": rep["summary"]["iROAS_lift_pct"], "sure_thing_spend_saved_usd": rep["summary"]["sure_thing_spend_saved_usd"],
            "incremental_conversion_lift_pct": rep["summary"]["incremental_conversion_lift_pct"],
            "budget": rep["budget"], "policies": [{k: p[k] for k in ("policy", "total_spend", "incremental_conversions", "iROAS", "pct_budget_wasted_on_sure_things")} for p in rep["policies"]],
            "models": {k: {m: v[m] for m in ("qini_coefficient", "auuc", "uplift_at_10", "ece_raw", "ece_calibrated")} for k, v in comp["models"].items()},
            "latency": latency, "checks_passed": n_pass, "checks_total": n_checks,
            "examples": sum(len(f["examples"]) for f in flows_out)}
    return {"flows": flows_out, "overall": allm,
            "stage_names": ["Ingest & features", "Causal scoring", "Calibration", "Quadrant decision", "Bid valuation & shading", "Auction outcome & incrementality"]}


# ---------------------------------------------------------------------------------------------- model x flow comparison
def model_flow_comparison(cfg, te, taus, tau_cal, pcvr, mu0, comp, budget=10000.0):
    """Compare every model at every stage and in every flow (true-quadrant cohort). Also stage-level metrics of the serving model."""
    from .uplift_metrics import simulate_policies, ece
    b = cfg["bidding"]
    V = te.predicted_margin_rate.values * b["order_value"]
    clr = te.market_clearing_cpm.values
    true_q = te.quadrant.values
    div = b["exposure_divisor"]
    T, Y = te.treatment.values, te.converted.values
    dec_of = {"PERSUADABLE": "BID", "SURE_THING": "SUPPRESS_SURE_THING", "LOST_CAUSE": "NO_BID", "SLEEPING_DOG": "BLOCK_SLEEPING_DOG"}

    def per_1k(bid, mask):
        c = clr[mask]
        z = np.where(bid > 0, np.log(np.maximum(bid, 1e-9) / c) / SIGMA, -50.0)
        win = norm.cdf(z)
        return win * bid, win * te.tau_true.values[mask] / div * 1000, win * te.tau_true.values[mask] / div * 1000 * V[mask]

    std_bid = ub.standard_pcvr_bids(pcvr, V, clr, 1.0, b)
    out = {"models": {}, "flow_quadrants": ["PERSUADABLE", "SURE_THING", "SLEEPING_DOG", "LOST_CAUSE"], "budget": budget}
    for m in taus:
        qa = ub.quadrant_aware_bids(mu0, tau_cal[m], V, clr, 1.0, b)
        pq = ub.QUAD_CODES[qa["quadrant"]]
        pol = simulate_policies(te, pcvr, taus[m], tau_cal[m], mu0, budget, b)
        q = pol["policies"][2]
        stage = {
            "stage2_mae_raw": float(np.abs(taus[m] - te.tau_true.values).mean()),
            "stage2_corr_true_tau": comp["models"][m]["corr_with_true_tau"], "stage2_qini": comp["models"][m]["qini_coefficient"],
            "stage3_mae_cal": float(np.abs(tau_cal[m] - te.tau_true.values).mean()),
            "stage3_ece_raw": comp["models"][m]["ece_raw"], "stage3_ece_cal": comp["models"][m]["ece_calibrated"],
            "stage4_accuracy_pct": float(100 * (pq == true_q).mean()),
            "stage56_iROAS": q["iROAS"], "stage56_incremental_conversions": q["incremental_conversions"],
            "stage56_spend": q["total_spend"], "stage56_sure_thing_waste_pct": q["pct_budget_wasted_on_sure_things"],
            "stage56_iROAS_lift_pct": pol["summary"]["iROAS_lift_pct"], "stage56_sure_thing_spend_saved": pol["summary"]["sure_thing_spend_saved_usd"]}
        flows = {}
        for tq in out["flow_quadrants"]:
            mk = true_q == tq
            sp_u, inc_u, mg_u = per_1k(qa["shaded_cpm"][mk], mk)
            sp_s, inc_s, mg_s = per_1k(std_bid[mk], mk)
            flows[tq] = {"n": int(mk.sum()), "mae_cal": float(np.abs(tau_cal[m][mk] - te.tau_true.values[mk]).mean()),
                         "mean_tau_hat_cal": float(tau_cal[m][mk].mean()), "mean_tau_true": float(te.tau_true.values[mk].mean()),
                         "recall_pct": float(100 * (pq[mk] == tq).mean()),
                         "uplift_spend_per_1k": float(sp_u.mean()), "uplift_inc_conv_per_1k": float(inc_u.mean()),
                         "spend_saved_vs_pcvr_pct": float(100 * (1 - sp_u.sum() / sp_s.sum())),
                         "uplift_iROAS": float(mg_u.sum() / sp_u.sum()) if sp_u.sum() > 0 else None}
        out["models"][m] = {"stages": stage, "flows": flows}
    # standard pCVR reference (no causal model)
    ref = {}
    for tq in out["flow_quadrants"]:
        mk = true_q == tq
        sp_s, inc_s, mg_s = per_1k(std_bid[mk], mk)
        ref[tq] = {"spend_per_1k": float(sp_s.mean()), "inc_conv_per_1k": float(inc_s.mean()), "iROAS": float(mg_s.sum() / sp_s.sum()) if sp_s.sum() > 0 else None}
    out["pcvr_reference"] = ref
    return out


def stage_metrics(cfg, te, tau_cal_best, mu0, engine_latency, rep, mfc, best):
    """Cohort-wide metric per stage for the serving model."""
    from ..data.feature_visualizer import smd
    b = cfg["bidding"]
    V = te.predicted_margin_rate.values * b["order_value"]
    qa = ub.quadrant_aware_bids(mu0, tau_cal_best, V, te.market_clearing_cpm.values, 1.0, b)
    bid = qa["shaded_cpm"][qa["shaded_cpm"] > 0]
    s = mfc["models"][best]["stages"]
    pq = ub.QUAD_CODES[qa["quadrant"]]
    recall = {q: float(100 * (pq[te.quadrant.values == q] == q).mean()) for q in mfc["flow_quadrants"]}
    sm = smd(te, FEATURES)
    return {
        "1 Ingest & features": {"test rows": int(len(te)), "treated share": float(te.treatment.mean()), "max |SMD| (T vs ghost-ad C)": float(max(abs(v) for v in sm.values())),
                                "missing values": int(te[FEATURES].isna().sum().sum()), "observed ATE": float(te[te.treatment == 1].converted.mean() - te[te.treatment == 0].converted.mean())},
        "2 Causal scoring": {"corr(τ̂ raw, true τ)": s["stage2_corr_true_tau"], "MAE τ̂ raw": s["stage2_mae_raw"], "Qini coefficient": s["stage2_qini"]},
        "3 Calibration": {"ECE raw": s["stage3_ece_raw"], "ECE calibrated": s["stage3_ece_cal"], "MAE τ̂ calibrated": s["stage3_mae_cal"]},
        "4 Quadrant decision": {"accuracy %": s["stage4_accuracy_pct"], **{f"recall {k} %": v for k, v in recall.items()}},
        "5 Bid valuation & shading": {"latency p50 ms": engine_latency["p50_ms"], "latency p95 ms": engine_latency["p95_ms"], "share of requests bid on %": float(100 * (qa["shaded_cpm"] > 0).mean()),
                                      "median shaded CPM $": float(np.median(bid)) if len(bid) else 0.0, "max shaded CPM $": float(bid.max()) if len(bid) else 0.0},
        "6 Outcome & incrementality": {"iROAS lift vs pCVR %": rep["summary"]["iROAS_lift_pct"], "Sure-Thing spend saved $": rep["summary"]["sure_thing_spend_saved_usd"],
                                       "Sure-Thing waste % (uplift)": rep["policies"][2]["pct_budget_wasted_on_sure_things"], "Sure-Thing waste % (pCVR)": rep["policies"][0]["pct_budget_wasted_on_sure_things"],
                                       "iROAS uplift / pCVR": f"{rep['policies'][2]['iROAS']:.2f} / {rep['policies'][0]['iROAS']:.2f}"}}
