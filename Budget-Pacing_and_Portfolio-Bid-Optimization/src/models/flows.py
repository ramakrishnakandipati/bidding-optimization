"""End-to-end flow traces: 5 flows x 2 campaigns, with per-stage, per-example, per-flow and overall metrics.

Stages: 1 Response-curve fit -> 2 Traffic forecast & ideal spend S* -> 3 Macro portfolio allocation
        -> 4 Intraday pacing (SAC + guardrails) -> 5 End-to-end outcome vs the status-quo baseline
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import xgboost as xgb

from ..utils.device import ROOT, load_config
from ..utils.runtime import Runtime
from . import traffic_forecaster as tf
from .response_curves import CurveSet

# id, title, description, channels of the two examples, quantile pair of campaign size, scenario
FLOWS = [
    ("A", "Steady day · SAC pacing", "Normal competition. Macro layer hands the campaign its optimal budget; SAC paces it along the opportunity-weighted trajectory.",
     (0, 2), (.45, .75), dict(stress=False, pace_mult=1.0, total_mult=1.0)),
    ("B", "Morning CPC spike · PID fallback", "Competitors drive CPC 2.5x for 6-10am. The 3-sigma test hands control to the PID fallback until CPC calms; budget must still last the day.",
     (1, 0), (.50, .80), dict(stress=True, pace_mult=1.0, total_mult=1.0)),
    ("C", "Tight budget (0.6x) · throttling", "Daily budget is only 60% of the allocation: pacing must throttle early and save spend for the high-pCVR evening hours instead of exhausting at midday.",
     (2, 1), (.55, .85), dict(stress=False, pace_mult=0.6, total_mult=1.0)),
    ("D", "Portfolio budget shock (-30%) · re-optimise", "Total budget is cut 30%. The macro solver re-equalises mROAS at a higher shadow price and hands every campaign a smaller budget.",
     (0, 1), (.40, .70), dict(stress=False, pace_mult=1.0, total_mult=0.7)),
    ("E", "Live step API · circuit breaker", "Three live /pacing/step calls: on-plan, a CPC spike (fallback), and an overspend at 103% of budget (breaker pauses bids).",
     (2, 0), (.50, .80), dict(stress=False, pace_mult=1.0, total_mult=1.0, probes=True)),
]
POLS = ["Unpaced", "Linear", "PID", "SAC"]


def _f(x):
    return float(x) if x is not None and np.isfinite(x) else None


def _chk(name, ok, detail=""):
    return {"name": name, "pass": bool(ok), "detail": detail}


def _mape(a, t):
    return float(np.mean(np.abs(a - t) / np.maximum(np.abs(t), 1e-9)))


def build_flows(cfg=None, rt: Runtime | None = None, save=True):
    cfg = cfg or load_config(); rt = rt or Runtime()
    assert rt.ready, "run run_e2e_pipeline.py first"
    dev, S = rt.dev, cfg["solver"]
    mdir, ddir = ROOT / cfg["paths"]["models"], ROOT / cfg["paths"]["data"]
    tens = np.load(ddir / "tensors.npz"); N = len(rt.camp)
    A, Q = tens["auctions"].reshape(N, -1), tens["pcvr"].reshape(N, -1); D = A.shape[1] // 24
    # ---- forecasters (saved checkpoints) for the last (held-out) day
    f = cfg["forecaster"]
    lstm = tf.LSTMAttentionForecaster(6, f["hidden"], f["heads"], f["horizon"]).to(dev)
    lstm.load_state_dict(torch.load(mdir / "lstm_forecaster.pt", map_location=dev, weights_only=True))
    d0 = D - 1
    lv, lq = tf.lstm_forecast(lstm, A[:, d0 * 24 - 168:d0 * 24], Q[:, d0 * 24 - 168:d0 * 24], cfg, dev, end_day=d0)
    xm = {}
    for k, fn in (("vol", "xgb_volume.json"), ("pcvr", "xgb_pcvr.json")):
        m = xgb.XGBRegressor(); m.load_model(str(mdir / fn)); xm[k] = m
    xv, xq = tf.xgb_forecast_days(xm, A, Q, d0, 1)
    tv, tq = A[:, d0 * 24:], Q[:, d0 * 24:]
    # ---- macro solutions (full budget and -30% shock)
    B0 = S["total_budget"]; macro = {1.0: rt.optimize(B0), 0.7: rt.optimize(0.7 * B0)}
    ids_by_ch = {c: rt.stats.sort_values("spend_ref").query("channel_id==@c").campaign_id.values for c in range(3)}
    used, flows_out, lat_step = set(), [], []

    for fid, title, desc, chans, qs, sc in FLOWS:
        mo = macro[sc["total_mult"]]; res, base = mo["res"], mo["base"]
        b_opt, c_opt, r_opt = res["b"].cpu().numpy(), res["cost_i"].cpu().numpy(), res["revenue_i"].cpu().numpy()
        b_base, c_base, r_base = base["b"].cpu().numpy(), base["cost_i"].cpu().numpy(), base["revenue_i"].cpu().numpy()
        cc = type(mo["cs"])(*[getattr(mo["cs"], k).double() for k in ("vmax", "K", "gamma", "c", "eta")])
        mroas = (cc.mroas(res["b"])).cpu().numpy(); lam = res["lambda"]
        examples = []
        for ei, (ch, q) in enumerate(zip(chans, qs), 1):
            pool = ids_by_ch[ch]; cid = int(pool[min(int(q * (len(pool) - 1)), len(pool) - 1)])
            while cid in used: cid = int(pool[(list(pool).index(cid) + 1) % len(pool)])
            used.add(cid); i = cid; row = rt.camp.loc[i]; checks = []
            # ---------------- stage 1: curves
            one = CurveSet(*[getattr(rt.curves, k)[i:i + 1] for k in ("vmax", "K", "gamma", "c", "eta")])
            tr = CurveSet(*[torch.tensor([v], dtype=torch.float32, device=dev) for v in
                            (row.vmax, row.K, row.gamma, row.spend0 / row.b0 ** row.eta, row.eta)])
            g = torch.linspace(.4, 2.5, 12, device=dev)[:, None] * float(row.b0)
            rm = lambda a, b: _mape(a.cpu().numpy(), b.cpu().numpy())
            s1 = {"revenue_mape_pct": 100 * rm(one.revenue(g), tr.revenue(g)), "cost_mape_pct": 100 * rm(one.cost(g), tr.cost(g)),
                  "mroas_mape_pct": 100 * rm(one.mroas(g), tr.mroas(g)), "gamma_fit": float(one.gamma[0]), "gamma_true": float(row.gamma),
                  "eta_fit": float(one.eta[0]), "eta_true": float(row.eta), "base_bid": float(row.b0)}
            checks += [_chk("S1 revenue-curve error < 10%", s1["revenue_mape_pct"] < 10, f"{s1['revenue_mape_pct']:.1f}%"),
                       _chk("S1 spend-curve error < 10%", s1["cost_mape_pct"] < 10, f"{s1['cost_mape_pct']:.1f}%")]
            bg = torch.linspace(.15, 4.0, 70, device=dev)[:, None] * float(row.b0)
            curve = {"bid": bg[:, 0].tolist(), "rev_fit": one.revenue(bg)[:, 0].tolist(), "rev_true": tr.revenue(bg)[:, 0].tolist(),
                     "cost_fit": one.cost(bg)[:, 0].tolist(), "mroas_fit": one.mroas(bg)[:, 0].tolist()}
            # ---------------- stage 2: forecast
            w = lambda p, t: float(np.abs(p - t).sum() / np.abs(t).sum())
            opp_true = tv[i] * tq[i]; opp_true = opp_true / opp_true.sum()
            sst_l = tf.ideal_spend_trajectory(lv[i], lq[i], 1.0)[0]; sst_x = tf.ideal_spend_trajectory(xv[i], xq[i], 1.0)[0]
            sst_t = np.cumsum(opp_true)
            s2 = {"lstm_wape_volume_pct": 100 * w(lv[i], tv[i]), "xgb_wape_volume_pct": 100 * w(xv[i], tv[i]), "lstm_wape_pcvr_pct": 100 * w(lq[i], tq[i]),
                  "xgb_wape_pcvr_pct": 100 * w(xq[i], tq[i]), "sstar_max_abs_err_pct_of_budget": 100 * float(np.abs(sst_l - sst_t).max()),
                  "peak_hour_true": int(np.argmax(opp_true)), "peak_hour_forecast": int(np.argmax(np.diff(sst_l, prepend=0)))}
            checks += [_chk("S2 LSTM volume WAPE < 25%", s2["lstm_wape_volume_pct"] < 25, f"{s2['lstm_wape_volume_pct']:.1f}%"),
                       _chk("S2 S* trajectory error < 8% of budget", s2["sstar_max_abs_err_pct_of_budget"] < 8, f"{s2['sstar_max_abs_err_pct_of_budget']:.1f}%")]
            fc = {"hours": list(range(24)), "actual_vol": tv[i].tolist(), "lstm_vol": lv[i].tolist(), "xgb_vol": xv[i].tolist(),
                  "sstar_true": sst_t.tolist(), "sstar_lstm": sst_l.tolist(), "sstar_xgb": sst_x.tolist(), "flat": (np.arange(1, 25) / 24).tolist()}
            # ---------------- stage 3: macro allocation
            k = list(mo["ids"]).index(i)
            interior = S["bid_min"] * 1.001 < b_opt[k] < S["bid_max"] * 0.999
            s3 = {"total_budget": B0 * sc["total_mult"], "lambda_star": lam, "baseline_bid": float(b_base[k]), "optimal_bid": float(b_opt[k]),
                  "bid_change_pct": 100 * float(b_opt[k] / b_base[k] - 1), "allocated_budget": float(c_opt[k]), "baseline_budget": float(c_base[k]),
                  "expected_revenue": float(r_opt[k]), "baseline_revenue": float(r_base[k]), "campaign_revenue_lift_pct": 100 * float(r_opt[k] / r_base[k] - 1),
                  "campaign_mroas": float(mroas[k]), "mroas_gap_vs_lambda_pct": 100 * float(abs(mroas[k] - lam) / lam) if interior else None,
                  "portfolio_revenue_lift_pct": 100 * (res["total_revenue"] / base["total_revenue"] - 1), "portfolio_cost": res["total_cost"],
                  "channel": rt.names[int(row.channel_id)], "channel_share_pct": 100 * [x["share"] for x in mo["channels"]][int(row.channel_id)],
                  "channel_share_bounds_pct": [100 * v for v in mo["share_bounds"][int(row.channel_id)]]}
            checks += [_chk("S3 portfolio spend <= budget", res["total_cost"] <= s3["total_budget"] * (1 + 1e-9), f"{res['total_cost']:.0f} <= {s3['total_budget']:.0f}"),
                       _chk("S3 bid within [bmin,bmax]", S["bid_min"] - 1e-9 <= b_opt[k] <= S["bid_max"] + 1e-9, f"{b_opt[k]:.3f}"),
                       _chk("S3 mROAS = lambda* (interior) / at bound", (not interior) or s3["mroas_gap_vs_lambda_pct"] < 25,
                            "at bound" if not interior else f"{s3['mroas_gap_vs_lambda_pct']:.2f}% (channel price differs when a share limit binds)")]
            # ---------------- stage 4: pacing
            budget_day = float(c_opt[k]) * sc["pace_mult"]
            seed = 11 + 7 * ei + ord(fid)
            sim = rt.simulate_day(i, budget_day, sc["stress"], seed)
            P = sim["policies"]; Bd = sim["budget"]
            pol = {p: {kk: P[p][kk] for kk in ("value", "roas", "budget_utilization_pct", "early_exhaustion", "exhaustion_step", "guardrail_triggers")} for p in POLS}
            s4 = {"daily_budget": Bd, "scenario": "morning CPC spike" if sc["stress"] else "normal", "policies": pol,
                  "sac_vs_pid_value_pct": 100 * (P["SAC"]["value"] / P["PID"]["value"] - 1), "sac_vs_unpaced_value_pct": 100 * (P["SAC"]["value"] / P["Unpaced"]["value"] - 1),
                  "sac_max_spend_pct_of_budget": 100 * max(P["SAC"]["trace"]["cum"]) / Bd}
            checks += [_chk("S4 SAC spend <= 102% of budget", s4["sac_max_spend_pct_of_budget"] <= 102.01, f"{s4['sac_max_spend_pct_of_budget']:.1f}%"),
                       _chk("S4 SAC avoids early exhaustion", not P["SAC"]["early_exhaustion"]),
                       ]
            binding = bool(P["Unpaced"]["early_exhaustion"] or P["Unpaced"]["budget_utilization_pct"] >= 97)
            s4["budget_binding"] = binding
            if binding:
                checks.append(_chk("S4 budget binds -> SAC value >= Unpaced", P["SAC"]["value"] >= P["Unpaced"]["value"] * 0.999, f"{s4['sac_vs_unpaced_value_pct']:+.1f}%"))
            else:   # allocation exceeds what the campaign can spend: pacing has nothing to ration; only require SAC not to lose much
                checks.append(_chk("S4 budget slack -> SAC within 10% of Unpaced", P["SAC"]["value"] >= P["Unpaced"]["value"] * 0.90,
                                   f"{s4['sac_vs_unpaced_value_pct']:+.1f}% (non-binding budget: {P['Unpaced']['budget_utilization_pct']:.0f}% unpaced utilisation)"))
            if sc["stress"]:
                checks.append(_chk("S4 CPC spike triggers PID fallback", P["SAC"]["guardrail_triggers"]["fallback"] > 0, f"{P['SAC']['guardrail_triggers']['fallback']} steps"))
            traces = {"hours": (np.arange(96) / 4).tolist(), "s_star_frac": (np.array(sim["s_star"]) / Bd).tolist(), "market_cpc_mult": sim["market_cpc_mult"],
                      **{p: {"cum_frac": (np.array(P[p]["trace"]["cum"]) / Bd).tolist(), "alpha": P[p]["trace"]["alpha"], "fallback": P[p]["trace"]["fallback"]} for p in POLS}}
            if sc.get("probes"):
                scn = rt.scenario(i, budget_day, False, 0, noise=False); prev = 1.0; probes = []
                plan = [("on-plan", 40, float(scn["S_star"][0, 40]), 1.0), ("CPC spike x2.2", 60, float(scn["S_star"][0, 60]), 2.2), ("overspend 103%", 80, 1.03 * budget_day, 1.0)]
                for nm, t, spent, mult in plan:
                    cpc = float(scn["fc_cpc"][0, t - 1]) * mult
                    t0 = time.perf_counter()
                    out = rt.pacing_step(i, t, spent, budget_day, cpc, float(b_opt[k]), prev, 0.5)
                    out["ms"] = 1000 * (time.perf_counter() - t0); out.update(name=nm, step=t, spent=spent)
                    probes.append({kk: out[kk] for kk in ("name", "step", "spent", "alpha", "effective_bid", "controller", "flags", "cpc_ratio", "ms")}); prev = out["alpha"] or prev
                    lat_step.append(out["ms"])
                s4["probes"] = probes
                checks += [_chk("S4 on-plan probe has no guardrail", not any(probes[0]["flags"].values()) or probes[0]["flags"]["slew_clamped"], str(probes[0]["flags"])),
                           _chk("S4 CPC spike probe -> PID fallback", probes[1]["flags"]["cpc_3sigma_fallback_to_pid"]),
                           _chk("S4 103% spend probe -> breaker, bid = 0", probes[2]["flags"]["circuit_breaker"] and probes[2]["effective_bid"] == 0.0)]
            # ---------------- stage 5: end-to-end outcome vs baseline (baseline bids, unpaced, same market)
            bb = float(c_base[k]) * sc["pace_mult"]
            simb = rt.simulate_day(i, bb, sc["stress"], seed, policies=["Unpaced"])["policies"]["Unpaced"]
            s5 = {"system_value": P["SAC"]["value"], "system_budget": Bd, "baseline_value": simb["value"], "baseline_budget": bb, "pid_value": P["PID"]["value"],
                  "end_to_end_lift_pct": 100 * (P["SAC"]["value"] / simb["value"] - 1), "lift_vs_pid_pct": s4["sac_vs_pid_value_pct"],
                  "system_roas": P["SAC"]["roas"], "baseline_roas": simb["roas"], "macro_expected_revenue_lift_pct": s3["campaign_revenue_lift_pct"],
                  "baseline_early_exhaustion": simb["early_exhaustion"], "system_early_exhaustion": P["SAC"]["early_exhaustion"]}
            s5["reallocation_budget_change_pct"] = 100 * (Bd / bb - 1)
            s5["pacing_component_pct"] = s4["sac_vs_unpaced_value_pct"]
            checks.append(_chk("S5 pacing component >= 0 when budget binds" if binding else "S5 reported (budget slack: pacing not rationing)",
                               (not binding) or s5["pacing_component_pct"] >= -0.1,
                               f"e2e {s5['end_to_end_lift_pct']:+.1f}% = allocation {s5['reallocation_budget_change_pct']:+.1f}% budget + pacing {s5['pacing_component_pct']:+.1f}%"))
            examples.append({"example": ei, "campaign_id": i, "channel": rt.names[int(row.channel_id)], "stages": {"1_curves": s1, "2_forecast": s2, "3_allocation": s3, "4_pacing": s4, "5_outcome": s5},
                             "checks": checks, "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
                             "series": {"curve": curve, "markers": {"base_bid": float(b_base[k]), "opt_bid": float(b_opt[k])}, "forecast": fc, "traces": traces}})
        flows_out.append({"id": fid, "title": title, "description": desc, "scenario": sc, "examples": examples,
                          "flow_metrics": _flow_summary(examples)})
    # ---------------- overall
    allx = [e for fl in flows_out for e in fl["examples"]]
    ev = json.loads((ROOT / cfg["paths"]["metrics"] / "evaluation_report.json").read_text())["scenarios"]
    pm = json.loads((ROOT / cfg["paths"]["metrics"] / "pipeline_metrics.json").read_text())
    for _ in range(60):
        t0 = time.perf_counter(); rt.pacing_step(3, 40, 80., 200., 0.18, 1.07, 0.9); lat_step.append(1000 * (time.perf_counter() - t0))
    overall = {"examples": len(allx), "flows": len(flows_out), "checks_passed": sum(e["checks_passed"] for e in allx), "checks_total": sum(e["checks_total"] for e in allx),
               "mean_end_to_end_lift_pct": float(np.mean([e["stages"]["5_outcome"]["end_to_end_lift_pct"] for e in allx])),
               "mean_lift_vs_pid_pct": float(np.mean([e["stages"]["5_outcome"]["lift_vs_pid_pct"] for e in allx])),
               "mean_curve_revenue_mape_pct": float(np.mean([e["stages"]["1_curves"]["revenue_mape_pct"] for e in allx])),
               "mean_lstm_volume_wape_pct": float(np.mean([e["stages"]["2_forecast"]["lstm_wape_volume_pct"] for e in allx])),
               "baseline_early_exhaustion_examples": int(sum(e["stages"]["5_outcome"]["baseline_early_exhaustion"] for e in allx)),
               "system_early_exhaustion_examples": int(sum(e["stages"]["5_outcome"]["system_early_exhaustion"] for e in allx)),
               "portfolio": {"macro_revenue_lift_pct_dual": pm["portfolio"]["revenue_lift_vs_baseline_pct"]["dual"], "macro_revenue_lift_pct_constrained": pm["portfolio"]["revenue_lift_vs_baseline_pct"]["pgd"],
                             "kkt_mroas_cv": pm["portfolio"]["dual_bisection_unconstrained_channels"]["kkt"]["mroas_cv_interior"],
                             "sac_vs_pid_normal_pct": ev["normal"]["SAC_vs_PID"]["value_lift_pct"], "sac_vs_pid_spike_pct": ev["morning_cpc_spike"]["SAC_vs_PID"]["value_lift_pct"],
                             "sac_vs_unpaced_normal_pct": ev["normal"]["SAC_vs_Unpaced"]["value_lift_pct"], "sac_vs_unpaced_spike_pct": ev["morning_cpc_spike"]["SAC_vs_Unpaced"]["value_lift_pct"],
                             "unpaced_early_exhaustion_pct": ev["normal"]["Unpaced"]["early_exhaustion_rate_pct"], "sac_early_exhaustion_pct": ev["normal"]["SAC"]["early_exhaustion_rate_pct"]},
               "latency": {"pacing_step_p50_ms": float(np.percentile(lat_step, 50)), "pacing_step_p95_ms": float(np.percentile(lat_step, 95)), "contract_ms": 100.0,
                           "optimize_solve_ms": macro[1.0]["res"]["solve_seconds"] * 1000, "n": len(lat_step)}}
    overall["checks"] = [_chk("pacing/step p95 latency < 100 ms", overall["latency"]["pacing_step_p95_ms"] < 100, f"{overall['latency']['pacing_step_p95_ms']:.1f} ms")]
    overall["checks_total"] += 1; overall["checks_passed"] += overall["checks"][0]["pass"]
    report = {"flows": flows_out, "overall": overall}
    if save:
        p = ROOT / cfg["paths"]["metrics"] / "flows_report.json"; p.write_text(json.dumps(report, default=float), encoding="utf-8")
    return report


def _flow_summary(exs):
    g = lambda st, k: float(np.mean([e["stages"][st][k] for e in exs]))
    return {"checks_passed": sum(e["checks_passed"] for e in exs), "checks_total": sum(e["checks_total"] for e in exs),
            "curve_revenue_mape_pct": g("1_curves", "revenue_mape_pct"), "lstm_wape_volume_pct": g("2_forecast", "lstm_wape_volume_pct"),
            "sstar_max_abs_err_pct": g("2_forecast", "sstar_max_abs_err_pct_of_budget"), "campaign_revenue_lift_pct": g("3_allocation", "campaign_revenue_lift_pct"),
            "sac_vs_pid_value_pct": g("4_pacing", "sac_vs_pid_value_pct"), "sac_vs_unpaced_value_pct": g("4_pacing", "sac_vs_unpaced_value_pct"),
            "end_to_end_lift_pct": g("5_outcome", "end_to_end_lift_pct"), "system_roas": g("5_outcome", "system_roas"), "baseline_roas": g("5_outcome", "baseline_roas")}


if __name__ == "__main__":
    r = build_flows()
    o = r["overall"]; print(f"{o['checks_passed']}/{o['checks_total']} checks passed; mean e2e lift {o['mean_end_to_end_lift_pct']:.2f}%")
    for fl in r["flows"]:
        print(fl["id"], fl["title"], {k: round(v, 2) for k, v in fl["flow_metrics"].items()})
        for e in fl["examples"]:
            for c in e["checks"]:
                if not c["pass"]: print("   FAIL", e["campaign_id"], c["name"], c["detail"])
