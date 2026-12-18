"""Model x flow comparison: forecasters, solvers and pacing policies per flow (reads flows_report.json, re-solves the macro problem per flow budget)."""
from __future__ import annotations
import json
import numpy as np
from ..utils.device import ROOT, load_config
from ..utils.runtime import Runtime
from .flows import FLOWS, POLS


def main():
    cfg = load_config(); rt = Runtime(); S = cfg["solver"]
    rep = json.loads((ROOT / cfg["paths"]["metrics"] / "flows_report.json").read_text(encoding="utf-8"))
    ev = json.loads((ROOT / cfg["paths"]["metrics"] / "evaluation_report.json").read_text(encoding="utf-8"))
    out = {"flows": {}, "heldout": ev["scenarios"]}
    macro = {}
    for mult in sorted({f[5]["total_mult"] for f in FLOWS}):
        B = S["total_budget"] * mult
        o = rt.optimize(B, method="primal_dual")
        d, p, b = o["dual"], o["res"], o["base"]
        macro[mult] = {"budget": B, "baseline_revenue": b["total_revenue"], "dual": {"revenue": d["total_revenue"], "ms": 1000 * d["solve_seconds"], "cost": d["total_cost"]},
                       "pgd": {"revenue": p["total_revenue"], "ms": 1000 * p["solve_seconds"], "cost": p["total_cost"], "iters": p["iters"], "kkt_share_violation": o["kkt"]["channel_share_violation"]},
                       "shares_dual": [c["share"] for c in __import__("src.models.portfolio_solver", fromlist=["x"]).channel_summary(d, rt.camp.channel_id.values, 3, rt.names)],
                       "shares_pgd": [c["share"] for c in o["channels"]], "shares_baseline": [c["share"] for c in o["base_channels"]],
                       "lambda_dual": d["lambda"], "lambda_pgd": p["lambda"]}
    for fl in rep["flows"]:
        fid = fl["id"]; ex = fl["examples"]; mult = fl["scenario"]["total_mult"]
        m = lambda st, k: float(np.mean([e["stages"][st][k] for e in ex]))
        xs = [100 * float(np.abs(np.array(e["series"]["forecast"]["sstar_xgb"]) - np.array(e["series"]["forecast"]["sstar_true"])).max()) for e in ex]
        pace = {}
        for pol in POLS:
            g = lambda k: float(np.mean([e["stages"]["4_pacing"]["policies"][pol][k] for e in ex]))
            pace[pol] = {"value": g("value"), "roas": g("roas"), "util_pct": g("budget_utilization_pct"), "early_exhaustion_pct": 100 * g("early_exhaustion"),
                         "fallback_steps": float(np.mean([e["stages"]["4_pacing"]["policies"][pol]["guardrail_triggers"]["fallback"] for e in ex]))}
        out["flows"][fid] = {"title": fl["title"], "scenario": fl["scenario"], "budget": macro[mult]["budget"],
                             "curve_fit": {"revenue_mape_pct": m("1_curves", "revenue_mape_pct"), "cost_mape_pct": m("1_curves", "cost_mape_pct"), "mroas_mape_pct": m("1_curves", "mroas_mape_pct")},
                             "forecast": {"lstm_wape_volume_pct": m("2_forecast", "lstm_wape_volume_pct"), "xgb_wape_volume_pct": m("2_forecast", "xgb_wape_volume_pct"),
                                          "lstm_wape_pcvr_pct": m("2_forecast", "lstm_wape_pcvr_pct"), "xgb_wape_pcvr_pct": m("2_forecast", "xgb_wape_pcvr_pct"),
                                          "lstm_sstar_err_pct": m("2_forecast", "sstar_max_abs_err_pct_of_budget"), "xgb_sstar_err_pct": float(np.mean(xs))},
                             "solver": macro[mult], "pacing": pace}
    out["benchmark"] = json.loads((ROOT / cfg["paths"]["metrics"] / "pipeline_metrics.json").read_text(encoding="utf-8"))["portfolio"]["benchmark"]
    (ROOT / cfg["paths"]["metrics"] / "model_flow_comparison.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    for fid, f in out["flows"].items():
        print(fid, {k: round(v, 2) for k, v in f["forecast"].items()}, {p: round(v["value"], 1) for p, v in f["pacing"].items()}, round(f["solver"]["dual"]["revenue"]), round(f["solver"]["pgd"]["revenue"]))


if __name__ == "__main__":
    main()
