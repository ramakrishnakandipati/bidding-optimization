"""Cross-model, cross-stage comparison used by the presentation -> output/metrics/model_comparison.json.

Stages compared: heads (raw vs isotonic-calibrated), value signal, guardrails, business simulation, per-flow examples.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.evaluation import metrics as M
from src.evaluation.flows import select_examples
from src.utils.device import load_config, out_dir
from src.valuation.scoring_service import ScoringService
from src.valuation.vbb_engine import VBBEngine, raw_value


def main():
    cfg = load_config()
    svc = ScoringService(cfg)
    ho = pd.read_parquet(out_dir(cfg, "data") / "holdout_scored.parquet").reset_index(drop=True)
    full = pd.read_parquet(out_dir(cfg, "data") / "conversions.parquet")
    v_act = ho.realized_total_net_margin.to_numpy()
    yc, yr, ym = ho.is_cancelled.to_numpy(), ho.has_repeat_90d.to_numpy(), ho.realized_repeat_margin_90d.to_numpy()
    nc, rep = yc == 0, (yc == 0) & (yr == 1)
    out: dict = {"n_holdout": len(ho), "serving": svc.serving}

    # ---- stage 2: heads raw vs calibrated
    heads = {}
    for m in ("pytorch", "xgboost"):
        p = svc.predict(ho, m)
        raw_mu = p["e_margin"] / svc.models[m].margin_scale
        heads[m] = {
            "cancel": {"auroc": M.classification_metrics(yc, p["p_cancel"])["auroc"],
                       "brier_raw": M.classification_metrics(yc, p["p_cancel_raw"])["brier"], "brier_cal": M.classification_metrics(yc, p["p_cancel"])["brier"],
                       "drift_raw": M.calibration_drift(p["p_cancel_raw"], yc), "drift_cal": M.calibration_drift(p["p_cancel"], yc)},
            "repeat": {"auroc": M.classification_metrics(yr[nc], p["p_repeat"][nc])["auroc"],
                       "brier_raw": M.classification_metrics(yr[nc], p["p_repeat_raw"][nc])["brier"], "brier_cal": M.classification_metrics(yr[nc], p["p_repeat"][nc])["brier"],
                       "drift_raw": M.calibration_drift(p["p_repeat_raw"][nc], yr[nc]), "drift_cal": M.calibration_drift(p["p_repeat"][nc], yr[nc])},
            "margin": {"tweedie_dev_raw": float(M.tweedie_dev_np(ym[rep], raw_mu[rep]).mean()), "tweedie_dev_cal": float(M.tweedie_dev_np(ym[rep], p["e_margin"][rep]).mean()),
                       "drift_raw": M.calibration_drift(raw_mu[rep], ym[rep]), "drift_cal": M.calibration_drift(p["e_margin"][rep], ym[rep]),
                       "mae_cal": float(np.abs(p["e_margin"][rep] - ym[rep]).mean())}}
    out["heads"] = heads

    # ---- stage 3/4: value signals
    eng = svc.engine
    g, mr, cv = ho.gross_value.to_numpy(), ho.tier_margin_rate.to_numpy(), ho.variable_fulfillment_cost.to_numpy()
    sc = {m: svc.score(ho, m) for m in ("pytorch", "xgboost")}
    imm = g * mr - cv
    sig = {"Gross revenue (baseline)": g,
           "Margin only (G·M − C)": eng.shape(imm)["v_bid"],
           "Margin × (1−P_cancel)": eng.shape(imm * (1 - sc["xgboost"].p_cancel.to_numpy()))["v_bid"],
           "VBB · PyTorch": sc["pytorch"].v_bid.to_numpy(), "VBB · XGBoost": sc["xgboost"].v_bid.to_numpy(),
           "Oracle (V_actual)": np.maximum(v_act, 0.5)}
    sim = cfg["simulation"]
    signals = {}
    base = M.simulate_bidding(ho, sig["Gross revenue (baseline)"], sim, cfg["seed"])
    for k, s in sig.items():
        r = M.simulate_bidding(ho, s, sim, cfg["seed"])
        dl = M.decile_lift(s, v_act)
        signals[k] = {"spearman": float(spearmanr(s, v_act).statistic), "mae": float(np.abs(s - v_act).mean()),
                      "top_decile_lift": float(dl.lift.iloc[-1]), "bottom_decile_lift": float(dl.lift.iloc[0]),
                      "value_drift": float(s.sum() / v_act.sum()), "n_acquired": r["n_acquired"], "spend": r["spend"],
                      "net_margin": r["net_margin"], "net_profit": r["net_profit"], "net_margin_roas": r["net_margin_roas"],
                      "wasted_share": r["wasted_share"], "cancel_rate_acquired": r["cancel_rate"],
                      "net_margin_uplift_pct": r["net_margin"] / base["net_margin"] - 1}
    out["signals"] = signals
    out["guardrails"] = {m: {"floored_share": float(sc[m].floored.mean()), "capped_share": float(sc[m].capped.mean()),
                             "mean_v_bid": float(sc[m].v_bid.mean()), "sum_v_bid_to_gross": float(sc[m].v_bid.sum() / g.sum())} for m in sc}

    # ---- where the value goes (serving model, holdout totals)
    s = sc[svc.serving]
    out["waterfall"] = {"gross": float(g.sum()), "cogs": float((g - imm).sum()), "cancel_haircut": float(s.cancel_haircut.sum()),
                        "pltv": float(s.predicted_pltv_net.sum()), "clamp_adj": float((s.v_bid - s.v_raw).sum()),
                        "v_bid": float(s.v_bid.sum()), "v_actual": float(v_act.sum())}

    # ---- per-flow examples, every model
    ex = select_examples(ho, svc.params.v_min, eng.v_max)
    rows = []
    for fid, lst in ex.items():
        for label, row in lst:
            one = ho.loc[[row.name]]
            r = {"flow": fid, "label": label, "gross": float(row.gross_value), "v_actual": float(row.realized_total_net_margin), "cancelled": int(row.is_cancelled)}
            for m in ("pytorch", "xgboost"):
                x = svc.score(one, m).iloc[0]
                r[m] = {"v_bid": float(x.v_bid), "p_cancel": float(x.p_cancel), "p_repeat": float(x.p_repeat), "e_margin": float(x.e_margin), "pltv": float(x.predicted_pltv_net)}
            rows.append(r)
    out["examples"] = rows
    out["flow_mae"] = {fid: {"gross": float(np.mean([abs(r["gross"] - r["v_actual"]) for r in rows if r["flow"] == fid])),
                             "pytorch": float(np.mean([abs(r["pytorch"]["v_bid"] - r["v_actual"]) for r in rows if r["flow"] == fid])),
                             "xgboost": float(np.mean([abs(r["xgboost"]["v_bid"] - r["v_actual"]) for r in rows if r["flow"] == fid]))} for fid in ex}

    # ---- data story (full dataset)
    full = full.copy()
    full["lead_bucket"] = pd.cut(full.lead_time_days, [-1, 7, 30, 60, 120, 400], labels=["0-7d", "8-30d", "31-60d", "61-120d", ">120d"])
    out["data"] = {"rows": len(full), "cancel_by_lead": full.groupby("lead_bucket", observed=True).is_cancelled.mean().round(4).to_dict(),
                   "cancel_by_refundable": full.groupby("is_refundable").is_cancelled.mean().round(4).to_dict(),
                   "cancel_by_vertical": full.groupby("vertical").is_cancelled.mean().round(4).to_dict(),
                   "repeat_by_loyalty": full.groupby("loyalty_tier").has_repeat_90d.mean().round(4).to_dict(),
                   "channel": {c: {"mean_gross": float(d.gross_value.mean()), "mean_v_actual": float(d.realized_total_net_margin.mean()), "cancel": float(d.is_cancelled.mean())}
                               for c, d in full.groupby("channel")},
                   "tier": {c: {"mean_gross": float(d.gross_value.mean()), "mean_margin_rate": float(d.tier_margin_rate.mean()), "mean_v_actual": float(d.realized_total_net_margin.mean())}
                            for c, d in full.groupby("room_or_sku_tier")},
                   "neg_immediate_margin_share": float((full.gross_value * full.tier_margin_rate - full.variable_fulfillment_cost < 0).mean()),
                   "cancel_rate": float(full.is_cancelled.mean()), "repeat_rate": float(full.has_repeat_90d.mean()),
                   "split": {"train": int(len(full) * 0.7), "val": int(len(full) * 0.85) - int(len(full) * 0.7), "holdout": len(full) - int(len(full) * 0.85)}}
    (out_dir(cfg, "metrics") / "model_comparison.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("wrote model_comparison.json")
    for k, v in signals.items():
        print(f"{k:28s} spearman={v['spearman']:.3f} mae={v['mae']:.1f} lift={v['top_decile_lift']:.2f} roas={v['net_margin_roas']:.2f} waste={v['wasted_share']:.3f} uplift={v['net_margin_uplift_pct']*100:+.1f}%")


if __name__ == "__main__":
    main()
