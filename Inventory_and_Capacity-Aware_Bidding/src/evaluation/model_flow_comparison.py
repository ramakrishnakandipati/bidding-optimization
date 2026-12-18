"""Model x flow comparison: every model scored on each flow's held-out segment (A-D) and overall.

Demand / sell-out : NB demand net  vs  Poisson-on-forecast baseline
pCTR              : XGBoost (GPU)  vs  constant (train mean)
pCVR | click      : Static item-mean  vs  XGBoost  vs  Monotone NN  vs  Blended (production)
Bidding policy    : Static ROAS  vs  Heuristic  vs  GPU Capacity-aware   (from the flow replay)
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, log_loss

from ..utils.gpu_utils import OUT, load_config
from ..utils.logger import get_logger
from ..optimizer.capacity_bidder import CapacityBidder
from ..models.demand_shadow_price import sellout_prob
from .flows import flow_segments, _frame
from .counterfactual_sim import static_bids, heuristic_bids, metrics_for

log = get_logger("model_flow")
PCVR_MODELS = ["Static item-mean", "XGBoost", "Monotone NN", "Blended (production)"]


def _auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def _ll(y, p):
    return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))


def build_model_flow_comparison(cfg=None, bidder: CapacityBidder | None = None, df: pd.DataFrame | None = None, save=True) -> dict:
    cfg = cfg or load_config()
    from ..data.synthetic_generator import load_dataset
    df = df if df is not None else load_dataset(); bidder = bidder or CapacityBidder.from_artifacts(cfg)
    train = df[df.split == "train"]; test = df[df.split == "test"].reset_index(drop=True)
    cl = train[train.clicked == 1]; item_cvr = cl.groupby("item_id").converted.mean(); g_cvr = float(cl.converted.mean()); g_ctr = float(train.clicked.mean())
    old = bidder.static_pcvr; bidder.static_pcvr = g_cvr
    sc = bidder.score_batch(test)
    mu, alpha = bidder.shadow.predict(test)
    dev = mu.device
    rem = torch.tensor(test.remaining_units.values, device=dev); safety = torch.tensor(sc.safety_stock.values, device=dev)
    fc = torch.tensor(test.organic_demand_forecast.values, device=dev, dtype=torch.float32).clamp(min=1e-3)
    p_nb = sc.sellout_prob.values
    p_poi = sellout_prob(fc, torch.full_like(fc, 0.01), rem, safety).cpu().numpy()          # Poisson-on-forecast baseline
    mu_np, fc_np = mu.cpu().numpy(), fc.cpu().numpy()
    pc = {"Static item-mean": test.item_id.map(item_cvr).fillna(g_cvr).values, "XGBoost": sc.pcvr_xgb.values, "Monotone NN": sc.pcvr_net.values, "Blended (production)": sc.adj_pcvr.values}
    sb = static_bids(test, item_cvr, cfg); hb = heuristic_bids(test, sb, cfg); ab = sc.optimal_cpc.values; cpc = test.clearing_cpc.values
    wins = {"Static_ROAS_Bidder": (sb >= cpc) & (sb > 0), "Heuristic_Rule_Bidder": (hb >= cpc) & (hb > 0), "GPU_Capacity_Aware_Bidder": (ab >= cpc) & (ab > 0)}
    segs = flow_segments(test, cfg); segs["ALL"] = np.ones(len(test), bool)
    out = {"flows": {}, "model_properties": {}}
    for k, m in segs.items():
        idx = np.where(m)[0]; t = test.iloc[idx]; click = t.clicked.values == 1; ytrue = t.true_pcvr.values
        r = {"rows": int(len(idx)), "clicked_rows": int(click.sum()), "converted": int(t.converted.sum())}
        yflag = t.organic_sellout.values; dtrue = t.organic_demand_future.values
        r["demand"] = {"NB demand net": {"demand_mae": float(np.abs(mu_np[idx] - dtrue).mean()), "sellout_brier": float(np.mean((p_nb[idx] - yflag) ** 2)),
                                         "sellout_prob_bias": float(p_nb[idx].mean() - t.true_sellout_prob.mean()), "sellout_auc": _auc(yflag, p_nb[idx])},
                       "Poisson-on-forecast": {"demand_mae": float(np.abs(fc_np[idx] - dtrue).mean()), "sellout_brier": float(np.mean((p_poi[idx] - yflag) ** 2)),
                                               "sellout_prob_bias": float(p_poi[idx].mean() - t.true_sellout_prob.mean()), "sellout_auc": _auc(yflag, p_poi[idx])}}
        r["pctr"] = {"XGBoost (GPU)": {"mae_vs_true": float(np.abs(sc.pctr.values[idx] - t.true_pctr.values).mean()), "logloss": _ll(t.clicked.values, sc.pctr.values[idx]), "auc": _auc(t.clicked.values, sc.pctr.values[idx])},
                     "Constant (train mean)": {"mae_vs_true": float(np.abs(g_ctr - t.true_pctr.values).mean()), "logloss": _ll(t.clicked.values, np.full(len(idx), g_ctr)), "auc": None}}
        r["pcvr"] = {}
        for n, p in pc.items():
            pp = p[idx]
            r["pcvr"][n] = {"mae_vs_true": float(np.abs(pp - ytrue).mean()), "bias": float(pp.mean() - ytrue.mean()),
                            "logloss_clicked": _ll(t.converted.values[click], pp[click]) if click.sum() > 20 else None, "auc_clicked": _auc(t.converted.values[click], pp[click]) if click.sum() > 20 else None}
        if k != "ALL":
            r["policies"] = {p: metrics_for(t.reset_index(drop=True), w[idx], cfg)["expected"] for p, w in wins.items()}
        else:
            r["policies"] = {p: metrics_for(test, w, cfg)["expected"] for p, w in wins.items()}
        out["flows"][k] = r
    # ---- structural model properties: strict monotonicity in price gap over sampled contexts + latency
    rng = np.random.default_rng(0); samp = test.iloc[rng.choice(len(test), 150, replace=False)]; g = np.linspace(-0.10, 0.15, 51)
    strict = {"XGBoost": 0, "Monotone NN": 0, "Blended (production)": 0}; nonincr = dict(strict)
    n_stock = int((samp.remaining_units > 0).sum()); strict_stock = dict(strict)
    for _, r_ in samp.iterrows():
        f = _frame(r_, len(g), lowest_competitor_price=r_["self_price"] * (1 - g)); f["second_lowest_price"] = f["lowest_competitor_price"] * 1.02
        s_ = bidder.score_batch(f)
        for n, v in (("XGBoost", s_.pcvr_xgb.values), ("Monotone NN", s_.pcvr_net.values), ("Blended (production)", s_.adj_pcvr.values)):
            ok = bool((np.diff(v) < 0).all()); strict[n] += ok; nonincr[n] += bool((np.diff(v) <= 1e-12).all()); strict_stock[n] += ok and r_["remaining_units"] > 0
    mm = json.loads((OUT / "metrics" / "model_metrics.json").read_text()) if (OUT / "metrics" / "model_metrics.json").exists() else {}
    out["model_properties"] = {"contexts_sampled": int(len(samp)), "strictly_decreasing_in_gap_pct": {k: 100 * v / len(samp) for k, v in strict.items()},
                               "in_stock_contexts": n_stock, "strictly_decreasing_in_stock_pct": {k: 100 * v / n_stock for k, v in strict_stock.items()}, "non_increasing_in_gap_pct": {k: 100 * v / len(samp) for k, v in nonincr.items()}, "validation": {k: mm.get(k) for k in ("pctr_xgb", "pcvr_xgb", "monotone_pcvr_net", "shadow_price_demand_net")},
                               "serving": mm.get("serving"), "train_seconds": mm.get("train_seconds")}
    bidder.static_pcvr = old
    if save:
        (OUT / "metrics" / "model_flow_comparison.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log.info("model x flow comparison built")
    return out


if __name__ == "__main__":
    r = build_model_flow_comparison()
    for k, v in r["flows"].items():
        print(k, v["rows"], {n: round(m["mae_vs_true"], 4) for n, m in v["pcvr"].items()}, {n: round(m["sellout_brier"], 3) for n, m in v["demand"].items()})
    print(r["model_properties"]["strictly_decreasing_in_gap_pct"], r["model_properties"]["in_stock_contexts": n_stock, "strictly_decreasing_in_stock_pct": {k: 100 * v / n_stock for k, v in strict_stock.items()}, "non_increasing_in_gap_pct"])
