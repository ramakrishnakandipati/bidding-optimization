"""Evaluation stage: metrics reports + plots from saved models."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from ..data.ghost_ad_generator import FEATURES, load_splits
from ..models.neural_uplift import DragonNetCUDA
from ..utils.config import load_config, out_dir
from ..utils.logger import get_logger
from . import plots, uplift_metrics as um


def load_models(cfg, d):
    reg = json.loads((d / "model_registry.json").read_text(encoding="utf-8"))
    models = {}
    for name in ("x_learner", "dr_learner", "dragonnet"):
        if name == "dragonnet":
            models[name] = DragonNetCUDA.load(d / "dragonnet_cuda.pt", cfg)
        else:
            models[name] = joblib.load(d / reg["models"][name]["main_file"])
    return reg, models


def score_frame(models, reg, d, df):
    base = joblib.load(d / "baseline_organic_pcvr.joblib")
    taus = {n: np.asarray(m.predict_tau(df)).ravel() for n, m in models.items()}
    cals = {n: joblib.load(d / reg["calibrators"][n]) for n in models}
    tau_cal = {n: cals[n].transform(taus[n]) for n in models}
    return taus, tau_cal, base.predict_pcvr(df), base.predict_organic(df)


def run(cfg=None, splits=None, models_dir=None, metrics_dir=None, plots_dir=None, budget=10000.0):
    cfg = cfg or load_config()
    log = get_logger("eval")
    d = Path(models_dir) if models_dir else out_dir(cfg, "models")
    md = Path(metrics_dir) if metrics_dir else out_dir(cfg, "metrics")
    pd_ = Path(plots_dir) if plots_dir else out_dir(cfg, "plots")
    for p in (md, pd_):
        p.mkdir(parents=True, exist_ok=True)
    splits = splits or load_splits(cfg)
    te = splits["test"]
    reg, models = load_models(cfg, d)
    taus, tau_cal, pcvr, mu0 = score_frame(models, reg, d, te)
    best = reg["serving_model"]

    comp = {"serving_model": best, "n_test": int(len(te)),
            "models": {n: um.evaluate_model(taus[n], tau_cal[n], te) for n in models}}
    comp["random_baseline_qini"] = 0.0
    (md / "model_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    for n, m in comp["models"].items():
        log.info(f"{n}: qini={m['qini_coefficient']:.5f} auuc={m['auuc']:.5f} U@10={m['uplift_at_10']:.4f} "
                 f"ECE={m['ece_raw']:.4f}->{m['ece_calibrated']:.4f}")

    dt = um.decile_table(tau_cal[best], te.treatment.values, te.converted.values, te.tau_true.values)
    dt.to_csv(md / "decile_calibration_table.csv", index=False)

    rep = um.simulate_policies(te, pcvr, taus[best], tau_cal[best], mu0, budget, cfg["bidding"])
    # predicted-vs-true quadrant confusion for the serving pipeline
    from ..bidding.uplift_bidder import classify, QUAD_CODES
    pq = QUAD_CODES[classify(mu0, tau_cal[best], cfg["bidding"])]
    conf = pd.crosstab(te.quadrant, pd.Series(pq, name="predicted"))
    rep["quadrant_confusion"] = json.loads(conf.to_json(orient="index"))
    rep["quadrant_accuracy"] = float((te.quadrant.values == pq).mean())
    rep["serving_model"] = best
    rep["auuc"] = comp["models"][best]["auuc"]
    (md / "policy_simulation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for p in rep["policies"]:
        log.info(f"{p['policy']}: spend=${p['total_spend']:.0f} incConv={p['incremental_conversions']:.1f} "
                 f"iROAS={p['iROAS']:.2f} sureWaste={p['pct_budget_wasted_on_sure_things']:.1f}%")

    # end-to-end flow traces (real serving engine + test-set rows)
    from ..bidding.uplift_bidder import UpliftBiddingEngine
    from .flows import build_flows, model_flow_comparison, stage_metrics
    fl = build_flows(cfg, te, taus, tau_cal, pcvr, mu0, UpliftBiddingEngine(cfg, d), comp, rep)
    mfc = model_flow_comparison(cfg, te, taus, tau_cal, pcvr, mu0, comp, budget)
    (md / "model_flow_comparison.json").write_text(json.dumps(mfc, indent=2), encoding="utf-8")
    fl["stage_metrics"] = stage_metrics(cfg, te, tau_cal[best], mu0, fl["overall"]["latency"], rep, mfc, best)
    (md / "flow_report.json").write_text(json.dumps(fl, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    log.info(f"Flow report: {fl['overall']['examples']} examples, checks {fl['overall']['checks_passed']}/{fl['overall']['checks_total']}, "
             f"latency p50={fl['overall']['latency']['p50_ms']:.1f}ms")

    plots.training_curves(models["dragonnet"].history, pd_ / "dragonnet_training_curves.png")
    plots.qini_plot(taus, te, pd_ / "qini_uplift_curves.png")
    plots.decile_bar(dt, pd_ / "decile_calibration_bar.png", plots.LABEL[best])
    plots.policy_plot(rep, pd_ / "policy_iroas_spend_waste.png")
    plots.feature_importance(models["dr_learner"].final, FEATURES, pd_ / "xgb_uplift_feature_importance.png")
    log.info(f"Plots written to {pd_}")
    return comp, rep
