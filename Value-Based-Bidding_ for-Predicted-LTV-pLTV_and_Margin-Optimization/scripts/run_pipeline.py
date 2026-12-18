"""End-to-end pipeline: data -> features -> train (PyTorch + XGBoost) -> evaluate -> plots -> OCI payloads."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", message=".*mismatched devices.*")
warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")

from src.data.feature_engineering import FeatureTransformer, censoring_weights
from src.data.generator import generate, time_split
from src.evaluation import metrics as M
from src.evaluation import plots as P
from src.models.trainer import TorchHurdle, targets, train_xgb
from src.utils.device import get_device, gpu_memory, load_config, out_dir, seed_everything, xgb_device
from src.utils.logger import get_logger
from src.valuation.scoring_service import ScoringService
from src.valuation.vbb_engine import VBBEngine, VBBParams, raw_value, translate_troas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--no-bench", action="store_true", help="skip CPU-vs-GPU benchmark")
    a = ap.parse_args()
    if a.cpu:
        os.environ["VBB_FORCE_CPU"] = "1"
    cfg = load_config()
    if a.rows: cfg["data"]["n_rows"] = a.rows
    if a.epochs: cfg["model"]["pytorch"]["epochs"] = a.epochs
    log = get_logger("vbb.pipeline")
    seed_everything(cfg["seed"])
    dev = get_device(cfg["gpu"]["prefer_cuda"])
    log.info(f"device={dev} xgb_device={xgb_device(dev)} {gpu_memory(dev)}")
    d_data, d_mod, d_plot, d_met, d_oci = (out_dir(cfg, k) for k in ("data", "models", "plots", "metrics", "oci"))

    # 1. data
    t0 = time.time()
    dc = cfg["data"]
    df = generate(dc["n_rows"], cfg["seed"], dc["start_date"], dc["n_days"], dc["repeat_window_days"], dc["extraction_lag_days"])
    df.to_parquet(d_data / "conversions.parquet", index=False)
    df.head(2000).to_csv(d_data / "conversions_sample.csv", index=False)
    sp = time_split(df, dc["split"])
    log.info(f"generated {len(df):,} rows in {time.time()-t0:.1f}s | cancel={df.is_cancelled.mean():.3f} repeat={df.has_repeat_90d.mean():.3f} "
             f"mean V={df.realized_total_net_margin.mean():.1f}")

    # 2. features
    ft = FeatureTransformer().fit(sp["train"])
    ft.save(d_mod / "feature_transformer.joblib")
    F = {k: ft.transform(v) for k, v in sp.items()}
    X = {k: ft.tabular(v) for k, v in sp.items()}
    Y = {k: targets(v) for k, v in sp.items()}
    w_tr = censoring_weights(sp["train"], dc["repeat_window_days"])

    # 3. train
    tm = TorchHurdle(cfg, ft.cat_cardinality, F["train"]["num"].shape[1], dev).fit(F["train"], Y["train"], F["val"], Y["val"], w_tr)
    tm.save(d_mod / "pytorch_multitask.pt")
    xm = train_xgb(cfg, dev, X["train"], Y["train"], X["val"], Y["val"], w_tr)
    xm.save(d_mod / "xgboost_hurdle.joblib")
    for nm, b in (("cancel", xm.m_cancel), ("repeat", xm.m_repeat), ("margin", xm.m_margin)):
        b.save_model(str(d_mod / f"xgboost_{nm}.json"))
    models = {"pytorch": tm, "xgboost": xm}
    P.training_curve(tm.history, d_plot / "pytorch_training_curve.png")

    # 4. model selection on VALIDATION (never holdout)
    gam = cfg["vbb"]["gamma_discount"]
    def vraw(split, pr):
        d = sp[split]
        return raw_value(d.gross_value, d.tier_margin_rate, d.variable_fulfillment_cost, pr["p_cancel"], pr["p_repeat"], pr["e_margin"], gam)["v_raw"]
    val_mae = {}
    for n, m in models.items():
        pr = m.predict(F["val"] if n == "pytorch" else X["val"])
        val_mae[n] = float(np.mean(np.abs(vraw("val", pr) - sp["val"].realized_total_net_margin)))
    serving = cfg["model"]["serving_model"]
    if serving == "auto":
        serving = min(val_mae, key=val_mae.get)
    pr_val = models[serving].predict(F["val"] if serving == "pytorch" else X["val"])
    p99 = float(np.percentile(vraw("val", pr_val), cfg["vbb"]["cap_percentile"]))
    manifest = {"version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"), "trained_at": datetime.now(timezone.utc).isoformat(),
                "serving_model": serving, "val_mae_expected_margin": val_mae, "p99_cap": p99, "device": str(dev), "n_rows": len(df)}
    (d_mod / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info(f"serving={serving} val_mae={val_mae} p99_cap={p99:.1f}")

    # 5. holdout evaluation
    svc = ScoringService(cfg)
    ho = sp["holdout"].reset_index(drop=True)
    yh = Y["holdout"]
    v_act = ho.realized_total_net_margin.to_numpy()
    nc = ho.is_cancelled.to_numpy() == 0
    rep = nc & (ho.has_repeat_90d.to_numpy() == 1)
    preds, rows, vb = {}, {}, {}
    for n in models:
        pr = svc.predict(ho, n); preds[n] = pr
        sc = svc.score(ho, n); vb[n] = sc
        cm = M.classification_metrics(yh["is_cancelled"], pr["p_cancel"])
        rm = M.classification_metrics(yh["has_repeat"][nc], pr["p_repeat"][nc])
        dev_t = float(M.tweedie_dev_np(yh["margin"][rep], pr["e_margin"][rep]).mean())
        rq = M.rank_quality(sc.v_bid, v_act)
        rq["calibration_drift_raw"] = M.calibration_drift(sc.v_raw, v_act)
        rows[n] = {"auroc_cancel": cm["auroc"], "brier_cancel": cm["brier"], "drift_cancel": cm["calibration_drift"],
                   "auroc_repeat": rm["auroc"], "brier_repeat": rm["brier"], "drift_repeat": rm["calibration_drift"],
                   "tweedie_deviance_margin": dev_t, "margin_drift": M.calibration_drift(pr["e_margin"][rep], yh["margin"][rep]),
                   **rq, "train_seconds": round(models[n].train_seconds, 2),
                   "peak_vram_mib": getattr(models[n], "peak_vram_mib", None)}
        log.info(f"[holdout:{n}] " + ", ".join(f"{k}={v:.4f}" for k, v in rows[n].items() if isinstance(v, float)))

    scored = vb[serving].copy()
    for n in models:
        for c in ("p_cancel", "p_repeat", "e_margin"):
            scored[f"{c}_{n}"] = preds[n][c]
        scored[f"v_bid_{n}"] = vb[n].v_bid
    scored.to_parquet(d_data / "holdout_scored.parquet", index=False)

    # 6. bidding simulation (gross vs VBB) + tROAS
    cmp = M.compare_bidding(ho, scored.v_bid.to_numpy(), cfg["simulation"], cfg["seed"])
    tr = translate_troas(cfg["troas"]["gross_troas"], scored.v_bid.sum(), ho.gross_value.sum())
    # realised (actual) ratio for reference
    tr["actual_value_to_gross_ratio"] = float(v_act.sum() / ho.gross_value.sum())
    log.info(f"sim: gross net_margin={cmp['gross']['net_margin']:.0f} roas={cmp['gross']['net_margin_roas']:.2f} | "
             f"vbb net_margin={cmp['vbb']['net_margin']:.0f} roas={cmp['vbb']['net_margin_roas']:.2f} | tROAS {tr}")

    # 7. plots
    P.reliability({n: preds[n]["p_cancel"] for n in models}, yh["is_cancelled"], "Calibration: P(cancel)", d_plot / "calibration_cancel.png")
    P.reliability({n: preds[n]["p_repeat"][nc] for n in models}, yh["has_repeat"][nc], "Calibration: P(repeat | not cancelled)", d_plot / "calibration_repeat.png")
    P.tweedie_residuals(yh["margin"][rep], {n: preds[n]["e_margin"][rep] for n in models}, d_plot / "tweedie_residuals.png")
    P.decile_plot({n: vb[n].v_bid.to_numpy() for n in models}, v_act, d_plot / "decile_lift.png")
    P.gross_vs_vbb(cmp, d_plot / "gross_vs_vbb.png")
    P.by_channel(cmp, d_plot / "by_channel_roas.png")
    P.shaping_hist(scored.v_raw.to_numpy(), scored.v_bid.to_numpy(), d_plot / "signal_shaping.png")
    P.model_comparison(rows, d_plot / "model_comparison.png")

    # 8. GPU benchmark
    bench = {"device": str(dev), "gpu": gpu_memory(dev), "torch_train_seconds": rows["pytorch"]["train_seconds"],
             "xgb_train_seconds": rows["xgboost"]["train_seconds"], "torch_epochs_run": len(tm.history)}
    if dev.type == "cuda" and not a.no_bench:
        os.environ["VBB_FORCE_CPU"] = "1"
        cpu = torch.device("cpu"); e = 3
        cfg_b = json.loads(json.dumps(cfg)); cfg_b["model"]["pytorch"]["epochs"] = e
        tc = TorchHurdle(cfg_b, ft.cat_cardinality, F["train"]["num"].shape[1], cpu).fit(F["train"], Y["train"], F["val"], Y["val"], w_tr)
        bench["torch_cpu_seconds_per_epoch"] = tc.train_seconds / e
        bench["torch_gpu_seconds_per_epoch"] = tm.train_seconds / len(tm.history)
        bench["torch_speedup"] = bench["torch_cpu_seconds_per_epoch"] / bench["torch_gpu_seconds_per_epoch"]
        xc = train_xgb(cfg, cpu, X["train"], Y["train"], X["val"], Y["val"], w_tr)
        bench["xgb_cpu_seconds"], bench["xgb_speedup"] = xc.train_seconds, xc.train_seconds / xm.train_seconds
        os.environ.pop("VBB_FORCE_CPU", None)
    # inference throughput
    big = pd.concat([ho] * max(1, 100000 // len(ho) + 1)).head(100000).reset_index(drop=True)
    for n in models:
        svc.score(big.head(1000), n)
        t = time.time(); svc.score(big, n); bench[f"{n}_infer_rows_per_sec"] = len(big) / (time.time() - t)

    report = {"manifest": manifest, "holdout": rows, "bidding_simulation": cmp, "troas": tr, "benchmark": bench,
              "n_holdout": len(ho), "dataset": {"rows": len(df), "cancel_rate": float(df.is_cancelled.mean()),
              "repeat_rate": float(df.has_repeat_90d.mean()), "mean_net_margin": float(df.realized_total_net_margin.mean()),
              "negative_immediate_margin_share": float(((df.gross_value*df.tier_margin_rate - df.variable_fulfillment_cost) < 0).mean())}}
    (d_met / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (d_met / "evaluation_report.md").write_text(render_md(report))

    # 9. OCI payloads
    s5 = scored[scored.gclid != ""].head(3)
    g_conv = [svc.oci.google_click_conversion(gclid=r.gclid, order_id=r.conversion_id, conversion_time=r.conversion_timestamp,
                                             value=r.v_bid, hashed_email=r.hashed_email) for r in s5.itertuples()]
    (d_oci / "google_upload_click_conversions.json").write_text(json.dumps(svc.oci.google_upload_request(g_conv), indent=2))
    r0 = s5.iloc[0]
    adj = [svc.oci.google_adjustment(order_id=r0.conversion_id, adjustment_type="RETRACTION", adjustment_time=pd.Timestamp(r0.conversion_timestamp) + pd.Timedelta(days=12), gclid=r0.gclid, conversion_time=r0.conversion_timestamp),
           svc.oci.google_adjustment(order_id=s5.iloc[1].conversion_id, adjustment_type="RESTATEMENT", adjustment_time=pd.Timestamp(s5.iloc[1].conversion_timestamp) + pd.Timedelta(days=3), gclid=s5.iloc[1].gclid, conversion_time=s5.iloc[1].conversion_timestamp, restatement_value=float(s5.iloc[1].v_bid) * 1.35)]
    (d_oci / "google_conversion_adjustments.json").write_text(json.dumps(svc.oci.google_adjustment_request(adj), indent=2))
    meta_df = scored[scored.fbclid != ""].head(3)
    meta = [svc.oci.meta_event(event_id=r.conversion_id, event_time=r.conversion_timestamp, value=r.v_bid, predicted_ltv=r.predicted_pltv_net,
                               hashed_email=r.hashed_email, fbclid=r.fbclid) for r in meta_df.itertuples()]
    (d_oci / "meta_capi_events.json").write_text(json.dumps(svc.oci.meta_request(meta), indent=2))
    log.info("pipeline complete")


def render_md(r: dict) -> str:
    h, b, s, t, bn = r["holdout"], r["bidding_simulation"], r["manifest"], r["troas"], r["benchmark"]
    L = ["# VBB evaluation report (time-ordered holdout)", "", f"Serving model: **{s['serving_model']}** (chosen on validation MAE of expected margin)", "",
         "## Model comparison", "", "| metric | pytorch | xgboost |", "|---|---|---|"]
    for k in h["pytorch"]:
        if h["pytorch"][k] is not None and h["xgboost"][k] is not None:
            L.append(f"| {k} | {h['pytorch'][k]:.4f} | {h['xgboost'][k]:.4f} |")
    L += ["", "## Gross-revenue bidding vs VBB (fixed-budget simulation)", "", "| metric | gross | VBB |", "|---|---|---|"]
    for k in ("n_acquired", "spend", "net_margin", "net_profit", "gross_roas", "net_margin_roas", "wasted_share", "cancel_rate"):
        L.append(f"| {k} | {b['gross'][k]:,.3f} | {b['vbb'][k]:,.3f} |")
    L += ["", f"Net margin uplift: **{b['net_margin_uplift_pct']*100:.1f}%**; net-profit uplift: **{b['net_profit_uplift_pct']*100:.1f}%**", "",
          f"tROAS translation: gross {t['gross_troas']} -> net **{t['net_troas']:.3f}** (ratio {t['value_to_gross_ratio']:.4f})", "",
          "## Benchmark", "", "```json", json.dumps(bn, indent=2, default=float), "```"]
    return "\n".join(L)


if __name__ == "__main__":
    main()
