"""End-to-end orchestrator: Data -> Features -> Viz -> Two-Tower -> ESMM -> XGBoost -> Shader -> Eval -> Artifacts.

Usage:  python scripts/run_pipeline.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.synthetic_generator import generate_all
from src.evaluation import evaluator as ev
from src.features import feature_visualizer as viz
from src.features.feature_engineering import build_feature_store
from src.models.bid_shader import BidShader
from src.models.esmm_ple_ranker import predict_batched, train_esmm
from src.models.gbdt_ranker import GBDTRanker
from src.retrieval.two_tower_gpu import TwoTowerRetriever
from src.utils.gpu_utils import get_device, gpu_info, load_config, log_gpu_telemetry, out_dir, seed_everything
from src.utils.logger import get_logger

log = get_logger("dpa.pipeline")


def stage(name: str, timings: dict):
    class _S:
        def __enter__(self):
            self.t = time.time()
            log.info(">>> stage: %s", name)

        def __exit__(self, *a):
            timings[name] = round(time.time() - self.t, 2)
            log.info("<<< stage: %s done in %.1fs", name, timings[name])
    return _S()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small smoke-test run (5k users, 800 skus, 40k events)")
    args = ap.parse_args()
    cfg = load_config()
    if args.quick:
        cfg["data"].update(n_users=5000, n_skus=800, n_events=40000)
        cfg["ranker"]["esmm"]["epochs"] = 3
        cfg["retrieval"]["epochs"] = 5
        cfg["evaluation"]["sim_auctions"] = 3000
    seed_everything()
    device = get_device(cfg)
    timings: dict = {}
    t_all = time.time()
    info = gpu_info()
    log.info("GPU: %s", info)
    log_gpu_telemetry("pipeline_start", quick=args.quick)
    mdir = out_dir("models")

    with stage("1_data_generation", timings):
        gen = generate_all(cfg)
    with stage("2_feature_engineering", timings):
        fs = build_feature_store(cfg)
    store, skus, users, events, scaler = fs["store"], fs["skus"], fs["users"], fs["events"], fs["scaler"]
    events = events.reset_index(drop=True)
    cols = scaler.cols

    with stage("3_two_tower_retrieval", timings):
        retr = TwoTowerRetriever(cfg, device)
        rh = retr.fit(users, skus, events)
        retr.save(mdir)
        rmet = {**retr.recall_at_k(users, events, cfg["retrieval"]["top_k"]), "final_loss": rh["loss"][-1], "loss_curve": rh["loss"],
                "backend": retr.backend, "n_pass_filters": int(retr.valid.sum()), "n_skus": len(skus)}
        with open(out_dir("metrics") / "retrieval_metrics.json", "w") as f:
            json.dump(rmet, f, indent=2)

    with stage("4_esmm_ple_training", timings):
        esmm, hist = train_esmm(store, scaler, cfg, device, mdir / "esmm_ple.pt")
        with open(out_dir("metrics") / "esmm_training_history.json", "w") as f:
            json.dump(hist, f, indent=2)

    with stage("5_xgboost_gpu_baseline", timings):
        gb = GBDTRanker(cfg).fit(store, cols)
        gb.save(mdir)
        imp = gb.importance()
        imp.to_csv(out_dir("features") / "xgb_feature_importance.csv", index=False)

    with stage("6_feature_visualisation", timings):
        viz.make_all_plots(skus, store, cols)
        viz.plot_feature_importance(imp)
        viz.plot_shap_summary(gb.models["ctcvr"], store[store.split == "test"][cols])

    with stage("7_bid_shader_fit", timings):
        # fit on the validation window: out-of-sample predictions mirror what the live bidder will see
        va = store.split.values == "val"
        p_va = predict_batched(esmm, scaler.transform(store.loc[va, cols]), device)
        evt = events[va]
        shader = BidShader(cfg["bidding"]["bid_grid_points"], cfg["bidding"]["max_cpm_cap"]).fit(
            evt.exchange.values, p_va["pctcvr"], skus.retail_price.values[evt.sku_id.values], evt.floor_cpm.values,
            evt.logged_bid_cpm.values, evt.won.values, evt.observed_market_cpm.values, device)
        shader.save(mdir / "bid_shader.json")
        ev.plot_bid_shading(shader, device)

    with stage("8_evaluation", timings):
        test = store[store.split == "test"].reset_index(drop=True)
        ev_test = events[store.split.values == "test"].reset_index(drop=True)
        preds = {"ESMM-PLE (CUDA)": predict_batched(esmm, scaler.transform(test[cols]), device),
                 "XGBoost (GPU)": gb.predict(test[cols])}
        metrics = ev.evaluate_models(test, ev_test, preds)
        ev.plot_model_curves(test, preds, hist)
        with open(out_dir("features", "raw") / "truth_params.json") as f:
            shifts = json.load(f)
        events["split"] = store.split.values
        ctx = ev.ReplayContext(cfg, device, users, skus, events, retr, esmm, scaler, shader, shifts)
        sim = ev.run_auction_simulation(ctx)

    with stage("9_latency_benchmark", timings):
        import subprocess
        subprocess.run([sys.executable, "-m", "src.api.flask_app", "--benchmark"], cwd=Path(__file__).resolve().parents[1], check=True)
        with open(out_dir("metrics") / "latency_benchmark.json") as f:
            lat = json.load(f)

    summary = {"timings_seconds": timings, "total_seconds": round(time.time() - t_all, 1), "gpu": info,
               "data": gen["stats"], "retrieval": {k: v for k, v in rmet.items() if k != "loss_curve"},
               "model_headline": {n: {"ctr_auc": m["ctr"]["auc"], "ctcvr_auc": m["ctcvr"]["auc"], "return_auc": m["return"]["auc"],
                                      "margin_mae": m["margin"]["mae"]} for n, m in metrics.items()},
               "auction": sim["summary"]["lift_B_vs_A"], "quick": args.quick}
    with open(out_dir("metrics") / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info("PIPELINE COMPLETE in %.1fs", summary["total_seconds"])
    print(json.dumps({"model_headline": summary["model_headline"], "auction_lift": summary["auction"],
                      "latency_profit_aware": lat["profit_aware"]}, indent=2))


if __name__ == "__main__":
    main()
