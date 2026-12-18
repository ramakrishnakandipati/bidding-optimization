"""Master orchestrator: hardware check -> data -> train (shadow, XGB, monotone NN) -> backtest -> plots -> metrics."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

from src.utils.gpu_utils import OUT, load_config, ensure_dirs, gpu_info, set_seed, get_device
from src.utils.logger import get_logger
from src.data.synthetic_generator import generate
from src.models.demand_shadow_price import ShadowPriceEngine
from src.models.parity_pcvr_xgb import ParityXGB
from src.models.monotonicity_net import MonotoneCVR
from src.optimizer.capacity_bidder import CapacityBidder
from src.evaluation.counterfactual_sim import run_backtest
from src.evaluation import plotting
from src.evaluation.flows import build_flows
from src.evaluation.model_flow_comparison import build_model_flow_comparison

log = get_logger("pipeline")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true", help="small smoke-test run")
    args = ap.parse_args()
    t0 = time.time(); cfg = load_config(); ensure_dirs(); set_seed(cfg["seed"])
    if args.quick:
        cfg["data"].update(n_items=60, n_days=40); cfg["shadow"]["epochs"] = 8; cfg["monotone_net"]["epochs"] = 10; cfg["xgb"]["n_estimators"] = 80
    hw = gpu_info(); log.info("HARDWARE: %s", json.dumps(hw))
    if hw["device"] != "cuda": log.warning("CUDA unavailable -> running everything on CPU")

    log.info("== 1/5 synthetic data =="); df = generate(cfg)
    tr, va = df[df.split == "train"], df[df.split == "val"]

    log.info("== 2/5 train shadow-price demand net (PyTorch, %s) ==", get_device()); ts = time.time()
    shadow = ShadowPriceEngine(cfg); m_shadow = shadow.fit(tr, va); shadow.save(); t_shadow = time.time() - ts
    log.info("== 3/5 train XGBoost pCTR/pCVR (device=%s) ==", ParityXGB(cfg).device); ts = time.time()
    xg = ParityXGB(cfg); m_xgb = xg.fit(tr, va); xg.save(); t_xgb = time.time() - ts
    log.info("== 4/5 train monotone pCVR net =="); ts = time.time()
    mono = MonotoneCVR(cfg); m_mono = mono.fit(tr, va); mono.save(); t_mono = time.time() - ts

    mm = {"hardware": hw, "dataset": {"rows": len(df), "train": len(tr), "val": len(va), "test": int((df.split == "test").sum()),
                                      "items": int(df.item_id.nunique()), "dates": int(df.expiry_date_idx.nunique())},
          "pctr_xgb": m_xgb["pctr"], "pcvr_xgb": m_xgb["pcvr"], "monotone_pcvr_net": m_mono, "shadow_price_demand_net": m_shadow,
          "train_seconds": {"shadow": round(t_shadow, 2), "xgb": round(t_xgb, 2), "monotone": round(t_mono, 2)}}
    mm["pctr"], mm["pcvr"] = m_xgb["pctr"], m_xgb["pcvr"]

    log.info("== 5/5 backtest + plots ==")
    bidder = CapacityBidder(cfg, shadow, xg, mono); bt = run_backtest(df, bidder, cfg)
    # latency / throughput benchmark
    item = dict(total_capacity=100, remaining_units=40, days_to_expiration=12, organic_demand_forecast=25, unit_net_margin=80,
                self_price=200, lowest_competitor_price=198)
    for _ in range(20): bidder.score_single(item)
    lat = []
    for _ in range(300):
        s = time.perf_counter(); bidder.score_single(item); lat.append((time.perf_counter() - s) * 1e3)
    big = df.sample(50000, replace=True, random_state=1); bidder.score_batch(big)
    s = time.perf_counter(); bidder.score_batch(big); tb = time.perf_counter() - s
    mm["serving"] = {"single_ms_p50": float(np.percentile(lat, 50)), "single_ms_p95": float(np.percentile(lat, 95)),
                     "batch_50k_seconds": tb, "batch_items_per_sec": 50000 / tb, "batch_device": str(bidder.device)}
    (OUT / "metrics" / "model_metrics.json").write_text(json.dumps(mm, indent=2))
    plotting.make_all(bidder, bt, m_xgb)
    log.info("== 6/6 end-to-end flows (5 flows x 2 examples) =="); fr = build_flows(cfg, bidder, df)
    build_model_flow_comparison(cfg, bidder, df)
    u = bt["uplift_vs_static"]
    log.info("RESULT incremental net margin vs Static ROAS: %+.0f | wasted spend -%.1f%% | single p50 %.2f ms | 50k batch %.3fs",
             u["incremental_net_margin_delta"], u["wasted_spend_reduction_pct"], mm["serving"]["single_ms_p50"], tb)
    log.info("flows: %d/%d stage checks passed", fr["overall"]["checks_passed"], fr["overall"]["checks_total"])
    log.info("pipeline finished in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
