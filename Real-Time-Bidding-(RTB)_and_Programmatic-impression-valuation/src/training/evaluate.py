"""Offline evaluation: valuation metrics, shading metrics, counterfactual replay, GPU latency benchmarks."""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.inference.rtb_engine import DEFAULT_REQUEST, RTBEngine  # noqa: E402
from src.models.bid_shader import censored_nll, norm_cdf  # noqa: E402
from src.training.common import load_frame, load_meta, split_tensors  # noqa: E402
from src.utils.gpu_utils import get_device, gpu_telemetry  # noqa: E402
from src.utils.io_utils import ensure_output_dirs, out_dir, save_json  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def binary_metrics(y, p) -> dict[str, float]:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {"auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "logloss": float(log_loss(y, p, labels=[0, 1])), "ece": ece(y, p), "base_rate": float(y.mean()), "n": int(len(y))}


@torch.no_grad()
def predict_test(eng: RTBEngine, data, bs: int = 8192) -> dict[str, np.ndarray]:
    parts: dict[str, list] = {k: [] for k in ("pctr", "pcvr", "pctcvr", "value", "mu", "sigma")}
    for i in range(0, len(data), bs):
        idx = torch.arange(i, min(i + bs, len(data)), device=data.cat.device)
        cat, cont, _ = data.batch(idx)
        o = eng.val_model(cat, cont)
        mu, sg = eng.shader_model(cat, cont)
        for k, t in zip(parts, (o.pctr, o.pcvr, o.pctcvr, o.value, mu, sg)):
            parts[k].append(t.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in parts.items()}


def shading_metrics(eng: RTBEngine, data, test_df: pd.DataFrame, train_data, pred) -> dict:
    y = {k: v.cpu() for k, v in data.y.items()}
    mu, sg = torch.tensor(pred["mu"]), torch.tensor(pred["sigma"])
    nll = float(censored_nll(mu, sg, y["won"], y["price"], y["censor"], y["signal"]))
    # context-free log-normal baseline fitted by censored MLE on train
    ty = {k: v.cpu() for k, v in train_data.y.items()}
    m = torch.tensor(2.0, requires_grad=True); s = torch.tensor(-1.0, requires_grad=True)
    opt = torch.optim.Adam([m, s], lr=0.05)
    n = len(ty["won"])
    for _ in range(300):
        opt.zero_grad()
        l = censored_nll(m.expand(n), s.exp().expand(n), ty["won"], ty["price"], ty["censor"], ty["signal"])
        l.backward(); opt.step()
    nb = len(y["won"])
    base_nll = float(censored_nll(m.detach().expand(nb), s.exp().detach().expand(nb), y["won"], y["price"], y["censor"], y["signal"]))
    # win-probability calibration at the historical bid, ground truth is the realised win flag
    pw = norm_cdf((torch.log(y["censor"].clamp_min(1e-6)) - mu) / sg).numpy()
    won = y["won"].numpy()
    # PIT of true (latent) clearing price: should be ~U(0,1) if the distribution is calibrated
    pit = norm_cdf((torch.log(torch.tensor(test_df.gt_clearing_price.to_numpy(), dtype=torch.float32)) - mu) / sg).numpy()
    cover80 = float(((pit > 0.1) & (pit < 0.9)).mean())
    return {"censored_nll_model": nll, "censored_nll_context_free_baseline": base_nll, "nll_improvement": base_nll - nll,
            "win_prob_ece_at_hist_bid": ece(won, pw), "win_prob_auc": float(roc_auc_score(won, pw)),
            "p10_p90_coverage_of_true_price": cover80, "pit_mean": float(pit.mean()),
            "mean_predicted_sigma": float(sg.mean())}


def latency_benchmark(eng: RTBEngine) -> dict:
    from src.models.bid_shader import GPUSurplusOptimizer
    res: dict = {"gpu": gpu_telemetry(), "sla_ms": eng.cfg["sla"]["e2e_ms"], "cuda_graphs": bool(getattr(eng, "graphs", None)), "batches": {}}
    eng.warmup()
    for B in (1, 100, 500, 1000, 2500, 5000):
        reps = 1000 if B == 1 else 60
        tr = {k: [] for k in ("feature_ms", "valuation_ms", "shading_ms", "total_ms")}
        for _ in range(reps):
            r = eng.score([DEFAULT_REQUEST] * B)
            for k in tr:
                tr[k].append(r["latency_ms"][k])
        tot = np.array(tr["total_ms"])
        res["batches"][str(B)] = {
            "p50_ms": float(np.percentile(tot, 50)), "p95_ms": float(np.percentile(tot, 95)), "p99_ms": float(np.percentile(tot, 99)),
            "mean_stage_ms": {k: float(np.mean(v)) for k, v in tr.items() if k != "total_ms"},
            "throughput_imps_per_sec": float(B / (np.mean(tot) / 1000.0)), "reps": reps}
        if B == 1:
            res["single_request_total_ms_samples"] = [float(x) for x in tot[:1000]]
    # isolated batched surplus-optimizer benchmark
    opt, dev = GPUSurplusOptimizer(eng.cfg["shading"]["grid_size"]), eng.device
    v = torch.rand(1000, device=dev) * 30 + 2; mu = torch.log(v * 0.6); sg = torch.full((1000,), 0.3, device=dev)
    for _ in range(10):
        opt.shade(v, mu, sg)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(100):
        t = time.perf_counter(); opt.shade(v, mu, sg)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    res["surplus_optimizer_1000_bids_ms"] = {"p50": float(np.percentile(ts, 50)), "p99": float(np.percentile(ts, 99)), "target_ms": eng.cfg["sla"]["batch_shading_ms"]}
    res["gpu_after"] = gpu_telemetry()
    return res


def main() -> None:
    ensure_output_dirs()
    log = get_logger("evaluate", "evaluation_audit.log")
    dev = get_device(); meta = load_meta()
    df, data = split_tensors(meta, dev)
    test_df = df[df.split == "test"].reset_index(drop=True)
    eng = RTBEngine.get()
    pred = predict_test(eng, data["test"])
    y_click, y_conv = test_df.click.to_numpy(), test_df.converted.to_numpy()
    clicked = y_click == 1
    val = {
        "pctr": binary_metrics(y_click, pred["pctr"]),
        "pctcvr": binary_metrics(y_conv, pred["pctcvr"]),
        "pcvr_given_click": binary_metrics(y_conv[clicked], pred["pcvr"][clicked]),
        "value_log_mae_on_converted": float(np.abs(np.log(pred["value"][y_conv == 1]) - np.log(test_df.booking_value[y_conv == 1])).mean()),
        "esmm_vs_ground_truth": {
            "pcvr_corr_entire_space": float(np.corrcoef(pred["pcvr"], test_df.gt_pcvr)[0, 1]),
            "pcvr_corr_clicked_only": float(np.corrcoef(pred["pcvr"][clicked], test_df.gt_pcvr[clicked])[0, 1]),
            "pcvr_rmse_entire_space": float(np.sqrt(np.mean((pred["pcvr"] - test_df.gt_pcvr) ** 2))),
            "pctr_corr_vs_truth": float(np.corrcoef(pred["pctr"], test_df.gt_pctr)[0, 1])},
        "n_test": int(len(test_df))}
    save_json(val, out_dir("metrics") / "valuation_metrics.json")
    log.info("valuation: %s", {k: v for k, v in val.items() if k in ("pctr", "pctcvr")})
    shd = shading_metrics(eng, data["test"], test_df, data["train"], pred)
    save_json(shd, out_dir("metrics") / "shading_metrics.json")
    log.info("shading: %s", shd)
    sim = eng.simulate_auction(n=len(test_df), seed=0)
    save_json(sim, out_dir("metrics") / "auction_counterfactual_comparison.json")
    log.info("replay: %s", sim["strategies"])
    bench = latency_benchmark(eng)
    save_json(bench, out_dir("metrics") / "gpu_latency_benchmarks.json")
    log.info("latency single p50/p99: %.3f/%.3f ms", bench["batches"]["1"]["p50_ms"], bench["batches"]["1"]["p99_ms"])
    np.savez_compressed(out_dir("metrics") / "test_predictions.npz", y_click=y_click, y_conv=y_conv, **pred,
                        gt_pcvr=test_df.gt_pcvr.to_numpy(), gt_pctr=test_df.gt_pctr.to_numpy())


if __name__ == "__main__":
    main()
