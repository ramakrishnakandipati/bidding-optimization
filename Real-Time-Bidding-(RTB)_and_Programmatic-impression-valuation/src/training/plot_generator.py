"""Evaluation & diagnostic plots -> output/plots/ (300 DPI)."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.inference.rtb_engine import PERSONAS, RTBEngine  # noqa: E402
from src.training.evaluate import ece  # noqa: E402
from src.utils.io_utils import ensure_output_dirs, load_json, out_dir, save_fig  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

SUB = "plots"
sns.set_theme(style="whitegrid", context="notebook")
C = {"A": "#8a8f98", "B": "#d9822b", "C": "#2a6fdb"}


def plot1() -> None:
    m = out_dir("metrics")
    h, s = pd.read_csv(m / "training_history.csv"), pd.read_csv(m / "shading_history.csv")
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    ax[0, 0].plot(h.epoch, h.train_loss, label="train"); ax[0, 0].plot(h.epoch, h.val_loss, label="val")
    ax[0, 0].set_title("Valuation: total multi-task loss"); ax[0, 0].legend()
    for k, lab in (("val_ctr", "pCTR (BCE)"), ("val_ctcvr", "pCTCVR (entire-space BCE)")):
        ax[0, 1].plot(h.epoch, h[k], label=lab)
    ax[0, 1].set_title("Validation: pCTR and pCTCVR losses"); ax[0, 1].legend()
    ax[1, 0].plot(h.epoch, h.val_value, color="#7a4fb5"); ax[1, 0].set_title("Validation: booking value (Huber on log V)")
    ax[1, 1].plot(s.epoch, s.train_nll, label="train"); ax[1, 1].plot(s.epoch, s.val_nll, label="val")
    ax[1, 1].set_title("Bid shader: censored NLL"); ax[1, 1].legend()
    for a in ax.ravel():
        a.set_xlabel("epoch")
    fig.tight_layout(); save_fig(fig, "01_training_validation_curves.png", SUB)


def plot2(p) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))
    series = [("pCTR", p["y_click"], p["pctr"], "#2a6fdb"), ("pCTCVR", p["y_conv"], p["pctcvr"], "#d9822b")]
    for name, y, s, col in series:
        fpr, tpr, _ = roc_curve(y, s); pr, rc, _ = precision_recall_curve(y, s)
        from sklearn.metrics import auc as _auc, average_precision_score as aps
        ax[0, 0].plot(fpr, tpr, color=col, label=f"{name} AUC={_auc(fpr, tpr):.3f}")
        ax[0, 1].plot(rc, pr, color=col, label=f"{name} AP={aps(y, s):.3f}")
    ax[0, 0].plot([0, 1], [0, 1], "k:", lw=1); ax[0, 0].set_title("ROC"); ax[0, 0].legend()
    ax[0, 0].set_xlabel("FPR"); ax[0, 0].set_ylabel("TPR")
    ax[0, 1].set_title("Precision-Recall"); ax[0, 1].legend(); ax[0, 1].set_xlabel("recall"); ax[0, 1].set_ylabel("precision")
    for a, (name, y, s, col) in zip((ax[1, 0], ax[1, 1]), series):
        fp, mp = calibration_curve(y, s, n_bins=8, strategy="quantile")
        a.plot(mp, fp, "o-", color=col); lim = max(mp.max(), fp.max()) * 1.1
        a.plot([0, lim], [0, lim], "k:", lw=1)
        a.set_title(f"Reliability: {name}  (ECE={ece(y, s):.4f})"); a.set_xlabel("mean predicted"); a.set_ylabel("observed rate")
    fig.tight_layout(); save_fig(fig, "02_pctr_pcvr_calibration_and_roc.png", SUB)


def plot3(eng: RTBEngine) -> None:
    M = eng.val_model.cross_interaction_matrix().cpu().numpy()
    sizes = eng.val_model.feature_slices()
    names = list(eng.meta["cat_features"]) + ["continuous"]
    edges = np.cumsum([0] + sizes)
    G = np.zeros((len(sizes), len(sizes)))
    for i in range(len(sizes)):
        for j in range(len(sizes)):
            G[i, j] = M[edges[i]:edges[i + 1], edges[j]:edges[j + 1]].mean()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(G, xticklabels=names, yticklabels=names, cmap="mako_r", ax=ax, cbar_kws={"label": "mean |V U^T| weight"})
    ax.set_title("DCNv2 learned cross-network feature interaction strength (avg over cross layers)")
    fig.tight_layout(); save_fig(fig, "03_dcnv2_cross_layer_importance.png", SUB)


def plot4(eng: RTBEngine) -> None:
    fig, ax = plt.subplots(2, 4, figsize=(20, 8), sharex="col")
    for k, (name, req) in enumerate(PERSONAS.items()):
        r = eng.score([req], reserve_floor=0.0, max_cpm_cap=1e6); a = r["arrays"]
        v, b, mu, sg = float(a["unshaded_cpm"][0]), float(a["shaded_bid_cpm"][0]), float(a["mu"][0]), float(a["sigma"][0])
        bb, Fb, S = eng.optimizer.curves(v, mu, sg, b_max=max(v * 1.4, float(a["p90"][0]) * 1.1))
        ax[0, k].plot(bb, Fb, color="#2a6fdb"); ax[0, k].axvline(v, color="#d9822b", ls="--", label=f"value v=${v:.1f}")
        ax[0, k].axvline(b, color="#1a9850", label=f"b*=${b:.1f}"); ax[0, k].set_title(name, fontsize=10)
        ax[0, k].legend(fontsize=8); ax[0, k].set_ylabel("F(b) = P(win)")
        ax[1, k].plot(bb, S, color="#1a9850"); ax[1, k].axvline(b, color="#1a9850"); ax[1, k].axvline(v, color="#d9822b", ls="--")
        ax[1, k].set_xlabel("bid (CPM $)"); ax[1, k].set_ylabel("surplus (v-b)F(b)")
    fig.suptitle("First-price bid shading: expected surplus & clearing CDF by persona", fontsize=14)
    fig.tight_layout(); save_fig(fig, "04_bid_shading_surplus_curves.png", SUB)


def plot5() -> None:
    d = load_json(out_dir("metrics") / "auction_counterfactual_comparison.json")["strategies"]
    names = {"A_static_segment": "A Static\nAudience", "B_unshaded_dcnv2": "B Unshaded\nDCNv2", "C_dcnv2_bid_shading": "C DCNv2 +\nShading"}
    cols = [C["A"], C["B"], C["C"]]
    panels = [("total_spend", "Total spend ($)"), ("win_rate", "Win rate"), ("realized_roas", "Realized ROAS (x)"), ("net_surplus", "Net advertiser surplus ($)")]
    fig, ax = plt.subplots(1, 4, figsize=(18, 5))
    for a, (k, t) in zip(ax, panels):
        vals = [d[s][k] for s in names]
        bars = a.bar(list(names.values()), vals, color=cols)
        a.set_title(t); a.bar_label(bars, fmt="%.2f", fontsize=9)
    fig.suptitle("Counterfactual first-price replay on held-out test impressions", fontsize=14)
    fig.tight_layout(); save_fig(fig, "05_auction_strategy_comparison.png", SUB)


def plot6() -> None:
    b = load_json(out_dir("metrics") / "gpu_latency_benchmarks.json")
    sla = b["sla_ms"]
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    bs = list(b["batches"])
    stages = ["feature_ms", "valuation_ms", "shading_ms"]
    bottom = np.zeros(len(bs))
    for st, col in zip(stages, ("#8a8f98", "#d9822b", "#2a6fdb")):
        v = np.array([b["batches"][x]["mean_stage_ms"][st] for x in bs])
        ax[0].bar(bs, v, bottom=bottom, label=st, color=col); bottom += v
    ax[0].axhline(sla, color="red", ls="--", label=f"{sla:.0f} ms SLA"); ax[0].set_yscale("log")
    ax[0].set_xlabel("batch size"); ax[0].set_ylabel("ms (mean)"); ax[0].set_title("E2E latency breakdown by stage"); ax[0].legend()
    x = [int(i) for i in bs]
    for k, col in (("p50_ms", "#2a6fdb"), ("p95_ms", "#d9822b"), ("p99_ms", "#c0392b")):
        ax[1].plot(x, [b["batches"][i][k] for i in bs], "o-", label=k[:3], color=col)
    ax[1].axhline(sla, color="red", ls="--", label="SLA"); ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("batch size"); ax[1].set_ylabel("latency (ms)"); ax[1].set_title("p50 / p95 / p99 vs 10 ms RTB SLA"); ax[1].legend()
    s = np.array(b["single_request_total_ms_samples"])
    ax[2].hist(s, bins=60, color="#2a6fdb"); ax[2].axvline(sla, color="red", ls="--", label="SLA")
    for q, ls in ((50, "-"), (99, ":")):
        ax[2].axvline(np.percentile(s, q), color="k", ls=ls, label=f"p{q}={np.percentile(s, q):.2f} ms")
    ax[2].set_title("Single-request E2E latency histogram"); ax[2].set_xlabel("ms"); ax[2].legend()
    fig.tight_layout(); save_fig(fig, "06_gpu_inference_latency_profile.png", SUB)


def main() -> None:
    ensure_output_dirs()
    log = get_logger("plots")
    eng = RTBEngine.get(); eng.warmup()
    p = dict(np.load(out_dir("metrics") / "test_predictions.npz"))
    plot1(); plot2(p); plot3(eng); plot4(eng); plot5(); plot6()
    log.info("saved 6 plots")


if __name__ == "__main__":
    main()
