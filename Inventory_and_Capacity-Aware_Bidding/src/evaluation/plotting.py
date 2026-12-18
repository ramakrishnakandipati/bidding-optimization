"""High-resolution diagnostic and business-impact plots -> output/plots/."""
from __future__ import annotations
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

from ..utils.gpu_utils import OUT
from ..utils.logger import get_logger
from ..optimizer.scenarios import scenario_frame, grid_frame
from ..data.synthetic_generator import true_cvr_logit

log = get_logger("plots")
C = {"blue": "#2a6fbb", "orange": "#e8833a", "green": "#2f9e6e", "gray": "#8a8f98", "red": "#c8453b", "ink": "#222a35"}
DPI = 200


def _style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": C["gray"],
                         "axes.labelcolor": C["ink"], "text.color": C["ink"], "axes.titleweight": "bold", "figure.facecolor": "white"})


def _save(fig, name):
    p = OUT / "plots" / name; p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig); log.info("saved %s", p); return p


def shadow_price_surface(bidder, ratio=1.0, cap=100):
    loads = np.linspace(0, 1, 41); days = np.arange(0, 91, 3)
    g = grid_frame(loads, days, capacity=cap, demand_ratio=ratio)
    r = bidder.score_batch(g); Z = r["shadow_price"].values.reshape(len(days), len(loads))
    L, T = np.meshgrid(loads, days)
    fig = plt.figure(figsize=(14, 5.6)); _style()
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(L * 100, T, Z, cmap="viridis", linewidth=0, antialiased=True, alpha=0.95)
    ax.set_xlabel("Load factor (%)"); ax.set_ylabel("Days to expiration"); ax.set_zlabel("Shadow price λ ($)"); ax.view_init(28, -125)
    ax.set_title("Shadow price surface λ(load, days)")
    ax2 = fig.add_subplot(1, 2, 2)
    im = ax2.pcolormesh(L * 100, T, Z, cmap="viridis", shading="auto")
    ax2.contour(L * 100, T, r["sellout_prob"].values.reshape(Z.shape), levels=[0.5, 0.85], colors=["white", C["orange"]], linewidths=1.5)
    ax2.set_xlabel("Load factor (%)"); ax2.set_ylabel("Days to expiration"); ax2.invert_yaxis()
    ax2.set_title("λ heatmap (contours: P(sellout)=0.5 white, 0.85 orange)"); fig.colorbar(im, ax=ax2, label="λ ($ per unit)")
    fig.suptitle(f"Opportunity cost of selling a paid unit (capacity {cap}, demand ratio {ratio}, unit margin $80)", y=1.02)
    return _save(fig, "shadow_price_surface.png")


def price_parity_pcvr_curve(bidder):
    gaps = np.linspace(-0.10, 0.15, 101); _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (ttl, days, load) in zip(axes, [("Distressed (7 days out, 35% sold)", 7, 0.35), ("Normal (45 days out, 20% sold)", 45, 0.20)]):
        f = scenario_frame(capacity=100, load_factor=load, days=days, demand_ratio=0.8, gap=gaps)
        r = bidder.score_batch(f)
        truth = 1 / (1 + np.exp(-true_cvr_logit(gaps, f.load_factor.values, days, f.remaining_units.values, 1.0)))
        ax.plot(gaps * 100, truth, color=C["gray"], ls="--", lw=1.8, label="Ground truth")
        ax.plot(gaps * 100, r["pcvr_xgb"], color=C["blue"], lw=1.6, label="XGBoost (GPU, monotone)")
        ax.plot(gaps * 100, r["pcvr_net"], color=C["green"], lw=1.6, label="Monotone NN")
        ax.plot(gaps * 100, r["adj_pcvr"], color=C["orange"], lw=2.4, label="Blended adj. pCVR")
        ax.axvline(0, color=C["gray"], lw=0.8); ax.axvline(3, color=C["red"], lw=0.8, ls=":")
        ax.text(3.2, ax.get_ylim()[1] * 0.92, "3% parity-loss limit", color=C["red"], fontsize=8)
        ax.set_xlabel("Price gap vs lowest competitor (%)  (+ = we are more expensive)"); ax.set_ylabel("Conversion rate per click"); ax.set_title(ttl)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Conversion collapses when undercut — and decays strictly with the price gap", y=1.02)
    return _save(fig, "price_parity_pcvr_curve.png")


def policy_comparison(bt):
    pol = ["Static_ROAS_Bidder", "Heuristic_Rule_Bidder", "GPU_Capacity_Aware_Bidder"]; short = ["Static ROAS", "Heuristic rules", "Capacity-aware"]
    cols = [C["gray"], C["blue"], C["orange"]]; _style()
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    specs = [("incremental_net_margin", "Incremental net margin ($)"), ("wasted_spend", "Wasted spend ($)"),
             ("spend", "Total ad spend ($)"), ("revpam", "Net margin per available unit ($)")]
    for ax, (k, ttl) in zip(axes, specs):
        e = [bt[p]["expected"][k] for p in pol]; r = [bt[p]["realized"][k] for p in pol]
        bars = ax.bar(short, e, color=cols, width=0.62)
        ax.scatter(range(3), r, color=C["ink"], zorder=5, s=22, label="realized replay")
        for b_, v in zip(bars, e):
            ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:,.0f}" if abs(v) > 50 else f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
        ax.axhline(0, color=C["gray"], lw=0.8); ax.set_title(ttl); ax.tick_params(axis="x", labelsize=8, rotation=12)
    axes[0].legend(frameon=False, fontsize=8)
    u = bt["uplift_vs_static"]
    fig.suptitle(f"Counterfactual replay on held-out dates: +${u['incremental_net_margin_delta']:,.0f} incremental margin, "
                 f"{u['wasted_spend_reduction_pct']:.0f}% less wasted spend vs Static ROAS", y=1.03)
    return _save(fig, "policy_comparison_net_margin.png")


def bid_multiplier_heatmap(bidder, days=10):
    loads = np.linspace(0.05, 0.99, 30); gaps = np.linspace(-0.08, 0.10, 37); _style()
    L, G = np.meshgrid(loads, gaps)
    f = scenario_frame(capacity=100, load_factor=L.ravel(), days=days, demand_ratio=0.9, gap=G.ravel())
    r = bidder.score_batch(f); Z = r["bid_modifier_pct"].values.reshape(L.shape)
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.pcolormesh(L * 100, G * 100, np.clip(Z, -100, 100), cmap="RdBu", vmin=-100, vmax=100, shading="auto")
    acts = r["action"].values.reshape(L.shape)
    for a_, c_, ls in (("THROTTLE_CAPACITY_FULL", "black", "-"), ("SUPPRESS_PRICE_DISADVANTAGE", C["red"], "--"), ("BOOST_DISTRESSED_INVENTORY", C["green"], "-.")):
        ax.contour(L * 100, G * 100, (acts == a_).astype(float), levels=[0.5], colors=c_, linestyles=ls, linewidths=1.6)
    ax.plot([], [], color="black", label="THROTTLE_CAPACITY_FULL"); ax.plot([], [], color=C["red"], ls="--", label="SUPPRESS_PRICE_DISADVANTAGE")
    ax.plot([], [], color=C["green"], ls="-.", label="BOOST_DISTRESSED_INVENTORY"); ax.legend(frameon=True, fontsize=8, loc="upper left")
    ax.set_xlabel("Occupancy / load factor (%)"); ax.set_ylabel("Price gap vs lowest competitor (%)"); ax.set_title(f"Optimal bid modifier vs Static ROAS ({days} days to expiration)")
    fig.colorbar(im, label="Bid modifier (%) relative to static ROAS bid"); return _save(fig, "bid_multiplier_heatmap.png")


def calibration_plot(model_metrics):
    _style(); fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, k, t in zip(axes, ["pctr", "pcvr"], ["pCTR (XGBoost GPU)", "pCVR | click (XGBoost GPU)"]):
        c = model_metrics[k]["calibration"]; p = [x["pred"] for x in c]; o = [x["obs"] for x in c]
        ax.plot([0, max(p + o)], [0, max(p + o)], color=C["gray"], ls="--"); ax.plot(p, o, "o-", color=C["blue"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Observed"); ax.set_title(f"{t}  ECE={model_metrics[k]['ece']:.3f}  AUC={model_metrics[k]['roc_auc']:.3f}")
    return _save(fig, "calibration_curves.png")


def make_all(bidder, bt, model_metrics):
    return [shadow_price_surface(bidder), price_parity_pcvr_curve(bidder), policy_comparison(bt), bid_multiplier_heatmap(bidder), calibration_plot(model_metrics)]
