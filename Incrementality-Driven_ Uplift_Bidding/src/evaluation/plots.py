"""High-resolution evaluation charts -> output/plots/."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .uplift_metrics import qini_curve, decile_table

COL = {"x_learner": "#1f77b4", "dr_learner": "#ff7f0e", "dragonnet": "#2ca02c"}
LABEL = {"x_learner": "GPU X-Learner", "dr_learner": "GPU DR-Learner", "dragonnet": "CUDA DragonNet"}


def training_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (k, title) in zip(axes, [("total", "Total loss"), ("outcome", "Outcome loss (BCE)"),
                                      ("targeted", "Targeted regularization loss")]):
        ax.plot(ep, [h[f"train_{k}"] for h in history], label="train", c="#1f77b4")
        ax.plot(ep, [h[f"val_{k}"] for h in history], label="val", c="#d62728")
        ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=.3); ax.legend()
    fig.suptitle("CUDA DragonNet training history")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def qini_plot(taus, df, path):
    t, y = df.treatment.values, df.converted.values
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, tau in taus.items():
        x, q = qini_curve(tau, t, y)
        ax.plot(x * 100, q, label=LABEL[name], c=COL[name], lw=2)
    x, q = qini_curve(df.tau_true.values, t, y)
    ax.plot(x * 100, q, label="Oracle (true τ)", c="k", ls=":", lw=1.5)
    ax.plot([0, 100], [0, q[-1]], "--", c="gray", label="Random targeting")
    ax.set_xlabel("% of population targeted"); ax.set_ylabel("Cumulative incremental conversions")
    ax.set_title("Qini uplift curves (test set)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def decile_bar(dt, path, model_label):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(dt)); w = .38
    ax.bar(x - w / 2, dt.predicted_uplift, w, label="Predicted τ̂ (calibrated)", color="#2ca02c")
    ax.bar(x + w / 2, dt.observed_uplift, w, label="Observed (Y|T=1 − Y|T=0)", color="#7f7f7f")
    ax.axhline(0, c="k", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(dt.decile); ax.set_xlabel("Decile (1 = highest predicted uplift)")
    ax.set_ylabel("Uplift"); ax.set_title(f"Decile calibration — {model_label}"); ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def policy_plot(report, path):
    pol = report["policies"]
    names = ["Standard\npCVR", "Raw\nUplift", "Quadrant-Aware\nUplift"]
    cols = ["#7f7f7f", "#ff7f0e", "#2ca02c"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(names, [p["iROAS"] for p in pol], color=cols)
    axes[0].set_title("Incremental ROAS (higher is better)"); axes[0].set_ylabel("iROAS")
    axes[1].bar(names, [p["pct_budget_wasted_on_sure_things"] for p in pol], color=cols)
    axes[1].set_title("% of spend wasted on Sure Things (lower is better)"); axes[1].set_ylabel("%")
    for ax in axes:
        ax.grid(alpha=.3, axis="y")
        for r in ax.patches:
            ax.annotate(f"{r.get_height():.2f}", (r.get_x() + r.get_width() / 2, r.get_height()), ha="center", va="bottom")
    fig.suptitle(f"Budget ${report['budget']:,.0f} counterfactual replay")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def feature_importance(booster_model, features, path, top=15):
    sc = booster_model.get_booster().get_score(importance_type="gain")
    names = {f"f{i}": f for i, f in enumerate(features)}
    items = sorted(((names.get(k, k), v) for k, v in sc.items()), key=lambda kv: kv[1])[-top:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#1f77b4")
    ax.set_xlabel("Gain"); ax.set_title("Drivers of treatment-effect heterogeneity τ(x) (DR-Learner, XGBoost CUDA)")
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
