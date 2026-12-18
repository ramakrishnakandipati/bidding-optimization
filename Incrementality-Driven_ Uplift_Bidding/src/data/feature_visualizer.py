"""Automated EDA charts -> output/feature_visualizations/ (300 DPI)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .ghost_ad_generator import FEATURES, QUADRANTS, load_splits
from ..utils.config import load_config, out_dir
from ..utils.logger import get_logger

PALETTE = {"SURE_THING": "#1f77b4", "PERSUADABLE": "#2ca02c", "LOST_CAUSE": "#7f7f7f", "SLEEPING_DOG": "#d62728"}


def smd(df, cols, tcol="treatment"):
    a, b = df[df[tcol] == 1], df[df[tcol] == 0]
    out = {}
    for c in cols:
        sp = np.sqrt((a[c].var() + b[c].var()) / 2) or 1.0
        out[c] = (a[c].mean() - b[c].mean()) / sp
    return out


def run(cfg=None, df=None, out=None):
    cfg = cfg or load_config()
    log = get_logger("viz")
    d = out or out_dir(cfg, "viz")
    if df is None:
        s = load_splits(cfg)
        import pandas as pd
        df = pd.concat([s["train"], s["val"], s["test"]], ignore_index=True)
    plot_df = df.sample(min(len(df), 40000), random_state=0)
    paths = []

    fig, ax = plt.subplots(figsize=(9, 6))
    for q in QUADRANTS:
        g = plot_df[plot_df.quadrant == q]
        ax.scatter(g.p0_true, g.tau_true, s=5, alpha=.35, c=PALETTE[q], label=q.replace("_", " ").title())
    ax.axhline(0, c="k", lw=.8); ax.axvline(.25, c="k", ls="--", lw=.8)
    ax.set_xlabel("Baseline organic conversion p0 (ground truth)")
    ax.set_ylabel("True uplift τ")
    ax.set_title("Behavioural quadrants: baseline vs. incremental effect")
    ax.legend(markerscale=4)
    p = d / "quadrant_ground_truth_scatter.png"; fig.tight_layout(); fig.savefig(p, dpi=300); plt.close(fig); paths.append(p)

    cols = ["days_since_last_visit", "cart_abandonment_value", "prior_orders_90d", "ad_impressions_7d"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for j, c in enumerate(cols):
        hi = plot_df[c].quantile(.99)
        for q in QUADRANTS:
            g = plot_df[(plot_df.quadrant == q) & (plot_df[c] <= hi)]
            if g[c].nunique() > 1:
                sns.kdeplot(g[c], ax=axes[0, j], color=PALETTE[q], label=q, fill=True, alpha=.15, warn_singular=False, bw_adjust=1.5)
        axes[0, j].set_title(c); axes[0, j].set_xlabel("")
        sns.boxplot(data=plot_df[plot_df[c] <= hi], x="quadrant", y=c, order=QUADRANTS, palette=PALETTE,
                    ax=axes[1, j], fliersize=1, hue="quadrant", legend=False)
        axes[1, j].set_xlabel(""); axes[1, j].tick_params(axis="x", rotation=30)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Feature distributions by behavioural quadrant", fontsize=14)
    p = d / "feature_distributions_by_quadrant.png"; fig.tight_layout(); fig.savefig(p, dpi=300); plt.close(fig); paths.append(p)

    s = smd(df, FEATURES)
    items = sorted(s.items(), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter([v for _, v in items], range(len(items)), c="#1f77b4", zorder=3)
    ax.axvline(0, c="k", lw=.8); ax.axvline(.1, c="r", ls="--", lw=.8); ax.axvline(-.1, c="r", ls="--", lw=.8)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _ in items])
    ax.set_xlim(-.25, .25); ax.set_xlabel("Standardized mean difference (T=1 vs Ghost-Ad T=0)")
    ax.set_title("Covariate balance (Love plot): |SMD| < 0.1 = balanced"); ax.grid(alpha=.3)
    p = d / "treatment_control_balance_smd.png"; fig.tight_layout(); fig.savefig(p, dpi=300); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df[FEATURES].corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 6}, ax=ax)
    ax.set_title("Correlation: intent, fatigue and auction features")
    p = d / "feature_correlation_heatmap.png"; fig.tight_layout(); fig.savefig(p, dpi=300); plt.close(fig); paths.append(p)

    for p in paths:
        log.info(f"Saved {p}")
    return paths
