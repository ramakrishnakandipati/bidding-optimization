"""High-resolution diagnostic plots -> output/plots/."""
from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from ..data.features import PUBLISHERS, encode_frame  # noqa: E402
from ..utils.gpu_utils import out_dir  # noqa: E402

sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)
PAL = {"esmm_raw": "#4C72B0", "esmm_calibrated": "#55A868", "xgb": "#DD8452", "naive": "#C44E52", "aware": "#2E7D5B"}
DPI = 160


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir("plots") / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_all_plots(report: dict, replay: dict, oe: dict, ecoa: dict, test: pd.DataFrame, engine) -> None:
    # 1 reliability
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (h, c) in zip(axes, report["reliability_curves"].items()):
        ax.plot([0, max(max(v["mean_pred"]) for v in c.values())], [0, max(max(v["mean_pred"]) for v in c.values())], "k--", lw=1, label="perfect")
        for k, v in c.items():
            ax.plot(v["mean_pred"], v["frac_pos"], "o-", color=PAL[k], label=k.replace("_", " "))
        ax.set_title(f"Reliability: p{h.upper()}")
        ax.set_xlabel("mean predicted"); ax.set_ylabel("observed frequency")
        ax.legend(fontsize=8)
    _save(fig, "calibration_curves.png")

    # 2 loss curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    h = pd.DataFrame(report["esmm_history"]); axes[0].plot(h["epoch"], h["train_loss"], label="train"); axes[0].plot(h["epoch"], h["val_loss"], label="val")
    axes[0].set_title("ESMM+DCNv2+PLE joint loss"); axes[0].legend()
    s = pd.DataFrame(report["shader_history"]); axes[1].plot(s["epoch"], s["train_nll"], label="train"); axes[1].plot(s["epoch"], s["val_nll"], label="val")
    axes[1].set_title("Censored log-normal NLL"); axes[1].legend()
    _save(fig, "training_curves.png")

    # 3 model comparison
    rows = []
    for m, k in (("ESMM (calibrated)", "esmm_calibrated"), ("XGBoost CUDA", "xgboost_cuda")):
        for hd in ("ctr", "cvr", "approval", "approved_per_impression"):
            rows.append({"model": m, "head": hd, "ROC-AUC": report[k][hd]["roc_auc"], "PR-AUC": report[k][hd]["pr_auc"]})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, met in zip(axes, ("ROC-AUC", "PR-AUC")):
        sns.barplot(data=df, x="head", y=met, hue="model", ax=ax, palette=[PAL["esmm_calibrated"], PAL["xgb"]])
        ax.set_title(met + " (held-out days, latent counterfactual labels)"); ax.tick_params(axis="x", rotation=15)
    _save(fig, "model_comparison.png")

    # 4 CPA trap: funnel per publisher (truth) vs predicted approval value
    cat, cont = encode_frame(test)
    s_ = engine.score(cat, cont)
    t = test.assign(p_ctr=s_["p_ctr"].float().cpu().numpy(), p_apr=s_["p_approval"].float().cpu().numpy(), ev=s_["ev_cpm"].float().cpu().numpy())
    g = t.groupby("publisher_category").agg(ctr=("click", "mean"), app=("application", "mean"), appr=("truth_approved", "mean"),
                                           pred_apr=("p_apr", "mean"), ev=("ev", "mean"), z=("truth_clearing_price_cpm", "median")).reindex(PUBLISHERS)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    (g[["ctr", "app", "appr"]] * 1000).plot.bar(ax=axes[0], color=["#8DA0CB", "#66C2A5", "#2E7D5B"]); axes[0].set_title("Funnel events per 1,000 impressions")
    axes[0].legend(["clicks", "applications", "approved cards"]); axes[0].tick_params(axis="x", rotation=25)
    x = np.arange(len(g)); axes[1].bar(x - .2, g["ev"], .4, label="gross EV (CPM)", color=PAL["aware"]); axes[1].bar(x + .2, g["z"], .4, label="median clearing price", color=PAL["naive"])
    axes[1].set_xticks(x); axes[1].set_xticklabels(g.index, rotation=25, ha="right"); axes[1].set_title("Approved value vs market price (CPM)"); axes[1].legend(); axes[1].set_yscale("log")
    axes[2].bar(x - .2, g["pred_apr"], .4, label="predicted pApproval", color=PAL["esmm_raw"]); axes[2].bar(x + .2, test.groupby("publisher_category")["eval_approval_latent"].mean().reindex(PUBLISHERS), .4, label="true approval", color="#999")
    axes[2].set_xticks(x); axes[2].set_xticklabels(g.index, rotation=25, ha="right"); axes[2].set_title("Approval rate by publisher"); axes[2].legend()
    _save(fig, "cpa_trap_funnel.png")

    # 5 bid-shading curves for three archetypes
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for pub, col in (("Travel_Rewards", "#2E7D5B"), ("Personal_Finance", "#4C72B0"), ("Cash_Advance_Subprime", "#C44E52")):
        i = int(np.argmax((t["publisher_category"] == pub).to_numpy() & (t["click"].to_numpy() >= 0)))
        c = engine.curve(float(t["ev"].iloc[i]), float(s_["mu"][i]), float(s_["sigma"][i]))
        sur = np.array(c["surplus_cpm"]); b = np.array(c["bid_cpm"])
        ax.plot(b, sur, color=col, label=f"{pub} (EV ${c['ev_cpm']:.0f})"); ax.scatter([b[sur.argmax()]], [sur.max()], color=col, zorder=5)
    ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("bid (CPM, $)"); ax.set_ylabel("expected surplus (CPM, $)"); ax.set_title("Surplus-maximising shading, b*(x) marked"); ax.legend()
    _save(fig, "bid_shading_curves.png")

    # 6 OE heatmap-style bars
    o = pd.DataFrame(oe["table"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, dim in zip(axes, ("publisher", "ssp")):
        d = o[o["dimension"] == dim]
        ax.bar(d["key"], d["oe_ratio"], color=["#C44E52" if v < .65 else "#2E7D5B" for v in d["oe_ratio"].fillna(1)])
        ax.axhline(.65, ls="--", c="k"); ax.set_title(f"Observed / Expected approvals by {dim}"); ax.tick_params(axis="x", rotation=25)
    _save(fig, "oe_ratio.png")

    # 7 AIR
    sel = ecoa["selection_parity"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(list(sel["air"]), list(sel["air"].values()), color=["#2E7D5B" if v >= .8 else "#C44E52" for v in sel["air"].values()])
    ax.axhline(.8, ls="--", c="k"); ax.set_ylim(0, 1.1); ax.set_title("Adverse Impact Ratio by shadow cohort (audit-only)")
    _save(fig, "ecoa_air.png")

    # 8 replay
    n, a = replay["naive_cpa"], replay["approval_aware"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (k, ttl) in zip(axes[:2], (("spend_usd", "Spend ($)"), ("approved_cards", "Approved cards"))):
        ax.bar(["Naive CPA", "Approval-aware"], [n[k], a[k]], color=[PAL["naive"], PAL["aware"]]); ax.set_title(ttl)
    ax = axes[2]; x = np.arange(len(PUBLISHERS))
    ax.bar(x - .2, [replay["naive_by_publisher"].get(p, {}).get("spend_usd", 0) for p in PUBLISHERS], .4, color=PAL["naive"], label="naive")
    ax.bar(x + .2, [replay["aware_by_publisher"].get(p, {}).get("spend_usd", 0) for p in PUBLISHERS], .4, color=PAL["aware"], label="aware")
    ax.set_xticks(x); ax.set_xticklabels(PUBLISHERS, rotation=25, ha="right"); ax.set_title("Spend by publisher ($)"); ax.legend()
    _save(fig, "replay_comparison.png")

    # 9 PID
    p = pd.DataFrame(replay["pid_trace"])
    fig, ax = plt.subplots(figsize=(9, 4.5)); ax.plot(p["hour"], p["spend_usd"], label="actual spend"); ax.plot(p["hour"], p["planned_usd"], "--", label="plan")
    ax2 = ax.twinx(); ax2.plot(p["hour"], p["lambda"], color="#C44E52", label="lambda"); ax2.set_ylabel("lambda_t"); ax.set_title("PID pacing: spend vs plan and shadow multiplier"); ax.legend(loc="upper left")
    _save(fig, "pid_pacing.png")

    # 10 delayed-feedback ablation
    ab = pd.DataFrame(report["delayed_feedback_ablation"]["variants"]).T.reset_index().rename(columns={"index": "variant"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    sns.barplot(data=ab, y="variant", x="roc_auc", ax=axes[0], color=PAL["esmm_raw"]); axes[0].set_title("pApproval ROC-AUC"); axes[0].set_xlim(.4, 1)
    sns.barplot(data=ab, y="variant", x="funnel_weighted_bias_pct", ax=axes[1], color=PAL["naive"]); axes[1].set_title("pApproval bias vs truth (%)"); axes[1].axvline(0, c="k")
    _save(fig, "delayed_feedback_ablation.png")
