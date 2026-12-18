"""Charts + screenshot crops for the deck -> presentation/assets (all numbers from output/metrics/*.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
A = Path(__file__).resolve().parent / "assets"
A.mkdir(exist_ok=True)
for f in ("calibri.ttf", "calibrib.ttf"):
    font_manager.fontManager.addfont(f"C:/Windows/Fonts/{f}")
plt.rcParams.update({"font.family": "Calibri", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8f98", "axes.labelcolor": "#33414f", "xtick.color": "#33414f", "ytick.color": "#33414f",
                     "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlesize": 14})
NAVY, TEAL, AMBER, RED, GREEN, GRAY = "#0B2239", "#0E7C86", "#F2A541", "#D1495B", "#1F9D6B", "#8a8f98"
MC = {"x_learner": "#2a6fdb", "dr_learner": "#e08a1e", "dragonnet": "#0E7C86"}
ML = {"x_learner": "X-Learner (GPU)", "dr_learner": "DR-Learner (GPU)", "dragonnet": "DragonNet (CUDA)"}
J = lambda n: json.loads((ROOT / "output/metrics" / n).read_text(encoding="utf-8"))  # noqa: E731
comp, pol, mfc, fl = J("model_comparison.json"), J("policy_simulation_report.json"), J("model_flow_comparison.json"), J("flow_report.json")
M = list(comp["models"])


def save(fig, name):
    fig.savefig(A / name, facecolor="white")
    plt.close(fig)


def bars(ax, groups, series, labels, colors, fmt="{:.3f}", ylabel=None, title=None):
    n = len(series); w = 0.8 / n; x = np.arange(len(groups))
    for i, (s, vals) in enumerate(series.items()):
        b = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=labels[s], color=colors[s])
        for r, v in zip(b, vals):
            ax.annotate(fmt.format(v), (r.get_x() + r.get_width() / 2, r.get_height() if v >= 0 else 0), ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.axhline(0, c="#444", lw=.6)
    if ylabel: ax.set_ylabel(ylabel)
    if title: ax.set_title(title)


# 1. ranking metrics per model
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (k, t, f) in zip(axes, [("qini_coefficient", "Qini coefficient", "{:.4f}"), ("uplift_at_10", "Uplift@10%", "{:.3f}"),
                                ("ece_calibrated", "ECE after calibration (lower=better)", "{:.4f}"), ("corr_with_true_tau", "Corr(τ̂, true τ)", "{:.2f}")]):
    ax.bar([ML[m].split(" ")[0] for m in M], [comp["models"][m][k] for m in M], color=[MC[m] for m in M])
    for i, m in enumerate(M):
        ax.annotate(f.format(comp["models"][m][k]), (i, comp["models"][m][k]), ha="center", va="bottom", fontsize=10, xytext=(0, 2), textcoords="offset points")
    ax.set_title(t, fontsize=12)
fig.tight_layout(); save(fig, "c_model_metrics.png")

# 2. stage-wise comparison
stg = [("stage2_corr_true_tau", "Stage 2 · corr(τ̂, τ)\n(higher=better)", "{:.2f}"), ("stage3_mae_cal", "Stage 3 · MAE τ̂ calibrated\n(lower=better)", "{:.3f}"),
       ("stage4_accuracy_pct", "Stage 4 · quadrant accuracy %\n(higher=better)", "{:.0f}"), ("stage56_iROAS", "Stage 5-6 · iROAS @ $10k\n(higher=better)", "{:.2f}")]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (k, t, f) in zip(axes, stg):
    v = [mfc["models"][m]["stages"][k] for m in M]
    ax.bar([ML[m].split(" ")[0] for m in M], v, color=[MC[m] for m in M])
    for i, y in enumerate(v):
        ax.annotate(f.format(y), (i, y), ha="center", va="bottom", fontsize=10, xytext=(0, 2), textcoords="offset points")
    ax.set_title(t, fontsize=11.5)
fig.tight_layout(); save(fig, "c_stage_models.png")

# 3. per-flow comparison (recall and spend saved)
Q = mfc["flow_quadrants"]; QL = ["A Persuadable", "B Sure Thing", "C Sleeping Dog", "D Lost Cause"]
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4))
bars(axes[0], QL, {m: [mfc["models"][m]["flows"][q]["recall_pct"] for q in Q] for m in M}, ML, MC, "{:.0f}", title="Classified correctly in the flow (%)")
bars(axes[1], QL, {m: [mfc["models"][m]["flows"][q]["mae_cal"] for q in Q] for m in M}, ML, MC, "{:.3f}", title="MAE of calibrated τ̂ (lower=better)")
bars(axes[2], QL, {m: [mfc["models"][m]["flows"][q]["spend_saved_vs_pcvr_pct"] for q in Q] for m in M}, ML, MC, "{:.0f}", title="Spend saved vs pCVR bidder (%)")
h_, l_ = axes[0].get_legend_handles_labels()
for ax in axes: ax.tick_params(axis="x", labelsize=9.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=11, frameon=False); save(fig, "c_flow_models.png")

# 4. policy comparison
P = pol["policies"]; nm = ["Standard\npCVR", "Raw\nUplift", "Quadrant-Aware\nUplift (DragonNet)"]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (k, t, f) in zip(axes, [("total_spend", "Total spend ($)", "{:,.0f}"), ("incremental_conversions", "Incremental conversions", "{:.0f}"),
                                ("iROAS", "iROAS", "{:.2f}"), ("pct_budget_wasted_on_sure_things", "% spend on Sure Things", "{:.1f}")]):
    v = [p[k] for p in P]
    ax.bar(nm, v, color=[GRAY, AMBER, TEAL])
    for i, y in enumerate(v):
        ax.annotate(f.format(y), (i, y), ha="center", va="bottom", fontsize=10, xytext=(0, 2), textcoords="offset points")
    ax.set_title(t, fontsize=12); ax.tick_params(axis="x", labelsize=9)
fig.tight_layout(); save(fig, "c_policy.png")

fig, axes = plt.subplots(2, 2, figsize=(9, 6.2))
for ax, (k, t, f) in zip(axes.ravel(), [("total_spend", "Total spend ($)", "{:,.0f}"), ("incremental_conversions", "Incremental conversions", "{:.0f}"),
                                        ("iROAS", "iROAS", "{:.2f}"), ("pct_budget_wasted_on_sure_things", "% spend on Sure Things", "{:.1f}")]):
    v = [p[k] for p in P]
    ax.bar(nm, v, color=[GRAY, AMBER, TEAL])
    for i, y in enumerate(v):
        ax.annotate(f.format(y), (i, y), ha="center", va="bottom", fontsize=11, xytext=(0, 2), textcoords="offset points")
    ax.set_title(t, fontsize=13); ax.tick_params(axis="x", labelsize=10)
fig.tight_layout(); save(fig, "c_policy2.png")

# 5. per-flow spend & incrementality: uplift vs pCVR
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
x = np.arange(5); fl_ids = [f["id"] for f in fl["flows"]]; w = .38
for ax, (ku, kp, t) in zip(axes, [("uplift_spend_per_1k", "pcvr_spend_per_1k", "Spend per 1,000 impressions ($)"),
                                    ("uplift_incremental_conv_per_1k", "pcvr_incremental_conv_per_1k", "Incremental conversions per 1,000")]):
    u = [f["flow_metrics"][ku] for f in fl["flows"]]; p = [f["flow_metrics"][kp] for f in fl["flows"]]
    ax.bar(x - w / 2, p, w, label="Standard pCVR", color=GRAY); ax.bar(x + w / 2, u, w, label="Uplift (quadrant-aware)", color=TEAL)
    ax.set_xticks(x); ax.set_xticklabels([f"{f['id']}\n{f['title'].split(' → ')[0].replace('Ghost-ad holdout (ε-greedy)', 'Holdout')}" for f in fl["flows"]], fontsize=9.5)
    ax.set_title(t, fontsize=12); ax.axhline(0, c="#444", lw=.6)
axes[0].legend(fontsize=10)
fig.tight_layout(); save(fig, "c_flow_uplift_vs_pcvr.png")

# 6. quadrant mix
ds = json.loads((ROOT / "output/data/dataset_summary.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(5.2, 3.6))
qs = ["SURE_THING", "PERSUADABLE", "LOST_CAUSE", "SLEEPING_DOG"]; cols = ["#1f77b4", "#2ca02c", "#7f7f7f", "#d62728"]
ax.pie([ds["quadrant_share"][q] for q in qs], labels=[q.replace("_", " ").title() for q in qs], colors=cols, autopct="%1.0f%%", startangle=90, textprops={"fontsize": 11, "color": "#222"})
save(fig, "c_quadrants.png")

# ---------------- screenshot crops
S = ROOT / "output/screenshots"


def crop_example(path, out_prefix):
    im = Image.open(path).convert("RGB"); arr = np.asarray(im).astype(int)
    top = 560
    end = None
    for y in range(1200, arr.shape[0] - 5):
        row = arr[y, 390:1530].mean(axis=1)  # grey level per pixel
        if row.std() < 6 and row.mean() < 235:
            end = y; break
    end = end or 1750
    ex = im.crop((380, top, 1540, end))
    ex.save(A / f"{out_prefix}_example.png")
    h = ex.size[1]
    # stage 1-3 (top) and stage 4-6 + overall (bottom): split at the Stage 4 header row (white gap detection fallback = 48%)
    split = 505
    ex.crop((0, 0, ex.size[0], split)).save(A / f"{out_prefix}_top.png")
    ex.crop((0, split, ex.size[0], h)).save(A / f"{out_prefix}_bottom.png")
    bt = Image.open(A / f"{out_prefix}_bottom.png"); bh = bt.size[1]
    bt.crop((0, 0, bt.size[0], bh - 125)).save(A / f"{out_prefix}_s456.png")
    bt.crop((0, bh - 125, bt.size[0], bh)).save(A / f"{out_prefix}_ovr.png")
    # flow-level + overall blocks (below both examples): after the second divider
    end2 = None
    for y in range(end + 600, arr.shape[0] - 5):
        row = arr[y, 390:1530].mean(axis=1)
        if row.std() < 6 and row.mean() < 235:
            end2 = y; break
    im.crop((380, (end2 or end) + 12, 1540, (end2 or end) + 12 + 750)).save(A / f"{out_prefix}_tail.png")


for f in sorted(S.glob("07_tab6_flow_*.png")):
    crop_example(f, f.stem.split("_")[3].lower().join(["fl_", ""]) if False else "fl_" + f.stem.split("_")[3])
for nm in ["01_swagger_api_docs", "02_tab1_overview", "03_tab2_feature_viz", "04_tab3_qini_eval", "05_tab4_live_bidder", "06_tab5_policy_sim"]:
    im = Image.open(S / f"{nm}.png").convert("RGB")
    im.crop((300 if not nm.startswith("01") else 0, 100 if not nm.startswith("01") else 0, im.size[0], min(im.size[1], 1500 if not nm.startswith("01") else 1400))).save(A / f"shot_{nm[:2]}.png")
print("assets:", len(list(A.glob("*.png"))))

im5 = Image.open(S / "05_tab4_live_bidder.png").convert("RGB"); im5.crop((380, 240, 1540, 760)).save(A / "story_tab4.png")
im6 = Image.open(S / "06_tab5_policy_sim.png").convert("RGB"); im6.crop((380, 230, 1540, 990)).save(A / "story_tab5.png")
