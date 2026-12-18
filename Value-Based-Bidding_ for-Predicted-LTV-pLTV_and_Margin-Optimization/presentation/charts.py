"""Charts + screenshot crops for the deck -> presentation/assets (all numbers from output/metrics/*.json)."""
from __future__ import annotations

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
NAVY, TEAL, AMBER, RED = "#0B2239", "#0E7C86", "#F2A541", "#D1495B"
PT, XG, GR, VB = "#2a6fdb", "#e08a1e", "#8a8f98", "#1f9d6b"
mc = json.loads((ROOT / "output/metrics/model_comparison.json").read_text(encoding="utf-8"))
rep = json.loads((ROOT / "output/metrics/evaluation_report.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(A / name, facecolor="white")
    plt.close(fig)


def bar_labels(ax, bars, fmt="{:.3f}", pad=0.01):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h, fmt.format(h), ha="center", va="bottom", fontsize=11, color="#222")


def main():
    d = mc["data"]
    # 1 channel: mean gross vs realised
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    chs = list(d["channel"])
    x = np.arange(len(chs))
    ax.bar(x - 0.2, [d["channel"][c]["mean_gross"] for c in chs], 0.4, color=GR, label="Mean gross value (what tROAS sees)")
    ax.bar(x + 0.2, [d["channel"][c]["mean_v_actual"] for c in chs], 0.4, color=VB, label="Mean realised net margin")
    ax.set_xticks(x, [c.replace(" ", "\n", 1) for c in chs], fontsize=11)
    ax.set_ylabel("$ per conversion"); ax.set_ylim(0, 900); ax.legend(frameon=False, fontsize=11, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    save(fig, "c_channel_gross_vs_actual.png")
    # 2 cancel by lead + refundable
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    k = list(d["cancel_by_lead"]); v = [d["cancel_by_lead"][i] * 100 for i in k]
    b = axes[0].bar(k, v, color=TEAL); axes[0].set_title("Cancel rate by lead time"); axes[0].set_ylabel("%"); bar_labels(axes[0], b, "{:.0f}")
    k = ["Non-refundable", "Refundable"]; v = [d["cancel_by_refundable"]["0"] * 100, d["cancel_by_refundable"]["1"] * 100]
    b = axes[1].bar(k, v, color=[GR, RED]); axes[1].set_title("…by refundability"); bar_labels(axes[1], b, "{:.0f}")
    k = list(d["repeat_by_loyalty"]); v = [d["repeat_by_loyalty"][i] * 100 for i in ["None", "Silver", "Gold", "Platinum"]]
    b = axes[2].bar(["None", "Silver", "Gold", "Platinum"], v, color=AMBER); axes[2].set_title("90d repeat rate by loyalty"); bar_labels(axes[2], b, "{:.0f}")
    for a in axes: a.tick_params(axis="x", labelsize=10)
    fig.tight_layout(); save(fig, "c_domain_dynamics.png")
    # 3 waterfall (holdout totals, in $k)
    w = mc["waterfall"]
    steps = [("Gross value", w["gross"], "abs"), ("COGS /\nfulfillment", -w["cogs"], "rel"), ("Cancellation\nhaircut", -w["cancel_haircut"], "rel"),
             ("+90d pLTV", w["pltv"], "rel"), ("Clamp\nadjust.", w["clamp_adj"], "rel"), ("V_bid sent", w["v_bid"], "tot"), ("Realised\nnet margin", w["v_actual"], "act")]
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    run = 0
    for i, (n, v, t) in enumerate(steps):
        v = v / 1e6
        if t == "abs": ax.bar(i, v, color=GR); run = v; top = v
        elif t == "rel": ax.bar(i, v, bottom=run, color=VB if v > 0 else RED); top = max(run, run + v); run += v
        elif t == "tot": ax.bar(i, v, color=TEAL); top = v
        else: ax.bar(i, v, color=NAVY); top = v
        ax.text(i, top, (("+" if v > 0 else "−") + f"${abs(v):.2f}M") if t == "rel" else f"${v:.2f}M", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=10.5); ax.set_ylabel("$ millions (18,000 holdout conversions)")
    save(fig, "c_waterfall.png")
    # 4 heads comparison
    h = mc["heads"]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.5))
    for ax, (t, vals, f) in zip(axes, [("AUROC cancel ↑", [h[m]["cancel"]["auroc"] for m in h], "{:.3f}"), ("AUROC repeat ↑", [h[m]["repeat"]["auroc"] for m in h], "{:.3f}"),
                                       ("Brier cancel ↓", [h[m]["cancel"]["brier_cal"] for m in h], "{:.4f}"), ("Tweedie dev. ↓", [h[m]["margin"]["tweedie_dev_cal"] for m in h], "{:.2f}")]):
        b = ax.bar(["PyTorch", "XGBoost"], vals, color=[PT, XG]); ax.set_title(t); bar_labels(ax, b, f)
        lo, hi = min(vals), max(vals); ax.set_ylim(lo - (hi - lo) * 6 - 1e-9 if hi > lo else lo * 0.9, hi + (hi - lo) * 2 + 1e-9 if hi > lo else hi * 1.1)
    fig.tight_layout(); save(fig, "c_heads.png")
    # 5 signals: ROAS + wasted + uplift
    s = mc["signals"]; names = list(s)
    cols = [GR, "#b9c2cc", "#7fb8bf", PT, XG, NAVY]
    short = ["Gross\nrevenue", "Margin\nonly", "Margin ×\n(1−Pc)", "VBB\nPyTorch", "VBB\nXGBoost", "Oracle"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, (t, key, sc_, f) in zip(axes, [("Net-margin ROAS ↑", "net_margin_roas", 1, "{:.2f}"), ("Wasted-spend share ↓ (%)", "wasted_share", 100, "{:.1f}"), ("Net-margin uplift vs gross ↑ (%)", "net_margin_uplift_pct", 100, "{:+.1f}")]):
        b = ax.bar(short, [s[n][key] * sc_ for n in names], color=cols); ax.set_title(t); bar_labels(ax, b, f); ax.tick_params(axis="x", labelsize=9.5)
    fig.tight_layout(); save(fig, "c_signals.png")
    # 6 uplift decomposition
    up = [s[names[1]]["net_margin_uplift_pct"] * 100, (s[names[2]]["net_margin_uplift_pct"] - s[names[1]]["net_margin_uplift_pct"]) * 100,
          (s[names[4]]["net_margin_uplift_pct"] - s[names[2]]["net_margin_uplift_pct"]) * 100, (s[names[5]]["net_margin_uplift_pct"] - s[names[4]]["net_margin_uplift_pct"]) * 100]
    lab = ["Margin instead\nof gross", "+ cancel\nhaircut", "+ pLTV &\nlearned models", "Headroom to\noracle"]
    fig, ax = plt.subplots(figsize=(7.4, 3.9)); run = 0
    for i, (l, v) in enumerate(zip(lab, up)):
        ax.bar(i, v, bottom=run, color=[VB, TEAL, PT, "#d5dbe1"][i]); ax.text(i, run + v, f"{v:+.1f} pp", ha="center", va="bottom", fontsize=11.5); run += v
    ax.set_xticks(range(4), lab, fontsize=10.5); ax.set_ylabel("net-margin uplift vs gross bidding (pp)")
    save(fig, "c_uplift_decomp.png")
    # 7 examples
    ex = mc["examples"]
    fig, ax = plt.subplots(figsize=(11, 3.9)); x = np.arange(len(ex)); wdt = 0.2
    for j, (lab_, vals, col) in enumerate([("Gross signal", [e["gross"] for e in ex], GR), ("VBB PyTorch", [e["pytorch"]["v_bid"] for e in ex], PT),
                                           ("VBB XGBoost", [e["xgboost"]["v_bid"] for e in ex], XG), ("Realised net margin", [e["v_actual"] for e in ex], NAVY)]):
        ax.bar(x + (j - 1.5) * wdt, vals, wdt, label=lab_, color=col)
    ax.set_yscale("symlog", linthresh=50); ax.set_xticks(x, [e["label"][:2] for e in ex]); ax.set_ylabel("$ (symlog)"); ax.legend(frameon=False, ncol=4, fontsize=11, loc="upper left")
    save(fig, "c_examples.png")
    # 8 GPU
    b = rep["benchmark"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    r = axes[0].bar(["CPU", "GPU (RTX 3090)"], [b["torch_cpu_seconds_per_epoch"], b["torch_gpu_seconds_per_epoch"]], color=[GR, PT]); axes[0].set_title("PyTorch · s / epoch"); bar_labels(axes[0], r, "{:.2f}")
    r = axes[1].bar(["CPU", "GPU (RTX 3090)"], [b["xgb_cpu_seconds"], b["xgb_train_seconds"]], color=[GR, XG]); axes[1].set_title("XGBoost · total s"); bar_labels(axes[1], r, "{:.2f}")
    fig.tight_layout(); save(fig, "c_gpu.png")

    # ---- screenshot crops
    S = ROOT / "output/screenshots"
    for i, n in enumerate(["01_executive_overview", "02_live_scorer_waterfall", "03_model_diagnostics", "04_batch_signal_shaping", "05_oci_inspector"], 1):
        Image.open(S / f"{n}.png").convert("RGB").save(A / f"t{i}.png")
    Image.open(S / "03_model_diagnostics.png").convert("RGB").crop((0, 0, 1500, 1500)).save(A / "t3.png")
    for f in "ABCD":
        im = Image.open(S / f"06_end_to_end_flow_{f}.png").convert("RGB")
        im.crop((0, 150, 1500, 1330)).save(A / f"f{f}_top.png")           # header, story, stepper, stages 1-2
        h = im.height
        im.crop((0, h - 1990, 1500, h - 960)).save(A / f"f{f}_bottom.png")  # stages 5-6, example + flow overall
        im.crop((0, h - 1000, 1500, h - 40)).save(A / f"f{f}_overall.png")
        im.crop((0, 1330, 1500, 2010)).save(A / f"f{f}_mid.png")           # stages 4-5
    print("assets:", len(list(A.glob('*.png'))))


if __name__ == "__main__":
    main()
