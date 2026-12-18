"""Builds presentation/assets/*.png: metric charts (from output/metrics/*.json), plot copies and cropped Streamlit screenshots."""
import json, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / "output"; A = HERE / "assets"; A.mkdir(exist_ok=True)
J = lambda n: json.loads((OUT / "metrics" / n).read_text(encoding="utf-8"))
fl, mf, bt, mm = J("flows_report.json"), J("model_flow_comparison.json"), J("backtest.json"), J("model_metrics.json")
C = {"static": "#8a8f98", "heur": "#2a6fbb", "aware": "#e8833a", "green": "#2f9e6e", "red": "#c8453b", "ink": "#1B2A3A"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8f98", "axes.titleweight": "bold", "figure.facecolor": "white"})
POL = [("Static_ROAS_Bidder", "Static ROAS", C["static"]), ("Heuristic_Rule_Bidder", "Heuristic rules", C["heur"]), ("GPU_Capacity_Aware_Bidder", "Capacity-aware", C["aware"])]


def save(fig, name):
    fig.savefig(A / name, dpi=170, bbox_inches="tight"); plt.close(fig)


def bar_labels(ax, bars, fmt="{:,.0f}", fs=8.5):
    for b in bars:
        v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=fs)


# 1 overall policy comparison (full test)
full = fl["overall"]["full_test"]["policies"]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
for ax, (k, t) in zip(axes, [("incremental_net_margin", "Incremental net margin ($)"), ("wasted_spend", "Wasted spend ($)"), ("spend", "Ad spend ($)"), ("revpam", "RevPAM (incr. $ / unit)")]):
    bs = ax.bar([n for _, n, _ in POL], [full[p][k] for p, _, _ in POL], color=[c for _, _, c in POL], width=.62)
    bar_labels(ax, bs, "{:,.0f}" if k != "revpam" else "{:.3f}"); ax.axhline(0, color="#8a8f98", lw=.8); ax.set_title(t); ax.tick_params(axis="x", labelsize=9)
save(fig, "c_policy_overall.png")

# 2 incremental margin & wasted spend per flow x policy
fa = ["A", "B", "C", "D"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (k, t) in zip(axes, [("incremental_net_margin", "Incremental net margin by flow ($)"), ("wasted_spend", "Wasted spend by flow ($)")]):
    w = .26
    for j, (p, n, c) in enumerate(POL):
        vals = [mf["flows"][f]["policies"][p][k] for f in fa]; bs = ax.bar(np.arange(4) + (j - 1) * w, vals, w, color=c, label=n); bar_labels(ax, bs, fs=7.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{f}\n{ {'A':'Throttle','B':'Boost','C':'Suppress','D':'Standard'}[f] }" for f in fa]); ax.axhline(0, color="#8a8f98", lw=.8); ax.set_title(t)
axes[0].legend(frameon=False, fontsize=9)
save(fig, "c_flow_policy.png")

# 3 pCVR MAE per flow x model
mods = ["Static item-mean", "XGBoost", "Monotone NN", "Blended (production)"]; mc = [C["static"], C["heur"], C["green"], C["aware"]]
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
ks = ["A", "B", "C", "D", "ALL"]; w = .2
for j, (m, c) in enumerate(zip(mods, mc)):
    bs = axes[0].bar(np.arange(5) + (j - 1.5) * w, [mf["flows"][k]["pcvr"][m]["mae_vs_true"] for k in ks], w, color=c, label=m); bar_labels(axes[0], bs, "{:.3f}", 7)
axes[0].set_xticks(range(5)); axes[0].set_xticklabels(["A", "B", "C", "D", "All test"]); axes[0].set_title("pCVR error vs ground truth (MAE, lower is better)"); axes[0].legend(frameon=False, fontsize=8.5)
for j, (n, c) in enumerate((("NB demand net", C["aware"]), ("Poisson-on-forecast", C["static"]))):
    bs = axes[1].bar(np.arange(5) + (j - .5) * .34, [mf["flows"][k]["demand"][n]["sellout_brier"] for k in ks], .34, color=c, label=n); bar_labels(axes[1], bs, "{:.3f}", 7.5)
axes[1].set_xticks(range(5)); axes[1].set_xticklabels(["A", "B", "C", "D", "All test"]); axes[1].set_title("Sell-out probability Brier (lower is better)"); axes[1].legend(frameon=False, fontsize=9)
save(fig, "c_model_flow.png")

# 4 checks by stage
ps = fl["overall"]["per_stage_checks"]; st = list(ps)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.bar([s.split(" ")[0] for s in st], [ps[s]["passed"] for s in st], color=C["green"], label="passed")
ax.bar([s.split(" ")[0] for s in st], [ps[s]["total"] - ps[s]["passed"] for s in st], bottom=[ps[s]["passed"] for s in st], color=C["red"], label="failed")
for i, s in enumerate(st): ax.text(i, ps[s]["total"] + .3, f"{ps[s]['passed']}/{ps[s]['total']}", ha="center", fontsize=10)
ax.set_title("Pass/fail checks by stage (10 examples)"); ax.legend(frameon=False); save(fig, "c_stage_checks.png")

# 5 action mix + guardrail hit-rate per flow
fig, axes = plt.subplots(1, 2, figsize=(12, 3.7))
mix = bt["action_mix"]; names = list(mix); cols = {"THROTTLE_CAPACITY_FULL": C["red"], "SUPPRESS_PRICE_DISADVANTAGE": C["aware"], "BOOST_DISTRESSED_INVENTORY": C["green"], "STANDARD_COMPETITIVE_BID": C["heur"]}
bs = axes[0].barh([n.replace("_", " ").title() for n in names], [mix[n] * 100 for n in names], color=[cols[n] for n in names]); axes[0].set_title("Action mix on held-out test (%)")
for b in bs: axes[0].text(b.get_width() + .5, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=9)
f4 = [f for f in fl["flows"] if f["id"] != "E"]
bs = axes[1].bar([f"{f['id']}\n{f['target_action'].split('_')[0].title()}" for f in f4], [f["metrics"]["guardrail_hit_rate"] * 100 for f in f4], color=[cols[f["target_action"]] for f in f4]); bar_labels(axes[1], bs, "{:.0f}%"); axes[1].set_ylim(0, 112); axes[1].set_title("Guardrail hit-rate per flow segment (%)")
save(fig, "c_action_mix.png")

# 6 calibration + serving latency
fig, ax = plt.subplots(figsize=(6.5, 3.6)); sv = mm["serving"]
ax.bar(["single item\n(p50)", "single item\n(p95)"], [sv["single_ms_p50"], sv["single_ms_p95"]], color=[C["green"], C["heur"]]); ax.axhline(5, color=C["red"], ls="--"); ax.text(1.45, 5.1, "5 ms contract", color=C["red"], ha="right", fontsize=9)
ax.set_ylabel("ms"); ax.set_title(f"Latency  ·  50k batch = {sv['batch_50k_seconds'] * 1000:.0f} ms ({sv['batch_items_per_sec'] / 1e3:.0f}k items/s)"); save(fig, "c_latency.png")

# plots + screenshot crops
for p in (OUT / "plots").glob("*.png"): shutil.copy(p, A / p.name)


def autocrop(src, dst, x0=330, pad=14, y_from=0, y_to=None, bg_thr=250):
    im = Image.open(src).convert("RGB"); a = np.asarray(im)[:, x0:, :]
    rows = np.where((a < bg_thr).any(axis=(1, 2)))[0]
    top, bot = max(y_from, rows.min() - pad), min(y_to or im.height, rows.max() + pad)
    im.crop((x0 - 20, top, im.width, bot)).save(dst)
    return top, bot


SH = OUT / "screenshots"
for n in ("tab1_live_bid_parity", "tab2_elasticity_load_factor", "tab3_parity_matrix", "tab4_batch_circuit_breaker", "tab4_after_webhook", "tab5_backtest_diagnostics"):
    autocrop(SH / f"streamlit_{n}.png", A / f"shot_{n}.png", x0=330)
for n in ("A_throttle", "B_boost", "C_suppress", "D_standard", "E_live_breaker", "overall_metrics"):
    top, bot = autocrop(SH / f"streamlit_tab6_{'flow_' if n != 'overall_metrics' else ''}{n}.png", A / f"shot_flow_{n}_full.png", x0=330)
    im = Image.open(A / f"shot_flow_{n}_full.png")
    im.crop((0, 430, im.width, min(im.height, 1100))).save(A / f"shot_flow_{n}_top.png")            # chips, header, KPIs, policy bars, example headers
    im.crop((0, max(0, im.height - 1000), im.width, im.height)).save(A / f"shot_flow_{n}_bottom.png")   # stage S5 + curves
shutil.copy(SH / "swagger_apidocs.png", A / "shot_swagger.png")
print("assets:", len(list(A.glob("*.png"))))

# top crops of tall screenshots used by the cockpit stories
for _src, _dst, _h in (("shot_tab4_batch_circuit_breaker", "crop_tab4", 1100), ("shot_tab5_backtest_diagnostics", "crop_tab5", 1250), ("shot_flow_overall_metrics_full", "crop_overall", 1300)):
    _im = Image.open(A / f"{_src}.png"); _im.crop((0, 0, _im.width, min(_h, _im.height))).save(A / f"{_dst}.png")
