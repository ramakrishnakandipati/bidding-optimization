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
A = Path(__file__).resolve().parent / "assets"; A.mkdir(exist_ok=True)
for f in ("calibri.ttf", "calibrib.ttf"):
    font_manager.fontManager.addfont(f"C:/Windows/Fonts/{f}")
plt.rcParams.update({"font.family": "Calibri", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8f98",
                     "axes.labelcolor": "#33414f", "xtick.color": "#33414f", "ytick.color": "#33414f", "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.titleweight": "bold", "axes.titlesize": 14})
NAVY, TEAL, AMBER, RED, GREEN, GRAY, BLUE = "#0B2239", "#0E7C86", "#F2A541", "#D1495B", "#1F9D6B", "#8a8f98", "#2a6fdb"
PC = {"Unpaced": GRAY, "Linear": AMBER, "PID": BLUE, "SAC": GREEN}
J = lambda n: json.loads((ROOT / "output/metrics" / n).read_text(encoding="utf-8"))
mfc, fl, pm, ev, curve = J("model_flow_comparison.json"), J("flows_report.json"), J("pipeline_metrics.json"), J("evaluation_report.json"), J("sac_training_curve.json")
FID = list(mfc["flows"])
POL = ["Unpaced", "Linear", "PID", "SAC"]


def save(fig, name):
    fig.savefig(A / name, facecolor="white"); plt.close(fig)


def grouped(ax, groups, series, colors, fmt="{:.1f}", ylabel=None):
    n = len(series); w = 0.8 / n; x = np.arange(len(groups))
    for i, (lab, vals) in enumerate(series.items()):
        b = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=lab, color=colors[lab])
        for r, v in zip(b, vals):
            ax.annotate(fmt.format(v), (r.get_x() + r.get_width() / 2, r.get_height()), ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x); ax.set_xticklabels(groups)
    if ylabel: ax.set_ylabel(ylabel)


flab = [f"{k}" for k in FID]
# 1 forecasters across flows
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
F = lambda k: [mfc["flows"][f]["forecast"][k] for f in FID]
grouped(ax[0], flab, {"LSTM-attention": F("lstm_wape_volume_pct"), "XGBoost-GPU": F("xgb_wape_volume_pct")}, {"LSTM-attention": TEAL, "XGBoost-GPU": AMBER}, ylabel="WAPE %"); ax[0].set_title("Volume WAPE (lower is better)")
grouped(ax[1], flab, {"LSTM-attention": F("lstm_wape_pcvr_pct"), "XGBoost-GPU": F("xgb_wape_pcvr_pct")}, {"LSTM-attention": TEAL, "XGBoost-GPU": AMBER}); ax[1].set_title("pCVR WAPE")
grouped(ax[2], flab, {"LSTM-attention": F("lstm_sstar_err_pct"), "XGBoost-GPU": F("xgb_sstar_err_pct")}, {"LSTM-attention": TEAL, "XGBoost-GPU": AMBER}, fmt="{:.2f}"); ax[2].set_title("S* max error, % of budget")
ax[0].set_ylim(0, 11); ax[0].legend(fontsize=10, frameon=False, ncol=2, loc="upper center"); fig.tight_layout(); save(fig, "c_forecast_flows.png")

# 2 solvers across flows
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
sv = lambda f: mfc["flows"][f]["solver"]
rev = {"Baseline (scaled bids)": [sv(f)["baseline_revenue"] / 1000 for f in FID], "Dual bisection": [sv(f)["dual"]["revenue"] / 1000 for f in FID], "Primal-dual PGD": [sv(f)["pgd"]["revenue"] / 1000 for f in FID]}
grouped(ax[0], flab, rev, {"Baseline (scaled bids)": GRAY, "Dual bisection": TEAL, "Primal-dual PGD": NAVY}, fmt="{:.0f}", ylabel="expected revenue, $k"); ax[0].set_ylim(150, 225); ax[0].legend(fontsize=9, frameon=False, loc="upper center", ncol=3); ax[0].set_title("Expected daily revenue (flow budget)")
lift = {"Dual bisection": [100 * (sv(f)["dual"]["revenue"] / sv(f)["baseline_revenue"] - 1) for f in FID], "Primal-dual PGD": [100 * (sv(f)["pgd"]["revenue"] / sv(f)["baseline_revenue"] - 1) for f in FID]}
grouped(ax[1], flab, lift, {"Dual bisection": TEAL, "Primal-dual PGD": NAVY}, fmt="{:.2f}%", ylabel="lift vs baseline, %"); ax[1].set_title("Revenue lift vs baseline"); ax[1].set_ylim(0, 3.6); ax[1].legend(fontsize=10, frameon=False, ncol=2, loc="upper center")
fig.tight_layout(); save(fig, "c_solver_flows.png")

# 3 solver scaling
b = mfc["benchmark"]; n = [r["entities"] for r in b]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(n, [r["dual_cuda_ms"] for r in b], "o-", color=GREEN, label="CUDA (RTX 3090)", lw=2.5); ax.plot(n, [r["dual_cpu_ms"] for r in b], "s-", color=GRAY, label="CPU", lw=2.5)
for r in b:
    ax.annotate(f"{r['dual_cuda_ms']:.0f}", (r["entities"], r["dual_cuda_ms"]), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=10, color=GREEN)
    ax.annotate(f"{r['dual_cpu_ms']:.0f}", (r["entities"], r["dual_cpu_ms"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10, color="#555")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("entities (campaigns / keywords)"); ax.set_ylabel("dual-bisection solve, ms"); ax.legend(frameon=False); ax.set_title("Solver scaling")
save(fig, "c_bench.png")

# 4 pacing across flows, indexed to Unpaced = 100
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
ser = {p: [100 * mfc["flows"][f]["pacing"][p]["value"] / mfc["flows"][f]["pacing"]["Unpaced"]["value"] for f in FID] for p in POL}
grouped(ax[0], flab, ser, PC, fmt="{:.0f}", ylabel="value index (Unpaced = 100)"); ax[0].axhline(100, color="#444", lw=.6); ax[0].set_ylim(60, 150); ax[0].legend(ncol=4, fontsize=9, frameon=False, loc="upper left"); ax[0].set_title("Conversion value by flow (mean of 2 campaigns)")
ser2 = {p: [mfc["flows"][f]["pacing"][p]["roas"] for f in FID] for p in POL}
grouped(ax[1], flab, ser2, PC, fmt="{:.2f}", ylabel="ROAS"); ax[1].set_title("ROAS by flow"); ax[1].set_ylim(0, 6.8)
fig.tight_layout(); save(fig, "c_pacing_flows.png")

# 5 held-out population
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); sc = ["normal", "morning_cpc_spike"]; lab = ["Normal", "CPC spike"]
grouped(ax[0], lab, {p: [ev["scenarios"][s][p]["mean_value"] for s in sc] for p in POL}, PC, fmt="{:.0f}", ylabel="value / campaign-day"); ax[0].set_ylim(250, 380); ax[0].set_title("Mean conversion value"); ax[0].legend(ncol=2, fontsize=9, frameon=False, loc="upper right")
grouped(ax[1], lab, {p: [ev["scenarios"][s][p]["early_exhaustion_rate_pct"] for s in sc] for p in POL}, PC, fmt="{:.1f}"); ax[1].set_title("Early exhaustion rate, %")
grouped(ax[2], lab, {p: [ev["scenarios"][s][p]["mean_traj_error_pct_of_budget"] for s in sc] for p in POL}, PC, fmt="{:.1f}"); ax[2].set_title("Spend-trajectory error, % of budget")
fig.tight_layout(); save(fig, "c_heldout.png")

# 6 stage metrics per flow
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8)); fm = {f["id"]: f["flow_metrics"] for f in fl["flows"]}
for a, (k, t, c) in zip(ax, [("curve_revenue_mape_pct", "S1 curve revenue MAPE %", TEAL), ("lstm_wape_volume_pct", "S2 LSTM volume WAPE %", BLUE), ("sstar_max_abs_err_pct", "S2 S* error % of budget", AMBER), ("end_to_end_lift_pct", "S5 end-to-end lift %", GREEN)]):
    v = [fm[f][k] for f in FID]; bb = a.bar(FID, v, color=[c if x >= 0 else RED for x in v]); a.set_title(t, fontsize=12); a.axhline(0, c="#444", lw=.6)
    for r, x in zip(bb, v): a.annotate(f"{x:.1f}", (r.get_x() + r.get_width() / 2, max(x, 0)), ha="center", va="bottom", fontsize=10, xytext=(0, 2), textcoords="offset points")
fig.tight_layout(); save(fig, "c_stage_metrics.png")

# 7 SAC training curve
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); e = [c["episode"] for c in curve]
ax[0].plot(e, [c["reward"] for c in curve], color=GREEN, lw=2.2); ax[0].set_title("Episode reward (1,024 parallel days)"); ax[0].set_xlabel("training episode")
ax[1].plot(e, [c["value"] for c in curve], color=BLUE, lw=2.2); ax[1].set_title("Mean conversion value"); ax[1].set_xlabel("training episode")
fig.tight_layout(); save(fig, "c_sac_training.png")

# 8 S* example (flow A ex1)
ex = fl["flows"][0]["examples"][0]["series"]["forecast"]; h = ex["hours"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(h, ex["flat"], "--", color=GRAY, label="flat / linear"); ax.plot(h, ex["sstar_true"], color=RED, label="S* true", lw=2.2); ax.plot(h, ex["sstar_lstm"], color=TEAL, label="S* LSTM forecast", lw=2.2); ax.plot(h, ex["sstar_xgb"], color=AMBER, label="S* XGB forecast", lw=1.6)
ax.set_xlabel("hour of day"); ax.set_ylabel("cumulative share of budget"); ax.legend(frameon=False, fontsize=10); ax.set_title("Opportunity-weighted ideal spend S*")
save(fig, "c_sstar.png")


def crop(src, box, name):
    im = Image.open(ROOT / "output/screenshots" / src); w, h = im.size
    im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))).save(A / name)


for k, s in {"A": "09_streamlit_tab6_flow_A_steady", "B": "10_streamlit_tab6_flow_B_cpc_spike", "C": "11_streamlit_tab6_flow_C_tight_budget", "D": "12_streamlit_tab6_flow_D_budget_shock", "E": "13_streamlit_tab6_flow_E_breaker_probes"}.items():
    crop(s + ".png", (0.03, 0.19, 0.97, 0.70), f"s_flow_{k}.png")
crop("13_streamlit_tab6_flow_E_breaker_probes.png", (0.03, 0.70, 0.97, 0.80), "s_probes.png")
crop("03_streamlit_tab1_overview.png", (0, 0.03, 1, 0.50), "s_tab1.png")
crop("04_streamlit_tab2_curves.png", (0, 0.03, 1, 0.60), "s_tab2.png")
crop("05_streamlit_tab3_optimizer.png", (0, 0.03, 1, 0.53), "s_tab3.png")
crop("06_streamlit_tab4_pacing_baseline.png", (0, 0.10, 1, 0.55), "s_tab4a.png")
crop("07_streamlit_tab4_pacing_cpc_spike.png", (0, 0.10, 1, 0.55), "s_tab4b.png")
crop("08_streamlit_tab5_api_playground.png", (0, 0.03, 1, 0.50), "s_tab5.png")
crop("14_streamlit_tab6_overall_metrics.png", (0, 0.52, 1, 0.97), "s_overall.png")
crop("01_swagger_overview.png", (0, 0, 1, 1), "s_swagger.png")
print("charts ok")
