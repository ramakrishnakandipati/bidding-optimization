"""5-tab Streamlit dashboard for the uplift bidding engine."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bidding.presets import PRESETS  # noqa: E402
from src.utils.config import load_config, out_dir  # noqa: E402
from src.utils.device import vram_info  # noqa: E402
from src.utils.logger import read_jsonl_tail  # noqa: E402

cfg = load_config()
OUT = {k: out_dir(cfg, k) for k in ("data", "models", "viz", "plots", "metrics", "screenshots", "logs")}
QCOL = {"SURE_THING": "#1f77b4", "PERSUADABLE": "#2ca02c", "LOST_CAUSE": "#7f7f7f", "SLEEPING_DOG": "#d62728"}

st.set_page_config(page_title="Uplift Bidding Engine", layout="wide", page_icon="🎯")


def jload(name):
    p = OUT["metrics"] / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def api_call(method, path, payload=None):
    base = st.session_state.get("api_url") or os.environ.get("UPLIFT_API_URL", f"http://{cfg['api']['host']}:{cfg['api']['port']}")
    try:
        r = requests.request(method, base + path, json=payload, timeout=60)
        return r.json(), f"HTTP API ({base})"
    except requests.RequestException:
        from src.api.app import app  # in-process fallback
        c = app.test_client()
        r = c.post(path, json=payload) if method == "POST" else c.get(path)
        return r.get_json(), "in-process Flask client (API server unreachable)"


def show_img(path, caption):
    if Path(path).exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"{Path(path).name} not generated yet - run `python run_pipeline.py`")


with st.sidebar:
    st.header("Settings")
    st.text_input("API base URL", os.environ.get("UPLIFT_API_URL", f"http://{cfg['api']['host']}:{cfg['api']['port']}"), key="api_url")
    st.caption("Tab 4/5 call the Flask API; if unreachable they fall back to an in-process client.")

st.title("🎯 Incrementality-Driven Uplift Bidding")
tabs = st.tabs(["1 · Overview & GPU", "2 · Data & Features", "3 · Models & Qini", "4 · Live Bid Simulator", "5 · Policy Simulator", "6 · End-to-End Flow"])

# ------------------------------------------------------------------ Tab 1
with tabs[0]:
    v = vram_info()
    if v.get("cuda"):
        st.success(f"🟢 CUDA GPU: {v['device']} · VRAM {v['used_gb']}/{v['total_gb']} GiB used")
    else:
        st.warning("CPU fallback - CUDA GPU not available")
    pol = jload("policy_simulation_report")
    comp = jload("model_comparison")
    if pol and comp:
        s = pol["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("iROAS lift vs pCVR", f"{s['iROAS_lift_pct']:.0f}%")
        c2.metric("Spend saved on Sure Things", f"${s['sure_thing_spend_saved_usd']:,.0f}")
        c3.metric(f"AUUC ({pol['serving_model']})", f"{pol['auuc']:.4f}")
        c4.metric("Quadrant accuracy", f"{100 * pol['quadrant_accuracy']:.0f}%")
        st.caption(f"Counterfactual replay at ${pol['budget']:,.0f} budget (test set, ground-truth uplift).")
    else:
        st.info("Run `python run_pipeline.py` to populate KPIs.")
    st.subheader("Architecture")
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb"];
      A [label="Ghost-Ad RTB logs\\n(85% T=1 / 15% T=0)"]; B [label="GPU models\\nX-Learner · DR-Learner · DragonNet"];
      C [label="Isotonic CATE calibrator\\n+ organic μ0 + CACE"]; D [label="Quadrant classifier"];
      E [label="Value × shading × PID pacing"]; F [label="Flask /api/v1/bid"];
      A -> B -> C -> D -> E -> F; }""")
    st.markdown("""
| Quadrant | Rule | Action |
|---|---|---|
| **Persuadable** | τ̂ ≥ τ_min, μ̂0 ≤ p0_sure | BID: eIV = τ̂·V → CPM → shade |
| **Sure Thing** | μ̂0 > p0_sure, τ̂ < τ_sure | SUPPRESS (defensive floor) |
| **Lost Cause** | μ̂0 ≤ p0_sure, 0 ≤ τ̂ < τ_min | NO_BID |
| **Sleeping Dog** | τ̂ < 0 (beyond noise) | HARD BLOCK + alert |
""")

# ------------------------------------------------------------------ Tab 2
with tabs[1]:
    tp = OUT["data"] / "train.parquet"
    if tp.exists():
        df = pd.read_parquet(tp)
        smp = json.loads((OUT["data"] / "dataset_summary.json").read_text(encoding="utf-8"))
        st.write(f"**{smp['n_rows']:,} rows** · treated {100 * smp['treatment_share']:.0f}% · observed ATE {smp['observed_ate']:.4f} · true ATE {smp['true_ate']:.4f}")
        num = [c for c in df.columns if c not in ("quadrant", "treatment", "converted")]
        c1, c2, c3 = st.columns(3)
        xa = c1.selectbox("X axis", num, index=num.index("p0_true"))
        ya = c2.selectbox("Y axis", num, index=num.index("tau_true"))
        qs = c3.multiselect("Quadrants", list(QCOL), default=list(QCOL))
        sub = df[df.quadrant.isin(qs)].sample(min(6000, int(df.quadrant.isin(qs).sum())), random_state=0) if qs else df.head(0)
        st.plotly_chart(px.scatter(sub, x=xa, y=ya, color="quadrant", color_discrete_map=QCOL, opacity=.5,
                                   height=450), width="stretch")
        st.dataframe(df.groupby("quadrant")[["p0_true", "tau_true", "converted"]].mean().round(4))
    else:
        st.info("Dataset not generated yet.")
    st.subheader("Saved feature visualizations")
    imgs = ["quadrant_ground_truth_scatter", "feature_distributions_by_quadrant", "treatment_control_balance_smd", "feature_correlation_heatmap"]
    cols = st.columns(2)
    for i, n in enumerate(imgs):
        with cols[i % 2]:
            show_img(OUT["viz"] / f"{n}.png", n.replace("_", " "))

# ------------------------------------------------------------------ Tab 3
with tabs[2]:
    comp = jload("model_comparison")
    if comp:
        rows = [{"model": k, **v} for k, v in comp["models"].items()]
        st.caption(f"Serving model (best validation Qini): **{comp['serving_model']}**")
        st.dataframe(pd.DataFrame(rows).set_index("model").round(5), width="stretch")
        mdl = st.selectbox("Highlight model metric", ["qini_coefficient", "auuc", "uplift_at_10", "uplift_at_20", "uplift_at_40", "ece_calibrated"])
        st.plotly_chart(px.bar(pd.DataFrame(rows), x="model", y=mdl, color="model", height=300), width="stretch")
    dt = OUT["metrics"] / "decile_calibration_table.csv"
    if dt.exists():
        st.subheader("Decile calibration table")
        st.dataframe(pd.read_csv(dt).round(4), width="stretch")
    cols = st.columns(2)
    for i, n in enumerate(["qini_uplift_curves", "decile_calibration_bar", "dragonnet_training_curves", "xgb_uplift_feature_importance"]):
        with cols[i % 2]:
            show_img(OUT["plots"] / f"{n}.png", n.replace("_", " "))
    st.subheader("Retrain on GPU")
    if st.button("Retrain models + re-evaluate", key="retrain"):
        with st.status("Running train + evaluate stages...", expanded=True) as stt:
            proc = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--stage", "train"], cwd=ROOT, capture_output=True, text=True)
            proc2 = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--stage", "evaluate"], cwd=ROOT, capture_output=True, text=True)
            ok = proc.returncode == 0 and proc2.returncode == 0
            st.code("\n".join((proc.stdout + proc2.stdout).splitlines()[-25:]) or (proc.stderr + proc2.stderr)[-1500:])
            stt.update(label="Retrain complete" if ok else "Retrain failed", state="complete" if ok else "error")
        st.info("Restart the Flask API to load the new models (`/health` shows the serving model).")

# ------------------------------------------------------------------ Tab 4
SLIDERS = {  # key: (label, min, max, step)
    "days_since_last_visit": ("Days since last visit", 0.0, 90.0, 0.5),
    "cart_abandonment_value": ("Cart abandonment value ($)", 0.0, 400.0, 1.0),
    "prior_orders_90d": ("Prior orders (90d)", 0, 15, 1),
    "loyalty_tier": ("Loyalty tier", 0, 3, 1),
    "is_branded_search_user": ("Branded search user", 0, 1, 1),
    "organic_pageviews_7d": ("Organic pageviews (7d)", 0, 40, 1),
    "ad_impressions_7d": ("Ad impressions (7d)", 0, 20, 1),
    "ad_clicks_30d": ("Ad clicks (30d)", 0, 10, 1),
    "hours_since_last_ad": ("Hours since last ad", 0.0, 240.0, 0.5),
    "market_clearing_cpm": ("Market clearing CPM ($)", 0.5, 20.0, 0.1),
    "predicted_margin_rate": ("Predicted margin rate", 0.05, 0.7, 0.01),
}


def _apply_preset(name):
    for k, val in PRESETS[name].items():
        if k in SLIDERS:
            st.session_state[f"f_{k}"] = type(SLIDERS[k][1])(val)
    st.session_state["last_preset"] = name


with tabs[3]:
    st.write("**One-click scenarios**")
    pc = st.columns(4)
    for i, name in enumerate(PRESETS):
        pc[i].button(name, key=f"preset_{i}", on_click=_apply_preset, args=(name,), width="stretch")
    if "f_days_since_last_visit" not in st.session_state:
        _apply_preset(list(PRESETS)[1])
    left, right = st.columns([1, 1])
    with left:
        feats = {}
        for k, (lab, lo, hi, step) in SLIDERS.items():
            feats[k] = st.slider(lab, lo, hi, step=step, key=f"f_{k}")
        feats.update({"device_type": 0, "publisher_quality_score": 0.63, "hour_of_day": 12, "geo_tier": 2})
        holdout = st.checkbox("Allow ε-greedy ghost-ad holdout", value=False)
    with right:
        st.caption(f"Scenario: {st.session_state.get('last_preset', 'custom')}")
        resp, via = api_call("POST", "/api/v1/bid", {**feats, "allow_holdout": holdout})
        if resp and "decision" in resp:
            colr = {"BID": "green", "SUPPRESS_SURE_THING": "blue", "BLOCK_SLEEPING_DOG": "red"}.get(resp["decision"], "gray")
            st.markdown(f"### :{colr}[{resp['decision']}] · {resp['quadrant']}")
            m = st.columns(4)
            m[0].metric("p0 organic", f"{resp['p0_organic']:.3f}")
            m[1].metric("τ calibrated", f"{resp['tau_calibrated']:.4f}")
            m[2].metric("Shaded CPM", f"${resp['shaded_cpm_bid']:.2f}")
            m[3].metric("Latency", f"{resp['latency_ms']:.1f} ms")
            st.table(pd.DataFrame({"component": ["τ raw", "τ calibrated", "Expected incremental value ($/user)", "Recommended CPM", "Shaded CPM"],
                                   "value": [resp["tau_raw"], resp["tau_calibrated"], resp["expected_incremental_value"],
                                             resp["recommended_cpm_bid"], resp["shaded_cpm_bid"]]}).round(4))
            if resp.get("alert"):
                st.error(f"⚠ {resp['alert']}: ad exposure reduces conversion probability for this user.")
            st.caption(f"via {via}")
            st.json(resp)
        else:
            st.error(f"API error: {resp}")
    st.subheader("Recent API log entries")
    logs = read_jsonl_tail("api_requests.jsonl", 15, OUT["logs"])
    if logs:
        st.dataframe(pd.DataFrame(logs[::-1]), width="stretch")

# ------------------------------------------------------------------ Tab 5
with tabs[4]:
    c1, c2 = st.columns(2)
    budget = c1.slider("Budget ($)", 1000, 50000, 10000, 1000, key="sim_budget")
    thr = c2.slider("Sure-Thing threshold p0_sure", 0.10, 0.50, float(cfg["bidding"]["p0_sure"]), 0.01, key="sim_thr")
    if st.button("Run simulation", key="run_sim", type="primary"):
        st.session_state["sim"] = api_call("POST", "/api/v1/simulate", {"budget": budget, "sure_thing_threshold": thr})
    if "sim" in st.session_state:
        rep, via = st.session_state["sim"]
        if rep and "policies" in rep:
            pol = pd.DataFrame(rep["policies"])
            sm = rep["summary"]
            m = st.columns(3)
            m[0].metric("iROAS lift", f"{sm['iROAS_lift_pct']:.0f}%")
            m[1].metric("Sure-Thing spend saved", f"${sm['sure_thing_spend_saved_usd']:,.0f}")
            m[2].metric("Incremental conv. change", f"{sm['incremental_conversion_lift_pct']:.1f}%")
            show = pol[["policy", "total_spend", "budget_utilization_pct", "incremental_conversions", "iROAS", "iCPA",
                        "pct_budget_wasted_on_sure_things", "pct_budget_on_sleeping_dogs"]].round(2)
            st.dataframe(show.set_index("policy"), width="stretch")
            from plotly.subplots import make_subplots
            panels = [("incremental_conversions", "Incremental conversions"), ("iROAS", "iROAS"),
                      ("pct_budget_wasted_on_sure_things", "% spend wasted on Sure Things")]
            fig = make_subplots(rows=1, cols=3, subplot_titles=[t for _, t in panels])
            short = ["Std pCVR", "Raw Uplift", "Quadrant-Aware"]
            for i, (col, _) in enumerate(panels, 1):
                fig.add_bar(x=short, y=pol[col], row=1, col=i, marker_color=["#7f7f7f", "#ff7f0e", "#2ca02c"], showlegend=False)
            fig.update_layout(height=360)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"via {via}")
        else:
            st.error(f"Simulation failed: {rep}")
    else:
        st.info("Choose a budget and click **Run simulation**.")

# ------------------------------------------------------------------ Tab 6
with tabs[5]:
    FR = jload("flow_report")
    st.subheader("End-to-end flow: features → causal scoring → calibration → quadrant → bid → outcome")
    if not FR:
        st.info("Run `python run_pipeline.py --stage evaluate` to generate the flow report.")
    else:
        ov = FR["overall"]
        st.caption("5 flows × 2 real test-set users each. Examples are picked by rule (correctly classified users at different effect quantiles), "
                   "so they illustrate the mechanics; the flow-level and overall numbers cover **all** test users of that quadrant and are the evidence.")
        st.graphviz_chart("""
        digraph F { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontsize=11];
          S1 [label="1 Ingest &\\nfeatures"]; S2 [label="2 Causal scoring\\nX · DR · DragonNet"]; S3 [label="3 Calibration\\nisotonic + CACE"];
          S4 [label="4 Quadrant\\ndecision"]; S5 [label="5 Bid valuation\\n& shading"]; S6 [label="6 Outcome &\\nincrementality"];
          S1 -> S2 -> S3 -> S4 -> S5 -> S6; }""")
        fids = {f["id"]: f for f in FR["flows"]}
        pick = st.radio("Flow", [f"{i} · {f['title']}" for i, f in fids.items()], horizontal=True, key="flow_pick")
        fl = fids[pick.split(" · ")[0]]
        st.markdown(f"**Flow {fl['id']} — {fl['title']}.** {fl['description']}")
        for ex in fl["examples"]:
            st.markdown(f"#### Example {ex['label']} · test row #{ex['row_index']}")
            for r0 in range(0, 6, 3):
                cols = st.columns(3)
                for c, stg in zip(cols, ex["stages"][r0:r0 + 3]):
                    with c:
                        okn = sum(k["ok"] for k in stg["checks"])
                        st.markdown(f"**Stage {stg['id']} · {stg['title']}** &nbsp; {'✅' if okn == len(stg['checks']) else '❌'} {okn}/{len(stg['checks'])} checks")
                        st.table(pd.DataFrame({"metric": list(stg["metrics"]), "value": [str(v) for v in stg["metrics"].values()]}).set_index("metric"))
                        st.caption(stg["note"])
            o = ex["overall"]
            st.markdown(f"**Example overall → {o['verdict']}** (decision `{o['decision']}`, checks {o['checks passed']})")
            oc = st.columns(5)
            oc[0].metric("Spend saved vs pCVR / 1k imps", f"${o['spend saved vs pCVR per 1k ($)']:.2f}")
            oc[1].metric("Incremental conv. Δ / 1k", f"{o['incremental conv. Δ per 1k']:+.3f}")
            oc[2].metric("Sure-Thing waste avoided / 1k", f"${o['sure-thing waste avoided per 1k ($)']:.2f}")
            oc[3].metric("Negative-lift harm avoided / 1k", f"{o['negative-lift harm avoided per 1k (conv.)']:.3f} conv.")
            oc[4].metric("Forgone margin (holdout) / 1k", f"${o['forgone incremental margin per 1k ($)']:.2f}")
            st.divider()
        m = fl["flow_metrics"]
        st.markdown(f"#### Flow {fl['id']} overall — all {m['n_rows']:,} test users whose true quadrant is {fl['true_quadrant']}")
        fc = st.columns(5)
        fc[0].metric("Classified correctly", f"{m['classified_correctly_pct']:.0f}%")
        fc[1].metric("Spend / 1k imps: uplift", f"${m['uplift_spend_per_1k']:.2f}",
                     f"{-m['spend_saved_pct']:.0f}% vs pCVR ${m['pcvr_spend_per_1k']:.2f}" if m["spend_saved_pct"] is not None else None, delta_color="inverse")
        fc[2].metric("Incr. conv / 1k: uplift", f"{m['uplift_incremental_conv_per_1k']:+.3f}")
        fc[3].metric("Incr. conv / 1k: pCVR", f"{m['pcvr_incremental_conv_per_1k']:+.3f}")
        fc[4].metric("iROAS uplift / pCVR", f"{m['uplift_iROAS']:.2f} / {m['pcvr_iROAS']:.2f}" if m["uplift_iROAS"] and m["pcvr_iROAS"] else "n/a")
        st.write("Decision share:", {k: f"{100 * v:.0f}%" for k, v in m["decision_share"].items()})
        if fl["id"] == "E":
            st.info(f"ε = {m['epsilon']:.0%}: that share of would-be BIDs is withheld; forgone ≈ {m['forgone_incremental_conv_per_1k_at_eps']:.3f} incremental conversions per 1k Persuadable impressions.")

        st.markdown("### Overall metrics (all flows)")
        oc = st.columns(5)
        oc[0].metric("iROAS lift vs pCVR", f"{ov['iROAS_lift_pct']:.0f}%")
        oc[1].metric("Sure-Thing spend saved", f"${ov['sure_thing_spend_saved_usd']:,.0f}")
        oc[2].metric("Quadrant accuracy", f"{ov['quadrant_accuracy_pct']:.0f}%")
        oc[3].metric("Engine latency p50 / p95", f"{ov['latency']['p50_ms']:.1f} / {ov['latency']['p95_ms']:.1f} ms")
        oc[4].metric("Stage checks passed", f"{ov['checks_passed']}/{ov['checks_total']}")
        a, b2 = st.columns(2)
        a.write(f"Models (serving: **{ov['serving_model']}**)")
        a.dataframe(pd.DataFrame(ov["models"]).T.round(4), width="stretch")
        b2.write(f"Policy replay @ ${ov['budget']:,.0f}")
        b2.dataframe(pd.DataFrame(ov["policies"]).set_index("policy").round(2), width="stretch")
