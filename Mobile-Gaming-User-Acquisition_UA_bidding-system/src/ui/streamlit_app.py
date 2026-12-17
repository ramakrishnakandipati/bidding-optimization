"""UA Command Center: 5-tab Streamlit app wired to the Flask API and output/ artifacts."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.device import latency_percentiles, load_config  # noqa: E402

CFG = load_config()
OUT = ROOT / "output"
API = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
PAL = {"blue": "#5b9bff", "orange": "#ff9f5a", "green": "#4cc38a", "red": "#ff6b7a", "purple": "#a98bff", "grey": "#9aa4b2", "gold": "#e5b94a"}
STRAT = {"naive_cpi": ("Static CPI bidding", PAL["grey"]), "unshaded_value": ("Unshaded pIPM×pLTV", PAL["orange"]),
         "shaded_unpaced": ("Shaded (no pacing)", PAL["purple"]), "shaded_pid": ("Shaded + PID pacing", PAL["green"])}

st.set_page_config(page_title="Mobile Gaming UA Command Center", page_icon="🎮", layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.4rem;max-width:1500px}
div[data-testid="stMetricValue"]{font-size:1.55rem}
div[data-testid="stMetric"]{background:rgba(120,130,150,.10);border:1px solid rgba(120,130,150,.25);border-radius:10px;padding:10px 14px}
.hero{font-size:1.9rem;font-weight:700;margin-bottom:0}.sub{opacity:.7;margin-bottom:.8rem}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def api_get(path: str, timeout: float = 15):
    try:
        r = requests.get(f"{API}{path}", timeout=timeout)
        return r.json(), r.status_code
    except Exception as e:
        return {"error": str(e)}, 0


def api_post(path: str, body: dict, timeout: float = 120):
    t0 = time.perf_counter()
    try:
        r = requests.post(f"{API}{path}", json=body, timeout=timeout)
        return r.json(), r.status_code, (time.perf_counter() - t0) * 1000
    except Exception as e:
        return {"error": str(e)}, 0, 0.0


@st.cache_data(show_spinner=False)
def load_json_file(name: str):
    p = OUT / "metrics" / name
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    d = OUT / "data"
    imp = pd.read_parquet(d / "impressions.parquet")
    post = pd.read_parquet(d / "mmp_postbacks.parquet")
    return imp.merge(post, on="imp_id", how="left")


@st.cache_data(show_spinner=False)
def load_test() -> pd.DataFrame:
    return pd.read_parquet(OUT / "data" / "test_eval.parquet")


def plot(fig: go.Figure, h: int = 380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)


def gauge(value: float, title: str, rng: tuple, fmt: str = ".1%", color: str = PAL["green"]) -> go.Figure:
    f = go.Figure(go.Indicator(mode="gauge+number", value=value, title={"text": title, "font": {"size": 14}}, number={"valueformat": fmt},
                               gauge={"axis": {"range": list(rng)}, "bar": {"color": color}}))
    f.update_layout(height=190, margin=dict(l=20, r=20, t=40, b=0))
    return f


health, hs = api_get("/health", 5)
st.markdown('<p class="hero">🎮 Mobile Gaming UA Command Center</p><p class="sub">pIPM × pLTV valuation · censored first-price bid shading · PID pacing · GPU DCNv2+PLE+ZILLN</p>', unsafe_allow_html=True)
with st.sidebar:
    st.header("System")
    if hs == 200:
        st.success(f"API online · {health['device']}")
        st.caption(f"VRAM {health['vram']['used_vram_mb']:.0f}/{health['vram']['total_vram_mb']:.0f} MB · {health['precision']} · CUDA-graph {health['cuda_graph_serving']}")
        st.caption(f"Student `{health['models']['student']}`")
        st.caption(f"Live multipliers: pIPM ×{health['calibration']['pipm_multiplier']:.3f} · LTV ×{health['calibration']['ltv_multiplier']:.3f}")
    else:
        st.error(f"API offline at {API}")
    st.caption(f"Endpoint: `{API}` · Swagger: `{API}/apidocs/`")

TABS = ["1. RTB Bid Inspector", "2. Whale & Cohort Explorer", "3. Auction Strategy Simulator", "4. Distillation & Diagnostics", "5. API & Latency Monitor"]
tabs = st.tabs(TABS)
opts, _ = api_get("/v1/options")
if "publisher_genre" not in opts:
    opts = {"publisher_genre": ["4X Strategy"], "ad_format": ["Playable"], "device_tier": ["Flagship GPU"], "os": ["iOS", "Android"], "connection_type": ["Wi-Fi"], "country_tier": [1, 2, 3]}

# ================================================================== TAB 1
with tabs[0]:
    st.subheader("Real-time RTB bid inspector")
    c1, c2, c3, c4 = st.columns(4)
    genre = c1.selectbox("Publisher genre", opts["publisher_genre"], index=opts["publisher_genre"].index("4X Strategy") if "4X Strategy" in opts["publisher_genre"] else 0)
    tier = c2.selectbox("Device GPU tier", opts["device_tier"])
    fmt = c3.selectbox("Ad format", opts["ad_format"])
    os_ = c4.selectbox("OS", opts["os"])
    c5, c6, c7, c8 = st.columns(4)
    skan = c5.toggle("SKAN privacy (ATT opt-out / LAT)", value=(os_ == "iOS"), help="iOS SKAN 4.0 cohorts hide the exact device tier")
    floor = c6.slider("Floor price (eCPM $)", 0.5, 60.0, 6.0, 0.5)
    roas = c7.slider("Target ROAS", 0.8, 5.0, 1.5, 0.1)
    lam = c8.slider("PID pacing λ", 0.3, 1.6, 1.0, 0.05)
    c9, c10, c11, c12 = st.columns(4)
    hour = c9.slider("Hour of day", 0, 23, 21)
    conn = c10.selectbox("Connection", opts["connection_type"])
    ctry = c11.selectbox("Country tier", opts["country_tier"])
    cre = c12.text_input("Creative id", "cr_017")
    imp = {"publisher_bundle_id": "com.studio0042", "publisher_genre": genre, "ad_format": fmt, "creative_id": cre, "device_tier": tier, "os": os_,
           "skan_privacy_flag": int(skan), "connection_type": conn, "hour_of_day": hour, "country_tier": ctry, "floor_price_ecpm": floor}
    res, code, rtt = api_post("/v1/bid", {"impression": imp, "target_roas": roas, "pacing_lambda": lam, "include_surplus_curve": True}, 20)
    if code == 200:
        k = st.columns(6)
        k[0].metric("pIPM", f"{res['pIPM']:.2%}", help=f"pCTR {res['pCTR']:.1%} × pCTI {res['pCTI']:.1%}")
        k[1].metric("pLTV D30", f"${res['pLTV_D30']:,.2f}", f"D7 ${res['pLTV_D7']:,.2f}", delta_color="off")
        k[2].metric("Expected eCPM  E[V]", f"${res['expected_value_ecpm']:,.1f}")
        k[3].metric("Shaded bid  b*", f"${res['optimal_shaded_bid_ecpm']:,.1f}", f"-{1 - res['optimal_shaded_bid_ecpm'] / max(res['expected_value_ecpm'], 1e-9):.0%} vs E[V]", delta_color="off")
        k[4].metric("Win probability", f"{res['win_probability']:.0%}")
        k[5].metric("Decision", res["bid_decision"], f"{res['inference_latency_ms']:.2f} ms", delta_color="off")
        g1, g2, g3 = st.columns(3)
        g1.plotly_chart(gauge(min(res["whale_score"], 1.0), "Whale score  P(IAP ≥ $100)", (0, 1), ".1%", PAL["gold"]), use_container_width=True)
        g2.plotly_chart(gauge(res["pPay"], "Payer probability (D30)", (0, 1), ".1%", PAL["blue"]), use_container_width=True)
        g3.plotly_chart(gauge(res["expected_surplus_ecpm"], "Expected surplus (eCPM $)", (0, max(res["expected_value_ecpm"], 1)), ",.1f", PAL["green"]), use_container_width=True)
        sc = res.get("surplus_curve")
        if sc and res["expected_value_ecpm"] > floor:
            g = np.array(sc["bid_grid_ecpm"]); s = np.array(sc["surplus_ecpm"]); w = np.array(sc["win_probability"])
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=g, y=s, name="Surplus (E[V]−b)·F(b|x)", line=dict(color=PAL["blue"], width=3), fill="tozeroy", fillcolor="rgba(91,155,255,.12)"), secondary_y=False)
            fig.add_trace(go.Scatter(x=g, y=w, name="F(b|x) win probability", line=dict(color=PAL["orange"], dash="dash")), secondary_y=True)
            bstar = res["unpaced_shaded_bid_ecpm"]
            fig.add_vline(x=bstar, line=dict(color=PAL["green"], dash="dot", width=2), annotation_text=f"b* = ${bstar:,.1f}")
            fig.add_vline(x=res["expected_value_ecpm"], line=dict(color=PAL["red"], dash="dot"), annotation_text="E[V] (unshaded)", annotation_position="top left")
            fig.add_trace(go.Scatter(x=[bstar], y=[float(s[np.abs(g - bstar).argmin()])], mode="markers", marker=dict(size=13, color=PAL["green"]), name="optimal bid b*"), secondary_y=False)
            fig.update_xaxes(title="bid (eCPM $)"); fig.update_yaxes(title="expected surplus (eCPM $)", secondary_y=False); fig.update_yaxes(title="F(b|x)", range=[0, 1.02], secondary_y=True)
            fig.update_layout(title="Surplus optimisation curve (censored log-normal clearing-price model)")
            plot(fig, 400)
        else:
            st.info("E[V] is below the floor price → NO_BID (no positive-surplus bid exists).")
        with st.expander("Raw API response"):
            st.json({k: v for k, v in res.items() if k != "surplus_curve"})
    else:
        st.error(f"/v1/bid failed: {res}")

# ================================================================== TAB 2
with tabs[1]:
    st.subheader("Whale & high-retention cohort explorer")
    df = load_data()
    inst = df[df.installed == 1].copy()
    inst["segment"] = np.select([inst.ltv_d30 >= 100, inst.iap_d30 > 0], ["Whale (≥$100)", "Minnow/Dolphin ($2-50)"], "Non-payer (IAA only)")
    a, b = st.columns(2)
    h = go.Figure()
    for sname, col in zip(["Non-payer (IAA only)", "Minnow/Dolphin ($2-50)", "Whale (≥$100)"], [PAL["grey"], PAL["blue"], PAL["gold"]]):
        h.add_trace(go.Histogram(x=np.log10(inst[inst.segment == sname].ltv_d30), name=sname, marker_color=col, nbinsx=70))
    h.update_layout(barmode="stack", title="Heavy-tailed D30 LTV (log10 $)", yaxis_type="log")
    with a:
        plot(h)
    ev = load_json_file("evaluation.json")
    if ev:
        dl = pd.DataFrame(ev["ltv_all"]["decile_lift"])
        f = make_subplots(specs=[[{"secondary_y": True}]])
        f.add_trace(go.Bar(x=dl.decile, y=dl.lift, name="lift", marker_color=PAL["blue"]), secondary_y=False)
        f.add_trace(go.Scatter(x=dl.decile, y=dl.cum_share, name="cumulative revenue share", line=dict(color=PAL["green"], width=3)), secondary_y=True)
        f.update_layout(title=f"pLTV decile lift (top decile {dl.lift.iloc[0]:.1f}×, Gini {ev['ltv_all']['gini_d30']:.2f})")
        f.update_xaxes(title="predicted pLTV decile (1 = highest)"); f.update_yaxes(title="lift", secondary_y=False); f.update_yaxes(title="cum. revenue share", range=[0, 1.02], secondary_y=True)
        with b:
            plot(f)
    st.markdown("##### Segment heatmap")
    m1, m2, m3 = st.columns(3)
    metric = m1.selectbox("Metric", ["Mean D30 LTV ($)", "Whale rate (%)", "Payer rate (%)", "Installs per 1000 imps (IPM)"])
    rows = m2.selectbox("Rows", ["device_tier", "os", "ad_format", "country_tier"], index=0)
    cols = m3.selectbox("Columns", ["publisher_genre", "ad_format", "connection_type", "os"], index=0)
    dd = df.copy()
    dd["whale"] = (dd.ltv_d30 >= 100).astype(float) * 100
    dd["payer"] = (dd.iap_d30 > 0).astype(float) * 100
    ii = dd[dd.installed == 1]
    if metric.startswith("Mean"):
        pv = ii.pivot_table(index=rows, columns=cols, values="ltv_d30", aggfunc="mean")
    elif metric.startswith("Whale"):
        pv = ii.pivot_table(index=rows, columns=cols, values="whale", aggfunc="mean")
    elif metric.startswith("Payer"):
        pv = ii.pivot_table(index=rows, columns=cols, values="payer", aggfunc="mean")
    else:
        pv = dd.pivot_table(index=rows, columns=cols, values="installed", aggfunc="mean") * 1000
    fig = go.Figure(go.Heatmap(z=pv.values, x=[str(c) for c in pv.columns], y=[str(i) for i in pv.index], colorscale="Viridis", text=np.round(pv.values, 1), texttemplate="%{text}", colorbar=dict(title=metric)))
    fig.update_layout(title=f"{metric}: {rows} × {cols}")
    plot(fig, 360)
    cmp = []
    for name, mask in [("Flagship GPU × 4X Strategy × Playable", (ii.gt_device_tier == "Flagship GPU") & (ii.publisher_genre == "4X Strategy") & (ii.ad_format == "Playable")),
                       ("Flagship GPU × RPG × Playable", (ii.gt_device_tier == "Flagship GPU") & (ii.publisher_genre == "RPG") & (ii.ad_format == "Playable")),
                       ("Budget × Hyper-Casual × Interstitial", (ii.gt_device_tier == "Budget") & (ii.publisher_genre == "Hyper-Casual") & (ii.ad_format == "Interstitial")),
                       ("Budget × Hyper-Casual (any format)", (ii.gt_device_tier == "Budget") & (ii.publisher_genre == "Hyper-Casual")),
                       ("All installers", ii.installed == 1)]:
        s = ii[mask]
        cmp.append({"segment": name, "installers": len(s), "payer rate": f"{(s.iap_d30 > 0).mean():.1%}", "whale rate": f"{(s.ltv_d30 >= 100).mean():.2%}",
                    "mean D30 LTV": f"${s.ltv_d30.mean():,.2f}", "revenue share": f"{s.ltv_d30.sum() / ii.ltv_d30.sum():.1%}"})
    st.dataframe(pd.DataFrame(cmp), use_container_width=True, hide_index=True)

# ================================================================== TAB 3
with tabs[2]:
    st.subheader("Auction strategy & bid shading simulator")
    s1, s2, s3, s4 = st.columns(4)
    n_imp = s1.select_slider("Impressions", [5000, 10000, 20000, 30000, 40000], 20000)
    t_roas = s2.slider("Target ROAS", 0.8, 4.0, 1.5, 0.1, key="sim_roas")
    bfrac = s3.slider("Daily budget (fraction of unshaded spend)", 0.05, 1.0, 0.15, 0.05)
    seed = s4.number_input("Seed", 0, 9999, 0)

    @st.cache_data(show_spinner="Running GPU auction simulation…", ttl=600)
    def run_sim(n, r, b, sd):
        out, code, _ = api_post("/v1/simulate_auction", {"n_impressions": int(n), "target_roas": r, "budget_fraction": b, "seed": int(sd)})
        return out if code == 200 else {"error": out}

    sim = run_sim(n_imp, t_roas, bfrac, seed)
    if "results" in sim:
        R = sim["results"]
        cols = st.columns(4)
        for c, key in zip(cols, ["naive_cpi", "unshaded_value", "shaded_unpaced", "shaded_pid"]):
            r = R[key]
            c.metric(STRAT[key][0], f"${r['net_profit']:,.0f}", f"ROAS {r['roas_d30']:.2f} · whales {r['whale_capture_rate']:.0%}", delta_color="off")
        st.dataframe(pd.DataFrame([{"strategy": STRAT[k][0], "net profit $": round(r["net_profit"]), "spend $": round(r["spend"]), "D30 revenue $": round(r["revenue_d30"]),
                                    "actual D30 ROAS": round(r["roas_d30"], 2), "win rate": f"{r['win_rate']:.0%}", "whale capture": f"{r['whale_capture_rate']:.0%}",
                                    "installs": int(r["installs"]), "CPI $": round(r["cpi"], 2)} for k, r in R.items()]), use_container_width=True, hide_index=True)
        x = np.arange(1, len(sim["pacing"]["lambda"]) + 1) / len(sim["pacing"]["lambda"]) * 24
        a, b, c = st.columns(3)
        f1, f2, f3 = go.Figure(), go.Figure(), go.Figure()
        for k, tr in sim["trajectories"].items():
            lw = 4 if k == "shaded_pid" else 2
            f1.add_trace(go.Scatter(x=x, y=tr["cum_profit"], name=STRAT[k][0], line=dict(color=STRAT[k][1], width=lw)))
            f2.add_trace(go.Scatter(x=x, y=tr["cum_roas"], name=STRAT[k][0], line=dict(color=STRAT[k][1], width=lw)))
            f3.add_trace(go.Scatter(x=x, y=tr["cum_spend"], name=STRAT[k][0], line=dict(color=STRAT[k][1], width=lw)))
        f3.add_trace(go.Scatter(x=x, y=sim["pacing"]["target_cum_spend"], name="PID target", line=dict(color="white", dash="dash")))
        f3.add_hline(y=sim["budget"], line=dict(color=PAL["red"], dash="dot"), annotation_text="daily budget")
        f1.update_layout(title="Cumulative net profit ($)"); f2.update_layout(title="Cumulative D30 ROAS"); f3.update_layout(title="Budget pacing (cumulative spend)")
        for f in (f1, f2, f3):
            f.update_xaxes(title="hour of day")
        with a: plot(f1)
        with b: plot(f2)
        with c: plot(f3)
        lam_f = go.Figure(go.Scatter(x=x, y=sim["pacing"]["lambda"], line=dict(color=PAL["green"], width=3), fill="tozeroy", fillcolor="rgba(76,195,138,.12)"))
        lam_f.add_hline(y=1.0, line=dict(color=PAL["grey"], dash="dash")); lam_f.update_layout(title="PID bid multiplier λ_t", xaxis_title="hour of day")
        plot(lam_f, 260)
        st.caption(f"Budget ${sim['budget']:,.0f} · first-price auctions settled against held-out true clearing prices · revenue = realised D30 LTV · {sim['n_impressions']:,} impressions · simulated in {sim['elapsed_ms']:.0f} ms on GPU")
    else:
        st.error(sim)

# ================================================================== TAB 4
with tabs[3]:
    st.subheader("Teacher–student distillation & model diagnostics")
    tm, ev, hist = load_json_file("teacher_metrics.json"), load_json_file("evaluation.json"), load_json_file("training_history.json")
    if tm and ev:
        k = st.columns(5)
        k[0].metric("Teacher D30 R²", f"{tm['d30']['r2_raw']:.3f}", f"target > 0.70", delta_color="off")
        k[1].metric("Teacher payer AUC", f"{tm['d30']['payer_auc']:.3f}")
        k[2].metric("Student pIPM AUC", f"{ev['pipm_raw']['auc']:.3f}")
        k[3].metric("Student pLTV Gini (D30)", f"{ev['ltv_all']['gini_d30']:.3f}")
        k[4].metric("Pseudo-labelled installers", f"{tm['n_pseudo_labelled']:,}")
        a, b = st.columns(2)
        imp = pd.Series(tm["feature_importance_gain"]).head(14)[::-1]
        tele = {"tutorial_completed", "tutorial_duration_sec", "d0_sessions", "d1_retained", "d1_level_reached", "d0_ad_views", "d0_iap_count"}
        fi = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=[PAL["orange"] if i in tele else PAL["blue"] for i in imp.index]))
        fi.update_layout(title="Teacher gain importance (orange = D0/D1 telemetry)")
        with a: plot(fi, 420)
        ab = ev.get("ablation_no_distill")
        if ab:
            ms = ab["multi_seed"]
            bar = go.Figure()
            for arm, lab, col in (("distill", "Student + distillation", PAL["green"]), ("no_distill", "Student, mature cohorts only", PAL["grey"])):
                bar.add_trace(go.Bar(name=lab, x=["Gini (recent cohorts)", "Whale AUC (recent)", "Gini (all)"], marker_color=col,
                                     y=[ms[arm]["gini_recent"]["mean"], ms[arm]["whale_auc_recent"]["mean"], ms[arm]["gini_all"]["mean"]],
                                     error_y=dict(type="data", array=[ms[arm]["gini_recent"]["std"], ms[arm]["whale_auc_recent"]["std"], ms[arm]["gini_all"]["std"]])))
            bar.update_layout(barmode="group", title=f"Distillation ablation on fresh D1–D29 cohorts (mean ± std over {ab['n_seeds']} seeds)")
            with b: plot(bar, 420)
        st.image(str(OUT / "plots" / "student_teacher_alignment.png"), caption="Teacher vs student vs truth (left, mature) and student ↔ teacher pseudo-labels (right, recent cohorts)")
        st.image(str(OUT / "plots" / "calibration_reliability_curves.png"), caption="Calibration reliability: pIPM (ESMM), ZILLN payer probability, censored-shader win probability")
        hh = pd.DataFrame(hist["student"]["history"])
        c1, c2 = st.columns(2)
        fc = go.Figure()
        fc.add_trace(go.Scatter(x=hh.epoch, y=hh.train_loss, name="train", line=dict(color=PAL["blue"])))
        fc.add_trace(go.Scatter(x=hh.epoch, y=hh.val_total, name="val", line=dict(color=PAL["orange"])))
        if hist.get("student_no_distill"):
            h0 = pd.DataFrame(hist["student_no_distill"]["history"])
            fc.add_trace(go.Scatter(x=h0.epoch, y=h0.val_total, name="val (no distill)", line=dict(color=PAL["grey"], dash="dash")))
        fc.update_layout(title="GPU training convergence (student total loss)", xaxis_title="epoch")
        with c1: plot(fc, 340)
        sm = hist["student"]["meta"]
        with c2:
            st.markdown("**GPU training log**")
            st.dataframe(hh[["epoch", "train_loss", "val_esmm", "val_zilln", "val_total", "elapsed_s", "vram_mb"]].round(4), use_container_width=True, hide_index=True, height=300)
        st.caption(f"AMP={sm['amp']} · torch.compile={sm['compiled']} (falls back to eager when Triton is unavailable) · best epoch {sm['best_epoch']} · {sm['train_seconds']}s")
    else:
        st.warning("Run `python run_all.py` to generate metrics.")

# ================================================================== TAB 5
with tabs[4]:
    st.subheader("Production API & latency monitor")
    a, b = st.columns([1, 1])
    with a:
        st.markdown("**Health**")
        if hs == 200:
            st.json(health, expanded=False)
        st.markdown("**JSON payload tester → `POST /v1/bid`**")
        default = json.dumps({"impressions": [opts.get("example_impression", {})] * 2, "target_roas": 1.5, "pacing_lambda": 1.0}, indent=2)
        payload = st.text_area("Request body", default, height=260, key="payload")
        if st.button("Send request", type="primary"):
            try:
                body = json.loads(payload)
                out, code, rtt = api_post("/v1/bid", body, 20)
                st.caption(f"HTTP {code} · client round-trip {rtt:.1f} ms")
                st.json(out)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
    with b:
        st.markdown("**GPU inference latency (p50 / p95 / p99)**")
        n_req = st.select_slider("Load-test requests", [50, 100, 200, 500], 200)
        if st.button("Run load test"):
            test = load_test().sample(n_req, random_state=int(time.time()) % 1000)
            cols_ = ["publisher_bundle_id", "creative_id", "device_tier", "publisher_genre", "ad_format", "os", "skan_privacy_flag", "connection_type", "country_tier", "hour_of_day", "floor_price_ecpm"]
            rt, inf = [], []
            bar = st.progress(0.0)
            for i, rec in enumerate(test[cols_].to_dict("records")):
                jr, code, ms = api_post("/v1/bid", {"impression": rec}, 10)
                rt.append(ms)
                if code == 200:
                    inf.append(jr["inference_latency_ms"])
                if i % 20 == 0:
                    bar.progress((i + 1) / n_req)
            bar.empty()
            st.session_state["rtt"], st.session_state["inf"] = rt, inf
        lat, _ = api_get("/v1/latency")
        if st.session_state.get("inf"):                      # stats of this load test only (sequential, no queueing from other clients)
            lat = {"samples_ms": st.session_state["inf"], "stats": latency_percentiles(st.session_state["inf"]), "sla_ms": lat.get("sla_ms", 15.0)}
        if lat.get("samples_ms"):
            s = np.array(lat["samples_ms"])
            q = lat["stats"]
            m = st.columns(4)
            m[0].metric("p50", f"{q['p50_ms']:.2f} ms"); m[1].metric("p95", f"{q['p95_ms']:.2f} ms"); m[2].metric("p99", f"{q['p99_ms']:.2f} ms")
            m[3].metric("SLA", f"< {lat['sla_ms']:.0f} ms", "PASS" if q["p99_ms"] < lat["sla_ms"] else "FAIL", delta_color="normal" if q["p99_ms"] < lat["sla_ms"] else "inverse")
            hf = go.Figure(go.Histogram(x=s, nbinsx=50, marker_color=PAL["green"], name="server inference"))
            if st.session_state.get("rtt"):
                hf.add_trace(go.Histogram(x=st.session_state["rtt"], nbinsx=50, marker_color=PAL["orange"], opacity=0.6, name="client round-trip"))
            for lab, v in (("p50", q["p50_ms"]), ("p95", q["p95_ms"]), ("p99", q["p99_ms"])):
                hf.add_vline(x=v, line=dict(dash="dot", color="white"), annotation_text=lab)
            hf.add_vline(x=lat["sla_ms"], line=dict(color=PAL["red"]), annotation_text="SLA")
            hf.update_layout(barmode="overlay", title="Latency histogram (ms)", xaxis_title="ms")
            plot(hf, 340)
        else:
            st.info("No latency samples yet — send a request or run the load test.")
        st.markdown("**Live calibration (`POST /v1/calibrate`)**")
        cc1, cc2 = st.columns(2)
        dp = cc1.slider("Simulated install-rate drift", 0.6, 1.6, 1.25, 0.05)
        dl_ = cc2.slider("Simulated D7 LTV drift", 0.5, 1.5, 0.85, 0.05)
        k1, k2 = st.columns(2)
        if k1.button("Apply simulated MMP cohorts"):
            out, code, _ = api_post("/v1/calibrate", {"simulate": {"n_cohorts": 6, "drift_pipm": dp, "drift_ltv": dl_}}, 60)
            st.success(f"multipliers → pIPM ×{out['after']['pipm_multiplier']:.3f}, LTV ×{out['after']['ltv_multiplier']:.3f}") if code == 200 else st.error(out)
        if k2.button("Reset multipliers"):
            api_post("/v1/calibrate", {"reset": True})
            st.info("multipliers reset to 1.0")
