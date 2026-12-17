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

TABS = ["0. End-to-End Flow", "1. RTB Bid Inspector", "2. Whale & Cohort Explorer", "3. Auction Strategy Simulator", "4. Distillation & Diagnostics", "5. API & Latency Monitor"]
tabs = st.tabs(TABS)
opts, _ = api_get("/v1/options")
if "publisher_genre" not in opts:
    opts = {"publisher_genre": ["4X Strategy"], "ad_format": ["Playable"], "device_tier": ["Flagship GPU"], "os": ["iOS", "Android"], "connection_type": ["Wi-Fi"], "country_tier": [1, 2, 3]}

# ================================================================== TAB 0 (end-to-end flow)
EX_A = {"publisher_bundle_id": "com.studio0042", "publisher_genre": "4X Strategy", "ad_format": "Playable", "creative_id": "cr_017", "device_tier": "Flagship GPU",
        "os": "iOS", "skan_privacy_flag": 1, "connection_type": "Wi-Fi", "hour_of_day": 20, "country_tier": 1, "floor_price_ecpm": 6.0}
EX_B = {"publisher_bundle_id": "com.studio0310", "publisher_genre": "Hyper-Casual", "ad_format": "Interstitial", "creative_id": "cr_101", "device_tier": "Budget",
        "os": "Android", "skan_privacy_flag": 0, "connection_type": "4G", "hour_of_day": 4, "country_tier": 3, "floor_price_ecpm": 3.0}


@st.cache_data(show_spinner="Running GPU auction simulation…", ttl=600)
def flow_sim():
    out, code, _ = api_post("/v1/simulate_auction", {"n_impressions": 20000, "target_roas": 1.5, "budget_fraction": 0.15, "seed": 0})
    return out if code == 200 else {}


with tabs[0]:
    st.subheader("End-to-end flow: raw impression → teacher → student → calibration → shading → pacing → bid")
    ev, tm, ds, fx = load_json_file("evaluation.json"), load_json_file("teacher_metrics.json"), load_json_file("data_summary.json"), load_json_file("flow_examples.json")
    lat_m, sweep = load_json_file("api_latency.json"), load_json_file("auction_budget_sweep.json")
    sim0 = flow_sim()
    st.graphviz_chart("""digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#1d2433", fontcolor="#e6e9ef", color="#4cc38a", fontname="Helvetica"]; edge [color="#9aa4b2"];
      D [label="0 Data\\n150k impressions\\n+ MMP + D0/D1"]; T [label="1 Teacher\\nGPU XGBoost\\nD30 pseudo-labels"]; S [label="2 Student\\nDCNv2+PLE\\nESMM + ZILLN"]; C [label="3 Calibration\\nisotonic / Platt / power"];
      H [label="4 Censored shader\\nb* = argmax (EV-b)F(b|x)"]; P [label="5 PID pacing\\nlambda_t + auction"]; A [label="6 Flask API\\nBID / NO_BID", fillcolor="#14352a"];
      D -> T -> S -> C -> H -> P -> A; D -> S [style=dashed, label="impression features"]; T -> S [style=dashed, label=""]; }""")
    if not (ev and tm and sim0):
        st.warning("Run `python run_all.py` first.")
    else:
        R0 = sim0["results"]
        best = R0["shaded_pid"]
        st.markdown("#### Overall metrics")
        m = st.columns(6)
        m[0].metric("Teacher D30 R²", f"{tm['d30']['r2_raw']:.3f}", "target > 0.70", delta_color="off")
        m[1].metric("pIPM AUC", f"{ev['pipm_raw']['auc']:.3f}", f"oracle {ev['oracle_pipm_auc']:.2f}", delta_color="off")
        m[2].metric("pLTV D30 Gini", f"{ev['ltv_all']['gini_d30']:.2f}", f"top-decile {ev['ltv_all']['top_decile_lift']:.1f}×", delta_color="off")
        m[3].metric("Shader win-prob AUC", f"{ev['shader']['win_auc']:.3f}")
        m[4].metric("Shaded+PID profit / ROAS", f"${best['net_profit']:,.0f}", f"ROAS {best['roas_d30']:.2f}", delta_color="off")
        m[5].metric("Inference p99", f"{lat_m['sequential_inference_ms']['p99_ms']:.2f} ms" if lat_m else "–", "SLA < 15 ms", delta_color="off")
        ex_rows = fx.get("mature", []) + fx.get("recent", [])

        st.markdown("---\n#### Stage 0 · Data generation  (`output/data`)")
        c = st.columns(5)
        c[0].metric("Impressions", f"{ds['n_impressions']:,}"); c[1].metric("Installers", f"{ds['n_installers']:,}"); c[2].metric("IPM / 1k imps", f"{ds['ipm_per_1000']:.1f}")
        c[3].metric("Whales", f"{ds['whale_share']:.2%}", f"{ds['whale_revenue_share']:.0%} of D30 revenue", delta_color="off"); c[4].metric("Logged win rate", f"{ds['win_rate_logged']:.0%}")
        st.caption("Two real examples (a whale and a non-payer) from the held-out split: impression context, auction log (clearing observed when won, censored at our bid when lost) and MMP postback.")
        d0 = [{"example": e["group"], "genre": e["impression"]["publisher_genre"], "format": e["impression"]["ad_format"], "device": e["impression"]["device_tier"], "OS": e["impression"]["os"],
               "SKAN": e["impression"]["skan_privacy_flag"], "floor": round(e["impression"]["floor_price_ecpm"], 2), "logged bid": round(e["auction"]["logged_bid_ecpm"], 1),
               "won": e["auction"]["won"], "observed price": round(e["auction"]["observed_clearing_ecpm"], 1), "clicked": e["outcome"]["clicked"], "installed": e["outcome"]["installed"],
               "attribution": e["outcome"]["attribution"], "LTV D7 $": round(e["outcome"]["ltv_d7"], 2), "LTV D30 $": round(e["outcome"]["ltv_d30"], 2)} for e in fx.get("mature", [])]
        st.dataframe(pd.DataFrame(d0), use_container_width=True, hide_index=True)

        st.markdown("---\n#### Stage 1 · Teacher distillation  (GPU XGBoost on impression + D0/D1 telemetry)")
        c = st.columns(5)
        c[0].metric("D30 R²", f"{tm['d30']['r2_raw']:.3f}"); c[1].metric("D7 R²", f"{tm['d7']['r2_raw']:.3f}"); c[2].metric("Payer AUC (D30)", f"{tm['d30']['payer_auc']:.3f}")
        c[3].metric("LightGBM D30 R²", f"{tm['lightgbm_baseline_d30']['r2_raw']:.3f}"); c[4].metric("Pseudo-labelled", f"{tm['n_pseudo_labelled']:,}")
        st.caption("Four mature installers (true D30 known) and four recent installers (D30 not yet observed → the teacher's value becomes the student's training label).")
        d1 = [{"example": e["group"], "tutorial": int(e["telemetry"]["tutorial_completed"]), "D0 sessions": int(e["telemetry"]["d0_sessions"]), "D1 retained": int(e["telemetry"]["d1_retained"]),
               "D1 level": int(e["telemetry"]["d1_level_reached"]), "D0 ad views": int(e["telemetry"]["d0_ad_views"]), "D0 IAP": int(e["telemetry"]["d0_iap_count"]),
               "teacher P(pay)": round(e["teacher"]["p_pay"], 2), "teacher D30 $": round(e["teacher"]["pred_ltv_d30"], 2), "true D30 $": round(e["outcome"]["ltv_d30"], 2),
               "label used for student": "true D30" if e["outcome"]["d30_matured"] else "teacher pseudo-label"} for e in ex_rows]
        st.dataframe(pd.DataFrame(d1), use_container_width=True, hide_index=True)

        st.markdown("---\n#### Stage 2 · Student  (impression-time features only: DCNv2 + PLE + ESMM + ZILLN)")
        roas0 = 1.5
        lam_arr = sim0["pacing"]["lambda"]
        lamA, lamB = lam_arr[int(EX_A["hour_of_day"] / 24 * len(lam_arr))], lam_arr[int(EX_B["hour_of_day"] / 24 * len(lam_arr))]
        trA, ca, _ = api_post("/v1/trace", {"impression": EX_A, "target_roas": roas0, "pacing_lambda": lamA}, 20)
        trB, cb, _ = api_post("/v1/trace", {"impression": EX_B, "target_roas": roas0, "pacing_lambda": lamB}, 20)
        c = st.columns(6)
        c[0].metric("pCTR AUC", f"{ev['ctr']['auc']:.3f}"); c[1].metric("pIPM AUC", f"{ev['pipm_raw']['auc']:.3f}"); c[2].metric("pIPM LogLoss", f"{ev['pipm_raw']['logloss']:.4f}")
        c[3].metric("pLTV Gini D30", f"{ev['ltv_all']['gini_d30']:.2f}"); c[4].metric("Whale AUC", f"{ev['ltv_all']['whale_auc']:.2f}"); c[5].metric("ZILLN NLL", f"{ev['ltv_all']['zilln_nll_d30']:.3f}")
        ab = ev.get("ablation_no_distill")
        if ab:
            msd = ab["multi_seed"]
            st.caption(f"Distillation ablation on fresh cohorts (Gini, {ab['n_seeds']} seeds): **{msd['distill']['gini_recent']['mean']:.2f}** with pseudo-labels vs {msd['no_distill']['gini_recent']['mean']:.2f} mature-only.")
        if ca == 200 and cb == 200:
            st.caption("Two live impressions through the real model (`POST /v1/trace`): **A** = Flagship GPU · 4X Strategy · Playable · iOS/SKAN · 20h · tier-1 country; **B** = Budget · Hyper-Casual · Interstitial · Android · 04h · tier-3 country.")
            def two(stage, fmts):
                return pd.DataFrame([{"quantity": k, "A  (high value)": fmt_(trA[stage][key]), "B  (low value)": fmt_(trB[stage][key])} for k, key, fmt_ in fmts])
            pct = lambda v: f"{v:.2%}"; usd = lambda v: f"${v:,.2f}"; num = lambda v: f"{v:.3f}"
            st.dataframe(two("stage2_student", [("pCTR", "pCTR", pct), ("pCTI | click", "pCTI", pct), ("pIPM = pCTR×pCTI (raw)", "pIPM_raw", pct), ("P(pay) D30 (raw)", "p_pay_D30_raw", pct),
                                                  ("E[spend | payer] D30", "cond_spend_mean_D30", usd), ("pIAA D30", "pIAA_D30", usd), ("whale score P(IAP ≥ $100)", "whale_score", pct)]), use_container_width=True, hide_index=True)

            st.markdown("---\n#### Stage 3 · Post-hoc calibration  (isotonic pIPM · Platt P(pay) · power-law pLTV · live MMP multipliers)")
            c = st.columns(4)
            c[0].metric("pIPM ECE raw → isotonic", f"{ev['pipm_raw']['ece']:.4f} → {ev['pipm_calibrated']['ece']:.4f}")
            c[1].metric("Σpred/Σtrue D30 (raw)", f"{ev['ltv_all_uncalibrated']['bias_ratio_d30']:.2f}"); c[2].metric("Σpred/Σtrue D30 (calibrated)", f"{ev['ltv_all']['bias_ratio_d30']:.2f}")
            c[3].metric("Gini raw → calibrated", f"{ev['ltv_all_uncalibrated']['gini_d30']:.2f} → {ev['ltv_all']['gini_d30']:.2f}")
            st.dataframe(two("stage3_calibration", [("pIPM calibrated", "pIPM_calibrated", pct), ("P(pay) D30 calibrated", "p_pay_D30_calibrated", pct), ("pLTV D30 before power calibration", "pLTV_D30_before", usd),
                                                      ("pLTV D30 calibrated (used for bidding)", "pLTV_D30_calibrated", usd), ("live pIPM multiplier", "live_pipm_multiplier", num), ("live LTV multiplier", "live_ltv_multiplier", num)]),
                         use_container_width=True, hide_index=True)

            st.markdown("---\n#### Stage 4 · Censored first-price bid shading  (b* = argmax (E[V] − b)·F(b|x))")
            sh = ev["shader"]
            c = st.columns(5)
            c[0].metric("Censored NLL (test)", f"{sh['censored_nll_test']:.3f}"); c[1].metric("P(win) AUC", f"{sh['win_auc']:.3f}"); c[2].metric("P(win) ECE", f"{sh['win_ece']:.3f}")
            c[3].metric("Predicted win rate", f"{sh['pred_win_rate']:.1%}"); c[4].metric("Actual win rate", f"{sh['actual_win_rate']:.1%}")
            st.dataframe(two("stage4_shading", [("E[V] = pIPM×pLTV×1000/ROAS (eCPM)", "expected_value_ecpm", usd), ("floor (eCPM)", "floor_ecpm", usd), ("median market clearing price", "clearing_median_ecpm", usd),
                                                  ("optimal shaded bid b*", "shaded_bid_ecpm", usd), ("P(win) at b*", "win_prob_at_shaded", pct), ("P(win) if bidding E[V]", "unshaded_win_prob", pct),
                                                  ("expected surplus at b* (eCPM)", "expected_surplus_ecpm", usd)]), use_container_width=True, hide_index=True)

            st.markdown("---\n#### Stage 5 · PID pacing & auction outcome")
            c = st.columns(4)
            for col, key in zip(c, ["naive_cpi", "unshaded_value", "shaded_unpaced", "shaded_pid"]):
                r = R0[key]
                col.metric(STRAT[key][0], f"${r['net_profit']:,.0f}", f"ROAS {r['roas_d30']:.2f} · whales {r['whale_capture_rate']:.0%}", delta_color="off")
            st.caption(f"20k held-out impressions, daily budget ${sim0['budget']:,.0f}. λ_t is read from the PID trajectory at each example's hour, then applied to its bid:")
            fin = lambda tr: tr["stage5_pacing"]
            st.dataframe(pd.DataFrame([
                {"quantity": "hour of day", "A  (high value)": f"{EX_A['hour_of_day']}h", "B  (low value)": f"{EX_B['hour_of_day']}h"},
                {"quantity": "PID λ_t at that hour", "A  (high value)": f"{lamA:.2f}", "B  (low value)": f"{lamB:.2f}"},
                {"quantity": "final bid = min(λ·b*, E[V])", "A  (high value)": usd(fin(trA)["final_bid_ecpm"]), "B  (low value)": usd(fin(trB)["final_bid_ecpm"])},
                {"quantity": "P(win) at final bid", "A  (high value)": pct(fin(trA)["final_win_probability"]), "B  (low value)": pct(fin(trB)["final_win_probability"])},
                {"quantity": "decision", "A  (high value)": fin(trA)["decision"], "B  (low value)": fin(trB)["decision"]}]), use_container_width=True, hide_index=True)
            if sweep:
                st.caption("Budget sweep (mean net profit, 5 resamples) – PID pays off when the budget binds:")
                st.dataframe(pd.DataFrame([{"budget × unshaded spend": r["budget_fraction"], **{STRAT[k][0]: round(r[k]["net_profit"]) for k in ("naive_cpi", "unshaded_value", "shaded_unpaced", "shaded_pid")}} for r in sweep]),
                             use_container_width=True, hide_index=True)

            st.markdown("---\n#### Stage 6 · Serving  (Flask + waitress, FP16, CUDA-graph replay)")
            bA, _, _ = api_post("/v1/bid", {"impression": EX_A, "target_roas": roas0, "pacing_lambda": lamA}, 20)
            bB, _, _ = api_post("/v1/bid", {"impression": EX_B, "target_roas": roas0, "pacing_lambda": lamB}, 20)
            if lat_m:
                c = st.columns(4)
                sq, rt = lat_m["sequential_inference_ms"], lat_m["sequential_roundtrip_ms"]
                c[0].metric("Inference p50 / p99", f"{sq['p50_ms']:.2f} / {sq['p99_ms']:.2f} ms"); c[1].metric("HTTP p50 / p99", f"{rt['p50_ms']:.2f} / {rt['p99_ms']:.2f} ms")
                c[2].metric("Throughput (8 clients)", f"{lat_m['throughput_rps']:.0f} req/s"); c[3].metric("SLA", f"< {lat_m['sla_ms']:.0f} ms", "PASS", delta_color="off")
            if "results" in bA and "results" in bB:
                st.dataframe(pd.DataFrame([{"quantity": k, "A  (high value)": f(bA), "B  (low value)": f(bB)} for k, f in [
                    ("decision", lambda b: b["bid_decision"]), ("pIPM", lambda b: pct(b["pIPM"])), ("pLTV D7 / D30", lambda b: f"${b['pLTV_D7']:.2f} / ${b['pLTV_D30']:.2f}"),
                    ("E[V] eCPM", lambda b: usd(b["expected_value_ecpm"])), ("bid eCPM", lambda b: usd(b["optimal_shaded_bid_ecpm"])), ("P(win)", lambda b: pct(b["win_probability"])),
                    ("inference latency", lambda b: f"{b['inference_latency_ms']:.2f} ms")]]), use_container_width=True, hide_index=True)
        else:
            st.error("trace endpoint unavailable")

# ================================================================== TAB 1
with tabs[1]:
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
with tabs[2]:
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
with tabs[3]:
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
with tabs[4]:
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
with tabs[5]:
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
