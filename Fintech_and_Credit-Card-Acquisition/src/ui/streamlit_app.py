"""5-tab Streamlit dashboard. Talks to the Flask API; falls back to the in-process engine when the API is unreachable."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.features import DEVICES, LIQUIDITY, OSES, PUBLISHERS, SLOTS, SSPS  # noqa: E402

API_URL = os.environ.get("RTB_API_URL", "http://127.0.0.1:5000")
MET = ROOT / "output" / "metrics"
C_GOOD, C_BAD, C_BLUE, C_GREY = "#2E7D5B", "#C44E52", "#4C72B0", "#8C8C8C"
PRIOR = {"Travel_Rewards": .45, "Personal_Finance": .42, "Mainstream_News": .20, "Cash_Advance_Subprime": .03, "Gaming_Casual": .10}

st.set_page_config(page_title="Fintech RTB Bidder", page_icon="💳", layout="wide")
st.markdown("""<style>
.badge{display:inline-block;padding:.25rem .7rem;border-radius:999px;font-weight:600;font-size:.85rem;color:#fff}
.ok{background:#2E7D5B}.bad{background:#C44E52}.warn{background:#D98E04}.grey{background:#6b7280}
div[data-testid="stMetricValue"]{font-size:1.5rem}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- backend (API first, engine fallback)
@st.cache_resource(show_spinner="Loading engine (fallback mode)…")
def local_engine():
    from src.bidding.valuation_engine import FintechBiddingEngine
    e = FintechBiddingEngine.from_artifacts()
    e.warmup(20)
    return e


@st.cache_resource
def local_test_df() -> pd.DataFrame:
    from src.utils.gpu_utils import load_config
    d = pd.read_parquet(ROOT / "output" / "data" / "bid_requests.parquet")
    return d[d["event_day"] >= load_config()["data"]["val_end_day"]].reset_index(drop=True)


def api(method: str, path: str, payload: dict | None = None, timeout: float = 60) -> tuple[dict | None, str]:
    try:
        r = requests.request(method, API_URL + path, json=payload, timeout=timeout)
        if r.status_code < 400:
            return r.json(), "api"
    except requests.RequestException:
        pass
    return None, "engine"


def _record(p: dict) -> dict:
    r = {k: v for k, v in p.items() if k not in ("pacing_multiplier", "include_curves")}
    r.setdefault("request_id", None)
    if r.get("historical_publisher_approval_index") is None:
        r["historical_publisher_approval_index"] = PRIOR[r["publisher_category"]]
    return r


def bid(p: dict) -> tuple[dict, str]:
    j, src = api("POST", "/api/v1/bid", p, 10)
    if j is not None:
        return j, src
    return local_engine().bid_records([_record(p)], lam=p.get("pacing_multiplier"), include_curves=p.get("include_curves", False))[0], "engine"


def replay(n: int, budget_fraction: float, seed: int) -> tuple[dict, str]:
    j, src = api("POST", "/api/v1/simulation/auction-replay", {"n_impressions": n, "budget_fraction": budget_fraction, "seed": seed}, 300)
    if j is not None:
        return j, src
    from src.bidding.valuation_engine import simulate_auction_replay
    return simulate_auction_replay(local_engine(), local_test_df(), n, seed, None, budget_fraction), "engine"


def rd(name: str) -> Any:
    p = MET / name
    return json.loads(p.read_text()) if p.exists() else None


def cb_rows(action: str = "status", **kw) -> tuple[list[dict], str]:
    paths = {"status": ("GET", "/api/v1/circuit-breaker"), "inject": ("POST", "/api/v1/circuit-breaker/inject"), "reset": ("POST", "/api/v1/circuit-breaker/reset")}
    m, path = paths[action]
    j, src = api(m, path, kw or None, 10)
    if j is not None:
        return j["rows"], src
    e = local_engine()
    if action == "inject":
        e.breaker.inject_incentivized_spike(kw["publisher_category"], kw["ssp_id"], kw.get("n_applications", 150))
    elif action == "reset":
        e.breaker.reset()
        for r in (rd("publisher_oe.json") or {}).get("seed_events", []):
            e.breaker.record(r["publisher"], r["ssp"], r["expected"], r["observed"], r["n"])
    return e.breaker.snapshot(), "engine"


def trace(p: dict) -> dict:
    j, _ = api("POST", "/api/v1/trace", p, 10)
    if j is not None:
        return j
    return local_engine().trace(_record({k: v for k, v in p.items() if k != "simulate_oe"}), p.get("pacing_multiplier"), p.get("simulate_oe"))


def badge(text: str, cls: str) -> str:
    return f'<span class="badge {cls}">{text}</span>'


# ----------------------------------------------------------------------------- header
health, src = api("GET", "/health", timeout=5)
st.title("💳 Fintech & Credit-Card Acquisition — Expected-Approved-Value RTB")
c1, c2, c3 = st.columns([2, 2, 3])
c1.markdown("**Backend** " + badge("Flask API" if health else "direct engine fallback", "ok" if health else "warn"), unsafe_allow_html=True)
if health:
    c2.markdown(f"**GPU** {health.get('gpu_device_name')}  ·  CUDA {health.get('cuda_available')}")
    c3.markdown(f"**Single-request device** `{health.get('single_request_device')}` · warm latency {health.get('warm_inference_latency_ms', 0):.2f} ms")
else:
    from src.utils.gpu_utils import device_info
    c2.markdown(f"**Device** {device_info().get('name')}")

tabs = st.tabs(["1 · Live Bid Simulator", "2 · Adverse Selection Replay", "3 · Model Diagnostics", "4 · Supply Quality & Circuit Breaker", "5 · Fair Lending (ECOA)", "6 · End-to-End Flow"])

# ----------------------------------------------------------------------------- tab 1
with tabs[0]:
    st.subheader("Live RTB bid request & underwriting simulator")
    L, R = st.columns([1, 2.4])
    with L:
        pub = st.selectbox("Publisher vertical", PUBLISHERS, index=0, key="t1_pub")
        intent = st.slider("Credit-intent score", 0.0, 1.0, 0.72, 0.01, key="t1_int")
        clean = st.toggle("Clean-room match", value=True, key="t1_clean")
        lam = st.slider("PID pacing multiplier λ", -0.25, 3.0, 0.0, 0.05, key="t1_lam", help="b_final = b* / (1 + λ)")
        liq = st.select_slider("Liquidity bucket", LIQUIDITY, value="high", key="t1_liq")
        with st.expander("More request fields"):
            ssp = st.selectbox("SSP", SSPS, key="t1_ssp"); slot = st.selectbox("Ad slot", SLOTS, key="t1_slot")
            dev = st.selectbox("Device tier", DEVICES, index=2, key="t1_dev"); os_ = st.selectbox("OS", OSES, key="t1_os")
            hour = st.slider("Hour of day", 0, 23, 20, key="t1_hour"); trav = st.slider("In-market travel propensity", 0.0, 1.0, 0.65, key="t1_trav")
    payload = {"publisher_category": pub, "ssp_id": ssp, "ad_slot_position": slot, "content_credit_intent_score": intent, "device_tier": dev,
               "os_type": os_, "hour_of_day": hour, "is_weekend": 0, "clean_room_match_flag": int(clean), "in_market_travel_propensity": trav,
               "estimated_liquidity_bucket": liq, "pacing_multiplier": lam, "include_curves": True}
    res, src1 = bid(payload)
    with R:
        dec = res["bid_decision"]
        cls = {"BID": "ok", "DROP_UNPROFITABLE": "bad", "THROTTLED_CIRCUIT_BREAKER": "warn"}[dec]
        lat = res["inference_latency_ms"]
        st.markdown(f"Decision {badge(dec, cls)}  &nbsp; Latency {badge(f'{lat:.2f} ms ' + ('< 15 ms SLA' if lat < 15 else '> 15 ms'), 'ok' if lat < 15 else 'bad')}"
                    f"  &nbsp; source {badge(src1, 'grey')}", unsafe_allow_html=True)
        m = st.columns(6)
        m[0].metric("pCTR", f"{res['pCTR']:.2%}"); m[1].metric("pCVR | click", f"{res['pCVR']:.2%}"); m[2].metric("pApproval | app", f"{res['pApproval']:.2%}")
        m[3].metric("E[bounty | approval]", f"${res['expected_bounty']:.0f}"); m[4].metric("Gross EV (CPM)", f"${res['gross_ev_cpm']:.2f}")
        m[5].metric("Final bid (CPM)", f"${res['final_paced_bid_cpm']:.2f}", f"b* ${res['optimal_shaded_bid_cpm']:.2f}")
        f1, f2 = st.columns(2)
        stages = ["Impression", "Click", "Application", "Approval"]
        cum = [1, res["pCTR"], res["pCTR"] * res["pCVR"], res["pCTR"] * res["pCVR"] * res["pApproval"]]
        fig = go.Figure(go.Funnel(y=stages, x=[c * 1000 for c in cum], texttemplate="%{x:.2f}", marker={"color": [C_GREY, C_BLUE, "#66C2A5", C_GOOD]}))
        fig.update_layout(title="Funnel per 1,000 impressions (pCTR → pCVR → pApproval)", height=330, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
        f1.plotly_chart(fig, use_container_width=True)
        cu = res.get("curves")
        if cu:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=cu["bid_cpm"], y=cu["win_prob"], name="F_win(b|x)", line=dict(color=C_BLUE)), secondary_y=False)
            fig.add_trace(go.Scatter(x=cu["bid_cpm"], y=cu["surplus_cpm"], name="surplus (EV−b)·F", line=dict(color=C_GOOD)), secondary_y=True)
            fig.add_vline(x=res["optimal_shaded_bid_cpm"], line_dash="dash", line_color=C_GOOD, annotation_text="b*(x)")
            if res["final_paced_bid_cpm"] > 0:
                fig.add_vline(x=res["final_paced_bid_cpm"], line_dash="dot", line_color=C_BAD, annotation_text="final", annotation_position="bottom right")
            fig.update_xaxes(title="bid (CPM $)"); fig.update_yaxes(title="win probability", secondary_y=False); fig.update_yaxes(title="expected surplus (CPM $)", secondary_y=True)
            fig.update_layout(title="Clearing-price CDF & surplus optimisation", height=330, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white", legend=dict(orientation="h", y=-.25))
            f2.plotly_chart(fig, use_container_width=True)
        st.caption(f"Win probability at final bid: **{res['win_probability']:.1%}** · expected surplus **${res['expected_surplus_cpm']:.2f} CPM** · "
                   f"breaker: {res['circuit_breaker']['status']} · λ = {res['pacing_lambda']:.2f}")
        with st.expander("Raw API response"):
            st.json({k: v for k, v in res.items() if k != "curves"})

# ----------------------------------------------------------------------------- tab 2
with tabs[1]:
    st.subheader("Adverse selection & counterfactual replay — Naive CPA bidder vs Approval-Aware bidder")
    c = st.columns([1, 1, 1, 1])
    n_imp = c[0].select_slider("Impressions", [5000, 10000, 20000, 30000, 50000], value=20000, key="t2_n")
    bf = c[1].slider("Budget (fraction of naive full spend)", 0.1, 1.0, 0.4, 0.05, key="t2_bf")
    seed = c[2].number_input("Seed", 0, 10_000, 7, key="t2_seed")
    run = c[3].button("▶ Run replay", type="primary", key="t2_run")
    if run:
        with st.spinner("Replaying auctions on GPU…"):
            st.session_state["replay"], st.session_state["replay_src"] = replay(int(n_imp), float(bf), int(seed))
    rp = st.session_state.get("replay") or rd("auction_replay_default.json")
    if rp is None:
        st.info("Run the training pipeline to create the default replay.")
    else:
        n, a = rp["naive_cpa"], rp["approval_aware"]
        st.caption(f"{rp['n_impressions']:,} held-out impressions · shared budget ${rp['budget_usd']:,.0f} · ground-truth outcomes from the simulator"
                   + ("" if run or "replay" in st.session_state else " · (default saved run)"))
        k1, k2 = st.columns(2)
        for col, nm, d, color in ((k1, "Naive CPA bidder (ignores pApproval)", n, C_BAD), (k2, "Approval-aware ESMM + shading + PID", a, C_GOOD)):
            col.markdown(f"<h4 style='color:{color}'>{nm}</h4>", unsafe_allow_html=True)
            r1 = col.columns(3); r2 = col.columns(3)
            r1[0].metric("Spend", f"${d['spend_usd']:,.0f}"); r1[1].metric("Clicks", f"{d['clicks']:,}"); r1[2].metric("Applications", f"{d['applications']:,}")
            r2[0].metric("Approved cards", f"{d['approved_cards']:,}"); r2[1].metric("eCAC", "—" if not d["ecac_usd"] else f"${d['ecac_usd']:,.0f}")
            r2[2].metric("Net issuer surplus", f"${d['net_issuer_profit_usd']:,.0f}")
        u = rp["uplift"]
        st.success(f"eCAC reduction **{u['ecac_reduction_pct']:.0f}%** · net issuer profit **+${u['net_profit_delta_usd']:,.0f}**" if u["ecac_reduction_pct"] is not None else "n/a")
        pubs = PUBLISHERS
        fig = make_subplots(rows=1, cols=3, subplot_titles=("Spend by publisher ($)", "Approved cards by publisher", "Cost per approved card ($)"))
        for nm, key, color in (("Naive CPA", "naive_by_publisher", C_BAD), ("Approval-aware", "aware_by_publisher", C_GOOD)):
            by = rp[key]
            fig.add_trace(go.Bar(x=pubs, y=[by.get(p, {}).get("spend_usd", 0) for p in pubs], name=nm, marker_color=color, legendgroup=nm), row=1, col=1)
            fig.add_trace(go.Bar(x=pubs, y=[by.get(p, {}).get("approved_cards", 0) for p in pubs], name=nm, marker_color=color, showlegend=False, legendgroup=nm), row=1, col=2)
            fig.add_trace(go.Bar(x=pubs, y=[(by[p]["spend_usd"] / by[p]["approved_cards"]) if p in by and by[p]["approved_cards"] else None for p in pubs],
                                 name=nm, marker_color=color, showlegend=False, legendgroup=nm), row=1, col=3)
        fig.update_layout(height=380, barmode="group", template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-.3))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The subprime click-trap: highest clicks & applications per dollar for a CPA bidder, but ≈2% of applicants are approved — the naive bidder funds it, the approval-aware bidder skips it.")
        pid = pd.DataFrame(rp["pid_trace"])
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=pid["hour"], y=pid["spend_usd"], name="actual spend", line=dict(color=C_GOOD)), secondary_y=False)
        fig.add_trace(go.Scatter(x=pid["hour"], y=pid["planned_usd"], name="plan", line=dict(color=C_GREY, dash="dash")), secondary_y=False)
        fig.add_trace(go.Scatter(x=pid["hour"], y=pid["lambda"], name="λ_t", line=dict(color=C_BAD)), secondary_y=True)
        fig.update_layout(title="PID pacing over 24h", height=320, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------- tab 3
with tabs[2]:
    st.subheader("Model performance & calibration diagnostics")
    mm = rd("model_metrics.json")
    if mm is None:
        st.info("Run the training pipeline first.")
    else:
        st.caption("Evaluated on held-out days with simulator ground truth; CVR/approval use latent counterfactual labels so the entire impression space is scored (what a bidder needs).")
        rows = []
        for name, key in (("ESMM DCNv2+PLE (calibrated)", "esmm_calibrated"), ("ESMM DCNv2+PLE (raw)", "esmm_raw"), ("XGBoost CUDA (staged)", "xgboost_cuda")):
            for h, lab in (("ctr", "pCTR"), ("cvr", "pCVR | click"), ("approval", "pApproval | app"), ("approved_per_impression", "Approved / impression")):
                e = mm[key][h]
                rows.append({"model": name, "head": lab, "ROC-AUC": e["roc_auc"], "PR-AUC": e["pr_auc"], "LogLoss": e["logloss"], "ECE": e["ece"]})
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({"ROC-AUC": "{:.3f}", "PR-AUC": "{:.4f}", "LogLoss": "{:.4f}", "ECE": "{:.4f}"}), use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        for col, met in ((c1, "ROC-AUC"), (c2, "PR-AUC")):
            fig = go.Figure()
            for name, color in (("ESMM DCNv2+PLE (calibrated)", C_GOOD), ("XGBoost CUDA (staged)", "#DD8452")):
                d = df[df["model"] == name]
                fig.add_trace(go.Bar(x=d["head"], y=d[met], name=name, marker_color=color))
            fig.update_layout(title=met, barmode="group", height=330, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-.25))
            col.plotly_chart(fig, use_container_width=True)
        st.markdown("##### Reliability (calibration) diagrams")
        cols = st.columns(3)
        for col, (h, c) in zip(cols, mm["reliability_curves"].items()):
            fig = go.Figure()
            mx = max(max(v["mean_pred"]) for v in c.values())
            fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color="black", dash="dash"), name="perfect"))
            for k, color in (("esmm_raw", C_BLUE), ("esmm_calibrated", C_GOOD), ("xgb", "#DD8452")):
                fig.add_trace(go.Scatter(x=c[k]["mean_pred"], y=c[k]["frac_pos"], mode="lines+markers", name=k.replace("_", " "), line=dict(color=color)))
            fig.update_layout(title=f"p{h.upper()}", height=320, template="plotly_white", xaxis_title="mean predicted", yaxis_title="observed", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-.3))
            col.plotly_chart(fig, use_container_width=True)
        ab = mm["delayed_feedback_ablation"]
        st.markdown(f"##### Delayed-feedback ablation — pApproval  ·  {ab['train_pending_share_of_applications']:.1%} of training applications had a pending underwriting decision")
        adf = pd.DataFrame(ab["variants"]).T.reset_index().rename(columns={"index": "label handling", "roc_auc": "ROC-AUC", "logloss": "LogLoss", "ece": "ECE", "funnel_weighted_bias_pct": "bias vs truth (%)", "rmse_vs_truth": "RMSE vs true p"})
        st.dataframe(adf.style.format({c: "{:.3f}" for c in adf.columns[1:]}), use_container_width=True, hide_index=True)
        sh = mm["bid_shader"]
        st.markdown("##### Censored bid shader")
        s = st.columns(5)
        s[0].metric("Test NLL", f"{sh['test_nll']:.3f}", f"{sh['test_nll'] - sh['global_lognormal_nll']:.2f} vs global", delta_color="inverse")
        s[1].metric("Win-prob AUC", f"{sh['win_prob_auc']:.3f}"); s[2].metric("Win-rate pred / obs", f"{sh['winrate_pred']:.3f} / {sh['winrate_obs']:.3f}")
        s[3].metric("Win-prob ECE", f"{sh['win_prob_ece']:.4f}"); s[4].metric("μ MAE vs truth", f"{sh['mu_mae_vs_truth']:.3f}")
        h = pd.DataFrame(mm["esmm_history"])
        fig = go.Figure([go.Scatter(x=h["epoch"], y=h["train_loss"], name="train"), go.Scatter(x=h["epoch"], y=h["val_loss"], name="val")])
        fig.update_layout(title="ESMM joint loss", height=280, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------- tab 4
with tabs[3]:
    st.subheader("Supply quality & circuit-breaker monitor")
    st.caption("OE = Σ observed approvals / Σ predicted pApproval over a rolling window of decided applications. OE < 0.65 → bid penalty (× OE/0.65); OE < 0.40 → hard throttle.")
    c = st.columns([2, 2, 2, 2, 2])
    ip = c[0].selectbox("Publisher", PUBLISHERS, index=1, key="t4_pub"); isp = c[1].selectbox("SSP", SSPS, key="t4_ssp")
    n_ap = c[2].slider("Spike size (applications)", 50, 600, 300, 10, key="t4_n")
    if c[3].button("🚨 Inject bot / incentivised spike", key="t4_inj"):
        cb_rows("inject", publisher_category=ip, ssp_id=isp, n_applications=int(n_ap))
    if c[4].button("↺ Reset breaker", key="t4_rst"):
        cb_rows("reset")
    rows, _ = cb_rows("status")
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No breaker state yet.")
    else:
        def tint(v):
            return {"THROTTLE": "background-color:#f6d5d6", "PENALTY": "background-color:#fbe8c4", "OK": ""}.get(v, "")
        st.dataframe(df.style.map(tint, subset=["status"]).format({"oe_ratio": "{:.2f}", "expected_approvals": "{:.1f}", "observed_approvals": "{:.1f}"}, na_rep="n/a (insufficient data)"),
                     use_container_width=True, hide_index=True)
        d2 = df[df["oe_ratio"].notna()]
        if len(d2):
            fig = go.Figure(go.Bar(x=d2["key"], y=d2["oe_ratio"], marker_color=[C_BAD if s == "THROTTLE" else "#D98E04" if s == "PENALTY" else C_GOOD for s in d2["status"]],
                                   text=d2["status"], textposition="outside"))
            fig.add_hline(y=0.65, line_dash="dash", annotation_text="penalty 0.65"); fig.add_hline(y=0.40, line_dash="dot", line_color=C_BAD, annotation_text="throttle 0.40")
            fig.update_layout(title="Observed / Expected approval ratio by publisher & SSP", height=340, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)
    probe = {"publisher_category": ip, "ssp_id": isp, "ad_slot_position": "above_fold", "content_credit_intent_score": .7, "device_tier": "high", "os_type": "ios",
             "hour_of_day": 20, "is_weekend": 0, "clean_room_match_flag": 1, "in_market_travel_propensity": .5, "estimated_liquidity_bucket": "high"}
    pr, _ = bid(probe)
    st.markdown(f"Probe bid on **{ip} / {isp}** → {badge(pr['bid_decision'], {'BID': 'ok', 'DROP_UNPROFITABLE': 'bad', 'THROTTLED_CIRCUIT_BREAKER': 'warn'}[pr['bid_decision']])}"
                f"  · breaker {pr['circuit_breaker']['status']} (× {pr['circuit_breaker']['multiplier']:.2f}) · final bid ${pr['final_paced_bid_cpm']:.2f} CPM", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- tab 5
with tabs[4]:
    st.subheader("Fair Lending (ECOA) & governance audit")
    au, _ = api("GET", "/api/v1/governance/audit", timeout=10)
    ec = (au or {}).get("ecoa_fair_lending") or rd("ecoa_audit.json")
    if ec is None:
        st.info("Run the training pipeline first.")
    else:
        fe = ec["feature_exclusion"]
        c = st.columns(4)
        c[0].markdown("**Feature exclusion**<br>" + badge("PASS" if fe["passed"] else "FAIL", "ok" if fe["passed"] else "bad"), unsafe_allow_html=True)
        c[1].markdown("**AIR ≥ 0.80**<br>" + badge("PASS" if ec["air_passed"] else "FAIL", "ok" if ec["air_passed"] else "bad"), unsafe_allow_html=True)
        c[2].markdown("**Overall**<br>" + badge("COMPLIANT" if ec["compliant"] else "REVIEW", "ok" if ec["compliant"] else "bad"), unsafe_allow_html=True)
        c[3].metric("Min AIR", f"{ec['selection_parity']['min_air']:.3f}")
        st.write(f"Protected columns **{', '.join(fe['protected_columns'])}** — leaked into features: **{fe['leaked_columns'] or 'none'}**; "
                 f"model input width {fe['tensor_width']} = schema {fe['expected_width']} ({'match' if fe['tensor_width_matches_schema'] else 'MISMATCH'}).")
        air = ec["selection_parity"]["air"]
        fig = make_subplots(rows=1, cols=len(air), specs=[[{"type": "indicator"}] * len(air)])
        for i, (g, v) in enumerate(air.items()):
            fig.add_trace(go.Indicator(mode="gauge+number", value=v, title={"text": f"{g}<br><span style='font-size:.7em'>selection {ec['selection_parity']['selection_rate'][g]:.1%}</span>"},
                                       gauge={"axis": {"range": [0, 1.1]}, "bar": {"color": C_GOOD if v >= .8 else C_BAD},
                                              "threshold": {"line": {"color": "black", "width": 3}, "value": 0.8}}), row=1, col=i + 1)
        fig.update_layout(height=290, margin=dict(l=20, r=20, t=60, b=10), template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
        c1, c2 = st.columns(2)
        c1.markdown("**AIR within each publisher** (controls for inventory mix)")
        c1.dataframe(pd.DataFrame({"publisher": list(ec["min_air_within_publisher"]), "min AIR": list(ec["min_air_within_publisher"].values())}).style.format({"min AIR": "{:.3f}"}), hide_index=True, use_container_width=True)
        c2.markdown("**Proxy-leakage check** — AUC of the bid score predicting each cohort (0.5 = no signal)")
        c2.dataframe(pd.DataFrame({"cohort": list(ec["proxy_leakage_auc"]), "AUC": list(ec["proxy_leakage_auc"].values())}).style.format({"AUC": "{:.3f}"}), hide_index=True, use_container_width=True)
        st.caption(ec["decision_rule"])
        bundle = au or {"ecoa_fair_lending": ec, "publisher_oe": (rd("publisher_oe.json") or {}).get("table")}
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Compliance audit (JSON)", json.dumps(bundle, indent=2), "ecoa_governance_audit.json", "application/json", key="dl_json")
        rep = pd.DataFrame({"cohort": list(air), "selection_rate": [ec["selection_parity"]["selection_rate"][g] for g in air], "air": list(air.values()),
                            "n": [ec["selection_parity"]["n"][g] for g in air]})
        d2.download_button("⬇ AIR table (CSV)", rep.to_csv(index=False), "ecoa_air.csv", "text/csv", key="dl_csv")
        if au:
            st.markdown("##### Calibration summary")
            st.json(au["calibration"])

# ----------------------------------------------------------------------------- tab 6
BASE = {"ssp_id": "ssp_alpha", "ad_slot_position": "above_fold", "device_tier": "high", "os_type": "ios", "hour_of_day": 20, "is_weekend": 0,
        "clean_room_match_flag": 1, "in_market_travel_propensity": 0.5, "estimated_liquidity_bucket": "high", "content_credit_intent_score": 0.7}
FLOWS: dict[str, dict] = {
    "A · Prime impression → profitable BID": {
        "story": "High-intent, clean-room-matched inventory on a rewards / personal-finance publisher: every stage agrees and the bidder shades below value.",
        "examples": [("A1 Travel_Rewards · prime liquidity", {**BASE, "publisher_category": "Travel_Rewards", "estimated_liquidity_bucket": "prime", "content_credit_intent_score": 0.8, "in_market_travel_propensity": 0.8}),
                     ("A2 Personal_Finance · high intent", {**BASE, "publisher_category": "Personal_Finance", "ssp_id": "ssp_beta", "content_credit_intent_score": 0.85, "device_tier": "mid", "os_type": "android"})]},
    "B · Subprime CPA trap → DROP_UNPROFITABLE": {
        "story": "Huge click and application propensity but ≈0 approval: a CPA bidder would pay up, the approval-aware valuation collapses to cents of EV.",
        "examples": [("B1 Subprime · intent 0.95, low liquidity", {**BASE, "publisher_category": "Cash_Advance_Subprime", "ssp_id": "ssp_zeta", "content_credit_intent_score": 0.95, "estimated_liquidity_bucket": "low", "clean_room_match_flag": 0, "ad_slot_position": "interstitial"}),
                     ("B2 Subprime · clean-room match, medium liquidity", {**BASE, "publisher_category": "Cash_Advance_Subprime", "ssp_id": "ssp_epsilon", "content_credit_intent_score": 0.8, "estimated_liquidity_bucket": "medium", "device_tier": "low"})]},
    "C · Supply-quality breaker → PENALTY / THROTTLE": {
        "story": "Same kind of good traffic, but the publisher/SSP's observed-to-expected approval ratio has collapsed (what-if OE, no live state change).",
        "examples": [("C1 Personal_Finance · OE 0.55 (penalty band)", {**BASE, "publisher_category": "Personal_Finance", "content_credit_intent_score": 0.75, "simulate_oe": 0.55}),
                     ("C2 Travel_Rewards · OE 0.30 (hard throttle)", {**BASE, "publisher_category": "Travel_Rewards", "ssp_id": "ssp_beta", "simulate_oe": 0.30})]},
    "D · Budget / eCAC pacing pressure (λ)": {
        "story": "Same kind of valuation, different PID state: overspending raises λ (bid down), under-delivery lowers it (bid up toward b*).",
        "examples": [("D1 Travel_Rewards · λ = +1.0 (overspending)", {**BASE, "publisher_category": "Travel_Rewards", "pacing_multiplier": 1.0, "content_credit_intent_score": 0.8}),
                     ("D2 Personal_Finance · λ = −0.2 (under-delivering)", {**BASE, "publisher_category": "Personal_Finance", "ssp_id": "ssp_beta", "pacing_multiplier": -0.2, "content_credit_intent_score": 0.85})]},
}


def stage_metrics() -> dict[str, str]:
    mm, ec, rp, oe = rd("model_metrics.json"), rd("ecoa_audit.json"), rd("auction_replay_default.json"), rd("publisher_oe.json")
    if not (mm and ec and rp):
        return {}
    e, x, sh = mm["esmm_calibrated"], mm["xgboost_cuda"], mm["bid_shader"]
    a = rp["approval_aware"]
    fe = ec["feature_exclusion"]
    return {
        "features": f"protected leaked: {fe['leaked_columns'] or 'none'} · width {fe['tensor_width']} = schema {fe['expected_width']} · {'PASS' if fe['passed'] else 'FAIL'}",
        "heads": f"ROC-AUC pCTR {e['ctr']['roc_auc']:.3f} · pCVR {e['cvr']['roc_auc']:.3f} · pApproval {e['approval']['roc_auc']:.3f} (XGB {x['ctr']['roc_auc']:.3f}/{x['cvr']['roc_auc']:.3f}/{x['approval']['roc_auc']:.3f})",
        "calibration": "ECE raw→final " + " · ".join(f"{h} {mm['esmm_raw'][h]['ece']:.4f}→{e[h]['ece']:.4f} ({mm['calibration'][h]['choice']})" for h in ("ctr", "cvr", "approval")),
        "valuation": f"approved/impression ROC-AUC {e['approved_per_impression']['roc_auc']:.3f} (XGB {x['approved_per_impression']['roc_auc']:.3f}) · bounty MAE ${e['bounty_mae_usd_on_approved']:.0f}",
        "clearing": f"test NLL {sh['test_nll']:.3f} (global log-normal {sh['global_lognormal_nll']:.3f}) · win AUC {sh['win_prob_auc']:.3f} · win-rate pred/obs {sh['winrate_pred']:.3f}/{sh['winrate_obs']:.3f}",
        "shading": f"replay win rate {a['win_rate']:.0%} · cost per application ${a['cost_per_application_usd']:.0f} (naive ${rp['naive_cpa']['cost_per_application_usd']:.0f})",
        "pacing": f"replay spend ${a['spend_usd']:,.0f} of ${rp['budget_usd']:,.0f} budget · λ range {min(t['lambda'] for t in rp['pid_trace']):.2f}…{max(t['lambda'] for t in rp['pid_trace']):.2f}",
        "breaker": "penalty < 0.65, throttle < 0.40 · seeded OE: " + ", ".join(f"{r['key']} {r['oe_ratio']:.2f}" for r in (oe or {}).get("table", []) if r["dimension"] == "publisher" and r["oe_ratio"] is not None and r["applications"] >= 60),
        "decision": f"replay eCAC ${a['ecac_usd']:.0f} vs naive ${rp['naive_cpa']['ecac_usd']:.0f} · ECOA min AIR {ec['selection_parity']['min_air']:.2f} · warm latency {mm['warm_latency_ms']:.1f} ms",
    }


def flow_graph(t: dict) -> str:
    d, hc, hr, v, cp, sh, pc, br = t["decision"], t["heads_calibrated"], t["heads_raw"], t["valuation"], t["clearing_price"], t["shading"], t["pacing"], t["breaker"]
    col = {"BID": "#d6eadf", "DROP_UNPROFITABLE": "#f6d5d6", "THROTTLED_CIRCUIT_BREAKER": "#fbe8c4"}[d["bid_decision"]]
    bcol = {"OK": "#d6eadf", "PENALTY": "#fbe8c4", "THROTTLE": "#f6d5d6"}[br["status"]]
    nl = "\\n"
    oe_txt = "n/a" if br["oe_ratio"] is None else format(br["oe_ratio"], ".2f")
    fc = t["features"]
    labels = [
        (f"1 Request{nl}{fc['categorical']['publisher_category']} · {fc['categorical']['ssp_id']}{nl}intent {fc['continuous']['content_credit_intent_score']:.2f} · protected attrs: none", "#eef2f7"),
        (f"2 ESMM DCNv2+PLE (raw){nl}pCTR {hr['pCTR']:.2%} · pCVR {hr['pCVR']:.1%}{nl}pApproval {hr['pApproval']:.1%} · bounty ${hr['bounty_usd']:.0f}", "#eef2f7"),
        (f"3 Isotonic calibration{nl}pCTR {hc['pCTR']:.2%} · pCVR {hc['pCVR']:.1%} · pApproval {hc['pApproval']:.1%}", "#eef2f7"),
        (f"4 Valuation V_imp{nl}P(approved card) {v['p_click_app_approve']:.4%}{nl}EV ${v['gross_ev_cpm']:.1f} CPM", "#e3eefc"),
        (f"5 Clearing-price model{nl}median ${cp['median_cpm']:.0f} · p90 ${cp['p90_cpm']:.0f} CPM", "#eef2f7"),
        (f"6 Surplus-max shading{nl}b* ${sh['b_star_cpm']:.1f} · win {sh['win_prob_at_b_star']:.0%}{nl}surplus ${sh['expected_surplus_cpm']:.1f} (-{sh['shading_discount_pct']:.0f}% vs EV)", "#eef2f7"),
        (f"7 PID pacing λ={pc['lambda']:+.2f}{nl}b*/(1+λ) = ${pc['paced_bid_cpm']:.1f}", "#eef2f7"),
        (f"8 Circuit breaker: {br['status']}{nl}OE {oe_txt} · x{br['multiplier']:.2f}", bcol),
        (f"9 {d['bid_decision']}{nl}final ${d['final_bid_cpm']:.1f} CPM · win {d['win_probability']:.0%}", col),
    ]
    nodes = " ".join(f'n{i} [label="{lab}", fillcolor="{fill}"];' for i, (lab, fill) in enumerate(labels))
    return ('digraph G { rankdir=TB; nodesep=0.25; ranksep=0.25; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#9aa5b1"]; '
            + nodes + " n0->n1->n2->n3->n5->n6->n7->n8; n4->n5; }")


with tabs[5]:
    st.subheader("End-to-end flow — from bid request to decision, with the metric behind every stage")
    SM = stage_metrics()
    flow_name = st.radio("Scenario flow", list(FLOWS), horizontal=True, key="t6_flow")
    fl = FLOWS[flow_name]
    st.caption(fl["story"])
    cols = st.columns(len(fl["examples"]))
    for col, (label, payload) in zip(cols, fl["examples"]):
        t = trace(payload)
        d = t["decision"]
        with col:
            st.markdown(f"**{label}**  " + badge(d["bid_decision"], {"BID": "ok", "DROP_UNPROFITABLE": "bad", "THROTTLED_CIRCUIT_BREAKER": "warn"}[d["bid_decision"]])
                        + f" &nbsp; {badge(str(t['latency_ms']) + ' ms', 'grey')}", unsafe_allow_html=True)
            st.graphviz_chart(flow_graph(t), use_container_width=True)
            hr_, hc_, vv, cp_, sh_, pc_, br_ = t["heads_raw"], t["heads_calibrated"], t["valuation"], t["clearing_price"], t["shading"], t["pacing"], t["breaker"]
            rows = [("1 Request / features", f"{t['features']['encoded_width']} encoded dims; protected attributes used: {t['features']['protected_attributes_used']}", SM.get("features", "")),
                    ("2 ESMM heads (raw)", f"pCTR {hr_['pCTR']:.2%} · pCVR {hr_['pCVR']:.1%} · pApproval {hr_['pApproval']:.1%} · bounty ${hr_['bounty_usd']:.0f}", SM.get("heads", "")),
                    ("3 Calibration", f"pCTR {hc_['pCTR']:.2%} · pCVR {hc_['pCVR']:.1%} · pApproval {hc_['pApproval']:.1%}", SM.get("calibration", "")),
                    ("4 Valuation", f"V_imp ${vv['value_per_impression_usd']:.4f}/imp = EV ${vv['gross_ev_cpm']:.2f} CPM", SM.get("valuation", "")),
                    ("5 Clearing-price model", f"μ={cp_['mu']:.2f}, σ={cp_['sigma']:.2f} → median ${cp_['median_cpm']:.0f} CPM", SM.get("clearing", "")),
                    ("6 Surplus shading", f"b*=${sh_['b_star_cpm']:.2f}, F(b*)={sh_['win_prob_at_b_star']:.1%}, surplus ${sh_['expected_surplus_cpm']:.2f}", SM.get("shading", "")),
                    ("7 PID pacing", f"λ={pc_['lambda']:+.2f} → ${pc_['paced_bid_cpm']:.2f}", SM.get("pacing", "")),
                    ("8 Circuit breaker", f"{br_['status']} x{br_['multiplier']:.2f}" + (" (what-if OE)" if br_["simulated"] else ""), SM.get("breaker", "")),
                    ("9 Decision", f"{d['bid_decision']} · final ${d['final_bid_cpm']:.2f} · min surplus ${d['min_surplus_cpm']:.1f}", SM.get("decision", ""))]
            st.table(pd.DataFrame(rows, columns=["stage", "this example", "held-out metric at this stage"]).set_index("stage"))
            cu = t["curves"]
            fg = make_subplots(specs=[[{"secondary_y": True}]])
            fg.add_trace(go.Scatter(x=cu["bid_cpm"], y=cu["win_prob"], name="F_win", line=dict(color=C_BLUE)), secondary_y=False)
            fg.add_trace(go.Scatter(x=cu["bid_cpm"], y=cu["surplus_cpm"], name="surplus", line=dict(color=C_GOOD)), secondary_y=True)
            fg.add_vline(x=sh_["b_star_cpm"], line_dash="dash", line_color=C_GOOD, annotation_text="b*")
            fg.add_vline(x=cu["ev_cpm"], line_dash="dot", line_color=C_GREY, annotation_text="EV")
            fg.update_layout(height=230, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-.3))
            st.plotly_chart(fg, use_container_width=True)

    st.markdown("---")
    st.markdown("#### All flows side by side")
    allrows = []
    for f in FLOWS.values():
        for label, payload in f["examples"]:
            t = trace(payload)
            allrows.append({"example": label, "pApproval": t["heads_calibrated"]["pApproval"], "EV CPM": t["valuation"]["gross_ev_cpm"], "median clearing CPM": t["clearing_price"]["median_cpm"],
                            "b* CPM": t["shading"]["b_star_cpm"], "λ": t["pacing"]["lambda"], "breaker": t["breaker"]["status"], "final bid CPM": t["decision"]["final_bid_cpm"],
                            "decision": t["decision"]["bid_decision"]})
    st.dataframe(pd.DataFrame(allrows).style.format({"pApproval": "{:.1%}", "EV CPM": "{:.1f}", "median clearing CPM": "{:.0f}", "b* CPM": "{:.1f}", "λ": "{:+.2f}", "final bid CPM": "{:.1f}"}),
                 hide_index=True, use_container_width=True)

    st.markdown("#### Overall system metrics (held-out replay, same budget for both bidders)")
    rp, mm, ec = rd("auction_replay_default.json"), rd("model_metrics.json"), rd("ecoa_audit.json")
    if rp and mm and ec:
        n_, a_ = rp["naive_cpa"], rp["approval_aware"]
        o = st.columns(6)
        o[0].metric("eCAC (aware)", f"${a_['ecac_usd']:.0f}", f"{a_['ecac_usd'] - n_['ecac_usd']:.0f} vs naive", delta_color="inverse")
        o[1].metric("Approved cards", f"{a_['approved_cards']}", f"{a_['approved_cards'] - n_['approved_cards']:+d} vs naive")
        o[2].metric("Net issuer surplus", f"${a_['net_issuer_profit_usd']:,.0f}", f"{a_['net_issuer_profit_usd'] - n_['net_issuer_profit_usd']:+,.0f}")
        o[3].metric("Spend", f"${a_['spend_usd']:,.0f}", f"{a_['spend_usd'] - n_['spend_usd']:+,.0f}", delta_color="off")
        o[4].metric("Min AIR (ECOA)", f"{ec['selection_parity']['min_air']:.2f}", "≥ 0.80 PASS" if ec["air_passed"] else "FAIL", delta_color="off")
        o[5].metric("Warm latency", f"{mm['warm_latency_ms']:.2f} ms", "< 15 ms SLA", delta_color="off")
        ov = pd.DataFrame([{"metric": k, "Naive CPA": n_[f], "Approval-aware": a_[f]} for k, f in
                           (("Spend ($)", "spend_usd"), ("Clicks", "clicks"), ("Applications", "applications"), ("Approved cards", "approved_cards"),
                            ("eCAC ($)", "ecac_usd"), ("Net issuer surplus ($)", "net_issuer_profit_usd"))])
        st.dataframe(ov.style.format({"Naive CPA": "{:,.0f}", "Approval-aware": "{:,.0f}"}), hide_index=True, use_container_width=True)
