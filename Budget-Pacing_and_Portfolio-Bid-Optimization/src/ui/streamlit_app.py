"""5-tab Streamlit cockpit: health, curves & seasonality, macro optimizer, intraday RL simulator, API playground."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.runtime import Runtime  # noqa: E402
from src.utils.device import load_config, device_info  # noqa: E402

st.set_page_config(page_title="Budget Pacing & Portfolio Optimizer", layout="wide", page_icon="📈")
CFG = load_config()
API = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
COL = {"Unpaced": "#9aa0a6", "Linear": "#f4b400", "PID": "#4285f4", "SAC": "#0f9d58"}


@st.cache_resource(show_spinner="Loading models onto the GPU ...")
def rt() -> Runtime:
    r = Runtime()
    if r.ready:
        r.optimize(10000.0, method="dual", campaign_ids=list(range(50)))   # warm-up
    return r


def metrics_json():
    p = ROOT / CFG["paths"]["metrics"] / "pipeline_metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


R = rt(); M = metrics_json()
st.title("Cross-Channel Budget Pacing & Portfolio Bid Optimization")
st.caption("GPU Hill-curve fitting · Lagrangian / primal-dual portfolio solver · SAC intraday pacing with guardrails")
if not R.ready:
    st.error("No trained artifacts found in output/. Run `python run_e2e_pipeline.py` first."); st.stop()
tabs = st.tabs(["1 · Overview & Health", "2 · Curves & Seasonality", "3 · Portfolio Optimizer (Macro)", "4 · Intraday RL Pacing (Micro)", "5 · API Playground & Artifacts", "6 · End-to-End Flows"])

# ============================================================ TAB 1
with tabs[0]:
    info = device_info()
    c = st.columns(5)
    c[0].metric("Compute device", info["device_name"]); c[1].metric("CUDA", info.get("cuda_version", "-") if info["cuda"] else "CPU only")
    c[2].metric("VRAM total", f"{info.get('total_vram_gb', 0)} GB"); c[3].metric("VRAM in use", f"{info.get('vram_allocated_mb', 0)} MB"); c[4].metric("PyTorch", info["torch"])
    st.json({"model_versions": R.versions}, expanded=False)
    if M:
        ev = M["evaluation"]["scenarios"]["normal"]; sp = M["evaluation"]["scenarios"]["morning_cpc_spike"]; pf = M["portfolio"]
        k = st.columns(5)
        k[0].metric("Portfolio revenue lift vs baseline", f"{pf['revenue_lift_vs_baseline_pct']['dual']:.2f}%", help="Dual-bisection solve vs proportional bid scaling at equal budget")
        k[1].metric("SAC vs Unpaced (value)", f"{ev['SAC_vs_Unpaced']['value_lift_pct']:+.1f}%")
        k[2].metric("SAC vs PID (value)", f"{ev['SAC_vs_PID']['value_lift_pct']:+.2f}%", f"stress {sp['SAC_vs_PID']['value_lift_pct']:+.2f}%")
        k[3].metric("SAC budget utilisation", f"{ev['SAC']['budget_utilization_pct']:.1f}%", f"Unpaced early-exhaust {ev['Unpaced']['early_exhaustion_rate_pct']:.0f}%", delta_color="off")
        kk = pf["dual_bisection_unconstrained_channels"]["kkt"]
        k[4].metric("mROAS equalisation (CV)", f"{kk['mroas_cv_interior']:.1e}", f"KKT stationarity {kk['stationarity_max_rel']:.1e}", delta_color="off")
        st.subheader("GPU solver scaling (dual bisection)")
        st.dataframe(pd.DataFrame(pf["benchmark"]).round(2), width="stretch")
        names = list(ev.keys())
    st.subheader("Saved evaluation charts")
    pl = ROOT / CFG["paths"]["plots"]
    for f in ("evaluation_comparison.png", "cumulative_spend_trajectories.png", "portfolio_optimization.png", "sac_training_curves.png"):
        if (pl / f).exists(): st.image(str(pl / f), caption=f, width="stretch")

# ============================================================ TAB 2
with tabs[1]:
    a, b = st.columns([1, 3])
    ch = a.selectbox("Channel", range(3), format_func=lambda i: R.names[i], key="t2_ch")
    ids = R.camp.index[R.camp.channel_id == ch].tolist()
    cid = a.selectbox("Campaign", ids, key="t2_cid")
    bmax_mult = a.slider("Bid range (× base bid)", 2.0, 8.0, 5.0, key="t2_rng")
    import torch
    cs = R.curves; i = int(cid); b0 = float(R.camp.b0[i])
    bg = torch.linspace(0.02, bmax_mult * b0, 300, device=R.dev)[:, None]
    one = type(cs)(*[getattr(cs, k)[i:i + 1] for k in ("vmax", "K", "gamma", "c", "eta")])
    bb = bg[:, 0].cpu().numpy(); Rv = one.revenue(bg)[:, 0].cpu().numpy(); Cv = one.cost(bg)[:, 0].cpu().numpy(); Mr = one.mroas(bg)[:, 0].cpu().numpy()
    fig = make_subplots(rows=1, cols=2, specs=[[{"secondary_y": True}, {}]], subplot_titles=("Fitted revenue R(b) & spend C(b)", "Marginal ROAS vs spend"))
    fig.add_trace(go.Scatter(x=bb, y=Rv, name="R(b) revenue", line=dict(color="#d93025")), 1, 1)
    fig.add_trace(go.Scatter(x=bb, y=Cv, name="C(b) spend", line=dict(color="#188038", dash="dash")), 1, 1, secondary_y=True)
    fig.add_trace(go.Scatter(x=Cv, y=Mr, name="mROAS", line=dict(color="#1a73e8")), 1, 2)
    fig.update_yaxes(type="log", row=1, col=2); fig.update_xaxes(title_text="bid", row=1, col=1); fig.update_xaxes(title_text="daily spend", row=1, col=2)
    b.plotly_chart(fig, width="stretch")
    prof = R.profiles[ch]; hrs = np.arange(24)
    opp = prof[0] * prof[1]; opp = opp / opp.sum()
    f2 = make_subplots(rows=1, cols=2, subplot_titles=("24h opportunity (volume × pCVR) vs flat spend", "Ideal cumulative spend S* vs flat"))
    f2.add_trace(go.Bar(x=hrs, y=opp, name="conversion opportunity share", marker_color="#1a73e8"), 1, 1)
    f2.add_trace(go.Scatter(x=hrs, y=np.full(24, 1 / 24), name="flat spend", line=dict(color="#9aa0a6", dash="dash")), 1, 1)
    f2.add_trace(go.Scatter(x=hrs, y=prof[0] / prof[0].sum(), name="volume share", line=dict(color="#f4b400")), 1, 1)
    f2.add_trace(go.Scatter(x=hrs, y=np.cumsum(opp), name="S* (opportunity-weighted)", line=dict(color="#0f9d58")), 1, 2)
    f2.add_trace(go.Scatter(x=hrs, y=np.cumsum(np.full(24, 1 / 24)), name="flat/linear", line=dict(color="#9aa0a6", dash="dash")), 1, 2)
    f2.update_xaxes(title_text="hour of day"); st.plotly_chart(f2, width="stretch")
    row = R.camp.loc[i]; st.caption(f"Campaign {i} · {R.names[ch]} · base bid {b0:.2f} · fitted γ={float(cs.gamma[i]):.2f}, η={float(cs.eta[i]):.2f}  (peak opportunity hour: {int(np.argmax(opp))}:00)")
    pl = ROOT / CFG["paths"]["plots"]
    with st.expander("Saved forecaster comparison (LSTM-attention vs GPU XGBoost)"):
        for f in ("forecast_comparison.png", "ideal_spend_trajectory.png"):
            if (pl / f).exists(): st.image(str(pl / f), width="stretch")

# ============================================================ TAB 3
with tabs[2]:
    st.markdown("Allocate a total daily budget across all campaigns by equalising marginal ROAS (GPU solver).")
    c1, c2 = st.columns([1, 2])
    budget = c1.slider("Total daily budget ($)", 10_000, 500_000, int(CFG["solver"]["total_budget"]), 1_000, key="t3_budget")
    sbs = {}
    for k, n in enumerate(R.names):
        d0 = CFG["solver"]["channel_share"][n]
        sbs[n] = list(c1.slider(f"{n} share min/max", 0.0, 1.0, (float(d0[0]), float(d0[1])), 0.01, key=f"t3_sb{k}"))
    method = c1.radio("Solver", ["primal_dual", "dual"], horizontal=True, key="t3_method", help="primal_dual honours channel share limits; dual = budget-only Lagrangian bisection")
    if c1.button("Run GPU solver", type="primary", key="t3_run"):
        with st.spinner("Solving on GPU ..."):
            st.session_state["t3"] = R.optimize(float(budget), share_bounds=sbs, method=method)
    o = st.session_state.get("t3")
    if o:
        r, base = o["res"], o["base"]
        kc = c2.columns(4)
        kc[0].metric("Expected revenue", f"${r['total_revenue']:,.0f}", f"{100 * (r['total_revenue'] / base['total_revenue'] - 1):+.2f}% vs baseline")
        kc[1].metric("Spend", f"${r['total_cost']:,.0f}", f"≤ budget {budget:,}", delta_color="off"); kc[2].metric("Shadow price λ*", f"{r['lambda']:.4f}")
        kc[3].metric("Solve time", f"{r['solve_seconds'] * 1000:.0f} ms")
        names = [n.split("/")[0] for n in R.names]
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Channel budget: before → after", "mROAS per channel (equalisation)"))
        fig.add_trace(go.Bar(x=names, y=[x["budget"] for x in o["base_channels"]], name="Before (scaled bids)", marker_color="#9aa0a6"), 1, 1)
        fig.add_trace(go.Bar(x=names, y=[x["budget"] for x in o["channels"]], name="After (optimized)", marker_color="#0f9d58"), 1, 1)
        from src.models import portfolio_solver as ps
        cc = ps._to64(o["cs"], r["b"].device); ch_ids = torch.as_tensor(R.camp.channel_id.values[o["ids"]], device=r["b"].device)
        for lab, rr, colr in (("Before", base, "#9aa0a6"), ("After", r, "#0f9d58")):
            mr = (rr.get("w", 1.0) * cc.mroas(rr["b"])).cpu().numpy(); chn = ch_ids.cpu().numpy()
            fig.add_trace(go.Bar(x=names, y=[float(mr[chn == k].mean()) if (chn == k).any() else 0 for k in range(3)], name=f"mROAS {lab}", marker_color=colr, showlegend=False), 1, 2)
        fig.update_layout(barmode="group", height=420); c2.plotly_chart(fig, width="stretch")
        kk = o["kkt"]
        st.subheader("KKT optimality check")
        st.dataframe(pd.DataFrame([{"budget violation": kk["primal_budget_violation"], "channel-share violation": kk["channel_share_violation"], "stationarity (max rel.)": kk["stationarity_max_rel"],
                                    "mROAS CV (interior)": kk["mroas_cv_interior"], "channel mROAS gap": kk["mroas_channel_gap_rel"], "bound signs OK": kk["bound_sign_conditions_ok"]}]), width="stretch")
        st.dataframe(pd.DataFrame(o["channels"]).round(3), width="stretch")
    else:
        c2.info("Set the budget and channel guardrails, then press **Run GPU solver**.")

# ============================================================ TAB 4
with tabs[3]:
    c1, c2 = st.columns([1, 3])
    cid4 = c1.number_input("Campaign id", 0, len(R.camp) - 1, 3, key="t4_cid")
    ref = float(R.stats.spend_ref[int(cid4)])
    bud4 = c1.number_input("Daily budget ($)", 5.0, 50_000.0, round(ref * 0.75, 1), key="t4_budget")
    spike = c1.toggle("Inject Morning CPC Spike (6–10am, 2.5×)", value=False, key="t4_spike")
    seed = c1.number_input("Random seed", 0, 10_000, 7, key="t4_seed")
    if c1.button("Run 24h simulation", type="primary", key="t4_run"):
        with st.spinner("Replaying the auction day for 4 policies ..."):
            st.session_state["t4"] = R.simulate_day(int(cid4), float(bud4), bool(spike), int(seed))
    sim = st.session_state.get("t4")
    if sim:
        hrs = np.arange(96) / 4; B = sim["budget"]
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.45, 0.28, 0.27],
                            subplot_titles=("Cumulative spend vs ideal S* (budget line = 100%)", "Pacing multiplier α_t", "Competitor market CPC multiplier & guardrail triggers (SAC)"))
        fig.add_trace(go.Scatter(x=hrs, y=np.array(sim["s_star"]) / B, name="ideal S*", line=dict(color="black", dash="dot")), 1, 1)
        for p, v in sim["policies"].items():
            fig.add_trace(go.Scatter(x=hrs, y=np.array(v["trace"]["cum"]) / B, name=p, line=dict(color=COL[p])), 1, 1)
            fig.add_trace(go.Scatter(x=hrs, y=v["trace"]["alpha"], name=f"α {p}", line=dict(color=COL[p]), showlegend=False), 2, 1)
        fig.add_hline(y=1.0, line_dash="dash", line_color="#d93025", row=1, col=1)
        fig.add_trace(go.Scatter(x=hrs, y=sim["market_cpc_mult"], name="market CPC ×", line=dict(color="#d93025")), 3, 1)
        if "SAC" in sim["policies"]:
            fb = np.array(sim["policies"]["SAC"]["trace"]["fallback"]); fig.add_trace(go.Scatter(x=hrs, y=fb * 0.2, name="PID fallback active", fill="tozeroy", line=dict(color="#f4b400")), 3, 1)
        fig.update_xaxes(title_text="hour of day", row=3, col=1); fig.update_layout(height=760, legend=dict(orientation="h"))
        c2.plotly_chart(fig, width="stretch")
        rows = []
        for p, v in sim["policies"].items():
            rows.append({"policy": p, "value $": round(v["value"], 1), "ROAS": round(v["roas"], 2), "budget util %": round(v["budget_utilization_pct"], 1),
                         "exhausted at (h)": "-" if v["exhaustion_step"] is None else f"{v['exhaustion_step'] / 4:.2f}", "early exhaustion": v["early_exhaustion"],
                         "fallback steps": v["guardrail_triggers"]["fallback"], "breaker steps": v["guardrail_triggers"]["breaker"], "slew-clamped steps": v["guardrail_triggers"]["slew"]})
        st.dataframe(pd.DataFrame(rows), width="stretch")
    else:
        c2.info("Pick a campaign and press **Run 24h simulation**. Toggle the CPC spike to stress-test the guardrails.")

# ============================================================ TAB 5
with tabs[4]:
    presets = {
        "GET /health": ("GET", "/health", None),
        "POST /api/v1/portfolio/optimize": ("POST", "/api/v1/portfolio/optimize", {"total_budget": 55000, "method": "primal_dual"}),
        "POST /api/v1/pacing/step": ("POST", "/api/v1/pacing/step", {"campaign_id": 3, "step": 40, "spent_to_date": 80.0, "daily_budget": 200.0, "live_cpc": 0.18, "base_bid": 1.07, "prev_alpha": 0.9}),
        "POST /api/v1/simulate/day": ("POST", "/api/v1/simulate/day", {"campaign_id": 3, "daily_budget": 200.0, "cpc_spike": True, "seed": 7}),
    }
    st.caption(f"API base: {API}  (start with `python -m src.api.app`; Swagger UI at {API}/apidocs)")
    sel = st.selectbox("Endpoint", list(presets), key="t5_ep")
    meth, path, body = presets[sel]
    txt = st.text_area("JSON payload", json.dumps(body, indent=2) if body else "", height=190, key=f"t5_body_{sel}")
    if st.button("Send request", type="primary", key="t5_send"):
        try:
            t0 = time.perf_counter()
            resp = requests.request(meth, API + path, json=json.loads(txt) if txt.strip() else None, timeout=120)
            st.session_state["t5"] = (resp.status_code, (time.perf_counter() - t0) * 1000, resp.text)
        except Exception as e:
            st.session_state["t5"] = (0, 0.0, f"Request failed: {e}")
    if "t5" in st.session_state:
        code, ms, text = st.session_state["t5"]
        st.write(f"**HTTP {code}** · round-trip {ms:.0f} ms")
        try: st.json(json.loads(text), expanded=False if len(text) > 4000 else True)
        except Exception: st.code(text)
    st.divider(); st.subheader("Artifacts in output/")
    out = ROOT / "output"
    files = sorted([p for p in out.rglob("*") if p.is_file()], key=lambda p: str(p))
    st.dataframe(pd.DataFrame([{"file": str(p.relative_to(out)), "size KB": round(p.stat().st_size / 1024, 1)} for p in files]), width="stretch", height=260)
    pick = st.selectbox("Inspect file", [str(p.relative_to(out)) for p in files if p.suffix in (".json", ".log", ".png", ".jsonl", ".yaml")], key="t5_file")
    if pick:
        p = out / pick
        if p.suffix == ".png": st.image(str(p), width="stretch")
        elif p.suffix == ".json": st.json(json.loads(p.read_text(encoding="utf-8")), expanded=False)
        else: st.code("".join(p.read_text(encoding="utf-8", errors="replace").splitlines(True)[-60:]))


# ============================================================ TAB 6
with tabs[5]:
    fp = ROOT / CFG["paths"]["metrics"] / "flows_report.json"
    if not fp.exists():
        st.warning("flows_report.json missing - run `python -m src.models.flows`")
    else:
        FR = json.loads(fp.read_text(encoding="utf-8")); OV = FR["overall"]
        st.caption("5 flows × 2 campaigns each. Every example runs the full chain: **1 Curve fit → 2 Forecast & S\\* → 3 Macro allocation → 4 Intraday pacing → 5 End-to-end outcome vs status quo**, "
                   "with measured metrics and pass/fail checks at every stage.")
        o = st.columns(5)
        o[0].metric("Checks passed", f"{OV['checks_passed']}/{OV['checks_total']}")
        o[1].metric("Portfolio revenue lift (macro)", f"{OV['portfolio']['macro_revenue_lift_pct_dual']:.2f}%")
        o[2].metric("SAC vs PID (held-out)", f"{OV['portfolio']['sac_vs_pid_normal_pct']:+.2f}%", f"spike {OV['portfolio']['sac_vs_pid_spike_pct']:+.2f}%")
        o[3].metric("Mean e2e lift (10 examples)", f"{OV['mean_end_to_end_lift_pct']:+.1f}%")
        o[4].metric("pacing/step p95", f"{OV['latency']['pacing_step_p95_ms']:.0f} ms", f"contract {OV['latency']['contract_ms']:.0f} ms", delta_color="off")
        fmap = {f["id"]: f for f in FR["flows"]}
        fid = st.radio("Flow", list(fmap), format_func=lambda k: f"{k} · {fmap[k]['title']}", horizontal=True, key="t6_flow")
        fl = fmap[fid]; st.info(fl["description"])
        exn = st.radio("Example", [e["example"] for e in fl["examples"]], horizontal=True, key="t6_ex",
                       format_func=lambda k: f"Example {k} · campaign {fl['examples'][k - 1]['campaign_id']} ({fl['examples'][k - 1]['channel']})")
        ex = fl["examples"][exn - 1]; S1, S2, S3, S4, S5 = (ex["stages"][k] for k in ("1_curves", "2_forecast", "3_allocation", "4_pacing", "5_outcome"))
        ok = lambda pref: all(c["pass"] for c in ex["checks"] if c["name"].startswith(pref))
        badge = lambda pref: "✅" if ok(pref) else "⚠️"
        cols = st.columns(5)
        cols[0].markdown(f"**{badge('S1')} 1 · Curve fit**"); cols[0].metric("Revenue MAPE", f"{S1['revenue_mape_pct']:.1f}%"); cols[0].caption(f"spend MAPE {S1['cost_mape_pct']:.1f}% · γ {S1['gamma_fit']:.2f} (true {S1['gamma_true']:.2f})")
        cols[1].markdown(f"**{badge('S2')} 2 · Forecast**"); cols[1].metric("LSTM volume WAPE", f"{S2['lstm_wape_volume_pct']:.1f}%"); cols[1].caption(f"XGB {S2['xgb_wape_volume_pct']:.1f}% · S* err {S2['sstar_max_abs_err_pct_of_budget']:.1f}% · peak {S2['peak_hour_forecast']}h (true {S2['peak_hour_true']}h)")
        cols[2].markdown(f"**{badge('S3')} 3 · Allocation**"); cols[2].metric("Bid", f"{S3['baseline_bid']:.2f} → {S3['optimal_bid']:.2f}", f"{S3['bid_change_pct']:+.1f}%"); cols[2].caption(f"budget ${S3['baseline_budget']:.0f} → ${S3['allocated_budget']:.0f} · mROAS {S3['campaign_mroas']:.2f} vs λ* {S3['lambda_star']:.2f}")
        cols[3].markdown(f"**{badge('S4')} 4 · Pacing**"); cols[3].metric("SAC vs PID", f"{S4['sac_vs_pid_value_pct']:+.2f}%"); cols[3].caption(f"vs Unpaced {S4['sac_vs_unpaced_value_pct']:+.1f}% · max spend {S4['sac_max_spend_pct_of_budget']:.1f}% of B · {S4['scenario']}")
        cols[4].markdown(f"**{badge('S5')} 5 · Outcome**"); cols[4].metric("End-to-end lift", f"{S5['end_to_end_lift_pct']:+.1f}%"); cols[4].caption(f"ROAS {S5['baseline_roas']:.2f} → {S5['system_roas']:.2f} · allocation {S5['reallocation_budget_change_pct']:+.0f}% budget + pacing {S5['pacing_component_pct']:+.1f}%")
        sr = ex["series"]; c1, c2 = st.columns(2)
        cv = sr["curve"]; f1 = make_subplots(specs=[[{"secondary_y": True}]])
        f1.add_trace(go.Scatter(x=cv["bid"], y=cv["rev_fit"], name="R(b) fit", line=dict(color="#d93025")))
        f1.add_trace(go.Scatter(x=cv["bid"], y=cv["rev_true"], name="R(b) truth", line=dict(color="#d93025", dash="dot")))
        f1.add_trace(go.Scatter(x=cv["bid"], y=cv["mroas_fit"], name="mROAS", line=dict(color="#1a73e8")), secondary_y=True)
        f1.add_vline(x=sr["markers"]["base_bid"], line_dash="dash", line_color="#9aa0a6", annotation_text="baseline"); f1.add_vline(x=sr["markers"]["opt_bid"], line_color="#0f9d58", annotation_text="optimal")
        f1.add_hline(y=S3["lambda_star"], secondary_y=True, line_dash="dot", line_color="#1a73e8", annotation_text="λ*")
        f1.update_yaxes(type="log", secondary_y=True); f1.update_layout(title="Stages 1+3 · fitted curve, mROAS and chosen bid", height=360, xaxis_title="bid"); c1.plotly_chart(f1, width="stretch")
        fc = sr["forecast"]; f2 = make_subplots(specs=[[{"secondary_y": True}]])
        f2.add_trace(go.Scatter(x=fc["hours"], y=fc["actual_vol"], name="actual volume", line=dict(color="black")))
        f2.add_trace(go.Scatter(x=fc["hours"], y=fc["lstm_vol"], name="LSTM-attn", line=dict(color="#0f9d58")))
        f2.add_trace(go.Scatter(x=fc["hours"], y=fc["xgb_vol"], name="XGB-GPU", line=dict(color="#f4b400")))
        f2.add_trace(go.Scatter(x=fc["hours"], y=fc["sstar_lstm"], name="S* (forecast)", line=dict(color="#1a73e8", dash="dash")), secondary_y=True)
        f2.add_trace(go.Scatter(x=fc["hours"], y=fc["sstar_true"], name="S* (true)", line=dict(color="#d93025", dash="dot")), secondary_y=True)
        f2.update_layout(title="Stage 2 · next-day volume forecast and ideal spend S*", height=360, xaxis_title="hour"); c2.plotly_chart(f2, width="stretch")
        tr = sr["traces"]; f3 = make_subplots(rows=1, cols=2, subplot_titles=("Stage 4 · cumulative spend / budget", "Pacing multiplier α and market CPC"))
        f3.add_trace(go.Scatter(x=tr["hours"], y=tr["s_star_frac"], name="ideal S*", line=dict(color="black", dash="dot")), 1, 1)
        for p in ["Unpaced", "Linear", "PID", "SAC"]:
            f3.add_trace(go.Scatter(x=tr["hours"], y=tr[p]["cum_frac"], name=p, line=dict(color=COL[p])), 1, 1)
            if p in ("PID", "SAC"): f3.add_trace(go.Scatter(x=tr["hours"], y=tr[p]["alpha"], name=f"α {p}", line=dict(color=COL[p]), showlegend=False), 1, 2)
        f3.add_trace(go.Scatter(x=tr["hours"], y=tr["market_cpc_mult"], name="market CPC ×", line=dict(color="#d93025", dash="dot")), 1, 2)
        f3.update_layout(height=380); st.plotly_chart(f3, width="stretch")
        if "probes" in S4:
            st.markdown("**Live `/api/v1/pacing/step` probes**"); st.dataframe(pd.DataFrame([{"probe": p["name"], "step": p["step"], "spent": round(p["spent"], 1), "α": round(p["alpha"], 3),
                "effective bid": round(p["effective_bid"], 3), "controller": p["controller"], "fallback": p["flags"]["cpc_3sigma_fallback_to_pid"], "breaker": p["flags"]["circuit_breaker"],
                "slew": p["flags"]["slew_clamped"], "latency ms": round(p["ms"], 1)} for p in S4["probes"]]), width="stretch")
        st.markdown(f"**Stage checks — {ex['checks_passed']}/{ex['checks_total']} passed**")
        st.dataframe(pd.DataFrame([{"": "✅" if c["pass"] else "❌", "check": c["name"], "measured": c["detail"]} for c in ex["checks"]]), width="stretch", hide_index=True)
        st.markdown(f"### Flow {fid} metrics (mean of its 2 examples)")
        fm = fl["flow_metrics"]
        rows = [{"example": f"campaign {e['campaign_id']}", "curve MAPE %": e["stages"]["1_curves"]["revenue_mape_pct"], "LSTM vol WAPE %": e["stages"]["2_forecast"]["lstm_wape_volume_pct"],
                 "S* err %": e["stages"]["2_forecast"]["sstar_max_abs_err_pct_of_budget"], "campaign rev. lift %": e["stages"]["3_allocation"]["campaign_revenue_lift_pct"],
                 "SAC vs PID %": e["stages"]["4_pacing"]["sac_vs_pid_value_pct"], "SAC vs Unpaced %": e["stages"]["4_pacing"]["sac_vs_unpaced_value_pct"],
                 "e2e lift %": e["stages"]["5_outcome"]["end_to_end_lift_pct"], "checks": f"{e['checks_passed']}/{e['checks_total']}"} for e in fl["examples"]]
        rows.append({"example": "FLOW MEAN", "curve MAPE %": fm["curve_revenue_mape_pct"], "LSTM vol WAPE %": fm["lstm_wape_volume_pct"], "S* err %": fm["sstar_max_abs_err_pct"],
                     "campaign rev. lift %": fm["campaign_revenue_lift_pct"], "SAC vs PID %": fm["sac_vs_pid_value_pct"], "SAC vs Unpaced %": fm["sac_vs_unpaced_value_pct"],
                     "e2e lift %": fm["end_to_end_lift_pct"], "checks": f"{fm['checks_passed']}/{fm['checks_total']}"})
        st.dataframe(pd.DataFrame(rows).round(2), width="stretch", hide_index=True)
        st.markdown("### Overall metrics (all flows)")
        allrows = [{"flow": f["id"], "title": f["title"], **{k: round(v, 2) for k, v in f["flow_metrics"].items() if k not in ("checks_passed", "checks_total")},
                    "checks": f"{f['flow_metrics']['checks_passed']}/{f['flow_metrics']['checks_total']}"} for f in FR["flows"]]
        st.dataframe(pd.DataFrame(allrows), width="stretch", hide_index=True)
        pf, lt = OV["portfolio"], OV["latency"]
        st.dataframe(pd.DataFrame([
            {"metric": "Macro revenue lift vs baseline (dual / share-capped)", "value": f"{pf['macro_revenue_lift_pct_dual']:.2f}% / {pf['macro_revenue_lift_pct_constrained']:.2f}%"},
            {"metric": "mROAS equalisation CV (KKT)", "value": f"{pf['kkt_mroas_cv']:.1e}"},
            {"metric": "SAC vs PID value, normal / CPC spike (2048 episodes)", "value": f"{pf['sac_vs_pid_normal_pct']:+.2f}% / {pf['sac_vs_pid_spike_pct']:+.2f}%"},
            {"metric": "SAC vs Unpaced value, normal / CPC spike", "value": f"{pf['sac_vs_unpaced_normal_pct']:+.1f}% / {pf['sac_vs_unpaced_spike_pct']:+.1f}%"},
            {"metric": "Early exhaustion rate: Unpaced → SAC", "value": f"{pf['unpaced_early_exhaustion_pct']:.1f}% → {pf['sac_early_exhaustion_pct']:.1f}%"},
            {"metric": "Examples with early exhaustion: baseline → system", "value": f"{OV['baseline_early_exhaustion_examples']} → {OV['system_early_exhaustion_examples']} of {OV['examples']}"},
            {"metric": "Mean per-stage: curve MAPE / LSTM WAPE", "value": f"{OV['mean_curve_revenue_mape_pct']:.1f}% / {OV['mean_lstm_volume_wape_pct']:.1f}%"},
            {"metric": "Mean e2e lift / vs PID (10 illustrative examples)", "value": f"{OV['mean_end_to_end_lift_pct']:+.1f}% / {OV['mean_lift_vs_pid_pct']:+.2f}%"},
            {"metric": "pacing/step latency p50 / p95; optimize solve", "value": f"{lt['pacing_step_p50_ms']:.0f} / {lt['pacing_step_p95_ms']:.0f} ms; {lt['optimize_solve_ms']:.0f} ms"},
            {"metric": "Checks passed", "value": f"{OV['checks_passed']} / {OV['checks_total']}"}]), width="stretch", hide_index=True)
        st.caption("The 10 examples are illustrative traces, not a random sample: the *portfolio-level* rows above (2048 held-out episodes) are the representative numbers. "
                   "Failed checks are real findings (e.g. a campaign whose SAC value trails Unpaced), not hidden.")
