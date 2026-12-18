"""5-tab Streamlit command center for the GPU capacity-aware bidder."""
from __future__ import annotations
import io, json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots
from scipy.stats import lognorm

from src.utils.gpu_utils import OUT, load_config, gpu_info
from src.optimizer.capacity_bidder import CapacityBidder, THROTTLE, SUPPRESS, BOOST, STANDARD, ACTIONS
from src.optimizer.scenarios import scenario_frame, grid_frame
from src.data.synthetic_generator import booking_share, TAU
from src.evaluation.flows import build_flows, STAGES

st.set_page_config(page_title="Capacity-Aware Bidding Command Center", page_icon="📈", layout="wide")
CFG = load_config()
API_URL = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
BADGE = {THROTTLE: ("#c8453b", "Capacity full — throttle"), SUPPRESS: ("#e8833a", "Price disadvantage — suppress"),
         BOOST: ("#2f9e6e", "Distressed inventory — boost"), STANDARD: ("#2a6fbb", "Standard competitive bid")}
BLUE, ORANGE, GREEN, GRAY, RED = "#2a6fbb", "#e8833a", "#2f9e6e", "#8a8f98", "#c8453b"


@st.cache_resource(show_spinner="Loading GPU models…")
def get_bidder():
    need = ["models/demand_shadow_price.pt", "models/monotone_pcvr.pt", "models/xgb_pctr.json", "models/xgb_pcvr.json"]
    if not all((OUT / p).exists() for p in need):
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "run_e2e_pipeline.py")], check=True, cwd=ROOT)
    b = CapacityBidder.from_artifacts(CFG)
    p = OUT / "metrics" / "backtest.json"
    return b


@st.cache_data
def load_json(name):
    p = OUT / "metrics" / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def sample_batch(kind: str, n: int):
    p = OUT / "data" / "auctions.parquet"
    df = pd.read_parquet(p); df = df[df.split == "test"]
    if kind != "mixed": df = df[df.vertical == kind]
    cols = ["item_id", "expiry_date_idx", "vertical", "total_capacity", "remaining_units", "days_to_expiration", "pickup_last_7d",
            "historical_avg_pickup", "organic_demand_forecast", "self_price", "lowest_competitor_price", "second_lowest_price", "unit_net_margin"]
    return df.sample(min(n, len(df)), random_state=3)[cols].reset_index(drop=True)


bidder = get_bidder(); g = gpu_info()
st.title("📈 Inventory- & Capacity-Aware Bidding — Command Center")
st.caption("Bid = pCTR × pCVR(p_self, p_comp, inv) × (V − λ_t(inv)) × ψ(parity)   ·   shadow-price-adjusted expected net margin")
with st.sidebar:
    st.header("Compute")
    st.metric("Device", g["device"].upper()); st.write(g["gpu_name"] or "CPU only")
    if g["device"] == "cuda": st.write(f"VRAM {g['vram_allocated_mb']:.0f} MB used / {g['vram_total_gb']:.1f} GB")
    st.write(f"torch {g['torch']} · XGBoost device `{bidder.xgb.device}`")
    st.write(f"Active circuit-breaker overrides: **{len(bidder.overrides)}**")
    if st.button("Clear all overrides"): bidder.overrides.clear(); st.rerun()

tabs = st.tabs(["1 · Live Bid & Parity Simulator", "2 · Elasticity & Load Factor Explorer", "3 · Price-Parity Matrix",
                "4 · Batch Optimizer & Circuit Breaker", "5 · Backtest & Diagnostics", "6 · End-to-End Flows"])

# ============================================================== TAB 1
with tabs[0]:
    st.subheader("Single item / room-date decision")
    c1, c2 = st.columns([1, 2])
    with c1:
        vert = st.radio("Vertical", ["hospitality_room", "ecommerce_sku"], horizontal=True, key="t1v")
        cap = st.slider("Total capacity (units)", 10, 600, 100, key="t1cap")
        rem = st.slider("Remaining units", 0, cap, min(40, cap), key="t1rem")
        dte = st.slider("Days to expiration", 0, 90, 12, key="t1dte")
        fc = st.slider("Organic demand forecast (units until expiry)", 0.0, 400.0, 25.0, key="t1fc")
        margin = st.slider("Unit net margin ($)", 5.0, 400.0, 80.0, key="t1m")
        price = st.slider("Self price ($)", 20.0, 800.0, 200.0, key="t1p")
        comp = st.slider("Lowest competitor price ($)", 20.0, 800.0, 198.0, key="t1c")
    item = dict(item_id=-1, vertical=vert, total_capacity=cap, remaining_units=rem, days_to_expiration=dte, organic_demand_forecast=fc,
                unit_net_margin=margin, self_price=price, lowest_competitor_price=comp, second_lowest_price=comp * 1.02)
    t0 = time.perf_counter(); r = bidder.score_single(item); lat = (time.perf_counter() - t0) * 1e3
    with c2:
        color, label = BADGE[r["action"]]
        st.markdown(f"<div style='padding:10px 16px;border-radius:8px;background:{color};color:white;font-weight:700;font-size:1.1rem'>"
                    f"{r['action']} <span style='font-weight:400;font-size:.9rem'>— {label}</span></div>", unsafe_allow_html=True)
        k = st.columns(6)
        k[0].metric("Sell-out prob.", f"{r['sellout_prob']:.1%}"); k[1].metric("Shadow price λ", f"${r['shadow_price']:.2f}")
        k[2].metric("Incremental margin", f"${r['incremental_margin']:.2f}"); k[3].metric("Parity-adj. pCVR", f"{r['adj_pcvr']:.2%}")
        k[4].metric("Optimal CPC", f"${r['optimal_cpc']:.2f}"); k[5].metric("Bid modifier", f"{r['bid_modifier_pct']:+.0f}%")
        gap = (price - comp) / price
        st.caption(f"price gap {gap:+.2%} · ψ(parity) {r['psi_parity']:.2f} · pCTR {r['pctr']:.2%} · safety stock {r['safety_stock']:.0f} units · scored in {lat:.2f} ms")
        gauge = go.Figure(go.Indicator(mode="gauge+number+delta", value=r["optimal_cpc"],
                                       delta={"reference": r["static_roas_bid"], "valueformat": ".2f", "increasing": {"color": GREEN}, "decreasing": {"color": RED}},
                                       title={"text": "Capacity-aware CPC vs Static ROAS bid (threshold line)"},
                                       gauge={"axis": {"range": [0, max(r["static_roas_bid"] * 2.2, r["optimal_cpc"] * 1.2, 1)]}, "bar": {"color": BLUE},
                                              "threshold": {"line": {"color": ORANGE, "width": 5}, "value": r["static_roas_bid"]}}))
        gauge.update_layout(height=290, margin=dict(t=60, b=10)); st.plotly_chart(gauge, width="stretch")
        st.markdown(f"**Static ROAS bid** `${r['static_roas_bid']:.2f}` (ignores scarcity & parity) → **Capacity-aware bid** `${r['optimal_cpc']:.2f}` ({r['bid_modifier_pct']:+.0f}%)")
        with st.expander("Raw response"): st.json(r)

# ============================================================== TAB 2
with tabs[1]:
    st.subheader("Shadow price & bid multiplier along the booking curve")
    cc = st.columns(4)
    cap2 = cc[0].slider("Capacity", 20, 400, 100, key="t2cap"); hi = cc[1].slider("High-demand ratio", 1.0, 3.0, 1.6, key="t2hi")
    lo = cc[2].slider("Distressed ratio", 0.1, 0.9, 0.4, key="t2lo"); margin2 = cc[3].slider("Unit margin $ (fraction of $200 price)", 0.1, 0.6, 0.4, key="t2mf")
    days = np.arange(90, -1, -1); tau = TAU["hospitality_room"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Load factor on expected booking curve", "Shadow price λ ($)", "Bid modifier vs static ROAS (%)"))
    for name, ratio, col in (("High demand", hi, ORANGE), ("Distressed", lo, BLUE)):
        load = np.clip(ratio * (1 - booking_share(days, tau)), 0, 1)
        f = scenario_frame(capacity=cap2, load_factor=load, days=days, demand_ratio=ratio, margin_frac=margin2, gap=0.0)
        rr = bidder.score_batch(f)
        fig.add_trace(go.Scatter(x=days, y=load * 100, name=name, line=dict(color=col), legendgroup=name), 1, 1)
        fig.add_trace(go.Scatter(x=days, y=rr.shadow_price, name=name, line=dict(color=col), legendgroup=name, showlegend=False), 1, 2)
        fig.add_trace(go.Scatter(x=days, y=rr.bid_modifier_pct.clip(-100, 300), name=name, line=dict(color=col), legendgroup=name, showlegend=False,
                                 text=rr.action, hovertemplate="day %{x}: %{y:.0f}% (%{text})"), 1, 3)
    for c_ in (1, 2, 3): fig.update_xaxes(autorange="reversed", title_text="Days to expiration", row=1, col=c_)
    fig.update_layout(height=400, margin=dict(t=50)); st.plotly_chart(fig, width="stretch")
    st.markdown("**λ heatmap over load factor × days to expiration**")
    ratio_h = st.slider("Organic demand ratio for heatmap", 0.3, 2.5, 1.0, key="t2rh")
    loads = np.linspace(0, 1, 40); dd = np.arange(0, 91, 3)
    Zr = bidder.score_batch(grid_frame(loads, dd, capacity=cap2, demand_ratio=ratio_h, margin_frac=margin2))
    hm = make_subplots(rows=1, cols=2, subplot_titles=("Shadow price λ ($)", "Bid modifier vs static ROAS (%)"))
    hm.add_trace(go.Heatmap(x=loads * 100, y=dd, z=Zr.shadow_price.values.reshape(len(dd), len(loads)), colorscale="Viridis", colorbar=dict(x=0.45, title="$")), 1, 1)
    hm.add_trace(go.Heatmap(x=loads * 100, y=dd, z=Zr.bid_modifier_pct.clip(-100, 100).values.reshape(len(dd), len(loads)), colorscale="RdBu", zmid=0, colorbar=dict(title="%")), 1, 2)
    for c_ in (1, 2): hm.update_xaxes(title_text="Load factor (%)", row=1, col=c_); hm.update_yaxes(title_text="Days to expiration", autorange="reversed", row=1, col=c_)
    hm.update_layout(height=430, margin=dict(t=50)); st.plotly_chart(hm, width="stretch")

# ============================================================== TAB 3
with tabs[2]:
    st.subheader("Stock & price-competitiveness parity matrix (metasearch / shopping auction)")
    cc = st.columns(5)
    cap3 = cc[0].slider("Capacity", 20, 400, 100, key="t3cap"); load3 = cc[1].slider("Load factor", 0.0, 0.95, 0.35, key="t3l")
    dte3 = cc[2].slider("Days to expiration", 0, 90, 10, key="t3d"); ratio3 = cc[3].slider("Organic demand ratio", 0.2, 2.0, 0.7, key="t3r")
    my_gap = cc[4].slider("Your price gap vs lowest competitor (%)", -10.0, 15.0, 4.0, key="t3g") / 100
    gaps = np.linspace(-0.10, 0.15, 101)
    f = scenario_frame(capacity=cap3, load_factor=load3, days=dte3, demand_ratio=ratio3, gap=gaps, vertical="ecommerce_sku", self_price=80.0, margin_frac=0.3)
    rr = bidder.score_batch(f)
    mkt = f.unit_net_margin.values * CFG["economics"]["market_cpc_frac"] * 2.0         # typical clearing-CPC level
    win = lognorm.cdf(np.maximum(rr.optimal_cpc.values, 1e-9) / (mkt * 0.5), s=0.4)   # P(bid >= clearing cpc), clearing ~ LN(median .5*mkt)
    win = np.where(rr.optimal_cpc.values <= 0, 0.0, win)
    conv_per_auction = win * rr.pctr.values * rr.adj_pcvr.values
    fig = make_subplots(rows=1, cols=3, subplot_titles=("pCVR collapse vs price gap", "Bid shading: CPC vs static ROAS ($)", "Win probability & conversions per 1k auctions"),
                        specs=[[{}, {}, {"secondary_y": True}]])
    x = gaps * 100
    for y, n, c in ((rr.pcvr_xgb, "XGBoost", BLUE), (rr.pcvr_net, "Monotone NN", GREEN), (rr.adj_pcvr, "Blended", ORANGE)):
        fig.add_trace(go.Scatter(x=x, y=y, name=n, line=dict(color=c, width=3 if n == "Blended" else 1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=rr.optimal_cpc, name="Capacity-aware CPC", line=dict(color=ORANGE, width=3)), 1, 2)
    fig.add_trace(go.Scatter(x=x, y=rr.static_roas_bid, name="Static ROAS bid", line=dict(color=GRAY, dash="dash")), 1, 2)
    fig.add_trace(go.Scatter(x=x, y=rr.psi_parity, name="ψ(parity)", line=dict(color=GREEN, dash="dot")), 1, 2)
    fig.add_trace(go.Scatter(x=x, y=win, name="P(win) (left)", line=dict(color=BLUE)), 1, 3, secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=conv_per_auction * 1000, name="Conversions / 1k auctions (right)", line=dict(color=ORANGE, width=3)), 1, 3, secondary_y=True)
    i = int(np.abs(gaps - my_gap).argmin())
    for c_ in (1, 2, 3):
        fig.add_vline(x=my_gap * 100, line=dict(color=RED, dash="dot"), row=1, col=c_); fig.add_vline(x=3, line=dict(color=GRAY, width=0.8), row=1, col=c_)
        fig.update_xaxes(title_text="Price gap (%) (+ = we're pricier)", row=1, col=c_)
    fig.update_layout(height=420, margin=dict(t=50)); st.plotly_chart(fig, width="stretch")
    k = st.columns(5)
    k[0].metric("pCVR at your gap", f"{rr.adj_pcvr.iloc[i]:.2%}", f"{rr.adj_pcvr.iloc[i] - rr.adj_pcvr.iloc[np.abs(gaps).argmin()]:+.2%} vs parity")
    k[1].metric("Bid (CPC)", f"${rr.optimal_cpc.iloc[i]:.2f}"); k[2].metric("Action", rr.action.iloc[i].split("_")[0].title())
    k[3].metric("P(win)", f"{win[i]:.0%}"); k[4].metric("Conversions / 1k auctions", f"{conv_per_auction[i] * 1000:.1f}")
    st.markdown("**Expected conversions per 1,000 auctions: price gap × days to expiration**")
    gg = np.linspace(-0.08, 0.12, 21); dd = np.array([0, 3, 7, 14, 21, 30, 45, 60, 90])
    G, D = np.meshgrid(gg, dd)
    fm = scenario_frame(capacity=cap3, load_factor=load3, days=D.ravel(), demand_ratio=ratio3, gap=G.ravel(), vertical="ecommerce_sku", self_price=80.0, margin_frac=0.3)
    rm = bidder.score_batch(fm); mk = fm.unit_net_margin.values * CFG["economics"]["market_cpc_frac"] * 2.0
    wm = np.where(rm.optimal_cpc.values <= 0, 0, lognorm.cdf(np.maximum(rm.optimal_cpc.values, 1e-9) / (mk * 0.5), s=0.4))
    Z = (wm * rm.pctr.values * rm.adj_pcvr.values * 1000).reshape(D.shape)
    hm = go.Figure(go.Heatmap(x=gg * 100, y=dd, z=Z, colorscale="Viridis", colorbar=dict(title="conv/1k")))
    hm.update_layout(height=380, xaxis_title="Price gap (%)", yaxis_title="Days to expiration", yaxis=dict(type="category"), margin=dict(t=20))
    st.plotly_chart(hm, width="stretch")

# ============================================================== TAB 4
with tabs[3]:
    st.subheader("Batch schedule optimizer & circuit breaker")
    c1, c2 = st.columns([1, 1])
    with c1:
        src = st.radio("Batch source", ["Hospitality (pre-populated)", "Retail / e-commerce (pre-populated)", "Mixed (pre-populated)", "Upload CSV"], key="t4src")
        n_rows = st.slider("Rows", 500, 20000, 5000, step=500, key="t4n")
        up = st.file_uploader("CSV columns: total_capacity, remaining_units, days_to_expiration, organic_demand_forecast, unit_net_margin, self_price, lowest_competitor_price (+ optional item_id, vertical, second_lowest_price, expiry_date_idx)", type="csv") if src == "Upload CSV" else None
    if src == "Upload CSV":
        base = pd.read_csv(up) if up is not None else None
    else:
        base = sample_batch({"Hospitality (pre-populated)": "hospitality_room", "Retail / e-commerce (pre-populated)": "ecommerce_sku"}.get(src, "mixed"), n_rows)
    with c2:
        st.markdown("**Inventory-depletion webhook simulator**")
        items = sorted(base["item_id"].unique().tolist()) if base is not None and "item_id" in base else []
        wid = st.selectbox("Item", items[:500] or [0], key="t4wid"); ev = st.selectbox("Event", ["stockout", "group_booking", "restock"], key="t4ev")
        units = st.number_input("Units (group booking)", 0, 500, 30, key="t4u")
        if st.button("Fire inventory-alert webhook"):
            payload = {"item_id": int(wid), "event_type": ev, "units": int(units)}
            try:
                resp = requests.post(f"{API_URL}/api/v1/webhook/inventory-alert", json=payload, timeout=1.5); ok = resp.status_code == 200
                st.success(f"POSTed to API ({API_URL}) → {resp.json().get('effect')}") if ok else st.error(resp.text)
            except Exception:
                st.info("API not reachable — applying override in-process.")
            if ev == "stockout": bidder.overrides.set(wid, None, "throttle", 0, 3600, "ui stockout")
            elif ev == "group_booking": bidder.overrides.set(wid, None, "reduce", int(units), 3600, "ui group booking")
            else: bidder.overrides.clear(wid)
        ov = bidder.overrides.active()
        st.caption(f"Active in-process overrides: {len(ov)}"); 
        if ov: st.dataframe(pd.DataFrame(ov)[["item_id", "mode", "units", "reason"]], height=120)
    if base is None:
        st.info("Upload a CSV to continue.")
    else:
        miss = [c for c in ["total_capacity", "remaining_units", "days_to_expiration", "organic_demand_forecast", "unit_net_margin", "self_price", "lowest_competitor_price"] if c not in base]
        if miss: st.error(f"Missing columns: {miss}")
        else:
            t0 = time.perf_counter(); res = bidder.score_batch(base); dt = time.perf_counter() - t0
            out = pd.concat([base.reset_index(drop=True), res.drop(columns=["item_id"])], axis=1)
            st.success(f"Scored {len(out):,} items on {bidder.device} in {dt * 1e3:.0f} ms ({len(out) / max(dt, 1e-9):,.0f} items/s)")
            cnt = out.action.value_counts().reindex(ACTIONS).fillna(0).astype(int)
            k = st.columns(4)
            for col, a in zip(k, ACTIONS): col.metric(a.replace("_", " ").title(), f"{cnt[a]:,}", f"{cnt[a] / len(out):.0%}")
            sel = st.multiselect("Filter by action", ACTIONS, default=ACTIONS, key="t4f")
            view = out[out.action.isin(sel)]
            show = [c for c in ["item_id", "vertical", "remaining_units", "total_capacity", "days_to_expiration", "price_gap_pct", "sellout_prob", "shadow_price",
                                "incremental_margin", "adj_pcvr", "optimal_cpc", "static_roas_bid", "bid_modifier_pct", "action"] if c in view]
            if "price_gap_pct" not in view: view = view.assign(price_gap_pct=(view.self_price - view.lowest_competitor_price) / view.self_price)
            st.dataframe(view[show].round(4), height=330, width="stretch")
            fig = go.Figure(go.Bar(x=cnt.index, y=cnt.values, marker_color=[BADGE[a][0] for a in cnt.index])); fig.update_layout(height=260, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
            st.download_button("⬇ Download bid schedule CSV", view.to_csv(index=False).encode(), "bid_schedule.csv", "text/csv")
            (OUT / "data").mkdir(exist_ok=True); out.to_csv(OUT / "data" / "bid_schedule_latest.csv", index=False)

# ============================================================== TAB 5
with tabs[4]:
    st.subheader("Offline counterfactual backtest & model diagnostics")
    mm, bt = load_json("model_metrics.json"), load_json("backtest.json")
    if not mm or not bt: st.warning("Run `python run_e2e_pipeline.py` to generate metrics.")
    else:
        st.markdown("##### Model training metrics (validation)")
        rows = []
        for n, k in (("pCTR · XGBoost", "pctr_xgb"), ("pCVR|click · XGBoost", "pcvr_xgb"), ("pCVR|click · Monotone NN", "monotone_pcvr_net")):
            m = mm[k]; rows.append({"model": n, "LogLoss": m["logloss"], "ROC-AUC": m["roc_auc"], "Brier": m["brier"], "ECE": m["ece"], "n": m["n"]})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
        s = mm["shadow_price_demand_net"]; sv = mm["serving"]
        k = st.columns(5); k[0].metric("Demand NB-NLL", f"{s['val_nb_nll']:.3f}"); k[1].metric("Sell-out AUC", f"{s['sellout_auc']:.3f}")
        k[2].metric("Single-item p50", f"{sv['single_ms_p50']:.2f} ms"); k[3].metric("50k batch", f"{sv['batch_50k_seconds'] * 1e3:.0f} ms"); k[4].metric("Device", mm["hardware"]["device"].upper())
        cal = go.Figure()
        for key, c in (("pctr", BLUE), ("pcvr", ORANGE)):
            cc = mm[key]["calibration"]; cal.add_trace(go.Scatter(x=[a["pred"] for a in cc], y=[a["obs"] for a in cc], mode="lines+markers", name=key, line=dict(color=c)))
        cal.add_trace(go.Scatter(x=[0, 0.4], y=[0, 0.4], line=dict(color=GRAY, dash="dash"), name="perfect"))
        cal.update_layout(height=340, title="Calibration curves (validation)", xaxis_title="Predicted", yaxis_title="Observed"); st.plotly_chart(cal, width="stretch")
        st.markdown("##### Policy comparison (held-out dates, expected-value replay)")
        pol = ["Static_ROAS_Bidder", "Heuristic_Rule_Bidder", "GPU_Capacity_Aware_Bidder"]
        tab = pd.DataFrame({p: bt[p]["expected"] for p in pol}).T[["auctions_won_pct", "spend", "total_net_margin", "incremental_net_margin", "wasted_spend", "distressed_clearance_rate", "revpam", "roas_on_spend"]]
        st.dataframe(tab.round(3), width="stretch")
        u = bt["uplift_vs_static"]; k = st.columns(3)
        k[0].metric("Incremental net margin vs Static ROAS", f"${u['incremental_net_margin_delta']:,.0f}"); k[1].metric("Wasted spend reduction", f"{u['wasted_spend_reduction_pct']:.0f}%"); k[2].metric("Spend change", f"{u['spend_change_pct']:+.0f}%")
        with st.expander("Realized-outcome replay (sampled binary outcomes)"):
            st.dataframe(pd.DataFrame({p: bt[p]["realized"] for p in pol}).T.round(3))
        st.markdown("##### Saved charts (`output/plots/`)")
        for p in sorted((OUT / "plots").glob("*.png")): st.image(str(p), caption=p.name, width="stretch")

# ============================================================== TAB 6
def fmt(v):
    if v is None: return "–"
    if isinstance(v, bool): return str(v)
    if isinstance(v, (int, np.integer)): return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        a = abs(v)
        return f"{v:,.0f}" if a >= 1000 else (f"{v:.2f}" if a >= 10 else f"{v:.4f}" if a < 1 else f"{v:.3f}")
    return str(v)


def kv_table(m, skip=("policies", "uplift_vs_static", "seg_action_mix", "probes")):
    return pd.DataFrame([{"metric": k, "value": fmt(v)} for k, v in m.items() if k not in skip and not isinstance(v, (dict, list))])


def checks_md(checks):
    return "\n".join(f"- {'✅' if c['pass'] else '❌'} {c['name']}" + (f" — `{c['detail']}`" if c.get("detail") else "") for c in checks)


def policy_df(pol):
    names = {"Static_ROAS_Bidder": "Static ROAS", "Heuristic_Rule_Bidder": "Heuristic rules", "GPU_Capacity_Aware_Bidder": "Capacity-aware"}
    cols = ["auctions_won_pct", "spend", "incremental_conversions", "total_net_margin", "incremental_net_margin", "wasted_spend", "revpam"]
    return pd.DataFrame({names[k]: {c: (v["expected"] if "expected" in v else v)[c] for c in cols} for k, v in pol.items()}).T.round(3)


def policy_bars(pol, title):
    names = {"Static_ROAS_Bidder": "Static ROAS", "Heuristic_Rule_Bidder": "Heuristic", "GPU_Capacity_Aware_Bidder": "Capacity-aware"}
    cols = {"Static ROAS": GRAY, "Heuristic": BLUE, "Capacity-aware": ORANGE}
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Incremental net margin ($)", "Wasted spend ($)", "Spend ($)"))
    for j, k in enumerate(("incremental_net_margin", "wasted_spend", "spend"), 1):
        for p, v in pol.items():
            e = v["expected"] if "expected" in v else v
            fig.add_trace(go.Bar(x=[names[p]], y=[e[k]], marker_color=cols[names[p]], showlegend=False, text=[f"{e[k]:,.0f}"], textposition="outside"), 1, j)
    fig.update_layout(height=300, margin=dict(t=40, b=10), title=title); return fig


def render_example(f, e, key):
    with st.container(border=True):
        st.markdown(f"##### Example {e['example']} · {e['label']}")
        st.caption(f"checks passed: **{e['checks_passed']}/{e['checks_total']}**" + (f" · segment {e['segment_rows']:,} held-out auctions" if f["id"] != "E" else ""))
        if "stages" not in e: st.warning(e.get("error", "no data")); return
        for k, stg in enumerate(e["stages"]):
            ok = all(c["pass"] for c in stg["checks"])
            with st.expander(f"{'✅' if ok else '⚠️'} {stg['stage']}", expanded=True):
                m = stg["metrics"]
                if stg["stage"].startswith("S5") and f["id"] != "E":
                    up = m["uplift_vs_static"]; c = st.columns(3)
                    c[0].metric("Δ incremental margin vs Static", f"${up['incremental_net_margin_delta']:,.0f}"); c[1].metric("Wasted spend", f"{-up['wasted_spend_reduction_pct']:+.0f}%"); c[2].metric("Spend", f"{up['spend_change_pct']:+.0f}%")
                    st.dataframe(policy_df(m["policies"]), width="stretch")
                else:
                    st.dataframe(kv_table(m), hide_index=True, width="stretch", height=min(35 * (len(kv_table(m)) + 1) + 3, 380))
                    if "seg_action_mix" in m: st.caption("segment action mix: " + ", ".join(f"{a.split('_')[0]} {v:.0%}" for a, v in m["seg_action_mix"].items()))
                    if "probes" in m: st.dataframe(pd.DataFrame(m["probes"]).round(4), hide_index=True, width="stretch")
                st.markdown(checks_md(stg["checks"]))
        sr = e.get("series")
        if sr:
            g, l = sr["gap"], sr["load"]
            fg = make_subplots(rows=1, cols=2, subplot_titles=("pCVR vs price gap", "CPC bid vs price gap"))
            for y, n, c in ((g["pcvr_xgb"], "XGBoost", BLUE), (g["pcvr_net"], "Monotone NN", GREEN), (g["adj_pcvr"], "Blended", ORANGE)):
                fg.add_trace(go.Scatter(x=g["gap_pct"], y=y, name=n, line=dict(color=c, width=3 if n == "Blended" else 1.4)), 1, 1)
            fg.add_trace(go.Scatter(x=g["gap_pct"], y=g["optimal_cpc"], name="Capacity-aware CPC", line=dict(color=ORANGE, width=3)), 1, 2)
            fg.add_trace(go.Scatter(x=g["gap_pct"], y=g["static_bid"], name="Static ROAS", line=dict(color=GRAY, dash="dash")), 1, 2)
            fg.update_xaxes(title_text="Price gap (%)"); fg.update_layout(height=290, margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.35)); st.plotly_chart(fg, width="stretch", key=f"{key}_g")
            fl_ = make_subplots(rows=1, cols=2, subplot_titles=("Shadow price λ ($) & sell-out prob.", "CPC bid vs load factor"), specs=[[{"secondary_y": True}, {}]])
            fl_.add_trace(go.Scatter(x=l["load_pct"], y=l["shadow_price"], name="λ", line=dict(color=ORANGE, width=3)), 1, 1, secondary_y=False)
            fl_.add_trace(go.Scatter(x=l["load_pct"], y=l["sellout_prob"], name="P(sell-out)", line=dict(color=BLUE)), 1, 1, secondary_y=True)
            fl_.add_trace(go.Scatter(x=l["load_pct"], y=l["optimal_cpc"], name="CPC", line=dict(color=GREEN, width=3), showlegend=False), 1, 2)
            for c_ in (1, 2): fl_.add_vline(x=l["now_load_pct"], line=dict(color=RED, dash="dot"), row=1, col=c_)
            fl_.update_xaxes(title_text="Load factor (%) — red line = this example"); fl_.update_layout(height=290, margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.35)); st.plotly_chart(fl_, width="stretch", key=f"{key}_l")


with tabs[5]:
    st.subheader("End-to-end flows · 5 flows × 2 examples")
    st.caption("Every example runs the full chain S1 state → S2 organic demand & shadow price → S3 parity-aware pCVR → S4 bid & guardrail → S5 auction replay, with metrics and pass/fail checks at each stage. "
               "Flows A–D replay held-out test auctions; flow E drives the live circuit-breaker override store.")
    fp = OUT / "metrics" / "flows_report.json"
    if st.button("🔄 Recompute flows (GPU)", key="t6rebuild") or not fp.exists():
        with st.spinner("Building flows…"): rep = build_flows(CFG, bidder)
    else:
        rep = json.loads(fp.read_text())
    ov = rep["overall"]
    chips = "".join(f"<div style='flex:1;padding:8px 10px;border-radius:8px;background:{'#2f9e6e' if ov['per_stage_checks'][s_]['passed']==ov['per_stage_checks'][s_]['total'] else '#e8833a'};color:white;font-size:.85rem'>"
                    f"<b>{s_}</b><br>{ov['per_stage_checks'][s_]['passed']}/{ov['per_stage_checks'][s_]['total']} checks</div>" for s_ in STAGES)
    st.markdown(f"<div style='display:flex;gap:6px;margin:6px 0 14px 0'>{chips}</div>", unsafe_allow_html=True)
    names = ["A · Throttle (near-full)", "B · Boost (distressed)", "C · Suppress (undercut)", "D · Standard (healthy)", "E · Live breaker", "Overall metrics"]
    inner = st.tabs(names)
    for t_, f in zip(inner[:5], rep["flows"]):
        with t_:
            m = f["metrics"]
            st.markdown(f"### Flow {f['id']} — {f['title']}  ·  expected action `{f['target_action']}`")
            st.write(f["description"])
            if f["id"] != "E":
                k = st.columns(6)
                k[0].metric("Stage checks", f"{m['checks_passed']}/{m['checks_total']}"); k[1].metric("Segment auctions", f"{m['segment_rows']:,}")
                k[2].metric("Guardrail hit-rate", f"{m['guardrail_hit_rate']:.0%}"); k[3].metric("pCVR MAE", f"{m['pcvr_mae']:.4f}")
                k[4].metric("Sell-out calib. gap", f"{m['sellout_calibration_gap']:.3f}"); k[5].metric("Δ incr. margin vs Static", f"${m['incremental_net_margin_delta_vs_static']:,.0f}")
                st.plotly_chart(policy_bars(m["policies"], f"Flow {f['id']} segment replay (all examples pooled)"), width="stretch", key=f"pb_{f['id']}")
            else:
                k = st.columns(3); k[0].metric("Stage checks", f"{m['checks_passed']}/{m['checks_total']}"); k[1].metric("Events that throttled", f"{m['probes_throttled']}/{m['probes_total']}"); k[2].metric("Probe latency p50", f"{m['latency_ms_p50']:.2f} ms")
            cols = st.columns(2)
            for col, e in zip(cols, f["examples"]):
                with col: render_example(f, e, f"{f['id']}{e['example']}")
    with inner[5]:
        fa = ov["full_test"]; sv = ov.get("serving") or {}
        k = st.columns(5)
        k[0].metric("Stage checks passed", f"{ov['checks_passed']}/{ov['checks_total']}"); k[1].metric("Flows × examples", f"{ov['flows']} × 2")
        k[2].metric("Δ incr. margin (full test)", f"${fa['incremental_net_margin_delta_vs_static']:,.0f}"); k[3].metric("Wasted-spend reduction", f"{fa['wasted_spend_reduction_pct']:.0f}%")
        k[4].metric("Single-item p50", f"{sv.get('single_ms_p50', float('nan')):.2f} ms")
        k = st.columns(3); k[0].metric("Mean guardrail hit-rate", f"{ov['mean_guardrail_hit_rate']:.0%}"); k[1].metric("Mean pCVR MAE", f"{ov['mean_pcvr_mae']:.4f}"); k[2].metric("Mean sell-out calib. gap", f"{ov['mean_sellout_calibration_gap']:.3f}")
        st.markdown("##### Per-flow summary")
        rows = []
        for f in rep["flows"]:
            m = f["metrics"]
            rows.append({"flow": f"{f['id']} · {f['title']}", "action": f["target_action"], "segment rows": m.get("segment_rows"), "guardrail hit-rate": m.get("guardrail_hit_rate"),
                         "pCVR MAE": m.get("pcvr_mae"), "sell-out gap": m.get("sellout_calibration_gap"), "Δ incr. margin $": m.get("incremental_net_margin_delta_vs_static"),
                         "wasted spend Δ%": None if m.get("wasted_spend_reduction_pct") is None else -m["wasted_spend_reduction_pct"], "checks": f"{m['checks_passed']}/{m['checks_total']}"})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
        st.markdown("##### Checks by stage")
        ps = pd.DataFrame([{"stage": s_, "passed": v["passed"], "failed": v["total"] - v["passed"]} for s_, v in ov["per_stage_checks"].items()])
        fig = go.Figure([go.Bar(x=ps.stage, y=ps.passed, name="passed", marker_color=GREEN), go.Bar(x=ps.stage, y=ps.failed, name="failed", marker_color=RED)]); fig.update_layout(barmode="stack", height=280, margin=dict(t=10)); st.plotly_chart(fig, width="stretch", key="ov_stage")
        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(policy_bars(fa["policies"], f"Full held-out test ({fa['rows']:,} auctions)"), width="stretch", key="ov_full")
        with c2: st.plotly_chart(policy_bars(ov["flow_segments_pooled"]["policies"], f"Flows A–D pooled ({ov['flow_segments_pooled']['rows']:,} auctions)"), width="stretch", key="ov_pool")
        st.dataframe(policy_df(fa["policies"]), width="stretch")
        fz = go.Figure()
        for pn, col in (("Static_ROAS_Bidder", GRAY), ("Heuristic_Rule_Bidder", BLUE), ("GPU_Capacity_Aware_Bidder", ORANGE)):
            fz.add_trace(go.Bar(x=[f["id"] for f in rep["flows"] if f["id"] != "E"], y=[f["metrics"]["policies"][pn]["expected"]["incremental_net_margin"] for f in rep["flows"] if f["id"] != "E"], name=pn.replace("_Bidder", "").replace("_", " "), marker_color=col))
        fz.update_layout(barmode="group", height=320, title="Incremental net margin by flow segment ($)", margin=dict(t=50)); st.plotly_chart(fz, width="stretch", key="ov_flow")
        st.caption(f"Report generated {rep['generated']} · build {ov['build_seconds']}s · device {ov['device']} · `output/metrics/flows_report.json` · API `GET /api/v1/flows?id=A&series=true`")
