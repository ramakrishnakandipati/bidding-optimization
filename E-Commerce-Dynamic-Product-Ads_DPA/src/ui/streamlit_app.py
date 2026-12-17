"""Streamlit dashboard for the DPA Profit Optimizer (talks to the Flask API, falls back to in-process GPU engine).

Run:  streamlit run src/ui/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src.utils.gpu_utils import load_config

CFG = load_config()
OUT = ROOT / "output"
API_URL = os.environ.get("DPA_API_URL", f"http://{CFG['api']['host']}:{CFG['api']['port']}")
C_STD, C_PROFIT, C_WARN = "#7a7f87", "#0f8b6d", "#c8372d"
ARCH_COL = {"revenue_trap": "#c8372d", "profit_gem": "#0f8b6d", "loss_leader": "#d98a1f", "standard": "#a9aeb6"}

st.set_page_config(page_title="DPA Profit Optimizer", page_icon=":bar_chart:", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1500px;}
div[data-testid="stMetric"] {background:#f6f8f9; border:1px solid #e3e7ea; border-radius:10px; padding:10px 14px;}
.pill {display:inline-block; padding:2px 10px; border-radius:12px; font-weight:600; font-size:0.85rem; color:white;}
.pill-bid {background:#0f8b6d;} .pill-nobid {background:#c8372d;}
h1 {font-size: 1.9rem !important;}
div[data-testid="stMetricValue"] {font-size: 1.45rem !important;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------ backend
class Backend:
    """HTTP client for the Flask API with transparent in-process fallback."""

    def __init__(self):
        self.engine = None
        self.mode = "api"
        try:
            r = requests.get(f"{API_URL}/health", timeout=2)
            r.raise_for_status()
        except Exception:
            self.mode = "in-process"
            from src.api.flask_app import InferenceEngine
            self.engine = InferenceEngine(CFG)

    def _post(self, path, body):
        r = requests.post(f"{API_URL}{path}", json=body, timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(r.json().get("error", r.text))
        return r.json()

    def health(self):
        return requests.get(f"{API_URL}/health", timeout=10).json() if self.mode == "api" else self.engine.health()

    def personas(self):
        return requests.get(f"{API_URL}/api/v1/personas", timeout=10).json() if self.mode == "api" else self.engine.personas

    def bid(self, body):
        return self._post("/api/v1/bid", body) if self.mode == "api" else self.engine.bid(body)

    def enrich(self, body):
        return self._post("/api/v1/feed/enrich", body) if self.mode == "api" else self.engine.enrich_feed(body)

    def simulate(self, budget):
        return (self._post("/api/v1/simulate/budget", {"budget": budget})["results"] if self.mode == "api"
                else self.engine.simulate(budget))


@st.cache_resource(show_spinner="Connecting to the GPU inference engine...")
def get_backend() -> Backend:
    return Backend()


@st.cache_data(show_spinner=False)
def load_catalog() -> pd.DataFrame:
    return pd.read_parquet(OUT / "features" / "sku_features.parquet")


def read_json(rel: str):
    p = OUT / rel
    return json.loads(p.read_text()) if p.exists() else None


def show_image(rel: str, caption: str | None = None):
    p = OUT / rel
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"{rel} not found - run `python scripts/run_pipeline.py`.")


if not (OUT / "models" / "esmm_ple.pt").exists():
    st.error("Artifacts missing. Run `python scripts/run_pipeline.py` first.")
    st.stop()

be = get_backend()
st.title("E-Commerce DPA Profit Optimizer")
st.caption("Bid on expected net contribution margin, not revenue:  Expected Profit = pCTR x pCVR x Expected Basket Net Margin")
h = be.health()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Inference device", h["gpu"].get("device", "cpu"))
c2.metric("Backend", f"{be.mode} / {h['retrieval_backend']}")
c3.metric("VRAM used (MB)", f"{h['gpu'].get('allocated_mb', 0):.0f} / {h['gpu'].get('total_vram_mb', 0):.0f}")
c4.metric("Uptime (s)", f"{h['uptime_seconds']:.0f}")

tabs = st.tabs(["1. Live RTB Bid Simulator", "2. Catalog Economics & Revenue Traps", "3. Model Performance & GPU Telemetry",
                "4. Feed Enrichment & CAPI", "5. Auction Counterfactual Simulator"])


# ------------------------------------------------------------------------------------------ tab 1
def carousel_df(res: dict) -> pd.DataFrame:
    rows = [{"#": c["rank"], "SKU": c["sku_id"], "Category": c["category"], "Segment": c["segment"], "Price $": round(c["retail_price"], 2),
             "pCTR": round(c["pCTR"], 4), "pCVR": round(c["pCVR"], 4), "pReturn": round(c["pReturn"], 3),
             "Net margin $": round(c["Net_Margin"], 2), "Exp. profit $/imp": round(c["expected_profit"], 4),
             "Margin tier": c["margin_tier"]} for c in res["carousel"]]
    return pd.DataFrame(rows)


with tabs[0]:
    personas = be.personas()
    left, right = st.columns([1, 3])
    with left:
        st.subheader("Bid request")
        pkey = st.selectbox("User persona", list(personas), format_func=lambda k: personas[k]["label"], key="persona")
        floor = st.slider("Floor CPM", 1.0, 200.0, 8.0, 1.0, key="floor")
        poas = st.slider("Target POAS", 1.0, 10.0, 3.0, 0.5, key="poas")
        device = st.selectbox("Device", ["mobile", "desktop", "tablet"], key="device")
        exch = st.selectbox("Ad exchange", ["ex_alpha", "ex_beta", "ex_gamma"], key="exch")
        topk = st.slider("Carousel size", 1, 6, 3, key="topk")
        pr = personas[pkey]
        st.caption(f"avg viewed price ${pr['avg_view_price']:.0f}, hist. return rate {pr['hist_return_rate']:.1%}, "
                   f"cart abandons {pr['cart_abandons_30d']}")
        st.json(pr["category_affinity"], expanded=False)
    req = {"user_profile": {"persona": pkey}, "auction_context": {"floor_cpm": floor, "target_poas": poas, "device": device, "exchange": exch},
           "top_k": topk}
    try:
        res_p = be.bid({**req, "strategy": "profit_aware"})
        res_s = be.bid({**req, "strategy": "standard_roas"})
    except Exception as e:
        st.error(f"Bid request failed: {e}")
        st.stop()
    with right:
        cA, cB = st.columns(2)
        for col, res, title, color in [(cA, res_s, "Standard ROAS DPA", C_STD), (cB, res_p, "Profit-Aware DPA", C_PROFIT)]:
            with col:
                st.markdown(f"### {title}")
                pill = "pill-bid" if res["bid_decision"] == "BID" else "pill-nobid"
                st.markdown(f'<span class="pill {pill}">{res["bid_decision"]}</span> &nbsp; <small>{res["reason"]}</small>', unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m3, m4 = st.columns(2)
                m1.metric("Bid CPM", f"${res['Shaded_Bid_CPM']:,.1f}")
                m2.metric("Max CPM", f"${res['max_profitable_cpm']:,.1f}")
                m3.metric("P(win)", f"{res['win_probability']:.0%}")
                m4.metric("Latency", f"{res['inference_latency_ms']:.1f} ms", delta="SLA ok" if res["sla_met"] else "SLA miss",
                          delta_color="normal" if res["sla_met"] else "inverse")
                st.dataframe(carousel_df(res), hide_index=True, width="stretch")
        lead_s, lead_p = res_s["carousel"][0], res_p["carousel"][0]
        st.markdown("#### Why the carousels differ")
        cmp = pd.DataFrame({
            "Policy": ["Standard ROAS DPA", "Profit-Aware DPA"],
            "Lead SKU": [lead_s["sku_id"], lead_p["sku_id"]], "Segment": [lead_s["segment"], lead_p["segment"]],
            "Price $": [lead_s["retail_price"], lead_p["retail_price"]], "Net margin $": [lead_s["Net_Margin"], lead_p["Net_Margin"]],
            "Expected profit $/imp": [lead_s["expected_profit"], lead_p["expected_profit"]],
            "Bid CPM": [res_s["Shaded_Bid_CPM"], res_p["Shaded_Bid_CPM"]]})
        fig = go.Figure()
        fig.add_bar(x=cmp.Policy, y=cmp["Expected profit $/imp"], marker_color=[C_STD, C_PROFIT], text=cmp["Expected profit $/imp"].round(3),
                    textposition="outside")
        fig.update_layout(height=280, margin=dict(t=20, b=20), yaxis_title="Expected profit of lead SKU ($/impression)", template="plotly_white")
        k1, k2 = st.columns([2, 3])
        k1.plotly_chart(fig, width="stretch")
        k2.dataframe(cmp.round(3), hide_index=True, width="stretch")
        if res_p["bid_decision"] == "NO_BID" and res_s["bid_decision"] == "BID":
            st.warning("Standard DPA would pay for this impression; Profit-Aware DPA drops it (no profitable SKU at this floor / POAS).")

# ------------------------------------------------------------------------------------------ tab 2
with tabs[1]:
    sk = load_catalog().copy()
    sk["segment"] = sk.archetype
    st.subheader("Catalog unit economics")
    f1, f2, f3 = st.columns(3)
    cats = f1.multiselect("Category", sorted(sk.category.unique()), default=sorted(sk.category.unique()))
    pmin, pmax = f2.slider("Price range ($)", 5, 3200, (5, 3200))
    segs = f3.multiselect("Segment", sorted(sk.segment.unique()), default=sorted(sk.segment.unique()))
    d = sk[sk.category.isin(cats) & sk.segment.isin(segs) & sk.retail_price.between(pmin, pmax)]
    fig = px.scatter(d, x="retail_price", y=d.net_margin_pct * 100, color="segment", color_discrete_map=ARCH_COL, log_x=True,
                     hover_data=["sku_id", "category", "base_return_rate", "halo_basket_multiplier", "net_sku_margin"],
                     labels={"retail_price": "Retail price ($, log)", "y": "Net margin %"}, opacity=0.7, height=480, template="plotly_white")
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_traces(marker=dict(size=7))
    st.plotly_chart(fig, width="stretch")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Revenue Traps** - high price, razor-thin margin")
        trap = d[d.is_revenue_trap == 1].sort_values("retail_price", ascending=False).head(25)
        st.dataframe(trap[["sku_id", "category", "retail_price", "cogs", "base_return_rate", "net_sku_margin", "net_margin_pct", "hist_ctr"]]
                     .round(3), hide_index=True, width="stretch")
        st.caption(f"{int((d.is_revenue_trap == 1).sum())} traps in view; mean net margin {d[d.is_revenue_trap == 1].net_margin_pct.mean():.1%}"
                   if (d.is_revenue_trap == 1).any() else "No traps in the current filter.")
    with t2:
        st.markdown("**Halo basket drivers** - low standalone margin, high cross-sell profit")
        halo = d.sort_values("halo_profit", ascending=False).head(25)
        st.dataframe(halo[["sku_id", "category", "retail_price", "net_sku_margin", "halo_basket_multiplier", "halo_profit",
                           "expected_basket_margin"]].round(2), hide_index=True, width="stretch")
    st.markdown("**Segment summary**")
    summ = d.groupby("segment").agg(skus=("sku_id", "count"), mean_price=("retail_price", "mean"), mean_net_margin_pct=("net_margin_pct", "mean"),
                                    mean_return_rate=("base_return_rate", "mean"), mean_halo_profit=("halo_profit", "mean")).round(3)
    st.dataframe(summ, width="stretch")

# ------------------------------------------------------------------------------------------ tab 3
with tabs[2]:
    mm = read_json("metrics/model_metrics.json")
    if mm:
        st.subheader("Held-out test metrics")
        rows = []
        for model, m in mm.items():
            rows.append({"Model": model, "pCTR AUC": m["ctr"]["auc"], "pCTR LogLoss": m["ctr"]["logloss"], "pCTCVR AUC": m["ctcvr"]["auc"],
                         "pCTCVR ECE": m["ctcvr"]["ece"], "pReturn AUC": m["return"]["auc"], "Margin MAE $": m["margin"]["mae"],
                         "Static-formula MAE $": m["margin"]["static_formula_mae"], "corr(pCTCVR, truth)": m["vs_truth"]["corr_ctcvr"]})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
    rm = read_json("metrics/retrieval_metrics.json")
    if rm:
        st.caption(f"Two-Tower retrieval ({rm['backend']}): recall@50 unfiltered {rm['recall@50_unfiltered']:.1%}, with stock+margin filters "
                   f"{rm['recall@50_filtered']:.1%} (random: {rm['random_recall@k']:.1%}); {rm['n_pass_filters']}/{rm['n_skus']} SKUs pass business filters.")
    a, b = st.columns(2)
    with a:
        show_image("plots/roc_curves.png", "ROC curves")
        show_image("plots/esmm_loss_curves.png", "ESMM multi-task loss curves")
    with b:
        show_image("plots/calibration_curves.png", "Calibration")
        show_image("features/xgb_feature_importance.png", "GPU XGBoost feature importance")
    c, d_ = st.columns(2)
    with c:
        show_image("plots/bid_shading_curves.png", "First-price bid shading curves")
    with d_:
        show_image("features/shap_importance.png", "SHAP importance")
    st.subheader("GPU inference latency")
    lat = read_json("metrics/latency_benchmark.json")
    if lat:
        ld = pd.DataFrame([{"strategy": k, **{m: v[m] for m in ["p50_ms", "p95_ms", "p99_ms", "mean_ms"]}} for k, v in lat.items() if isinstance(v, dict) and "p50_ms" in v])
        fig = px.bar(ld.melt("strategy", var_name="stat", value_name="ms"), x="strategy", y="ms", color="stat", barmode="group", template="plotly_white", height=320)
        fig.add_hline(y=CFG["api"]["sla_ms"], line_dash="dash", line_color=C_WARN, annotation_text=f"SLA {CFG['api']['sla_ms']} ms")
        st.plotly_chart(fig, width="stretch")
    tele = OUT / "logs" / "gpu_telemetry.jsonl"
    if tele.exists():
        recs = [json.loads(line) for line in tele.read_text().splitlines()[-400:] if line.strip()]
        td = pd.DataFrame([{"ts": r["ts"], "tag": r["tag"], "allocated_mb": r.get("allocated_mb", 0), "reserved_mb": r.get("reserved_mb", 0)} for r in recs])
        st.markdown("**VRAM telemetry** (`output/logs/gpu_telemetry.jsonl`)")
        st.dataframe(td.tail(12), hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------ tab 4
with tabs[3]:
    st.subheader("Walled-garden feed enrichment and value-based bidding payloads")
    st.caption("Raw COGS stays inside; the walled garden only sees margin tiers (custom_label_0) and normalised value multipliers.")
    src = st.radio("Feed source", ["Sample from catalog", "Upload CSV / JSON"], horizontal=True)
    feed = None
    if src == "Upload CSV / JSON":
        up = st.file_uploader("SKU feed (columns: sku_id, price, cogs, shipping_cost, return_rate, halo_multiplier)", type=["csv", "json"])
        if up is not None:
            try:
                feed = pd.read_csv(up) if up.name.endswith(".csv") else pd.DataFrame(json.load(up))
            except Exception as e:
                st.error(f"Could not parse the feed: {e}")
    else:
        n = st.slider("Sample size", 5, 40, 12)
        cat = load_catalog().sample(n, random_state=7)
        feed = pd.DataFrame({"sku_id": cat.sku_id.astype(str), "price": cat.retail_price, "cogs": cat.cogs, "shipping_cost": cat.shipping_cost,
                             "return_rate": cat.base_return_rate, "halo_multiplier": cat.halo_basket_multiplier})
    platform = st.radio("Platform", ["meta", "google"], horizontal=True, format_func=lambda x: {"meta": "Meta CAPI", "google": "Google Enhanced Conversions"}[x])
    if feed is not None and len(feed):
        st.markdown("**Input feed (internal, contains COGS)**")
        st.dataframe(feed.head(15), hide_index=True, width="stretch")
        try:
            res = be.enrich({"platform": platform, "skus": json.loads(feed.to_json(orient="records"))})
        except Exception as e:
            st.error(f"Enrichment failed: {e}")
            st.stop()
        out_df = pd.DataFrame(res["skus"])
        keep = [c for c in ["sku_id", "hashed_sku_id", "custom_label_0", "value_multiplier", "value_signature"] if c in out_df]
        st.markdown("**Sanitised output (safe to send)**")
        st.dataframe(out_df[keep], hide_index=True, width="stretch")
        tc = pd.Series(res["tier_counts"]).rename_axis("tier").reset_index(name="skus")
        st.plotly_chart(px.bar(tc, x="tier", y="skus", color="tier", template="plotly_white", height=260), width="stretch")
        st.markdown(f"**{'Meta CAPI' if platform == 'meta' else 'Google Enhanced Conversions'} value-based conversion payload (first 3 SKUs)**")
        now = int(time.time())
        payload = []
        for r in res["skus"][:3]:
            if platform == "meta":
                payload.append({"event_name": "Purchase", "event_time": now, "action_source": "website",
                                "user_data": {"em": ["<sha256-normalised-email>"], "client_user_agent": "<ua>"},
                                "custom_data": {**r["capi_custom_data"], "value_multiplier": r["value_multiplier"]}})
            else:
                payload.append({"conversion_action": "customers/<id>/conversionActions/<id>", "conversion_date_time": time.strftime("%Y-%m-%d %H:%M:%S+00:00"),
                                "conversion_value": r["enhanced_conversion"]["conversion_value"], "currency_code": "USD",
                                "user_identifiers": [{"hashed_email": "<sha256-normalised-email>"}],
                                "custom_variables": {"custom_label_0": r["custom_label_0"], "item_id": r["hashed_sku_id"]}})
        st.code(json.dumps({"data": payload} if platform == "meta" else {"conversions": payload}, indent=2), language="json")
        st.download_button("Download enriched feed (JSON)", json.dumps(res, indent=2), file_name="enriched_feed.json", mime="application/json")

# ------------------------------------------------------------------------------------------ tab 5
with tabs[4]:
    st.subheader("Auction counterfactual simulator")
    st.caption("Budget-scaled replay of held-out auctions: Standard ROAS DPA vs Profit-Aware DPA (expected-value outcomes, ground-truth probabilities).")
    budget = st.slider("Ad budget ($)", CFG["evaluation"]["budget_min"], CFG["evaluation"]["budget_max"], 100000, 10000, format="$%d", key="budget")
    try:
        sim = be.simulate(float(budget))
    except Exception as e:
        st.error(f"Simulation failed: {e}")
        st.stop()
    A, B = sim["A_standard_roas"], sim["B_profit_aware"]
    k = st.columns(4)
    k[0].metric("Net profit - Profit-Aware", f"${B['net_profit']:,.0f}", delta=f"{B['net_profit'] - A['net_profit']:+,.0f} vs Standard")
    k[1].metric("POAS - Profit-Aware", f"{B['POAS']:.2f}", delta=f"{B['POAS'] - A['POAS']:+.2f}")
    k[2].metric("Return write-offs", f"${B['return_write_offs']:,.0f}", delta=f"{B['return_write_offs'] - A['return_write_offs']:+,.0f}", delta_color="inverse")
    k[3].metric("Gross revenue", f"${B['gross_revenue']:,.0f}", delta=f"{B['gross_revenue'] - A['gross_revenue']:+,.0f}", delta_color="off")
    tbl = pd.DataFrame({"Metric": ["Ad spend $", "Gross revenue $", "Return write-offs $", "Contribution margin $", "Net profit $", "ROAS", "POAS"],
                        "Standard ROAS DPA": [A["ad_spend"], A["gross_revenue"], A["return_write_offs"], A["contribution_margin"], A["net_profit"], A["ROAS"], A["POAS"]],
                        "Profit-Aware DPA": [B["ad_spend"], B["gross_revenue"], B["return_write_offs"], B["contribution_margin"], B["net_profit"], B["ROAS"], B["POAS"]]})
    g1, g2 = st.columns([3, 2])
    with g1:
        money = tbl.iloc[:5].melt("Metric", var_name="Policy", value_name="USD")
        fig = px.bar(money, x="Metric", y="USD", color="Policy", barmode="group", template="plotly_white", height=380,
                     color_discrete_map={"Standard ROAS DPA": C_STD, "Profit-Aware DPA": C_PROFIT})
        st.plotly_chart(fig, width="stretch")
    with g2:
        st.dataframe(tbl.round(2), hide_index=True, width="stretch")
        st.caption(f"Auctions consumed: Standard {A['auctions_consumed']:,} / Profit-Aware {B['auctions_consumed']:,}")
    show_image("plots/profit_vs_roas_comparison.png", "Cumulative replay on the held-out window")
    sj = read_json("metrics/auction_simulation.json")
    if sj:
        with st.expander("Full replay summary (incl. no-shading ablation)"):
            st.json({k: v for k, v in sj.items() if k.startswith(("A_", "B_", "C_", "lift"))})
