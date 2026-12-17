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

tabs = st.tabs(["0. End-to-End Flow", "1. Live RTB Bid Simulator", "2. Catalog Economics & Revenue Traps", "3. Model Performance & GPU Telemetry",
                "4. Feed Enrichment & CAPI", "5. Auction Counterfactual Simulator"])



# ------------------------------------------------------------------------------------------ tab 0: end-to-end flow
personas = be.personas()

def kv_table(d: dict) -> pd.DataFrame:
    return pd.DataFrame({"field": list(d), "value": [str(v) for v in d.values()]})


def pick_sku(cat: pd.DataFrame, archetype: str) -> pd.Series:
    d = cat[cat.archetype == archetype].sort_values("retail_price")
    return d.iloc[len(d) // 2]


def money(x: float) -> str:
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def flow_card(n, title, headline):
    return (f'<div style="flex:1;min-width:150px;background:#f6f8f9;border:1px solid #e3e7ea;border-top:4px solid {C_PROFIT};'
            f'border-radius:8px;padding:8px 10px;"><div style="font-size:0.75rem;color:#6b7280">STAGE {n}</div>'
            f'<div style="font-weight:700">{title}</div><div style="font-size:0.85rem;color:#374151;margin-top:4px">{headline}</div></div>')


with tabs[0]:
    ps, mm, rm = read_json("metrics/pipeline_summary.json"), read_json("metrics/model_metrics.json"), read_json("metrics/retrieval_metrics.json")
    sj, lat, shj = read_json("metrics/auction_simulation.json"), read_json("metrics/latency_benchmark.json"), read_json("models/bid_shader.json")
    fm = read_json("features/feature_meta.json")
    if not (ps and mm and rm and sj and lat and shj):
        st.warning("Metrics missing - run `python scripts/run_pipeline.py`.")
        st.stop()
    esmm_m = mm["ESMM-PLE (CUDA)"]
    xgb_m = mm["XGBoost (GPU)"]
    A, B, C = sj["A_standard_roas"], sj["B_profit_aware"], sj["C_margin_rank_no_shading"]
    lift = sj["lift_B_vs_A"]
    st.subheader("End-to-end flow: from raw impressions to a profitable bid")
    st.caption("Every stage shows its own metrics from the last pipeline run plus two live examples. Pick the two bid examples below; "
               "they drive stages 3-6.")

    ctl = st.columns([2, 2, 1, 1])
    ex_a = ctl[0].selectbox("Example A persona", list(personas), index=0, format_func=lambda k: personas[k]["label"], key="e2e_a")
    ex_b = ctl[1].selectbox("Example B persona", list(personas), index=1, format_func=lambda k: personas[k]["label"], key="e2e_b")
    e_floor = ctl[2].number_input("Floor CPM", 1.0, 200.0, 8.0, 1.0, key="e2e_floor")
    e_poas = ctl[3].number_input("Target POAS", 1.0, 10.0, 3.0, 0.5, key="e2e_poas")

    def run_example(persona):
        base = {"user_profile": {"persona": persona}, "auction_context": {"floor_cpm": e_floor, "target_poas": e_poas}, "top_k": 3}
        return be.bid({**base, "strategy": "profit_aware", "trace": True}), be.bid({**base, "strategy": "standard_roas"})

    try:
        (pa, sa), (pb, sb) = run_example(ex_a), run_example(ex_b)
    except Exception as e:
        st.error(f"Example bid failed: {e}")
        st.stop()
    examples = [(ex_a, "A", pa, sa), (ex_b, "B", pb, sb)]

    # ---- overall headline + flow strip
    st.markdown("##### Overall metrics (last pipeline run)")
    o = st.columns(6)
    o[0].metric("Net profit lift B vs A", f"{lift['net_profit_lift_pct']:+.0f}%", delta=f"${lift['net_profit_delta']:+,.0f}")
    o[1].metric("POAS  A -> B", f"{A['POAS']:.2f} -> {B['POAS']:.2f}")
    o[2].metric("Ad spend change", f"{lift['ad_spend_change_pct']:+.0f}%")
    o[3].metric("pCTCVR AUC (ESMM)", f"{esmm_m['ctcvr']['auc']:.3f}")
    o[4].metric("p95 bid latency", f"{lat['profit_aware']['p95_ms']:.1f} ms")
    o[5].metric("SLA met (<15 ms)", f"{lat['profit_aware']['sla_met_frac']:.0%}")
    st.markdown('<div style="display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 4px 0">' + "".join([
        flow_card(1, "Data", f"{ps['data']['events']:,} events, {ps['data']['skus']:,} SKUs"),
        flow_card(2, "Features", f"{len(fm['feature_cols'])} features, net-margin + halo"),
        flow_card(3, "Retrieval", f"recall@50 {rm['recall@50_filtered']:.1%} (random {rm['random_recall@k']:.0%})"),
        flow_card(4, "Ranking", f"pCTCVR AUC {esmm_m['ctcvr']['auc']:.3f}, return AUC {esmm_m['return']['auc']:.3f}"),
        flow_card(5, "Bid shading", f"win-rate sigma {shj['sigma']:.2f}"),
        flow_card(6, "Decision", f"POAS {B['POAS']:.2f} vs {A['POAS']:.2f}"),
        flow_card(7, "Feed / CAPI", "margin tiers, COGS hidden")]) + "</div>", unsafe_allow_html=True)
    st.divider()

    # ---- stage 1 data
    st.markdown("#### Stage 1 - Synthetic e-commerce and RTB data")
    st.caption("Catalog with unit economics (Revenue Traps, Profit Gems, loss-leaders), user personas and 250k auction events with clicks, purchases, returns and a first-price bid log.")
    d = ps["data"]
    m = st.columns(6)
    m[0].metric("Users / SKUs", f"{d['users']:,} / {d['skus']:,}")
    m[1].metric("Events", f"{d['events']:,}")
    m[2].metric("CTR", f"{d['ctr']:.2%}")
    m[3].metric("CVR given click", f"{d['cvr_given_click']:.1%}")
    m[4].metric("Return rate", f"{d['return_rate']:.1%}")
    m[5].metric("Trap vs Gem net margin", f"{d['trap_mean_net_margin_pct']:.1%} / {d['gem_mean_net_margin_pct']:.1%}")
    raw_e, raw_s = OUT / "features" / "raw" / "events.parquet", OUT / "features" / "raw" / "skus.parquet"
    cat_full = load_catalog()
    if raw_e.exists() and raw_s.exists():
        ev_df, sk_df = pd.read_parquet(raw_e), pd.read_parquet(raw_s).set_index("sku_id")
        cols = st.columns(2)
        for col, arche, label in [(cols[0], "revenue_trap", "Example 1: purchase on a Revenue Trap"), (cols[1], "profit_gem", "Example 2: purchase on a Profit Gem")]:
            ids = sk_df.index[sk_df.archetype == arche]
            row = ev_df[(ev_df.purchase == 1) & ev_df.sku_id.isin(ids)].iloc[0]
            s_ = sk_df.loc[row.sku_id]
            with col:
                st.markdown(f"**{label}**")
                st.dataframe(kv_table({"sku_id": int(row.sku_id), "category": s_.category, "retail price": money(s_.retail_price), "COGS": money(s_.cogs),
                                       "shipping": money(s_.shipping_cost), "base return rate": f"{s_.base_return_rate:.1%}",
                                       "device / exchange": f"{['mobile', 'desktop', 'tablet'][int(row.device)]} / {['ex_alpha', 'ex_beta', 'ex_gamma'][int(row.exchange)]}",
                                       "floor CPM": f"{row.floor_cpm:.2f}", "clicked / purchased / returned": f"{int(row.click)} / {int(row.purchase)} / {int(row.returned)}",
                                       "realised net basket margin": money(row.basket_margin)}), hide_index=True, width="stretch")
    else:
        st.info("Raw events not found (output/features/raw is git-ignored); run the pipeline to regenerate the examples.")
    st.divider()

    # ---- stage 2 features
    st.markdown("#### Stage 2 - Feature engineering: net SKU margin and halo basket value")
    st.caption("Net SKU margin = price - COGS - shipping - price x pReturn.  Expected basket margin = net SKU margin + cross-sell halo profit.")
    cat_full["segment"] = cat_full.archetype
    m = st.columns(5)
    m[0].metric("Model features", len(fm["feature_cols"]))
    m[1].metric("Train / val / test rows", " / ".join(f"{fm['splits'][k]:,}" for k in ["train", "val", "test"]))
    m[2].metric("Revenue Traps flagged", int(cat_full.is_revenue_trap.sum()))
    m[3].metric("SKUs failing margin floor", f"{(cat_full.net_margin_pct < CFG['business']['min_net_margin_floor']).mean():.1%}")
    m[4].metric("Loss-leaders rescued by halo", int(((cat_full.net_sku_margin < 0) & (cat_full.expected_basket_margin > 0)).sum()))
    cols = st.columns(3)
    for col, arche, label in [(cols[0], "revenue_trap", "Example 1: Revenue Trap"), (cols[1], "profit_gem", "Example 2: Profit Gem"),
                              (cols[2], "loss_leader", "Example 3: Loss-leader")]:
        r = pick_sku(cat_full, arche)
        with col:
            st.markdown(f"**{label}** (SKU {int(r.sku_id)})")
            st.dataframe(pd.DataFrame({"step": ["Retail price", "- COGS", "- Shipping", "- Price x return rate", "= Net SKU margin", "+ Halo profit",
                                                "= Expected basket margin", "Net margin %", "custom_label_0 tier"],
                                       "value": [money(r.retail_price), money(-r.cogs), money(-r.shipping_cost), money(-r.retail_price * r.base_return_rate),
                                                 money(r.net_sku_margin), money(r.halo_profit), money(r.expected_basket_margin),
                                                 f"{r.net_margin_pct:.1%}", r.margin_tier]}), hide_index=True, width="stretch")
    st.divider()

    # ---- stage 3 retrieval
    st.markdown("#### Stage 3 - GPU Two-Tower retrieval with business filters")
    st.caption("User and SKU towers embed into one space; Top-50 by cosine similarity on CUDA, then hard filters (in stock, net margin >= floor).")
    m = st.columns(5)
    m[0].metric("Recall@50 (unfiltered)", f"{rm['recall@50_unfiltered']:.1%}")
    m[1].metric("Recall@50 (filtered)", f"{rm['recall@50_filtered']:.1%}")
    m[2].metric("Random baseline", f"{rm['random_recall@k']:.1%}")
    m[3].metric("SKUs passing filters", f"{rm['n_pass_filters']:,} / {rm['n_skus']:,}")
    m[4].metric("Train time", f"{ps['timings_seconds']['3_two_tower_retrieval']:.1f}s ({rm['backend']})")
    cols = st.columns(2)
    for col, (pk, tag, ptrace, _) in zip(cols, examples):
        rt = ptrace["trace"]["retrieval"]
        with col:
            st.markdown(f"**Example {tag}: {personas[pk]['label']}** - {rt['returned_after_filters']} kept, {rt['dropped_by_filters']} of the unfiltered top-{rt['k']} dropped by filters")
            st.dataframe(pd.DataFrame(rt["top"]).round(3), hide_index=True, width="stretch")
            if rt["dropped_examples"]:
                st.caption("Dropped examples: " + "; ".join(f"SKU {x['sku_id']} ({x['segment']}, {x['reason']}, margin {x['net_margin_pct']:.1%})" for x in rt["dropped_examples"]))
    st.divider()

    # ---- stage 4 ranking
    st.markdown("#### Stage 4 - Multi-task ESMM-PLE ranking (pCTR, pCVR, pReturn, basket margin)")
    st.caption("Trained on the entire impression space (pCTCVR = pCTR x pCVR) so there is no click-only selection bias. Standard DPA ranks by pCTCVR x price; Profit-Aware ranks by pCTCVR x margin.")
    st.dataframe(pd.DataFrame([{"Model": n, "pCTR AUC": v["ctr"]["auc"], "pCTCVR AUC": v["ctcvr"]["auc"], "pCTCVR LogLoss": v["ctcvr"]["logloss"],
                                "pCTCVR ECE": v["ctcvr"]["ece"], "pReturn AUC": v["return"]["auc"], "Margin MAE $": v["margin"]["mae"],
                                "corr(pCTCVR, truth)": v["vs_truth"]["corr_ctcvr"]} for n, v in mm.items()]).round(4), hide_index=True, width="stretch")
    cols = st.columns(2)
    for col, (pk, tag, ptrace, _) in zip(cols, examples):
        rk = ptrace["trace"]["ranking"]
        with col:
            st.markdown(f"**Example {tag}: {personas[pk]['label']}** - top-3 overlap between the two rankers: {rk['top3_overlap']}/3")
            show = ["sku_id", "segment", "price", "pCTR", "pCVR", "pReturn", "Net_Margin", "revenue_score", "expected_profit"]
            st.caption("Standard ROAS ranking (by pCTCVR x price)")
            st.dataframe(pd.DataFrame(rk["top_by_revenue"])[show].head(3).round(4), hide_index=True, width="stretch")
            st.caption("Profit-Aware ranking (by pCTCVR x net basket margin)")
            st.dataframe(pd.DataFrame(rk["top_by_profit"])[show].head(3).round(4), hide_index=True, width="stretch")
    st.divider()

    # ---- stage 5 shading
    st.markdown("#### Stage 5 - POAS max CPM and first-price bid shading")
    st.caption("Max CPM = Expected Profit x 1000 / Target POAS. The bid maximises (profit value - bid) x P(win) over [floor, Max CPM] using a censored log-normal win-rate model.")
    fi = shj.get("fit_info", {})
    m = st.columns(4)
    m[0].metric("Win-rate sigma (log)", f"{shj['sigma']:.2f}")
    m[1].metric("Fit auctions", f"{fi.get('n', 0):,}")
    m[2].metric("Censored share (won)", f"{fi.get('censored_frac', 0):.1%}")
    m[3].metric("Shading vs max-CPM bid", f"spend {B['ad_spend'] / C['ad_spend'] - 1:+.0%}, POAS {B['POAS']:.2f} vs {C['POAS']:.2f}")
    cols = st.columns(2)
    for col, (pk, tag, ptrace, _) in zip(cols, examples):
        bd = ptrace["trace"]["bidding"]
        with col:
            st.markdown(f"**Example {tag}: {personas[pk]['label']}** - lead SKU {bd['lead_sku']}")
            k = st.columns(4)
            k[0].metric("Expected profit", f"${bd['expected_profit']:.4f}/imp")
            k[1].metric("Max CPM", f"${bd['max_cpm']:,.1f}")
            k[2].metric("Shaded bid", f"${bd['shaded_bid']:,.1f}")
            k[3].metric("P(win)", f"{bd['win_probability']:.0%}")
            cv = pd.DataFrame(bd["curve"])
            fig = go.Figure()
            fig.add_scatter(x=cv.bid, y=cv.win_prob, name="P(win)", line=dict(color=C_STD), yaxis="y")
            fig.add_scatter(x=cv.bid, y=cv.surplus, name="expected surplus", line=dict(color=C_PROFIT), yaxis="y2")
            if bd["shaded_bid"] > 0:
                fig.add_vline(x=bd["shaded_bid"], line_dash="dash", line_color=C_PROFIT, annotation_text="shaded bid")
            fig.add_vline(x=bd["max_cpm"], line_dash="dot", line_color=C_WARN, annotation_text="max CPM", annotation_position="top left")
            fig.update_layout(height=300, template="plotly_white", margin=dict(t=30, b=10), xaxis_title="bid CPM", yaxis=dict(title="P(win)", range=[0, 1.02]),
                              yaxis2=dict(title="surplus", overlaying="y", side="right"), legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(fig, width="stretch", key=f"e2e_curve_{tag}")
    st.divider()

    # ---- stage 6 decision + replay
    st.markdown("#### Stage 6 - BID / NO_BID decision and counterfactual auction replay")
    st.caption("Per-request decisions for both policies, then the same logic replayed on 20,000 held-out auctions against ground-truth outcomes.")
    cols = st.columns(2)
    for col, (pk, tag, ptrace, sres) in zip(cols, examples):
        with col:
            st.markdown(f"**Example {tag}: {personas[pk]['label']}**")
            dec = pd.DataFrame({"": ["Decision", "Reason", "Bid CPM", "Max CPM", "Lead SKU", "Lead SKU net margin $", "Latency ms"],
                                "Standard ROAS DPA": [sres["bid_decision"], sres["reason"], f"{sres['Shaded_Bid_CPM']:,.1f}", f"{sres['max_profitable_cpm']:,.1f}",
                                                      sres["carousel"][0]["sku_id"], f"{sres['carousel'][0]['Net_Margin']:,.2f}", sres["inference_latency_ms"]],
                                "Profit-Aware DPA": [ptrace["bid_decision"], ptrace["reason"], f"{ptrace['Shaded_Bid_CPM']:,.1f}", f"{ptrace['max_profitable_cpm']:,.1f}",
                                                     ptrace["carousel"][0]["sku_id"], f"{ptrace['carousel'][0]['Net_Margin']:,.2f}", ptrace["inference_latency_ms"]]})
            st.dataframe(dec.astype(str), hide_index=True, width="stretch")
    rep = pd.DataFrame([{"Policy": n, "Ad spend $": v["ad_spend"], "Gross revenue $": v["gross_revenue"], "Return write-offs $": v["return_write_offs"],
                         "Net profit $": v["net_profit"], "POAS": v["POAS"], "ROAS": v["ROAS"], "Wins": v["wins"]}
                        for n, v in [("A. Standard", A), ("B. Profit-Aware", B), ("C. No shading", C)]])
    g1, g2 = st.columns([3, 2])
    g1.dataframe(rep.round(2), hide_index=True, width="stretch")
    fig = px.bar(rep, x="Policy", y="Net profit $", color="Policy", template="plotly_white", height=260,
                 color_discrete_sequence=[C_STD, C_PROFIT, "#d98a1f"])
    fig.update_layout(showlegend=False, margin=dict(t=10, b=10))
    g2.plotly_chart(fig, width="stretch", key="e2e_replay_bar")
    st.caption(f"Bootstrap 95% CI of net-profit difference B - A: ${lift['net_profit_delta_ci95'][0]:,.0f} to ${lift['net_profit_delta_ci95'][1]:,.0f}; "
               f"return write-offs {lift['return_writeoff_change_pct']:+.0f}%.")
    st.divider()

    # ---- stage 7 feed
    st.markdown("#### Stage 7 - Walled-garden feed enrichment (Meta CAPI / Google Enhanced Conversions)")
    st.caption("Only a margin tier and a normalised value multiplier leave the building; COGS, shipping and margin dollars stay internal.")
    feed = pd.DataFrame([{"sku_id": str(int(r.sku_id)), "price": r.retail_price, "cogs": r.cogs, "shipping_cost": r.shipping_cost,
                          "return_rate": r.base_return_rate, "halo_multiplier": r.halo_basket_multiplier}
                         for r in [pick_sku(cat_full, a_) for a_ in ["revenue_trap", "profit_gem", "loss_leader"]]])
    cols = st.columns(2)
    leak = False
    for col, platform, label in [(cols[0], "meta", "Example 1: Meta CAPI"), (cols[1], "google", "Example 2: Google Enhanced Conversions")]:
        res = be.enrich({"platform": platform, "skus": json.loads(feed.to_json(orient="records"))})
        leak = leak or any(str(v) in json.dumps(res) for v in feed.cogs.round(2).astype(str))
        with col:
            st.markdown(f"**{label}** - tiers: {res['tier_counts']}")
            od = pd.DataFrame(res["skus"])
            st.dataframe(od[["sku_id", "custom_label_0", "value_multiplier", "hashed_sku_id"]], hide_index=True, width="stretch")
            first = res["skus"][0]
            st.code(json.dumps(first.get("capi_custom_data") or first.get("enhanced_conversion"), indent=2), language="json")
    st.metric("Raw COGS values present in the sanitised responses", "none" if not leak else "LEAK")
    st.divider()

    # ---- stage 8 overall
    st.markdown("#### Overall metrics")
    cols = st.columns(3)
    with cols[0]:
        st.markdown("**Model quality (test)**")
        st.dataframe(pd.DataFrame({"Metric": ["pCTR AUC", "pCTCVR AUC", "pReturn AUC", "Margin MAE $"],
                                   "ESMM-PLE": [esmm_m["ctr"]["auc"], esmm_m["ctcvr"]["auc"], esmm_m["return"]["auc"], esmm_m["margin"]["mae"]],
                                   "XGBoost": [xgb_m["ctr"]["auc"], xgb_m["ctcvr"]["auc"], xgb_m["return"]["auc"], xgb_m["margin"]["mae"]]}).round(4),
                     hide_index=True, width="stretch")
    with cols[1]:
        st.markdown("**Business impact (B vs A)**")
        st.dataframe(pd.DataFrame({"Metric": ["Net profit $", "POAS", "ROAS", "Ad spend $", "Return write-offs $"],
                                   "Standard": [A["net_profit"], A["POAS"], A["ROAS"], A["ad_spend"], A["return_write_offs"]],
                                   "Profit-Aware": [B["net_profit"], B["POAS"], B["ROAS"], B["ad_spend"], B["return_write_offs"]]}).round(2),
                     hide_index=True, width="stretch")
    with cols[2]:
        st.markdown("**Serving latency (ms)**")
        st.dataframe(pd.DataFrame([{"strategy": k, "p50": v["p50_ms"], "p95": v["p95_ms"], "p99": v["p99_ms"], "SLA met": f"{v['sla_met_frac']:.0%}"}
                                   for k, v in lat.items() if isinstance(v, dict) and "p50_ms" in v]).round(2), hide_index=True, width="stretch")
    tm = pd.DataFrame({"stage": list(ps["timings_seconds"]), "seconds": list(ps["timings_seconds"].values())})
    fig = px.bar(tm, x="seconds", y="stage", orientation="h", template="plotly_white", height=330, color_discrete_sequence=[C_PROFIT])
    fig.update_layout(margin=dict(t=10, b=10), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch", key="e2e_timings")
    st.caption(f"Full pipeline: {ps['total_seconds']}s on {ps['gpu'].get('device', 'cpu')}.")

# ------------------------------------------------------------------------------------------ tab 1
def carousel_df(res: dict) -> pd.DataFrame:
    rows = [{"#": c["rank"], "SKU": c["sku_id"], "Category": c["category"], "Segment": c["segment"], "Price $": round(c["retail_price"], 2),
             "pCTR": round(c["pCTR"], 4), "pCVR": round(c["pCVR"], 4), "pReturn": round(c["pReturn"], 3),
             "Net margin $": round(c["Net_Margin"], 2), "Exp. profit $/imp": round(c["expected_profit"], 4),
             "Margin tier": c["margin_tier"]} for c in res["carousel"]]
    return pd.DataFrame(rows)


with tabs[1]:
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
with tabs[2]:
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
with tabs[3]:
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
with tabs[4]:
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
with tabs[5]:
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
