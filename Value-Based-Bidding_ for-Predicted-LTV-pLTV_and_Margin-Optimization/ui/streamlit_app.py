"""VBB pLTV & Margin Optimizer - 5-tab Streamlit dashboard."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.generator import CHANNELS, DEVICES, GEO_TIERS, LOYALTY, TIERS, VERTICALS
from src.evaluation import metrics as M
from src.evaluation.flows import build_flows
from src.utils.device import load_config, out_dir
from src.valuation.scoring_service import ScoringService
from src.valuation.vbb_engine import VBBEngine, VBBParams, translate_troas

BLUE, ORANGE, GREEN, GRAY, RED = "#2a6fdb", "#e08a1e", "#1f9d6b", "#8a8f98", "#d64545"
st.set_page_config(page_title="VBB pLTV & Margin Optimizer", page_icon="📈", layout="wide")
st.markdown("""<style>.block-container{padding-top:1.4rem}
div[data-testid="stMetric"]{background:#f6f8fb;border:1px solid #e3e8ef;border-radius:10px;padding:10px 14px}</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models…")
def get_service():
    return ScoringService(load_config())


@st.cache_data(show_spinner=False)
def load_holdout():
    return pd.read_parquet(out_dir(load_config(), "data") / "holdout_scored.parquet")


@st.cache_data(show_spinner=False)
def load_report():
    return json.loads((out_dir(load_config(), "metrics") / "evaluation_report.json").read_text())


cfg, svc, ho, rep = load_config(), get_service(), load_holdout(), load_report()
dev = svc.health()

st.title("Value-Based Bidding · pLTV & Margin Optimization")
st.caption(f"Compute: **{dev['device']}** ({dev['gpu'].get('name', 'CPU')}) · serving model: **{dev['serving_model']}** · "
           f"holdout n={len(ho):,} (time-ordered, synthetic data)")
tabs = st.tabs(["1 · Executive Overview", "2 · Live Scorer & Waterfall", "3 · Model Diagnostics",
                "4 · Batch & Signal Shaping", "5 · OCI Inspector", "6 · End-to-End Flow"])
layout = dict(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10), height=380)

# ------------------------------------------------------------------ TAB 1
with tabs[0]:
    c1, c2, c3 = st.columns([1, 1, 2])
    gross_troas = c1.number_input("Current gross tROAS", 0.5, 20.0, float(cfg["troas"]["gross_troas"]), 0.1)
    budget = c2.slider("Budget (share of market cost)", 0.05, 0.9, float(cfg["simulation"]["budget_fraction"]), 0.05)
    chans = c3.multiselect("Channels", CHANNELS, CHANNELS)
    sub = ho[ho.channel.isin(chans)].reset_index(drop=True) if chans else ho
    cmp = M.compare_bidding(sub, sub.v_bid.to_numpy(), {**cfg["simulation"], "budget_fraction": budget}, cfg["seed"])
    tr = translate_troas(gross_troas, sub.v_bid.sum(), sub.gross_value.sum())
    drift = M.calibration_drift(sub.v_raw, sub.realized_total_net_margin)
    k = st.columns(4)
    k[0].metric("Realized net contribution margin", f"${cmp['vbb']['net_margin']:,.0f}",
                f"{cmp['net_margin_uplift_pct']*100:+.1f}% vs gross bidding")
    k[1].metric("Wasted spend (cancelled / unprofitable)", f"${cmp['vbb']['wasted_share']*cmp['vbb']['spend']:,.0f}",
                f"{(cmp['vbb']['wasted_share']-cmp['gross']['wasted_share'])*100:+.1f} pp share", delta_color="inverse")
    k[2].metric("Calibration drift (ΣV̂ / ΣV)", f"{drift:.3f}", "1.000 = perfect", delta_color="off")
    k[3].metric("tROAS recalibration", f"{gross_troas:.2f} → {tr['net_troas']:.2f}", f"ratio ΣV/ΣG = {tr['value_to_gross_ratio']:.3f}", delta_color="off")
    a, b = st.columns(2)
    chs = list(cmp["by_channel"])
    fig = go.Figure()
    fig.add_bar(x=chs, y=[cmp["by_channel"][c]["gross"]["net_margin_roas"] for c in chs], name="Gross bidding", marker_color=GRAY)
    fig.add_bar(x=chs, y=[cmp["by_channel"][c]["vbb"]["net_margin_roas"] for c in chs], name="VBB", marker_color=GREEN)
    fig.update_layout(title="Net-margin ROAS by channel", barmode="group", **layout)
    a.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    for lab, key, col in (("Gross bidding", "gross", GRAY), ("VBB", "vbb", GREEN)):
        fig.add_bar(x=["Net margin", "Spend", "Wasted spend"], y=[cmp[key]["net_margin"], cmp[key]["spend"], cmp[key]["wasted_share"] * cmp[key]["spend"]],
                    name=lab, marker_color=col)
    fig.update_layout(title="Same budget, different signal ($)", barmode="group", **layout)
    b.plotly_chart(fig, width="stretch")
    st.info(f"Net-profit uplift (margin − spend) from VBB signal: **${cmp['net_profit_uplift']:,.0f}** "
            f"({(cmp['net_profit_uplift_pct'] or 0)*100:+.1f}%). Stylised fixed-budget replay on the holdout; see README for method.")

# ------------------------------------------------------------------ TAB 2
with tabs[1]:
    st.subheader("Score a single conversion")
    l, r = st.columns([1, 2])
    with l:
        vert = st.selectbox("Vertical", VERTICALS)
        tier = st.selectbox("Room / SKU tier", TIERS, 1)
        channel = st.selectbox("Channel", CHANNELS, 1)
        gv = st.number_input("Gross value ($)", 20.0, 20000.0, 640.0, 10.0)
        mrg = st.slider("Margin %", 12, 72, 42) / 100
        cvar = st.number_input("Variable fulfillment cost ($)", 0.0, 5000.0, round(0.02 * 640 + 16 * 3, 2), 5.0)
        lead = st.slider("Lead time (days)", 0, 330, 45)
        los = st.slider("Length of stay / units", 1, 14, 3)
        promo = st.slider("Promo discount %", 0, 45, 10) / 100
        refund = st.checkbox("Refundable", True)
        new = st.checkbox("New customer", True)
        loy = st.selectbox("Loyalty tier", LOYALTY)
    one = pd.DataFrame([{"conversion_id": "CNV-LIVE", "conversion_timestamp": pd.Timestamp.now().floor("s"), "vertical": vert,
                         "channel": channel, "device": "Mobile", "geo_tier": "Tier 1", "gclid": "Cj0KCQ-live-demo", "fbclid": "", "hashed_email": "",
                         "gross_value": gv, "room_or_sku_tier": tier, "tier_margin_rate": mrg, "promo_discount_pct": promo,
                         "variable_fulfillment_cost": cvar, "length_of_stay_or_units": los, "lead_time_days": lead,
                         "is_refundable": int(refund), "is_new_customer": int(new), "loyalty_tier": loy}])
    s = svc.score(one).iloc[0]
    cogs = s.gross_value - (s.gross_margin - cvar)
    clamp_adj = s.v_bid - s.v_raw
    with r:
        k = st.columns(4)
        k[0].metric("P(cancel)", f"{s.p_cancel:.1%}")
        k[1].metric("P(repeat | stay)", f"{s.p_repeat:.1%}")
        k[2].metric("pLTV uplift", f"${s.predicted_pltv_net:,.2f}")
        k[3].metric("VBB upload value", f"${s.v_bid:,.2f}", "clamped" if s.clamped else None, delta_color="off")
        wf = go.Figure(go.Waterfall(
            x=["Gross value", "COGS / fulfillment", "Cancellation haircut", "+90d pLTV uplift", "Clamp adj.", "VBB upload value"],
            measure=["absolute", "relative", "relative", "relative", "relative", "total"],
            y=[s.gross_value, -cogs, -s.cancel_haircut, s.predicted_pltv_net, clamp_adj, 0],
            connector={"line": {"color": GRAY}}, increasing={"marker": {"color": GREEN}},
            decreasing={"marker": {"color": RED}}, totals={"marker": {"color": BLUE}},
            text=[f"${v:,.0f}" for v in (s.gross_value, -cogs, -s.cancel_haircut, s.predicted_pltv_net, clamp_adj, s.v_bid)], textposition="outside"))
        wf.update_layout(title="Margin waterfall: gross → value sent to Google Ads", showlegend=False, **{**layout, "height": 440})
        r.plotly_chart(wf, width="stretch")
        st.caption(f"V_raw = ({s.gross_margin:,.2f} − {cvar:,.2f}) × (1 − {s.p_cancel:.3f}) + pLTV {s.predicted_pltv_net:,.2f} = **{s.v_raw:,.2f}** → "
                   f"clamped to [{svc.params.v_min}, {svc.engine.v_max:,.0f}]")

# ------------------------------------------------------------------ TAB 3
with tabs[2]:
    st.subheader("GPU training & holdout diagnostics")
    h, bn = rep["holdout"], rep["benchmark"]
    tbl = pd.DataFrame({m: {k: v for k, v in h[m].items() if v is not None} for m in h}).round(4)
    st.dataframe(tbl, width="stretch", height=420)
    k = st.columns(4)
    k[0].metric("Device", bn["device"])
    k[1].metric("PyTorch GPU vs CPU", f"{bn.get('torch_speedup', float('nan')):.1f}×")
    k[2].metric("XGBoost GPU vs CPU", f"{bn.get('xgb_speedup', float('nan')):.2f}×")
    k[3].metric("Peak VRAM (torch)", f"{h['pytorch']['peak_vram_mib']} MiB")
    nc = ho[ho.is_cancelled == 0]
    def reliab(df, ycol, base, title):
        fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=GRAY), name="perfect"))
        for mname, col in (("pytorch", BLUE), ("xgboost", ORANGE)):
            c = M.reliability_curve(df[ycol], df[f"{base}_{mname}"])
            fig.add_scatter(x=c.mean_pred, y=c.frac_pos, mode="lines+markers", name=mname, line=dict(color=col))
        fig.update_layout(title=title, xaxis_title="mean predicted", yaxis_title="observed", **layout)
        return fig
    a, b = st.columns(2)
    a.plotly_chart(reliab(ho, "is_cancelled", "p_cancel", "Reliability · P(cancel)"), width="stretch")
    b.plotly_chart(reliab(nc, "has_repeat_90d", "p_repeat", "Reliability · P(repeat | not cancelled)"), width="stretch")
    a, b = st.columns(2)
    rp = ho[ho.has_repeat_90d == 1]
    fig = go.Figure()
    for mname, col in (("pytorch", BLUE), ("xgboost", ORANGE)):
        res = np.sign(rp.realized_repeat_margin_90d - rp[f"e_margin_{mname}"]) * np.sqrt(M.tweedie_dev_np(rp.realized_repeat_margin_90d, rp[f"e_margin_{mname}"]))
        fig.add_histogram(x=np.clip(res, -6, 6), name=mname, opacity=0.6, marker_color=col, nbinsx=60, histnorm="probability density")
    fig.update_layout(title="Tweedie residuals (repeaters)", barmode="overlay", **layout)
    a.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    for i, (mname, col) in enumerate((("pytorch", BLUE), ("xgboost", ORANGE))):
        d = M.decile_lift(ho[f"v_bid_{mname}"], ho.realized_total_net_margin)
        fig.add_scatter(x=d.decile, y=d.mean_pred, mode="lines+markers", name=f"{mname} V̂_bid", line=dict(color=col))
        if i == 0:
            fig.add_scatter(x=d.decile, y=d.mean_actual, mode="lines+markers", name="V_actual", line=dict(color="#222", dash="dash"))
    fig.update_layout(title="Decile lift: V̂_bid vs V_actual", xaxis_title="predicted-value decile", yaxis_title="mean $ net margin", **layout)
    b.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ TAB 4
with tabs[3]:
    st.subheader("Batch scoring & signal-shaping lab")
    up = st.file_uploader("Upload CSV of conversions (same schema as output/data/conversions_sample.csv)", type="csv")
    c1, c2, c3, c4 = st.columns(4)
    n = c1.slider("Holdout sample size", 500, 20000, 5000, 500)
    vmin = c2.number_input("min_bid_value (floor)", 0.0, 100.0, float(cfg["vbb"]["min_bid_value"]), 0.5)
    vmax = c3.number_input("max_bid_value (cap)", 100.0, 20000.0, float(cfg["vbb"]["max_bid_value"]), 100.0)
    bucket = c4.checkbox("7-tier value bucketing", False)
    if up is not None:
        try:
            src = pd.read_csv(up, parse_dates=["conversion_timestamp"]).fillna({"gclid": "", "fbclid": "", "hashed_email": ""})
            scored = svc.score(src)
        except Exception as e:
            st.error(f"Could not score upload: {e}"); st.stop()
    else:
        scored = ho.sample(min(n, len(ho)), random_state=1)
    eng = VBBEngine(VBBParams(**{**svc.params.__dict__, "v_min": vmin, "v_max": vmax, "cap_mode": "fixed", "bucketing": bucket}))
    sh = eng.shape(scored.v_raw.to_numpy())
    k = st.columns(5)
    k[0].metric("Events", f"{len(scored):,}")
    k[1].metric("Floored", f"{int(sh['floored'].sum()):,}")
    k[2].metric("Capped (whales)", f"{int(sh['capped'].sum()):,}")
    k[3].metric("Σ V_bid", f"${sh['v_bid'].sum():,.0f}")
    k[4].metric("Σ V_bid / Σ G", f"{sh['v_bid'].sum()/scored.gross_value.sum():.3f}")
    fig = go.Figure()
    fig.add_histogram(x=np.clip(scored.v_raw, -100, 3000), name="Raw V", marker_color=GRAY, opacity=0.65, nbinsx=80)
    fig.add_histogram(x=sh["v_bid"], name="Shaped V_bid", marker_color=GREEN, opacity=0.65, nbinsx=80)
    fig.update_layout(barmode="overlay", title="Value distribution before vs after shaping", **layout)
    st.plotly_chart(fig, width="stretch")
    if bucket and "bucket" in sh:
        bc = pd.Series(sh["bucket"]).value_counts().sort_index()
        st.plotly_chart(go.Figure(go.Bar(x=[f"Tier {i}" for i in bc.index], y=bc.values, marker_color=BLUE)).update_layout(title="Bucket counts", **{**layout, "height": 280}), width="stretch")
    st.dataframe(scored[["conversion_id", "channel", "gross_value", "p_cancel", "p_repeat", "predicted_pltv_net", "v_raw"]].assign(v_bid=sh["v_bid"]).head(200).round(3), width="stretch", height=260)

# ------------------------------------------------------------------ TAB 5
with tabs[4]:
    st.subheader("Server-side OCI & adjustment inspector")
    pool = ho.head(300)
    pick = st.selectbox("Conversion", pool.conversion_id, format_func=lambda i: f"{i} · {pool.set_index('conversion_id').loc[i, 'channel']} · V_bid ${pool.set_index('conversion_id').loc[i, 'v_bid']:,.2f}")
    row = pool[pool.conversion_id == pick].iloc[0]
    o = svc.oci
    g_json = o.google_upload_request([o.google_click_conversion(gclid=row.gclid or "no-gclid-demo", order_id=row.conversion_id, conversion_time=row.conversion_timestamp,
                                                                value=row.v_bid, hashed_email=row.hashed_email)])
    m_json = o.meta_request([o.meta_event(event_id=row.conversion_id, event_time=row.conversion_timestamp, value=row.v_bid,
                                          predicted_ltv=row.predicted_pltv_net, hashed_email=row.hashed_email, fbclid=row.fbclid or None)])
    adj_type = st.radio("Post-booking event", ["RETRACTION (cancelled)", "RESTATEMENT (upgrade / ancillaries)"], horizontal=True)
    rv = st.number_input("Restated value ($)", 0.0, 20000.0, round(float(row.v_bid) * 1.35, 2)) if adj_type.startswith("RESTATE") else None
    a_json = o.google_adjustment_request([o.google_adjustment(order_id=row.conversion_id, adjustment_type=adj_type.split()[0],
                                                              adjustment_time=pd.Timestamp(row.conversion_timestamp) + pd.Timedelta(days=7),
                                                              gclid=row.gclid or None, conversion_time=row.conversion_timestamp, restatement_value=rv)])
    cols = st.columns(3)
    for col, title, payload, fn in ((cols[0], "Google · UploadClickConversions", g_json, "google_upload.json"),
                                    (cols[1], "Google · UploadConversionAdjustments", a_json, "google_adjustment.json"),
                                    (cols[2], "Meta · Conversions API", m_json, "meta_capi.json")):
        col.markdown(f"**{title}**")
        col.json(payload)
        col.download_button("Download JSON", json.dumps(payload, indent=2), fn, "application/json", key=fn)

# ------------------------------------------------------------------ TAB 6
@st.cache_resource(show_spinner="Tracing flows…")
def get_flows():
    return build_flows(svc, ho, rep)


def md_table(d: dict) -> str:
    def f(v):
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:,.4g}" if abs(v) < 1 else f"{v:,.2f}"
        return str(v)
    rows = "".join(f"<tr><td style='padding:1px 8px 1px 0;color:#555'>{k}</td><td style='padding:1px 0;text-align:right'><b>{f(v)}</b></td></tr>" for k, v in d.items())
    return f"<table style='width:100%;font-size:12.5px;border-collapse:collapse;line-height:1.25'>{rows}</table>"


with tabs[5]:
    FL = get_flows()
    ref = FL["holdout"]
    st.subheader("End-to-end flow: conversion → score → value → guardrails → OCI → post-conversion")
    st.caption("4 flows × 2 real holdout conversions each (picked by rule, not at random — illustrative; the holdout-wide numbers below are the evidence). "
               "Every stage shows its own metrics; each example and flow ends with overall metrics.")
    ids = [f["id"] for f in FL["flows"]]
    names = {f["id"]: f"{f['id']} · {f['title']}" for f in FL["flows"]}
    fid = st.radio("Flow", ids, format_func=lambda i: names[i], horizontal=True, key="flow_pick")
    flow = next(f for f in FL["flows"] if f["id"] == fid)
    st.info(flow["story"])
    steps = ["1 Ingest & features", "2 Model scoring", "3 VBB valuation", "4 Guardrails", "5 OCI payloads", "6 Post-conversion"]
    st.markdown("<div style='display:flex;gap:6px;margin:4px 0 14px'>" + "".join(
        f"<div style='flex:1;text-align:center;background:#eaf1fd;border:1px solid #c9dafa;border-radius:8px;padding:6px 2px;font-size:13px;color:#1b3f87'>{t}</div>"
        + ("<div style='align-self:center;color:#8a8f98'>→</div>" if i < 5 else "") for i, t in enumerate(steps)) + "</div>", unsafe_allow_html=True)
    cols = st.columns(len(flow["examples"]))
    for col, exm in zip(cols, flow["examples"]):
        with col:
            st.markdown(f"#### {exm['label']}")
            st.caption(exm["conversion_id"])
            for stg in exm["stages"]:
                with st.container(border=True):
                    st.markdown(f"**{stg['stage']}** — {stg['summary']}")
                    st.markdown(md_table(stg["metrics"]), unsafe_allow_html=True)
                    if stg.get("payload"):
                        with st.expander("payload JSON"):
                            st.json(stg["payload"])
            with st.container(border=True):
                st.markdown("**Overall · this example**")
                st.markdown(md_table(exm["overall"]), unsafe_allow_html=True)
    st.markdown(f"### Flow {fid} overall")
    k = st.columns(len(flow["overall"]))
    for c, (kk, vv) in zip(k, flow["overall"].items()):
        c.metric(kk, f"{vv:,.2f}" if isinstance(vv, float) else str(vv))
    st.markdown("### Overall · all 8 examples vs holdout-wide")
    rows = [(e["label"].split(" · ")[0], e["overall"]) for f in FL["flows"] for e in f["examples"]]
    fig = go.Figure()
    fig.add_bar(x=[r[0] for r in rows], y=[r[1]["gross signal $"] for r in rows], name="Gross signal", marker_color=GRAY)
    fig.add_bar(x=[r[0] for r in rows], y=[r[1]["V_bid $"] for r in rows], name="VBB value sent", marker_color=GREEN)
    fig.add_bar(x=[r[0] for r in rows], y=[r[1]["V_actual $"] for r in rows], name="Realised net margin", marker_color=BLUE)
    fig.update_layout(barmode="group", title="Signal sent to the platform vs what the order actually earned ($)", **layout)
    st.plotly_chart(fig, width="stretch")
    oe = FL["overall_examples"]
    k = st.columns(4)
    k[0].metric("Examples: MAE, VBB vs gross signal", f"${oe['MAE VBB $']:,.0f} vs ${oe['MAE gross signal $']:,.0f}", oe["error reduction vs gross"] + " lower error", delta_color="normal")
    k[1].metric("Examples: payload schema checks", oe["payload schema checks"])
    k[2].metric("Holdout: MAE VBB vs gross signal", f"${ref['mae_vbb']:,.0f} vs ${ref['mae_gross_signal']:,.0f}",
                f"{(1 - ref['mae_vbb']/ref['mae_gross_signal'])*100:.1f}% lower error", delta_color="normal")
    k[3].metric("Holdout: Spearman vs V_actual", f"{ref['spearman_vbb']:.3f} VBB", f"gross signal {ref['spearman_gross']:.3f}", delta_color="off")
    k = st.columns(4)
    k[0].metric("Holdout: net-margin uplift (sim)", f"{ref['net_margin_uplift_pct']*100:+.1f}%", f"profit {ref['net_profit_uplift_pct']*100:+.1f}%")
    k[1].metric("Holdout: wasted-spend share", f"{ref['wasted_share_vbb']*100:.1f}%", f"{(ref['wasted_share_vbb']-ref['wasted_share_gross'])*100:+.1f} pp vs gross", delta_color="inverse")
    k[2].metric("Holdout: net-margin ROAS", f"{ref['net_margin_roas_vbb']:.2f}", f"gross bidding {ref['net_margin_roas_gross']:.2f}", delta_color="off")
    k[3].metric("tROAS recalibration", f"{ref['gross_troas']:.2f} → {ref['net_troas']:.2f}")
