"""RTB & Programmatic Valuation Studio (Streamlit). Talks to the Flask API; falls back to the in-process engine."""
from __future__ import annotations
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import features as F  # noqa: E402
from src.inference.rtb_engine import PERSONAS  # noqa: E402
from src.utils.io_utils import load_config  # noqa: E402

CFG = load_config()
API = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
OUT = ROOT / "output"
BLUE, ORANGE, GREEN, GREY, RED = "#2a6fdb", "#d9822b", "#1a9850", "#8a8f98", "#c0392b"

st.set_page_config(page_title="RTB Valuation Studio", layout="wide", page_icon="📈")


# ------------------------------------------------------------------ transport (API first, engine fallback)
@st.cache_resource
def _engine():
    from src.inference.rtb_engine import RTBEngine
    e = RTBEngine.get(); e.warmup()
    return e


def call(method: str, path: str, payload: dict | None = None) -> tuple[dict[str, Any], str]:
    try:
        r = requests.request(method, API + path, json=payload, timeout=60)
        r.raise_for_status()
        return r.json(), "Flask API"
    except requests.RequestException:
        pass
    e = _engine()
    p = payload or {}
    kn = {"target_roas": p.get("target_roas"), "reserve_floor": p.get("reserve_floor_cpm"), "max_cpm_cap": p.get("max_cpm_cap"), "alpha": p.get("alpha")}
    if path == "/health":
        return e.health(), "direct engine"
    if path == "/api/v1/bid":
        r = e.score([p["bid_request"]], **kn)
        o = e.format_single(r); o["target_roas"] = r["target_roas"]
        return o, "direct engine"
    if path == "/api/v1/batch_bid":
        r = e.score(p["requests"], **kn); a = r["arrays"]; lat = r["latency_ms"]
        return {"n": r["n"], "latency_ms": lat, "throughput_imps_per_sec": r["n"] / (lat["total_ms"] / 1000)}, "direct engine"
    if path == "/api/v1/simulate_auction":
        return e.simulate_auction(p.get("n_impressions", 1000), p.get("target_roas"), p.get("reserve_floor_cpm"),
                                  p.get("max_cpm_cap"), p.get("alpha"), p.get("seed", 0)), "direct engine"
    raise RuntimeError(f"unsupported fallback path {path}")


# ------------------------------------------------------------------ sidebar
FIELDS = {c: PERSONAS["High-Intent Last-Minute Miami Booker"][c] for c in F.CAT_FEATURES + F.CONT_FEATURES}


def load_persona(name: str) -> None:
    for k, v in PERSONAS[name].items():
        st.session_state[f"f_{k}"] = (str(v) if k in ("hour_of_day", "is_weekend") else v)


for k, v in FIELDS.items():
    st.session_state.setdefault(f"f_{k}", str(v) if k in ("hour_of_day", "is_weekend") else v)

with st.sidebar:
    st.title("RTB Studio")
    health, transport = call("GET", "/health")
    badge = "🟢" if health.get("cuda_available") else "🟠"
    st.markdown(f"**{badge} GPU:** {health.get('device')}  \n**CUDA:** {health.get('cuda_available')} (v{health.get('cuda_version', '-')})  \n"
                f"**VRAM:** {health.get('vram_allocated_mb', 0):.0f} MB alloc / {health.get('vram_total_mb', 0):.0f} MB  \n"
                f"**Transport:** {transport}")
    st.divider()
    troas = st.slider("Target ROAS (x)", 2.0, 10.0, float(CFG["bidding"]["target_roas"]), 0.5)
    reserve = st.number_input("Reserve floor CPM ($)", 0.0, 50.0, float(CFG["bidding"]["reserve_floor_cpm"]), 0.25)
    cap = st.number_input("Max CPM cap ($)", 1.0, 500.0, float(CFG["bidding"]["max_cpm_cap"]), 5.0)
    alpha = st.slider("Shading aggressiveness α", 0.0, 1.0, float(CFG["bidding"]["alpha"]), 0.05, help="0 = truthful bid, 1 = full surplus-optimal shading")
    st.divider()
    st.caption("Pre-loaded personas")
    for name in PERSONAS:
        st.button(name, on_click=load_persona, args=(name,), use_container_width=True)

KN = {"target_roas": troas, "reserve_floor_cpm": reserve, "max_cpm_cap": cap, "alpha": alpha}
st.title("RTB & Programmatic Impression Valuation Studio")
st.caption("DCNv2 + ESMM valuation → censored log-normal first-price bid shading, GPU-served")
tabs = st.tabs(["1 · Live Bid Inspector", "2 · Auction Strategy Arena", "3 · Batch & Latency Profiler",
                "4 · Diagnostics Gallery", "5 · Architecture Playground"])

# ------------------------------------------------------------------ tab 1
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**User**")
        st.selectbox("Searched destination", F.DESTINATIONS, key="f_searched_destination")
        st.selectbox("Loyalty tier", F.LOYALTY, key="f_loyalty_tier")
        st.number_input("Days to check-in", 0, 365, key="f_days_to_checkin")
        st.number_input("Nights", 1, 14, key="f_nights_count")
        st.number_input("Site searches", 0, 30, key="f_site_search_count")
        st.number_input("Recency (hours)", 0.0, 720.0, key="f_user_recency_hours")
        st.number_input("Historical booking value ($)", 0.0, 50000.0, key="f_historical_booking_value")
    with c2:
        st.markdown("**Context**")
        st.selectbox("Exchange", F.EXCHANGES, key="f_exchange")
        st.selectbox("Publisher", F.PUBLISHERS, key="f_publisher_domain")
        st.selectbox("Ad slot", F.SLOTS, key="f_ad_slot_size")
        st.selectbox("Device OS", F.DEVICES, key="f_device_os")
        st.selectbox("Geo region", F.GEOS, key="f_geo_region")
        st.selectbox("Hour of day", F.HOURS, key="f_hour_of_day")
        st.selectbox("Weekend", F.WEEKEND, key="f_is_weekend")
    with c3:
        st.markdown("**Creative**")
        st.selectbox("Creative type", F.CREATIVES, key="f_creative_type")
        st.number_input("Discount %", 0, 60, key="f_discount_pct")
    req = {k: st.session_state[f"f_{k}"] for k in FIELDS}
    for k in ("hour_of_day", "is_weekend"):
        req[k] = int(req[k])
    out, _ = call("POST", "/api/v1/bid", {"bid_request": req, **KN})
    lat = out["latency_breakdown_ms"]
    k = st.columns(6)
    k[0].metric("pCTR", f"{out['pctr']*100:.2f}%"); k[1].metric("pCVR", f"{out['pcvr']*100:.2f}%")
    k[2].metric("True value CPM", f"${out['unshaded_cpm']:.2f}"); k[3].metric("Shaded bid CPM", f"${out['shaded_bid_cpm']:.2f}", f"-{out['shading_ratio_pct']:.1f}%")
    k[4].metric("Win prob", f"{out['predicted_win_prob']*100:.1f}%"); k[5].metric("E2E latency", f"{lat['total_ms']:.2f} ms")
    if out.get("no_bid"):
        st.warning("No-bid: expected value is below the reserve floor.")
    d, v, b = out["clearing_distribution"], out["unshaded_cpm"], out["shaded_bid_cpm"]
    q = out["clearing_price_quantiles"]
    grid = np.linspace(0.05, max(v * 1.3, q["p90"] * 1.15, 1.0), 400)
    cdf = norm.cdf((np.log(grid) - d["mu"]) / d["sigma"])
    surplus = np.clip(v - grid, 0, None) * cdf
    fig = go.Figure()
    fig.add_scatter(x=grid, y=cdf, name="Clearing CDF F(b)", line=dict(color=BLUE), yaxis="y2")
    fig.add_scatter(x=grid, y=surplus, name="Surplus (v−b)·F(b)", line=dict(color=GREEN), fill="tozeroy", fillcolor="rgba(26,152,80,0.12)")
    fig.add_vline(x=v, line=dict(color=ORANGE, dash="dash"), annotation_text=f"value v ${v:.1f}")
    fig.add_vline(x=b, line=dict(color=GREEN), annotation_text=f"bid b ${b:.1f}", annotation_position="bottom")
    fig.update_layout(height=420, margin=dict(t=30), xaxis_title="bid (CPM $)", yaxis_title="expected surplus ($ CPM)",
                      yaxis2=dict(title="P(win)", overlaying="y", side="right", range=[0, 1], showgrid=False),
                      legend=dict(orientation="h", y=1.12), template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Clearing price quantiles — p10 ${q['p10']:.2f} · p50 ${q['p50']:.2f} · p90 ${q['p90']:.2f} · "
               f"stages: feature {lat['feature_ms']:.2f} / valuation {lat['valuation_ms']:.2f} / shading {lat['shading_ms']:.2f} ms")

# ------------------------------------------------------------------ tab 2
@st.cache_data(show_spinner="Replaying first-price auctions…", ttl=600)
def run_sim(n: int, nonce: int, kn: tuple) -> dict:
    return call("POST", "/api/v1/simulate_auction", {"n_impressions": n, "seed": nonce, **dict(kn)})[0]


with tabs[1]:
    c = st.columns([3, 1])
    n_imp = c[0].slider("Impressions to replay", 1000, 10000, 2000, 500)
    if c[1].button("Run replay", key="sim_btn"):
        st.session_state["sim_nonce"] = st.session_state.get("sim_nonce", 0) + 1
    sim = run_sim(n_imp, st.session_state.get("sim_nonce", 0), tuple(KN.items()))
    names = {"A_static_segment": "A · Static audience", "B_unshaded_dcnv2": "B · Unshaded DCNv2", "C_dcnv2_bid_shading": "C · DCNv2 + shading"}
    df = pd.DataFrame(sim["strategies"]).T.rename(index=names)
    cols = [GREY, ORANGE, BLUE]
    g = st.columns(4)
    for col, (m, t) in zip(g, [("total_spend", "Total spend ($)"), ("win_rate", "Win rate"), ("realized_roas", "Realized ROAS (x)"), ("net_surplus", "Net surplus ($)")]):
        f = go.Figure(go.Bar(x=df.index, y=df[m], marker_color=cols, text=df[m].round(2), textposition="outside"))
        f.update_layout(title=t, height=330, margin=dict(t=50, b=10), template="plotly_white", xaxis=dict(tickangle=-20))
        col.plotly_chart(f, use_container_width=True)
    st.dataframe(df.style.format("{:.3f}"), use_container_width=True)
    st.caption(f"{sim['n_impressions']} held-out test impressions replayed against the simulated true clearing prices (first-price: winner pays its bid).")

# ------------------------------------------------------------------ tab 3
@st.cache_data(show_spinner="Stress-testing /batch_bid…", ttl=600)
def run_profile(sizes: tuple, reps: int, nonce: int, kn: tuple) -> pd.DataFrame:
    rng = np.random.default_rng(nonce)
    rows = []
    for n in sizes:
        reqs = [{**PERSONAS[list(PERSONAS)[i % 4]], "days_to_checkin": int(rng.integers(0, 120)), "hour_of_day": int(rng.integers(0, 24))} for i in range(n)]
        call("POST", "/api/v1/batch_bid", {"requests": reqs, **dict(kn)})  # warm
        for _ in range(reps):
            t0 = time.perf_counter()
            r, _ = call("POST", "/api/v1/batch_bid", {"requests": reqs, **dict(kn)})
            rows.append({"batch": n, "gpu_total_ms": r["latency_ms"]["total_ms"], "wall_ms": (time.perf_counter() - t0) * 1000,
                         "throughput": r["throughput_imps_per_sec"], **{k: r["latency_ms"][k] for k in ("feature_ms", "valuation_ms", "shading_ms")}})
    return pd.DataFrame(rows)


with tabs[2]:
    c = st.columns([3, 1, 1])
    sizes = c[0].multiselect("Batch sizes", [100, 250, 500, 1000, 1500, 2500], [100, 500, 1000, 2500])
    reps = c[1].number_input("Repeats", 5, 50, 15)
    if c[2].button("Run stress test", key="prof_btn"):
        st.session_state["prof_nonce"] = st.session_state.get("prof_nonce", 0) + 1
    if sizes:
        prof = run_profile(tuple(sorted(sizes)), int(reps), st.session_state.get("prof_nonce", 0), tuple(KN.items()))
        agg = prof.groupby("batch").agg(p50=("gpu_total_ms", lambda s: np.percentile(s, 50)), p95=("gpu_total_ms", lambda s: np.percentile(s, 95)),
                                        p99=("gpu_total_ms", lambda s: np.percentile(s, 99)), throughput=("throughput", "mean"),
                                        feature=("feature_ms", "mean"), valuation=("valuation_ms", "mean"), shading=("shading_ms", "mean")).reset_index()
        a, b = st.columns(2)
        f = go.Figure()
        for m, col in (("p50", BLUE), ("p95", ORANGE), ("p99", RED)):
            f.add_scatter(x=agg.batch, y=agg[m], name=m, mode="lines+markers", line=dict(color=col))
        f.add_hline(y=CFG["sla"]["e2e_ms"], line=dict(color=RED, dash="dash"), annotation_text="10 ms SLA")
        f.update_layout(title="Server-side latency percentiles vs batch size", xaxis_title="batch size", yaxis_title="ms", height=380, template="plotly_white")
        a.plotly_chart(f, use_container_width=True)
        t = go.Figure(go.Bar(x=agg.batch.astype(str), y=agg.throughput, marker_color=BLUE, text=(agg.throughput / 1000).round(1).astype(str) + "k", textposition="outside"))
        t.update_layout(title="GPU throughput (impressions/sec)", xaxis_title="batch size", height=380, template="plotly_white")
        b.plotly_chart(t, use_container_width=True)
        st.dataframe(agg.round(3), use_container_width=True)
    st.caption("Latency = server-side feature + valuation + shading + copy (excludes HTTP/JSON). Large batches are dominated by CPU feature encoding.")

# ------------------------------------------------------------------ tab 4
with tabs[3]:
    cat = st.radio("Gallery", ["Feature visualizations", "Evaluation plots", "Metric tables"], horizontal=True)
    if cat == "Metric tables":
        for p in sorted((OUT / "metrics").glob("*.json")):
            with st.expander(p.name):
                import json
                st.json(json.loads(p.read_text()))
        for p in sorted((OUT / "metrics").glob("*.csv")):
            st.markdown(f"**{p.name}**"); st.dataframe(pd.read_csv(p), use_container_width=True)
    else:
        d = OUT / ("feature_visualizations" if cat.startswith("Feature") else "plots")
        imgs = sorted(d.glob("*.png"))
        if not imgs:
            st.info(f"No images in {d}. Run the pipeline first.")
        for p in imgs:
            st.markdown(f"**{p.name}**"); st.image(str(p), use_container_width=True)

# ------------------------------------------------------------------ tab 5
with tabs[4]:
    st.subheader("Pipeline")
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
      Req [label="OpenRTB\\nbid request"]; Feat [label="Feature\\nencoding"]; DCN [label="DCNv2 cross + deep"]; ESMM [label="ESMM heads\\npCTR · pCVR · V"];
      Val [label="v = pCTR·pCVR·V̂ / tROAS"]; Shade [label="Log-normal F(b|x)\\n(censored NLL)"]; Opt [label="b* = argmax (v−b)F(b)\\n(GPU grid + Newton)"]; Guard [label="Guardrails\\nfloor · cap · α · pacing"]; Bid [label="Bid response"];
      Req -> Feat -> DCN -> ESMM -> Val -> Opt; Feat -> Shade -> Opt; Opt -> Guard -> Bid; }""")
    st.subheader("Bid-shading what-if")
    a, b = st.columns(2)
    v_ = a.slider("Impression value v (CPM $)", 1.0, 100.0, 20.0)
    med = a.slider("Median clearing price (CPM $)", 1.0, 100.0, 12.0)
    sg = b.slider("Clearing price volatility σ", 0.05, 1.0, 0.35, 0.05)
    al = b.slider("Shading α", 0.0, 1.0, 1.0, 0.05, key="pg_alpha")
    grid = np.linspace(0.1, v_, 500)
    Fg = norm.cdf((np.log(grid) - np.log(med)) / sg)
    S = (v_ - grid) * Fg
    bstar = grid[S.argmax()]
    bid = al * bstar + (1 - al) * v_
    fig = go.Figure()
    fig.add_scatter(x=grid, y=S, name="surplus", line=dict(color=GREEN))
    fig.add_scatter(x=grid, y=Fg, name="P(win)", yaxis="y2", line=dict(color=BLUE))
    fig.add_vline(x=bstar, line=dict(color=GREEN, dash="dot"), annotation_text=f"b* {bstar:.2f}")
    fig.add_vline(x=bid, line=dict(color=ORANGE), annotation_text=f"bid {bid:.2f}", annotation_position="bottom")
    fig.update_layout(height=380, template="plotly_white", xaxis_title="bid (CPM $)", yaxis_title="surplus",
                      yaxis2=dict(overlaying="y", side="right", range=[0, 1], title="P(win)", showgrid=False))
    st.plotly_chart(fig, use_container_width=True)
    wp = float(norm.cdf((np.log(bid) - np.log(med)) / sg))
    st.write(f"Shading saves **{(1 - bid / v_) * 100:.1f}%** vs truthful bidding; win probability **{wp*100:.1f}%**; expected surplus **${(v_ - bid) * wp:.2f}** CPM.")
    img = OUT / "plots" / "03_dcnv2_cross_layer_importance.png"
    if img.exists():
        st.subheader("Learned DCNv2 cross-layer interactions"); st.image(str(img), width=700)
