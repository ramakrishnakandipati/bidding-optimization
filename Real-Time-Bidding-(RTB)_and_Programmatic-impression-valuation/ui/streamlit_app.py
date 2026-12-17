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



# ------------------------------------------------------------------ shared metric loaders / flow diagram
import json  # noqa: E402


def M(name: str) -> dict:
    p = OUT / "metrics" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_logs() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "rtb_logs.parquet")


def flow_dot() -> str:
    """Graphviz DOT for the pipeline with the measured metric of every stage printed inside its node."""
    vm, sm, cf, lb = M("valuation_metrics"), M("shading_metrics"), M("auction_counterfactual_comparison"), M("gpu_latency_benchmarks")
    df = load_logs()
    cen = 1 - df.won.mean()
    s = cf.get("strategies", {})
    b1 = lb.get("batches", {}).get("1", {})
    node = lambda n, t: f'{n} [label="{t}"];'  # noqa: E731
    return "digraph G { rankdir=TB; nodesep=0.4; ranksep=0.35; node [shape=box, style=\"rounded,filled\", fillcolor=\"#eef3fb\", fontname=\"Helvetica\", fontsize=13, margin=\"0.2,0.1\"];\n" + "\n".join([
        node("Data", f"0 · Auction logs\\n{len(df):,} rows · win {df.won.mean():.0%}\\ncensored {cen:.0%} · conv {int(df.converted.sum())}"),
        node("Feat", "1 · Feature encoding\\n10 categorical + 6 continuous\\nunknown → OOV"),
        node("Val", f"2 · DCNv2 + ESMM\\nAUC pCTR {vm.get('pctr', {}).get('auc', 0):.3f} · pCTCVR {vm.get('pctcvr', {}).get('auc', 0):.3f}\\nECE {vm.get('pctr', {}).get('ece', 0):.3f} · value MAE {vm.get('value_log_mae_on_converted', 0):.2f}"),
        node("Shader", f"3 · Clearing price F(b|x)\\nNLL {sm.get('censored_nll_model', 0):.2f} (baseline {sm.get('censored_nll_context_free_baseline', 0):.2f})\\nwin-prob ECE {sm.get('win_prob_ece_at_hist_bid', 0):.3f}"),
        node("Opt", f"4 · GPU surplus solver\\n1k bids p50 {lb.get('surplus_optimizer_1000_bids_ms', {}).get('p50', 0):.2f} ms"),
        node("Guard", "5 · Guardrails\\nfloor · cap · alpha · pacing"),
        node("Auc", f"6 · First-price auction\\nsurplus C ${s.get('C_dcnv2_bid_shading', {}).get('net_surplus', 0):.1f} vs B ${s.get('B_unshaded_dcnv2', {}).get('net_surplus', 0):.1f}\\nspend C ${s.get('C_dcnv2_bid_shading', {}).get('total_spend', 0):.1f} vs B ${s.get('B_unshaded_dcnv2', {}).get('total_spend', 0):.1f}"),
        node("Tot", f"Overall · E2E p50 {b1.get('p50_ms', 0):.2f} ms\\np99 {b1.get('p99_ms', 0):.2f} ms (SLA 10 ms)"),
        "Data -> Feat -> Val -> Opt -> Guard -> Auc -> Tot; Feat -> Shader -> Opt;"]) + "}"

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
                "4 · Diagnostics Gallery", "5 · Architecture Playground", "6 · End-to-End Flow"])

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
    st.subheader("Pipeline (with measured metrics per stage)")
    st.graphviz_chart(flow_dot())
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

# ------------------------------------------------------------------ tab 6 : end-to-end flow
UNCON = {"target_roas": troas, "reserve_floor_cpm": 0.0, "max_cpm_cap": 1000.0, "alpha": alpha}


@st.cache_data(show_spinner=False, ttl=600)
def persona_bid(name: str, kn: tuple) -> dict:
    return call("POST", "/api/v1/bid", {"bid_request": PERSONAS[name], **dict(kn)})[0]


def curve_fig(o: dict, title: str, show_surplus: bool) -> go.Figure:
    d, v, bid, q = o["clearing_distribution"], o["unshaded_cpm"], o["shaded_bid_cpm"], o["clearing_price_quantiles"]
    g = np.linspace(0.05, max(v * 1.2, q["p90"] * 1.2, 1.0), 300)
    cdf = norm.cdf((np.log(g) - d["mu"]) / d["sigma"])
    f = go.Figure()
    if show_surplus:
        f.add_scatter(x=g, y=np.clip(v - g, 0, None) * cdf, name="surplus (v−b)F(b)", line=dict(color=GREEN), fill="tozeroy", fillcolor="rgba(26,152,80,0.12)")
        f.add_vline(x=v, line=dict(color=ORANGE, dash="dash"), annotation_text=f"v ${v:.1f}")
        f.add_vline(x=bid, line=dict(color=GREEN), annotation_text=f"b* ${bid:.1f}", annotation_position="bottom")
    else:
        f.add_scatter(x=g, y=cdf, name="F(b)", line=dict(color=BLUE))
        for k, c in (("p10", GREY), ("p50", BLUE), ("p90", GREY)):
            f.add_vline(x=q[k], line=dict(color=c, dash="dot"), annotation_text=f"{k} ${q[k]:.1f}")
    f.update_layout(title=title, height=300, margin=dict(t=45, b=10, l=10, r=10), template="plotly_white", showlegend=False, xaxis_title="bid / price (CPM $)")
    return f


def stage(title: str, blurb: str) -> None:
    st.markdown(f"### {title}")
    st.caption(blurb)


def metric_row(items: list[tuple[str, str]]) -> None:
    for col, (k_, v_) in zip(st.columns(len(items)), items):
        col.metric(k_, v_)


@st.cache_data(show_spinner="Selecting replay examples…", ttl=600)
def replay_examples(kn: tuple) -> pd.DataFrame:
    from src.models.baselines import StaticSegmentBidder
    df = load_logs()
    static = StaticSegmentBidder().fit(df[df.split == "train"])
    t = df[df.split == "test"].head(400).reset_index(drop=True)
    r, _ = call("POST", "/api/v1/batch_bid", {"requests": t[F.CAT_FEATURES + F.CONT_FEATURES].to_dict("records"), **dict(kn)})
    kd = dict(kn)
    unsh = np.array(r["bids"]["unshaded_cpm"])
    # strategy B = truth-telling, subject to the same floor/cap as the engine's replay
    t["bid_B"] = np.where(unsh >= kd["reserve_floor_cpm"], np.clip(unsh, 0, kd["max_cpm_cap"]), 0.0)
    t["bid_C"] = np.array(r["bids"]["shaded_bid_cpm"])
    t["bid_A"] = static.bid(t)
    t["true_v"] = t.gt_value_cpm * 4.0 / dict(kn)["target_roas"]
    return t


with tabs[5]:
    vm, sm, cf, lb = M("valuation_metrics"), M("shading_metrics"), M("auction_counterfactual_comparison"), M("gpu_latency_benchmarks")
    df_all = load_logs()
    st.header("End-to-end flow: from auction log to won impression")
    st.caption("Each stage shows ≥2 worked examples and the measured metrics of that stage. Sidebar ROAS / α apply to the examples; "
               "stages 2–4 use unconstrained bids (no floor/cap) so the model behaviour is visible, stage 5 applies the guardrails.")
    st.graphviz_chart(flow_dot())

    # ---- stage 0
    stage("Stage 0 · Auction logs with right-censoring", "Won auctions reveal the clearing price; lost ones only reveal our bid (a lower bound); 30% of losses also leak a min-bid-to-win.")
    te = df_all[df_all.split == "test"]
    ex0 = pd.concat([te[te.won == 1].head(1).assign(case="Won: price observed"),
                     te[(te.won == 0) & te.min_bid_to_win.notna()].head(1).assign(case="Lost + min-bid-to-win signal"),
                     te[(te.won == 0) & te.min_bid_to_win.isna()].head(1).assign(case="Lost: right-censored at our bid")])
    st.dataframe(ex0[["case", "searched_destination", "exchange", "ad_slot_size", "hist_bid", "won", "clearing_price", "floor_or_bid", "min_bid_to_win"]].reset_index(drop=True), use_container_width=True)
    metric_row([("Rows", f"{len(df_all):,}"), ("Win rate", f"{df_all.won.mean():.1%}"), ("Right-censored", f"{1 - df_all.won.mean():.1%}"),
                ("Lost w/ signal", f"{(df_all.min_bid_to_win.notna()).sum() / (df_all.won == 0).sum():.0%}"), ("Conversions", f"{int(df_all.converted.sum())}")])

    # ---- stage 1
    stage("Stage 1 · Feature encoding", "Categoricals → vocabulary index (0 = unseen/OOV); continuous → log1p (where skewed) and standardised with train statistics.")
    meta = json.loads((OUT / "models" / "feature_metadata.json").read_text())
    ex_names = ["High-Intent Last-Minute Miami Booker", "Low-Margin Off-Peak Prospect"]
    cols = st.columns(2)
    for col, nm in zip(cols, ex_names):
        cat, cont = F.encode_records([PERSONAS[nm]], meta)
        rows = [{"feature": c, "raw": PERSONAS[nm][c], "encoded": int(cat[0, i])} for i, c in enumerate(meta["cat_features"])]
        rows += [{"feature": c, "raw": PERSONAS[nm][c], "encoded": round(float(cont[0, i]), 3)} for i, c in enumerate(meta["cont_features"])]
        col.markdown(f"**{nm}**"); col.dataframe(pd.DataFrame(rows).astype(str), height=330, use_container_width=True)
    metric_row([("Categorical features", str(len(meta["cat_features"]))), ("Continuous features", str(len(meta["cont_features"]))),
                ("Total embedding rows", str(sum(v["cardinality"] for v in meta["cat"].values()))), ("Value calibration κ", f"{meta['value_calibration']:.4f}")])

    # ---- stage 2..4
    ex = {n: persona_bid(n, tuple(UNCON.items())) for n in ex_names}
    stage("Stage 2 · Valuation (DCNv2 + ESMM)", "v = 1000·pCTR·pCVR·V̂·κ / tROAS — the most we can pay for the impression and still hit the target ROAS.")
    st.dataframe(pd.DataFrame({n: {"pCTR": f"{o['pctr']:.2%}", "pCVR": f"{o['pcvr']:.2%}", "pCTCVR": f"{o['pctcvr']:.3%}",
                                   "Predicted booking value $": f"{o['predicted_booking_value']:.0f}", "Value v (CPM $)": f"{o['unshaded_cpm']:.2f}"} for n, o in ex.items()}), use_container_width=True)
    metric_row([("pCTR AUC", f"{vm['pctr']['auc']:.3f}"), ("pCTCVR AUC", f"{vm['pctcvr']['auc']:.3f}"), ("pCTR ECE", f"{vm['pctr']['ece']:.4f}"),
                ("pCTCVR ECE", f"{vm['pctcvr']['ece']:.4f}"), ("Value log-MAE", f"{vm['value_log_mae_on_converted']:.3f}"),
                ("pCVR corr vs truth", f"{vm['esmm_vs_ground_truth']['pcvr_corr_entire_space']:.2f}")])

    stage("Stage 3 · Clearing-price distribution F(b | x)", "Censored log-normal: a context-specific market price distribution, learned from won prices and lost-auction lower bounds.")
    c = st.columns(2)
    for col, (n, o) in zip(c, ex.items()):
        col.plotly_chart(curve_fig(o, f"{n}: μ={o['clearing_distribution']['mu']:.2f}, σ={o['clearing_distribution']['sigma']:.2f}", False), use_container_width=True)
    metric_row([("Censored NLL", f"{sm['censored_nll_model']:.3f}"), ("Context-free baseline", f"{sm['censored_nll_context_free_baseline']:.3f}"),
                ("NLL gain", f"{sm['nll_improvement']:.3f}"), ("Win-prob ECE", f"{sm['win_prob_ece_at_hist_bid']:.4f}"),
                ("Win-prob AUC", f"{sm['win_prob_auc']:.3f}"), ("p10–p90 coverage", f"{sm['p10_p90_coverage_of_true_price']:.0%}")])

    stage("Stage 4 · Surplus-optimal shading", "b* = argmax (v−b)·F(b|x): trade a lower price against a lower win probability.")
    c = st.columns(2)
    for col, (n, o) in zip(c, ex.items()):
        col.plotly_chart(curve_fig(o, f"{n}: shade {o['shading_ratio_pct']:.0f}% · P(win) {o['predicted_win_prob']:.0%}", True), use_container_width=True)
    so = lb["surplus_optimizer_1000_bids_ms"]
    metric_row([("Solver p50 (1,000 bids)", f"{so['p50']:.2f} ms"), ("Solver p99 (1,000 bids)", f"{so['p99']:.2f} ms"), ("Target", f"< {so['target_ms']:.0f} ms"),
                ("Mean shading (examples)", f"{np.mean([o['shading_ratio_pct'] for o in ex.values()]):.0f}%")])

    # ---- stage 5
    stage("Stage 5 · Business guardrails", f"Reserve floor ${reserve:.2f} CPM, max cap ${cap:.0f} CPM, pacing 1.0. Three cases: cap binds, no-bid below floor, pass-through.")
    g_names = ["High-Intent Last-Minute Miami Booker", "Casual Travel Blog Window Shopper", "Low-Margin Off-Peak Prospect"]
    rows = []
    for n in g_names:
        raw, con = persona_bid(n, tuple(UNCON.items())), persona_bid(n, tuple(KN.items()))
        outcome = "No-bid (v below floor)" if con["no_bid"] else ("Cap binds" if con["shaded_bid_cpm"] >= cap - 1e-3 and raw["shaded_bid_cpm"] > cap else "Pass-through")
        rows.append({"persona": n, "value v": f"${raw['unshaded_cpm']:.2f}", "unconstrained b*": f"${raw['shaded_bid_cpm']:.2f}",
                     "final bid": f"${con['shaded_bid_cpm']:.2f}", "win prob": f"{con['predicted_win_prob']:.0%}", "outcome": outcome})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    lat = lb["batches"]["1"]["mean_stage_ms"]
    st.caption("Single-bid latency, mean over 1,000 benchmark requests (CUDA-graph path, server-side):")
    metric_row([("feature", f"{lat['feature_ms']:.2f} ms"), ("valuation", f"{lat['valuation_ms']:.2f} ms"), ("shading", f"{lat['shading_ms']:.2f} ms"), ("p99 total", f"{lb['batches']['1']['p99_ms']:.2f} ms")])

    # ---- stage 6
    stage("Stage 6 · First-price auction outcome (replay on held-out impressions)",
          "A bid wins iff bid ≥ true clearing price z, and the winner pays its own bid. Surplus = true value − payment.")
    t = replay_examples(tuple(KN.items()))
    both = t[(t.bid_C >= t.gt_clearing_price) & (t.bid_B >= t.gt_clearing_price) & (t.bid_B - t.bid_C > 0.5) & (t.true_v > t.bid_C)]
    lose = t[(t.bid_C < t.gt_clearing_price) & (t.bid_B >= t.gt_clearing_price) & (t.bid_B > 0)]
    picks = [("Example 1 — shading wins cheaper", both.sort_values("bid_B", ascending=False).head(1)),
             ("Example 2 — shading loses the auction (the price of shading)", lose.head(1))]
    c = st.columns(2)
    for col, (ttl, r) in zip(c, picks):
        col.markdown(f"**{ttl}**")
        if r.empty:
            col.info("No matching impression in the sample for the current sidebar settings."); continue
        r = r.iloc[0]
        tab = []
        for k_, nm in (("A", "A Static"), ("B", "B Unshaded"), ("C", "C Shaded")):
            bid_ = float(r[f"bid_{k_}"]); w = bid_ >= r.gt_clearing_price and bid_ > 0
            tab.append({"strategy": nm, "bid": f"${bid_:.2f}", "clearing z": f"${r.gt_clearing_price:.2f}", "result": "WIN" if w else "loss",
                        "surplus (CPM $)": f"{(r.true_v - bid_) if w else 0:.2f}"})
        col.caption(f"{r.searched_destination} · {r.exchange} · {r.ad_slot_size} · true value ${r.true_v:.2f}")
        col.dataframe(pd.DataFrame(tab), use_container_width=True)

    # ---- overall
    st.markdown("## Overall metrics")
    sc = cf["strategies"]; B_, C_, A_ = sc["B_unshaded_dcnv2"], sc["C_dcnv2_bid_shading"], sc["A_static_segment"]
    metric_row([("Spend saved (C vs B)", f"{(1 - C_['total_spend'] / B_['total_spend']):.0%}"), ("Surplus uplift (C vs B)", f"{(C_['net_surplus'] / B_['net_surplus'] - 1):+.0%}"),
                ("Surplus uplift (C vs A)", f"{(C_['net_surplus'] / A_['net_surplus'] - 1):+.0%}"), ("Realized ROAS (C)", f"{C_['realized_roas']:.1f}x"),
                ("Single-bid p50 / p99", f"{lb['batches']['1']['p50_ms']:.2f} / {lb['batches']['1']['p99_ms']:.2f} ms")])
    summ = pd.DataFrame(sc).T.rename(index={"A_static_segment": "A · Static audience", "B_unshaded_dcnv2": "B · Unshaded DCNv2", "C_dcnv2_bid_shading": "C · DCNv2 + shading"})
    st.dataframe(summ.style.format("{:.3f}"), use_container_width=True)
    bt = pd.DataFrame(lb["batches"]).T[["p50_ms", "p95_ms", "p99_ms", "throughput_imps_per_sec"]]
    bt.index.name = "batch size"
    st.dataframe(bt.style.format("{:.2f}"), use_container_width=True)
    st.caption(f"Test replay: {cf['n_impressions']:,} held-out impressions at tROAS {cf['target_roas']}x · GPU: {lb['gpu']['device']}. Metrics are from the latest pipeline run (output/metrics/).")
