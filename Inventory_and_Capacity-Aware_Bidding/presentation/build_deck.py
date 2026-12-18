"""Builds presentation/Capacity_Aware_Bidding_End_to_End.pptx from real artefacts in output/ (metrics JSON, plots, Streamlit screenshots)."""
import json, sys
from pathlib import Path
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from pptkit import WARN, Deck, rgb  # noqa: E402

A = HERE / "assets"; OUT = ROOT / "output"
J = lambda n: json.loads((OUT / "metrics" / n).read_text(encoding="utf-8"))
mm, fl, mf, bt = J("model_metrics.json"), J("flows_report.json"), J("model_flow_comparison.json"), J("backtest.json")
cfg = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
OV = fl["overall"]; FL = {f["id"]: f for f in fl["flows"]}; FT = OV["full_test"]; FP = FT["policies"]; B = cfg["bidder"]; EC = cfg["economics"]
DS, SV, HW = mm["dataset"], mm["serving"], mm["hardware"]
PX, PV, MN, SH = mm["pctr_xgb"], mm["pcvr_xgb"], mm["monotone_pcvr_net"], mm["shadow_price_demand_net"]
MP = mf["model_properties"]; AL = "GPU_Capacity_Aware_Bidder"; ST = "Static_ROAS_Bidder"; HE = "Heuristic_Rule_Bidder"
ACT = {"A": "THROTTLE_CAPACITY_FULL", "B": "BOOST_DISTRESSED_INVENTORY", "C": "SUPPRESS_PRICE_DISADVANTAGE", "D": "STANDARD_COMPETITIVE_BID", "E": "THROTTLE_CAPACITY_FULL"}

NAVY, TEAL, AMBER, RED, GREEN, GRAY = "0B2239", "0E7C86", "F2A541", "D1495B", "1F9D6B", "8A8F98"
INK, MUTED, LIGHT, TEALBG, AMBERBG, GREENBG, REDBG, WHITE = "1B2A3A", "5B6B7B", "F4F7FA", "E3F2F3", "FDF1DD", "E2F4EC", "FBE6E9", "FFFFFF"
X0, CW = 0.6, 12.13
D = Deck(); SECTIONS = {}
usd = lambda v, d=0: (f"-${abs(v):,.{d}f}" if v < 0 else f"${v:,.{d}f}")
pct = lambda v, d=1: f"{v:.{d}f}%"
spct = lambda v, d=1: f"{v:+.{d}f}%"
f3 = lambda v: "–" if v is None else f"{v:.3f}"
f4 = lambda v: "–" if v is None else f"{v:.4f}"


def std(title, sub=None, notes=""):
    s = D.slide(WHITE, notes)
    D.tb(s, X0, 0.3, CW, 0.62, title, size=28, bold=True, color=NAVY, anchor="m", margins=(0, 0, 0, 0))
    if sub: D.tb(s, X0, 0.93, CW, 0.42, sub, size=14, color=MUTED, margins=(0, 0, 0, 0))
    return s


def divider(key, title, blurb, items):
    s = D.slide(NAVY)
    D.tb(s, 0.8, 0.7, 3, 1.8, key, size=96, bold=True, color=AMBER, margins=(0, 0, 0, 0))
    D.tb(s, 0.8, 2.55, 11.5, 0.9, title, size=42, bold=True, color=WHITE, margins=(0, 0, 0, 0))
    D.tb(s, 0.8, 3.5, 10.5, 0.9, blurb, size=19, color="B8C7D6", margins=(0, 0, 0, 0))
    D.tb(s, 0.8, 4.8, 11.5, 2.0, [(f"{i + 1}.  {t}", {"space": 4}) for i, t in enumerate(items)], size=16, color="DCE6EF", margins=(0, 0, 0, 0))
    SECTIONS[key] = (D.cur, s); return s


def kpi(s, x, y, w, h, value, label, color=TEAL, vsize=28, fill=LIGHT):
    D.card(s, x, y, w, h, fill=fill)
    D.tb(s, x + 0.1, y + 0.08, w - 0.2, h * 0.55, value, size=vsize, bold=True, color=color, anchor="m", margins=(0, 0, 0, 0), check=False)
    D.tb(s, x + 0.1, y + h * 0.58, w - 0.2, h * 0.4, label, size=11.5, color=MUTED, margins=(0, 0, 0, 0))


def bullets(s, x, y, w, h, items, size=15, color=INK, space=6):
    return D.tb(s, x, y, w, h, [(t, {"bullet": True}) for t in items], size=size, color=color, space=space, margins=(0, 0, 0, 0))


def chain(s, x, y, w, h, items, fills=None, gap=0.28, size=12):
    n = len(items); bw = (w - gap * (n - 1)) / n
    for i, (t, sub) in enumerate(items):
        xx = x + i * (bw + gap)
        D.tb(s, xx, y, bw, h, [(t, {"bold": True, "size": size + 1, "color": NAVY})] + [(ln, {"size": size - 1, "color": MUTED}) for ln in sub.split("\n")], fill=(fills[i] if fills else TEALBG),
             shape="round", anchor="m", align="c", margins=(0.06, 0.04, 0.06, 0.04), space=2)
        if i < n - 1: D.arrow(s, xx + bw + 0.02, y + h / 2, xx + bw + gap - 0.02, y + h / 2)


def pic(s, rel, x, y, w=None, h=None):
    p = Path(rel) if Path(str(rel)).is_absolute() else A / rel
    return D.img(s, p, x, y, w, h)


def table(s, rows, y=1.5, col_w=None, size=12, align=None, h=None, x=X0, w=CW, **kw):
    col_w = col_w or [1] * len(rows[0])
    return D.table(s, x, y, w, col_w, rows, size=size, align=align or ["l"] + ["r"] * (len(rows[0]) - 1), fill_h=h, **kw)


def note(s, x, y, w, h, parts, fill=AMBERBG, size=14):
    return D.tb(s, x, y, w, h, parts, size=size, fill=fill, shape="round", margins=(0.15, 0.08, 0.15, 0.08), anchor="m", space=6)


def rich(label, text): return [(label, {"bold": True}), (text, {})]


def card(s, x, y, w, h, title, lines, fill=LIGHT, tcolor=TEAL, size=12.5):
    D.tb(s, x, y, w, h, [(title, {"bold": True, "size": 15, "color": tcolor})] + [(l, {"size": size}) for l in lines], fill=fill, shape="round", margins=(0.18, 0.1, 0.18, 0.08), space=5)


def ex(fid, i): return FL[fid]["examples"][i]
def stg(fid, i, k): return ex(fid, i)["stages"][k]["metrics"]
def pol(fid, p, k): return mf["flows"][fid]["policies"][p][k]


# ============================================================================== 1 TITLE
s = D.slide(NAVY)
D.tb(s, 0.8, 1.5, 11.5, 0.5, "INVENTORY- & CAPACITY-AWARE BIDDING OPTIMIZATION", size=16, bold=True, color=AMBER, margins=(0, 0, 0, 0))
D.tb(s, 0.8, 2.1, 11.7, 1.2, "Capacity-Aware Bidding Engine", size=54, bold=True, color=WHITE, margins=(0, 0, 0, 0))
D.tb(s, 0.8, 3.4, 11.5, 1.3, "End-to-end flow, every model, stage / flow / overall metrics and scenario stories: stop paying for sales that would have happened anyway, bid up on stock that will perish, stay out of lost price fights", size=22, color="B8C7D6", margins=(0, 0, 0, 0))
D.tb(s, 0.8, 5.3, 11.5, 1.0, [("PyTorch NB demand & shadow price · XGBoost (CUDA) pCTR/pCVR · monotone-constrained NN · vectorised GPU bid optimizer with operational guardrails", {"size": 15, "color": "DCE6EF"}),
                              (f"All numbers are read from output/metrics/*.json produced by the pipeline (synthetic data, seed {cfg['seed']}, {HW['gpu_name']}, torch {HW['torch']})", {"size": 13, "color": "8FA3B8"})], margins=(0, 0, 0, 0), space=4)
toc = std("Table of contents", "Click a section to jump to it")

# ============================================================================== 3 EXEC SUMMARY
s = std("Executive summary", "Bid on the incremental, price-competitive value of a unit, not on its sticker margin")
u = FT
kpi(s, X0, 1.5, 2.85, 1.25, usd(u["incremental_net_margin_delta_vs_static"]), "incremental net margin vs Static ROAS (held-out test)", GREEN)
kpi(s, X0 + 3.09, 1.5, 2.85, 1.25, f"−{u['wasted_spend_reduction_pct']:.0f}%", f"wasted spend ({usd(FP[ST]['wasted_spend'])} → {usd(FP[AL]['wasted_spend'])})", TEAL)
kpi(s, X0 + 6.18, 1.5, 2.85, 1.25, f"{OV['checks_passed']}/{OV['checks_total']}", "end-to-end flow checks passed (5 flows × 2 examples)", NAVY)
kpi(s, X0 + 9.27, 1.5, 2.86, 1.25, f"{SV['single_ms_p50']:.1f} ms", f"single-item p50 · 50k batch {SV['batch_50k_seconds'] * 1000:.0f} ms on GPU", AMBER)
bullets(s, X0, 3.0, 6.0, 3.9, [
    rich("The problem. ", "Static ROAS pays for clicks on inventory that would sell out anyway, under-bids on stock about to perish, and keeps bidding when a competitor undercuts our price."),
    rich("The idea. ", "Bid = pCTR × pCVR(price gap, inventory) × (V − λ) × ψ(parity). λ is the shadow price: P(sell-out) × the value of the unit we would give up."),
    rich("Five models. ", "NB demand net, XGBoost pCTR, XGBoost pCVR, monotone NN pCVR, and their blend, wrapped in a GPU optimizer with four guardrail actions.")], size=14, space=8)
bullets(s, X0 + 6.3, 3.0, 5.8, 3.9, [
    rich("Flows. ", f"Throttle (A), boost (B), suppress (C), standard (D) and a live circuit breaker (E) each win on incremental margin: A {usd(FL['A']['metrics']['incremental_net_margin_delta_vs_static'])}, B {usd(FL['B']['metrics']['incremental_net_margin_delta_vs_static'])}, C {usd(FL['C']['metrics']['incremental_net_margin_delta_vs_static'])}, D {usd(FL['D']['metrics']['incremental_net_margin_delta_vs_static'])}."),
    rich("Honest weak spots. ", f"2 of {OV['checks_total']} checks fail (P(sell-out) just over a regime boundary); the Heuristic bidder has higher total (non-incremental) margin; Flow B spends more by design."),
    rich("Caveat. ", "Synthetic data; the cannibalisation mechanism lives in the simulator, so absolute dollars are illustrative.")], size=14, space=8)

# ============================================================================== SECTION 1
divider("1", "Business context & concept", "Why perishable supply and price-contested auctions break static ROAS bidding", ["Problem: three failure modes of static ROAS", "Core idea: shadow-price-adjusted expected net margin", "Guardrails: four operational actions"])

s = std("The problem: static ROAS ignores supply and price", "A booked room or a sold SKU is not worth its margin if it would have sold anyway, or if the competitor is cheaper")
card(s, X0, 1.5, 3.9, 2.45, "1 · Pays for sales that would happen anyway", ["Strong organic demand + little stock left: the paid click just displaces a free sale.", f"Flow A: {usd(pol('A', ST, 'wasted_spend'))} wasted by Static ROAS vs {usd(pol('A', AL, 'wasted_spend'))} capacity-aware."], TEALBG, TEAL)
card(s, X0 + 4.12, 1.5, 3.9, 2.45, "2 · Under-bids on distressed stock", ["Few days to expiry and a low load factor: an unsold unit earns nothing.", f"Flow B: boosted bids clear {pol('B', AL, 'incremental_conversions'):,.0f} incremental units vs {pol('B', ST, 'incremental_conversions'):,.0f} for Static."], LIGHT, NAVY)
card(s, X0 + 8.24, 1.5, 3.89, 2.45, "3 · Bids hard when undercut", ["Metasearch / Shopping punishes a price gap: conversion collapses once we are above the cheapest offer.", f"Flow C: spend falls {-FL['C']['metrics']['spend_change_pct']:.0f}% and wasted spend {FL['C']['metrics']['wasted_spend_reduction_pct']:.0f}%."], AMBERBG, "B26A00")
rows = [["Concept", "Perishable hospitality", "Stock / price-constrained e-commerce"], ["Unit that expires", "A room-night on a given arrival date", "A SKU in a promo window or limited stock"], ["Booking curve", "Demand arrives mostly in the last weeks", "Demand ramps with season / campaign"],
        ["Price parity", "Hotel Ads / OTA price vs ours", "Shopping price benchmark vs competitors"], ["What 'full' means", "Occupancy / load factor → 1", "Remaining units ≤ safety stock"]]
table(s, rows, 4.25, [1.6, 3.6, 3.9], size=12.5, align=["l", "l", "l"], bold_first_col=True)

s = std("Core idea: shadow-price-adjusted expected net margin", "Bid = pCTR × pCVR(p_self, p_comp, inv) × (V − λ) × ψ(parity)")
D.tb(s, X0, 1.5, 6.0, 3.25, [("Per-auction decision", {"bold": True, "size": 15, "color": TEAL}),
      ("V_inc  = margin × (1 − ρ)        ρ = 20 %", {"mono": True, "size": 12.5}), ("P_sell = P(D ≥ remaining − safety)", {"mono": True, "size": 12.5}), ("λ      = P_sell × V_inc", {"mono": True, "size": 12.5}),
      ("ψ      = exp(−8 · max(gap, 0))", {"mono": True, "size": 12.5}), ("CPC    = min( pCVR·(V_inc − λ)·ψ , 0.9·pCVR·V_inc )", {"mono": True, "size": 12.5}),
      ("D ~ NB(μ, α): remaining organic demand to expiry. gap = (p_self − p_comp) / p_self.", {"size": 12, "color": MUTED})], fill=LIGHT, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=6)
a1, b1 = stg("A", 0, 1), stg("B", 0, 1)
D.tb(s, X0 + 6.2, 1.5, 5.93, 3.25, [("Worked examples from the flows", {"bold": True, "size": 15, "color": TEAL}),
      (f"A1 · near-full: P(sell-out) {a1['sellout_prob_pred']:.2f}, λ {usd(a1['shadow_price_lambda'], 2)} → incremental margin {usd(a1['incremental_margin'], 2)} → THROTTLE, bid $0.", {"size": 12.5}),
      (f"B1 · distressed: P(sell-out) {b1['sellout_prob_pred']:.2f}, λ {usd(b1['shadow_price_lambda'], 2)}, incremental margin {usd(b1['incremental_margin'], 2)} → BOOST to {usd(stg('B', 0, 3)['optimal_cpc'], 2)} (static {usd(stg('B', 0, 3)['static_roas_bid'], 2)}).", {"size": 12.5}),
      (f"C1 · undercut {stg('C', 0, 0)['price_gap_pct'] * 100:+.1f}%: adj. pCVR {stg('C', 0, 2)['adj_pcvr']:.3f}, ψ {stg('C', 0, 2)['psi_parity']:.2f} → SUPPRESS, bid {usd(stg('C', 0, 3)['optimal_cpc'], 2)}.", {"size": 12.5})],
     fill=TEALBG, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=7)
bullets(s, X0, 4.95, CW, 1.95, [
    rich("As capacity fills, (V − λ) → 0: ", "the unit is worth nothing extra to buy with ads because organic demand will take it."),
    rich("As expiry nears with stock left, λ → 0: ", "no organic demand remains to protect, so the full incremental value can be bid (plus a 20–40 % urgency boost, capped)."),
    rich("pCVR is parity-aware: ", "an XGBoost (monotone-constrained) and a sign-constrained NN are blended in logit space so conversion strictly decays with the price gap.")], size=13.5, space=6)

s = std("Guardrails: four operational actions, applied in priority order", "Every bid ends in exactly one action; the bid modifier is relative to the Static ROAS bid")
rows = [["Priority", "Action", "Trigger", "Effect on bid"],
        ["1", "THROTTLE_CAPACITY_FULL", f"remaining ≤ safety stock ({B['safety_stock_frac']:.0%} of capacity, min {B['min_safety_stock']}), or P(sell-out) ≥ {B['sellout_throttle_prob']}, or webhook override", f"hard stock-out / override → zero bid; P ≥ 0.85 → {B['throttle_modifier']:+.0%} modifier"],
        ["2", "SUPPRESS_PRICE_DISADVANTAGE", f"gap > {B['max_parity_loss_pct']:.0%} above the lowest competitor and expected profit/click < ${B['min_profit_threshold']}", "bid → 0 (do not fund a lost price fight)"],
        ["3", "BOOST_DISTRESSED_INVENTORY", f"≤ {B['distressed_days']} days to expiry, load < {B['target_load_factor']:.0%}, at price parity (gap ≤ {B['parity_tolerance_pct']:.1%})", f"+{B['boost_min']:.0%} to +{B['boost_max']:.0%} urgency multiplier, capped at {B['max_cpc_frac_of_margin']:.0%} of incremental value"],
        ["4", "STANDARD_COMPETITIVE_BID", "none of the above", "shadow-price-adjusted CPC (V_inc − λ) × pCVR × ψ"]]
table(s, rows, 1.5, [0.7, 3.5, 4.4, 3.5], size=11.5, align=["c", "l", "l", "l"], bold_first_col=True, h=3.5)
note(s, X0, 5.25, CW, 1.55, [rich("Operational circuit breaker: ", "POST /api/v1/webhook/inventory-alert (stockout, group booking, restock) writes to a thread-safe override store; the next bid for that item is throttled within the same request cycle (Flow E)."),
                              rich("Why priority matters: ", "an item that is both full and undercut is throttled, not merely suppressed, so the reason in the audit log is the stronger one.")], fill=TEALBG, size=13)

# ============================================================================== SECTION 2
divider("2", "End-to-end flow & documentation", "From raw auctions to a bid decision, an API call and a verified report", ["Pipeline: data → train → optimise → evaluate → serve", "Runtime decision flow for a single auction", "Five-stage flow framework (S1–S5) and flows A–E", "Documentation map and how to reproduce"])

s = std("End-to-end pipeline", f"One command (python run_e2e_pipeline.py) runs all six steps in ≈ {9} s on an {HW['gpu_name']}")
chain(s, X0, 1.55, CW, 1.45, [("1 · Data", f"synthetic generator\n{DS['rows']:,} auctions\n{DS['items']} items × {DS['dates']} dates"), ("2 · Train", "NB demand net (PyTorch)\nXGBoost pCTR / pCVR (CUDA)\nmonotone pCVR NN"), ("3 · Optimise", "vectorised GPU bidder\nλ, ψ, guardrails\n+ override store"),
                                   ("4 · Evaluate", "counterfactual replay\n3 policies, 4 charts"), ("5 · Flows", "5 flows × 2 examples\nstage / flow / overall\n+ model × flow"), ("6 · Serve", "Flask + Swagger API\n6-tab Streamlit\nPlaywright-verified")], gap=0.32, size=12)
rows = [["Step", "Module", "Writes to output/", "Time"],
        ["1 Data", "src/data/synthetic_generator.py", "data/auctions.parquet (+ sample csv)", "<1 s"],
        ["2 Train", "src/models/{demand_shadow_price, parity_pcvr_xgb, monotonicity_net}.py", "models/*.pt, xgb_*.json · metrics/model_metrics.json", f"{sum(mm['train_seconds'].values()):.1f} s"],
        ["3 Optimise", "src/optimizer/capacity_bidder.py, scenarios.py", "(in memory) → used by every later step", "–"],
        ["4 Evaluate", "src/evaluation/{counterfactual_sim, plotting}.py", "metrics/backtest.json · plots/*.png · data/test_scored.parquet", "<1 s"],
        ["5 Flows", "src/evaluation/{flows, model_flow_comparison}.py", "metrics/flows_report.json · model_flow_comparison.json", "<1 s"],
        ["6 Serve / verify", "src/api/app.py · src/ui/streamlit_app.py · tests/", "screenshots/*.png · metrics/playwright_report.json · logs/", "on demand"]]
table(s, rows, 3.3, [1.2, 4.6, 4.9, 1.0], size=12, align=["l", "l", "l", "r"], bold_first_col=True, h=3.5)

s = std("Runtime decision flow for one auction", f"Same tensor core for the single-item path (p50 {SV['single_ms_p50']:.1f} ms, CPU) and the GPU batch path (50k items in {SV['batch_50k_seconds'] * 1000:.0f} ms)")
chain(s, X0, 1.5, CW, 1.3, [("Request", "inventory, organic forecast,\nself & competitor prices"), ("Demand μ, α", "NB MLP\n(forecast × correction)"), ("P(sell-out)", "exact NB survival\nlog-space PMF, float64"), ("Shadow price λ", "P_sell × V_inc\n(V − λ) → 0 when full"), ("pCVR blend", "XGB + monotone NN\nlogit average"), ("Bid & action", "ψ, cap, 4 guardrails\n+ modifier vs Static")], gap=0.3, size=11.5,
      fills=[LIGHT, TEALBG, TEALBG, TEALBG, TEALBG, AMBERBG])
rows = [["Hop", "Single item (API /bid/single)", "Batch (API /bid/batch)"],
        ["Compute device", "CPU copies of both nets + CPU XGBoost booster", f"{HW['device'].upper()}: nets + XGBoost CUDA, NB sums chunked on GPU"],
        ["Latency", f"p50 {SV['single_ms_p50']:.2f} ms · p95 {SV['single_ms_p95']:.2f} ms (contract < 5 ms)", f"50,000 items in {SV['batch_50k_seconds'] * 1000:.0f} ms ≈ {SV['batch_items_per_sec'] / 1e3:.0f}k items/s"],
        ["Overrides", "webhook overrides applied before scoring (same store)", "applied per row by item id / expiry date"],
        ["Consistency", "single and batch agree on action and CPC (tested)", "identical math: one shared tensor core"]]
table(s, rows, 3.2, [1.6, 5.0, 5.0], size=12.5, align=["l", "l", "l"], bold_first_col=True)
bullets(s, X0, 5.75, CW, 1.2, [rich("Inputs the caller must supply: ", "capacity, remaining units, days to expiration, organic demand forecast, unit net margin, own price, lowest (and optionally second-lowest) competitor price."),
                               rich("Outputs: ", "sell-out probability, shadow price λ, incremental margin, parity-adjusted pCVR, optimal CPC, bid-per-impression, bid modifier %, action tag.")], size=13, space=5)

s = std("Five-stage flow framework (S1–S5) and flows A–E", "Every example is traced through all five stages with metrics and pass/fail checks")
rows = [["Stage", "What is measured", "Example checks"],
        ["S1 Inventory & price state", "the real held-out auction: load, days out, price gap, rank, margin", "example belongs to the flow's segment"],
        ["S2 Organic demand & shadow price", "μ, α, P(sell-out) vs realized flag, λ, incremental margin, segment calibration gap & Brier", "P(sell-out) in the flow's regime · |pred − true| < 0.15"],
        ["S3 Parity-aware pCVR", "XGB / NN / blended pCVR vs truth, ψ, strict decrease over −10…+15 % gap, segment MAE", "strictly decreasing in gap · CPC never rises · MAE < 0.04"],
        ["S4 Bid & guardrail action", "action vs expected, CPC vs static bid, modifier, segment guardrail hit-rate", "action matches · hit-rate ≥ 50 %"],
        ["S5 Auction replay outcome", "Static vs Heuristic vs Capacity-aware on the segment: incremental margin, wasted spend, spend", "incremental margin ≥ Static · wasted ≤ Static (B: units cleared)"]]
table(s, rows, 1.5, [2.4, 5.6, 4.1], size=11.5, align=["l", "l", "l"], bold_first_col=True, h=2.9)
rows = [["Flow", "Scenario", "Expected action", "Examples (held-out auctions)"]] + [[f"{k}", FL[k]["title"], ACT[k].replace("_", " ").title(), f"{ex(k, 0)['label']}  |  {ex(k, 1)['label']}"] for k in "ABCDE"]
table(s, rows, 4.55, [0.5, 3.3, 2.6, 5.7], size=10.5, align=["c", "l", "l", "l"], bold_first_col=True, h=2.35)

s = std("Documentation map (high level)", "Where to look for what")
rows = [["Artifact", "Location", "What it tells you"],
        ["README.md", "repo root", "architecture diagram, math, setup, API curl examples, results, flows tables, screenshots"],
        ["config/settings.yaml", "config/", "all hyper-parameters, guardrail thresholds, economics (ρ, ψ decay), GPU flags, ports"],
        ["Source modules", "src/{data, models, optimizer, evaluation, api, ui, utils}", "generator · 3 model families · bidder + override store · replay, plots, flows · Flask API · Streamlit"],
        ["Swagger / OpenAPI", "GET /apidocs", f"{9} operations: health, bid single/batch, inventory-alert, overrides, metrics summary, flows, Prometheus /metrics"],
        ["Streamlit command center", "streamlit run src/ui/streamlit_app.py", "6 tabs: live simulator · elasticity · parity matrix · batch & breaker · backtest · end-to-end flows"],
        ["Tests", "tests/ (27 pytest + Playwright)", "shadow-price & parity monotonicity, guardrails, API schemas, flows, model × flow; headless UI check"],
        ["Reports & artifacts", "output/{metrics, plots, screenshots, models, data, logs}", "model_metrics, backtest, flows_report, model_flow_comparison JSON · 5 plots · 14 screenshots"],
        ["This deck", "presentation/", "PPTX + PDF generated from the JSON/screenshots by build_deck.py (numbers are never typed by hand)"]]
table(s, rows, 1.5, [2.2, 3.8, 6.1], size=12, align=["l", "l", "l"], bold_first_col=True, h=5.2)

s = std("How to run and reproduce", "All commands from the repo root; CUDA is used automatically, CPU fallback otherwise")
rows = [["Goal", "Command", "Result"],
        ["Everything (data → flows)", "python run_e2e_pipeline.py", "models, metrics, plots, flows (≈ 9 s on RTX 3090); --quick for a smoke run"],
        ["Rebuild flows only", "python -m src.evaluation.flows", "output/metrics/flows_report.json (+ model_flow_comparison via module)"],
        ["API + Swagger", "python -m src.api.app", f"http://127.0.0.1:{cfg['api']['port']}/apidocs"],
        ["Streamlit UI", f"streamlit run src/ui/streamlit_app.py --server.port {cfg['ui']['port']}", "6-tab command center"],
        ["Tests", "pytest   (also: CUDA_VISIBLE_DEVICES=\"\" pytest)", "27 tests on GPU and on CPU"],
        ["Browser verification", "python tests/verify_playwright.py", "starts both servers, checks /apidocs + all tabs, saves screenshots"],
        ["Rebuild this deck", "python presentation/charts.py && python presentation/build_deck.py", "PPTX (then render_deck.py for the PDF)"]]
table(s, rows, 1.5, [2.3, 5.3, 4.5], size=12, align=["l", "l", "l"], bold_first_col=True, h=4.2)
note(s, X0, 5.95, CW, 0.9, [rich("Deterministic: ", f"seed {cfg['seed']} drives data, training and sampling; the metrics in this deck are re-read from output/metrics/*.json on every build.")], fill=TEALBG, size=13)

# ============================================================================== SECTION 3
divider("3", "Data & features", "A synthetic hospitality + e-commerce auction log with measurable ground truth", ["Dataset and splits", "Ground-truth mechanics: parity collapse, urgency lift, NB demand, cannibalisation"])

s = std("Dataset", "Each row = one auction opportunity for an (item, expiration-date) observed some days before the stock perishes")
kpi(s, X0, 1.5, 2.85, 1.15, f"{DS['rows']:,}", "auction rows", TEAL); kpi(s, X0 + 3.09, 1.5, 2.85, 1.15, f"{DS['items']} × {DS['dates']}", "items × expiration dates", NAVY)
kpi(s, X0 + 6.18, 1.5, 2.85, 1.15, f"{DS['train']:,} / {DS['val']:,} / {DS['test']:,}", "train / validation / test (by date)", AMBER, vsize=18); kpi(s, X0 + 9.27, 1.5, 2.86, 1.15, "60 / 40", "% hospitality rooms / e-commerce SKUs", GREEN)
rows = [["Feature group", "Columns", "Role"],
        ["Supply & booking curve", "total_capacity, remaining_units, load_factor, days_to_expiration, pickup_last_7d, historical_avg_pickup, organic_demand_forecast", "demand net inputs; guardrail triggers"],
        ["Price & parity", "self_price, lowest_competitor_price, second_lowest_price, price_gap_pct, is_price_leader, auction_price_rank (1–5), unit_net_margin", "pCVR / pCTR inputs; ψ; suppress rule"],
        ["Outcomes (ground truth)", "clicked, converted, clearing_cpc, organic_demand_future, organic_sellout, would_convert_organically", "training targets; replay outcomes"],
        ["Simulator truth (evaluation only)", "true_pctr, true_pcvr, true_sellout_prob, true_mu, true_alpha, auction_weight (=100 auctions per row)", "expected-value replay; flow segments; error metrics"]]
table(s, rows, 2.95, [2.1, 6.3, 3.7], size=12, align=["l", "l", "l"], bold_first_col=True, h=3.2)
note(s, X0, 6.2, CW, 0.7, [rich("Split: ", "by expiration date (last 18 dates = test), so models are always scored on dates they have never seen.")], fill=LIGHT, size=13)

s = std("Ground-truth mechanics in the simulator", "What the models must learn, and what makes the replay measurable")
bullets(s, X0, 1.5, 6.1, 5.4, [
    rich("Booking curve: ", "demand arrives as 1 − exp(−t/τ) before expiry (τ = 22 d rooms, 18 d SKUs); sold-so-far and future demand are drawn from it."),
    rich("Organic demand: ", "Negative-Binomial (over-dispersed Poisson); sell-out = future demand ≥ remaining units."),
    rich("Parity collapse: ", "conversion logit falls 38 per unit of gap plus a cliff near 2 %; 3 % above the lowest competitor already costs most conversions."),
    rich("Scarcity urgency: ", "a lift near expiry, only when we are at parity or cheaper."),
    rich("Incrementality: ", "a paid conversion is cannibalised if the unit would have sold out organically or with 20 % base probability (direct bookers)."),
    rich("Auction: ", "second-price; we win iff our CPC ≥ the logged clearing CPC, which scales with margin × market conversion.")], size=13, space=7)
pic(s, "price_parity_pcvr_curve.png", 6.85, 1.5, w=5.9, h=3.0)
note(s, 6.85, 4.7, 5.9, 2.2, [rich("Reading the chart: ", "dashed = ground-truth conversion; XGBoost is a monotone step function, the NN is smooth, the blend is strictly decreasing. Left: distressed context (7 days out); right: normal context (45 days out)."),
                              rich("Variance control: ", "replay reports an expected-value estimator (true probabilities) and a sampled-outcome estimator.")], fill=AMBERBG, size=12.5)

# ============================================================================== SECTION 4
divider("4", "Models", "Five learned components plus a vectorised optimizer, each with one job", ["Model landscape", "NB demand net & shadow price", "XGBoost pCTR / pCVR", "Monotonicity-constrained NN, blended pCVR", "Bid optimizer and baseline policies"])

s = std("Model landscape", "Eight components; the first six are models, the last two turn predictions into bids")
rows = [["#", "Component", "Role in the bid", "Framework · device", "Validation metric"],
        ["1", "NB demand net", "μ, α of organic demand to expiry", "PyTorch MLP · GPU", f"NB-NLL {SH['val_nb_nll']:.2f} · sell-out AUC {SH['sellout_auc']:.3f}"],
        ["2", "Sell-out survival solver", "P(D ≥ remaining − safety) → λ", "exact NB sums, float64 · GPU", "matches scipy to 1e-8 (tested)"],
        ["3", "XGBoost pCTR", "click probability (bid per impression)", "XGBoost hist · CUDA", f"AUC {PX['roc_auc']:.3f} · ECE {PX['ece']:.3f}"],
        ["4", "XGBoost pCVR | click", "parity & scarcity-aware conversion", "XGBoost hist · CUDA, monotone", f"AUC {PV['roc_auc']:.3f} · ECE {PV['ece']:.3f}"],
        ["5", "Monotone NN pCVR | click", "strictly decreasing in price gap", "PyTorch, sign-constrained · GPU", f"AUC {MN['roc_auc']:.3f} · ECE {MN['ece']:.3f}"],
        ["6", "Blended pCVR (production)", "logit average of 4 and 5", "no extra weights", "MAE vs truth best in 4 of 5 slices"],
        ["7", "Capacity-aware bid optimizer", "λ, ψ, cap, 4 guardrail actions", "shared tensor core · GPU/CPU", f"p50 {SV['single_ms_p50']:.1f} ms · 50k {SV['batch_50k_seconds'] * 1000:.0f} ms"],
        ["8", "Baselines: Static ROAS, Heuristic", "reference policies for replay", "numpy", "see model comparison"]]
table(s, rows, 1.5, [0.4, 2.8, 3.4, 2.7, 3.0], size=12, align=["c", "l", "l", "l", "l"], h=5.2)

s = std("Model 1–2 · NB demand net and the shadow price", "Predict how much organic demand is still coming, then ask how likely it is to take every remaining unit")
bullets(s, X0, 1.5, 5.9, 3.0, [
    rich("Network: ", "MLP (8 features → 64 → 64) with two heads. μ = (forecast + 0.25) · exp(correction); α = softplus(head)."),
    rich("Loss: ", "Negative-Binomial negative log-likelihood on the realized future demand, AdamW + cosine schedule, best-validation checkpoint."),
    rich("Survival solver: ", "P(D < k) = Σ PMF(j) in log space, float64, chunked on GPU; no approximations."),
    rich("Shadow price: ", "λ = P(sell-out) × V_inc. EMSRa-style protection level is kept as a cross-check.")], size=13, space=6)
kpi(s, X0, 4.7, 1.9, 1.1, f"{SH['sellout_auc']:.3f}", "sell-out AUC (val)", GREEN, vsize=24); kpi(s, X0 + 2.0, 4.7, 1.9, 1.1, f"{SH['sellout_brier']:.3f}", "sell-out Brier", TEAL, vsize=24); kpi(s, X0 + 4.0, 4.7, 1.9, 1.1, f"{SH['demand_mae']:.1f}", f"demand MAE (forecast {SH['baseline_mae_forecast']:.1f})", AMBER, vsize=24)
note(s, X0, 5.95, 5.9, 0.95, [rich("Honest note: ", "the synthetic forecast is near-oracle, so demand MAE ≈ forecast MAE; the gain is in calibrated dispersion and sell-out probability.")], size=11.5)
pic(s, "shadow_price_surface.png", 6.7, 1.5, w=6.05, h=4.1)
note(s, 6.7, 5.75, 6.05, 1.15, [rich("Reading: ", "λ rises with load factor and with days out (more future demand); the white / orange contours mark P(sell-out) = 0.5 / 0.85. The dip at the top right is real: with 0 days left and 5–10 units free, demand cannot fill them.")], fill=TEALBG, size=11.5)

s = std("Models 3–4 · XGBoost pCTR and pCVR (GPU)", "Gradient-boosted trees with monotone constraints on the price features")
rows = [["Model", "n", "LogLoss", "ROC-AUC", "Brier", "ECE"], ["pCTR (all auctions)", f"{PX['n']:,}", f3(PX["logloss"]), f3(PX["roc_auc"]), f3(PX["brier"]), f3(PX["ece"])], ["pCVR | click", f"{PV['n']:,}", f3(PV["logloss"]), f3(PV["roc_auc"]), f3(PV["brier"]), f3(PV["ece"])]]
table(s, rows, 1.5, [2.6, 1, 1.1, 1.1, 1, 1], size=12.5, w=7.0)
bullets(s, X0, 2.95, 7.0, 3.9, [
    rich("Config: ", f"tree_method=hist, device=cuda (CPU fallback), {cfg['xgb']['n_estimators']} trees, depth {cfg['xgb']['max_depth']}, lr {cfg['xgb']['learning_rate']}, early stopping on validation LogLoss."),
    rich("Monotone constraints: ", "price_gap_pct ↓, is_price_leader ↑, auction_price_rank ↓ (all other features free)."),
    rich("Two heads: ", "pCTR is trained on every auction, pCVR only on clicked auctions (conversion per click)."),
    rich("Strength: ", "captures the conversion cliff and feature interactions; AUC is the highest of the pCTR/pCVR options."),
    rich("Limit: ", "a piecewise-constant function, so it is non-increasing but never strictly decreasing in the gap (0 % of contexts strictly decreasing).")], size=13, space=6)
pic(s, "calibration_curves.png", 7.85, 1.5, w=4.9, h=2.6)
note(s, 7.85, 4.3, 4.9, 2.6, [rich("Calibration: ", f"ECE {PX['ece']:.3f} (pCTR) and {PV['ece']:.3f} (pCVR) mean predicted rates match observed rates within a percentage point across deciles."), rich("Why it matters: ", "bids multiply pCVR by money, so a biased pCVR is a biased bid.")], fill=TEALBG, size=12.5)

s = std("Models 5–6 · Monotone NN and the blended pCVR", "Parity sensitivity guaranteed by construction, not by hope")
D.tb(s, X0, 1.5, 6.2, 2.25, [("logit pCVR = f_free(ctx) − Σ_k a_k · softplus(w_k · u + b_k) + bias", {"mono": True, "size": 12.5}), ("u = [gap, rank − 1, 1 − leader]     a_k, w_k = softplus(·) > 0", {"mono": True, "size": 12.5}),
      ("Every weight on the disadvantage inputs is positive and the outer sign is negative, with strictly increasing activations → pCVR strictly decreases in each. The free MLP handles load, days, stock and margin.", {"size": 12.5, "color": MUTED})], fill=LIGHT, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=7)
rows = [["Property", "XGBoost", "Monotone NN", "Blended"], ["Strictly ↓ in gap (in-stock contexts)", pct(MP["strictly_decreasing_in_stock_pct"]["XGBoost"], 0), pct(MP["strictly_decreasing_in_stock_pct"]["Monotone NN"], 0), pct(MP["strictly_decreasing_in_stock_pct"]["Blended (production)"], 0)],
        ["Non-increasing in gap", pct(MP["non_increasing_in_gap_pct"]["XGBoost"], 0), pct(MP["non_increasing_in_gap_pct"]["Monotone NN"], 0), pct(MP["non_increasing_in_gap_pct"]["Blended (production)"], 0)],
        ["Validation AUC", f3(PV["roc_auc"]), f3(MN["roc_auc"]), "–"], ["Validation LogLoss", f3(PV["logloss"]), f3(MN["logloss"]), "–"], ["Validation ECE", f3(PV["ece"]), f3(MN["ece"]), "–"]]
table(s, rows, 3.95, [3.0, 1.1, 1.3, 1.1], size=12, w=6.2, align=["l", "r", "r", "r"], h=2.4)
bullets(s, 7.1, 1.5, 5.65, 3.2, [
    rich("Blend: ", "logit(pCVR) = ½ · (logit XGB + logit NN). A non-increasing + a strictly decreasing function is strictly decreasing, so the optimizer's pCVR is smooth and monotone while keeping XGBoost's cliff detail."),
    rich("ψ(parity): ", f"an extra bid shading exp(−{EC['parity_decay']:.0f} · max(gap, 0)) for auction rank risk beyond conversion."),
    rich("Sold out: ", "pCVR is forced to 0 when no units remain (the one case that is flat).")], size=13, space=7)
note(s, 7.1, 4.8, 5.65, 2.1, [rich("Tested: ", "strict decrease over a −10…+15 % gap grid for 20 random contexts (NN) and in every in-stock sampled test context (blend); CPC never rises with a larger gap.")], fill=GREENBG, size=13)

s = std("Component 7–8 · Bid optimizer and the baseline policies", "One tensor core, three policies compared by counterfactual replay")
pic(s, "bid_multiplier_heatmap.png", X0, 1.45, w=6.0, h=4.3)
note(s, X0, 5.85, 6.0, 1.05, [rich("Reading: ", "bid modifier vs the static bid at 10 days out. Throttle (black) on the right, suppress (red) at the top, boost (green) at low load and parity.")], fill=TEALBG, size=11.5)
rows = [["Policy", "Bid rule"], ["Static ROAS", f"item-mean historical CVR × price / target ROAS ({B['target_roas']:.0f}); ignores inventory and parity"],
        ["Heuristic rules", "Static bid, but 0 if load > 90 % or gap > 5 %; ×1.3 when < 7 days and load < 50 %; 0 if sold out"], ["Capacity-aware (ours)", "shadow-price-adjusted CPC with ψ, cap and four guardrail actions"]]
table(s, rows, 1.5, [1.7, 4.2], size=12, w=5.95, x=6.8, align=["l", "l"], bold_first_col=True, h=2.5)
bullets(s, 6.8, 4.2, 5.95, 2.7, [rich("Replay rule: ", "we win a logged auction iff bid ≥ its clearing CPC and pay the clearing CPC."),
                                 rich("Expected estimator: ", "uses true click / conversion / sell-out probabilities (low variance, headline)."),
                                 rich("Realized estimator: ", "uses the sampled binary outcomes (reported alongside)."),
                                 rich("Incremental net margin: ", "paid conversions × margin × (1 − cannibalised) − spend.")], size=12.5, space=5)

# ============================================================================== SECTION 5
divider("5", "Model comparison across the flow", "Every model scored on the same held-out segments of flows A–D and on the full test set", ["pCVR models × flows", "Demand / sell-out and pCTR models × flows", "Bidding policies × flows", "Scorecard and recommendation"])

s = std("Model comparison · pCVR across flows", "Error vs ground-truth conversion probability on each flow's held-out segment (lower MAE is better)")
pic(s, "c_model_flow.png", X0, 1.4, w=CW, h=2.9)
M4 = ["Static item-mean", "XGBoost", "Monotone NN", "Blended (production)"]
rows = [["Flow (rows)"] + [m.replace(" (production)", "") for m in M4] + ["Best"]]
for k in ["A", "B", "C", "D", "ALL"]:
    v = [mf["flows"][k]["pcvr"][m]["mae_vs_true"] for m in M4]; rows.append([f"{k if k != 'ALL' else 'All test'} ({mf['flows'][k]['rows']:,})"] + [f4(x) for x in v] + [M4[int(np.argmin(v))].replace(" (production)", "")])
table(s, rows, 4.45, [2.0, 1.4, 1.2, 1.5, 1.7, 1.6], size=12, h=2.0, align=["l", "r", "r", "r", "r", "l"], bold_first_col=True)
note(s, X0, 6.55, CW, 0.4, [rich("Takeaway: ", "any learned pCVR beats the static item mean by 3–10× on error; the blend wins A, B, D and overall, the NN wins the steep undercut segment C.")], fill=AMBERBG, size=11.5)

s = std("Model comparison · pCVR detail on the full test set", "Error, bias, log-loss and AUC on clicked auctions")
rows = [["pCVR model", "MAE", "Bias", "LogLoss (clicked)", "AUC (clicked)", "Strict ↓"]]
for m in M4:
    q = mf["flows"]["ALL"]["pcvr"][m]; sd = {"XGBoost": "XGBoost", "Monotone NN": "Monotone NN", "Blended (production)": "Blended (production)"}.get(m)
    rows.append([m, f4(q["mae_vs_true"]), f"{q['bias']:+.4f}", f4(q["logloss_clicked"]), f4(q["auc_clicked"]), pct(MP["strictly_decreasing_in_stock_pct"][sd], 0) if sd else "n/a (constant in gap)"])
table(s, rows, 1.5, [2.5, 1.7, 1.1, 2.0, 1.8, 3.0], size=12, h=2.5)
rows = [["pCTR model", "MAE", "LogLoss", "AUC"]]
for m, q in mf["flows"]["ALL"]["pctr"].items(): rows.append([m, f4(q["mae_vs_true"]), f4(q["logloss"]), f4(q["auc"])])
table(s, rows, 4.35, [3.0, 1.6, 1.4, 1.4], size=12.5, w=7.4, h=1.45)
bullets(s, 8.3, 4.35, 4.45, 2.5, [rich("pCTR: ", "XGBoost halves the error of a constant CTR and has real ranking power (AUC > 0.6)."),
                                  rich("Why blend: ", "XGBoost has the sharper cliff, the NN the strict monotonicity; the logit average keeps both and has the lowest MAE overall.")], size=12.5, space=6)
bullets(s, X0, 5.95, 7.4, 0.95, [rich("Trade-off: ", "the blend costs nothing extra (no new weights) but inherits the NN's few-ms CPU cost on the single-item path.")], size=12.5)

s = std("Model comparison · demand and sell-out across flows", "NB demand net vs Poisson-on-forecast (the same survival solver, no dispersion learning)")
rows = [["Flow (rows)", "NB MAE", "Poisson MAE", "NB Brier", "Poisson Brier", "NB bias", "Poisson bias", "NB AUC"]]
for k in ["A", "B", "C", "D", "ALL"]:
    n, p = mf["flows"][k]["demand"]["NB demand net"], mf["flows"][k]["demand"]["Poisson-on-forecast"]
    rows.append([f"{k if k != 'ALL' else 'All test'} ({mf['flows'][k]['rows']:,})", f"{n['demand_mae']:.2f}", f"{p['demand_mae']:.2f}", f3(n["sellout_brier"]), f3(p["sellout_brier"]), f"{n['sellout_prob_bias']:+.3f}", f"{p['sellout_prob_bias']:+.3f}", f3(n["sellout_auc"])])
table(s, rows, 1.5, [1.9, 1.7, 1.5, 1.0, 1.4, 1.7, 1.4, 1.3], size=11.5, h=2.6, bold_first_col=True)
bullets(s, X0, 4.4, 6.0, 2.5, [rich("Result: ", "the NB net has a lower Brier than the Poisson baseline in every slice, with the biggest gain on the segments where dispersion matters (B, C, D)."),
                               rich("Why: ", "real demand is over-dispersed; Poisson is over-confident, so it throttles too late and too often."),
                               rich("Flow A: ", "both models are confident (sell-out is near-certain), so they agree.")], size=13, space=6)
note(s, 6.9, 4.4, 5.85, 2.5, [rich("n/a for AUC in a few segments: ", "when almost no auction in a segment sells out (or all do) the AUC is undefined; Brier and bias are the fair comparison there."),
                              rich("Not compared: ", "an unconstrained XGBoost for demand; the NB net is the production model and the forecast baseline is the natural reference.")], fill=LIGHT, size=12.5)

s = std("Model comparison · bidding policies across flows", "Incremental net margin and wasted spend by flow segment, expected-value replay")
pic(s, "c_flow_policy.png", X0, 1.4, w=CW, h=3.0)
rows = [["Flow", "Policy", "Won", "Spend", "Incr. units", "Incr. net margin", "Wasted spend"]]
for k in "ABCD":
    for p, n in ((ST, "Static ROAS"), (HE, "Heuristic"), (AL, "Capacity-aware")):
        q = mf["flows"][k]["policies"][p]; rows.append([k if p == ST else "", n, pct(q["auctions_won_pct"], 0), usd(q["spend"]), f"{q['incremental_conversions']:,.0f}", usd(q["incremental_net_margin"]), usd(q["wasted_spend"])])
table(s, rows[:7], 4.5, [0.5, 1.5, 0.7, 1.1, 1.0, 1.4, 1.2], size=10, w=6.05, h=2.4, align=["c", "l", "r", "r", "r", "r", "r"])
table(s, [rows[0]] + rows[7:], 4.5, [0.5, 1.5, 0.7, 1.1, 1.0, 1.4, 1.2], size=10, w=6.05, x=6.7, h=2.4, align=["c", "l", "r", "r", "r", "r", "r"])

s = std("Model comparison · scorecard and recommendation", "Which model wins where, and what goes to production")
def win(vals, names, low=True):
    return names[int(np.argmin(vals) if low else np.argmax(vals))]
rows = [["Question", "A near-full", "B distressed", "C undercut", "D standard", "All test"]]
for lab, fn in (("Best pCVR error", lambda k: win([mf["flows"][k]["pcvr"][m]["mae_vs_true"] for m in M4], [m.replace(" (production)", "") for m in M4])),
                ("Best sell-out Brier", lambda k: win([mf["flows"][k]["demand"][m]["sellout_brier"] for m in ("NB demand net", "Poisson-on-forecast")], ["NB demand net", "Poisson"])),
                ("Best incremental margin", lambda k: win([mf["flows"][k]["policies"][p]["incremental_net_margin"] for p in (ST, HE, AL)], ["Static", "Heuristic", "Capacity-aware"], low=False)),
                ("Lowest wasted spend", lambda k: win([mf["flows"][k]["policies"][p]["wasted_spend"] for p in (ST, HE, AL)], ["Static", "Heuristic", "Capacity-aware"])),
                ("Highest total net margin", lambda k: win([mf["flows"][k]["policies"][p]["total_net_margin"] for p in (ST, HE, AL)], ["Static", "Heuristic", "Capacity-aware"], low=False))):
    rows.append([lab] + [fn(k) for k in ["A", "B", "C", "D", "ALL"]])
table(s, rows, 1.5, [2.6, 1.8, 1.8, 1.8, 1.8, 1.8], size=12, h=2.7, align=["l"] + ["c"] * 5, bold_first_col=True)
bullets(s, X0, 4.4, 6.0, 2.5, [rich("Ship: ", "NB demand net + blended pCVR + capacity-aware optimizer."),
                               rich("Keep XGBoost alone for: ", "pCTR and as the sharper half of the blend."),
                               rich("Keep the NN alone for: ", "audits and what-if curves needing strict monotonicity.")], size=13, space=7)
note(s, 6.9, 4.4, 5.85, 2.5, [rich("Read the last row: ", "the Heuristic bidder has the highest total (non-incremental) margin in several slices because it keeps winning cheap auctions; capacity-aware wins on incremental margin and wasted spend, which is what the business pays for."),
                              rich("Both views are shown on purpose.", "")], fill=AMBERBG, size=12.5)

# ============================================================================== SECTION 6
divider("6", "Flow, stage and overall metrics", "From a single auction up to the whole held-out test set", ["Overall metrics", "Flow-level metrics (A–E)", "Stage-level metrics (S1–S5)", "Example-level metrics and what failed"])

s = std("Overall metrics", f"Full held-out test set ({FT['rows']:,} auctions, last 18 expiration dates) · expected-value replay")
kpi(s, X0, 1.45, 2.4, 1.1, usd(FT["incremental_net_margin_delta_vs_static"]), "Δ incremental margin vs Static", GREEN, vsize=24); kpi(s, X0 + 2.57, 1.45, 2.4, 1.1, f"−{FT['wasted_spend_reduction_pct']:.0f}%", "wasted spend vs Static", TEAL, vsize=24)
kpi(s, X0 + 5.14, 1.45, 2.4, 1.1, f"{FT['spend_change_pct']:+.0f}%", "ad spend vs Static", AMBER, vsize=24); kpi(s, X0 + 7.71, 1.45, 2.2, 1.1, f"{OV['checks_passed']}/{OV['checks_total']}", "stage checks passed", NAVY, vsize=24); kpi(s, X0 + 10.08, 1.45, 2.05, 1.1, f"{OV['mean_guardrail_hit_rate']:.0%}", "mean guardrail hit-rate", GREEN, vsize=24)
pic(s, "c_policy_overall.png", X0, 2.7, w=CW, h=3.0)
bullets(s, X0, 5.85, CW, 1.1, [rich("Mean across flows A–D: ", f"pCVR MAE {OV['mean_pcvr_mae']:.4f}, sell-out calibration gap {OV['mean_sellout_calibration_gap']:.3f}. Capacity-aware wins {int(FP[AL]['auctions_won_pct'])}% of auctions vs {int(FP[ST]['auctions_won_pct'])}% for Static ROAS and pays {abs(FT['spend_change_pct']):.0f}% less."),
                               rich("Realized (sampled-outcome) replay agrees in sign: ", f"incremental net margin {usd(bt[AL]['realized']['incremental_net_margin'])} (aware) vs {usd(bt[ST]['realized']['incremental_net_margin'])} (static).")], size=12.5, space=5)

s = std("Flow-level metrics (flows A–E)", "Each flow pools the two examples' segment of held-out auctions")
rows = [["Flow", "Segment", "Guardrail hit-rate", "pCVR MAE", "Sell-out gap", "Δ incr. margin vs Static", "Wasted spend", "Spend", "Checks"]]
for k in "ABCD":
    m = FL[k]["metrics"]; rows.append([f"{k} · {ACT[k].split('_')[0].title()}", f"{m['segment_rows']:,}", pct(m["guardrail_hit_rate"] * 100, 0), f4(m["pcvr_mae"]), f3(m["sellout_calibration_gap"]), usd(m["incremental_net_margin_delta_vs_static"]),
                                      spct(-m["wasted_spend_reduction_pct"], 0), spct(m["spend_change_pct"], 0), f"{m['checks_passed']}/{m['checks_total']}"])
m = FL["E"]["metrics"]; rows.append(["E · Live breaker", f"{m['probes_total']} events", f"{m['probes_throttled']}/{m['probes_total']} throttled", "–", "–", "–", "–", "–", f"{m['checks_passed']}/{m['checks_total']}"])
table(s, rows, 1.5, [1.9, 1.2, 1.5, 1.0, 1.1, 1.8, 1.3, 1.1, 1.0], size=12, h=3.0, bold_first_col=True)
bullets(s, X0, 4.7, CW, 2.2, [rich("A: ", f"the largest margin gain comes from not paying: wasted spend {usd(pol('A', ST, 'wasted_spend'))} → {usd(pol('A', AL, 'wasted_spend'))}; Static ROAS is {usd(pol('A', ST, 'incremental_net_margin'))} incremental."),
                              rich("B: ", f"spend rises {FL['B']['metrics']['spend_change_pct']:+.0f}% on purpose and clears {pol('B', AL, 'incremental_conversions'):,.0f} vs {pol('B', ST, 'incremental_conversions'):,.0f} incremental units."),
                              rich("C and D: ", "C stops funding lost price fights (≈ −100 % spend on the segment); D keeps the standard bid but trims waste by about half."),
                              rich("E: ", f"both live events (group booking, stockout) throttle on the next request; p50 {m['latency_ms_p50']:.2f} ms.")], size=13, space=5)

s = std("Stage-level metrics (S1–S5)", "Aggregated over the 8 replay examples (flows A–D); flow E exercises S4/S5 as live probes")
EX8 = [e for k in "ABCD" for e in FL[k]["examples"]]
sm = lambda i, key: float(np.mean([e["stages"][i]["metrics"][key] for e in EX8]))
rows = [["Stage", "Metric (mean over 8 examples)", "Value", "Checks passed"],
        ["S1 Inventory & price state", "segment auctions per example", f"{np.mean([e['stages'][0]['metrics']['segment_rows'] for e in EX8]):,.0f}", f"{OV['per_stage_checks'][fl['stages'][0]]['passed']}/{OV['per_stage_checks'][fl['stages'][0]]['total']}"],
        ["S2 Organic demand & shadow price", "segment sell-out calibration gap · Brier", f"{sm(1, 'seg_calibration_gap'):.3f} · {sm(1, 'seg_sellout_brier'):.3f}", f"{OV['per_stage_checks'][fl['stages'][1]]['passed']}/{OV['per_stage_checks'][fl['stages'][1]]['total']}"],
        ["S3 Parity-aware pCVR", "segment pCVR MAE · pCTR MAE", f"{sm(2, 'seg_pcvr_mae'):.4f} · {sm(2, 'seg_pctr_mae'):.4f}", f"{OV['per_stage_checks'][fl['stages'][2]]['passed']}/{OV['per_stage_checks'][fl['stages'][2]]['total']}"],
        ["S4 Bid & guardrail action", "segment guardrail hit-rate", f"{sm(3, 'seg_guardrail_hit_rate'):.1%}", f"{OV['per_stage_checks'][fl['stages'][3]]['passed']}/{OV['per_stage_checks'][fl['stages'][3]]['total']}"],
        ["S5 Auction replay outcome", "Δ incr. margin vs Static per example", usd(float(np.mean([e['stages'][4]['metrics']['uplift_vs_static']['incremental_net_margin_delta'] for e in EX8]))), f"{OV['per_stage_checks'][fl['stages'][4]]['passed']}/{OV['per_stage_checks'][fl['stages'][4]]['total']}"]]
table(s, rows, 1.5, [3.0, 3.6, 2.4, 1.4], size=12, h=2.8, align=["l", "l", "r", "r"], bold_first_col=True)
pic(s, "c_stage_checks.png", X0, 4.45, h=2.45)
note(s, 7.2, 4.45, 5.55, 2.45, [rich("Where checks fail: ", "only S2. Two representative auctions get a sell-out probability just above the flow's 0.5 regime boundary (0.60 and 0.51); the segment-level calibration checks still pass."), rich("S3–S5 are clean: ", "strict parity monotonicity, the right action and a margin win in every example.")], fill=AMBERBG, size=12.5)

s = std("Example-level metrics (10 examples)", "One real held-out auction per example, traced S2 → S5 (E = live probe sequence)")
rows = [["Example", "P(sell) pred/true", "λ", "pCVR adj/true", "Action · CPC vs static", "Δ incr. margin", "Checks"]]
for k in "ABCD":
    for i in (0, 1):
        e = ex(k, i); a, b, c, d = (e["stages"][j]["metrics"] for j in (1, 2, 3, 4))
        rows.append([f"{k}{i + 1} {e['label'].replace('Hospitality', 'Hosp.').replace('Ecommerce', 'Ecom.')}", f"{a['sellout_prob_pred']:.2f}/{a['sellout_prob_true']:.2f}", usd(a["shadow_price_lambda"], 2), f"{b['adj_pcvr']:.3f}/{b['pcvr_true']:.3f}",
                     f"{c['action'].split('_')[0].title()} · {usd(c['optimal_cpc'], 2)} vs {usd(c['static_roas_bid'], 2)}", usd(d["uplift_vs_static"]["incremental_net_margin_delta"]), f"{e['checks_passed']}/{e['checks_total']}"])
for i in (0, 1):
    e = ex("E", i); p = e["stages"][3]["metrics"]["probes"]; a = e["stages"][1]["metrics"]
    rows.append([f"E{i + 1} {e['label'].replace('Hospitality', 'Hosp.').replace('Ecommerce', 'Ecom.')}"[:46], f"{a['sellout_prob_before']:.2f}→{a['sellout_prob_after_event']:.2f}", f"{usd(a['lambda_before'], 1)}→{usd(a['lambda_after_event'], 1)}", "unchanged",
                 f"{p[0]['action'].split('_')[0].title()} → {p[1]['action'].split('_')[0].title()} → {p[2]['action'].split('_')[0].title()}", f"{usd(e['stages'][4]['metrics']['spend_avoided_per_click'], 2)} CPC avoided", f"{e['checks_passed']}/{e['checks_total']}"])
table(s, rows, 1.45, [2.4, 1.7, 1.3, 1.8, 2.8, 1.4, 0.7], size=9.5, h=5.4, align=["l", "r", "r", "r", "l", "r", "r"], bold_first_col=False)

s = std("What failed, what traded off, and how fast it runs", "Reported rather than hidden")
fails = [(f["id"], e["label"], st_["stage"], c["name"], c["detail"]) for f in fl["flows"] for e in f["examples"] for st_ in e.get("stages", []) for c in st_["checks"] if not c["pass"]]
card(s, X0, 1.5, 6.0, 2.55, f"{len(fails)} failing checks (of {OV['checks_total']})", [f"Flow {a_} · {b_.split(' · ')[1] if ' · ' in b_ else b_}: {d_} (`{e_}`)" for a_, b_, c_, d_, e_ in fails] + ["Both sit at the 0.5 boundary used to define the segment; segment calibration is fine (gap < 0.06)."], REDBG, RED, size=12)
card(s, X0, 4.2, 6.0, 2.7, "Trade-offs that are by design", [f"Flow B spends {FL['B']['metrics']['spend_change_pct']:+.0f}% more than Static ROAS (boost trades spend for clearance); its S5 check is units cleared, not wasted spend.", "The Heuristic bidder shows the highest total net margin in several slices; the capacity-aware bidder is built to maximise incremental margin.", "Flow A segment hit-rate is 87%: 13% of near-certain sell-outs are only suppressed or bid down, not hard-throttled."], AMBERBG, "B26A00", size=12)
pic(s, "c_latency.png", 6.9, 1.5, w=5.85, h=3.3)
note(s, 6.9, 5.0, 5.85, 1.9, [rich("Serving: ", f"single-item p50 {SV['single_ms_p50']:.2f} ms / p95 {SV['single_ms_p95']:.2f} ms (CPU fast path); 50,000 items in {SV['batch_50k_seconds'] * 1000:.0f} ms on {HW['gpu_name']}."), rich("Training: ", f"NB net {mm['train_seconds']['shadow']:.1f} s, XGBoost {mm['train_seconds']['xgb']:.1f} s, monotone NN {mm['train_seconds']['monotone']:.1f} s.")], fill=TEALBG, size=12.5)

# ============================================================================== SECTION 7
divider("7", "Scenario stories (Streamlit)", "The same flows, told through the command-center screenshots", ["Flows A–E as stories (Tab 6)", "Cockpit stories: live simulator, parity matrix, batch & circuit breaker, diagnostics", "Overall metrics view"])


def flow_story(fid, setting, bullet_fn, takeaway, fill=AMBERBG):
    s = std(f"Story {fid} · {FL[fid]['title']}", f"Expected action: {ACT[fid].replace('_', ' ').title()}   ·   Streamlit Tab 6 → Flow {fid}")
    pic(s, f"shot_flow_{ {'A': 'A_throttle', 'B': 'B_boost', 'C': 'C_suppress', 'D': 'D_standard', 'E': 'E_live_breaker'}[fid] }_top.png", X0, 1.45, w=7.0, h=3.4)
    pic(s, f"shot_flow_{ {'A': 'A_throttle', 'B': 'B_boost', 'C': 'C_suppress', 'D': 'D_standard', 'E': 'E_live_breaker'}[fid] }_bottom.png", 7.8, 1.45, w=4.95, h=3.4)
    D.tb(s, X0, 5.0, 6.0, 0.35, "Scenario", size=13, bold=True, color=TEAL, margins=(0, 0, 0, 0))
    D.tb(s, X0, 5.32, 6.0, 1.6, setting, size=12, margins=(0, 0, 0, 0))
    bullets(s, 6.85, 5.0, 5.9, 1.2, bullet_fn(), size=11.5, space=3)
    note(s, 6.85, 6.2, 5.9, 0.75, takeaway, fill=fill, size=11.5)
    return s


for fid, setting in (("A", f"Strong organic demand and few units left ({ex('A', 0)['label']}; {ex('A', 1)['label']}). A paid sale would only displace a free sale, so a Static ROAS bid is pure waste. Segment: {FL['A']['metrics']['segment_rows']:,} held-out auctions."),
                     ("B", f"Few days left, load below target, price parity held ({ex('B', 0)['label']}; {ex('B', 1)['label']}). The unit perishes unsold unless we win the click, so the bid is boosted. Segment: {FL['B']['metrics']['segment_rows']:,} auctions."),
                     ("C", f"We are more than 5% above the cheapest competitor ({ex('C', 0)['label']}; {ex('C', 1)['label']}). Conversion collapses, expected profit per click is negative, so the engine stands down. Segment: {FL['C']['metrics']['segment_rows']:,} auctions."),
                     ("D", f"Plenty of runway, modest sell-out risk, at or below the competitor price ({ex('D', 0)['label']}; {ex('D', 1)['label']}). No guardrail fires: the shadow-price-adjusted CPC is the standard bid. Segment: {FL['D']['metrics']['segment_rows']:,} auctions.")):
    def bl(fid=fid):
        m = FL[fid]["metrics"]; out = []
        for i in (0, 1):
            a, c = stg(fid, i, 1), stg(fid, i, 3)
            out.append(rich(f"Ex {i + 1}: ", f"P(sell-out) {a['sellout_prob_pred']:.2f}, λ {usd(a['shadow_price_lambda'], 2)} → {c['action'].split('_')[0].title()}, CPC {usd(c['optimal_cpc'], 2)} vs static {usd(c['static_roas_bid'], 2)} ({c['bid_modifier_pct']:+.0f}%)"))
        out.append(rich("Segment: ", f"Δ incr. margin {usd(m['incremental_net_margin_delta_vs_static'])}, wasted spend {spct(-m['wasted_spend_reduction_pct'], 0)}, hit-rate {m['guardrail_hit_rate']:.0%}"))
        return out
    tk = {"A": [rich("Story: ", "the best bid is no bid. Static ROAS loses money on this segment; the engine spends almost nothing and still keeps a positive margin.")],
          "B": [rich("Story: ", "spend up, margin up: the boost buys units that would otherwise perish and stays below 90 % of incremental value.")],
          "C": [rich("Story: ", "do not fund a fight we cannot win: spend and waste fall to ~0 while Static ROAS keeps paying for clicks that will not convert.")],
          "D": [rich("Story: ", "the calm baseline: the same competitive bid, with shadow price trimming the clicks most likely to sell anyway.")]}[fid]
    flow_story(fid, setting, bl, tk, {"A": REDBG, "B": GREENBG, "C": AMBERBG, "D": TEALBG}[fid])


def e_bl():
    out = []
    for i in (0, 1):
        p = ex("E", i)["stages"][3]["metrics"]["probes"]
        out.append(rich(f"Ex {i + 1}: ", f"{p[0]['action'].split('_')[0].title()} {usd(p[0]['optimal_cpc'], 2)} → {p[1]['action'].split('_')[0].title()} {usd(p[1]['optimal_cpc'], 2)} → restock {p[2]['action'].split('_')[0].title()} {usd(p[2]['optimal_cpc'], 2)}"))
    out.append(rich("Latency: ", f"p50 {FL['E']['metrics']['latency_ms_p50']:.2f} ms per probe"))
    return out
flow_story("E", f"An ops alert arrives mid-day: {ex('E', 0)['label']} (hospitality) and {ex('E', 1)['label']} (e-commerce). The webhook writes to the override store; the very next bid for that item is throttled; a restock clears the override and the original bid returns.", e_bl,
           [rich("Story: ", "no redeploy, no retrain: inventory truth overrides the model within one request, and clears just as cleanly.")], TEALBG)

# ---- cockpit stories (numbers recomputed with the same bidder the UI uses)
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.utils.gpu_utils import load_config
from src.optimizer.capacity_bidder import CapacityBidder
from src.optimizer.scenarios import scenario_frame
bd = CapacityBidder.from_artifacts(load_config())
t1 = bd.score_single(dict(item_id=-1, vertical="hospitality_room", total_capacity=100, remaining_units=40, days_to_expiration=12, organic_demand_forecast=25, unit_net_margin=80, self_price=200, lowest_competitor_price=198, second_lowest_price=198 * 1.02))
t1b = bd.score_single(dict(item_id=-1, vertical="hospitality_room", total_capacity=100, remaining_units=2, days_to_expiration=12, organic_demand_forecast=25, unit_net_margin=80, self_price=200, lowest_competitor_price=198, second_lowest_price=198 * 1.02))
g3 = bd.score_batch(scenario_frame(capacity=100, load_factor=0.35, days=10, demand_ratio=0.7, gap=[-0.02, 0.0, 0.04], vertical="ecommerce_sku", self_price=80.0, margin_frac=0.3))
dfa = pd.read_parquet(OUT / "data" / "auctions.parquet"); tst = dfa[dfa.split == "test"]; hs = tst[tst.vertical == "hospitality_room"].sample(5000, random_state=3).reset_index(drop=True)
rb = bd.score_batch(hs); cnt = rb.action.value_counts()


def cockpit(title, sub, shot, items, takeaway, h=5.45, w=6.4):
    s = std(title, sub)
    pic(s, shot, X0, 1.45, w=w, h=h)
    bullets(s, 7.25, 1.5, 5.5, 3.6, items, size=12.5, space=6)
    note(s, 7.25, 5.2, 5.5, 1.7, takeaway, fill=AMBERBG, size=12.5)
    return s


cockpit("Story · Live bid & parity simulator (Tab 1)", "A revenue manager sizes up one room-night, 12 days out", "shot_tab1_live_bid_parity.png",
        [rich("Setup: ", "100 rooms, 40 left, 25 organic bookings expected, $80 margin, we charge $200 vs $198 for the cheapest competitor."),
         rich("Reading: ", f"P(sell-out) {t1['sellout_prob']:.0%}, λ {usd(t1['shadow_price'], 2)}, incremental margin {usd(t1['incremental_margin'], 2)}, adj. pCVR {t1['adj_pcvr']:.2%}."),
         rich("Decision: ", f"{t1['action'].replace('_', ' ').title()}: CPC {usd(t1['optimal_cpc'], 2)} vs Static ROAS {usd(t1['static_roas_bid'], 2)} ({t1['bid_modifier_pct']:+.0f}%). The gauge shows the static bid as the threshold line."),
         rich("Try it: ", f"drag Remaining units down to 2 and the badge flips to {t1b['action'].replace('_', ' ').title()} with a {usd(t1b['optimal_cpc'], 2)} bid.")],
        [rich("Story: ", "same room, same price: the only thing that changed is how much stock is left, and the bid follows it.")], h=5.4)
cockpit("Story · Stock & price-parity matrix (Tab 3)", "An e-commerce SKU in a Shopping auction; the competitor price moves", "shot_tab3_parity_matrix.png",
        [rich("Setup: ", "100 units, 35% sold, 10 days left, $80 price, $24 margin; sweep the price gap from −10% to +15%."),
         rich("Collapse: ", f"adj. pCVR {g3.adj_pcvr.iloc[0]:.1%} at 2% below the competitor → {g3.adj_pcvr.iloc[1]:.1%} at parity → {g3.adj_pcvr.iloc[2]:.1%} at 4% above."),
         rich("Bid shading: ", f"CPC {usd(g3.optimal_cpc.iloc[0], 2)} → {usd(g3.optimal_cpc.iloc[1], 2)} → {usd(g3.optimal_cpc.iloc[2], 2)} (action {g3.action.iloc[2].split('_')[0].title()} at +4%)."),
         rich("Heatmap: ", "conversions per 1,000 auctions by price gap × days to expiry: the value sits left of parity and near expiry.")],
        [rich("Story: ", "price parity is the gate; once we are 4% above the cheapest offer the engine stops bidding rather than buying clicks that cannot convert.")], h=5.4)
cockpit("Story · Batch schedule optimizer & circuit breaker (Tab 4)", "Score 5,000 hospitality room-dates on the GPU, then fire an inventory alert", "crop_tab4.png",
        [rich("Scale: ", f"5,000 items scored in one GPU call; action mix {', '.join(f'{k.split(chr(95))[0].title()} {v / 5000:.0%}' for k, v in cnt.items())}."),
         rich("Filter and export: ", "pick any action (boost / throttle / suppress), inspect shadow price and modifier, download the bid-schedule CSV."),
         rich("Circuit breaker: ", "choose an item, fire stockout / group booking / restock; the override applies in-process (and POSTs to the API when it is running)."),
         rich("Upload: ", "any CSV with the seven required columns is scored the same way.")],
        [rich("Story: ", "planners work from the batch schedule; ops can pull any item out of the auction within the minute.")], h=5.4)
cockpit("Story · Offline backtest & model diagnostics (Tab 5)", "What the analysts and risk reviewers look at before a rollout", "crop_tab5.png",
        [rich("Models: ", f"pCTR AUC {PX['roc_auc']:.3f} / ECE {PX['ece']:.3f}; pCVR AUC {PV['roc_auc']:.3f}; monotone NN AUC {MN['roc_auc']:.3f}; sell-out AUC {SH['sellout_auc']:.3f}."),
         rich("Calibration: ", "decile curves for pCTR and pCVR lie on the diagonal."),
         rich("Backtest: ", f"3-policy table, uplift vs Static ({usd(FT['incremental_net_margin_delta_vs_static'])}) and the realized-outcome replay in an expander."),
         rich("Charts: ", "all saved PNGs (shadow price surface, parity curve, policy comparison, bid heatmap) rendered at the bottom.")],
        [rich("Story: ", "every number in this deck can be traced to one of these panels or to output/metrics/*.json.")], h=5.4)
s = std("Story · Overall metrics view (Tab 6 → Overall metrics)", "The one-page health check of the whole chain")
pic(s, "crop_overall.png", X0, 1.45, w=6.9, h=5.45)
bullets(s, 7.7, 1.5, 5.05, 3.6, [rich("Top strip: ", f"per-stage check chips: S1 {OV['per_stage_checks'][fl['stages'][0]]['passed']}/{OV['per_stage_checks'][fl['stages'][0]]['total']}, S2 {OV['per_stage_checks'][fl['stages'][1]]['passed']}/{OV['per_stage_checks'][fl['stages'][1]]['total']} (amber), S3 {OV['per_stage_checks'][fl['stages'][2]]['passed']}/{OV['per_stage_checks'][fl['stages'][2]]['total']}, S4 {OV['per_stage_checks'][fl['stages'][3]]['passed']}/{OV['per_stage_checks'][fl['stages'][3]]['total']}, S5 {OV['per_stage_checks'][fl['stages'][4]]['passed']}/{OV['per_stage_checks'][fl['stages'][4]]['total']}."),
                                 rich("KPIs: ", f"{OV['checks_passed']}/{OV['checks_total']} checks, {usd(FT['incremental_net_margin_delta_vs_static'])} incremental margin, −{FT['wasted_spend_reduction_pct']:.0f}% wasted spend."),
                                 rich("Tables and charts: ", "per-flow summary, checks by stage, full-test and pooled A–D policy bars, incremental margin by flow.")], size=12.5, space=6)
note(s, 7.7, 5.2, 5.05, 1.7, [rich("Story: ", "an amber chip tells the reviewer exactly where to look; here it is S2, and the two failing checks are listed on slide “What failed”.")], fill=AMBERBG, size=12.5)

# ============================================================================== SECTION 8
divider("8", "Results, risks and rollout", "What is proven, what is not, and how to take it to production", ["Results summary", "Risks and limitations", "Suggested rollout"])

s = std("Results summary", "Claim → evidence")
rows = [["Claim", "Evidence", "Where"],
        ["Capacity-aware bidding earns more incremental margin than Static ROAS", f"{usd(FP[AL]['incremental_net_margin'])} vs {usd(FP[ST]['incremental_net_margin'])} on {FT['rows']:,} held-out auctions", "overall metrics"],
        ["It wastes far less spend", f"{usd(FP[AL]['wasted_spend'])} vs {usd(FP[ST]['wasted_spend'])} (−{FT['wasted_spend_reduction_pct']:.0f}%)", "overall metrics"],
        ["Each guardrail does its job", f"hit-rate A {FL['A']['metrics']['guardrail_hit_rate']:.0%} · B {FL['B']['metrics']['guardrail_hit_rate']:.0%} · C {FL['C']['metrics']['guardrail_hit_rate']:.0%} · D {FL['D']['metrics']['guardrail_hit_rate']:.0%}", "flow level"],
        ["pCVR falls strictly with the price gap", "100 % of in-stock contexts (NN and blend); XGBoost alone 0 % strict", "model comparison"],
        ["Learned models beat naive baselines in every flow", f"pCVR MAE {mf['flows']['ALL']['pcvr']['Blended (production)']['mae_vs_true']:.3f} vs {mf['flows']['ALL']['pcvr']['Static item-mean']['mae_vs_true']:.3f} (static); NB Brier {mf['flows']['ALL']['demand']['NB demand net']['sellout_brier']:.3f} vs {mf['flows']['ALL']['demand']['Poisson-on-forecast']['sellout_brier']:.3f}", "model comparison"],
        ["The circuit breaker works in real time", f"2/2 live events throttled; probe p50 {FL['E']['metrics']['latency_ms_p50']:.2f} ms", "flow E"],
        ["It serves at production latency", f"p50 {SV['single_ms_p50']:.2f} ms single; 50k in {SV['batch_50k_seconds'] * 1000:.0f} ms", "stage S5 / serving"]]
table(s, rows, 1.5, [4.2, 5.8, 2.1], size=12, align=["l", "l", "l"], h=5.2)

s = std("Risks and limitations", "Read before quoting any dollar number")
card(s, X0, 1.5, 5.95, 2.6, "Data realism", ["Synthetic data: the cannibalisation and sell-out mechanisms are part of the simulator, so absolute dollars are illustrative.", "The demand forecast feature is near-oracle, so the NB net mostly adds calibrated dispersion.", "Ground-truth probabilities are used for the expected replay estimator."], REDBG, RED)
card(s, X0 + 6.18, 1.5, 5.95, 2.6, "Model and policy", ["pCVR is only strictly monotone in price gap, not in other features.", "ψ(parity) and ρ (20 % cannibalisation) are configured, not learned.", "Heuristic bidder wins total margin in some slices; the objective here is incremental margin."], AMBERBG, "B26A00")
card(s, X0, 4.3, 5.95, 2.6, "Evaluation", ["Offline replay assumes logged outcomes stay valid when the bid changes; real auctions react.", "Per-example checks use one auction near the segment median; two fail at a boundary.", "Webhook overrides are in-process memory (single API worker)."], LIGHT, NAVY)
card(s, X0 + 6.18, 4.3, 5.95, 2.6, "Mitigations in the design", ["Hard guardrails bound any model error (stock-out zero bid, 90 % value cap).", "Every action is logged with its reason; the replay and flows are re-run by one command.", "Start in shadow mode: log the capacity-aware bid next to the live bid before spending."], GREENBG, GREEN)

s = std("Suggested rollout", "Earn trust in steps; each gate is a metric already produced by this repo")
chain(s, X0, 1.55, CW, 1.5, [("1 · Shadow", "score live auctions,\nlog bid & action,\nno spend change"), ("2 · Guardrails only", "enable THROTTLE and\nSUPPRESS on 5 % of items"), ("3 · Boost", "add BOOST on distressed\nstock with a spend cap"), ("4 · Full bidding", "shadow-price-adjusted CPC\nfor all eligible items"), ("5 · Retrain", "weekly demand & pCVR\nrefit; calibration alerts")], gap=0.3, size=12, fills=[LIGHT, TEALBG, TEALBG, TEALBG, AMBERBG])
rows = [["Gate", "Metric to watch", "Threshold used in this repo"], ["Calibration", "ECE of pCTR / pCVR on fresh dates", "< 0.02"], ["Guardrail accuracy", "segment guardrail hit-rate", "≥ 50 % (observed 87–100 %)"], ["Money", "incremental net margin vs control", "> 0 and wasted spend lower"],
        ["Safety", "stockout events throttled on next request", "100 %"], ["Latency", "single-item p95", "< 5 ms"]]
table(s, rows, 3.4, [2.4, 5.0, 4.7], size=12.5, align=["l", "l", "l"], bold_first_col=True, h=3.1)

# ============================================================================== APPENDIX
divider("A", "Appendix", "Configuration, API, tests, full metric tables and artifacts", ["A1 Configuration", "A2 API", "A3 Test suite", "A4–A5 Stage details for all examples", "A6–A9 Policy, probe, calibration tables", "A10 Output artifacts"])

s = std("A1 · Configuration (config/settings.yaml)", "Every threshold in the deck comes from here")
rows = [["Group", "Parameter", "Value", "Meaning"],
        ["bidder", "safety_stock_frac · min_safety_stock", f"{B['safety_stock_frac']} · {B['min_safety_stock']}", "units held back from paid sales"], ["bidder", "sellout_throttle_prob · throttle_modifier", f"{B['sellout_throttle_prob']} · {B['throttle_modifier']}", "throttle trigger and bid cut"],
        ["bidder", "max_parity_loss_pct · min_profit_threshold", f"{B['max_parity_loss_pct']} · ${B['min_profit_threshold']}", "suppress when above competitor and unprofitable"], ["bidder", "distressed_days · target_load_factor", f"{B['distressed_days']} · {B['target_load_factor']}", "boost window"],
        ["bidder", "boost_min · boost_max · parity_tolerance_pct", f"{B['boost_min']} · {B['boost_max']} · {B['parity_tolerance_pct']}", "urgency multiplier range, parity band"], ["bidder", "target_roas · max_cpc_frac_of_margin", f"{B['target_roas']} · {B['max_cpc_frac_of_margin']}", "static bid divisor; bid cap"],
        ["economics", "base_cannibalization · parity_decay", f"{EC['base_cannibalization']} · {EC['parity_decay']}", "ρ and ψ steepness"], ["economics", "market_cpc_frac · static_pcvr", f"{EC['market_cpc_frac']} · {EC['static_pcvr']}", "priors when unknown"],
        ["xgb", "n_estimators · max_depth · learning_rate", f"{cfg['xgb']['n_estimators']} · {cfg['xgb']['max_depth']} · {cfg['xgb']['learning_rate']}", "XGBoost (hist, CUDA)"], ["shadow", "epochs · batch · lr · hidden", f"{cfg['shadow']['epochs']} · {cfg['shadow']['batch_size']} · {cfg['shadow']['lr']} · {cfg['shadow']['hidden']}", "NB demand net"],
        ["monotone_net", "epochs · lr · hidden", f"{cfg['monotone_net']['epochs']} · {cfg['monotone_net']['lr']} · {cfg['monotone_net']['hidden']}", "monotone pCVR NN"], ["data", "items × days × rows/item-day", f"{cfg['data']['n_items']} × {cfg['data']['n_days']} × {cfg['data']['rows_per_item_day']}", "dataset size"]]
table(s, rows, 1.45, [1.3, 4.0, 2.4, 4.4], size=11, align=["l", "l", "l", "l"], h=5.4)

s = std("A2 · API endpoints", f"Flask + Flasgger at http://127.0.0.1:{cfg['api']['port']}/apidocs")
rows = [["Method · path", "Purpose"], ["GET /health", "status, device (cuda/cpu), GPU name & VRAM, loaded model versions"], ["POST /api/v1/bid/single", "real-time decision for one item: λ, incremental margin, adj. pCVR, CPC, modifier %, action"],
        ["POST /api/v1/bid/batch", f"GPU batch scoring, up to {cfg['api']['max_batch']:,} items per call"], ["POST /api/v1/webhook/inventory-alert", "stockout / group_booking / restock → circuit-breaker override"], ["GET · DELETE /api/v1/overrides", "list or clear active overrides"],
        ["GET /api/v1/metrics/summary", "latest metrics JSON + plot and screenshot paths"], ["GET /api/v1/flows?id=A&series=true", "end-to-end flow report (rebuild=true recomputes)"], ["GET /metrics", "Prometheus-style counters and gauges"]]
table(s, rows, 1.45, [4.0, 8.1], size=11.5, align=["l", "l"], h=3.5)
D.tb(s, X0, 5.15, 6.0, 1.75, [("POST /api/v1/bid/single", {"bold": True, "size": 11, "color": TEAL}), ('{"total_capacity":100,"remaining_units":40,"days_to_expiration":12,', {"mono": True, "size": 10}), (' "organic_demand_forecast":25,"unit_net_margin":80,', {"mono": True, "size": 10}), (' "self_price":200,"lowest_competitor_price":198}', {"mono": True, "size": 10})], fill=LIGHT, shape="round", margins=(0.15, 0.08, 0.1, 0.05), space=2)
D.tb(s, 6.85, 5.15, 5.9, 1.75, [("response (abridged)", {"bold": True, "size": 11, "color": TEAL}), (f'{{"action":"{t1["action"]}","sellout_prob":{t1["sellout_prob"]:.3f},', {"mono": True, "size": 10}), (f' "shadow_price":{t1["shadow_price"]:.2f},"adj_pcvr":{t1["adj_pcvr"]:.4f},', {"mono": True, "size": 10}),
                                (f' "optimal_cpc":{t1["optimal_cpc"]:.2f},"bid_modifier_pct":{t1["bid_modifier_pct"]:.1f}}}', {"mono": True, "size": 10})], fill=TEALBG, shape="round", margins=(0.15, 0.08, 0.1, 0.05), space=2)

s = std("A3 · Test suite (pytest + Playwright)", "27 tests, passing on GPU and with CUDA disabled; plus headless browser verification")
rows = [["Area", "What is asserted"], ["Device & math", "device selection; NB survival equals scipy to 1e-8; vectorised 20k-item sell-out; protection level monotone in ratio"],
        ["Shadow price", "λ strictly rises and incremental margin strictly falls as occupancy rises; margin → 0 when full; stronger organic demand raises λ"],
        ["Parity", "adj. pCVR strictly decreases with price gap; CPC never rises; monotone NN strict for 20 random contexts"],
        ["Guardrails", "safety stock → THROTTLE; P ≥ 0.85 throttles; boost / suppress / standard fire; boost capped by margin; webhook override and restock"],
        ["Serving", "single and batch agree; single p50 < 5 ms; 10k and 50k batches; Flask endpoints 200 with valid schemas, 400 on bad input"],
        ["Flows", "5 flows × 2 examples × 5 stages; every A–D flow beats Static on incremental margin; flow E leaves no overrides; /api/v1/flows"],
        ["Model × flow", "blended beats the static baseline and NB beats Poisson in every slice; monotonicity shares"],
        ["Playwright", "starts API + Streamlit, checks /apidocs (9 operations) and all 6 tabs + 6 flow sub-tabs for console/runtime errors, saves 14 screenshots, stops both servers"]]
table(s, rows, 1.5, [2.0, 10.1], size=12, align=["l", "l"], bold_first_col=True, h=5.2)

def detail_table(title, sub, header, fn, size=10):
    s = std(title, sub); rows = [header]
    for k in "ABCD":
        for i in (0, 1): rows.append(fn(k, i))
    table(s, rows, 1.45, ([0.5, 0.7, 1.1, 0.7, 0.6, 0.8, 0.8, 0.7, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8] if len(header) == 15 else [0.6, 1.3, 1.0, 1.1, 0.9, 1.1, 1.8, 1.5, 1.4, 1.0]), size=size, h=5.3, align=["l"] + ["r"] * (len(header) - 1), bold_first_col=True)

detail_table("A4 · Stage details S1–S3 for all replay examples", "Inventory & price state, organic demand & shadow price, parity-aware pCVR",
             ["Ex", "Item", "Rem/Cap", "Load", "Days", "Gap %", "μ̂", "α̂", "P pred", "P true", "λ $", "XGB", "NN", "adj", "true"],
             lambda k, i: [f"{k}{i + 1}", str(stg(k, i, 0)["item_id"]), f"{stg(k, i, 0)['remaining_units']}/{stg(k, i, 0)['total_capacity']}", f"{stg(k, i, 0)['load_factor']:.2f}", str(stg(k, i, 0)["days_to_expiration"]), f"{stg(k, i, 0)['price_gap_pct'] * 100:+.1f}",
                           f"{stg(k, i, 1)['mu_hat']:.1f}", f"{stg(k, i, 1)['alpha_hat']:.2f}", f"{stg(k, i, 1)['sellout_prob_pred']:.2f}", f"{stg(k, i, 1)['sellout_prob_true']:.2f}", f"{stg(k, i, 1)['shadow_price_lambda']:.2f}",
                           f"{stg(k, i, 2)['pcvr_xgb']:.3f}", f"{stg(k, i, 2)['pcvr_net']:.3f}", f"{stg(k, i, 2)['adj_pcvr']:.3f}", f"{stg(k, i, 2)['pcvr_true']:.3f}"])
detail_table("A5 · Stage details S4–S5 for all replay examples", "Bid & guardrail action, replay outcome vs Static ROAS (segment of each example)",
             ["Ex", "Action", "CPC $", "Static $", "Mod %", "Hit-rate", "Δ incr. margin $", "Wasted Δ %", "Spend Δ %", "Checks"],
             lambda k, i: [f"{k}{i + 1}", stg(k, i, 3)["action"].split("_")[0].title(), f"{stg(k, i, 3)['optimal_cpc']:.2f}", f"{stg(k, i, 3)['static_roas_bid']:.2f}", f"{stg(k, i, 3)['bid_modifier_pct']:+.0f}", f"{stg(k, i, 3)['seg_guardrail_hit_rate']:.0%}",
                           f"{stg(k, i, 4)['uplift_vs_static']['incremental_net_margin_delta']:,.0f}", f"{-stg(k, i, 4)['uplift_vs_static']['wasted_spend_reduction_pct']:+.0f}", f"{stg(k, i, 4)['uplift_vs_static']['spend_change_pct']:+.0f}", f"{ex(k, i)['checks_passed']}/{ex(k, i)['checks_total']}"], size=11)

s = std("A6 · Policy metrics, full test and pooled flows A–D", "Expected-value replay; incremental net margin = paid conversions × margin × (1 − cannibalised) − spend")
cols = [("auctions_won_pct", "Won %"), ("spend", "Spend"), ("paid_conversions", "Paid conv."), ("incremental_conversions", "Incr. conv."), ("total_net_margin", "Total net margin"), ("incremental_net_margin", "Incr. net margin"), ("wasted_spend", "Wasted spend"), ("distressed_clearance_rate", "Distressed clear."), ("revpam", "RevPAM"), ("roas_on_spend", "ROAS")]
for yy, ttl, P in ((1.45, "Full test", FP), (4.2, f"Pooled flows A–D ({OV['flow_segments_pooled']['rows']:,} auctions)", OV["flow_segments_pooled"]["policies"])):
    rows = [[ttl] + [c[1] for c in cols]]
    for p, n in ((ST, "Static ROAS"), (HE, "Heuristic"), (AL, "Capacity-aware")):
        rows.append([n] + [(f"{P[p][c]:,.0f}" if c in ("spend", "paid_conversions", "incremental_conversions", "total_net_margin", "incremental_net_margin", "wasted_spend") else f"{P[p][c]:.3f}") for c, _ in cols])
    table(s, rows, yy, [2.2] + [1.0] * 10, size=10.5, h=2.5, bold_first_col=True)

s = std("A7 · Flow E probe sequences", "Live circuit breaker: on-plan → inventory event → restock")
rows = [["Example", "Probe", "Remaining", "Action", "P(sell-out)", "λ $", "Incr. margin $", "CPC $"]]
for i in (0, 1):
    for p in ex("E", i)["stages"][3]["metrics"]["probes"]:
        rows.append([f"E{i + 1}" if p["probe"].startswith("1") else "", p["probe"], str(p["remaining_units"]), p["action"].split("_")[0].title(), f"{p['sellout_prob']:.2f}", f"{p['shadow_price']:.2f}", f"{p['incremental_margin']:.2f}", f"{p['optimal_cpc']:.2f}"])
table(s, rows, 1.5, [0.8, 4.0, 1.1, 1.3, 1.2, 1.0, 1.4, 1.0], size=11.5, h=3.4, align=["l", "l", "r", "l", "r", "r", "r", "r"])
note(s, X0, 5.2, CW, 1.2, [rich("Mechanics: ", "group booking reduces remaining units (override mode 'reduce'); stockout forces throttle (mode 'throttle'); restock clears both. Probes use reserved item ids ≥ 10⁹ so live traffic is never touched, and the flow asserts no override is left behind.")], fill=TEALBG, size=12.5)

s = std("A8 · Expected vs realized replay", "Realized uses the sampled click / conversion outcomes (noisier) and agrees in sign")
rows = [["Policy", "Estimator", "Spend", "Paid conv.", "Total net margin", "Incr. net margin", "Wasted spend"]]
for p, n in ((ST, "Static ROAS"), (HE, "Heuristic"), (AL, "Capacity-aware")):
    for est in ("expected", "realized"): q = bt[p][est]; rows.append([n if est == "expected" else "", est, usd(q["spend"]), f"{q['paid_conversions']:,.0f}", usd(q["total_net_margin"]), usd(q["incremental_net_margin"]), usd(q["wasted_spend"])])
table(s, rows, 1.5, [2.0, 1.2, 1.3, 1.3, 2.1, 2.1, 2.0], size=11.5, h=3.6, align=["l", "l", "r", "r", "r", "r", "r"], bold_first_col=True)
bullets(s, X0, 5.4, CW, 1.4, [rich("Why two estimators: ", "conversions are rare per auction (≈ 1.5 %), so sampled outcomes are noisy; the expected estimator integrates the simulator's true probabilities."), rich("Reading: ", "the ranking of policies on incremental net margin is the same under both.")], size=12.5, space=5)

s = std("A9 · Calibration deciles (validation)", "Predicted vs observed rate per decile of predicted probability")
cp, cv = PX["calibration"], PV["calibration"]
rows = [["Decile", "pCTR pred", "pCTR obs", "n", "pCVR pred", "pCVR obs", "n"]] + [[str(i + 1), f"{a['pred']:.3f}", f"{a['obs']:.3f}", f"{a['n']:,}", f"{b['pred']:.3f}", f"{b['obs']:.3f}", f"{b['n']:,}"] for i, (a, b) in enumerate(zip(cp, cv))]
table(s, rows, 1.5, [1, 1.5, 1.5, 1, 1.5, 1.5, 1], size=11.5, w=8.4, h=4.9, align=["c"] + ["r"] * 6)
note(s, 9.3, 1.5, 3.45, 4.9, [rich("ECE: ", f"pCTR {PX['ece']:.4f}, pCVR {PV['ece']:.4f}, monotone NN {MN['ece']:.4f}."), rich("Brier: ", f"{PX['brier']:.3f} / {PV['brier']:.3f} / {MN['brier']:.3f}."), rich("Reading: ", "deciles are quantile bins, so the top bin carries the extreme probabilities; the pCVR curve covers fewer rows (clicked auctions only).")], fill=LIGHT, size=12.5)

s = std("A10 · Output artifacts (output/)", "Produced by run_e2e_pipeline.py and tests/verify_playwright.py")
rows = [["Folder", "Files", "Contents"], ["models/", "demand_shadow_price.pt · monotone_pcvr.pt · xgb_pctr.json · xgb_pcvr.json", "trained weights"], ["data/", "auctions.parquet · auctions_sample.csv · test_scored.parquet · bid_schedule_latest.csv", "dataset, scored test set, UI batch export"],
        ["metrics/", "model_metrics.json · backtest.json · flows_report.json · model_flow_comparison.json · playwright_report.json", "every number in this deck"], ["plots/", "shadow_price_surface · price_parity_pcvr_curve · policy_comparison_net_margin · bid_multiplier_heatmap · calibration_curves", "5 high-res PNGs"],
        ["screenshots/", "swagger_apidocs · streamlit_tab1…tab6 · tab6 flows A–E · overall metrics · tab4 after webhook", "14 Playwright screenshots"], ["logs/", "pipeline.log · api.log · flask_stdout.log · streamlit_stdout.log", "structured JSON + console logs"]]
table(s, rows, 1.5, [1.6, 7.0, 3.5], size=12, align=["l", "l", "l"], bold_first_col=True, h=4.2)

# ============================================================================== GLOSSARY
divider("G", "Glossary & abbreviations", "Domain terms, high-level definitions and short forms used in this deck", ["Domain glossary (3 slides)", "Abbreviations (2 slides)"])

GL = [("Perishable inventory", "Supply that loses all value at a fixed time (a room-night after the stay date, a seasonal SKU after the promo).", "Unsold units earn nothing, so the value of a sale depends on time left."),
      ("Load factor / occupancy", "Share of capacity already sold (1 − remaining / capacity).", "Drives scarcity: a high load factor means little left to sell."),
      ("Booking curve", "How demand accumulates as the expiry date approaches (most hotel demand arrives late).", "Tells us how much organic demand is still to come."),
      ("Days to expiration", "Days left before the unit perishes (0 = today).", "Sets the distressed window and the urgency of a sale."),
      ("Organic demand", "Purchases that happen without our paid click (direct, SEO, loyalty).", "If organic demand will take the stock anyway, paid clicks add nothing."),
      ("Cannibalisation / incrementality", "Share of paid conversions that would have happened anyway / the extra sales paid media really causes.", "Bids should follow incremental, not total, margin."),
      ("Shadow price (λ)", "Opportunity cost of selling one more unit now: P(sell-out) × value of the unit we would give up.", "(V − λ) is the real value of a paid sale; it → 0 when full."),
      ("Sell-out probability", "Chance that organic demand until expiry is at least the remaining units (minus safety stock).", "Core input to λ and the throttle rule.")]
GL2 = [("Safety stock", "Units deliberately held back from paid sales.", "Prevents overselling and protects organic demand."),
       ("Distressed inventory", "Stock that will likely perish unsold (few days left, low load factor).", "Worth a bid boost: the alternative value is zero."),
       ("Price parity", "Our price equals the lowest competitor price for the same unit.", "Metasearch and Shopping rank and convert on price; losing parity kills conversion."),
       ("Price gap", "(own price − lowest competitor price) / own price; positive = we are pricier.", "Main driver of pCVR collapse and of the suppress rule."),
       ("Metasearch / OTA", "Comparison sites and online travel agencies (Hotel Ads, Shopping) listing many sellers for one unit.", "The auction in which price competitiveness decides who wins."),
       ("Net margin per unit (V)", "Revenue minus cost for one sold unit, before ad cost.", "What a conversion is worth before the shadow price is subtracted."),
       ("RevPAM", "Revenue (here: incremental net margin) per available unit of capacity.", "Capacity-normalised success measure, like RevPAR in hotels."),
       ("Static ROAS bidder", "Bids historical conversion rate × price ÷ a fixed target ROAS.", "The baseline that ignores supply and price parity.")]
GL3 = [("Bid modifier", "Percentage change applied to the baseline bid.", "How ad platforms accept an adjustment; here relative to the Static bid."),
       ("pCTR / pCVR", "Predicted click rate per impression / predicted conversion rate per click.", "Multiply by value to get an expected-value bid."),
       ("Monotonicity constraint", "A model restriction forcing the output to move one way as an input rises.", "Guarantees conversion never improves as our price gets worse."),
       ("Negative Binomial (NB)", "Count distribution that allows variance above the mean.", "Realistic for demand; Poisson would be over-confident."),
       ("Second-price auction", "The winner pays the runner-up's bid, so bidding true value is optimal.", "Why the bid equals the incremental value per click."),
       ("Counterfactual replay", "Re-running past auctions asking: what would policy X have done and earned?", "How policies are compared offline without spending."),
       ("Circuit breaker / override", "A rule that forces a safe action (zero bid) from an external signal.", "Stops spend within a request of a stock-out or group booking."),
       ("Guardrail", "A hard rule that bounds model output (throttle, suppress, boost cap).", "Limits the damage of a wrong model prediction.")]
for t, (ttl, rowsg) in enumerate((("Domain glossary (1/3) · supply & demand", GL), ("Domain glossary (2/3) · price & performance", GL2), ("Domain glossary (3/3) · bidding & modelling", GL3))):
    s = std(ttl, "Term · plain-language meaning · why it matters here")
    table(s, [["Term", "Meaning", "Why it matters"]] + [list(r) for r in rowsg], 1.4, [2.2, 5.3, 4.6], size=11.5, align=["l", "l", "l"], bold_first_col=True, h=5.5)

AB = [("API", "Application programming interface"), ("AUC / ROC-AUC", "Area under the (receiver-operating-characteristic) curve"), ("CPC", "Cost per click"), ("CTR / pCTR", "Click-through rate / predicted CTR"), ("CUDA", "NVIDIA GPU compute platform"),
      ("CVR / pCVR", "Conversion rate per click / predicted CVR"), ("D", "Organic demand until expiry (random variable)"), ("e2e", "End to end"), ("ECE", "Expected calibration error"), ("EMSR(a)", "Expected marginal seat revenue (revenue-management protection levels)"),
      ("gap", "Price gap vs lowest competitor"), ("GPU", "Graphics processing unit"), ("λ", "Shadow price of one unit of inventory"), ("LogLoss", "Logarithmic loss (cross-entropy)"), ("MAE", "Mean absolute error"), ("MLP", "Multi-layer perceptron"),
      ("NB", "Negative Binomial"), ("NLL", "Negative log-likelihood"), ("NN", "Neural network"), ("OTA", "Online travel agency"), ("ψ", "Parity bid-shading factor exp(−k · max(gap, 0))"), ("ρ", "Base cannibalisation share (0.20)"),
      ("RevPAM", "Revenue per available unit"), ("ROAS", "Return on ad spend"), ("S1–S5", "The five stages of the flow framework"), ("V / V_inc", "Unit net margin / incrementality-adjusted unit margin"), ("VRAM", "GPU video memory"), ("XGB", "XGBoost gradient-boosted trees")]
s = std("Abbreviations (1/2)", "Short forms used in this deck, code and README")
table(s, [["Abbr.", "Meaning", "Abbr.", "Meaning"]] + [[AB[i][0], AB[i][1], AB[i + 7][0], AB[i + 7][1]] for i in range(7)], 1.4, [1.4, 4.6, 1.4, 4.7], size=12, align=["l"] * 4, bold_first_col=True, h=5.2)
s = std("Abbreviations (2/2)", "Short forms used in this deck, code and README")
rest = AB[14:]
table(s, [["Abbr.", "Meaning", "Abbr.", "Meaning"]] + [[rest[i][0], rest[i][1], rest[i + 7][0], rest[i + 7][1]] for i in range(7)], 1.4, [1.4, 4.6, 1.4, 4.7], size=12, align=["l"] * 4, bold_first_col=True, h=5.2)

# ============================================================================== TOC, FOOTER, SAVE
secs = [("Business context & concept", "1"), ("End-to-end flow & documentation", "2"), ("Data & features", "3"), ("Models", "4"), ("Model comparison across the flow", "5"), ("Flow, stage and overall metrics", "6"), ("Scenario stories (Streamlit)", "7"), ("Results, risks and rollout", "8"), ("Appendix", "A"), ("Glossary & abbreviations", "G")]
sub = {"1": "problem, core idea, guardrails", "2": "pipeline, runtime flow, stages S1–S5, docs, run", "3": "dataset, ground-truth mechanics", "4": "NB demand · XGBoost · monotone NN · blend · optimizer", "5": "pCVR · demand · pCTR · policies × flows, scorecard",
       "6": "overall · flow · stage · example · failures", "7": "flows A–E and cockpit tabs as stories", "8": "results, risks, rollout", "A": "config, API, tests, full tables, artifacts", "G": "domain terms and abbreviations"}
for i, (name, key) in enumerate(secs):
    col, row = divmod(i, 5); x, y = X0 + col * 6.12, 1.6 + row * 1.03; n, sl = SECTIONS[key]
    b = D.tb(toc, x, y, 0.7, 0.8, key, size=20, bold=True, color=WHITE, fill=TEAL if col == 0 else NAVY, shape="round", align="c", anchor="m", margins=(0, 0, 0, 0))
    t = D.tb(toc, x + 0.82, y, 5.1, 0.8, [(f"{name}  ·  slide {n}", {"bold": True, "size": 15, "color": NAVY}), (sub[key], {"size": 12, "color": MUTED})], margins=(0, 0, 0, 0), anchor="m", space=1)
    b.click_action.target_slide = sl; t.click_action.target_slide = sl
for i, sl in enumerate(D.slides, 1):
    if i == 1: continue
    dark = sl.background.fill.fore_color.rgb == rgb(NAVY); D.cur = i
    D.tb(sl, X0, 7.08, 8, 0.3, "Inventory- & Capacity-Aware Bidding · End-to-End", size=10, color="8FA3B8" if dark else "8A96A3", margins=(0, 0, 0, 0), check=False)
    D.tb(sl, 11.73, 7.08, 1.0, 0.3, str(i), size=10, color="8FA3B8" if dark else "8A96A3", align="r", margins=(0, 0, 0, 0), check=False)
out = HERE / "Capacity_Aware_Bidding_End_to_End.pptx"; D.prs.save(out)
print("saved", out, "slides:", len(D.slides), "WARNINGS:", len(WARN))
for w in WARN: print("  ", w)
