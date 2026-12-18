"""Builds presentation/VBB_pLTV_End_to_End.pptx from real artefacts in output/ (metrics JSON, plots, screenshots)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from pptkit import WARN, Deck  # noqa: E402

A = HERE / "assets"
J = lambda n: json.loads((ROOT / "output" / "metrics" / n).read_text(encoding="utf-8"))  # noqa: E731
rep, mc, fl = J("evaluation_report.json"), J("model_comparison.json"), J("e2e_flows.json")
HO, BN, SIM, TR, MAN = rep["holdout"], rep["benchmark"], rep["bidding_simulation"], rep["troas"], rep["manifest"]
PTm, XGm = HO["pytorch"], HO["xgboost"]
SIG, HEADS, DATA, WF = mc["signals"], mc["heads"], mc["data"], mc["waterfall"]
SN = list(SIG)   # signal names
FLOWS = {f["id"]: f for f in fl["flows"]}
REF = fl["holdout"]

NAVY, TEAL, AMBER, RED, GREEN = "0B2239", "0E7C86", "F2A541", "D1495B", "1F9D6B"
PT, XG, GRAY = "2A6FDB", "E08A1E", "8A8F98"
INK, MUTED, LIGHT, LINEC, TEALBG, AMBERBG, REDBG, GREENBG = "1B2A3A", "5B6B7B", "F4F7FA", "D9E1E8", "E3F2F3", "FDF1DD", "FBE6E9", "E2F4EC"
WHITE = "FFFFFF"
X0, CW = 0.6, 12.13

D = Deck()
TOC: list[tuple[str, int, object]] = []      # (section, slide no, slide)
SECTIONS: list[tuple[str, str, int, object]] = []
usd = lambda v, d=0: f"${v:,.{d}f}" if v >= 0 else f"−${abs(v):,.{d}f}"          # noqa: E731
pct = lambda v, d=1: f"{v*100:.{d}f}%"                                           # noqa: E731
spct = lambda v, d=1: f"{v*100:+.{d}f}%".replace("-", "−")                       # noqa: E731


def std(title, sub=None, notes=""):
    s = D.slide(WHITE, notes)
    D.tb(s, X0, 0.32, CW, 0.62, title, size=28, bold=True, color=NAVY, anchor="m", margins=(0, 0, 0, 0))
    if sub:
        D.tb(s, X0, 0.95, CW, 0.42, sub, size=14, color=MUTED, anchor="t", margins=(0, 0, 0, 0))
    return s


def divider(num, title, blurb, items, notes=""):
    s = D.slide(NAVY, notes)
    D.tb(s, 0.8, 0.7, 3, 1.8, f"{num}", size=96, bold=True, color=AMBER, margins=(0, 0, 0, 0))
    D.tb(s, 0.8, 2.55, 11.5, 0.9, title, size=44, bold=True, color=WHITE, margins=(0, 0, 0, 0), anchor="t")
    D.tb(s, 0.8, 3.55, 10.5, 0.9, blurb, size=20, color="B8C7D6", margins=(0, 0, 0, 0))
    half = (len(items) + 1) // 2 if len(items) > 4 else len(items)
    for k, chunk in enumerate([items[:half], items[half:]]):
        if chunk:
            D.tb(s, 0.8 + k * 5.8, 4.85, 5.6, 2.0, [(f"{k*half+i+1}.  {t}", {"space": 4}) for i, t in enumerate(chunk)], size=16, color="DCE6EF", margins=(0, 0, 0, 0))
    SECTIONS.append((f"{num}", title, D.cur, s))
    return s


def kpi(s, x, y, w, h, value, label, color=TEAL, sub=None, vsize=30):
    D.card(s, x, y, w, h, fill=LIGHT)
    D.tb(s, x + 0.12, y + 0.1, w - 0.24, h * 0.5, value, size=vsize, bold=True, color=color, anchor="m", margins=(0, 0, 0, 0), check=False)
    D.tb(s, x + 0.12, y + h * 0.55, w - 0.24, h * 0.42, [(label, {}), ] + ([(sub, {"size": 10.5, "color": MUTED})] if sub else []), size=12, color=INK, margins=(0, 0, 0, 0), space=1)


def head_card(s, x, y, w, h, title, body, color=TEAL, size=12.5, bullet=True, fill=LIGHT):
    D.card(s, x, y, w, h, fill=fill)
    D.tb(s, x + 0.12, y + 0.08, w - 0.24, 0.36, title, size=14, bold=True, color=color, margins=(0, 0, 0, 0), anchor="m")
    D.tb(s, x + 0.12, y + 0.48, w - 0.24, h - 0.56, body, size=size, color=INK, margins=(0, 0, 0, 0), bullet=bullet, space=4, auto=(min(16, size + 3.5), size))


def flowbox(s, x, y, w, h, num, title, body, fill=TEALBG, tcol=TEAL):
    D.card(s, x, y, w, h, fill=fill)
    D.tb(s, x + 0.08, y + 0.08, 0.36, 0.36, str(num), size=14, bold=True, color=WHITE, fill=tcol, shape="oval", align="c", anchor="m", margins=(0, 0, 0, 0), check=False)
    D.tb(s, x + 0.5, y + 0.06, w - 0.58, 0.42, title, size=13, bold=True, color=NAVY, anchor="m", margins=(0, 0, 0, 0))
    D.tb(s, x + 0.1, y + 0.55, w - 0.2, h - 0.6, body, size=11, color=INK, margins=(0, 0, 0, 0), space=2, auto=(13.5, 11))


toc_slide = None

# ======================================================================================= 1 TITLE
s = D.slide(NAVY, "Title. End-to-end Value-Based Bidding system: data, models, valuation, OCI, flows, metrics, stories.")
D.tb(s, 0.8, 1.0, 9, 0.4, "VALUE-BASED BIDDING  ·  pLTV & MARGIN OPTIMIZATION", size=14, bold=True, color=AMBER, margins=(0, 0, 0, 0))
D.tb(s, 0.8, 1.6, 11.6, 2.2, "Bid on what a conversion will earn, not what it costs the customer", size=46, bold=True, color=WHITE, margins=(0, 0, 0, 0))
D.tb(s, 0.8, 4.0, 10.8, 1.0, "End-to-end flow, every model, stage-level and overall metrics, scenario stories, appendix and glossary", size=20, color="B8C7D6", margins=(0, 0, 0, 0))
for i, (v, l) in enumerate([(spct(SIM["net_margin_uplift_pct"]), "net contribution margin vs gross-revenue bidding"), (f"{pct(SIM['gross']['wasted_share'])} → {pct(SIM['vbb']['wasted_share'])}", "wasted-spend share"),
                            (f"{TR['gross_troas']:.2f} → {TR['net_troas']:.2f}", "tROAS: gross → net-margin")]):
    x = 0.8 + i * 4.0
    D.tb(s, x, 5.35, 3.8, 0.7, v, size=30, bold=True, color=WHITE, margins=(0, 0, 0, 0))
    D.tb(s, x, 6.05, 3.7, 0.6, l, size=13, color="B8C7D6", margins=(0, 0, 0, 0))
D.tb(s, 0.8, 6.85, 11.8, 0.35, "Synthetic data · 120,000 conversions · time-ordered 18,000-row holdout · NVIDIA RTX 3090 (CUDA)", size=11, color="8FA3B8", margins=(0, 0, 0, 0))

# ======================================================================================= 2 TOC (filled at the end)
toc_slide = std("Table of contents", "Click a section to jump to it", "Navigation. Sections follow the flow of the system: context, architecture, data, models, comparison, flow metrics, stories, results, appendix, glossary.")

# ======================================================================================= 3 EXEC SUMMARY
s = std("Executive summary: optimise profit, not revenue", "What the system does, what it achieved, what we recommend",
        "Gross-revenue bidding overpays for conversions that cancel or carry thin margin. VBB estimates net margin per conversion and sends that value to the ad platform.")
head_card(s, X0, 1.55, 3.95, 2.45, "The problem", ["tROAS bidding optimises gross order value", f"{pct(DATA['cancel_rate'])} of bookings cancel; {pct(DATA['neg_immediate_margin_share'])} lose money before any cancellation", "Platforms never see margin, cancellations or repeat value"], color=RED, fill=REDBG)
head_card(s, X0 + 4.09, 1.55, 3.95, 2.45, "The solution", ["Predict P(cancel), P(repeat) and repeat margin on GPU (PyTorch + XGBoost)", "Value = (G·M − C)(1−Pc) + pLTV, then floor and whale-cap", "Upload via Google OCI / Meta CAPI; adjust with RETRACTION / RESTATEMENT"], color=TEAL, fill=TEALBG)
head_card(s, X0 + 8.18, 1.55, 3.95, 2.45, "The decision", ["Pilot the net-margin signal in shadow mode, then a 50/50 experiment", f"Move target from gross tROAS {TR['gross_troas']:.2f} to net {TR['net_troas']:.2f}", "Retrain monthly on matured (≥ 90-day) cohorts"], color=AMBER, fill=AMBERBG)
kpi(s, X0, 4.2, 2.9, 1.35, spct(SIM["net_margin_uplift_pct"]), "net margin, same budget", GREEN, "simulation on holdout")
kpi(s, X0 + 3.08, 4.2, 2.9, 1.35, f"{pct(SIM['vbb']['wasted_share'])}", f"wasted spend (was {pct(SIM['gross']['wasted_share'])})", GREEN)
kpi(s, X0 + 6.16, 4.2, 2.9, 1.35, f"{PTm['auroc_cancel']:.2f} / {PTm['auroc_repeat']:.2f}", "AUROC cancel / repeat", TEAL, "both model families")
kpi(s, X0 + 9.24, 4.2, 2.9, 1.35, f"{BN['torch_speedup']:.1f}×", "PyTorch GPU vs CPU", TEAL, "RTX 3090, 79 MiB VRAM")
D.tb(s, X0, 5.75, CW, 1.1, [[("Honest reading: ", {"bold": True, "color": NAVY}), (f"most of the lift comes from using margin instead of gross ({spct(SIG[SN[1]]['net_margin_uplift_pct'])}) and from the cancellation haircut ({spct(SIG[SN[2]]['net_margin_uplift_pct']-SIG[SN[1]]['net_margin_uplift_pct'])} more). Learned pLTV adds little on this synthetic data; an oracle would reach {spct(SIG[SN[5]]['net_margin_uplift_pct'])}. All results are on synthetic data.", {})]], size=13.5, color=INK, margins=(0, 0, 0, 0))

# ======================================================================================= 4 DOCUMENTATION AT A GLANCE
s = std("Documentation at a glance: where everything lives", "High-level map of the end-to-end flow and the documents that describe it",
        "One page that points from each stage of the flow to the code, the documentation and the evidence artefact.")
rows = [["Stage", "What happens", "Code", "Evidence in output/"],
        ["1 Data", "Generate 120k bookings/orders, split by time", "src/data/generator.py", "data/conversions.parquet"],
        ["2 Features", "Embeddings, margin erosion, censoring weights", "src/data/feature_engineering.py", "models/feature_transformer.joblib"],
        ["3 Train", "PyTorch multi-task net + 3-stage XGBoost on CUDA", "src/models/*.py", "models/*, metrics/evaluation_report.json"],
        ["4 Value", "V_raw → floor → cap → buckets; tROAS translation", "src/valuation/vbb_engine.py", "data/holdout_scored.parquet"],
        ["5 OCI", "Google upload / adjustments, Meta CAPI", "src/valuation/oci_formatter.py", "oci_payloads/*.json"],
        ["6 Serve", "Flask API :5000 + Streamlit UI :8501", "src/api/app.py, ui/streamlit_app.py", "screenshots/*.png"],
        ["7 Verify", "pytest (21) + live API + Playwright (22 checks)", "scripts/verify_e2e.py", "logs/*, screenshots/*"],
        ["8 Explain", "README, flow traces, this deck", "README.md, scripts/build_flows.py", "metrics/e2e_flows.md, presentation/"]]
D.table(s, X0, 1.55, CW, [1.0, 4.2, 3.4, 3.6], rows, size=12, align=["l", "l", "l", "l"], bold_first_col=True, fill_h=4.1)
D.tb(s, X0, 5.9, CW, 0.9, [[("Reading order: ", {"bold": True, "color": NAVY}), ("README.md (setup, API, rollout checklist) → this deck (story, metrics) → output/metrics/e2e_flows.md (all stage metrics of the 8 traced examples) → output/metrics/model_comparison.json (cross-model numbers).", {})]], size=13, color=INK, margins=(0, 0, 0, 0))

# ======================================================================================= SECTION 1
divider(1, "Business context", "Why gross-revenue bidding leaks profit and what value-based bidding changes", ["The problem in data", "The value formula", "Where the value goes"])
s = std("Gross value hides cancellations and thin margins", "Same conversions, two views: what tROAS sees vs what the business keeps",
        "Mean gross value per conversion is 3x what the business realises as net contribution margin, and the gap differs by channel.")
D.img(s, A / "c_channel_gross_vs_actual.png", X0, 1.55, w=7.4, h=4.4)
head_card(s, 8.3, 1.55, 4.43, 2.2, "What the platform optimises", ["Gross order value, at conversion time", "No cost of goods, fulfillment or promo", "Cancellations arrive days later and are never re-priced"], color=RED, fill=REDBG, size=13)
kpi(s, 8.3, 3.95, 2.12, 1.25, pct(DATA["cancel_rate"]), "bookings cancel", RED)
kpi(s, 10.61, 3.95, 2.12, 1.25, pct(DATA["neg_immediate_margin_share"]), "negative margin before cancel", RED, vsize=26)
D.tb(s, 8.3, 5.4, 4.43, 1.4, "Brand search carries high gross but also high repeat; prospecting carries promo-heavy, cancel-prone volume. A gross signal cannot tell them apart.", size=13, color=INK, margins=(0, 0, 0, 0))

s = std("The idea: send expected net margin as the conversion value", "V_bid = clamp( immediate margin after cancel risk + discounted 90-day repeat margin )",
        "Formula slide. Four terms: margin, cancel haircut, repeat uplift, guardrails. Then the tROAS translator converts the old gross target.")
D.tb(s, X0, 1.55, CW, 0.75, [[("V", {"bold": True}), ("raw", {"size": 14}), (" = [ (G × M − C", {}), ("var", {"size": 14}), (") × (1 − P", {}), ("cancel", {"size": 14}), (") ]  +  [ (1 − P", {}), ("cancel", {"size": 14}), (") × P", {}), ("repeat", {"size": 14}), (" × E[M", {}), ("repeat", {"size": 14}), ("] × γ ]", {})]],
     size=24, color=NAVY, fill=LIGHT, shape="round", anchor="m", align="c")
terms = [("G · M · C", "Gross value, tier margin rate (12–72%), variable fulfillment cost. Known at checkout.", TEAL), ("P(cancel)", "Calibrated probability the booking cancels. Driven by lead time, refundability, promo, channel.", RED),
         ("P(repeat) · E[M]", "Chance of a 90-day repeat given the stay happens, and its expected margin (Tweedie).", AMBER), ("γ = 0.90", "Discount on 90-day repeat margin, so uncertain future value counts for less.", GRAY)]
for i, (t, b, c) in enumerate(terms):
    x = X0 + i * 3.06
    D.card(s, x, 2.55, 2.93, 1.75, fill=LIGHT)
    D.tb(s, x + 0.12, 2.62, 2.7, 0.42, t, size=16, bold=True, color=c, margins=(0, 0, 0, 0), anchor="m")
    D.tb(s, x + 0.12, 3.07, 2.7, 1.2, b, size=12, color=INK, margins=(0, 0, 0, 0))
head_card(s, X0, 4.5, 5.95, 2.3, "Guardrails (ad-platform stability)", ["Floor V_min = $0.50: negative-margin orders stay visible to tROAS", "Whale cap V_max = $2,500: one outlier cannot destabilise pacing", "Optional 7 log-spaced value tiers for low-volume campaigns"], size=12.5)
head_card(s, X0 + 6.18, 4.5, 5.95, 2.3, "tROAS translator", [f"tROAS_net = tROAS_gross × ΣV_bid / ΣG", f"Holdout: ΣV_bid / ΣG = {TR['value_to_gross_ratio']:.3f}", f"Gross target {TR['gross_troas']:.2f} → net-margin target {TR['net_troas']:.2f}"], color=AMBER, fill=AMBERBG, size=12.5)

s = std("Where the value goes: from gross to what the order earns", f"Holdout totals over {mc['n_holdout']:,} conversions; V_bid tracks realised margin within {abs(1-WF['v_bid']/WF['v_actual'])*100:.0f}%",
        "Waterfall of holdout totals. COGS and cancellations take most of gross. pLTV adds a small positive term. V_bid is slightly below realised value.")
D.img(s, A / "c_waterfall.png", X0, 1.55, w=8.1, h=5.2)
head_card(s, 9.0, 1.55, 3.73, 5.2, "Reading the chart", [f"Gross {usd(WF['gross']/1e6,2)}M is {WF['gross']/WF['v_actual']:.1f}× the realised {usd(WF['v_actual']/1e6,2)}M", f"COGS / fulfillment removes {usd(WF['cogs']/1e6,2)}M", f"Cancellation haircut removes {usd(WF['cancel_haircut']/1e6,2)}M", f"pLTV adds {usd(WF['pltv']/1e6,2)}M", f"Clamping nets {usd(WF['clamp_adj']/1e6,2)}M", f"V_bid {usd(WF['v_bid']/1e6,2)}M vs realised {usd(WF['v_actual']/1e6,2)}M (drift {WF['v_bid']/WF['v_actual']:.3f})"], size=12.5)

# ======================================================================================= SECTION 2
divider(2, "End-to-end architecture & flow", "From a raw conversion to a value on Google Ads and Meta, and back with adjustments", ["High-level flow", "Stage-by-stage specification", "System components", "Data lifecycle"])
s = std("High-level flow: six stages from conversion to platform", "Each stage has an owner module, a metric and an output (details on the next slide)",
        "Six-stage flow. Stages 1-4 happen in milliseconds at conversion time. Stage 6 happens days later when the order is cancelled or upgraded.")
stg = [("1", "Ingest & features", "Order attributes, identity hashes, engineered margin features", TEALBG), ("2", "Model scoring", "P(cancel), P(repeat), E[repeat margin] on CUDA, calibrated", TEALBG), ("3", "VBB valuation", "V_raw = margin × (1−Pc) + discounted pLTV", TEALBG),
       ("4", "Guardrails", "Floor, whale cap, optional 7-tier buckets", TEALBG), ("5", "OCI payloads", "Google UploadClickConversions + Meta CAPI Purchase", AMBERBG), ("6", "Post-conversion", "RETRACTION on cancel, RESTATEMENT on upgrade", REDBG)]
for i, (n, t, b, f) in enumerate(stg):
    x = X0 + i * 2.05
    flowbox(s, x, 1.7, 1.88, 2.35, n, t, b, fill=f, tcol=[TEAL, TEAL, TEAL, TEAL, AMBER, RED][i])
    if i < 5:
        D.arrow(s, x + 1.9, 2.88, x + 2.04, 2.88)
for i, (t, c) in enumerate([("Conversion-time path (ms)", TEAL), ("Hand-off to platforms", AMBER), ("Days later", RED)]):
    pass
D.tb(s, X0, 4.2, 8.2, 0.34, "Conversion-time path: ≈ 20 ms per scored order on GPU, ≈ 350 ms for a 10,000-event batch", size=12, bold=True, color=TEAL, margins=(0, 0, 0, 0))
D.tb(s, X0 + 8.3, 4.2, 3.8, 0.34, "Closes the loop days later", size=12, bold=True, color=RED, margins=(0, 0, 0, 0))
rows = [["Surface", "How it is used", "Interface"], ["Flask REST API", "Single, batch (≤10,000), adjustment, tROAS simulation, health", "POST /api/v1/…  ·  Swagger at /apidocs  ·  :5000"],
        ["Streamlit UI", "Six tabs: overview, live scorer, diagnostics, batch lab, OCI inspector, end-to-end flow", "http://localhost:8501"], ["Pipeline & verify scripts", "run_pipeline.py trains; verify_e2e.py proves; build_flows.py traces", "CLI"]]
D.table(s, X0, 4.65, CW, [2.2, 6.2, 3.7], rows, size=12, align=["l", "l", "l"], bold_first_col=True, fill_h=2.2)

s = std("Stage-by-stage specification", "Inputs, processing, outputs and the metric that guards each stage", "Specification table; each stage has one guarding metric which the later slides report.")
rows = [["#", "Stage", "Input", "Processing", "Output", "Guarding metric (holdout)"],
        ["1", "Ingest & features", "Order attributes, click ids, email", "Categorical indices, margin erosion, promo×refundable, cyclical time", "6 categorical + 22 numeric features", "Schema validity, no train-set leakage"],
        ["2", "Model scoring", "Feature tensors", "Embedding MLP / 3 XGBoost stages, isotonic calibration", "P(cancel), P(repeat), E[M]", f"AUROC {XGm['auroc_cancel']:.3f} / {XGm['auroc_repeat']:.3f}; drift {XGm['drift_cancel']:.3f}"],
        ["3", "VBB valuation", "G, M, C_var + model outputs", "V_raw formula with γ = 0.90", "Decomposed value", f"Spearman {REF['spearman_vbb']:.3f}; MAE {usd(REF['mae_vbb'])}"],
        ["4", "Guardrails", "V_raw", "Floor, cap, optional 7 tiers", "V_bid, clamp reason", f"Floored {pct(REF['floored_share'])}; capped {pct(REF['capped_share'],2)}"],
        ["5", "OCI payloads", "V_bid, ids, timestamps", "SHA-256 normalisation, schema build", "Google + Meta JSON", "48 / 48 schema checks"],
        ["6", "Post-conversion", "Cancellation / upgrade event", "RETRACTION / re-score + RESTATEMENT", "Adjustment payload", "Value removed = V_bid; restated Δ"]]
D.table(s, X0, 1.5, CW, [0.35, 1.5, 2.1, 3.3, 2.2, 2.7], rows, size=11, align=["c", "l", "l", "l", "l", "l"], fill_h=5.3)

s = std("System components and devices", "Everything runs from one repository; GPU used where it pays off", "Architecture diagram: data layer, model layer, valuation layer, serving layer, platforms.")
cols = [("Data", ["Synthetic generator (2 verticals)", "Feature transformer (fit on train)", "Parquet in output/data"], 0.6, TEALBG, TEAL), ("Models (CUDA)", ["PyTorch multi-task net (AMP)", "XGBoost hist, device=cuda", "Isotonic calibrators", "Serving model chosen on validation"], 3.7, TEALBG, TEAL),
        ("Valuation", ["VBB engine (floor, cap, tiers)", "tROAS translator", "OCI formatter (Google, Meta)"], 6.8, AMBERBG, AMBER), ("Serving", ["Flask API :5000 + Swagger", "Streamlit UI :8501 (6 tabs)", "One GPU inference thread"], 9.9, LIGHT, NAVY)]
for t, items, x, f, c in cols:
    head_card(s, x, 1.65, 2.83, 2.75, t, items, color=c, fill=f, size=12.5)
for x in (3.45, 6.55, 9.65):
    D.arrow(s, x, 3.0, x + 0.22, 3.0)
D.card(s, X0, 4.65, CW, 2.1, fill=LIGHT)
D.tb(s, X0 + 0.15, 4.72, 5.5, 0.4, "Design choices worth knowing", size=14, bold=True, color=NAVY, margins=(0, 0, 0, 0))
D.tb(s, X0 + 0.15, 5.15, 5.7, 1.55, ["CPU fallback everywhere (VBB_FORCE_CPU=1)", "Both model families score the same feature set", "Shared ScoringService feeds API, UI and scripts"], size=12.5, bullet=True, margins=(0, 0, 0, 0))
D.tb(s, X0 + 6.3, 5.15, 5.6, 1.55, ["GPU inference serialised on one worker thread (XGBoost/CUDA crashed when a new request thread touched the booster)", "Payloads are built but never sent: IDs are placeholders"], size=12.5, bullet=True, margins=(0, 0, 0, 0))

s = std("Data lifecycle: time-ordered split, no leakage", "70 / 15 / 15 by conversion time; validation chooses the serving model; holdout is touched once", "Split slide. Splitting by time mimics production: train on the past, evaluate on the future.")
sp = DATA["split"]
for i, (n, c, t, d_) in enumerate([("Train", PT, sp["train"], "Fit models, transformer and class weights"), ("Validation", AMBER, sp["val"], "Early stopping, isotonic calibration, model selection"), ("Holdout", GREEN, sp["holdout"], "Every metric in this deck")]):
    w = 12.13 * [0.7, 0.15, 0.15][i]
    x = X0 + 12.13 * sum([0.7, 0.15, 0.15][:i])
    D.tb(s, x, 1.65, w - 0.04, 1.0, [(f"{n}", {"bold": True, "size": 16}), (f"{t:,} rows", {"size": 13})], color=WHITE, fill=c, shape="rect", anchor="m", align="c", margins=(0.05, 0.03, 0.05, 0.03))
    D.tb(s, x, 2.75, max(w - 0.04, 1.9), 0.9, d_, size=12, color=INK, margins=(0, 0, 0, 0)) if i == 0 else None
D.tb(s, X0 + 12.13 * 0.7, 2.75, 1.85, 1.2, "Early stopping, isotonic calibration, model selection", size=11.5, color=INK, margins=(0, 0, 0, 0))
D.tb(s, X0 + 12.13 * 0.85, 2.75, 1.85, 1.2, "Every metric in this deck", size=11.5, color=INK, margins=(0, 0, 0, 0))
head_card(s, X0, 4.0, 3.95, 2.75, "Leakage guards", ["Time-ordered split, not random", "Transformer fitted on train only", "Model chosen on validation MAE, never on holdout", "Outcomes only used as labels"], size=12.5)
head_card(s, X0 + 4.09, 4.0, 3.95, 2.75, "Censoring (repeat window)", ["Repeat outcome needs 90 days to mature", "Generator extraction lag = 90 days → fully matured", "Weights = observed share of window (floored 0.1) if lag is shortened"], size=12.5, color=AMBER, fill=AMBERBG)
head_card(s, X0 + 8.18, 4.0, 3.95, 2.75, "Why it matters", ["Random splits flatter models by mixing seasons", "Calibration drift is only meaningful on future data", "Same discipline needed in production retraining"], size=12.5, color=TEAL, fill=TEALBG)

# ======================================================================================= SECTION 3 DATA
divider(3, "Data & features", "A realistic multi-vertical generator with built-in domain dynamics and unobserved noise", ["Dataset and schema", "Domain dynamics evidence", "Feature engineering"])
s = std("Synthetic dataset: Hospitality bookings + High-Ticket Retail orders", f"{DATA['rows']:,} conversions · 5 channels · 3 devices · 3 geo tiers · 4 tiers · 4 loyalty levels", "Schema and generator design. Outcomes depend on observed features plus latent noise, so models cannot recover the generator exactly.")
rows = [["Group", "Fields", "Notes"], ["Click & identity", "conversion_id, gclid, fbclid, hashed_email, timestamp, channel, device, geo_tier", "SHA-256 of normalised email; gclid only for search / PMax"],
        ["Transaction & margin", "gross_value G, tier, margin rate M between 0.12 and 0.72, promo %, variable cost C_var, LOS / units, lead time, refundable, new customer, loyalty", "Promo lowers margin; C_var from fulfillment model"],
        ["Outcomes (ground truth)", "is_cancelled, has_repeat_90d, realised_repeat_margin_90d, realised_total_net_margin", "V_actual = (1 − cancelled) × (G·M − C) + repeat margin"]]
D.table(s, X0, 1.55, CW, [2.0, 6.6, 3.5], rows, size=12, align=["l", "l", "l"], bold_first_col=True, fill_h=2.45)
kpi(s, X0, 4.2, 2.9, 1.3, pct(DATA["cancel_rate"]), "overall cancel rate", RED, f"Hospitality {pct(DATA['cancel_by_vertical']['Hospitality'])} · Retail {pct(DATA['cancel_by_vertical']['High-Ticket Retail'])}")
kpi(s, X0 + 3.08, 4.2, 2.9, 1.3, pct(DATA["repeat_rate"]), "90-day repeat rate", AMBER, "only if not cancelled")
kpi(s, X0 + 6.16, 4.2, 2.9, 1.3, pct(DATA["neg_immediate_margin_share"]), "negative immediate margin", RED, "G·M − C < 0")
kpi(s, X0 + 9.24, 4.2, 2.9, 1.3, usd(DATA["rows"] and rep["dataset"]["mean_net_margin"]), "mean realised net margin", GREEN, "per conversion")
D.tb(s, X0, 5.75, CW, 1.1, "Zero-inflated, right-skewed repeat margin (log-normal given a repeat) and a hurdle structure (cancel → repeat → margin) are why the models use three heads / stages instead of one regressor.", size=13.5, color=INK, margins=(0, 0, 0, 0))

s = std("Domain dynamics are visible in the data", "The relationships the models must learn: lead time, refundability, loyalty", "Evidence that the generator encodes the intended domain logic. Long lead and refundable bookings cancel more; loyal guests repeat more.")
D.img(s, A / "c_domain_dynamics.png", X0, 1.55, w=12.13, h=3.9)
D.tb(s, X0, 5.6, CW, 1.2, [("Cancellation rises with lead time and refundability, and is highest for Hospitality; repeat propensity rises with loyalty tier and falls with discount dependence.", {}), ("Unobserved latent traits add noise, so a perfect model is impossible (AUROC ceiling ≈ 0.74 here).", {})], size=13.5, bullet=True, margins=(0, 0, 0, 0), space=5)

s = std("Feature engineering", "6 categorical embeddings + 22 numeric features, fitted on train only", "Feature groups. Margin erosion and promo interactions give the models the economics directly.")
head_card(s, X0, 1.55, 3.95, 3.3, "Categorical (embeddings)", ["vertical, channel, device", "geo tier, room / SKU tier", "loyalty tier", "Index 0 reserved for unknown values", "8-dim embeddings in PyTorch; integer codes in XGBoost"], size=12.5)
head_card(s, X0 + 4.09, 1.55, 3.95, 3.3, "Margin & promo economics", ["immediate margin = G·M − C", "margin / gross (margin erosion)", "cost / gross", "promo × refundable, promo × log lead", "gross per unit / night, log gross"], size=12.5, color=AMBER, fill=AMBERBG)
head_card(s, X0 + 8.18, 1.55, 3.95, 3.3, "Time & behaviour", ["log lead, lead > 60 days flag", "cyclical hour and month", "weekend flag", "refundable, new-customer flags", "standardised with train-set mean / std"], size=12.5, color=TEAL, fill=TEALBG)
D.card(s, X0, 5.05, CW, 1.75, fill=LIGHT)
D.tb(s, X0 + 0.15, 5.12, CW - 0.3, 0.4, "Cohort censoring weights", size=14, bold=True, color=NAVY, margins=(0, 0, 0, 0))
D.tb(s, X0 + 0.15, 5.55, CW - 0.3, 1.2, "Weight = min(1, observed days / 90), floored at 0.1, applied to the repeat head only. Recent conversions whose 90-day window is still open would otherwise teach the model that repeats never happen. With a 90-day extraction lag every weight is 1.0; the mechanism is there for production retraining.", size=13, color=INK, margins=(0, 0, 0, 0))

# ======================================================================================= SECTION 4 MODELS
divider(4, "Models", "Two learned model families, calibration, rule baselines and the valuation engine", ["Model inventory", "PyTorch multi-task net", "XGBoost 3-stage hurdle", "Calibration & guardrails", "Training and GPU benchmark"])
s = std("Model inventory: six components, four are compared throughout", "Rule baselines show how much the learned models add on top of simple economics", "Six components. The two learned families plus the two rule signals are compared at each stage of the flow.")
rows = [["Component", "Type", "Role in the flow", "Outputs", "Compared at"],
        ["Gross-revenue signal", "Baseline (no model)", "What platforms optimise today: value = G", "G", "Stages 3, 5"],
        ["Margin-only rule", "Rule", "G·M − C, floored and capped; no learning", "Immediate margin", "Stages 3, 5"],
        ["Margin × (1 − P_cancel)", "Rule + model", "Adds the cancellation haircut from the XGBoost cancel head", "Risk-adjusted margin", "Stages 3, 5"],
        ["PyTorch multi-task hurdle net", "Deep learning (CUDA, AMP)", "One shared trunk, 3 heads: cancel, repeat, repeat margin", "P(cancel), P(repeat), E[M]", "Stages 2–6"],
        ["XGBoost 3-stage hurdle", "Gradient boosting (CUDA)", "Three separate models: cancel, repeat | stay, Tweedie margin", "P(cancel), P(repeat), E[M]", "Stages 2–6"],
        ["Isotonic calibrators + VBB engine", "Post-processing", "Fix probability scale; compute, floor, cap and bucket V_bid", "Calibrated P, V_bid", "Stages 2–4"]]
D.table(s, X0, 1.5, CW, [2.5, 2.0, 4.3, 2.0, 1.4], rows, size=12, align=["l"] * 5, bold_first_col=True, fill_h=4.0)
D.tb(s, X0, 5.7, CW, 1.1, "An oracle signal (the realised V_actual) is added as an upper bound so that headroom is visible: it shows how much value is left on the table by any predictor.", size=13.5, color=INK, margins=(0, 0, 0, 0))

s = std("PyTorch multi-task hurdle network", "One trunk learns shared structure; three heads; masked losses; uncertainty-weighted", "Architecture. The repeat and margin heads are masked, so cancelled bookings never contribute to those losses.")
y = 1.65
for i, (t, b, f) in enumerate([("Inputs", "6 categorical → 8-d embeddings + 22 standardised numerics", LIGHT), ("Trunk", "Linear → LayerNorm → SiLU, then 3 residual blocks (LayerNorm, SiLU, dropout 0.1), width 192", TEALBG)]):
    D.tb(s, X0, y + i * 1.2, 4.2, 1.0, [(t, {"bold": True, "color": NAVY, "size": 14}), (b, {"size": 12})], fill=f, shape="round", margins=(0.12, 0.06, 0.12, 0.06), anchor="m")
D.arrow(s, X0 + 2.1, y + 1.0, X0 + 2.1, y + 1.2)
heads = [("Head 1 · P(cancel)", "Binary logit, BCE on all rows", RED, REDBG), ("Head 2 · P(repeat | stay)", "Binary logit, BCE masked to non-cancelled rows", AMBER, AMBERBG), ("Head 3 · E[repeat margin]", "Softplus, Tweedie deviance p = 1.5 on non-cancelled repeaters", GREEN, GREENBG)]
for i, (t, b, c, f) in enumerate(heads):
    D.tb(s, 5.4, y + i * 1.12, 4.0, 1.0, [(t, {"bold": True, "color": c, "size": 14}), (b, {"size": 12})], fill=f, shape="round", margins=(0.12, 0.06, 0.12, 0.06), anchor="m")
    D.arrow(s, 4.85, y + 1.8, 5.38, y + 0.5 + i * 1.12, w=1.25)
head_card(s, 9.7, 1.65, 3.03, 3.3, "Training details", [f"AdamW, one-cycle LR 2e-3", "Batch 2,048, AMP on CUDA", "Learned log-variance task weights (Kendall)", "Early stopping, patience 6"], size=12)
head_card(s, X0, 4.95, 5.95, 1.85, "Why multi-task", ["Cancel, repeat and margin share drivers (tier, promo, loyalty)", "A single trunk is cheaper to serve than three models"], size=12.5)
head_card(s, X0 + 6.18, 4.95, 5.95, 1.85, "Why Tweedie (p = 1.5)", ["Margin is zero-inflated and heavy-tailed; MSE chases whales", "Deviance ≥ 0 and = 0 at ŷ = y (unit-tested)"], size=12.5, color=AMBER, fill=AMBERBG)

s = std("XGBoost 3-stage hurdle pipeline", "Three gradient-boosted models trained on CUDA with tree_method = hist", "The tabular baseline. Each stage is its own model trained on the population it is defined for.")
stg3 = [("Stage 1 · P(cancel)", "XGBClassifier, binary:logistic on all training rows", "Isotonic calibration on validation", RED, REDBG), ("Stage 2 · P(repeat | stay)", "XGBClassifier on non-cancelled rows only (censoring-weighted)", "Isotonic calibration on non-cancelled validation rows", AMBER, AMBERBG),
        ("Stage 3 · E[repeat margin]", "XGBRegressor, reg:tweedie, power 1.5, on repeaters only", "Scale factor Σy / Σŷ fitted on validation repeaters", GREEN, GREENBG)]
for i, (t, b, c_, col, f) in enumerate(stg3):
    x = X0 + i * 4.1
    D.card(s, x, 1.65, 3.93, 2.85, fill=f)
    D.tb(s, x + 0.12, 1.72, 3.7, 0.45, t, size=15, bold=True, color=col, margins=(0, 0, 0, 0), anchor="m")
    D.tb(s, x + 0.12, 2.2, 3.7, 0.95, b, size=12.5, color=INK, margins=(0, 0, 0, 0))
    D.tb(s, x + 0.12, 3.25, 3.7, 1.1, [("Calibration", {"bold": True, "size": 11, "color": MUTED}), (c_, {"size": 12})], color=INK, margins=(0, 0, 0, 0), space=2)
    if i < 2:
        D.arrow(s, x + 3.95, 3.0, x + 4.08, 3.0)
head_card(s, X0, 4.7, 5.95, 2.1, "Hyper-parameters", ["600 trees (early stop 40), depth 6, lr 0.05", "subsample / colsample 0.85, min child weight 5", "device = cuda; CPU fallback automatic"], size=12.5)
head_card(s, X0 + 6.18, 4.7, 5.95, 2.1, "Saved artefacts", ["xgboost_cancel.json, _repeat.json, _margin.json (native)", "xgboost_hurdle.joblib (with calibrators)", f"Serving model chosen on validation MAE: {MAN['serving_model']}"], size=12.5, color=AMBER, fill=AMBERBG)

s = std("Calibration and guardrails: making probabilities usable as dollars", "Isotonic regression on validation fixes scale; the engine then floors, caps and optionally buckets", "Calibration matters because probabilities are multiplied into dollar values; a biased probability becomes a biased bid.")
rows = [["Head", "Model", "Brier raw → cal.", "Drift raw → cal."]]
for hd, nm in (("cancel", "P(cancel)"), ("repeat", "P(repeat | stay)")):
    for m, mn in (("pytorch", "PyTorch"), ("xgboost", "XGBoost")):
        v = HEADS[m][hd]
        rows.append([nm, mn, f"{v['brier_raw']:.4f} → {v['brier_cal']:.4f}", f"{v['drift_raw']:.3f} → {v['drift_cal']:.3f}"])
for m, mn in (("pytorch", "PyTorch"), ("xgboost", "XGBoost")):
    v = HEADS[m]["margin"]
    rows.append(["E[repeat margin]", mn, f"Tweedie dev {v['tweedie_dev_raw']:.2f} → {v['tweedie_dev_cal']:.2f}", f"{v['drift_raw']:.3f} → {v['drift_cal']:.3f}"])
D.table(s, X0, 1.55, 7.6, [1.8, 1.3, 2.4, 2.6], rows, size=12, align=["l", "l", "r", "r"], bold_first_col=True)
head_card(s, 8.5, 1.55, 4.23, 3.0, "Guardrail rules", ["Floor V_min = $0.50 (clamp reason: floor)", "Cap V_max = $2,500 or p99 (clamp reason: cap)", "7 log-spaced tiers (optional) for sparse campaigns"], size=12.5, color=AMBER, fill=AMBERBG)
D.img(s, ROOT / "output/plots/calibration_cancel.png", X0, 4.1, h=2.75)
D.img(s, ROOT / "output/plots/calibration_repeat.png", X0 + 3.2, 4.1, h=2.75)
D.tb(s, 8.5, 4.7, 4.23, 2.1, "Reliability curves for both models sit on the diagonal after calibration. Calibration mostly moves the repeat-margin drift and the repeat probabilities, where raw scores are least reliable.", size=12.5, color=INK, margins=(0, 0, 0, 0))

s = std("Training setup and GPU benchmark", f"RTX 3090 · {BN['torch_epochs_run']} epochs before early stop · 120,000 rows", "Benchmark. Deep model benefits ~4x from GPU; XGBoost on this size benefits little, since the data is small.")
D.img(s, A / "c_gpu.png", X0, 1.55, w=7.4, h=3.3)
rows = [["Measure", "PyTorch", "XGBoost"], ["Training time", f"{BN['torch_train_seconds']:.1f} s", f"{BN['xgb_train_seconds']:.1f} s (GPU) / {BN['xgb_cpu_seconds']:.1f} s (CPU)"], ["GPU speed-up", f"{BN['torch_speedup']:.1f}×", f"{BN['xgb_speedup']:.2f}×"],
        ["Inference (100k rows)", f"{BN['pytorch_infer_rows_per_sec']:,.0f} rows/s", f"{BN['xgboost_infer_rows_per_sec']:,.0f} rows/s"], ["Peak VRAM (training)", f"{PTm['peak_vram_mib']} MiB", "n/a"]]
D.table(s, 8.2, 1.6, 4.53, [1.7, 1.3, 2.2], rows, size=11.5, align=["l", "r", "r"], bold_first_col=True)
D.tb(s, X0, 5.05, CW, 1.7, ["The deep model is not faster than XGBoost end to end here; it wins only on GPU-vs-CPU scaling", "Both fit comfortably in 24 GB: batch scoring of 10,000 events takes ≈ 350 ms through the API", "CPU fallback keeps the system usable without CUDA (slower training, same results)"], size=13.5, bullet=True, margins=(0, 0, 0, 0), space=5)

# ======================================================================================= SECTION 5 MODEL COMPARISON
divider(5, "Model comparison across the flow", "Every model and rule signal, compared at every stage with the same holdout and the same cost draw", ["Where each model is compared", "Stage 2: model heads", "Stage 3: value signal", "Stage 4: guardrails", "Stages 5–6: business outcome", "Per-flow and overall scorecard"])


def win(a, b, hi=True, tol=0.005):
    if abs(a - b) <= tol * max(abs(a), abs(b), 1e-9):
        return "tie"
    return ("PyTorch" if (a > b) == hi else "XGBoost")


hc, hr, hm = HEADS["pytorch"], HEADS["xgboost"], None
s = std("Comparison map: which model leads at which stage", "Winner shown only when the gap exceeds 0.5% of the metric; otherwise it is a tie",
        "Matrix of stages versus models. In almost every row PyTorch and XGBoost tie. The rule baselines lose at stage 3 and stage 5.")
G_, M_, MC_, P_, X_, O_ = [SIG[n] for n in SN]
rows = [["Stage · metric", "Gross", "Margin only", "Margin × (1−Pc)", "PyTorch", "XGBoost", "Leader (learned)"],
        ["2 · AUROC cancel", "—", "—", "—", f"{HEADS['pytorch']['cancel']['auroc']:.4f}", f"{HEADS['xgboost']['cancel']['auroc']:.4f}", win(HEADS['pytorch']['cancel']['auroc'], HEADS['xgboost']['cancel']['auroc'])],
        ["2 · AUROC repeat", "—", "—", "—", f"{HEADS['pytorch']['repeat']['auroc']:.4f}", f"{HEADS['xgboost']['repeat']['auroc']:.4f}", win(HEADS['pytorch']['repeat']['auroc'], HEADS['xgboost']['repeat']['auroc'])],
        ["2 · Tweedie deviance (↓)", "—", "—", "—", f"{HEADS['pytorch']['margin']['tweedie_dev_cal']:.3f}", f"{HEADS['xgboost']['margin']['tweedie_dev_cal']:.3f}", win(HEADS['pytorch']['margin']['tweedie_dev_cal'], HEADS['xgboost']['margin']['tweedie_dev_cal'], hi=False)],
        ["3 · Spearman vs V_actual", f"{G_['spearman']:.3f}", f"{M_['spearman']:.3f}", f"{MC_['spearman']:.3f}", f"{P_['spearman']:.3f}", f"{X_['spearman']:.3f}", win(P_['spearman'], X_['spearman'])],
        ["3 · Top-decile lift", f"{G_['top_decile_lift']:.2f}", f"{M_['top_decile_lift']:.2f}", f"{MC_['top_decile_lift']:.2f}", f"{P_['top_decile_lift']:.2f}", f"{X_['top_decile_lift']:.2f}", win(P_['top_decile_lift'], X_['top_decile_lift'])],
        ["3 · Mean abs. error ($, ↓)", usd(G_['mae']), usd(M_['mae']), usd(MC_['mae']), usd(P_['mae']), usd(X_['mae']), win(P_['mae'], X_['mae'], hi=False)],
        ["5 · Net-margin ROAS", f"{G_['net_margin_roas']:.2f}", f"{M_['net_margin_roas']:.2f}", f"{MC_['net_margin_roas']:.2f}", f"{P_['net_margin_roas']:.2f}", f"{X_['net_margin_roas']:.2f}", win(P_['net_margin_roas'], X_['net_margin_roas'])],
        ["5 · Wasted-spend share (↓)", pct(G_['wasted_share']), pct(M_['wasted_share']), pct(MC_['wasted_share']), pct(P_['wasted_share']), pct(X_['wasted_share']), win(P_['wasted_share'], X_['wasted_share'], hi=False)],
        ["5 · Net-margin uplift vs gross", "0.0%", spct(M_['net_margin_uplift_pct']), spct(MC_['net_margin_uplift_pct']), spct(P_['net_margin_uplift_pct']), spct(X_['net_margin_uplift_pct']), win(P_['net_margin_uplift_pct'], X_['net_margin_uplift_pct'])]]
cl = {}
for ri, r in enumerate(rows[1:], 1):
    cl[(ri, 6)] = TEAL if r[6] != "tie" else MUTED
D.table(s, X0, 1.5, CW, [2.9, 1.1, 1.3, 1.6, 1.3, 1.3, 1.6], rows, size=12, align=["l", "r", "r", "r", "r", "r", "c"], bold_first_col=True, colors=cl, fill_h=4.1)
D.tb(s, X0, 5.75, CW, 1.1, [[("Takeaway: ", {"bold": True, "color": NAVY}), ("the learned families are interchangeable on this data; the real separations are gross vs margin-aware signals. Pick the cheaper-to-operate model (XGBoost trains in seconds and is selected on validation MAE).", {})]], size=13.5, color=INK, margins=(0, 0, 0, 0))

s = std("Stage 2 · model heads: PyTorch vs XGBoost", "Calibrated outputs on the 18,000-row holdout", "Both families rank cancel and repeat risk equally well; XGBoost is marginally better calibrated on the cancel head and Tweedie deviance.")
D.img(s, A / "c_heads.png", X0, 1.5, w=12.13, h=3.0)
rows = [["Head · metric", "PyTorch", "XGBoost", "Reading"],
        ["Cancel · Brier / drift", f"{hc['cancel']['brier_cal']:.4f} / {hc['cancel']['drift_cal']:.3f}", f"{hr['cancel']['brier_cal']:.4f} / {hr['cancel']['drift_cal']:.3f}", "XGBoost drift ≈ 1.000; PyTorch under-predicts cancels by 1.7%"],
        ["Repeat · Brier / drift", f"{hc['repeat']['brier_cal']:.4f} / {hc['repeat']['drift_cal']:.3f}", f"{hr['repeat']['brier_cal']:.4f} / {hr['repeat']['drift_cal']:.3f}", "PyTorch better calibrated on repeat; XGBoost 2.6% low"],
        ["Margin · MAE on repeaters", usd(hc['margin']['mae_cal'], 2), usd(hr['margin']['mae_cal'], 2), "Heavy tail: MAE dominated by a few big repeaters"],
        ["Margin · drift (Σŷ/Σy)", f"{hc['margin']['drift_cal']:.3f}", f"{hr['margin']['drift_cal']:.3f}", "Both slightly under-predict repeat margin"]]
D.table(s, X0, 4.6, CW, [2.4, 1.9, 1.9, 5.9], rows, size=12, align=["l", "r", "r", "l"], bold_first_col=True, fill_h=2.25)

s = std("Stage 3 · value signal: what each model implies per conversion", "Rank quality against the realised net margin (higher Spearman and lift are better)", "Six signals compared. Margin-aware signals jump over gross; models add a smaller gain; the oracle shows the ceiling.")
rows = [["Signal", "Spearman", "Top-decile lift", "Bottom-decile lift", "MAE vs V_actual", "Signal ÷ actual"]]
for n in SN:
    v = SIG[n]
    rows.append([n, f"{v['spearman']:.3f}", f"{v['top_decile_lift']:.2f}", f"{v['bottom_decile_lift']:.2f}", usd(v["mae"]), f"{v['value_drift']:.2f}"])
D.table(s, X0, 1.5, CW, [3.2, 1.3, 1.6, 1.9, 1.8, 2.3], rows, size=12.5, bold_first_col=True, row_fill={4: "E5EEFC", 5: "FCEBD3"}, fill_h=2.9)
head_card(s, X0, 4.55, 5.95, 2.25, "What the numbers say", [f"Gross: Spearman {G_['spearman']:.2f} and signal is {G_['value_drift']:.1f}× realised value", f"Margin awareness lifts Spearman to {M_['spearman']:.2f}; cancel haircut to {MC_['spearman']:.2f}", f"Learned models: {P_['spearman']:.3f} (PyTorch) vs {X_['spearman']:.3f} (XGBoost)"], size=12.5)
head_card(s, X0 + 6.18, 4.55, 5.95, 2.25, "Caution", ["Gross and margin-only MAE are not comparable in dollars to calibrated values; use the rank and business columns", f"Bottom-decile lift ≈ 0 means the lowest-scored decile truly earns ~nothing"], size=12.5, color=AMBER, fill=AMBERBG)

s = std("Stage 4 · guardrails: how often each model's values are clamped", "Floor protects negative-margin orders; cap protects pacing from whales", "Guardrail activity per model. Both models clamp about the same share; floors dominate caps.")
g_ = mc["guardrails"]
rows = [["Metric", "PyTorch", "XGBoost", "Gross baseline"], ["Floored share (V_raw < $0.50)", pct(g_["pytorch"]["floored_share"]), pct(g_["xgboost"]["floored_share"]), "n/a (no floor needed)"],
        ["Capped share (V_raw > $2,500)", pct(g_["pytorch"]["capped_share"], 2), pct(g_["xgboost"]["capped_share"], 2), "n/a"], ["Mean V_bid sent", usd(g_["pytorch"]["mean_v_bid"], 2), usd(g_["xgboost"]["mean_v_bid"], 2), usd(WF["gross"] / mc["n_holdout"], 2)],
        ["Σ V_bid / Σ gross", f"{g_['pytorch']['sum_v_bid_to_gross']:.3f}", f"{g_['xgboost']['sum_v_bid_to_gross']:.3f}", "1.000"]]
D.table(s, X0, 1.55, 7.6, [3.3, 1.4, 1.4, 2.2], rows, size=12.5, bold_first_col=True)
head_card(s, 8.5, 1.55, 4.23, 3.0, "Why both guardrails", ["Floor keeps tROAS from dropping loss-making orders (platforms ignore zero / negative values)", "Cap stops a $5,000 whale from dragging pacing"], size=12.5, color=AMBER, fill=AMBERBG)
D.img(s, ROOT / "output/plots/signal_shaping.png", X0, 3.55, w=7.6, h=3.3)
D.tb(s, 8.5, 4.75, 4.23, 2.1, [f"Both models floor {pct(g_['xgboost']['floored_share'],1)} of conversions and cap under 1%.", "The shaping histogram shows raw V (with a negative tail) next to the shaped V_bid."], size=12.5, bullet=True, margins=(0, 0, 0, 0), space=5)

s = std("Stages 5–6 · business outcome: same budget, different signal", "Fixed-budget replay on the holdout; every signal sees the same market-cost draw", "Business simulation across signals. Margin-aware bidding yields more net margin and less wasted spend for the same spend.")
D.img(s, A / "c_signals.png", X0, 1.5, w=12.13, h=3.45)
rows = [["Signal", "Acquired", "Spend", "Net margin", "Net profit", "Wasted share", "Cancel rate"]]
for n in SN:
    v = SIG[n]
    rows.append([n, f"{v['n_acquired']:,}", usd(v["spend"]), usd(v["net_margin"]), usd(v["net_profit"]), pct(v["wasted_share"]), pct(v["cancel_rate_acquired"])])
D.table(s, X0, 5.0, CW, [3.0, 1.2, 1.4, 1.6, 1.6, 1.5, 2.0], rows, size=11, bold_first_col=True, row_fill={4: "E5EEFC", 5: "FCEBD3"}, pad=0.03)

s = std("Where the uplift comes from", f"Decomposition of the {spct(X_['net_margin_uplift_pct'])} net-margin uplift (XGBoost VBB vs gross bidding)", "Uplift decomposition. Margin instead of gross is the largest piece; the cancel haircut is next; learned models and pLTV contribute little beyond that on synthetic data.")
D.img(s, A / "c_uplift_decomp.png", X0, 1.55, w=7.4, h=4.9)
up1 = M_["net_margin_uplift_pct"]; up2 = MC_["net_margin_uplift_pct"] - up1; up3 = X_["net_margin_uplift_pct"] - MC_["net_margin_uplift_pct"]; up4 = O_["net_margin_uplift_pct"] - X_["net_margin_uplift_pct"]
head_card(s, 8.3, 1.55, 4.43, 5.25, "How to read it", [f"Margin instead of gross: {spct(up1)} (a rule, no ML)", f"Cancel haircut: {spct(up2)} (needs P(cancel))", f"pLTV + learned stack: {spct(up3)} beyond the haircut", f"Headroom to oracle: {spct(up4)}", "Implication: ship the margin + cancel signal first; invest in sharper repeat / pLTV models once real repeat data exists"], size=12.5)

s = std("Per-flow comparison: every model on the 8 traced conversions", "Realised value vs the signal each system would have sent (symlog axis)", "Flow-level comparison of gross, PyTorch and XGBoost on the 8 examples, grouped by flow.")
D.img(s, A / "c_examples.png", X0, 1.5, w=12.13, h=3.4)
fm = mc["flow_mae"]
rows = [["Flow", "Scenario", "MAE gross signal", "MAE VBB PyTorch", "MAE VBB XGBoost", "Best"]]
for fid in "ABCD":
    v = fm[fid]
    best = min(("Gross", v["gross"]), ("PyTorch", v["pytorch"]), ("XGBoost", v["xgboost"]), key=lambda t: t[1])[0]
    rows.append([fid, FLOWS[fid]["title"], usd(v["gross"]), usd(v["pytorch"]), usd(v["xgboost"]), best])
D.table(s, X0, 5.0, CW, [0.7, 4.6, 1.8, 1.9, 1.9, 1.2], rows, size=12, align=["c", "l", "r", "r", "r", "c"], bold_first_col=True)
D.tb(s, X0, 6.62, CW, 0.3, "Two examples per flow: illustrative only; the holdout-wide table is the evidence.", size=11, color=MUTED, margins=(0, 0, 0, 0))

s = std("Overall scorecard: all models × all stages", "Green = best learned model at that stage; the rule baselines are shown for context", "Final scorecard. Ranking of the five signals on each stage metric.")
def rank_row(label, vals, hi=True, f=lambda v: f"{v:.3f}"):
    order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=hi)
    return [label] + [f(v) for v in vals], order
metrics_ = [("Stage 3 · Spearman", [G_["spearman"], M_["spearman"], MC_["spearman"], P_["spearman"], X_["spearman"]], True, lambda v: f"{v:.3f}"),
            ("Stage 3 · Top-decile lift", [G_["top_decile_lift"], M_["top_decile_lift"], MC_["top_decile_lift"], P_["top_decile_lift"], X_["top_decile_lift"]], True, lambda v: f"{v:.2f}"),
            ("Stage 5 · Net-margin ROAS", [G_["net_margin_roas"], M_["net_margin_roas"], MC_["net_margin_roas"], P_["net_margin_roas"], X_["net_margin_roas"]], True, lambda v: f"{v:.2f}"),
            ("Stage 5 · Wasted share (%)", [G_["wasted_share"] * 100, M_["wasted_share"] * 100, MC_["wasted_share"] * 100, P_["wasted_share"] * 100, X_["wasted_share"] * 100], False, lambda v: f"{v:.1f}"),
            ("Stage 5 · Cancel rate acquired (%)", [G_["cancel_rate_acquired"] * 100, M_["cancel_rate_acquired"] * 100, MC_["cancel_rate_acquired"] * 100, P_["cancel_rate_acquired"] * 100, X_["cancel_rate_acquired"] * 100], False, lambda v: f"{v:.1f}"),
            ("Stage 5 · Net-margin uplift (%)", [0.0, M_["net_margin_uplift_pct"] * 100, MC_["net_margin_uplift_pct"] * 100, P_["net_margin_uplift_pct"] * 100, X_["net_margin_uplift_pct"] * 100], True, lambda v: f"{v:+.1f}")]
rows = [["Metric", "Gross", "Margin only", "Margin × (1−Pc)", "VBB PyTorch", "VBB XGBoost"]]
cl = {}
for ri, (lab, vals, hi, f) in enumerate(metrics_, 1):
    rows.append([lab] + [f(v) for v in vals])
    best = max(range(3, 5), key=lambda i: vals[i]) if hi else min(range(3, 5), key=lambda i: vals[i])
    if abs(vals[3] - vals[4]) > 0.005 * max(abs(vals[3]), abs(vals[4]), 1e-9):
        cl[(ri, best + 1)] = GREEN
    top = max(range(5), key=lambda i: vals[i]) if hi else min(range(5), key=lambda i: vals[i])
D.table(s, X0, 1.55, CW, [3.2, 1.4, 1.6, 1.9, 1.9, 1.9], rows, size=13, bold_first_col=True, colors=cl)
kpi(s, X0, 4.7, 3.9, 1.5, spct(X_["net_margin_uplift_pct"]), "best learned signal vs gross", GREEN, "XGBoost VBB, serving model")
kpi(s, X0 + 4.12, 4.7, 3.9, 1.5, spct(M_["net_margin_uplift_pct"]), "margin-only rule vs gross", TEAL, "no model needed")
kpi(s, X0 + 8.24, 4.7, 3.9, 1.5, spct(O_["net_margin_uplift_pct"]), "oracle ceiling vs gross", NAVY, "perfect foresight")
D.tb(s, X0, 6.35, CW, 0.5, "Green marks the leading learned model only where the gap exceeds 0.5%; unmarked rows are ties.", size=12, color=MUTED, margins=(0, 0, 0, 0))

# ======================================================================================= SECTION 6 FLOW / STAGE / OVERALL METRICS
divider(6, "Flow, stage and overall metrics", "Four flows × two real holdout conversions, each traced through all six stages", ["Stage-level scorecard", "Worked example, stage by stage", "Flow A · kept booking", "Flow B · cancellation → retraction", "Flow C · upgrade → restatement", "Flow D · guardrails", "Overall metrics"])


def em(fid, i, st, key):
    return FLOWS[fid]["examples"][i]["stages"][st]["metrics"][key]


s = std("Stage-level scorecard (holdout, serving model)", "The metrics each stage is judged on, with the value on 18,000 unseen conversions", "One row per stage with its guarding metrics. Same numbers appear inside each flow trace.")
rows = [["Stage", "Metric 1", "Metric 2", "Metric 3", "Verdict"],
        ["1 · Ingest & features", "28 features (6 cat + 22 num)", "Train-only fit, 0 leakage checks failed", "Unknown categories → index 0", "Stable"],
        ["2 · Model scoring", f"AUROC cancel {XGm['auroc_cancel']:.3f} · repeat {XGm['auroc_repeat']:.3f}", f"Brier {XGm['brier_cancel']:.3f} / {XGm['brier_repeat']:.3f}", f"Drift {XGm['drift_cancel']:.3f} / {XGm['drift_repeat']:.3f}", "Calibrated, noise-capped"],
        ["3 · VBB valuation", f"Spearman {REF['spearman_vbb']:.3f} (gross {REF['spearman_gross']:.3f})", f"MAE {usd(REF['mae_vbb'])} (gross {usd(REF['mae_gross_signal'])})", f"Drift ΣV̂/ΣV {REF['value_drift']:.3f}", "Strong ranking"],
        ["4 · Guardrails", f"Floored {pct(REF['floored_share'])}", f"Capped {pct(REF['capped_share'],2)}", "All V_bid within [0.50, 2,500]", "Working"],
        ["5 · OCI payloads", "48 / 48 schema checks (8 examples)", "SHA-256 identifiers valid", f"≈ 20 ms scoring per order", "Valid"],
        ["6 · Post-conversion", "RETRACTION removes V_bid", "RESTATEMENT +110% / +122% (C1 / C2)", "Value-at-risk shrinks vs gross", "Closes the loop"]]
D.table(s, X0, 1.5, CW, [2.2, 3.3, 3.4, 3.0, 1.7], rows, size=12, align=["l"] * 5, bold_first_col=True, fill_h=4.1)
D.tb(s, X0, 5.75, CW, 1.0, f"Business layer on top of the stages: net-margin uplift {spct(REF['net_margin_uplift_pct'])}, wasted-spend share {pct(REF['wasted_share_gross'])} → {pct(REF['wasted_share_vbb'])}, net-margin ROAS {REF['net_margin_roas_gross']:.2f} → {REF['net_margin_roas_vbb']:.2f}, tROAS {REF['gross_troas']:.2f} → {REF['net_troas']:.2f}.", size=13.5, color=INK, margins=(0, 0, 0, 0))

s = std("Worked example, stage by stage: A1 hospitality, Gold/Platinum loyalty", f"Conversion {FLOWS['A']['examples'][0]['conversion_id']} · a kept booking", "Walk one booking through all six stages with the metric of each stage.")
a1 = FLOWS["A"]["examples"][0]
cards = [("1 Ingest & features", [f"Gross {usd(em('A',0,0,'gross_value $'),2)}", f"Margin rate {em('A',0,0,'margin rate')}", f"Immediate margin {usd(em('A',0,0,'immediate margin before risk $'),2)}", f"Lead time {em('A',0,0,'lead time (d)')} d"]),
         ("2 Model scoring", [f"P(cancel) {em('A',0,1,'P(cancel)'):.3f}", f"Observed @ this P {em('A',0,1,'holdout observed cancel rate @ this P'):.3f}", f"P(repeat) {em('A',0,1,'P(repeat | stay)'):.3f}", f"E[M] {usd(em('A',0,1,'E[repeat margin] $'),2)}"]),
         ("3 VBB valuation", [f"Haircut {usd(em('A',0,2,'cancel haircut $'),2)}", f"pLTV {usd(em('A',0,2,'pLTV uplift (γ=0.90) $'),2)}", f"V_raw {usd(em('A',0,2,'V_raw $'),2)}", f"Percentile {em('A',0,2,'V_raw percentile in holdout')}"]),
         ("4 Guardrails", [f"V_bid {usd(em('A',0,3,'V_bid $'),2)}", f"Clamped: {em('A',0,3,'clamped')}", f"Reason: {em('A',0,3,'clamp reason')}", "Range [0.50, 2,500]"]),
         ("5 OCI payloads", [f"Schema {em('A',0,4,'schema checks passed')}", "Google upload: valid", "Meta Purchase: valid", "SHA-256 id: valid"]),
         ("6 Post-conversion", ["No adjustment", f"Realised repeat {usd(em('A',0,5,'realised repeat margin 90d $'),2)}", f"V_actual {usd(a1['overall']['V_actual $'],2)}", f"Error {usd(a1['overall']['|V_bid − V_actual| $'],2)} vs gross {usd(a1['overall']['|gross − V_actual| $'],2)}"])]
for i, (t, items) in enumerate(cards):
    col, row = i % 3, i // 3
    head_card(s, X0 + col * 4.09, 1.55 + row * 2.45, 3.95, 2.3, t, items, size=13, color=[TEAL, TEAL, TEAL, TEAL, AMBER, RED][i], fill=[TEALBG, TEALBG, TEALBG, TEALBG, AMBERBG, REDBG][i])
D.tb(s, X0, 6.45, CW, 0.5, f"Overall: V_bid {usd(a1['overall']['V_bid $'],2)} vs realised {usd(a1['overall']['V_actual $'],2)} · error reduction vs gross {a1['overall']['error reduction vs gross']}", size=14, bold=True, color=NAVY, margins=(0, 0, 0, 0))


def flow_slide(fid, st_i, extra_key, extra_label):
    f = FLOWS[fid]
    s = std(f"Flow {fid} · {f['title']}", f["story"], f"Flow {fid} trace on two real holdout conversions with stage-level and overall metrics.")
    D.img(s, A / f"f{fid}_top.png", X0, 1.55, w=6.1, h=4.85)
    e0, e1 = f["examples"]
    r = lambda st, key, fmt=lambda v: v: [fmt(e0["stages"][st]["metrics"][key]), fmt(e1["stages"][st]["metrics"][key])]    # noqa: E731
    rows = [["Stage · metric", e0["label"][:2], e1["label"][:2]],
            ["1 · Gross value"] + r(0, "gross_value $", lambda v: usd(v, 2)), ["1 · Immediate margin"] + r(0, "immediate margin before risk $", lambda v: usd(v, 2)),
            ["2 · P(cancel)"] + r(1, "P(cancel)", lambda v: f"{v:.3f}"), ["2 · P(repeat | stay)"] + r(1, "P(repeat | stay)", lambda v: f"{v:.3f}"),
            ["3 · Cancel haircut"] + r(2, "cancel haircut $", lambda v: usd(v, 2)), ["3 · pLTV uplift"] + r(2, "pLTV uplift (γ=0.90) $", lambda v: usd(v, 2)),
            ["4 · V_bid (clamp)"] + [f"{usd(e['stages'][3]['metrics']['V_bid $'],2)} ({e['stages'][3]['metrics']['clamp reason']})" for e in (e0, e1)],
            ["5 · Payload checks"] + r(4, "schema checks passed"), [extra_label] + [str(e["stages"][st_i]["metrics"].get(extra_key, "—")) if not isinstance(e["stages"][st_i]["metrics"].get(extra_key), float) else usd(e["stages"][st_i]["metrics"][extra_key], 2) for e in (e0, e1)],
            ["Overall · V_actual"] + [usd(e["overall"]["V_actual $"], 2) for e in (e0, e1)], ["Overall · |V_bid − V_act|"] + [usd(e["overall"]["|V_bid − V_actual| $"], 2) for e in (e0, e1)],
            ["Overall · |gross − V_act|"] + [usd(e["overall"]["|gross − V_actual| $"], 2) for e in (e0, e1)], ["Overall · error reduction"] + [e["overall"]["error reduction vs gross"] for e in (e0, e1)]]
    D.table(s, 6.95, 1.55, 5.78, [2.5, 1.65, 1.65], rows, size=11, bold_first_col=True, pad=0.035)
    o = f["overall"]
    D.tb(s, X0, 6.5, CW, 0.45, f"Flow {fid} overall: ΣV_bid {usd(o['Σ V_bid $'],2)} vs ΣV_actual {usd(o['Σ V_actual $'],2)} · MAE VBB {usd(o['MAE VBB $'],2)} vs gross signal {usd(o['MAE gross signal $'],2)} · payload checks {o['payload checks']}", size=13, bold=True, color=NAVY, margins=(0, 0, 0, 0))


flow_slide("A", 5, "pLTV predicted $", "6 · pLTV predicted")
flow_slide("B", 5, "value removed (V_bid) $", "6 · RETRACTION value removed")
flow_slide("C", 5, "Δ value %", "6 · RESTATEMENT Δ value")
flow_slide("D", 3, "clamp adjustment $", "4 · Clamp adjustment")

# ======================================================================================= SECTION 7 STORIES
divider(7, "Scenario stories from the Streamlit app", "Eight situations told with the real screenshots: who looks at what, what the system does, what changes", ["Marketing review", "Live scoring", "Model validation", "Signal shaping", "OCI operations", "Cancellation, upgrade and guardrail flows"])


def story(title, sub, imgs, persona, situation, system, outcome, notes, imgw=7.2, imgh=5.4):
    s = std(title, sub, notes)
    y = 1.55
    for im in imgs:
        _, _, bw, bh = D.img(s, im, X0, y, w=imgw, h=imgh if len(imgs) == 1 else imgh / len(imgs) - 0.08)
        y += bh + 0.1
    x = 8.0
    D.tb(s, x, 1.55, 4.73, 0.4, persona, size=13, bold=True, color=TEAL, margins=(0, 0, 0, 0), anchor="m")
    for i, (t, b, f, c) in enumerate([("Situation", situation, LIGHT, NAVY), ("What the system does", system, TEALBG, TEAL), ("Outcome", outcome, GREENBG, GREEN)]):
        hh = [1.35, 1.9, 1.75][i]
        yy = 2.0 + [0, 1.45, 3.45][i]
        D.card(s, x, yy, 4.73, hh, fill=f)
        D.tb(s, x + 0.12, yy + 0.06, 4.5, 0.32, t, size=12.5, bold=True, color=c, margins=(0, 0, 0, 0), anchor="m")
        D.tb(s, x + 0.12, yy + 0.4, 4.5, hh - 0.45, b, size=12, color=INK, margins=(0, 0, 0, 0), space=2)
    return s


story("Story 1 · The quarterly marketing review", "Tab 1 · Executive overview: gross bidding vs VBB across channels", [A / "t1.png"], "Persona: Head of Performance Marketing",
      "Gross tROAS 4.0 hits target, yet finance reports thin margin. Which channels leak profit?", "Replays the holdout with the same budget under both signals; KPI cards show margin, wasted spend, drift and the tROAS translation.",
      f"VBB: {usd(SIM['vbb']['net_margin'])} net margin ({spct(SIM['net_margin_uplift_pct'])}), wasted spend {pct(SIM['gross']['wasted_share'])} → {pct(SIM['vbb']['wasted_share'])}, target {TR['gross_troas']:.2f} → {TR['net_troas']:.2f}. Every channel improves.", "Story 1 uses the Executive Overview tab.")
story("Story 2 · A revenue manager prices a live booking", "Tab 2 · Live scorer and margin waterfall", [A / "t2.png"], "Persona: Revenue manager, Hospitality",
      "A $640 Deluxe booking arrives: non-brand search, 45-day lead, refundable, 10% promo, new guest. Is it worth a $640 signal?", "Scores on GPU, then shows the waterfall: gross → COGS (−$432) → cancellation haircut (−$110) → +90d pLTV (+$7).",
      "P(cancel) 52.8%, P(repeat) 7.6%; value sent = $104.98, not $640. The same click would have been over-bid by 6× under gross tROAS.", "Story 2 uses the live scorer tab with default inputs.")
story("Story 3 · The data scientist signs off the models", "Tab 3 · Model diagnostics and calibration", [A / "t3.png"], "Persona: ML engineer / model risk reviewer",
      "Before shipping, the reviewer needs proof that probabilities behave like probabilities and that rankings hold on unseen data.", "Shows GPU benchmark, side-by-side metrics, reliability diagrams, Tweedie residuals and decile lift for both model families.",
      f"AUROC {XGm['auroc_cancel']:.3f} / {XGm['auroc_repeat']:.3f}, drift {XGm['drift_cancel']:.3f}; top-decile lift {XGm['top_decile_lift']:.2f}, bottom ≈ 0. Models tie, so the cheaper one (XGBoost) serves.", "Story 3 uses the diagnostics tab.", imgw=5.4, imgh=5.4)
story("Story 4 · A low-volume campaign needs a steadier signal", "Tab 4 · Batch scoring and signal-shaping lab", [A / "t4.png"], "Persona: Paid-media analyst, niche campaign",
      "Few conversions per week; a single whale booking jerks pacing and negative-margin orders disappear from the signal.", "Scores a CSV or holdout sample, then lets the analyst move the floor, cap and 7-tier bucketing and watch the distribution change.",
      f"Floor keeps {pct(REF['floored_share'])} of orders visible, cap trims {pct(REF['capped_share'],2)} whales; bucketing turns a continuous value into ≤ 7 stable tiers.", "Story 4 uses the batch and shaping tab.")
story("Story 5 · Operations ships the payloads", "Tab 5 · OCI and adjustment inspector", [A / "t5.png"], "Persona: Marketing-ops / tracking engineer",
      "Values must reach Google Ads and Meta in the exact schema, with hashed identifiers and later adjustments.", "Previews Google UploadClickConversions, UploadConversionAdjustments (RETRACTION / RESTATEMENT) and Meta CAPI JSON; one-click download.",
      "All 48 schema checks pass on the traced examples; email is lowercased and SHA-256 hashed; no raw PII leaves the system.", "Story 5 uses the OCI inspector tab.")
story("Story 6 · The risky booking cancels", "Tab 6 · Flow B: cancellation → RETRACTION", [A / "fB_bottom.png"], "Persona: Tracking engineer, B1 hospitality booking",
      f"B1 was refundable with a long lead: P(cancel) {em('B',0,1,'P(cancel)'):.2f}. It cancels 12 days after upload.", f"Uploaded at {usd(em('B',0,3,'V_bid $'),2)} (not {usd(em('B',0,0,'gross_value $'),2)}); on cancel a RETRACTION removes the value.",
      f"Value retracted {usd(em('B',0,5,'value removed (V_bid) $'),2)} vs {usd(em('B',0,5,'value a gross-bidding system would retract $'),2)} for gross bidding. Over-credit avoided {usd(em('B',0,5,'over-credit avoided vs gross $'),2)}.", "Story 6 uses flow B of the end-to-end tab.", imgw=7.2, imgh=5.0)
story("Story 7 · The guest upgrades", "Tab 6 · Flow C: upgrade → RESTATEMENT", [A / "fC_bottom.png"], "Persona: Revenue manager, C1 Deluxe → Suite",
      "Three days after booking, the guest upgrades. The original upload now understates value.", "Re-scores the upgraded order and sends a RESTATEMENT with the new value.",
      f"C1: {usd(em('C',0,5,'original V_bid $'),2)} → {usd(em('C',0,5,'restated V_bid $'),2)} ({em('C',0,5,'Δ value %')}); C2: {usd(em('C',1,5,'original V_bid $'),2)} → {usd(em('C',1,5,'restated V_bid $'),2)} ({em('C',1,5,'Δ value %')}).", "Story 7 uses flow C of the end-to-end tab.", imgw=7.2, imgh=5.0)
story("Story 8 · Guardrails protect pacing", "Tab 6 · Flow D: floor and whale cap", [A / "fD_mid.png", A / "fD_overall.png"], "Persona: Campaign manager, D1 loss-maker and D2 whale",
      f"D1 loses money before any cancel (V_raw {usd(em('D',0,3,'V_raw $'),2)}); D2 is a {usd(em('D',1,0,'gross_value $'))} penthouse whose V_raw is {usd(em('D',1,3,'V_raw $'))}.", "Floors D1 to $0.50 so tROAS still counts it; caps D2 at $2,500 so pacing is not distorted.",
      f"D1 error {usd(FLOWS['D']['examples'][0]['overall']['|V_bid − V_actual| $'],2)} vs gross {usd(FLOWS['D']['examples'][0]['overall']['|gross − V_actual| $'],2)}; D2 error {usd(FLOWS['D']['examples'][1]['overall']['|V_bid − V_actual| $'],0)} vs gross {usd(FLOWS['D']['examples'][1]['overall']['|gross − V_actual| $'],0)}.", "Story 8 uses flow D.", imgw=7.2, imgh=5.4)

# ======================================================================================= SECTION 8 RESULTS
divider(8, "Results, rollout and risks", "What changes for the business, how to roll it out safely, and what to watch", ["Overall results", "Rollout plan", "Risks and limitations", "Next steps"])
s = std("Overall results", "Holdout of 18,000 time-ordered synthetic conversions", "Headline results slide.")
for i, (v, l, sb, c) in enumerate([(spct(REF["net_margin_uplift_pct"]), "net contribution margin", "same spend, vs gross bidding", GREEN), (spct(REF["net_profit_uplift_pct"]), "net profit (margin − spend)", "simulation", GREEN), (f"{pct(REF['wasted_share_gross'])} → {pct(REF['wasted_share_vbb'])}", "wasted-spend share", "cancelled or unprofitable", GREEN),
                                    (f"{REF['net_margin_roas_gross']:.1f} → {REF['net_margin_roas_vbb']:.1f}", "net-margin ROAS", "per $ of spend", TEAL), (f"{REF['spearman_gross']:.2f} → {REF['spearman_vbb']:.2f}", "Spearman vs realised value", "gross → VBB signal", TEAL), (f"{usd(REF['mae_gross_signal'])} → {usd(REF['mae_vbb'])}", "mean abs. error vs realised", f"{(1-REF['mae_vbb']/REF['mae_gross_signal'])*100:.0f}% lower", TEAL),
                                    (f"{REF['gross_troas']:.2f} → {REF['net_troas']:.2f}", "tROAS target", "gross → net margin", AMBER), (f"{REF['auroc_cancel']:.2f} / {REF['auroc_repeat']:.2f}", "AUROC cancel / repeat", "noise-capped synthetic", AMBER)]):
    kpi(s, X0 + (i % 4) * 3.06, 1.55 + (i // 4) * 1.75, 2.93, 1.6, v, l, c, sb, vsize=28)
D.card(s, X0, 5.15, CW, 1.65, fill=LIGHT)
D.tb(s, X0 + 0.15, 5.22, CW - 0.3, 0.38, "What to conclude", size=14, bold=True, color=NAVY, margins=(0, 0, 0, 0))
D.tb(s, X0 + 0.15, 5.62, CW - 0.3, 1.15, ["Margin-aware value is clearly better than gross value at every stage that matters", "Both learned models are equal; the lift beyond a margin + cancel rule is small on synthetic data", "Validate repeat / pLTV value on real cohorts before crediting it with revenue"], size=13, bullet=True, margins=(0, 0, 0, 0), space=3)

s = std("Rollout plan: shadow, experiment, ramp", "A staged path that never exposes the whole account to an unproven signal", "Rollout phases with exit criteria.")
ph = [("Phase 0 · Prepare", ["Create a separate conversion action for V_bid", "Wire cancellations → RETRACTION, upgrades → RESTATEMENT", "Confirm consent and hashing"], "Exit: payload schema checks 100%"),
      ("Phase 1 · Shadow (2–4 weeks)", ["Upload V_bid beside gross, do not bid on it", f"Check ΣV_bid / ΣG ≈ {TR['value_to_gross_ratio']:.2f}", "Track drift ΣV̂ / ΣV in 0.9–1.1"], "Exit: drift in band, <2% floored"),
      ("Phase 2 · 50/50 experiment", [f"Test arm: net tROAS {TR['net_troas']:.2f}", "Judge on realised net margin, not platform value", "Allow 1–2 weeks learning"], "Exit: net margin ≥ control"),
      ("Phase 3 · Ramp & retrain", ["Shift budget in steps", "Retrain monthly on matured cohorts", "Alert on drift and clamp-rate shifts"], "Exit: stable for 2 cycles")]
for i, (t, items, ex) in enumerate(ph):
    x = X0 + i * 3.06
    head_card(s, x, 1.6, 2.93, 4.1, t, items, size=12, color=[TEAL, TEAL, AMBER, GREEN][i], fill=[TEALBG, TEALBG, AMBERBG, GREENBG][i])
    D.tb(s, x, 5.85, 2.93, 0.8, ex, size=12.5, bold=True, color=NAVY, margins=(0.05, 0, 0.05, 0))
    if i < 3:
        D.arrow(s, x + 2.95, 3.6, x + 3.04, 3.6)

s = std("Risks and limitations: what this deck does not prove", "Be explicit about synthetic data and a stylised simulator", "Honest limitations. These are the points a reviewer should challenge.")
head_card(s, X0, 1.55, 5.95, 2.5, "Evidence limits", ["All data is synthetic; AUROC ceiling ≈ 0.74 is set by generator noise", "Bidding results come from a stylised cost model (0.12·G^0.85 with noise), not real auctions", "8 traced examples are picked by rule: illustrative only"], color=RED, fill=REDBG, size=12.5)
head_card(s, X0 + 6.18, 1.55, 5.95, 2.5, "Model limits", ["PyTorch and XGBoost tie: no evidence to prefer deep learning here", "pLTV adds little beyond margin + cancel haircut on this data", "Repeat margin is slightly under-predicted (drift 0.96–0.99)"], color=AMBER, fill=AMBERBG, size=12.5)
head_card(s, X0, 4.25, 5.95, 2.5, "Operational risks", ["Restatement / retraction lag on the platform side", "Learning period after a target change", "XGBoost/CUDA is thread-sensitive: inference is serialised on one thread"], color=TEAL, fill=TEALBG, size=12.5)
head_card(s, X0 + 6.18, 4.25, 5.95, 2.5, "Mitigations", ["Shadow mode and 50/50 experiment before any ramp", "Weekly drift monitoring, monthly retraining", "Floors and caps bound the damage of a bad prediction"], color=GREEN, fill=GREENBG, size=12.5)

s = std("Next steps", "From demonstration to production", "Next steps.")
for i, (t, b) in enumerate([("Validate on real data", "Replace the generator with matured booking / order history and re-measure AUROC, drift and uplift."), ("Experiment design", "Pre-register the 50/50 test, success metric and minimum detectable effect."), ("Serve at scale", "Run behind a production WSGI server, one GPU worker, with health and drift alerts."),
                            ("Improve pLTV", "Add real repeat signals (loyalty, ancillaries); test survival / BG-NBD baselines."), ("B2B / SaaS variant", "Zero checkout value: bid purely on predicted lead-to-close value."), ("Containerise", "Dockerfile.gpu + compose with NVIDIA Container Toolkit.")]):
    head_card(s, X0 + (i % 3) * 4.09, 1.6 + (i // 3) * 2.6, 3.95, 2.4, f"{i+1}. {t}", b, size=13, bullet=False, color=[TEAL, AMBER, TEAL, AMBER, TEAL, AMBER][i])

# ======================================================================================= APPENDIX
divider("A", "Appendix", "Configuration, full metrics, API, repository map, payloads, method notes and tests", ["Configuration", "Full holdout metrics", "API and commands", "All 8 traced examples", "OCI payloads", "Method and verification"])
s = std("A1 · Configuration (config/config.yaml)", "Hyper-parameters, guardrails and simulation settings", "Configuration reference.")
rows = [["Area", "Setting", "Value"], ["Data", "rows · period · split", "120,000 · 420 days from 2024-01-01 · 70 / 15 / 15 time-ordered"], ["Data", "repeat window · extraction lag", "90 days · 90 days (fully matured)"],
        ["PyTorch", "emb · hidden · blocks · dropout", "8 · 192 · 3 · 0.1"], ["PyTorch", "lr · weight decay · batch · epochs · patience", "2e-3 · 1e-4 · 2,048 · 40 · 6 (AMP on CUDA)"], ["XGBoost", "trees · depth · lr · subsample", "600 (early stop 40) · 6 · 0.05 · 0.85"],
        ["Tweedie", "variance power", "1.5 (both families)"], ["VBB", "γ · V_min · V_max · cap mode · buckets", "0.90 · $0.50 · $2,500 · fixed (or p99) · 7"], ["tROAS", "gross target", "4.00"],
        ["Simulation", "budget share · cost coefficient · exponent · noise", "0.35 · 0.12 · 0.85 · 0.30"], ["API / UI", "ports · max batch", "5000 / 8501 · 10,000 events"]]
D.table(s, X0, 1.5, CW, [1.4, 4.4, 6.3], rows, size=12, align=["l", "l", "l"], bold_first_col=True, fill_h=5.2)

s = std("A2 · Full holdout metrics, both models", f"{mc['n_holdout']:,} conversions, calibrated outputs", "Complete metric table.")
keys = [("auroc_cancel", "AUROC cancel"), ("brier_cancel", "Brier cancel"), ("drift_cancel", "Drift cancel (ΣP̂/Σy)"), ("auroc_repeat", "AUROC repeat"), ("brier_repeat", "Brier repeat"), ("drift_repeat", "Drift repeat"),
        ("tweedie_deviance_margin", "Tweedie deviance (margin)"), ("margin_drift", "Margin drift (Σŷ/Σy)"), ("spearman", "Spearman V̂_bid vs V_actual"), ("top_decile_lift", "Top-decile lift"), ("bottom_decile_lift", "Bottom-decile lift"),
        ("mae", "MAE V̂_bid vs V_actual ($)"), ("calibration_drift_raw", "Value drift ΣV̂_raw/ΣV"), ("train_seconds", "Train time (s)")]
rows = [["Metric", "PyTorch", "XGBoost"]] + [[l, f"{PTm[k]:.4f}", f"{XGm[k]:.4f}"] for k, l in keys]
D.table(s, X0, 1.5, 7.2, [3.6, 1.8, 1.8], rows, size=11.5, bold_first_col=True, pad=0.035)
D.img(s, ROOT / "output/plots/model_comparison.png", 8.1, 1.55, w=4.63)
D.img(s, ROOT / "output/plots/pytorch_training_curve.png", 8.1, 3.35, w=2.9)
D.tb(s, 8.1, 6.0, 4.6, 0.9, f"Serving model: {MAN['serving_model']} (validation MAE: PyTorch {MAN['val_mae_expected_margin']['pytorch']:.2f} vs XGBoost {MAN['val_mae_expected_margin']['xgboost']:.2f}); p99 cap reference ${MAN['p99_cap']:,.0f}.", size=12, color=INK, margins=(0, 0, 0, 0))

s = std("A3 · API endpoints and commands", "Flask on :5000 with Swagger at /apidocs; every response carries latency_ms", "API reference and run commands.")
rows = [["Endpoint", "Purpose", "Notes"], ["GET /api/v1/health", "Status, device (cuda:0), VRAM, model versions", "Serving model name"], ["POST /api/v1/score/single", "Breakdown + Google OCI + Meta CAPI JSON", "422 on invalid input"], ["POST /api/v1/score/batch", "GPU batch scoring + cohort summary", "≤ 10,000 events (413 above)"],
        ["POST /api/v1/oci/adjustment", "RETRACTION / RESTATEMENT payload", "restatement_value required"], ["POST /api/v1/simulate/troas", "Net tROAS and profit uplift (holdout replay)", "gross_troas, budget_fraction"]]
D.table(s, X0, 1.5, CW, [3.3, 5.2, 3.6], rows, size=12, align=["l", "l", "l"], bold_first_col=True, fill_h=2.8)
cmds = ["python scripts/run_pipeline.py        # data → train → evaluate → plots → OCI payloads", "python scripts/build_flows.py         # 4 flows × 2 examples → output/metrics/e2e_flows.md", "python scripts/compare_models.py      # cross-model numbers used by this deck",
        "python -m src.api.app                 # API :5000  |  streamlit run ui/streamlit_app.py  # UI :8501", "python scripts/verify_e2e.py          # pytest + live API + Playwright screenshots", "python presentation/build_deck.py     # regenerate this deck"]
D.tb(s, X0, 4.45, CW, 2.35, [(c, {"mono": True}) for c in cmds], size=12, color="DCE6EF", fill="16283C", shape="round", margins=(0.2, 0.12, 0.2, 0.12), space=5)


def ex_rows(ids):
    rows = [["Example", "G", "P(cancel)", "P(repeat)", "V_raw → V_bid", "Event", "V_actual", "Err vs gross err"]]
    for fid in ids:
        for e in FLOWS[fid]["examples"]:
            st_ = e["stages"]; o = e["overall"]
            ev = {"A": "kept", "B": "retraction", "C": "restatement", "D": "clamped"}[fid]
            rows.append([e["label"], usd(st_[0]["metrics"]["gross_value $"], 2), f"{st_[1]['metrics']['P(cancel)']:.3f}", f"{st_[1]['metrics']['P(repeat | stay)']:.3f}", f"{usd(st_[3]['metrics']['V_raw $'],2)} → {usd(st_[3]['metrics']['V_bid $'],2)}",
                         ev, usd(o["V_actual $"], 2), f"{usd(o['|V_bid − V_actual| $'],2)} vs {usd(o['|gross − V_actual| $'],2)}"])
    return rows


s = std("A4 · Traced examples, flows A and B", "Every stage value for the first four examples", "Detail table for flows A and B.")
D.table(s, X0, 1.5, CW, [3.3, 1.0, 1.0, 1.0, 2.2, 1.3, 1.1, 2.3], ex_rows("AB"), size=11, align=["l", "r", "r", "r", "r", "l", "r", "r"], bold_first_col=True)
s = std("A5 · Traced examples, flows C and D", "Flow C events are re-scored upgrades; flow D examples hit the floor and the cap", "Detail table for flows C and D.")
D.table(s, X0, 1.5, CW, [3.3, 1.0, 1.0, 1.0, 2.2, 1.3, 1.1, 2.3], ex_rows("CD"), size=11, align=["l", "r", "r", "r", "r", "l", "r", "r"], bold_first_col=True)
D.tb(s, X0, 4.4, CW, 2.2, [f"C1 restated {usd(em('C',0,5,'original V_bid $'),2)} → {usd(em('C',0,5,'restated V_bid $'),2)}; C2 {usd(em('C',1,5,'original V_bid $'),2)} → {usd(em('C',1,5,'restated V_bid $'),2)} (upgrade = next tier, price × 1.45 + $60, margin +6 pts, cost × 1.15).", "Upgrades have no ground truth in the holdout: errors compare the original upload with the original outcome.", "D1 is floored from a negative V_raw; D2 is capped from V_raw above $2,500."], size=12.5, bullet=True, margins=(0, 0, 0, 0), space=5)

s = std("A6 · OCI payload examples", "Google UploadClickConversions, RETRACTION and RESTATEMENT, Meta CAPI", "Payload schemas as generated.")
g = json.loads((ROOT / "output/oci_payloads/google_upload_click_conversions.json").read_text())["conversions"][0]
ad = json.loads((ROOT / "output/oci_payloads/google_conversion_adjustments.json").read_text())["conversionAdjustments"]
mt = json.loads((ROOT / "output/oci_payloads/meta_capi_events.json").read_text())["data"][0]


def js(d_, keys=None):
    return [(f'"{k}": {json.dumps(v)[:60]}', {"mono": True}) for k, v in d_.items() if not keys or k in keys]


for i, (t, lines) in enumerate([("Google · UploadClickConversions", js(g)), ("Google · RETRACTION", js(ad[0], ["conversionAction", "adjustmentType", "adjustmentDateTime", "orderId"])), ("Google · RESTATEMENT", js(ad[1], ["adjustmentType", "orderId", "restatementValue"])),
                                 ("Meta · CAPI Purchase", [(f'"event_name": "{mt["event_name"]}"', {"mono": True}), (f'"event_time": {mt["event_time"]}', {"mono": True}), (f'"value": {mt["custom_data"]["value"]}', {"mono": True}), (f'"predicted_ltv": {mt["custom_data"]["predicted_ltv"]}', {"mono": True}), ('"user_data": {"em": [sha256], "fbc": …}', {"mono": True})])]):
    x = X0 + (i % 2) * 6.12; y = 1.55 + (i // 2) * 2.7
    D.card(s, x, y, 6.0, 2.55, fill="16283C")
    D.tb(s, x + 0.15, y + 0.08, 5.7, 0.34, t, size=13, bold=True, color=AMBER, margins=(0, 0, 0, 0), anchor="m")
    D.tb(s, x + 0.15, y + 0.5, 5.7, 2.0, lines, size=10.5, color="DCE6EF", margins=(0, 0, 0, 0), space=2)

s = std("A7 · Simulation method and assumptions", "How the business outcome in this deck is computed", "Method note for the simulator.")
head_card(s, X0, 1.55, 5.95, 5.25, "Fixed-budget replay", ["Every conversion i has a market cost c_i = 0.12 · G_i^0.85 · lognormal(0, 0.30)", "A bidder ranks conversions by signal_i / c_i (the tROAS rule) and buys in order until the budget (35% of the cost of all conversions) is spent", "Realised outcome = ground-truth net contribution margin", "Wasted spend = cost of cancelled or unprofitable (V ≤ cost) acquisitions", "All signals share the same cost draw (seed 42)"], size=13)
head_card(s, X0 + 6.18, 1.55, 5.95, 5.25, "What it can and cannot say", ["Can: compare signals fairly on the same conversions and costs", "Can: show where value comes from (margin, cancel risk, pLTV)", "Cannot: predict real auction prices, competition or learning-period effects", "Cannot: separate causal lift from selection; only an A/B test can", "Therefore: treat uplift as directional, confirm with the 50/50 experiment"], size=13, color=AMBER, fill=AMBERBG)

s = std("A8 · Testing and verification", "21 unit / integration tests and 22 end-to-end checks, all passing", "Verification summary.")
rows = [["Area", "What is verified"], ["Generator", "Repeat only if not cancelled; zero-inflated margin; M between 0.12 and 0.72; V_actual formula; lead time ↑ → cancel ↑"], ["VBB math", "Hand-computed V_raw; P_cancel = 1 → V_raw = 0; floor / cap / clamp flags; p99 cap; ≤ 7 tiers; tROAS translator"],
        ["Networks", "Tweedie ≥ 0 and 0 at match; head shapes; masked losses ignore cancelled rows; CUDA forward"], ["OCI", "Required keys, datetime format, SHA-256 and email normalisation, RETRACTION / RESTATEMENT rules, Meta fields"],
        ["API", "health, single, batch (+ 413), adjustment, tROAS, 422 validation"], ["Flows", "4 flows × 2 examples × 6 stages; D floors / caps; B retracts; C restates up"], ["Live e2e", "Servers start; all endpoints 200; Playwright captures Swagger + 6 tabs + 4 flows without exceptions"]]
D.table(s, X0, 1.5, CW, [1.7, 10.4], rows, size=12.5, align=["l", "l"], bold_first_col=True, fill_h=5.2)

# ======================================================================================= GLOSSARY
divider("G", "Glossary & abbreviations", "Domain terms, modelling and metric terms, and abbreviations with plain-language meanings", ["Advertising, hospitality and economics terms", "Value and signal terms", "Modelling and metric terms", "Abbreviations"])


def gloss(title, sub, entries, notes=""):
    s = std(title, sub, notes or "Glossary page: term, meaning, high-level definition.")
    rows = [["Term", "Meaning", "High-level definition"]] + [list(e) for e in entries]
    D.table(s, X0, 1.5, CW, [2.1, 3.0, 7.0], rows, size=11.5, align=["l", "l", "l"], bold_first_col=True, pad=0.04, fill_h=5.3)


gloss("Glossary · advertising terms", "Words used by marketers and ad platforms", [
    ("Value-Based Bidding (VBB)", "Bidding on predicted value", "The platform bids more for conversions you tell it are worth more; here value is net margin, not revenue."),
    ("tROAS / tCPA", "Target return on ad spend / cost per acquisition", "Automated bid strategies: tROAS aims for a value-per-dollar ratio, tCPA for a cost per conversion."),
    ("Gross vs net-margin tROAS", "Revenue-based vs profit-based target", f"Gross counts order value; net counts what remains after cost, cancellation and repeat. Here {TR['gross_troas']:.2f} → {TR['net_troas']:.2f}."),
    ("OCI (offline conversion import)", "Server-side conversion upload", "Sending conversions and their value to Google Ads from your own system using the click id."),
    ("Conversion adjustment", "Correcting an uploaded conversion", "RETRACTION removes a conversion (cancelled); RESTATEMENT changes its value (upgrade, ancillaries)."),
    ("CAPI (Conversions API)", "Meta's server-side events", "Sends Purchase events with value and hashed user data directly to Meta."),
    ("gclid / fbclid / fbc / fbp", "Click and browser identifiers", "Ids the platforms attach to a click so a later conversion can be matched back to the ad."),
    ("PMax (Performance Max)", "Google's automated all-channel campaign", "One campaign type that serves across Search, Display, YouTube and more with automated bidding.")])
gloss("Glossary · hospitality, retail and economics terms", "Business concepts behind the margin", [
    ("Net contribution margin", "What the order leaves after direct costs", "Gross value × margin rate − variable fulfillment cost, for orders that are kept; plus repeat margin."),
    ("Gross value (G)", "Order or booking value", "What the customer pays at checkout (after promo)."),
    ("Tier margin rate (M)", "Share of G that is margin", "12–72% in this system; higher for Suites / Flagship, lower for Standard / Base and promo-heavy orders."),
    ("Variable fulfillment cost (C_var)", "Direct cost of serving the order", "Housekeeping, payment, shipping or handling that scales with the order."),
    ("Lead time · LOS", "Days before stay · length of stay", "Long lead times and refundable rates raise cancellation risk; LOS or units scale gross value."),
    ("Refundable / promo", "Free cancellation / discount", "Refundable bookings and deep promos cancel more and repeat less."),
    ("Loyalty tier", "Membership level", "None, Silver, Gold, Platinum; higher tiers repeat more."),
    ("Whale", "Rare very large order", "A single booking so large it can destabilise pacing; handled by the cap.")])
gloss("Glossary · value and signal terms", "Terms specific to this system's valuation", [
    ("pLTV (predicted lifetime value)", "Expected future value", "Here the discounted expected 90-day repeat margin after a kept booking."),
    ("V_raw / V_bid", "Computed value / value sent", "V_raw is the formula result; V_bid is V_raw after floor, cap and optional bucketing."),
    ("Cancellation haircut", "Risk discount on immediate margin", "Multiplies immediate margin by (1 − P_cancel); shown as a deduction in the waterfall."),
    ("γ (gamma, discount)", "Weight on future value", "0.90: uncertain repeat margin counts for 90% of its expected size."),
    ("Floor V_min · cap V_max", "Lower / upper bound on V_bid", "$0.50 and $2,500: keep loss-makers visible and prevent single outliers from dominating."),
    ("Value bucketing", "Mapping values to discrete tiers", "7 log-spaced tiers for low-volume campaigns where continuous values are noisy."),
    ("tROAS translator", "Gross → net target conversion", "tROAS_net = tROAS_gross × ΣV_bid / ΣG."),
    ("Wasted spend", "Spend on cancelled or loss-making orders", "Cost of acquisitions that were cancelled or whose realised margin did not cover their cost.")])
gloss("Glossary · modelling terms", "Machine-learning concepts used in the models", [
    ("Hurdle model", "Model for zero-heavy outcomes", "First decide whether the outcome happens (cancel? repeat?), then model its size only where it does."),
    ("Multi-task network", "One model, several heads", "A shared trunk learns common patterns; separate heads predict cancel, repeat and margin."),
    ("Entity embedding", "Learned vector for a category", "Turns channel, tier, loyalty, … into short numeric vectors that capture similarity."),
    ("Tweedie loss (p = 1.5)", "Loss for skewed, zero-inflated values", "Fits non-negative data with many zeros and a heavy right tail better than squared error."),
    ("Isotonic calibration", "Monotone probability correction", "Re-maps raw scores so that 30% predictions are right about 30% of the time."),
    ("Uncertainty weighting", "Automatic task balancing", "Learns a variance per task and down-weights noisier tasks in the joint loss."),
    ("Gradient boosting (XGBoost)", "Tree ensemble", "Builds many small trees, each correcting the previous; fast on tabular data."),
    ("AMP / CUDA", "Mixed precision / NVIDIA GPU compute", "Run the network on the GPU with 16-bit maths where safe for speed and memory."),
    ("Censoring weight", "Down-weight unfinished windows", "Recent conversions whose 90-day repeat window is still open get less weight.")])
gloss("Glossary · metrics", "How results are measured", [
    ("AUROC", "Ranking quality of a probability", "Chance a random positive scores above a random negative; 0.5 = random, 1.0 = perfect."),
    ("Brier score", "Mean squared probability error", "Lower is better; penalises confident wrong predictions."),
    ("Calibration drift", "ΣPredicted / ΣActual", "1.000 means the totals match; 0.96 means 4% under-prediction."),
    ("Reliability diagram", "Predicted vs observed rate", "Points on the diagonal mean calibrated probabilities."),
    ("Decile lift", "Value of the top vs bottom 10%", "Mean realised value in a decile ÷ overall mean; a good ranking has a steep gradient."),
    ("Spearman correlation", "Rank agreement", "How well the ordering of predicted value matches the ordering of realised value."),
    ("MAE", "Mean absolute error", "Average dollar gap between the signal and the realised net margin."),
    ("Net-margin ROAS", "Margin per dollar of spend", "Realised net contribution margin ÷ ad spend for the acquired conversions.")])
rows = [["Abbreviation", "Meaning", "Abbreviation", "Meaning"],
        ["AMP", "Automatic mixed precision", "LOS", "Length of stay"], ["API", "Application programming interface", "MAE", "Mean absolute error"], ["AUROC", "Area under the ROC curve", "MLP", "Multi-layer perceptron"],
        ["BCE", "Binary cross-entropy", "OCI", "Offline conversion import"], ["CAPI", "Conversions API (Meta)", "PII", "Personally identifiable information"], ["CPU / GPU", "Central / graphics processing unit", "PMax", "Performance Max"],
        ["CUDA", "NVIDIA GPU compute platform", "ROAS / tROAS", "Return on ad spend / target ROAS"], ["C_var", "Variable fulfillment cost", "SHA-256", "Secure hash algorithm (256-bit)"], ["G / M", "Gross value / margin rate", "SiLU", "Sigmoid-weighted linear unit"],
        ["GBDT", "Gradient-boosted decision trees", "SKU", "Stock keeping unit"], ["KPI", "Key performance indicator", "tCPA", "Target cost per acquisition"], ["LTV / pLTV", "Lifetime value / predicted LTV", "VBB / VRAM", "Value-based bidding / video RAM"]]
s = std("Abbreviations", "Short forms used in this deck, the code and the README", "Abbreviation list.")
D.table(s, X0, 1.5, CW, [1.7, 4.4, 1.7, 4.3], rows, size=12.5, align=["l", "l", "l", "l"], bold_first_col=True, pad=0.05, fill_h=5.2)

# ======================================================================================= TOC, FOOTERS, SAVE
secs = [("Business context", 1), ("End-to-end architecture & flow", 2), ("Data & features", 3), ("Models", 4), ("Model comparison across the flow", 5), ("Flow, stage and overall metrics", 6),
        ("Scenario stories (Streamlit)", 7), ("Results, rollout and risks", 8), ("Appendix", "A"), ("Glossary & abbreviations", "G")]
sub = {1: "problem, value formula, where value goes", 2: "flow, specification, components, data lifecycle", 3: "dataset, domain dynamics, features", 4: "inventory, PyTorch, XGBoost, calibration, GPU",
       5: "stage-by-stage model comparison, scorecard", 6: "stage-level, flow-level and overall metrics", 7: "8 stories with real screenshots", 8: "results, rollout, risks, next steps",
       "A": "config, metrics, API, examples, payloads, tests", "G": "domain terms, modelling terms, abbreviations"}
slide_of = {n_: (n, sl) for n_, _t, n, sl in SECTIONS}
for i, (name, key) in enumerate(secs):
    col, row = divmod(i, 5)
    x, y = X0 + col * 6.12, 1.6 + row * 1.03
    n, sl = slide_of[str(key)]
    b = D.tb(toc_slide, x, y, 0.7, 0.8, str(key), size=20, bold=True, color=WHITE, fill=TEAL if col == 0 else NAVY, shape="round", align="c", anchor="m", margins=(0, 0, 0, 0))
    t = D.tb(toc_slide, x + 0.82, y, 5.1, 0.8, [(f"{name}  ·  slide {n}", {"bold": True, "size": 15, "color": NAVY}), (sub[key], {"size": 12, "color": MUTED})], margins=(0, 0, 0, 0), anchor="m", space=1)
    b.click_action.target_slide = sl
    t.click_action.target_slide = sl

from pptkit import rgb  # noqa: E402
for i, sl in enumerate(D.slides, 1):
    if i == 1:
        continue
    dark = sl.background.fill.fore_color.rgb == rgb(NAVY)
    D.cur = i
    D.tb(sl, X0, 7.08, 8, 0.3, "Value-Based Bidding · pLTV & Margin Optimization", size=10, color="8FA3B8" if dark else "8A96A3", margins=(0, 0, 0, 0), check=False)
    D.tb(sl, 11.73, 7.08, 1.0, 0.3, str(i), size=10, color="8FA3B8" if dark else "8A96A3", align="r", margins=(0, 0, 0, 0), check=False)

out = HERE / "VBB_pLTV_End_to_End.pptx"
D.prs.save(out)
print("saved", out, "slides:", len(D.slides))
print("WARNINGS:", len(WARN))
for w in WARN:
    print("  ", w)
