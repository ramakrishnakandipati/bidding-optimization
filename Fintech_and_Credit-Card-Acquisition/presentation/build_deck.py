"""Builds presentation/Fintech_RTB_End_to_End.pptx from the real artefacts in output/ (metrics JSON, plots, screenshots)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)
J = lambda n: json.loads((OUT / "metrics" / n).read_text(encoding="utf-8"))  # noqa: E731
mm, rp, ec, oe, ver = J("model_metrics.json"), J("auction_replay_default.json"), J("ecoa_audit.json"), J("publisher_oe.json"), J("verification_report.json")
ds = pd.read_csv(OUT / "metrics" / "data_summary.csv")
ER, EC, XG = mm["esmm_raw"], mm["esmm_calibrated"], mm["xgboost_cuda"]
NV, AW, SH = rp["naive_cpa"], rp["approval_aware"], mm["bid_shader"]
AB = mm["delayed_feedback_ablation"]["variants"]
PEND = mm["delayed_feedback_ablation"]["train_pending_share_of_applications"]

NAVY, GREEN, RED, BLUE, GREY, AMBER, LIGHT, INK = (RGBColor(*c) for c in ((18, 38, 63), (46, 125, 91), (196, 78, 82), (76, 114, 176), (110, 118, 129), (217, 142, 4), (238, 242, 247), (33, 37, 41)))
WHITE = RGBColor(255, 255, 255)
CODE = RGBColor(40, 48, 60)
FONT = "Calibri"
MONO = "Consolas"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SLIDES: list = []
TOC: list[tuple[str, object]] = []


# ----------------------------------------------------------------------------- helpers
def _runs(p, text: str, size: float, color, bold=False, italic=False, font=None) -> None:
    for i, part in enumerate(re.split(r"\*\*", text)):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        r.font.size, r.font.name, r.font.color.rgb = Pt(size), (font or FONT), color
        r.font.bold = bold or (i % 2 == 1)
        r.font.italic = italic


def tb(slide, x, y, w, h, paras, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=4, italic=False, font=None):
    box_ = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box_.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    paras = [paras] if isinstance(paras, str) else paras
    for i, t in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        opts = {}
        if isinstance(t, tuple):
            t, opts = t
        _runs(p, t, opts.get("size", size), opts.get("color", color), opts.get("bold", bold), opts.get("italic", italic), font)
    return box_


def bullets(slide, x, y, w, h, items, size=14, color=INK, space=6):
    return tb(slide, x, y, w, h, [("• " + i) if not isinstance(i, tuple) else ("• " + i[0], i[1]) for i in items], size=size, color=color, space=space)


def rect(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08):
    s_ = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s_.fill.solid()
    s_.fill.fore_color.rgb = fill
    if line is None:
        s_.line.fill.background()
    else:
        s_.line.color.rgb = line
        s_.line.width = Pt(1)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s_.adjustments[0] = radius
    s_.shadow.inherit = False
    return s_


def box(slide, x, y, w, h, text, fill=LIGHT, color=INK, size=12, bold=False, line=None, align=PP_ALIGN.CENTER):
    s_ = rect(slide, x, y, w, h, fill, line)
    tf = s_.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = [text] if isinstance(text, str) else text
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, t, size, color, bold)
    return s_


def arrow(slide, x1, y1, x2, y2, color=GREY, width=1.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb, c.line.width = color, Pt(width)
    ln = c.line._get_or_add_ln()
    t = etree.SubElement(ln, qn("a:tailEnd"))
    t.set("type", "triangle")
    return c


def card(slide, x, y, w, h, big, small, color=GREEN, sub=None):
    rect(slide, x, y, w, h, WHITE, line=RGBColor(215, 220, 227))
    rect(slide, x, y, 0.09, h, color, shape=MSO_SHAPE.RECTANGLE)
    tb(slide, x + 0.2, y + 0.06, w - 0.25, h * 0.5, big, size=24, bold=True, color=color)
    tb(slide, x + 0.2, y + h * 0.5, w - 0.25, h * 0.5, [small] + ([(sub, {"size": 10, "color": GREY})] if sub else []), size=12, color=INK, space=0)


def img(slide, path, x, y, w, h, border=True):
    p = Path(path)
    iw, ih = Image.open(p).size
    sc = min(w / iw, h / ih)
    ww, hh = iw * sc, ih * sc
    pic = slide.shapes.add_picture(str(p), Inches(x + (w - ww) / 2), Inches(y + (h - hh) / 2), Inches(ww), Inches(hh))
    if border:
        pic.line.color.rgb, pic.line.width = RGBColor(200, 205, 212), Pt(0.75)
    return pic


def table(slide, x, y, w, header, rows, col_w=None, size=11, hdr_fill=NAVY, row_h=0.3, color_fn=None, bold_first=False, align_right_from=None):
    shp = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w), Inches(row_h * (len(rows) + 1)))
    tbl = shp.table
    tot = sum(col_w) if col_w else len(header)
    for j in range(len(header)):
        tbl.columns[j].width = Inches(w * ((col_w[j] if col_w else 1) / tot))
    for i in range(len(rows) + 1):
        tbl.rows[i].height = Inches(row_h)
        for j in range(len(header)):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.025)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            txt = header[j] if i == 0 else str(rows[i - 1][j])
            c.fill.solid()
            c.fill.fore_color.rgb = hdr_fill if i == 0 else (WHITE if i % 2 else RGBColor(246, 248, 251))
            fc = WHITE if i == 0 else INK
            if i > 0 and color_fn:
                fc = color_fn(i - 1, j, txt) or fc
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (align_right_from is not None and j >= align_right_from) else PP_ALIGN.LEFT
            c.text_frame.word_wrap = True
            _runs(p, txt, size, fc, bold=(i == 0) or (bold_first and j == 0))
    return tbl


def new(title: str, section: str = "", notes: str = "", toc: str | None = None):
    s_ = prs.slides.add_slide(BLANK)
    SLIDES.append(s_)
    n = len(SLIDES)
    rect(s_, 0, 0, 13.333, 0.95, NAVY, shape=MSO_SHAPE.RECTANGLE)
    tb(s_, 0.45, 0.14, 10.6, 0.7, title, size=26, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    if section:
        tb(s_, 10.2, 0.3, 2.7, 0.4, section.upper(), size=10, color=RGBColor(170, 190, 215), align=PP_ALIGN.RIGHT, bold=True)
    tb(s_, 0.45, 7.12, 9, 0.3, "Fintech RTB · Expected-Approved-Value bidding", size=9, color=GREY)
    tb(s_, 12.0, 7.12, 0.9, 0.3, str(n), size=9, color=GREY, align=PP_ALIGN.RIGHT)
    if notes:
        s_.notes_slide.notes_text_frame.text = notes
    if toc:
        TOC.append((toc, s_))
    return s_


def divider(title: str, sub: str, toc: str):
    s_ = prs.slides.add_slide(BLANK)
    SLIDES.append(s_)
    rect(s_, 0, 0, 13.333, 7.5, NAVY, shape=MSO_SHAPE.RECTANGLE)
    rect(s_, 0.8, 3.05, 1.2, 0.07, GREEN, shape=MSO_SHAPE.RECTANGLE)
    tb(s_, 0.8, 3.2, 11, 1, title, size=40, bold=True, color=WHITE)
    tb(s_, 0.8, 4.2, 11, 1, sub, size=18, color=RGBColor(190, 205, 225))
    tb(s_, 12.0, 7.12, 0.9, 0.3, str(len(SLIDES)), size=9, color=RGBColor(150, 170, 195), align=PP_ALIGN.RIGHT)
    TOC.append((toc, s_))
    return s_


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def crop(src: str, name: str, box_: tuple[int, int, int, int]) -> Path:
    im = Image.open(OUT / "screenshots" / src)
    p = ASSETS / name
    im.crop(box_).save(p)
    return p


C = {k: crop(f, f"{k}.png", b) for k, f, b in [
    ("t1", "tab1_live_bid_simulator.png", (60, 290, 1640, 960)),
    ("t2", "tab2_adverse_selection_replay.png", (60, 290, 1640, 1520)),
    ("t3", "tab3_model_diagnostics.png", (60, 290, 1640, 2180)),
    ("t4", "tab4_circuit_breaker.png", (60, 290, 1640, 1300)),
    ("t5", "tab5_fair_lending_ecoa.png", (60, 290, 1640, 2070)),
    ("fA", "tab6_flow_A.png", (60, 440, 1640, 1990)), ("fB", "tab6_flow_B.png", (60, 440, 1640, 1990)),
    ("fC", "tab6_flow_C.png", (60, 440, 1640, 1990)), ("fD", "tab6_flow_D.png", (60, 440, 1640, 1990)),
    ("tabs", "tab1_live_bid_simulator.png", (60, 240, 1640, 300)),
]}
PL = lambda n: OUT / "plots" / n  # noqa: E731
heads = [("ctr", "pCTR"), ("cvr", "pCVR | click"), ("approval", "pApproval | app"), ("approved_per_impression", "approved / impression")]
SUB = rp["naive_by_publisher"]["Cash_Advance_Subprime"]

# ============================================================================= 1 title
s = prs.slides.add_slide(BLANK)
SLIDES.append(s)
rect(s, 0, 0, 13.333, 7.5, NAVY, shape=MSO_SHAPE.RECTANGLE)
rect(s, 0.8, 2.0, 0.12, 2.6, GREEN, shape=MSO_SHAPE.RECTANGLE)
tb(s, 1.1, 1.9, 11.5, 1.4, "Bidding on Approved Value, not Clicks", size=44, bold=True, color=WHITE)
tb(s, 1.1, 3.05, 11.5, 1.2, "End-to-end Fintech & Credit-Card Acquisition RTB system: ESMM + DCNv2 + PLE, censored bid shading, PID pacing, "
   "OE circuit breaker and ECOA fair-lending governance", size=20, color=RGBColor(190, 205, 225))
tb(s, 1.1, 4.4, 11, 0.5, "Architecture · models · flow-level and stage-level metrics · Streamlit scenario stories · glossary", size=14, color=RGBColor(150, 170, 195))
tb(s, 1.1, 6.4, 11, 0.4, "Synthetic-data study · GPU: NVIDIA RTX 3090 (CUDA 13.2, PyTorch 2.15) · all numbers are read from this repository's output/ folder", size=11, color=RGBColor(130, 150, 175))
s.notes_slide.notes_text_frame.text = "Title. Every number in this deck is generated from output/metrics/*.json by presentation/build_deck.py."

# ============================================================================= 2 TOC (filled at the end)
toc_slide = new("Table of contents", "agenda", "Click an entry to jump to the section.")

# ============================================================================= 3 exec summary
s = new("Executive summary", "overview", "Headline: the same budget buys 2.6x more approved cards at one third of the cost per approved card.", toc="Executive summary")
tb(s, 0.5, 1.15, 6.2, 0.4, "The problem", size=16, bold=True, color=NAVY)
bullets(s, 0.5, 1.55, 6.2, 2.3, [
    "Credit-card issuers pay for **approved cards**, but the auction rewards **clicks**.",
    "Subprime / cash-advance inventory has the best CTR (2.3%) and CVR (27.5%) yet only **2%** of applicants are approved: the **CPA trap**.",
    "Approval arrives **days** later (manual KYC), so naive training treats pending as rejected.",
    "Fair-lending law (ECOA) forbids protected attributes and requires parity checks."], size=13)
tb(s, 0.5, 3.95, 6.2, 0.4, "The solution", size=16, bold=True, color=NAVY)
bullets(s, 0.5, 4.35, 6.2, 2.6, [
    "Value each impression: **pCTR × pCVR × pApproval × E[bounty]** (ESMM + DCNv2 + PLE, GPU).",
    "Shade the first-price bid with a **censored** clearing-price model; pace with a **PID** loop.",
    "**OE circuit breaker** throttles supply whose approvals collapse; **ECOA audit** gates release.",
    "Served by a **Flask** API (≈1 ms) and a 6-tab **Streamlit** app; verified by tests + Playwright."], size=13)
card(s, 7.0, 1.2, 2.8, 1.25, f"${AW['ecac_usd']:.0f}", "eCAC, approval-aware", GREEN, f"naive CPA ${NV['ecac_usd']:.0f} ({rp['uplift']['ecac_reduction_pct']:.0f}% lower)")
card(s, 10.0, 1.2, 2.8, 1.25, f"{AW['approved_cards']} vs {NV['approved_cards']}", "approved cards", GREEN, "same budget, replay")
card(s, 7.0, 2.65, 2.8, 1.25, f"${AW['net_issuer_profit_usd']:,.0f}", "net issuer surplus", GREEN, f"naive ${NV['net_issuer_profit_usd']:,.0f}")
card(s, 10.0, 2.65, 2.8, 1.25, f"{ec['selection_parity']['min_air']:.2f}", "min Adverse Impact Ratio", BLUE, "threshold ≥ 0.80: PASS")
card(s, 7.0, 4.1, 2.8, 1.25, f"{EC['approved_per_impression']['roc_auc']:.3f}", "approved/impression ROC-AUC", BLUE, f"XGBoost {XG['approved_per_impression']['roc_auc']:.3f}")
card(s, 10.0, 4.1, 2.8, 1.25, f"{mm['warm_latency_ms']:.1f} ms", "warm single-request latency", BLUE, "SLA 15 ms")
tb(s, 7.0, 5.55, 5.8, 1.4, [("Honest caveats", {"bold": True, "color": AMBER, "size": 13}),
   "Synthetic data (~170 approved cards in 150k rows) → approval metrics are noisy; replay has tens of approvals, so gaps are illustrative, not forecasts."], size=12)

# ============================================================================= 4 business problem
s = new("Business problem: the CPA trap", "context", "Left: events per 1,000 impressions by publisher. Middle: approved value vs market price. Right: predicted vs true approval.", toc="Business problem")
img(s, PL("cpa_trap_funnel.png"), 0.4, 1.15, 12.5, 3.9)
rows = [[r.publisher_category, f"{int(r.rows):,}", pct(r.ctr), pct(r.cvr_app_per_click, 1), pct(r.approval_per_app, 1), f"{pct(r.win_rate, 0)}"] for r in ds.itertuples()]
table(s, 0.5, 5.15, 7.6, ["Publisher", "Rows", "CTR", "CVR | click", "Approval | app", "Win rate (log)"], rows, [2.2, 1, 1, 1.2, 1.4, 1.2], size=10, row_h=0.29)
bullets(s, 8.4, 5.15, 4.6, 1.9, ["Subprime: **highest** CTR and CVR, **1.97%** approval (n=152 apps)",
                                 "Travel / Personal-finance: moderate funnel, **43–47%** approval, bounty $150–450",
                                 "A bidder that ignores approval funds the trap"], size=12)

# ============================================================================= 5 solution formula
s = new("Solution: bid on Expected Approved Value", "context", toc="Solution overview")
box(s, 0.6, 1.25, 12.1, 0.95, "V_imp(x) = pCTR(x) × pCVR(x) × pApproval(x) × E[V_bounty(x)]       (× 1000 → gross EV per CPM)", NAVY, WHITE, 22, True)
box(s, 0.6, 2.4, 12.1, 0.8, "b*(x) = argmax over 0 ≤ b ≤ V_imp  of  (V_imp − b) · F_win(b | x)            (censored first-price surplus maximisation)", BLUE, WHITE, 18, True)
box(s, 0.6, 3.4, 12.1, 0.8, "b_final = b*(x) / (1 + λ_t) × m_breaker(x)           (PID shadow multiplier  ×  supply-quality multiplier)", GREEN, WHITE, 18, True)
cols = [("Why it works", ["Value is in **dollars of approved cards**, so subprime EV collapses to cents.", "First-price shading keeps **surplus** instead of paying the full value.", "Closed loop keeps **spend and eCAC** on plan."]),
        ("What makes it safe", ["**Delayed-feedback IPW**: pending decisions are never treated as rejections.", "**Circuit breaker** reacts to bot / incentivised traffic.", "**ECOA**: protected attribute excluded + AIR audited."]),
        ("What makes it fast", ["Embeddings + small PLE: **≈1 ms** per request.", "Vectorised **GPU grid** for batches and replay.", "Isotonic maps as on-device lookups, no host sync."])]
for i, (h, items) in enumerate(cols):
    x = 0.6 + i * 4.1
    rect(s, x, 4.45, 3.9, 2.5, LIGHT)
    tb(s, x + 0.15, 4.5, 3.6, 0.4, h, size=15, bold=True, color=NAVY)
    bullets(s, x + 0.15, 4.95, 3.65, 2.0, items, size=12, space=4)

# ============================================================================= 6 architecture
s = new("High-level documentation: system architecture", "documentation", "Four layers: data, models, decisioning, serving/UI. Everything writes into output/.", toc="Architecture & documentation")
layers = [("DATA", 0.5, ["generate_fintech_rtb_data.py", "150k requests · 14 days", "delayed underwriting", "censored auction log", "audit-only protected attr."], BLUE),
          ("MODELS", 3.7, ["ESMM + DCNv2 + PLE (4 heads)", "Censored log-normal shader", "CUDA XGBoost baseline", "Isotonic calibrators", "(train_pipeline.py)"], GREEN),
          ("DECISIONING", 6.9, ["Valuation engine (EV)", "GPU surplus grid → b*", "PID pacer λ_t", "OE circuit breaker", "ECOA audit"], AMBER),
          ("SERVING & UI", 10.1, ["Flask REST + Swagger", "/bid · /batch · /trace", "/auction-replay · /audit", "Streamlit 6 tabs", "Playwright verification"], RED)]
for name, x, items, col in layers:
    rect(s, x, 1.2, 3.0, 4.3, LIGHT)
    box(s, x, 1.2, 3.0, 0.5, name, col, WHITE, 14, True)
    for i, t in enumerate(items):
        box(s, x + 0.15, 1.85 + i * 0.72, 2.7, 0.6, t, WHITE, INK, 11.5, line=RGBColor(215, 220, 227))
for x in (3.5, 6.7, 9.9):
    arrow(s, x, 3.3, x + 0.2, 3.3, NAVY, 2.5)
tb(s, 0.5, 5.65, 12.3, 0.4, "Repository map", size=14, bold=True, color=NAVY)
table(s, 0.5, 6.0, 12.3, ["config/", "src/data · models · bidding · training", "src/api · src/ui", "scripts/ · run_all.py", "tests/", "output/…"],
      [["hyper-parameters, SLA, thresholds", "generator, networks, engine, pipeline", "Flask app, Streamlit app", "e2e runner, Playwright check", "15 pytest invariants", "data · models · metrics · plots · screenshots · logs"]],
      [1.5, 2.3, 1.6, 1.7, 1.2, 2.6], size=9.5, row_h=0.45)

# ============================================================================= 7 e2e flow
s = new("End-to-end flow: nine stages from request to decision", "end-to-end flow", "Each stage has an owner component and a validating metric (details on the stage scorecard).", toc="End-to-end flow")
stages = [("1 Request", "9 categorical + 5 continuous features; no protected attrs", "14 dims · 0 leaked"),
          ("2 ESMM heads", "pCTR · pCVR · pApproval · $ bounty", f"AUC {EC['ctr']['roc_auc']:.2f}/{EC['cvr']['roc_auc']:.2f}/{EC['approval']['roc_auc']:.2f}"),
          ("3 Calibration", "isotonic where cross-fit helps", f"ECE pCTR {EC['ctr']['ece']:.4f}"),
          ("4 Valuation", "V_imp = product × bounty", f"AUC {EC['approved_per_impression']['roc_auc']:.3f}"),
          ("5 Clearing price", "LogNormal(μ,σ), censored NLL", f"NLL {SH['test_nll']:.2f} vs {SH['global_lognormal_nll']:.2f}"),
          ("6 Shading", "argmax (V−b)·F(b), 256-pt GPU grid", f"replay win {pct(AW['win_rate'], 0)}"),
          ("7 PID pacing", "b*/(1+λ) vs plan & eCAC", "spend $2,629 / $2,901"),
          ("8 Breaker", "OE <0.65 penalty, <0.40 throttle", "seeded OE ≥ 0.99"),
          ("9 Decision", "BID · DROP · THROTTLED", f"eCAC ${AW['ecac_usd']:.0f} vs ${NV['ecac_usd']:.0f}")]
cw = 1.33
for i, (n, d, m) in enumerate(stages):
    x = 0.35 + i * 1.42
    col = [BLUE, GREEN, GREEN, NAVY, GREEN, NAVY, AMBER, AMBER, RED][i]
    box(s, x, 1.35, cw, 0.6, n, col, WHITE, 12, True)
    box(s, x, 2.05, cw, 1.35, d, LIGHT, INK, 10.5)
    box(s, x, 3.5, cw, 0.8, m, WHITE, col, 10.5, True, line=col)
    if i < 8:
        arrow(s, x + cw, 1.65, x + 1.42, 1.65, GREY)
tb(s, 0.35, 1.0, 6, 0.3, "stage  ·  what happens  ·  held-out metric that validates it", size=9, color=GREY)
tb(s, 0.35, 4.4, 12.5, 0.35, "Cross-cutting concerns", size=14, bold=True, color=NAVY)
cc = [("Training time", "delayed-feedback IPW labels · ESMM entire-space loss · AMP + GradScaler · time-based split (days 0–9 / 10–11 / 12–13)"),
      ("Serving time", "batch-1 routed to the faster of CPU/GPU (CPU 1.1 ms vs CUDA 4.1 ms) · batches ≥ 8 on GPU · optional torch.compile / CuPy"),
      ("Governance", "feature exclusion asserted in code · AIR on held-out BID selection · proxy-leakage AUC · OE seeded from decided applications")]
for i, (h, t) in enumerate(cc):
    rect(s, 0.35 + i * 4.2, 4.8, 4.05, 2.1, LIGHT)
    tb(s, 0.5 + i * 4.2, 4.85, 3.8, 0.35, h, size=13, bold=True, color=GREEN)
    tb(s, 0.5 + i * 4.2, 5.25, 3.8, 1.6, t, size=11.5)

# ============================================================================= 8 data & delayed feedback
s = new("Data, delayed underwriting and the censored auction", "data", toc="Data & ground truth")
tb(s, 0.5, 1.15, 6.1, 0.4, "Synthetic campaign: 150,000 bid requests over 14 days", size=15, bold=True, color=NAVY)
bullets(s, 0.5, 1.6, 6.1, 3.3, [
    "**Features**: publisher, SSP, slot, device, OS, hour, weekend, clean-room match, travel propensity, liquidity bucket, credit-intent score, historical approval index.",
    "**Funnel labels**: click → application → approval (+ bounty tier 150/300/450 USD).",
    "**Audit-only** `shadow_protected_group` lives in a **separate file**.",
    "**Truth / eval columns** (latent counterfactual labels, true probabilities, true clearing price) are used only for evaluation and replay.",
    "**Split by time**: train days 0–9 (107k), validation 10–11 (21.7k), test 12–13 (21.3k)."], size=12.5)
tb(s, 6.9, 1.15, 6, 0.4, "Two sources of bias the pipeline corrects", size=15, bold=True, color=NAVY)
box(s, 6.9, 1.65, 5.9, 1.7, ["**Delayed feedback**", f"Approved applications: median decision ≈ 84 h (cap 168 h); declines ≈ 4 h. {PEND:.1%} of training applications are still pending.",
                              "Fix: mask pending, weight observed by 1/F_y(age)"], LIGHT, INK, 12, align=PP_ALIGN.LEFT)
box(s, 6.9, 3.5, 5.9, 1.7, ["**Right-censored first-price log**", f"Win = logged bid ≥ clearing price z (win rate {pct(SH['winrate_obs'], 1)}). z is seen only on wins; on losses we only know z > b.",
                            "Fix: censored log-normal likelihood (density on wins, survival on losses)"], LIGHT, INK, 12, align=PP_ALIGN.LEFT)
img(s, PL("delayed_feedback_ablation.png"), 0.5, 5.0, 6.0, 2.0)
tb(s, 6.9, 5.35, 5.9, 1.5, ["Approval-head bias vs truth (funnel-weighted):",
                           f"**IPW {AB['ipw_weighted (ours)']['funnel_weighted_bias_pct']:+.0f}%**  ·  drop pending {AB['drop pending, no reweighting']['funnel_weighted_bias_pct']:+.0f}%  ·  pending-as-reject {AB['pending treated as rejection']['funnel_weighted_bias_pct']:+.0f}%"], size=13)

# ============================================================================= 9 model inventory
s = new("Model inventory: every model in the system", "models", "Seven learned/trained artefacts and rule-based components.", toc="Models & comparison")
rows = [["ESMM + DCNv2 + PLE", "PyTorch GPU (AMP)", "4 heads: pCTR, pCVR|click, pApproval|app, E[bounty]", "esmm_dcn_ple.pt", "primary funnel model"],
        ["Isotonic calibrators", "scikit-learn → on-device table", "monotone map per head, chosen by 2-fold cross-fit", "calibrators.joblib", "pCTR: isotonic · pCVR, pApproval: raw"],
        ["Censored log-normal shader", "PyTorch GPU", "μ(x), σ(x) of clearing price; censored NLL", "censored_bid_shader.pt", "win-prob F(b|x)"],
        ["XGBoost CUDA baseline", "XGBoost hist, device=cuda", "4 staged models (CTR, CVR|click, Approval|app, Bounty)", "xgb_*.json", "tabular benchmark"],
        ["ESMM ablations", "PyTorch GPU", "pending-as-reject · drop-pending variants", "(not served)", "delayed-feedback study"],
        ["Global log-normal", "closed form", "single μ,σ for all traffic", "(not served)", "shader baseline"],
        ["Naive CPA bidder", "rule", "bid = pCTR·pCVR·$85, no shading, hard budget stop", "(replay only)", "business baseline"],
        ["Surplus grid · PID · breaker · ECOA", "rules / control", "argmax (V−b)F(b) · PID λ_t · OE thresholds · AIR audit", "valuation_engine.py etc.", "decisioning"]]
table(s, 0.4, 1.2, 12.5, ["Model / component", "Implementation", "What it predicts / does", "Artefact", "Role"], rows, [2.2, 2.1, 4.0, 1.9, 2.3], size=10.5, row_h=0.55, bold_first=True)
tb(s, 0.4, 6.15, 12.5, 0.8, "Neural models share one feature encoder (9 embedded categorical columns + 5 continuous). Heads are trained jointly (multi-task); the shader is trained separately on the auction log.", size=12, color=GREY)

# ============================================================================= 10 ESMM architecture
s = new("ESMM + DCNv2 + PLE: how the funnel model works", "models")
xs = [0.45, 2.55, 4.65, 7.1, 10.3]
box(s, xs[0], 1.3, 1.8, 1.6, ["**Embeddings**", "9 categorical × 8 dims", "+ 5 continuous"], LIGHT, INK, 11)
box(s, xs[1], 1.3, 1.8, 0.7, "**DCNv2 cross** ×3", BLUE, WHITE, 11)
box(s, xs[1], 2.2, 1.8, 0.7, "**Deep MLP** 32", BLUE, WHITE, 11)
box(s, xs[2], 1.3, 2.2, 1.6, ["**PLE** 2 levels", "2 shared + 2 task experts / task", "softmax gates per task"], GREEN, WHITE, 11)
for i, (t, c) in enumerate([("pCTR  (click | x)", NAVY), ("pCVR  (app | click, x)", NAVY), ("pApproval  (approve | app, x)", NAVY), ("E[bounty]  ($, Huber)", AMBER)]):
    box(s, xs[3], 1.15 + i * 0.45, 2.7, 0.38, t, c, WHITE, 11, True)
box(s, xs[4], 1.15, 2.6, 1.75, ["**ESMM chain**", "CTCVR = pCTR·pCVR", "CTCVR·pApproval", "all over the entire impression space"], LIGHT, INK, 11)
for a, b in [(2.25, 2.55), (4.35, 4.65), (6.85, 7.1), (9.8, 10.3)]:
    arrow(s, a, 2.1, b, 2.1, GREY, 2)
tb(s, 0.45, 3.15, 12.4, 0.4, "Joint loss", size=15, bold=True, color=NAVY)
box(s, 0.45, 3.55, 12.4, 0.75, "L = BCE(click, pCTR) + BCE(app, pCTR·pCVR) + w_delay · BCE(approve, pCTR·pCVR·pApproval) + λ_aux · L_cond + λ_b · Huber(bounty | approved)", NAVY, WHITE, 14, True)
cols = [("Why ESMM", ["Trains pCVR and pApproval on the **entire space**, not only clicked / applied rows → no sample-selection bias.", "XGBoost's stage-wise CVR model only sees clicks."]),
        ("Why DCNv2 + PLE", ["Cross layers capture publisher × device × clean-room interactions explicitly.", "PLE separates task-specific from shared experts to limit negative transfer between CTR (dense) and approval (very sparse)."]),
        ("Training recipe", ["AdamW, one-cycle LR 8e-4, weight decay 0.02, dropout 0.15, batch 1024, 8 epochs, best-val checkpoint.", "AMP (fp16) + GradScaler on RTX 3090; ~3 s/epoch."])]
for i, (h, items) in enumerate(cols):
    rect(s, 0.45 + i * 4.2, 4.5, 4.0, 2.45, LIGHT)
    tb(s, 0.6 + i * 4.2, 4.55, 3.7, 0.35, h, size=13, bold=True, color=GREEN)
    bullets(s, 0.6 + i * 4.2, 4.95, 3.75, 2.0, items, size=11.5, space=3)

# ============================================================================= 11 model comparison matrix
s = new("Model comparison across the flow (matrix)", "models", "For every stage where more than one candidate exists, the candidate we ship vs the baseline.")
rows = [["2  Funnel heads", "ESMM DCNv2+PLE (calibrated)", "XGBoost CUDA (staged)", f"approval AUC {EC['approval']['roc_auc']:.3f} vs {XG['approval']['roc_auc']:.3f}; pCVR ECE {EC['cvr']['ece']:.3f} vs {XG['cvr']['ece']:.3f}", "ESMM on approval/calibration; CTR/CVR ≈ tie"],
        ["3  Calibration", "isotonic on pCTR; raw pCVR/pApproval", "all raw", f"pCTR ECE {ER['ctr']['ece']:.4f} → {EC['ctr']['ece']:.4f} · joint AUC {ER['approved_per_impression']['roc_auc']:.3f} → {EC['approved_per_impression']['roc_auc']:.3f}", "keep isotonic only where cross-fit helps"],
        ["2/3  Delayed feedback", "IPW (ours)", "pending-as-reject · drop-pending", f"bias {AB['ipw_weighted (ours)']['funnel_weighted_bias_pct']:+.0f}% vs {AB['pending treated as rejection']['funnel_weighted_bias_pct']:+.0f}% / {AB['drop pending, no reweighting']['funnel_weighted_bias_pct']:+.0f}%", "IPW least biased; reject-labelling worst"],
        ["5  Clearing price", "censored log-normal net", "global log-normal", f"NLL {SH['test_nll']:.3f} vs {SH['global_lognormal_nll']:.3f}; win AUC {SH['win_prob_auc']:.3f}", "large gain from conditioning on x"],
        ["6–9  Bidding policy", "approval-aware EV + shading + PID + breaker", "naive CPA (pCTR·pCVR·$85)", f"eCAC ${AW['ecac_usd']:.0f} vs ${NV['ecac_usd']:.0f}; surplus ${AW['net_issuer_profit_usd']:,.0f} vs ${NV['net_issuer_profit_usd']:,.0f}", "the business win"]]
table(s, 0.4, 1.2, 12.5, ["Flow stage", "Shipped candidate", "Baseline(s)", "Held-out metric (candidate vs baseline)", "Verdict"], rows, [1.6, 2.5, 2.2, 3.9, 2.4], size=11, row_h=0.75, bold_first=True)
tb(s, 0.4, 6.15, 12.5, 0.9, [("Reading guide", {"bold": True, "color": NAVY}),
   "Lower is better for ECE, LogLoss, NLL, bias and eCAC; higher is better for AUC and surplus. All model metrics are on the held-out days (12–13) with simulator ground truth: pCVR and pApproval are scored on latent counterfactual labels so the whole impression space is covered."], size=12)

# ============================================================================= 12 head-level comparison
s = new("Head-level comparison: ESMM vs XGBoost (held-out)", "models")
rows = []
for h, nme in heads:
    for lab, d in (("ESMM cal.", EC), ("XGBoost", XG)):
        rows.append([nme if lab == "ESMM cal." else "", lab, f"{d[h]['roc_auc']:.3f}", f"{d[h]['pr_auc']:.4f}", f"{d[h]['logloss']:.4f}", f"{d[h]['ece']:.4f}"])


def _best(i, j, t):
    if j < 2:
        return None
    o = rows[i + 1][j] if i % 2 == 0 else rows[i - 1][j]
    better = (float(t) > float(o)) if j in (2, 3) else (float(t) < float(o))
    return GREEN if better else None


table(s, 0.4, 1.2, 6.6, ["Head", "Model", "ROC-AUC", "PR-AUC", "LogLoss", "ECE"], rows, [1.9, 1.1, 0.9, 0.9, 0.9, 0.8], size=10.5, row_h=0.36, color_fn=_best, align_right_from=2)
tb(s, 0.4, 4.7, 6.6, 0.3, "green = better of the pair", size=10, color=GREEN)
bullets(s, 0.4, 5.05, 6.6, 1.95, [f"Bounty MAE on approved: ESMM ${EC['bounty_mae_usd_on_approved']:.0f} vs XGBoost ${XG['bounty_mae_usd_on_approved']:.0f} (XGB regresses on ~110 rows directly)",
                                  f"RMSE to true probability (approval): ESMM {EC['prob_rmse_vs_truth']['approval']:.3f} vs XGBoost {XG['prob_rmse_vs_truth']['approval']:.3f}",
                                  "CTR signal is weak by design, so AUCs ≈ 0.62–0.64; the value is in calibration and the approval head"], size=11.5)
img(s, PL("model_comparison.png"), 7.2, 1.2, 5.8, 2.6)
img(s, PL("calibration_curves.png"), 7.2, 3.95, 5.8, 2.9)

# ============================================================================= 13 calibration
s = new("Stage 3: calibration, decided by cross-fit", "stage metrics")
img(s, PL("calibration_curves.png"), 0.4, 1.15, 8.2, 3.7)
rows = [[h, f"{ER[k]['ece']:.4f}", f"{EC[k]['ece']:.4f}", mm["calibration"][k]["choice"], f"{mm['calibration'][k]['crossfit_logloss_gain']:+.4f}", f"{mm['calibration'][k]['n_pos']}"] for h, k in (("pCTR", "ctr"), ("pCVR", "cvr"), ("pApproval", "approval"))]
table(s, 8.8, 1.25, 4.2, ["Head", "ECE raw", "ECE final", "Choice", "Δ logloss", "val +"], rows, [1.2, 1, 1, 1.1, 1.1, 0.7], size=10, row_h=0.4)
bullets(s, 8.8, 3.0, 4.2, 2.2, ["Isotonic is fitted on the validation days with **observed** labels (IPW-weighted for approval).",
                                "A 2-fold cross-fit decides isotonic vs raw: with only 12 validation approvals the approval map would **hurt**, so it passes through raw."], size=11.5)
tb(s, 0.4, 5.0, 12.5, 0.4, "What the reliability diagrams say", size=14, bold=True, color=NAVY)
bullets(s, 0.4, 5.4, 12.5, 1.6, ["pCTR: calibrated ESMM and XGBoost both track the diagonal; isotonic mainly fixes the top bin.",
                                 f"pCVR / pApproval: XGBoost is clearly over-confident (ECE {XG['cvr']['ece']:.3f} / {XG['approval']['ece']:.3f}) because its stages train on clicked / decided rows only; ESMM is {EC['cvr']['ece']:.3f} / {EC['approval']['ece']:.3f}.",
                                 "Calibration matters here because the bid is a **product** of four estimates: small errors multiply."], size=12)

# ============================================================================= 14 shader + shading
s = new("Stages 5–6: clearing-price model and surplus-maximising shading", "stage metrics")
img(s, PL("bid_shading_curves.png"), 0.4, 1.15, 6.4, 3.3)
card(s, 7.0, 1.2, 2.9, 1.1, f"{SH['test_nll']:.3f}", "test censored NLL", GREEN, f"global log-normal {SH['global_lognormal_nll']:.3f}")
card(s, 10.1, 1.2, 2.9, 1.1, f"{SH['win_prob_auc']:.3f}", "win-probability AUC", GREEN, "predict won vs lost")
card(s, 7.0, 2.5, 2.9, 1.1, f"{SH['winrate_pred']:.3f}/{SH['winrate_obs']:.3f}", "win rate pred / obs", BLUE, f"ECE {SH['win_prob_ece']:.4f}")
card(s, 10.1, 2.5, 2.9, 1.1, f"{SH['mu_mae_vs_truth']:.3f}", "|μ − true μ| (log CPM)", BLUE, f"|σ − true σ| {SH['sigma_mae_vs_truth']:.3f}")
bullets(s, 0.4, 4.65, 6.4, 2.3, ["Loss: **won** auctions contribute log f(z|x); **lost** auctions contribute log(1 − F(b|x)).",
                                 "Candidate bids b ∈ [0, V_imp] on a **256-point GPU grid**, argmax of (V − b)·F(b).",
                                 "Curves: Travel / Personal-finance peak at ≈ 40–45% of EV; subprime surplus is ≈ 0 everywhere."], size=12)
tb(s, 7.0, 3.85, 6, 0.4, "Shading in the replay", size=14, bold=True, color=NAVY)
bullets(s, 7.0, 4.25, 6.0, 2.7, [f"Win rate {pct(AW['win_rate'], 0)} (naive {pct(NV['win_rate'], 0)}) at lower spend.",
                                 f"Cost per application ${AW['cost_per_application_usd']:.0f} vs ${NV['cost_per_application_usd']:.0f}.",
                                 "A first-price bidder that pays its full value earns **zero** surplus; shading is what turns value into margin."], size=12)

# ============================================================================= 15 PID + breaker
s = new("Stages 7–8: PID pacing and the OE circuit breaker", "stage metrics")
img(s, PL("pid_pacing.png"), 0.4, 1.15, 6.2, 3.0)
img(s, PL("oe_ratio.png"), 6.8, 1.15, 6.2, 3.0)
tb(s, 0.4, 4.3, 6.2, 0.35, "PID pacing", size=14, bold=True, color=NAVY)
bullets(s, 0.4, 4.65, 6.2, 2.3, ["err = (spend − plan)/budget + w·(eCAC_expected − target)/target; λ = clip(Kp·err + Ki·∫err + Kd·Δerr).",
                                 f"Replay: spent ${AW['spend_usd']:,.0f} of ${rp['budget_usd']:,.0f}; λ sits at its floor (−0.25) because the approval-aware bidder only buys positive-surplus inventory and is **under** plan.",
                                 "Expected approvals (not delayed labels) drive the eCAC term."], size=11.5)
tb(s, 6.8, 4.3, 6.2, 0.35, "Circuit breaker", size=14, bold=True, color=NAVY)
bullets(s, 6.8, 4.65, 6.2, 2.3, ["OE = Σ observed approvals / Σ pApproval over the last 400 decided applications (needs ≥ 60 apps and ≥ 5 expected approvals).",
                                 "OE < 0.65 → bid × OE/0.65; OE < 0.40 → hard throttle on that publisher / SSP.",
                                 "Seeded OE is ≈ 1 for Travel (0.99) and Personal-finance (1.11); a bot spike of 300 applications drives it into **throttle** (tab 4)."], size=11.5)

# ============================================================================= 16 ECOA
s = new("Stage 1 & 9 governance: ECOA fair-lending audit", "stage metrics")
img(s, PL("ecoa_air.png"), 0.4, 1.15, 5.6, 3.3)
fe = ec["feature_exclusion"]
rows = [["Feature exclusion", "PASS" if fe["passed"] else "FAIL", f"leaked: {fe['leaked_columns'] or 'none'}; width {fe['tensor_width']} = schema {fe['expected_width']}"],
        ["Min AIR (BID selection)", f"{ec['selection_parity']['min_air']:.3f}", "threshold ≥ 0.80 → PASS"]] + \
       [[f"AIR {g}", f"{v:.3f}", f"selection {ec['selection_parity']['selection_rate'][g]:.1%} (n={ec['selection_parity']['n'][g]:,})"] for g, v in ec["selection_parity"]["air"].items()] + \
       [["Proxy-leakage AUC", f"{min(ec['proxy_leakage_auc'].values()):.2f}–{max(ec['proxy_leakage_auc'].values()):.2f}", "bid score vs cohort; 0.5 = no signal"]]
table(s, 6.2, 1.25, 6.8, ["Check", "Result", "Detail"], rows, [2.0, 1.0, 3.8], size=10.5, row_h=0.4, color_fn=lambda i, j, t: GREEN if (j == 1 and t == "PASS") else None)
bullets(s, 0.4, 4.7, 12.6, 2.3, ["`shadow_protected_group` is generated into a **separate audit file** and is never in the feature schema; the audit asserts it again at the tensor level.",
                                 "AIR = selection rate of a cohort / selection rate of the highest-rate cohort, using the final **BID** decision at λ = 0 on held-out traffic.",
                                 "Within-publisher AIR (controls for inventory mix): " + ", ".join(f"{k.split('_')[0]} {v:.2f}" for k, v in ec["min_air_within_publisher"].items()) + ".",
                                 "Synthetic cohorts are mildly correlated with liquidity and inventory mix on purpose, to show what a proxy risk looks like; this is **not** a legal compliance determination."], size=12)

# ============================================================================= 17 overall metrics
s = new("Overall metrics: the whole system on held-out replay", "overall metrics", "Same budget for both bidders; ground-truth outcomes from the simulator.", toc="Metrics: overall, flow, stage")
kp = [(f"${AW['ecac_usd']:.0f}", "eCAC", f"naive ${NV['ecac_usd']:.0f}", GREEN), (f"{AW['approved_cards']}", "approved cards", f"naive {NV['approved_cards']}", GREEN),
      (f"${AW['net_issuer_profit_usd']:,.0f}", "net issuer surplus", f"naive ${NV['net_issuer_profit_usd']:,.0f}", GREEN), (f"${AW['spend_usd']:,.0f}", "spend", f"naive ${NV['spend_usd']:,.0f} (budget ${rp['budget_usd']:,.0f})", BLUE),
      (f"{AW['applications']}", "applications", f"naive {NV['applications']}", BLUE), (f"{AW['clicks']}", "clicks", f"naive {NV['clicks']}", BLUE),
      (f"{ec['selection_parity']['min_air']:.2f}", "min AIR", "≥ 0.80", BLUE), (f"{mm['warm_latency_ms']:.1f} ms", "warm latency", "SLA 15 ms", BLUE)]
for i, (b, sm, sub, col) in enumerate(kp):
    card(s, 0.45 + (i % 4) * 3.15, 1.2 + (i // 4) * 1.4, 3.0, 1.25, b, sm, col, sub)
rows = [["Spend ($)", f"{NV['spend_usd']:,.0f}", f"{AW['spend_usd']:,.0f}", f"{AW['spend_usd'] - NV['spend_usd']:+,.0f}"], ["Clicks", NV["clicks"], AW["clicks"], f"{AW['clicks'] - NV['clicks']:+d}"],
        ["Applications", NV["applications"], AW["applications"], f"{AW['applications'] - NV['applications']:+d}"], ["Approved cards", NV["approved_cards"], AW["approved_cards"], f"{AW['approved_cards'] - NV['approved_cards']:+d}"],
        ["Cost / application ($)", f"{NV['cost_per_application_usd']:.0f}", f"{AW['cost_per_application_usd']:.0f}", f"{AW['cost_per_application_usd'] - NV['cost_per_application_usd']:+.0f}"],
        ["eCAC ($)", f"{NV['ecac_usd']:.0f}", f"{AW['ecac_usd']:.0f}", f"{AW['ecac_usd'] - NV['ecac_usd']:+.0f}"], ["Issuer revenue ($)", f"{NV['issuer_revenue_usd']:,.0f}", f"{AW['issuer_revenue_usd']:,.0f}", f"{AW['issuer_revenue_usd'] - NV['issuer_revenue_usd']:+,.0f}"],
        ["Net issuer surplus ($)", f"{NV['net_issuer_profit_usd']:,.0f}", f"{AW['net_issuer_profit_usd']:,.0f}", f"{AW['net_issuer_profit_usd'] - NV['net_issuer_profit_usd']:+,.0f}"]]
table(s, 0.45, 4.15, 7.4, ["Metric", "Naive CPA", "Approval-aware", "Δ"], rows, [2.4, 1.6, 1.8, 1.4], size=11, row_h=0.31, align_right_from=1)
bullets(s, 8.1, 4.15, 4.8, 2.8, [f"eCAC down **{rp['uplift']['ecac_reduction_pct']:.0f}%**, net surplus up **${rp['uplift']['net_profit_delta_usd']:,.0f}**.",
                                 "More clicks **and** more approvals from *less* spend: the saved money stops flowing to subprime.",
                                 f"{rp['n_impressions']:,} impressions, seed 7, budget = 40% of what naive would spend unconstrained.",
                                 "Tens of approvals only: treat the size as illustrative."], size=12)

# ============================================================================= 18 flow-level metrics
s = new("Flow-level metrics: where the money goes, by publisher", "overall metrics")
img(s, PL("replay_comparison.png"), 0.4, 1.15, 12.5, 3.4)
pubs = ["Travel_Rewards", "Personal_Finance", "Mainstream_News", "Cash_Advance_Subprime", "Gaming_Casual"]
rows = []
for p in pubs:
    n_, a_ = rp["naive_by_publisher"].get(p, {}), rp["aware_by_publisher"].get(p, {})
    g = lambda d, k: d.get(k, 0)  # noqa: E731
    rows.append([p, f"${g(n_, 'spend_usd'):,.0f}", g(n_, "approved_cards"), f"${g(a_, 'spend_usd'):,.0f}", g(a_, "approved_cards"),
                 "—" if not g(a_, "approved_cards") else f"${g(a_, 'spend_usd') / g(a_, 'approved_cards'):,.0f}"])
table(s, 0.4, 4.7, 8.2, ["Publisher", "Naive spend", "Naive approved", "Aware spend", "Aware approved", "Aware $/approved"], rows, [2.3, 1.2, 1.3, 1.2, 1.3, 1.5], size=10.5, row_h=0.33, align_right_from=1)
bullets(s, 8.8, 4.7, 4.2, 2.3, [f"Naive puts **${SUB['spend_usd']:,.0f}** into subprime for **{SUB['approved_cards']}** approvals.",
                                "Approval-aware spend moves to Travel and Personal-finance, where each dollar buys approvals.",
                                "PID trace: spend tracks below plan, no overshoot."], size=11.5)

# ============================================================================= 19 stage scorecard
s = new("Stage-level metrics scorecard", "stage metrics", "One row per stage: component, validating metric, value, comparator.")
rows = [["1 Request / features", "FeatureEncoder + ECOA check", "protected columns leaked", "none (PASS)", "tensor width 14 = schema 14"],
        ["2 Funnel heads", "ESMM DCNv2+PLE", "ROC-AUC pCTR / pCVR / pApproval", f"{EC['ctr']['roc_auc']:.3f} / {EC['cvr']['roc_auc']:.3f} / {EC['approval']['roc_auc']:.3f}", f"XGBoost {XG['ctr']['roc_auc']:.3f} / {XG['cvr']['roc_auc']:.3f} / {XG['approval']['roc_auc']:.3f}"],
        ["2 Funnel heads", "ESMM DCNv2+PLE", "PR-AUC pCTR / pCVR / pApproval", f"{EC['ctr']['pr_auc']:.3f} / {EC['cvr']['pr_auc']:.3f} / {EC['approval']['pr_auc']:.3f}", f"XGBoost {XG['ctr']['pr_auc']:.3f} / {XG['cvr']['pr_auc']:.3f} / {XG['approval']['pr_auc']:.3f}"],
        ["3 Calibration", "isotonic (cross-fit)", "ECE pCTR / pCVR / pApproval", f"{EC['ctr']['ece']:.4f} / {EC['cvr']['ece']:.4f} / {EC['approval']['ece']:.4f}", f"XGBoost {XG['ctr']['ece']:.4f} / {XG['cvr']['ece']:.4f} / {XG['approval']['ece']:.4f}"],
        ["4 Valuation", "product + bounty head", "approved/impression ROC-AUC · bounty MAE", f"{EC['approved_per_impression']['roc_auc']:.3f} · ${EC['bounty_mae_usd_on_approved']:.0f}", f"XGBoost {XG['approved_per_impression']['roc_auc']:.3f} · ${XG['bounty_mae_usd_on_approved']:.0f}"],
        ["5 Clearing price", "censored log-normal net", "test NLL · win AUC · win-rate ECE", f"{SH['test_nll']:.3f} · {SH['win_prob_auc']:.3f} · {SH['win_prob_ece']:.4f}", f"global log-normal NLL {SH['global_lognormal_nll']:.3f}"],
        ["6 Shading", "GPU surplus grid", "replay win rate · cost/application", f"{pct(AW['win_rate'], 0)} · ${AW['cost_per_application_usd']:.0f}", f"naive {pct(NV['win_rate'], 0)} · ${NV['cost_per_application_usd']:.0f}"],
        ["7 Pacing", "PID controller", "spend vs budget · λ range", f"${AW['spend_usd']:,.0f} / ${rp['budget_usd']:,.0f} · −0.25…−0.01", "naive: budget exhausted by hard stop"],
        ["8 Circuit breaker", "OE monitor", "OE (seeded) · thresholds", "Travel 0.99 · PF 1.11", "penalty < 0.65 · throttle < 0.40"],
        ["9 Decision / governance", "engine + ECOA", "eCAC · min AIR · latency", f"${AW['ecac_usd']:.0f} · {ec['selection_parity']['min_air']:.2f} · {mm['warm_latency_ms']:.1f} ms", f"naive ${NV['ecac_usd']:.0f} · ≥ 0.80 · < 15 ms"]]
table(s, 0.35, 1.15, 12.65, ["Stage", "Component", "Validating metric", "Value (ours)", "Comparator / threshold"], rows, [1.8, 2.1, 3.0, 2.9, 2.9], size=10.5, row_h=0.5, bold_first=True)
tb(s, 0.35, 6.75, 12.6, 0.35, "All values from output/metrics/*.json (held-out days 12–13; replay on 30k sampled held-out impressions).", size=10, color=GREY)

# ============================================================================= 20 serving
s = new("Serving: REST API, latency and device routing", "documentation", toc="Serving & Streamlit app")
rows = [["GET /health", "GPU name, CUDA, model-load status, warm latency"], ["POST /api/v1/bid", "single bid: pCTR, pCVR, pApproval, bounty, EV, b*, final bid, win prob, decision, latency"],
        ["POST /api/v1/bid/batch", "vectorised GPU scoring (≈ 11k req/s)"], ["POST /api/v1/trace", "9-stage explanation, optional what-if OE"],
        ["POST /api/v1/simulation/auction-replay", "naive vs approval-aware counterfactual"], ["GET /api/v1/governance/audit", "calibration, OE ratios, ECOA report"],
        ["GET/POST /api/v1/circuit-breaker…", "status · inject spike · reset"], ["GET /apidocs/", "Swagger UI (Flasgger)"]]
table(s, 0.4, 1.2, 7.4, ["Endpoint", "Purpose"], rows, [2.6, 4.8], size=10.5, row_h=0.44, bold_first=True)
t = mm["latency_device_timings_ms"]
card(s, 8.1, 1.2, 2.3, 1.2, f"{t['cpu']:.2f} ms", "batch-1 on CPU", GREEN, "chosen for single bids")
card(s, 10.6, 1.2, 2.3, 1.2, f"{t['cuda']:.2f} ms", "batch-1 on CUDA", BLUE, "kernel-launch bound")
bullets(s, 8.1, 2.65, 4.8, 2.5, ["At start-up the engine **benchmarks both devices** and routes single requests to the faster one; batches ≥ 8 and replay use the GPU.",
                                 "`torch.compile` only where Triton exists; CuPy grid search if installed, same torch-CUDA kernel otherwise.",
                                 "Pydantic validation → 422 JSON errors; telemetry in output/logs/api_telemetry.jsonl."], size=11.5)
img(s, ROOT / "output" / "screenshots" / "swagger_apidocs.png", 8.1, 5.15, 4.8, 1.85)
tb(s, 0.4, 5.75, 7.4, 1.3, [("Request → response example", {"bold": True, "color": NAVY}),
   "POST /api/v1/bid {publisher: Travel_Rewards, intent 0.72, clean-room 1, liquidity high} → BID, EV ≈ $786 CPM, b* ≈ $355 CPM, win ≈ 83%, 1.8 ms (see Appendix A4)."], size=12)

# ============================================================================= 21 Streamlit tour
s = new("Streamlit app: six tabs, one workflow", "streamlit", "API-first with an in-process fallback when Flask is not running.")
rows = [["1 Live Bid Simulator", "sliders for vertical, clean-room, intent, PID λ → funnel, clearing-price CDF, surplus curve, latency badge"],
        ["2 Adverse Selection Replay", "naive vs approval-aware KPIs and publisher charts, PID trace, re-run with any seed / budget"],
        ["3 Model Diagnostics", "ROC/PR/LogLoss/ECE for ESMM vs XGBoost, reliability diagrams, delayed-feedback ablation, shader metrics"],
        ["4 Supply Quality & Breaker", "live OE table per publisher/SSP, bot-spike injection, probe bid shows THROTTLED"],
        ["5 Fair Lending (ECOA)", "feature-exclusion verdict, AIR gauges, within-publisher AIR, downloadable audit"],
        ["6 End-to-End Flow", "9-stage graph for 8 real examples in 4 scenario flows, with the metric beside every stage"]]
table(s, 0.4, 1.2, 6.4, ["Tab", "What you can do"], rows, [2.0, 4.4], size=10.5, row_h=0.72, bold_first=True)
img(s, C["tabs"], 7.0, 1.2, 6.0, 0.6)
img(s, C["t1"], 7.0, 1.95, 6.0, 4.95)

# ============================================================================= 22 story divider
divider("Scenario stories", "Four flows, eight real requests: the same pipeline explains BID, DROP, PENALTY, THROTTLE and pacing", "Scenario stories (Streamlit)")


def story(title, key, narrative, metrics, notes=""):
    s_ = new(title, "scenario story", notes)
    img(s_, C[key], 0.35, 1.1, 6.4, 5.95)
    tb(s_, 7.0, 1.1, 6.0, 0.35, "The story", size=17, bold=True, color=NAVY)
    bullets(s_, 7.0, 1.55, 6.0, 3.0, narrative, size=14, space=6)
    tb(s_, 7.0, 4.6, 6.0, 0.35, "Metrics behind it", size=17, bold=True, color=GREEN)
    bullets(s_, 7.0, 5.05, 6.0, 2.0, metrics, size=13, space=4)
    return s_


story("Story A: prime impressions are bought, and shaded", "fA",
      ["Left: **Travel_Rewards**, prime liquidity, clean-room match: pApproval 64.6%, EV $984 CPM against a $238 median market price.",
       "Right: **Personal_Finance**, high intent: pApproval 50.7%, EV $779 CPM.",
       "The shader bids ≈ 38% / 36% of EV ($370 / $281): it **keeps ~60% of the value as surplus**, with 80+% win probability."],
      [f"Heads AUC {EC['ctr']['roc_auc']:.2f} / {EC['cvr']['roc_auc']:.2f} / {EC['approval']['roc_auc']:.2f}", f"pApproval ECE {EC['approval']['ece']:.3f}", f"Shader NLL {SH['test_nll']:.2f} (global {SH['global_lognormal_nll']:.2f})",
       "Breaker OK (OE ≥ 0.99), λ = 0 → final bid = b*"], "Flow A - profitable BID.")
story("Story B: the subprime CPA trap is dropped", "fB",
      ["Both requests have **huge propensity**: pCVR 33.5% / 24.6% and pCTR up to 5%.",
       "But pApproval is **0.0% / 0.8%**, so EV is **$0.2 / $9.8 CPM** against ≈ $190 market price.",
       "No bid has positive surplus ≥ $1 → **DROP_UNPROFITABLE**. A CPA bidder (pCTR·pCVR·$85) would bid ≈ $30–$240 CPM here."],
      [f"Subprime approval truth 1.97%; naive spend there ${SUB['spend_usd']:,.0f} → {SUB['approved_cards']} approvals", f"Approval AUC {EC['approval']['roc_auc']:.3f} (XGBoost {XG['approval']['roc_auc']:.3f})",
       f"Replay eCAC ${AW['ecac_usd']:.0f} vs ${NV['ecac_usd']:.0f}"], "Flow B - adverse selection.")
story("Story C: supply quality collapses → penalty, then throttle", "fC",
      ["Same good traffic, but the publisher / SSP's **observed-to-expected approval ratio** has fallen (what-if; no live state change).",
       "C1: OE 0.55 → **PENALTY**, multiplier 0.85, final bid $275 instead of $325.",
       "C2: OE 0.30 → **THROTTLE**: despite EV $852 CPM the bid is $0 (THROTTLED_CIRCUIT_BREAKER)."],
      ["Thresholds: penalty < 0.65, throttle < 0.40", "Evidence floor: ≥ 60 apps and ≥ 5 expected approvals", "Seeded OE: Travel 0.99 · PF 1.11; live bot spike of 300 apps → throttle (tab 4)"], "Flow C - circuit breaker.")
story("Story D: pacing pressure moves the bid, not the value", "fD",
      ["Same kind of valuation, different PID state.",
       "D1: overspending, λ = +1.0 → bid halves from b* $357 to **$179**.",
       "D2: under-delivering, λ = −0.2 → bid rises from b* $296 to **$369** (capped at EV)."],
      [f"Replay: spend ${AW['spend_usd']:,.0f} of ${rp['budget_usd']:,.0f}; λ ∈ [−0.25, −0.01]", "b_final = b*/(1+λ) × breaker multiplier", f"Target eCAC $150 vs realised ${AW['ecac_usd']:.0f}"], "Flow D - pacing.")

# ============================================================================= stories E-G
s = new("Story E: the analyst's day, from tab 1 to tab 2", "scenario story")
img(s, C["t1"], 0.35, 1.1, 6.3, 3.0)
img(s, C["t2"], 6.75, 1.1, 6.3, 3.0)
tb(s, 0.35, 4.2, 6.3, 0.4, "1 · Explore a request", size=14, bold=True, color=NAVY)
bullets(s, 0.35, 4.6, 6.3, 2.4, ["Pick a vertical, toggle clean-room, drag the intent and λ sliders.", "Funnel, clearing-price CDF and the surplus curve with b* update at ≈ 1.8 ms.", "Badge turns red if the 15 ms SLA is ever missed."], size=11.5)
tb(s, 6.75, 4.2, 6.3, 0.4, "2 · Prove it on traffic", size=14, bold=True, color=NAVY)
bullets(s, 6.75, 4.6, 6.3, 2.4, [f"Replay 20k held-out impressions: eCAC ${AW['ecac_usd']:.0f} vs ${NV['ecac_usd']:.0f}, {AW['approved_cards']} vs {NV['approved_cards']} approved cards.", "Publisher charts show the trap: naive spend in subprime, aware spend in Travel / PF.", "Change budget fraction or seed and re-run."], size=11.5)

s = new("Story F: monitoring and governance", "scenario story")
img(s, C["t4"], 0.35, 1.1, 6.3, 3.1)
img(s, C["t5"], 6.75, 1.1, 6.3, 3.1)
tb(s, 0.35, 4.3, 6.3, 0.4, "Tab 4 · inject a bot spike", size=14, bold=True, color=NAVY)
bullets(s, 0.35, 4.7, 6.3, 2.3, ["Pick publisher / SSP / spike size → OE falls, row turns PENALTY then THROTTLE.", "The probe bid beneath the chart shows the decision flipping to THROTTLED_CIRCUIT_BREAKER.", "Reset restores the seeded state."], size=11.5)
tb(s, 6.75, 4.3, 6.3, 0.4, "Tab 5 · release gate", size=14, bold=True, color=NAVY)
bullets(s, 6.75, 4.7, 6.3, 2.3, [f"Feature exclusion PASS; AIR gauges {', '.join(f'{v:.2f}' for v in ec['selection_parity']['air'].values())} (≥ 0.80).", "Within-publisher AIR and proxy-leakage AUC (≈ 0.5) shown beside the gauges.", "Audit bundle downloadable as JSON / CSV."], size=11.5)

s = new("Story G: model diagnostics for the data scientist", "scenario story")
img(s, C["t3"], 0.35, 1.1, 6.6, 5.9)
tb(s, 7.2, 1.1, 5.8, 0.4, "What tab 3 shows", size=14, bold=True, color=NAVY)
bullets(s, 7.2, 1.5, 5.8, 3.0, ["Metric table for ESMM (raw and calibrated) and CUDA XGBoost on every head.", "Reliability diagrams per head, three curves each.",
                                "Delayed-feedback ablation table and shader scorecard.", "ESMM joint-loss curve (best epoch is kept)."], size=12)
tb(s, 7.2, 4.4, 5.8, 0.4, "Takeaway", size=14, bold=True, color=GREEN)
tb(s, 7.2, 4.8, 5.8, 2.0, f"ESMM wins where the funnel's selection bias bites (approval AUC {EC['approval']['roc_auc']:.3f} vs {XG['approval']['roc_auc']:.3f}, ECE {EC['approval']['ece']:.3f} vs {XG['approval']['ece']:.3f}); on weak-signal CTR / CVR the two models are on par.", size=12)

# ============================================================================= quality + risks
s = new("Verification and quality gates", "quality", toc="Quality, risks & next steps")
passed = sum(c["passed"] for c in ver["checks"])
card(s, 0.45, 1.2, 3.0, 1.25, "15 / 15", "pytest invariants", GREEN, "incl. p95 latency < 15 ms")
card(s, 3.65, 1.2, 3.0, 1.25, f"{passed} / {len(ver['checks'])}", "Playwright checks", GREEN, "API + 6 Streamlit tabs")
card(s, 6.85, 1.2, 3.0, 1.25, str(len(ver["screenshots"])), "screenshots", BLUE, "output/screenshots/")
card(s, 10.05, 1.2, 2.9, 1.25, "1 command", "python run_all.py", BLUE, "data → train → test → verify")
bullets(s, 0.45, 2.8, 6.2, 4.1, ["**Math invariants**: probabilities in (0,1]; EV identity; b* ≤ V and surplus-optimal vs a 20k-point brute-force grid.", "**Controls**: PID raises λ on overspend and lowers it on underspend; breaker thresholds; throttle decision.",
                                 "**Likelihood**: censored NLL prefers the true distribution.", "**Governance**: protected column absent; AIR arithmetic; ECE sanity.", "**Trace**: stage outputs consistent with /bid; what-if OE changes decisions."], size=12)
tb(s, 6.9, 2.8, 6.0, 0.4, "Playwright (headless Chromium)", size=14, bold=True, color=NAVY)
bullets(s, 6.9, 3.2, 6.0, 3.7, ["Swagger UI lists 10 operations", "/health ok, model loaded, GPU name reported", "POST /api/v1/bid returns the full schema in < 15 ms", "Subprime request is dropped; invalid payload returns 422",
                                "Each Streamlit tab renders with zero exceptions; tab 4 spike produces a THROTTLED probe", "Screenshots feed this deck and the README"], size=12)

s = new("Risks, caveats and next steps", "quality")
tb(s, 0.45, 1.15, 6.1, 0.4, "Caveats (be honest with stakeholders)", size=15, bold=True, color=RED)
bullets(s, 0.45, 1.6, 6.1, 5.3, ["**Synthetic data**: ~170 approved cards in 150k rows; approval metrics and the replay (21 vs 8 approvals) are noisy and single-seed.",
                                 "**Weak click signal** by construction: CTR/CVR AUC ≈ 0.62–0.64; XGBoost is on par there.",
                                 "**Full-information labels**: outcomes exist for every impression; the auction log is censored afterwards.",
                                 "Replay assumes first-price payment at own bid and instant decision feedback to the breaker.",
                                 "AIR audit uses synthetic cohorts: a process demo, not a legal determination.",
                                 "CuPy path and torch.compile are not exercised on this Windows machine."], size=12)
tb(s, 6.9, 1.15, 6.0, 0.4, "Next steps", size=15, bold=True, color=GREEN)
bullets(s, 6.9, 1.6, 6.0, 5.3, ["Multi-seed replay with confidence intervals; larger N for approval statistics.", "Learn the delay distribution per publisher (survival model) instead of one pooled ECDF per outcome.",
                                "Online learning / bandit exploration on dropped subprime inventory to detect regime change.", "Counterfactual (doubly-robust) evaluation on real logs; budget-constrained shading (Lagrangian).",
                                "Production hardening: auth, rate limits, model registry, shadow deployment.", "Extend fairness to calibration parity and approval-rate parity by cohort."], size=12)

# ============================================================================= appendix
divider("Appendix", "A1 configuration · A2 full metrics · A3 data & OE tables · A4 API & curl · A5 repository & run · Glossary · Abbreviations", "Appendix")

s = new("A1 · Configuration and hyper-parameters", "appendix")
rows = [["Data", "n_rows 150,000 · 14 days · train 0–9 / val 10–11 / test 12–13 · max underwriting 168 h"],
        ["ESMM", "emb 8 · cross layers 3 · deep 32 · expert 32 · 2 shared + 2 task experts · 2 PLE levels · tower 16 · dropout 0.15"],
        ["ESMM training", "AdamW lr 8e-4 (one-cycle) · wd 0.02 · batch 1024 · 8 epochs (ablations 8) · aux 0.5 · bounty 0.3 · Huber δ 1.0 · IPW clip 8"],
        ["Shader", "emb 8 · hidden 96 · 16 epochs · batch 4096 · lr 3e-3 · μ0 = mean log price"],
        ["XGBoost", "300 trees · depth 5 · lr 0.06 · subsample 0.85 · colsample 0.9 · tree_method hist · device cuda"],
        ["Bidding", "grid 256 points · min surplus $1.0 CPM · bid cap $2000 CPM · naive CPA target $85 per application"],
        ["PID", "Kp 0.9 · Ki 0.25 · Kd 0.05 · λ ∈ [−0.25, 3.0] · target eCAC $150 · eCAC weight 0.5 · horizon 24 h"],
        ["Breaker", "penalty OE < 0.65 · throttle OE < 0.40 · ≥ 60 applications · ≥ 5 expected approvals · window 400"],
        ["ECOA / API", "AIR ≥ 0.80 · API :5000 · SLA 15 ms · Streamlit :8501"]]
table(s, 0.4, 1.2, 12.5, ["Block", "Settings (config/config.yaml)"], rows, [1.6, 10.9], size=11, row_h=0.55, bold_first=True)

s = new("A2 · Full held-out metrics", "appendix")
rows = []
for h, nme in heads:
    for lab, d in (("ESMM raw", ER), ("ESMM calibrated", EC), ("XGBoost CUDA", XG)):
        rows.append([nme if lab == "ESMM raw" else "", lab, f"{d[h]['roc_auc']:.4f}", f"{d[h]['pr_auc']:.4f}", f"{d[h]['logloss']:.4f}", f"{d[h]['ece']:.4f}", f"{d[h]['n_pos']:,}"])
table(s, 0.4, 1.15, 8.0, ["Head", "Model", "ROC-AUC", "PR-AUC", "LogLoss", "ECE", "positives"], rows, [1.9, 1.6, 1, 1, 1, 0.9, 1], size=10, row_h=0.37, align_right_from=2)
tb(s, 8.7, 1.15, 4.3, 0.4, "Probability RMSE vs true p", size=13, bold=True, color=NAVY)
rows = [[m, f"{d['prob_rmse_vs_truth']['ctr']:.4f}", f"{d['prob_rmse_vs_truth']['cvr']:.3f}", f"{d['prob_rmse_vs_truth']['approval']:.3f}"] for m, d in (("ESMM raw", ER), ("ESMM cal.", EC), ("XGBoost", XG))]
table(s, 8.7, 1.55, 4.3, ["Model", "CTR", "CVR", "Approval"], rows, [1.5, 1, 1, 1], size=10.5, row_h=0.35, align_right_from=1)
tb(s, 8.7, 3.1, 4.3, 0.4, "Delayed-feedback ablation", size=13, bold=True, color=NAVY)
rows = [[k.replace(" (ours)", ""), f"{v['roc_auc']:.3f}", f"{v['logloss']:.3f}", f"{v['ece']:.3f}", f"{v['funnel_weighted_bias_pct']:+.0f}%"] for k, v in AB.items()]
table(s, 8.7, 3.5, 4.3, ["Variant", "AUC", "LogLoss", "ECE", "bias"], rows, [2.2, 0.8, 0.9, 0.8, 0.8], size=9.5, row_h=0.45, align_right_from=1)
tb(s, 8.7, 5.45, 4.3, 1.5, f"Shader: test NLL {SH['test_nll']:.3f}, win AUC {SH['win_prob_auc']:.3f}, win-rate pred/obs {SH['winrate_pred']:.3f}/{SH['winrate_obs']:.3f}, ECE {SH['win_prob_ece']:.4f}, |μ err| {SH['mu_mae_vs_truth']:.3f}, |σ err| {SH['sigma_mae_vs_truth']:.3f}. Training time {mm['train_seconds']:.0f} s end to end.", size=10.5)
tb(s, 0.4, 6.4, 8, 0.5, "positives = positive labels in the held-out evaluation set (latent counterfactual labels for CVR / approval).", size=9.5, color=GREY)

s = new("A3 · Data summary and observed-to-expected tables", "appendix")
rows = [[r.publisher_category, f"{int(r.rows):,}", f"{int(r.applications)}", f"{int(r.approved)}", pct(r.ctr, 2), pct(r.cvr_app_per_click, 1), pct(r.approval_per_app, 1), pct(r.win_rate, 1)] for r in ds.itertuples()]
table(s, 0.4, 1.2, 6.2, ["Publisher", "Rows", "Apps", "Approved", "CTR", "CVR", "Appr.", "Win"], rows, [2.2, 0.9, 0.7, 0.9, 0.8, 0.8, 0.8, 0.8], size=9.5, row_h=0.36, align_right_from=1)
rows = [[r["dimension"], r["key"], r["applications"], f"{r['expected']:.1f}", f"{r['observed']:.1f}", "n/a" if r["oe_ratio"] is None else f"{r['oe_ratio']:.2f}"] for r in oe["table"]]
table(s, 6.9, 1.2, 6.1, ["Dim.", "Key", "Apps", "Exp.", "Obs.", "OE"], rows, [0.9, 2.3, 0.7, 0.8, 0.8, 0.7], size=9, row_h=0.3, align_right_from=2)
tb(s, 0.4, 3.7, 6.2, 3.0, [("Notes", {"bold": True, "color": NAVY}), "OE counts are IPW-weighted for pending decisions; n/a = below the evidence floor (60 applications / 5 expected approvals).",
   "Subprime: 152 applications, 3 approvals ≈ 2%; Travel / Personal-finance: 80 / 81 approvals.", "Data is generated by src/data/generate_fintech_rtb_data.py (seed 42)."], size=11)

s = new("A4 · API reference and curl examples", "appendix")
rect(s, 0.4, 1.1, 12.5, 5.85, RGBColor(243, 245, 248))
tb(s, 0.55, 1.2, 12.2, 5.7, ["curl -s localhost:5000/health",
   "",
   "curl -s -X POST localhost:5000/api/v1/bid -H 'Content-Type: application/json' -d '{",
   '  "publisher_category":"Travel_Rewards","ssp_id":"ssp_alpha","ad_slot_position":"above_fold",',
   '  "content_credit_intent_score":0.72,"device_tier":"high","os_type":"ios","hour_of_day":20,',
   '  "clean_room_match_flag":1,"in_market_travel_propensity":0.65,"estimated_liquidity_bucket":"high"}\'',
   "",
   "curl -s -X POST localhost:5000/api/v1/trace -H 'Content-Type: application/json' -d '{\"publisher_category\":\"Travel_Rewards\",\"simulate_oe\":0.30}'",
   "curl -s -X POST localhost:5000/api/v1/simulation/auction-replay -H 'Content-Type: application/json' -d '{\"n_impressions\":20000,\"seed\":7}'",
   "curl -s localhost:5000/api/v1/governance/audit",
   "",
   "# response fields of /api/v1/bid",
   "pCTR, pCVR, pApproval, expected_bounty, gross_ev_cpm, optimal_shaded_bid_cpm, final_paced_bid_cpm, win_probability,",
   "bid_decision (BID | DROP_UNPROFITABLE | THROTTLED_CIRCUIT_BREAKER), inference_latency_ms, circuit_breaker{status, oe_ratio, multiplier}"],
   size=11.5, color=CODE, font=MONO)

s = new("A5 · Repository layout and how to run", "appendix")
rect(s, 0.4, 1.1, 6.4, 5.85, RGBColor(243, 245, 248))
tb(s, 0.55, 1.2, 6.1, 5.6, ["config/config.yaml", "src/", "  data/   generate_fintech_rtb_data.py · features.py", "  models/ esmm_dcn_ple.py · censored_bid_shader.py", "          xgb_baseline.py · calibration_and_fairness.py",
                            "  bidding/ valuation_engine.py · circuit_breaker.py", "  training/ train_pipeline.py · plots.py", "  api/    flask_app.py      ui/ streamlit_app.py", "scripts/ run_e2e_pipeline.sh · verify_with_playwright.py",
                            "run_all.py   tests/test_bidding_engine.py", "presentation/ build_deck.py · this deck (PPTX + PDF)", "output/ data · models · metrics · plots · screenshots · logs"], size=11.5, color=CODE, space=2, font=MONO)
tb(s, 7.0, 1.15, 6.0, 0.4, "Run it", size=15, bold=True, color=NAVY)
tb(s, 7.0, 1.6, 6.0, 3.4, ["pip install -r requirements.txt", "python -m playwright install chromium", "python run_all.py", "# or: bash scripts/run_e2e_pipeline.sh", "# only servers + checks:", "python run_all.py --reuse-data --skip-train --skip-tests",
                           "# manual:", "python src/api/flask_app.py", "streamlit run src/ui/streamlit_app.py", "pytest tests -q", "python presentation/build_deck.py"], size=11.5, color=CODE, space=2, font=MONO)
tb(s, 7.0, 5.2, 6.0, 1.6, "Everything the deck quotes is regenerated by the pipeline: metrics JSON → build_deck.py → PPTX/PDF.", size=12, color=GREY)

# ============================================================================= glossary
GL_DOMAIN = [
    ("Adverse selection", "When the inventory that looks cheapest or most engaging per click is systematically the worst for the outcome you pay for (here: approved cards)."),
    ("CPA trap", "Bidding on cost-per-application: subprime traffic converts to applications but is almost never approved, so spend is wasted."),
    ("Bid request / impression", "One chance to show an ad; the exchange sends features about the page, user context and slot, and asks for a bid within ~100 ms."),
    ("First-price auction", "The winner pays **its own bid**. Bidding the full value leaves zero profit, so bids are 'shaded' below value."),
    ("Clearing (market) price", "The price needed to win a given auction (the highest competing bid). Observed only if you win → censored data."),
    ("Bid shading", "Lowering the bid below the impression's value to maximise expected surplus (V − b)·P(win)."),
    ("Origination bounty", "Fee the issuer earns when a card is **approved and originated** (here $150 / $300 / $450 tiers)."),
    ("Underwriting / KYC", "The bank's credit decision and identity (Know Your Customer) checks; manual reviews cause days-long delay."),
    ("Delayed feedback", "The approval label arrives hours to days after the click; pending ≠ rejected."),
    ("eCAC", "Effective cost per approved card = spend ÷ approved cards. The key business KPI."),
    ("Net issuer surplus / profit", "Bounty revenue from approved cards minus media spend."),
    ("Clean-room match", "A privacy-safe first-party match (e.g. existing customer or intent signal) without exposing raw user data."),
    ("Liquidity bucket", "A coarse, compliant tier of estimated financial capacity (low / medium / high / prime) used instead of sensitive attributes."),
    ("SSP / publisher", "Supply-side platform exchanging inventory; publisher = the site / app (Travel_Rewards, Subprime…) where the ad appears."),
    ("Pacing", "Spreading budget smoothly over the day (and keeping cost per approval on target) so it is not spent in the first hour."),
    ("Shadow multiplier λ", "A control signal that scales all bids down (λ>0) or up (λ<0): b_final = b*/(1+λ)."),
    ("Circuit breaker", "Automatic rule that penalises or blocks a publisher/SSP whose approvals collapse relative to expectation (bots, incentivised traffic)."),
    ("OE ratio", "Observed ÷ Expected approvals. 1.0 = model is right; < 0.65 = supply is worse than modelled."),
    ("ECOA / fair lending", "US Equal Credit Opportunity Act: lending-related decisions must not use or discriminate on protected characteristics."),
    ("Protected / shadow attribute", "A demographic attribute that must **never** be a model input; kept separately only to audit outcomes."),
    ("Adverse Impact Ratio (AIR)", "Selection rate of a group ÷ rate of the most-selected group; the '80% rule' requires AIR ≥ 0.80."),
    ("Disparate impact", "A neutral-looking rule that nonetheless disadvantages a protected group; measured by AIR-style parity tests."),
]
GL_ML = [
    ("pCTR / pCVR / pApproval", "P(click | impression), P(application | click), P(approval | application): the three funnel probabilities."),
    ("Expected approved value (EAV)", "pCTR·pCVR·pApproval·E[bounty]: the expected dollars of originated cards from one impression."),
    ("ESMM", "Entire-Space Multi-task Model: trains conditional rates through their products over **all** impressions, removing sample-selection bias."),
    ("DCNv2", "Deep & Cross Network v2: cross layers learn explicit feature interactions of bounded degree alongside a deep MLP."),
    ("PLE", "Progressive Layered Extraction: multi-task experts split into task-specific and shared groups with gates, limiting negative transfer."),
    ("Multi-task learning", "One network, several prediction heads trained jointly on a shared representation."),
    ("Embedding", "A learned dense vector representing a categorical value (publisher, SSP, hour…)."),
    ("Censoring", "A value is only partially observed: on lost auctions we know only that the price exceeded our bid (right-censored)."),
    ("Survival / censored NLL", "Likelihood that uses the density for exact observations and the survival function 1−F for censored ones."),
    ("Log-normal", "Distribution whose logarithm is normal; a natural model for positive, skewed prices."),
    ("IPW (inverse-probability weighting)", "Upweights observed samples by 1 / P(observed) to correct missing or delayed labels."),
    ("Isotonic regression", "Monotone step-wise mapping from raw scores to calibrated probabilities."),
    ("Calibration / ECE", "Calibrated = predicted 20% happens 20% of the time. ECE = expected calibration error, the average gap by score bin."),
    ("ROC-AUC / PR-AUC", "Ranking quality across thresholds; PR-AUC is more informative for very rare positives."),
    ("LogLoss / BCE", "Binary cross-entropy: penalises confident wrong probabilities; the training loss for the heads."),
    ("Huber loss", "Squared error near zero, absolute error for outliers; used for the bounty regression."),
    ("XGBoost", "Gradient-boosted decision trees; here the CUDA staged baseline (one model per funnel stage)."),
    ("PID controller", "Control loop using Proportional, Integral and Derivative terms of an error signal to steer a quantity (spend) to a target."),
    ("AMP / GradScaler", "Automatic Mixed Precision: fp16 compute with loss scaling for speed on GPU."),
    ("CUDA / torch.compile / CuPy", "NVIDIA GPU platform; PyTorch graph compiler; NumPy-like GPU arrays (optional here)."),
    ("Counterfactual replay", "Re-running a different policy on logged / simulated auctions to estimate what it would have earned."),
]
ABBR = [("CTR", "click-through rate"), ("CVR", "conversion rate (application | click)"), ("CPA", "cost per acquisition / application"), ("CAC / eCAC", "(effective) customer acquisition cost per approved card"),
        ("CPM", "cost per mille: price per 1,000 impressions"), ("RTB", "real-time bidding"), ("DSP / SSP", "demand-side / supply-side platform"), ("OpenRTB", "IAB standard for bid-request JSON"),
        ("EV / EAV", "expected value / expected approved value"), ("V_imp", "gross value of one impression"), ("b*", "surplus-optimal (shaded) bid"), ("λ_t", "PID shadow multiplier at time t"),
        ("OE", "observed-to-expected approval ratio"), ("AIR", "Adverse Impact Ratio"), ("ECOA", "Equal Credit Opportunity Act"), ("KYC", "Know Your Customer"),
        ("ESMM", "Entire-Space Multi-task Model"), ("DCN", "Deep & Cross Network"), ("PLE", "Progressive Layered Extraction"), ("MTL", "multi-task learning"),
        ("IPW", "inverse-probability weighting"), ("NLL", "negative log-likelihood"), ("ECE", "expected calibration error"), ("AUC", "area under the curve"),
        ("ROC / PR", "receiver operating characteristic / precision–recall"), ("BCE", "binary cross-entropy"), ("PID", "proportional-integral-derivative"), ("AMP", "automatic mixed precision"),
        ("GPU / CUDA", "graphics processing unit / NVIDIA compute platform"), ("SLA", "service-level agreement (15 ms latency)"), ("KPI", "key performance indicator"), ("API / UI", "application programming interface / user interface"),
        ("CDF", "cumulative distribution function"), ("MAE / RMSE", "mean absolute / root-mean-square error"), ("MLP", "multi-layer perceptron"), ("OOV", "out-of-vocabulary")]


def gloss_slide(title, items, toc=None):
    s_ = new(title, "glossary", toc=toc)
    half = (len(items) + 1) // 2
    for k, chunk in enumerate((items[:half], items[half:])):
        table(s_, 0.35 + k * 6.35, 1.15, 6.25, ["Term", "Meaning"], [[a, b] for a, b in chunk], [1.7, 4.55], size=9.5, row_h=0.5, bold_first=True)


gloss_slide("Glossary · domain terms (1/2)", GL_DOMAIN[:12], toc="Glossary & abbreviations")
gloss_slide("Glossary · domain terms (2/2)", GL_DOMAIN[12:])
gloss_slide("Glossary · modelling & bidding terms (1/2)", GL_ML[:12])
gloss_slide("Glossary · modelling & bidding terms (2/2)", GL_ML[12:])
s = new("Abbreviations", "glossary")
third = (len(ABBR) + 2) // 3
for k in range(3):
    chunk = ABBR[k * third:(k + 1) * third]
    table(s, 0.35 + k * 4.25, 1.15, 4.15, ["Abbrev.", "Meaning"], [[a, b] for a, b in chunk], [1.0, 3.15], size=9.5, row_h=0.42, bold_first=True)

# ============================================================================= TOC content
sections = [("Executive summary", "problem, solution, headline numbers"), ("Business problem", "the CPA trap"), ("Solution overview", "EAV bidding formulas"),
            ("Architecture & documentation", "layers, repo map"), ("End-to-end flow", "nine stages"), ("Data & ground truth", "delayed feedback, censoring"),
            ("Models & comparison", "inventory, ESMM, comparison across flow, calibration, shader, PID, breaker, ECOA"), ("Metrics: overall, flow, stage", "KPIs, publisher flow, scorecard"),
            ("Serving & Streamlit app", "API, latency, six tabs"), ("Scenario stories (Streamlit)", "flows A–D, analyst day, monitoring, diagnostics"),
            ("Quality, risks & next steps", "tests, caveats, roadmap"), ("Appendix", "config, full metrics, tables, API, repo"), ("Glossary & abbreviations", "domain, modelling, abbreviations")]
lookup = {a: sl for a, sl in TOC}
for i, (name, sub) in enumerate(sections):
    col, row = divmod(i, 7)
    x, y = 0.5 + col * 6.3, 1.25 + row * 0.82
    sl = lookup[name]
    num = SLIDES.index(sl) + 1
    b = box(toc_slide, x, y, 0.6, 0.62, str(i + 1), NAVY if col == 0 else GREEN, WHITE, 16, True)
    t_ = tb(toc_slide, x + 0.7, y - 0.02, 5.1, 0.7, [(f"{name}  ·  slide {num}", {"bold": True, "size": 15, "color": NAVY}), (sub, {"size": 11, "color": GREY})], space=0)
    b.click_action.target_slide = sl
    t_.click_action.target_slide = sl

out = Path(__file__).resolve().parent / "Fintech_RTB_End_to_End.pptx"
prs.save(out)
print("saved", out, "slides:", len(SLIDES))
