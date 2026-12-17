// Builds the end-to-end RTB deck from the project's measured outputs. Run: node presentation/build_deck.js
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require("C:/Users/RamaKrishna/.claude/skills/synced/c4087e75-6e8c-4493-8472-1adcd2a2603e_2c02675d-fb05-4126-b416-349c05b8005e/pptx/scripts/apply_theme.js");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(ROOT, "output");
const CACHE = path.join(__dirname, ".img_cache");
fs.mkdirSync(CACHE, { recursive: true });
const J = (f) => JSON.parse(fs.readFileSync(path.join(OUT, "metrics", f), "utf8"));
const vm = J("valuation_metrics.json"), sm = J("shading_metrics.json"), cf = J("auction_counterfactual_comparison.json");
const lb = J("gpu_latency_benchmarks.json"), mc = J("model_comparison.json");
const sc = JSON.parse(fs.readFileSync(path.join(__dirname, "scenario_numbers.json"), "utf8"));
const kappa = JSON.parse(fs.readFileSync(path.join(OUT, "models", "feature_metadata.json"), "utf8")).value_calibration.toFixed(4);
const S = cf.strategies, A = S.A_static_segment, B = S.B_unshaded_dcnv2, Cc = S.C_dcnv2_bid_shading;
const f1 = (x) => x.toFixed(1), f2 = (x) => x.toFixed(2), f3 = (x) => x.toFixed(3), pc = (x, d = 0) => (x * 100).toFixed(d) + "%";
const usd = (x, d = 2) => "$" + x.toFixed(d);

const THEME = {
  name: "RTB Navy", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "0B1F3A", lt1: "FFFFFF", dk2: "1B3A5C", lt2: "F1F5F9", accent1: "1F8A9E", accent2: "E8962E", accent3: "C8414F",
            accent4: "2E9E6B", accent5: "55677F", accent6: "5B5F97", hlink: "1F8A9E", folHlink: "5B5F97" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "RTB & Programmatic Impression Valuation - End-to-End"; pres.author = "RTB Valuation Team";
const C = pres.SchemeColor;
const MX = 0.6;
const CFONT = "+mn-lt";

pres.defineSlideMaster({ title: "TITLE", background: { color: C.text1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.5, h: 2.0, fontFace: THEME.headFontFace, fontSize: 46, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.2, w: 11.5, h: 1.3, fontSize: 20, color: C.accent1, valign: "top", margin: 0 }, text: "" } } ] });
pres.defineSlideMaster({ title: "SECTION", background: { color: C.text2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.5, w: 11.5, h: 1.3, fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.5, h: 1.2, fontSize: 20, color: C.accent2, valign: "top", margin: 0 }, text: "" } } ] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 }, slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 11, color: C.accent5, align: "right" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: 12.1, h: 0.85, fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "RTB & Programmatic Impression Valuation  |  end-to-end deck", options: { x: MX, y: 7.05, w: 8, h: 0.3, fontSize: 11, color: C.accent5, margin: 0 } } } ] });

let cur = null;
function section(t) { cur = t; pres.addSection({ title: t }); }
function content(title, notes) { const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: cur }); s.addText(title, { placeholder: "title" }); if (notes) s.addNotes(notes); return s; }
function divider(num, title, sub) { section(`${num} ${title}`); const s = pres.addSlide({ masterName: "SECTION", sectionTitle: cur }); s.addText(`${num}  ${title}`, { placeholder: "title" }); s.addText(sub, { placeholder: "body" }); return s; }

// ---------- helpers
const imgCache = {};
async function prep(file, maxW = 1800) {
  const src = path.isAbsolute(file) ? file : path.join(ROOT, file);
  const key = src + maxW;
  if (imgCache[key]) return imgCache[key];
  const out = path.join(CACHE, Buffer.from(key).toString("base64").replace(/[/+=]/g, "").slice(-40) + ".png");
  const m = await sharp(src).metadata();
  await sharp(src).resize({ width: Math.min(maxW, m.width) }).png({ compressionLevel: 9 }).toFile(out);
  const m2 = await sharp(out).metadata();
  return (imgCache[key] = { path: out, w: m2.width, h: m2.height });
}
async function img(s, file, x, y, w, h, name, maxW = 1800) { // contain-fit, centered
  const i = await prep(file, maxW); const r = Math.min(w / i.w, h / i.h); const iw = i.w * r, ih = i.h * r;
  s.addImage({ path: i.path, x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih, altText: name || path.basename(file), objectName: name || path.basename(file) });
}
function card(s, x, y, w, h, fill = C.background2, name = "card") {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, objectName: name });
}
function txt(s, t, x, y, w, h, o = {}) { s.addText(t, { x, y, w, h, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true, ...o }); }
function bullets(s, items, x, y, w, h, o = {}) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: o.gap ?? 8 } }));
  s.addText(runs, { x, y, w, h, fontSize: o.fontSize ?? 16, color: C.text1, valign: "top", margin: 0, isTextBox: true });
}
function stat(s, x, y, w, value, label, color = C.accent1, vs = 40) {
  card(s, x, y, w, 1.45, C.background2, "stat-" + label);
  txt(s, value, x + 0.15, y + 0.12, w - 0.3, 0.75, { fontSize: vs, bold: true, color, fontFace: THEME.headFontFace, valign: "middle" });
  txt(s, label, x + 0.15, y + 0.9, w - 0.3, 0.5, { fontSize: 13, color: C.accent5 });
}
function tbl(s, head, rows, x, y, w, colW, o = {}) {
  const fs = o.fontSize ?? 13, rh = o.rowH ?? 0.36;
  const hr = head.map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: fs, valign: "middle", align: "left" } }));
  const body = rows.map((r, ri) => r.map((t, ci) => {
    const isObj = typeof t === "object" && t !== null;
    return { text: isObj ? t.text : String(t), options: { fontSize: fs, color: C.text1, valign: "middle", align: ci === 0 ? "left" : (o.align ?? "left"), bold: ci === 0 || (isObj && t.bold), fill: { color: ri % 2 ? C.background2 : C.background1 }, ...(isObj && t.color ? { color: t.color } : {}) } };
  }));
  s.addTable([hr, ...body], { x, y, w, colW, rowH: rh, border: { type: "solid", color: "DCE3EC", pt: 0.5 }, margin: [0.03, 0.08, 0.03, 0.08], autoPage: false });
}
function arrow(s, x1, y1, x2, y2, color = C.accent5) {
  s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1, line: { color, width: 1.75, endArrowType: "triangle" } });
}
function box(s, x, y, w, h, title, sub, fill = C.background2, tcolor = C.text1, o = {}) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 1 }, rectRadius: 0.08, objectName: "box-" + title.replace(/\n/g, " ") });
  s.addText([{ text: title, options: { bold: true, fontSize: o.tsize ?? 14, color: tcolor, breakLine: !!sub } }, ...(sub ? [{ text: sub, options: { fontSize: o.ssize ?? 12, color: tcolor } }] : [])],
    { x: x + 0.06, y, w: w - 0.12, h, align: "center", valign: "middle", margin: 0, isTextBox: true });
}
const chartBase = (o = {}) => ({ catAxisLabelColor: "55677F", valAxisLabelColor: "55677F", catAxisLabelFontFace: CFONT, valAxisLabelFontFace: CFONT, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  valGridLine: { color: "E3E8EF", size: 0.5 }, catGridLine: { style: "none" }, dataLabelFontFace: CFONT, dataLabelFontSize: 11, dataLabelColor: "0B1F3A", legendFontFace: CFONT, legendFontSize: 12, legendColor: "0B1F3A",
  titleFontFace: CFONT, titleFontSize: 14, titleColor: "0B1F3A", showTitle: true, ...o });
const P = { navy: "1B3A5C", teal: "1F8A9E", amber: "E8962E", red: "C8414F", green: "2E9E6B", slate: "9AA9BC" };

(async () => {
  const CP = mc.clearing_price, k0 = "won_only_context_free (ignores censoring)", k1 = "censored_context_free", k2 = "censored_neural_contextual (ours)";
  const V = mc.valuation;
  const P1 = sc["High-Intent Last-Minute Miami Booker"], P2 = sc["Casual Travel Blog Window Shopper"], P3 = sc["Platinum Loyalty Luxury Suite Searcher"], P4 = sc["Low-Margin Off-Peak Prospect"];

  // ===================================================== 1 TITLE
  { const s = pres.addSlide({ masterName: "TITLE" });
    s.addText("Real-Time Bidding & Programmatic Impression Valuation", { placeholder: "title" });
    s.addText("End-to-end GPU system for hospitality retargeting: DCNv2 + ESMM valuation, censored bid shading, first-price auction", { placeholder: "body" });
    txt(s, "Architecture  |  models  |  metrics  |  scenarios  |  glossary", 0.8, 6.3, 11, 0.4, { fontSize: 14, color: C.accent5 });
    s.addNotes("Opening: this deck covers the full pipeline from auction logs to a bid, the models in it, how they compare, and four shopper scenarios shown in the Streamlit app. All numbers come from the --fast-dev run (25k synthetic rows) on an RTX 3090."); }

  // ===================================================== 2 TOC
  { section("Overview"); const s = content("Table of contents");
    const toc = [["1", "Context & system overview", "Problem, high-level architecture, detailed end-to-end flow", "4-7"], ["2", "Data & features", "Censored auction logs, synthetic world, feature encoding", "8-11"],
      ["3", "Models", "Model inventory, DCNv2+ESMM, clearing-price model, GPU solver, serving", "12-17"], ["4", "Metrics & model comparison", "Stage-level, flow-level and overall metrics; all models compared", "18-26"],
      ["5", "Scenarios told with the Streamlit app", "Four shoppers, strategy arena, stress test, end-to-end tab", "27-36"], ["6", "Conclusions & next steps", "Takeaways, limitations, roadmap", "37-39"],
      ["A", "Appendix", "Repo map, API, configuration, full metrics, diagnostics, math, testing", "40-47"], ["G", "Glossary", "Domain terms, ML terms, abbreviations", "48-54"]];
    toc.forEach((r, i) => { const col = i < 4 ? 0 : 1, row = i % 4, x = MX + col * 6.2, y = 1.5 + row * 1.35;
      card(s, x, y, 5.9, 1.15, C.background2, "toc-" + r[0]);
      s.addShape(pres.ShapeType.ellipse, { x: x + 0.2, y: y + 0.27, w: 0.6, h: 0.6, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, objectName: "toc-badge-" + r[0] });
      s.addText(r[0], { x: x + 0.2, y: y + 0.27, w: 0.6, h: 0.6, align: "center", valign: "middle", fontSize: 18, bold: true, color: C.background1, margin: 0, isTextBox: true });
      txt(s, r[1], x + 1.0, y + 0.1, 3.75, 0.4, { fontSize: 16, bold: true }); txt(s, r[2], x + 1.0, y + 0.5, 4.2, 0.6, { fontSize: 12, color: C.accent5 });
      txt(s, "slides " + r[3], x + 4.6, y + 0.1, 1.2, 0.3, { fontSize: 11, color: C.accent5, align: "right" }); }); }

  // ===================================================== 3 EXEC SUMMARY
  { const s = content("Executive summary", "Lead with the three numbers: spend down 62%, surplus up 81%, single bid in about half a millisecond.");
    stat(s, MX, 1.4, 2.85, `-${pc(1 - Cc.total_spend / B.total_spend)}`, "spend vs unshaded ML bidding", P.teal);
    stat(s, MX + 3.08, 1.4, 2.85, `+${pc(Cc.net_surplus / B.net_surplus - 1)}`, "net advertiser surplus vs unshaded", P.green);
    stat(s, MX + 6.16, 1.4, 2.85, `${f2(lb.batches["1"].p50_ms)} ms`, `single-bid p50 (p99 ${f2(lb.batches["1"].p99_ms)} ms; SLA 10 ms)`, P.amber);
    stat(s, MX + 9.24, 1.4, 2.85, `${f1(Cc.realized_roas)}x`, "realized ROAS, shaded strategy (target 4x)", P.navy);
    bullets(s, [
      "A two-stage system values each impression (DCNv2 + ESMM), then shades the bid to maximise expected surplus under first-price rules (censored log-normal price model + GPU solver).",
      `Shading wins ${pc(Cc.win_rate)} of auctions vs ${pc(B.win_rate)} unshaded but pays ${usd(Cc.avg_winning_bid_cpm)} CPM per win instead of ${usd(B.avg_winning_bid_cpm)}; net surplus ${usd(Cc.net_surplus, 1)} vs ${usd(B.net_surplus, 1)}.`,
      `The censoring-aware price model cuts test NLL from ${f2(CP[k0].censored_nll)} (won-only) and ${f2(sm.censored_nll_context_free_baseline)} (context-free) to ${f2(sm.censored_nll_model)}.`,
      `Honest caveat: on 25k fast-dev rows logistic regression matches DCNv2 on pCTR AUC (${f3(V.pctr.logistic_regression.auc)} vs ${f3(vm.pctr.auc)}); the deep model's edge is in calibration and pCTCVR and needs the 250k run to be judged.`,
      "All results are on synthetic data with a known ground truth, so the replay is exact within the simulation, not a market-performance claim."], MX, 3.15, 12.1, 3.7, { fontSize: 16, gap: 10 }); }

  // ===================================================== SECTION 1
  divider("1", "Context & system overview", "Why first-price auctions need bid shading, how the system is put together, and the end-to-end flow");

  { const s = content("The problem: pay less than you value, but still win", "In first-price auctions the winner pays its own bid, so truthful bidding leaves surplus on the table.");
    bullets(s, ["Hospitality advertiser retargets site visitors on open exchanges (OpenX, PubMatic, Magnite, IndexExchange) in real time.",
      "Each bid request must be valued and answered in under 10 ms.", "Exchanges moved to first-price auctions: the winner pays its own bid, so bidding your full value wastes money.",
      "We only observe the price when we win; on a loss we learn only that the price was above our bid (right-censored).", "Goal: maximise (value - bid) x P(win) while hitting the target ROAS."], MX, 1.5, 5.6, 5.2, { fontSize: 16, gap: 12 });
    await img(s, "output/plots/04_bid_shading_surplus_curves.png", 6.5, 1.4, 6.3, 5.2, "bid-shading-curves");
    txt(s, "Expected surplus (v-b)F(b) peaks well below the value v", 6.5, 6.6, 6.3, 0.3, { fontSize: 12, color: C.accent5, align: "center" }); }

  { const s = content("System at a glance (high-level design)", "Top: online path. Middle: offline pipeline. The same encoder is used in training and serving.");
    txt(s, "ONLINE: one bid request", MX, 1.25, 7, 0.3, { fontSize: 13, bold: true, color: C.accent1 });
    box(s, MX, 1.65, 1.7, 1.0, "Ad exchange", "OpenRTB bid request", C.background2); arrow(s, MX + 1.7, 2.15, MX + 2.05, 2.15);
    box(s, MX + 2.05, 1.65, 1.7, 1.0, "Flask API", "validate, log, Swagger", C.background2); arrow(s, MX + 3.75, 2.15, MX + 4.1, 2.15);
    s.addShape(pres.ShapeType.roundRect, { x: MX + 4.1, y: 1.5, w: 5.2, h: 1.3, fill: { color: C.text2 }, line: { color: C.text2, width: 0 }, rectRadius: 0.08, objectName: "engine-frame" });
    txt(s, "RTB engine on GPU (CUDA graphs)", MX + 4.2, 1.53, 5, 0.3, { fontSize: 12, bold: true, color: C.accent2 });
    ["Features", "DCNv2+ESMM", "Price model", "Solver", "Guardrails"].forEach((t, i) => box(s, MX + 4.2 + i * 1.02, 1.92, 0.95, 0.75, t, null, C.background1, C.text1, { tsize: 11 }));
    arrow(s, MX + 9.3, 2.15, MX + 9.65, 2.15); box(s, MX + 9.65, 1.65, 1.85, 1.0, "Bid response", "bid, win prob, latency", C.background2);
    txt(s, "OFFLINE: learn, verify, explain", MX, 3.2, 7, 0.3, { fontSize: 13, bold: true, color: C.accent1 });
    const off = [["Synthetic OpenRTB\ngenerator", "250k / 25k rows"], ["Feature\nvisualizer", "5 EDA charts"], ["Train valuation\n+ price model", "AMP, GPU tensors"], ["Evaluate &\nreplay", "metrics JSON"], ["Plots,\ntests", "17 pytest"], ["Streamlit\nstudio", "6 tabs"]];
    off.forEach((o, i) => { const x = MX + i * 2.03; box(s, x, 3.6, 1.8, 1.2, o[0], o[1], C.background2, C.text1, { ssize: 11 }); if (i < off.length - 1) arrow(s, x + 1.8, 4.2, x + 2.03, 4.2); });
    card(s, MX, 5.15, 12.1, 1.65, C.background2, "hld-notes");
    bullets(s, ["Artifacts: output/models (2 checkpoints + feature metadata), metrics, plots, screenshots, logs.", "Observability: device name, VRAM, per-stage latency (feature / valuation / shading / total), rolling p50/p95/p99, JSONL telemetry.",
      "Resilience: Streamlit falls back to the in-process engine when the API is down; unknown categories map to an OOV embedding."], MX + 0.2, 5.25, 11.7, 1.5, { fontSize: 14, gap: 6 }); }

  { const s = content("End-to-end flow: seven stages, each with its own metric", "Walk left to right. The bottom row is the measured metric for each stage in the fast-dev run.");
    const st = [["0", "Auction logs", "won price observed; lost = lower bound", "50% censored"], ["1", "Encode", "10 categorical + 6 continuous", "OOV-safe"], ["2", "Value", "DCNv2 + ESMM: pCTR, pCVR, V", `AUC ${f3(vm.pctr.auc)} / ${f3(vm.pctcvr.auc)}`],
      ["3", "Price model", "log-normal F(b|x), censored NLL", `NLL ${f2(sm.censored_nll_model)}`], ["4", "Solve", "argmax (v-b)F(b) on GPU", `${f2(lb.surplus_optimizer_1000_bids_ms.p50)} ms / 1k bids`], ["5", "Guardrails", "floor, cap, alpha, pacing", "no-bid if v < floor"], ["6", "Auction", "first-price: win if bid >= z", `surplus ${usd(Cc.net_surplus, 1)}`]];
    const cw = 1.6, gap = 0.147;
    st.forEach((r, i) => { const x = MX + i * (cw + gap);
      card(s, x, 1.45, cw, 3.55, C.background2, "stage-" + r[0]);
      s.addShape(pres.ShapeType.ellipse, { x: x + 0.1, y: 1.58, w: 0.5, h: 0.5, fill: { color: i >= 2 && i <= 4 ? C.accent1 : C.text2 }, line: { color: C.background2, width: 0 }, objectName: "stage-badge-" + r[0] });
      s.addText(r[0], { x: x + 0.1, y: 1.58, w: 0.5, h: 0.5, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
      txt(s, r[1], x + 0.1, 2.2, cw - 0.2, 0.4, { fontSize: 15, bold: true }); txt(s, r[2], x + 0.1, 2.65, cw - 0.2, 1.4, { fontSize: 12, color: C.accent5 });
      card(s, x + 0.08, 4.1, cw - 0.16, 0.8, C.background1, "stage-metric-" + r[0]); txt(s, r[3], x + 0.12, 4.12, cw - 0.24, 0.76, { fontSize: 12, bold: true, color: C.accent1, valign: "middle", align: "center" });
      if (i < st.length - 1) arrow(s, x + cw, 3.2, x + cw + gap, 3.2); });
    txt(s, "Learned models and solver (stages 2-4)", MX + 2 * (cw + gap), 5.12, 3 * cw + 2 * gap, 0.3, { fontSize: 12, bold: true, color: C.accent1, align: "center" });
    s.addShape(pres.ShapeType.rect, { x: MX + 2 * (cw + gap), y: 5.45, w: 3 * cw + 2 * gap, h: 0.04, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, objectName: "models-bracket" });
    bullets(s, [`Flow-level result: spend ${usd(Cc.total_spend, 1)} vs ${usd(B.total_spend, 1)} unshaded, win rate ${pc(Cc.win_rate)} vs ${pc(B.win_rate)}, realized ROAS ${f1(Cc.realized_roas)}x vs ${f1(B.realized_roas)}x.`,
      `End-to-end latency for one bid: p50 ${f2(lb.batches["1"].p50_ms)} ms, p99 ${f2(lb.batches["1"].p99_ms)} ms (10 ms SLA).`], MX, 5.7, 12.1, 1.2, { fontSize: 15, gap: 6 }); }

  // ===================================================== SECTION 2
  divider("2", "Data & features", "Right-censored first-price logs from a synthetic hospitality DSP, and the feature schema shared by training and serving");

  { const s = content("Stage 0: auction logs and right-censoring", "Explain the three row types: won (price known), lost with signal, lost censored.");
    stat(s, MX, 1.4, 2.35, "25,000", "bid requests (fast-dev; 250k full)", P.teal, 34); stat(s, MX + 2.5, 1.4, 2.35, "49.9%", "won (price observed)", P.green, 34);
    stat(s, MX, 3.0, 2.35, "50.1%", "right-censored losses", P.red, 34); stat(s, MX + 2.5, 3.0, 2.35, "30%", "of losses leak a min-bid-to-win", P.amber, 34);
    bullets(s, ["Won: clearing price z is observed exactly.", "Lost: only our bid b is known, so z > b (survival term in the likelihood).", "Split 70/15/15 by user hash: 17,596 / 3,698 / 3,706 rows; 249 conversions."], MX, 4.7, 4.85, 2.2, { fontSize: 15, gap: 8 });
    await img(s, "output/feature_visualizations/02_censored_vs_observed_clearing_prices.png", 5.7, 1.35, 7.1, 5.0, "censored-vs-observed");
    txt(s, "Observed clearing prices vs censored bids, by exchange and slot", 5.7, 6.45, 7.1, 0.3, { fontSize: 12, color: C.accent5, align: "center" }); }

  { const s = content("The synthetic world: equations with known truth", "Because truth is known we can check ESMM and the replay exactly.");
    const rows = [["pCTR / pCVR", "Logistic functions of destination, creative, device, slot, recency, searches, discount, loyalty + crosses (e.g. Miami x days<14 x evening x iOS x DynamicRate)"],
      ["Booking value V", "LogNormal; scale = nightly rate (by destination) x nights x loyalty multiplier; sigma = 0.35"], ["Clearing price z", "LogNormal; median driven by exchange, slot, geo, peak hour, impression value; sigma varies by exchange"],
      ["Historical bid", "Static segment bid x noise (sigma 0.45), scaled to about 50% win rate: creates the censoring"], ["Calibration kappa", `Attribution factor kappa = ${kappa} deflates inflated base rates to market-like CPMs (median about $14)`]];
    tbl(s, ["Element", "How it is generated"], rows, MX, 1.4, 7.2, [1.7, 5.5], { fontSize: 12, rowH: 0.78 });
    await img(s, "output/feature_visualizations/03_feature_cross_lift_heatmap.png", 8.0, 1.4, 4.9, 2.6, "cross-lift");
    await img(s, "output/feature_visualizations/01_ctr_cvr_by_intent_and_creative.png", 8.0, 4.15, 4.9, 2.6, "ctr-cvr");
    txt(s, "Click and conversion labels exist for the entire impression space (needed to validate ESMM).", MX, 6.45, 7.2, 0.5, { fontSize: 13, color: C.accent5 }); }

  { const s = content("Stage 1: feature schema and encoding", "Same encode_records / encode_frame code in training, evaluation and serving.");
    tbl(s, ["Group", "Features", "Encoding"], [["User", "recency hours, site searches, destination, nights, days-to-check-in, loyalty tier, historical booking value", "log1p + standardise (continuous); vocab index (categorical)"],
      ["Context", "exchange, publisher domain (40), ad slot, device OS, geo region (12), hour of day, weekend", "vocab index, 0 = unseen (OOV)"], ["Creative", "creative type (4), discount %", "vocab index / standardise"]], MX, 1.4, 7.4, [1.1, 3.9, 2.4], { fontSize: 12, rowH: 0.8 });
    stat(s, MX, 5.2, 2.35, "10 + 6", "categorical + continuous features", P.teal, 30); stat(s, MX + 2.5, 5.2, 2.35, "115", "embedding rows (fused table)", P.navy, 30); stat(s, MX + 5.0, 5.2, 2.4, "OOV-safe", "unknown values never fail a request", P.green, 24);
    await img(s, "output/feature_visualizations/05_sparse_feature_cardinality_and_drift.png", 8.2, 1.4, 4.7, 5.4, "cardinality-drift"); }

  // ===================================================== SECTION 3
  divider("3", "Models", "Every model in the flow, including baselines: what each does, how it is trained, and how it is built");

  { const s = content("Model inventory: learned models, solver and baselines", "Three production components plus seven baselines used for comparison.");
    tbl(s, ["#", "Model / component", "Stage", "Type", "Role"], [
      ["M1", "DCNv2 + ESMM (225,958 params)", "2 Value", "Neural, multi-task", "pCTR, pCVR, pCTCVR, booking value -> v"], ["M2", "Clearing-price net (20,836 params)", "3 Price", "Neural, censored log-normal", "mu(x), sigma(x) of ln(price)"],
      ["M3", "Surplus solver (grid + Newton)", "4 Solve", "Non-learned, GPU", "b* = argmax (v-b)F(b)"], ["B1", "Constant-rate predictor", "2", "Baseline", "Base-rate pCTR / pCTCVR (AUC 0.5)"],
      ["B2", "Logistic regression", "2", "Baseline (linear)", "One-hot + continuous features"], ["B3", "CVR on clicked rows only", "2", "Baseline (biased)", "Shows selection bias that ESMM avoids"],
      ["B4", "Won-only log-normal", "3", "Baseline (ignores censoring)", "Fit on observed prices only"], ["B5", "Context-free censored log-normal", "3", "Baseline", "One mu, sigma for all impressions"],
      ["B6", "Static segment bidder (A)", "6", "Baseline strategy", "Fixed CPM per destination x loyalty"], ["B7", "Unshaded truth-telling (B)", "6", "Baseline strategy", "Bid = ML value v"]], MX, 1.35, 12.1, [0.55, 3.7, 0.95, 3.0, 3.9], { fontSize: 12, rowH: 0.5 }); }

  { const s = content("M1 · DCNv2 + ESMM valuation network", "Cross network captures explicit feature interactions; deep tower captures implicit ones; ESMM trains CVR on the entire space.");
    box(s, MX, 1.5, 2.2, 0.8, "Embeddings", "10 cat x 12 dims (fused)", C.background2); box(s, MX, 2.55, 2.2, 0.8, "Continuous", "LayerNorm, Linear 32, SiLU", C.background2);
    arrow(s, MX + 2.2, 1.9, MX + 2.65, 2.4); arrow(s, MX + 2.2, 2.95, MX + 2.65, 2.5);
    box(s, MX + 2.65, 1.95, 1.5, 1.0, "x0", "152 dims", C.text2, C.background1);
    arrow(s, MX + 4.15, 2.3, MX + 4.6, 1.75); arrow(s, MX + 4.15, 2.6, MX + 4.6, 3.1);
    box(s, MX + 4.6, 1.35, 2.5, 0.85, "Cross v2 x3 (rank 16)", "x0 * (V(U'x)+b) + x", C.accent1, C.background1); box(s, MX + 4.6, 2.75, 2.5, 0.85, "Deep MLP 256 > 128", "LayerNorm, SiLU, residual", C.accent1, C.background1);
    arrow(s, MX + 7.1, 1.8, MX + 7.55, 2.45); arrow(s, MX + 7.1, 3.2, MX + 7.55, 2.7);
    box(s, MX + 7.55, 2.05, 1.3, 1.0, "concat", "280 dims", C.text2, C.background1);
    ["Tower pCTR", "Tower pCVR", "Tower log V"].forEach((t, i) => { const y = 1.35 + i * 0.95; arrow(s, MX + 8.85, 2.55, MX + 9.2, y + 0.4); box(s, MX + 9.2, y, 1.6, 0.8, t, null, C.accent2, C.text1, { tsize: 12 }); });
    txt(s, "sigmoid: pCTR", MX + 10.9, 1.45, 1.2, 0.6, { fontSize: 12, color: C.accent5 }); txt(s, "sigmoid: pCVR", MX + 10.9, 2.4, 1.2, 0.6, { fontSize: 12, color: C.accent5 }); txt(s, "exp: V-hat", MX + 10.9, 3.35, 1.2, 0.6, { fontSize: 12, color: C.accent5 });
    card(s, MX, 4.35, 6.0, 2.45, C.background2, "esmm-loss");
    txt(s, "ESMM training loss (entire impression space)", MX + 0.2, 4.45, 5.6, 0.3, { fontSize: 14, bold: true });
    bullets(s, ["BCE( pCTR , click )", "BCE( pCTR x pCVR , conversion ): no click filtering, so no sample-selection bias", "0.5 x Huber( log V-hat , log V ) on converted rows only"], MX + 0.2, 4.85, 5.6, 1.9, { fontSize: 14, gap: 6 });
    card(s, MX + 6.2, 4.35, 5.9, 2.45, C.background2, "dcn-train");
    txt(s, "Training setup (fast-dev)", MX + 6.4, 4.45, 5.5, 0.3, { fontSize: 14, bold: true });
    bullets(s, ["AdamW (lr 2e-3, OneCycle), batch 512, early stopping on val loss", "Mixed precision (bf16 autocast) with GPU-resident tensors", "Value v = 1000 x pCTR x pCVR x V-hat x kappa / tROAS (CPM $)"], MX + 6.4, 4.85, 5.5, 1.9, { fontSize: 14, gap: 6 }); }

  { const s = content("M2 · Censored log-normal clearing-price model", "The likelihood is the key: won rows use the density, lost rows use the survival function.");
    card(s, MX, 1.4, 6.3, 5.4, C.background2, "m2-math");
    txt(s, "Model", MX + 0.25, 1.5, 5.8, 0.3, { fontSize: 15, bold: true, color: C.accent1 });
    txt(s, "ln z | x  ~  N( mu(x), sigma(x)^2 )   (MLP on the same features; 8-dim fused embedding, 128 > 64 hidden)", MX + 0.25, 1.85, 5.8, 0.9, { fontSize: 14 });
    txt(s, "Censored negative log-likelihood", MX + 0.25, 2.85, 5.8, 0.3, { fontSize: 15, bold: true, color: C.accent1 });
    bullets(s, ["Won (price z seen): -log f(z | mu, sigma)", "Lost (own bid c): -log(1 - F(c | mu, sigma)) via stable log-ndtr", "Lost + min-bid-to-win signal: treated as an approximate exact observation"], MX + 0.25, 3.2, 5.8, 1.7, { fontSize: 14, gap: 6 });
    txt(s, "Why it matters", MX + 0.25, 4.95, 5.8, 0.3, { fontSize: 15, bold: true, color: C.accent1 });
    txt(s, `Ignoring censoring predicts a win probability of ${pc(CP[k0].mean_win_prob)} when the real win rate is ${pc(CP[k0].actual_win_rate)}: it only sees cheap wins.`, MX + 0.25, 5.3, 5.8, 1.3, { fontSize: 14 });
    stat(s, 7.2, 1.4, 2.75, f2(sm.censored_nll_model), "test censored NLL (lower is better)", P.teal, 36); stat(s, 10.15, 1.4, 2.75, pc(sm.p10_p90_coverage_of_true_price), "p10-p90 band covers true price (target 80%)", P.amber, 36);
    stat(s, 7.2, 3.05, 2.75, f3(sm.win_prob_ece_at_hist_bid), "win-probability ECE at historical bid", P.green, 36); stat(s, 10.15, 3.05, 2.75, f3(sm.win_prob_auc), "win-prob AUC for the historical bid", P.navy, 36);
    txt(s, `Mean predicted sigma = ${f2(sm.mean_predicted_sigma)}: prices are context-dependent but noisy (PIT mean ${f2(sm.pit_mean)}, ideal 0.5).`, 7.2, 4.75, 5.7, 1.0, { fontSize: 14, color: C.accent5 });
    txt(s, "Training: censored NLL, AdamW (lr 3e-3), batch 512, 10 epochs.", 7.2, 5.75, 5.7, 0.6, { fontSize: 14, color: C.accent5 }); }

  { const s = content("M3 · GPU surplus solver", "Non-learned: pure tensor math, which is why it can be captured in a CUDA graph.");
    bullets(s, ["Objective: b* = argmax over b in [floor, min(v, cap)] of (v - b) x F(b | mu, sigma).", "Step 1: 128-point log-spaced grid per impression, evaluated for the whole batch at once.", "Step 2: one Newton step on the first-order condition -F(b) + (v-b)f(b) = 0, kept only if surplus improves.",
      "Step 3: alpha blend (1 = full shading, 0 = truthful), then clip to floor/cap and apply pacing."], MX, 1.4, 6.0, 3.6, { fontSize: 15, gap: 10 });
    stat(s, MX, 5.0, 1.9, `${f2(lb.surplus_optimizer_1000_bids_ms.p50)} ms`, "p50, 1,000 bids", P.teal, 28); stat(s, MX + 2.05, 5.0, 1.9, `${f2(lb.surplus_optimizer_1000_bids_ms.p99)} ms`, "p99, 1,000 bids", P.amber, 28); stat(s, MX + 4.1, 5.0, 1.9, ">99.9%", "of brute-force surplus", P.green, 24);
    await img(s, "output/plots/04_bid_shading_surplus_curves.png", 6.9, 1.4, 6.0, 4.4, "solver-curves");
    txt(s, "Verified against a 20,000-point brute-force search in pytest (sigma 0.15, 0.4, 0.8). Target was under 2 ms; p99 is close to the limit because the kernel is launch-bound.", 6.9, 5.9, 6.0, 0.9, { fontSize: 12, color: C.accent5 }); }

  { const s = content("Guardrails, serving and observability", "Guardrails are business rules, not learning; serving is where latency is won.");
    box(s, MX, 1.4, 3.8, 0.7, "Business guardrails", null, C.text2, C.background1);
    bullets(s, ["Reserve floor: v below floor means no-bid", "Max CPM cap: bid never exceeds the cap", "Shading alpha in [0,1]; pacing multiplier", `Example: Miami booker b* ${usd(P1.raw.shaded_bid_cpm, 0)} is capped at $60`], MX, 2.25, 3.8, 3.0, { fontSize: 14, gap: 8 });
    box(s, MX + 4.15, 1.4, 3.8, 0.7, "Low-latency serving", null, C.text2, C.background1);
    bullets(s, ["Valuation and shading captured as two CUDA graphs per batch bucket (1 to 5,000)", "Single bid: p99 10.7 ms eager PyTorch down to 1.2 ms with graphs", "Column-wise encoder, fused embedding table, thread-safe engine"], MX + 4.15, 2.25, 3.8, 3.4, { fontSize: 14, gap: 8 });
    box(s, MX + 8.3, 1.4, 3.8, 0.7, "REST API + telemetry", null, C.text2, C.background1);
    bullets(s, ["/health, /predict, /bid, /batch_bid (up to 5,000), /simulate_auction, /metrics", "Swagger UI at /apidocs; JSON-schema validation (HTTP 400)", "api_telemetry.jsonl; rolling p50/p95/p99; VRAM gauge"], MX + 8.3, 2.25, 3.8, 3.4, { fontSize: 14, gap: 8 });
    card(s, MX, 5.7, 12.1, 1.05, C.background2, "latency-strip");
    txt(s, `Stage means for one bid: feature ${f2(lb.batches["1"].mean_stage_ms.feature_ms)} ms, valuation ${f2(lb.batches["1"].mean_stage_ms.valuation_ms)} ms, shading ${f2(lb.batches["1"].mean_stage_ms.shading_ms)} ms; total p50 ${f2(lb.batches["1"].p50_ms)} ms, p99 ${f2(lb.batches["1"].p99_ms)} ms (HTTP/JSON overhead is extra).`, MX + 0.25, 5.8, 11.6, 0.85, { fontSize: 15, valign: "middle" }); }

  // ===================================================== SECTION 4  METRICS
  divider("4", "Metrics & model comparison", "Stage-level, flow-level and overall metrics, and every model compared against its baselines");

  { const s = content("Stage 2 · Valuation: DCNv2+ESMM vs baselines", "Be candid: at 25k rows the linear model is competitive on pCTR AUC.");
    s.addChart(pres.charts.BAR, [{ name: "Constant rate", labels: ["pCTR AUC", "pCTCVR AUC"], values: [0.5, 0.5] }, { name: "Logistic regression", labels: ["pCTR AUC", "pCTCVR AUC"], values: [V.pctr.logistic_regression.auc, V.pctcvr.logistic_regression.auc] },
      { name: "DCNv2 + ESMM", labels: ["pCTR AUC", "pCTCVR AUC"], values: [V.pctr.dcnv2_esmm.auc, V.pctcvr.dcnv2_esmm.auc] }], { x: MX, y: 1.35, w: 5.6, h: 4.2, barDir: "col", barGrouping: "clustered", chartColors: [P.slate, P.teal, P.amber], valAxisMinVal: 0.4, valAxisMaxVal: 0.8, showValue: true, dataLabelFormatCode: "0.000", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", title: "AUC on 3,706 test impressions (higher is better)", ...chartBase() });
    const bold = (t) => ({ text: t, bold: true, color: C.accent1 });
    tbl(s, ["Metric", "Constant", "LogReg", "DCNv2+ESMM"], [["pCTR logloss", f3(V.pctr.constant_rate.logloss), f3(V.pctr.logistic_regression.logloss), f3(V.pctr.dcnv2_esmm.logloss)], ["pCTR ECE", "0.000", f3(V.pctr.logistic_regression.ece), f3(V.pctr.dcnv2_esmm.ece)],
      ["pCTCVR logloss", f3(V.pctcvr.constant_rate.logloss), f3(V.pctcvr.logistic_regression.logloss), bold(f3(V.pctcvr.dcnv2_esmm.logloss))], ["pCTCVR ECE", "0.000", f3(V.pctcvr.logistic_regression.ece), bold(f3(V.pctcvr.dcnv2_esmm.ece))],
      ["Value log-MAE", f3(V.value_log_mae.constant_mean), "n/a", bold(f3(V.value_log_mae.dcnv2_esmm))]], 6.5, 1.4, 6.3, [1.9, 1.3, 1.4, 1.7], { fontSize: 13, rowH: 0.45, align: "right" });
    card(s, 6.5, 4.5, 6.3, 2.3, C.background2, "s2-takeaway");
    bullets(s, [`DCNv2+ESMM wins on pCTCVR AUC (${f3(V.pctcvr.dcnv2_esmm.auc)} vs ${f3(V.pctcvr.logistic_regression.auc)}), logloss, calibration and the value head.`, `Logistic regression is better on pCTR AUC (${f3(V.pctr.logistic_regression.auc)} vs ${f3(V.pctr.dcnv2_esmm.auc)}): with about 17.6k training rows the deep model overfits within 10 epochs.`, "Decision: keep DCNv2+ESMM (needed for the multi-task structure) but re-run --full before claiming a deep-model lift."], 6.7, 4.6, 5.9, 2.15, { fontSize: 12, gap: 4 }); }

  { const s = content("ESMM selection-bias check and the value head", "ESMM's claim is about pCVR over all impressions; here we test it against the known truth.");
    const sb = mc.selection_bias, n1 = sb.naive_cvr_clicked_only_logreg, e1 = sb.esmm_pcvr;
    tbl(s, ["pCVR model (scored on ALL test impressions)", "RMSE vs truth", "Corr vs truth", "Mean pred", "Mean truth"], [["Naive: CVR trained on clicked rows only (LogReg)", f3(n1.rmse_vs_truth), f3(n1.corr_vs_truth), f3(n1.mean_pred), f3(n1.mean_truth)],
      [{ text: "ESMM pCVR (entire-space CTCVR training)", bold: true }, { text: f3(e1.rmse_vs_truth), bold: true, color: C.accent1 }, f3(e1.corr_vs_truth), f3(e1.mean_pred), f3(e1.mean_truth)]], MX, 1.45, 12.1, [5.3, 1.7, 1.7, 1.7, 1.7], { fontSize: 14, rowH: 0.6, align: "right" });
    stat(s, MX, 3.45, 2.9, `-${pc(1 - e1.rmse_vs_truth / n1.rmse_vs_truth)}`, "pCVR RMSE vs truth, ESMM vs naive", P.teal, 36); stat(s, MX + 3.1, 3.45, 2.9, f3(vm.value_log_mae_on_converted), "value-head log-MAE (constant: 0.429)", P.green, 36);
    stat(s, MX + 6.2, 3.45, 2.9, f2(vm.esmm_vs_ground_truth.pctr_corr_vs_truth), "pCTR corr with ground-truth CTR", P.amber, 36); stat(s, MX + 9.3, 3.45, 2.8, f2(vm.esmm_vs_ground_truth.pcvr_corr_entire_space), "pCVR corr with ground-truth CVR", P.navy, 36);
    bullets(s, ["ESMM lowers pCVR error against the true conversion rate over the whole impression space, which is the population we actually bid on.", "Correlation is similar for both (0.72), so the gain is in level and calibration rather than ranking.",
      "Value head: log-MAE 0.404 on only about 40 converted test impressions, a modest improvement over predicting the mean."], MX, 5.15, 12.1, 1.7, { fontSize: 15, gap: 8 }); }

  { const s = content("Stage 3 · Clearing-price models compared", "Same test set and same censored-NLL metric for all three.");
    s.addChart(pres.charts.BAR, [{ name: "Censored NLL", labels: ["Won-only", "Censored, context-free", "Censored neural (ours)"], values: [CP[k0].censored_nll, CP[k1].censored_nll, CP[k2].censored_nll] }], { x: MX, y: 1.35, w: 5.9, h: 4.2, barDir: "col", chartColors: [P.red, P.slate, P.teal], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: false, valAxisMinVal: 0, title: "Test censored NLL (lower is better)", ...chartBase() });
    tbl(s, ["Model", "NLL", "Win-prob ECE", "Mean P(win)"], [["Won-only, context-free", f2(CP[k0].censored_nll), f3(CP[k0].win_prob_ece), pc(CP[k0].mean_win_prob, 1)], ["Censored, context-free", f2(CP[k1].censored_nll), f3(CP[k1].win_prob_ece), pc(CP[k1].mean_win_prob, 1)],
      [{ text: "Censored neural (ours)", bold: true }, { text: f2(CP[k2].censored_nll), bold: true, color: C.accent1 }, { text: f3(CP[k2].win_prob_ece), bold: true, color: C.accent1 }, pc(CP[k2].mean_win_prob, 1)]], 6.8, 1.4, 6.0, [2.5, 0.9, 1.5, 1.1], { fontSize: 13, rowH: 0.55, align: "right" });
    txt(s, `Actual test win rate at the historical bid: ${pc(CP[k0].actual_win_rate, 1)}`, 6.8, 3.75, 6.0, 0.3, { fontSize: 13, color: C.accent5 });
    card(s, 6.8, 4.15, 6.0, 2.65, C.background2, "s3-takeaway");
    bullets(s, [`Ignoring censoring is badly wrong: it claims a ${pc(CP[k0].mean_win_prob)} win rate and ECE ${f2(CP[k0].win_prob_ece)}.`, `Context-free censored fit is calibrated on average (ECE ${f3(CP[k1].win_prob_ece)}) but cannot separate cheap from expensive contexts.`,
      `Contextual model lowers NLL by ${f2(CP[k1].censored_nll - CP[k2].censored_nll)} nats per auction vs context-free and nearly halves the ECE.`, "Better price distributions are what make per-impression shading possible."], 7.0, 4.25, 5.6, 2.5, { fontSize: 13, gap: 4 }); }

  { const s = content("Stage 6 · Bidding strategies compared", "A = no ML, B = ML value only, C = ML value + shading. 3,706 held-out impressions, tROAS 4x.");
    const labs = ["A Static audience", "B Unshaded DCNv2", "C DCNv2 + shading"];
    s.addChart(pres.charts.BAR, [{ name: "Total spend ($)", labels: labs, values: [A.total_spend, B.total_spend, Cc.total_spend] }, { name: "Net surplus ($)", labels: labs, values: [A.net_surplus, B.net_surplus, Cc.net_surplus] }],
      { x: MX, y: 1.3, w: 6.2, h: 3.5, barDir: "col", barGrouping: "clustered", chartColors: [P.slate, P.teal], showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", title: "Spend vs net surplus ($)", ...chartBase() });
    s.addChart(pres.charts.BAR, [{ name: "Win rate (%)", labels: labs, values: [A.win_rate * 100, B.win_rate * 100, Cc.win_rate * 100] }, { name: "Realized ROAS (x)", labels: labs, values: [A.realized_roas, B.realized_roas, Cc.realized_roas] }],
      { x: 6.9, y: 1.3, w: 5.9, h: 3.5, barDir: "col", barGrouping: "clustered", chartColors: [P.amber, P.navy], showValue: true, dataLabelFormatCode: "0.0", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", title: "Win rate (%) and realized ROAS (x)", ...chartBase() });
    tbl(s, ["Strategy", "Win rate", "Spend $", "Bookings $", "ROAS", "Surplus $", "Avg win bid"], [["A Static audience", pc(A.win_rate, 1), f2(A.total_spend), f1(A.gross_bookings), f1(A.realized_roas) + "x", f2(A.net_surplus), usd(A.avg_winning_bid_cpm)], ["B Unshaded DCNv2", pc(B.win_rate, 1), f2(B.total_spend), f1(B.gross_bookings), f1(B.realized_roas) + "x", f2(B.net_surplus), usd(B.avg_winning_bid_cpm)],
      [{ text: "C DCNv2 + shading", bold: true }, pc(Cc.win_rate, 1), f2(Cc.total_spend), f1(Cc.gross_bookings), f1(Cc.realized_roas) + "x", { text: f2(Cc.net_surplus), bold: true, color: C.accent1 }, usd(Cc.avg_winning_bid_cpm)]], MX, 4.9, 12.1, [2.6, 1.4, 1.5, 1.7, 1.3, 1.7, 1.9], { fontSize: 13, rowH: 0.38, align: "right" });
    txt(s, "Surplus = sum over won auctions of (true value at tROAS - bid)/1000; ROAS is noisy (few conversions in the sample).", MX, 6.68, 12.1, 0.3, { fontSize: 11, color: C.accent5 }); }

  { const s = content("Stage-level metrics scorecard", "One line per stage: what we measure, the value, and what it tells us.");
    tbl(s, ["Stage", "Model / component", "Metric", "Value", "Reading"], [
      ["0 Data", "Generator", "Win rate / censored share", "49.9% / 50.1%", "Balanced; 30% of losses carry a signal"], ["1 Encode", "Shared encoder", "Features / embedding rows", "16 / 115", "Unseen values map to OOV"],
      ["2 Value", "DCNv2 + ESMM", "AUC pCTR / pCTCVR", `${f3(vm.pctr.auc)} / ${f3(vm.pctcvr.auc)}`, "Above 0.5; modest at 25k rows"], ["2 Value", "DCNv2 + ESMM", "ECE pCTR / pCTCVR", `${f3(vm.pctr.ece)} / ${f3(vm.pctcvr.ece)}`, "Well calibrated"], ["2 Value", "Value head", "log-MAE (converted)", f3(vm.value_log_mae_on_converted), "Beats mean predictor (0.429)"],
      ["3 Price", "Censored log-normal", "Censored NLL", `${f2(sm.censored_nll_model)} (base ${f2(sm.censored_nll_context_free_baseline)})`, "Context adds 0.59 nats"], ["3 Price", "Censored log-normal", "Win-prob ECE / AUC", `${f3(sm.win_prob_ece_at_hist_bid)} / ${f3(sm.win_prob_auc)}`, "Calibrated and discriminative"], ["3 Price", "Censored log-normal", "p10-p90 coverage", pc(sm.p10_p90_coverage_of_true_price), "Target 80%: slightly narrow"],
      ["4 Solve", "GPU solver", "p50 / p99, 1k bids", `${f2(lb.surplus_optimizer_1000_bids_ms.p50)} / ${f2(lb.surplus_optimizer_1000_bids_ms.p99)} ms`, "Target under 2 ms met"], ["5 Guard", "Business rules", "Cap binds / no-bid", "Miami / Casual", "Rules act on 2 of 4 personas"], ["6 Auction", "Strategy C", "Surplus / spend", `${usd(Cc.net_surplus, 1)} / ${usd(Cc.total_spend, 1)}`, "vs B: +81% / -62%"]],
      MX, 1.3, 12.1, [1.0, 2.3, 2.7, 2.3, 3.8], { fontSize: 12, rowH: 0.46 }); }

  { const s = content("Flow-level metrics: what each stage adds", "Progressive ablation: A to B adds valuation, B to C adds shading.");
    s.addChart(pres.charts.BAR, [{ name: "Net surplus ($)", labels: ["A Static audience (no ML)", "B + DCNv2 valuation", "C + censored shading"], values: [A.net_surplus, B.net_surplus, Cc.net_surplus] }],
      { x: MX, y: 1.35, w: 6.4, h: 4.3, barDir: "col", chartColors: [P.slate, P.amber, P.teal], showValue: true, dataLabelFormatCode: "$0.0", dataLabelPosition: "outEnd", showLegend: false, valAxisMinVal: 0, title: "Net surplus by pipeline depth ($)", ...chartBase() });
    tbl(s, ["Step", "Win rate", "Spend", "Surplus", "ROAS"], [["A to B (add valuation)", `+${((B.win_rate - A.win_rate) * 100).toFixed(0)} pp`, `x${f1(B.total_spend / A.total_spend)}`, `x${f1(B.net_surplus / A.net_surplus)}`, `+${f1(B.realized_roas - A.realized_roas)}x`.replace("+-", "-")],
      ["B to C (add shading)", `-${Math.abs((Cc.win_rate - B.win_rate) * 100).toFixed(0)} pp`, `-${pc(1 - Cc.total_spend / B.total_spend)}`, `+${pc(Cc.net_surplus / B.net_surplus - 1)}`, `+${f1(Cc.realized_roas - B.realized_roas)}x`],
      [{ text: "A to C (whole stack)", bold: true }, `+${((Cc.win_rate - A.win_rate) * 100).toFixed(0)} pp`, `x${f1(Cc.total_spend / A.total_spend)}`, { text: `x${f1(Cc.net_surplus / A.net_surplus)}`, bold: true, color: C.accent1 }, `+${f1(Cc.realized_roas - A.realized_roas)}x`]], 7.2, 1.4, 5.6, [2.4, 0.85, 0.8, 0.85, 0.7], { fontSize: 12, rowH: 0.55, align: "right" });
    card(s, 7.2, 3.6, 5.6, 3.2, C.background2, "flow-take");
    bullets(s, ["Valuation buys volume: win rate 30% to 69%, but at the cost of overpaying (avg win bid $26).", "Shading keeps most of the value: 52% win rate at half the price per win ($13).", "Errors propagate: a mis-valued impression is still bid on, so stage-2 quality bounds stage-4 gains."], 7.4, 3.75, 5.2, 3.0, { fontSize: 14, gap: 8 });
    txt(s, "Flow-level metrics exist only when stages run together: spend, win rate, ROAS, surplus.", MX, 5.85, 6.4, 0.9, { fontSize: 13, color: C.accent5 }); }

  { const s = content("Overall metrics", "Everything on one page: quality, economics, speed.");
    stat(s, MX, 1.35, 2.85, `${f3(vm.pctr.auc)}`, "pCTR AUC", P.teal, 36); stat(s, MX + 3.08, 1.35, 2.85, `${f3(vm.pctcvr.auc)}`, "pCTCVR AUC", P.teal, 36); stat(s, MX + 6.16, 1.35, 2.85, `${f2(sm.censored_nll_model)}`, "price-model NLL (base 2.09)", P.green, 36); stat(s, MX + 9.24, 1.35, 2.85, `${f3(sm.win_prob_ece_at_hist_bid)}`, "win-prob ECE", P.green, 36);
    stat(s, MX, 3.0, 2.85, `-${pc(1 - Cc.total_spend / B.total_spend)}`, "spend vs unshaded", P.amber, 36); stat(s, MX + 3.08, 3.0, 2.85, `+${pc(Cc.net_surplus / B.net_surplus - 1)}`, "surplus vs unshaded", P.amber, 36); stat(s, MX + 6.16, 3.0, 2.85, `${f1(Cc.realized_roas)}x`, "realized ROAS (target 4x)", P.amber, 36); stat(s, MX + 9.24, 3.0, 2.85, `+${pc(Cc.net_surplus / A.net_surplus - 1)}`, "surplus vs static audience", P.amber, 36);
    stat(s, MX, 4.65, 2.85, `${f2(lb.batches["1"].p50_ms)} ms`, "single bid p50", P.navy, 36); stat(s, MX + 3.08, 4.65, 2.85, `${f2(lb.batches["1"].p99_ms)} ms`, "single bid p99 (SLA 10 ms)", P.navy, 36);
    stat(s, MX + 6.16, 4.65, 2.85, `${Math.round(lb.batches["1000"].throughput_imps_per_sec / 1000)}k/s`, "throughput at batch 1,000", P.navy, 36); stat(s, MX + 9.24, 4.65, 2.85, "17 / 17", "pytest tests passing", P.navy, 36);
    txt(s, "Fast-dev run (25k rows): quality metrics will move with the 250k --full run; latency numbers are server-side on an RTX 3090 and exclude HTTP/JSON.", MX, 6.35, 12.1, 0.5, { fontSize: 12, color: C.accent5 }); }

  { const s = content("GPU latency profile vs the 10 ms SLA", "Batch of 1 is the RTB case; larger batches show offline and stress behaviour.");
    const keys = ["1", "100", "500", "1000", "2500", "5000"];
    s.addChart(pres.charts.LINE, ["p50_ms", "p95_ms", "p99_ms"].map((k, i) => ({ name: ["p50", "p95", "p99"][i], labels: keys, values: keys.map((b) => lb.batches[b][k]) })),
      { x: MX, y: 1.25, w: 6.5, h: 3.3, chartColors: [P.teal, P.amber, P.red], lineSize: 2.5, lineDataSymbolSize: 7, showLegend: true, legendPos: "b", showValue: false, valAxisMinVal: 0, valAxisMaxVal: 12, title: "Latency (ms) by batch size; SLA = 10 ms", ...chartBase() });
    s.addChart(pres.charts.BAR, [{ name: "k imps/s", labels: keys, values: keys.map((b) => lb.batches[b].throughput_imps_per_sec / 1000) }], { x: 7.1, y: 1.25, w: 5.7, h: 3.3, barDir: "col", chartColors: [P.navy], showValue: true, dataLabelFormatCode: "0", dataLabelPosition: "outEnd", showLegend: false, title: "Throughput (thousand impressions/s)", ...chartBase() });
    tbl(s, ["Batch", "1", "100", "500", "1,000", "2,500", "5,000"], [["p50 ms", ...keys.map((b) => f2(lb.batches[b].p50_ms))], ["p99 ms", ...keys.map((b) => f2(lb.batches[b].p99_ms))], ["feature ms", ...keys.map((b) => f2(lb.batches[b].mean_stage_ms.feature_ms))], ["valuation ms", ...keys.map((b) => f2(lb.batches[b].mean_stage_ms.valuation_ms))], ["shading ms", ...keys.map((b) => f2(lb.batches[b].mean_stage_ms.shading_ms))]],
      MX, 4.7, 12.1, [2.1, 1.67, 1.67, 1.67, 1.67, 1.67, 1.65], { fontSize: 12, rowH: 0.3, align: "right" }); }

  // ===================================================== SECTION 5 SCENARIOS
  divider("5", "Scenarios told with the Streamlit app", "Four shoppers, the strategy arena, the stress test and the end-to-end tab: one story from impression to portfolio");

  { const s = content("The story: four shoppers arrive in the same minute", "Setup for the scenarios: same DSP, same models, four different impressions.");
    tbl(s, ["Shopper", "Signals", "Value v (CPM)", "Final bid", "P(win)", "Outcome"], [
      ["1 Miami last-minute booker", "Gold, 7 searches, 6 days out, iOS, evening, DynamicRate", usd(P1.raw.unshaded_cpm), usd(P1.final.shaded_bid_cpm), pc(P1.final.predicted_win_prob), { text: "Bid, cap binds", color: C.accent2, bold: true }],
      ["2 Casual blog window shopper", "No loyalty, 1 search, 120 days out, 3 am, BrandAwareness", usd(P2.raw.unshaded_cpm), usd(P2.final.shaded_bid_cpm), pc(P2.final.predicted_win_prob), { text: "No-bid", color: C.accent3, bold: true }],
      ["3 Platinum suite searcher", "Platinum, Aspen, 7 nights, desktop, LoyaltyPromo", usd(P3.raw.unshaded_cpm), usd(P3.final.shaded_bid_cpm), pc(P3.final.predicted_win_prob), { text: "Bid, shaded 45%", color: C.accent4, bold: true }],
      ["4 Off-peak prospect", "Silver, Las Vegas, 1 night, 75 days out, mid-morning", usd(P4.raw.unshaded_cpm), usd(P4.final.shaded_bid_cpm), pc(P4.final.predicted_win_prob), { text: "Bid, shaded 69%", color: C.accent4, bold: true }]],
      MX, 1.4, 12.1, [2.7, 3.7, 1.3, 1.1, 0.9, 2.4], { fontSize: 12, rowH: 0.75 });
    bullets(s, ["Each scenario slide is a real screenshot of Tab 1 (Live Bid Inspector) for that persona at tROAS 4x, floor $0.50, cap $60, alpha = 1.", "Then we zoom out: Tab 2 replays 2,000+ auctions, Tab 3 stress-tests the API, Tab 6 walks one impression through every stage."], MX, 5.55, 12.1, 1.3, { fontSize: 14, gap: 6 }); }

  async function scenario(title, key, persona, bl, notes) {
    const s = content(title, notes);
    await img(s, `presentation/assets/${key}.png`, MX, 1.3, 7.7, 5.1, "screenshot-" + key, 1800);
    txt(s, `Streamlit, Tab 1: ${persona}`, MX, 6.5, 7.7, 0.3, { fontSize: 11, color: C.accent5, align: "center" });
    card(s, 8.55, 1.3, 4.25, 5.45, C.background2, "scn-" + key); txt(s, "What happens", 8.75, 1.4, 3.9, 0.35, { fontSize: 16, bold: true, color: C.accent1 });
    bullets(s, bl, 8.75, 1.85, 3.9, 4.8, { fontSize: 14, gap: 8 });
  }
  await scenario("Scenario 1 · Miami last-minute booker", "s1_miami_booker", "High-Intent Last-Minute Miami Booker", [
    `Model sees the strongest cross in the data: pCTR ${pc(P1.final.pctr, 1)}, pCVR ${pc(P1.final.pcvr, 1)}.`, `True value is ${usd(P1.raw.unshaded_cpm)} CPM, well above typical prices (p50 ${usd(P1.raw.clearing_price_quantiles.p50, 0)}).`,
    `Unconstrained optimum b* = ${usd(P1.raw.shaded_bid_cpm)} (shade ${f1(P1.raw.shading_ratio_pct)}%).`, `The $60 cap binds: final bid $60 with P(win) ${pc(P1.final.predicted_win_prob)} instead of ${pc(P1.raw.predicted_win_prob)}.`, "Lesson: guardrails trade some expected surplus for risk control."],
    "Point at the green line (final bid) left of the surplus peak: the cap, not the model, set it.");
  await scenario("Scenario 2 · Casual blog window shopper", "s2_casual_blogger", "Casual Travel Blog Window Shopper", [
    `pCTR ${pc(P2.final.pctr, 2)} and an early, low-intent profile give a value of only ${usd(P2.raw.unshaded_cpm)} CPM.`, `Market p10 price is ${usd(P2.raw.clearing_price_quantiles.p10)}: even the cheapest clearing prices exceed the value.`, "Value is below the $0.50 reserve floor, so the engine returns a no-bid (shaded bid $0, P(win) 0%).",
    "Lesson: the best bid is sometimes no bid, which saves budget for impressions that clear the ROAS target."], "The yellow banner in the app is the no-bid flag.");
  await scenario("Scenario 3 · Platinum loyalty suite searcher", "s3_platinum_suite", "Platinum Loyalty Luxury Suite Searcher", [
    `High-value profile: v = ${usd(P3.raw.unshaded_cpm)} CPM; clearing prices are high too (p50 ${usd(P3.raw.clearing_price_quantiles.p50, 0)}, p90 ${usd(P3.raw.clearing_price_quantiles.p90, 0)}).`, `Optimal bid ${usd(P3.final.shaded_bid_cpm)}: shade ${f1(P3.raw.shading_ratio_pct)}% for a ${pc(P3.final.predicted_win_prob)} win probability.`,
    `Expected surplus ${usd(P3.raw.expected_surplus_cpm)} CPM, below the cap so no guardrail interferes.`, "Lesson: for premium inventory the solver still gives away almost half the value, because the price distribution is wide."], "Compare with scenario 1: same logic, but here the cap does not bind.");
  await scenario("Scenario 4 · Low-margin off-peak prospect", "s4_offpeak_prospect", "Low-Margin Off-Peak Prospect", [
    `Modest value (${usd(P4.raw.unshaded_cpm)} CPM) in a cheap, tight market: p10 to p90 is ${usd(P4.raw.clearing_price_quantiles.p10)} to ${usd(P4.raw.clearing_price_quantiles.p90)}.`, `Optimal bid ${usd(P4.final.shaded_bid_cpm)} shades ${f1(P4.raw.shading_ratio_pct)}% and still wins ${pc(P4.final.predicted_win_prob)} of the time.`,
    `Expected surplus ${usd(P4.raw.expected_surplus_cpm)} CPM per impression.`, "Lesson: when the market is cheap and narrow, deep shading is almost free; truthful bidding would overpay 3x."], "Tight price distribution means we can bid low and still win.");

  { const s = content("Scenario 5 · The strategy arena: thousands of auctions", "Tab 2: replay of held-out impressions against true clearing prices.");
    await img(s, "presentation/assets/arena.png", MX, 1.3, 8.0, 5.5, "screenshot-arena", 2000);
    card(s, 8.9, 1.3, 3.9, 5.5, C.background2, "arena-text"); txt(s, "What the portfolio view shows", 9.1, 1.4, 3.5, 0.6, { fontSize: 16, bold: true, color: C.accent1 });
    bullets(s, [`Static audience wins only ${pc(A.win_rate)} (cheap fixed bids).`, `Unshaded ML wins ${pc(B.win_rate)} but spends ${usd(B.total_spend, 0)}.`, `Shaded ML wins ${pc(Cc.win_rate)} and spends ${usd(Cc.total_spend, 0)}: surplus ${usd(Cc.net_surplus, 1)} vs ${usd(B.net_surplus, 1)}.`, "Sidebar knobs (ROAS, floor, cap, alpha) re-run the replay live."], 9.1, 2.05, 3.5, 4.6, { fontSize: 14, gap: 8 }); }

  { const s = content("Scenario 6 · Stress test: from 100 to 2,500 impressions", "Tab 3: calls /batch_bid across batch sizes and plots percentiles against the 10 ms line.");
    await img(s, "presentation/assets/profiler.png", MX, 1.3, 8.0, 5.5, "screenshot-profiler", 2000);
    card(s, 8.9, 1.3, 3.9, 5.5, C.background2, "prof-text"); txt(s, "Reading the profile", 9.1, 1.4, 3.5, 0.4, { fontSize: 16, bold: true, color: C.accent1 });
    bullets(s, ["Throughput rises with batch size (34k to 213k imps/s through the live API).", "Latency crosses 10 ms near 1,000 to 2,500 impressions: that is HTTP/JSON and CPU encoding, not the GPU.", "Single bids (the real RTB case) stay far under the SLA.", `Server-side only, batch 2,500 takes ${f1(lb.batches["2500"].p50_ms)} ms (benchmark).`], 9.1, 1.9, 3.5, 4.8, { fontSize: 14, gap: 8 }); }

  { const s = content("Scenario 7 · End-to-end tab, part 1: logs, encoding, flow", "Tab 6 begins with the metric-annotated flow diagram and the raw censored rows.");
    await img(s, "presentation/assets/e2e_part1.png", MX, 1.25, 5.6, 5.65, "screenshot-e2e-1", 1600);
    card(s, 6.5, 1.3, 6.3, 5.5, C.background2, "e2e1-text"); txt(s, "Reading the top of the tab", 6.7, 1.4, 5.9, 0.4, { fontSize: 16, bold: true, color: C.accent1 });
    bullets(s, ["The diagram prints each stage's measured metric inside its node, so one picture is both documentation and scorecard.", "Stage 0 lists three real rows: won with price, lost with min-bid-to-win signal, lost censored at our bid.", "Metric cards underneath: 25,000 rows, 49.9% win rate, 50.1% censored, 249 conversions.", "Stage 1 encodes two personas side by side (vocabulary index and standardised values)."], 6.7, 1.9, 5.9, 4.8, { fontSize: 15, gap: 10 }); }

  { const s = content("Scenario 7 · End-to-end tab, part 2: replay and overall", "The last sections show the guardrail outcomes and two replayed auctions.");
    await img(s, "presentation/assets/e2e_part4.png", MX, 1.25, 5.6, 5.65, "screenshot-e2e-4", 1600);
    card(s, 6.5, 1.3, 6.3, 5.5, C.background2, "e2e4-text"); txt(s, "Reading the bottom of the tab", 6.7, 1.4, 5.9, 0.4, { fontSize: 16, bold: true, color: C.accent1 });
    bullets(s, ["Stage 5: Miami booker hits the cap, Casual shopper is a no-bid, Off-peak passes through unchanged.", "Stage 6, example 1: shading wins at a fraction of the unshaded price and keeps surplus.", "Stage 6, example 2: shading loses an auction that the unshaded bid wins: the price of shading.", "Overall block: spend -62%, surplus +81% vs unshaded, 12.0x ROAS, 0.53 / 1.20 ms single-bid latency."], 6.7, 1.9, 5.9, 4.8, { fontSize: 15, gap: 10 }); }

  // ===================================================== SECTION 6
  divider("6", "Conclusions & next steps", "What we can claim today, what we cannot, and what to do next");
  { const s = content("Key takeaways and honest limitations", "Be explicit about what the synthetic setup can and cannot prove.");
    card(s, MX, 1.35, 5.95, 5.4, C.background2, "takeaways"); txt(s, "What we can claim", MX + 0.2, 1.45, 5.5, 0.4, { fontSize: 18, bold: true, color: C.accent4 });
    bullets(s, ["Censoring-aware price modelling is essential: ignoring it inflates win probability to 77% (real 49%).", "Per-impression shading cuts spend by 62% and lifts surplus 81% vs truthful ML bidding in the simulation.", "The full flow runs in about half a millisecond per bid on a single GPU with CUDA graphs.", "Everything is reproducible: one script, 17 tests, 31 verified artifacts."], MX + 0.2, 1.95, 5.55, 4.7, { fontSize: 15, gap: 10 });
    card(s, 6.75, 1.35, 6.05, 5.4, C.background2, "limitations"); txt(s, "What we cannot claim yet", 6.95, 1.45, 5.6, 0.4, { fontSize: 18, bold: true, color: C.accent3 });
    bullets(s, ["Synthetic data: the replay is exact inside the simulation, not a market result.", "25k-row models are small-data: logistic regression matches DCNv2 on pCTR AUC; only about 40 test conversions.", "Realized ROAS and the value head are noisy at this sample size.", "Cap binding on mis-valued impressions limits shading gains; the model overvalues some extreme profiles.", "HTTP latency for large batches exceeds 10 ms; the SLA is met for single bids only."], 6.95, 1.95, 5.65, 4.7, { fontSize: 15, gap: 10 }); }
  { const s = content("Next steps", "Prioritised by how much each reduces risk.");
    [["1", "Run --full (250k rows)", "Re-evaluate DCNv2 vs logistic regression, value head and confidence intervals; refresh this deck."], ["2", "Add uncertainty & ablations", "Bootstrap CIs on every metric; ablate cross layers, fused embeddings, ESMM."], ["3", "Real log replay", "Calibrate against a bid landscape from real exchange logs; off-policy evaluation."],
      ["4", "Pacing & frequency caps", "Budget PID pacing, frequency capping, multi-day dynamics."], ["5", "Serving hardening", "ONNX/TensorRT or Triton export; batch encoder on GPU; multi-GPU option."]].forEach((r, i) => {
      const y = 1.4 + i * 1.07; card(s, MX, y, 12.1, 0.92, C.background2, "next-" + r[0]);
      s.addShape(pres.ShapeType.ellipse, { x: MX + 0.2, y: y + 0.18, w: 0.56, h: 0.56, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, objectName: "next-badge-" + r[0] });
      s.addText(r[0], { x: MX + 0.2, y: y + 0.18, w: 0.56, h: 0.56, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
      txt(s, r[1], MX + 1.0, y + 0.1, 3.7, 0.7, { fontSize: 17, bold: true, valign: "middle" }); txt(s, r[2], MX + 4.8, y + 0.1, 7.1, 0.7, { fontSize: 14, color: C.accent5, valign: "middle" }); }); }

  // ===================================================== APPENDIX
  divider("A", "Appendix", "Repository map, API, configuration, full metrics, diagnostics, mathematics, testing");
  { const s = content("A1 · Repository map and how to run");
    tbl(s, ["Path", "Contents"], [["src/data", "synthetic_rtb_generator.py, features.py (shared encoder), feature_visualizer.py"], ["src/models", "dcnv2_esmm.py, bid_shader.py (price net + GPU solver), baselines.py"], ["src/training", "train_valuation, train_shading, evaluate, plot_generator, baseline_comparison"], ["src/inference", "rtb_engine.py: thread-safe engine, CUDA graphs, replay"], ["api / ui / tests", "Flask + Swagger, 6-tab Streamlit studio, pytest + Playwright capture"], ["output/", "models, metrics, plots, feature_visualizations, screenshots, logs"], ["presentation/", "this deck, build script, scenario captures"]], MX, 1.3, 7.4, [2.0, 5.4], { fontSize: 12, rowH: 0.58 });
    card(s, 8.3, 1.3, 4.5, 4.1, C.background2, "run-cmds"); txt(s, "Run it", 8.5, 1.4, 4.1, 0.35, { fontSize: 16, bold: true, color: C.accent1 });
    bullets(s, ["pip install -r requirements.txt", "playwright install chromium", "./run_e2e.sh --fast-dev (25k rows, about 1.5 min)", "./run_e2e.sh --full (250k rows)", "Flask :5000, Streamlit :8501"], 8.5, 1.85, 4.1, 3.4, { fontSize: 14, gap: 8 });
    txt(s, "Environment used: RTX 3090, CUDA 13.2, PyTorch 2.15, Python 3.12.", 8.3, 5.6, 4.5, 0.7, { fontSize: 13, color: C.accent5 }); }
  { const s = content("A2 · REST API reference");
    tbl(s, ["Endpoint", "Method", "Purpose", "Key outputs"], [["/health", "GET", "Service status, GPU telemetry", "device, VRAM, model versions"], ["/api/v1/predict", "POST", "Stage-1 valuation only", "pCTR, pCVR, pCTCVR, V-hat, v"], ["/api/v1/bid", "POST", "Value + shade one impression", "shaded bid, win prob, p10/p50/p90, latency breakdown"],
      ["/api/v1/batch_bid", "POST", "Up to 5,000 impressions", "bids, throughput, summary"], ["/api/v1/simulate_auction", "POST", "Counterfactual replay A/B/C", "win rate, spend, bookings, ROAS, surplus"], ["/api/v1/metrics", "GET", "Offline metrics + live latency", "p50/p95/p99, requests served"], ["/api/v1/personas, /apidocs", "GET", "Demo personas, Swagger UI", "n/a"]], MX, 1.3, 12.1, [3.0, 0.9, 3.4, 4.8], { fontSize: 13, rowH: 0.6 });
    txt(s, "Request knobs: target_roas, reserve_floor_cpm, max_cpm_cap, alpha, pacing_multiplier. Invalid input returns HTTP 400 with JSON details.", MX, 6.3, 12.1, 0.5, { fontSize: 13, color: C.accent5 }); }
  { const s = content("A3 · Configuration and hyperparameters");
    tbl(s, ["Group", "Setting", "Value"], [["Data", "rows (fast / full), split", "25,000 / 250,000; 70/15/15 by user hash"], ["Valuation", "embedding, cross, deep", "12-dim fused; 3 layers rank 16; 256 > 128, dropout 0.1"], ["Valuation", "optimiser", "AdamW lr 2e-3, wd 1e-5, OneCycle, batch 512 (fast), patience 4"], ["Valuation", "loss weights", "CTR 1.0, CTCVR 1.0, value 0.5 (Huber delta 1)"], ["Shading", "network, optimiser", "8-dim embeddings, 128 > 64; AdamW lr 3e-3, batch 512"],
      ["Solver", "grid, Newton steps", "128 log-spaced points; 1"], ["Bidding", "target ROAS, floor, cap, alpha", "4.0; $0.50; $60; 1.0"], ["SLA", "end-to-end, batch shading", "10 ms; 2 ms"]], MX, 1.3, 12.1, [1.6, 4.0, 6.5], { fontSize: 13, rowH: 0.52 });
    txt(s, "Source of truth: configs/config.yaml.", MX, 6.55, 12.1, 0.4, { fontSize: 13, color: C.accent5 }); }
  { const s = content("A4 · Full valuation and price-model metrics");
    tbl(s, ["Target", "AUC", "PR-AUC", "Logloss", "ECE", "Base rate", "n"], [["pCTR (click)", f3(vm.pctr.auc), f3(vm.pctr.pr_auc), f3(vm.pctr.logloss), f3(vm.pctr.ece), f3(vm.pctr.base_rate), vm.pctr.n], ["pCTCVR (conversion)", f3(vm.pctcvr.auc), f3(vm.pctcvr.pr_auc), f3(vm.pctcvr.logloss), f3(vm.pctcvr.ece), f3(vm.pctcvr.base_rate), vm.pctcvr.n], ["pCVR given click", f3(vm.pcvr_given_click.auc), f3(vm.pcvr_given_click.pr_auc), f3(vm.pcvr_given_click.logloss), f3(vm.pcvr_given_click.ece), f3(vm.pcvr_given_click.base_rate), vm.pcvr_given_click.n]], MX, 1.3, 12.1, [3.0, 1.4, 1.4, 1.5, 1.4, 1.7, 1.7], { fontSize: 13, rowH: 0.5, align: "right" });
    tbl(s, ["Price-model and ESMM metric", "Value"], [["Censored NLL (model / context-free / won-only)", `${f3(sm.censored_nll_model)} / ${f3(sm.censored_nll_context_free_baseline)} / ${f3(CP[k0].censored_nll)}`], ["Win-prob ECE / AUC at historical bid", `${f3(sm.win_prob_ece_at_hist_bid)} / ${f3(sm.win_prob_auc)}`], ["p10-p90 coverage of true price / PIT mean", `${pc(sm.p10_p90_coverage_of_true_price, 1)} / ${f3(sm.pit_mean)}`], ["Mean predicted sigma", f3(sm.mean_predicted_sigma)], ["ESMM corr vs truth: pCTR / pCVR (entire space)", `${f3(vm.esmm_vs_ground_truth.pctr_corr_vs_truth)} / ${f3(vm.esmm_vs_ground_truth.pcvr_corr_entire_space)}`], ["Value-head log-MAE on converted", f3(vm.value_log_mae_on_converted)]], MX, 3.4, 12.1, [7.0, 5.1], { fontSize: 13, rowH: 0.5 }); }
  { const s = content("A5 · Diagnostic plots");
    await img(s, "output/plots/02_pctr_pcvr_calibration_and_roc.png", MX, 1.3, 6.0, 5.5, "calibration-roc"); await img(s, "output/plots/01_training_validation_curves.png", 6.9, 1.3, 5.9, 4.8, "training-curves");
    txt(s, "Left: ROC, precision-recall and reliability diagrams. Right: multi-task and censored-NLL curves (valuation overfits after about 6 epochs at 25k rows).", 6.9, 6.2, 5.9, 0.7, { fontSize: 12, color: C.accent5 }); }
  { const s = content("A6 · Mathematical formulation");
    card(s, MX, 1.3, 12.1, 5.5, C.background2, "math");
    const eq = [["Impression value (CPM $)", "v = 1000 x pCTR x pCVR x V-hat x kappa / tROAS"], ["Cross layer (low-rank DCNv2)", "x(l+1) = x0 * ( V_l ( U_l' x_l ) + b_l ) + x_l"], ["ESMM", "pCTCVR = pCTR x pCVR;  L = BCE(pCTR, click) + BCE(pCTCVR, conv) + 0.5 Huber(log V-hat, log V | conv)"],
      ["Price distribution", "ln z | x ~ N( mu(x), sigma(x)^2 );  F(b) = Phi( (ln b - mu) / sigma )"], ["Censored NLL", "won: -log f(z);  lost with bid c: -log( 1 - F(c) )"], ["Optimal shaded bid", "b* = argmax over [floor, min(v, cap)] of (v - b) F(b);  FOC: -F(b) + (v - b) f(b) = 0"], ["Final bid", "b = clip( alpha b* + (1 - alpha) v , floor, cap ) x pacing;  no-bid if v < floor"]];
    eq.forEach((e, i) => { txt(s, e[0], MX + 0.25, 1.45 + i * 0.75, 3.4, 0.6, { fontSize: 14, bold: true, color: C.accent1, valign: "middle" }); txt(s, e[1], MX + 3.8, 1.45 + i * 0.75, 8.1, 0.6, { fontSize: 14, valign: "middle", fontFace: "Cambria" }); }); }
  { const s = content("A7 · Testing and verification");
    tbl(s, ["Suite", "What it proves"], [["test_models.py (9 tests)", "DCNv2 shapes, pCTCVR = pCTR x pCVR, value > 0, value monotone in ROAS, cross layer low-rank, solver >= brute force for three sigmas, guardrails and alpha = 0 truthful bid, censored NLL recovers true log-normal parameters (and the won-only estimate is biased)"],
      ["test_api.py (8 tests)", "Health, bid schema and math, validation 400s, ROAS/alpha controls, batch limits (5,001 rejected), replay and metrics, single-bid p99 under 10 ms, Swagger served"], ["capture_screenshots.py", "Playwright headless Chromium: 7 captures; fails on any console or page error"], ["run_e2e.sh", "End-to-end run; verifies 31 expected artifacts exist and are non-empty"]], MX, 1.3, 12.1, [3.2, 8.9], { fontSize: 13, rowH: 0.9 });
    txt(s, "A bug found by the tests: a reserve floor of 0 produced NaN bids in the log-spaced grid; fixed by clamping the lower bound to 0.01.", MX, 6.45, 12.1, 0.6, { fontSize: 14, color: C.accent5 }); }

  // ===================================================== GLOSSARY
  divider("G", "Glossary", "Domain terms, machine-learning terms and abbreviations");
  const gl = (title, rows) => { const s = content(title); tbl(s, ["Term", "Abbrev.", "Meaning in this project", "High-level definition"], rows, MX, 1.25, 12.1, [2.0, 0.95, 4.2, 4.95], { fontSize: 12, rowH: 0.66 }); };
  gl("Glossary 1 · Advertising domain terms", [
    ["Real-Time Bidding", "RTB", "Auction run per ad impression in milliseconds", "Buying a single ad view through an automated auction while the page loads."], ["Programmatic advertising", "n/a", "Machine-driven buying and selling of ad space", "Ad trading done by software instead of manual insertion orders."],
    ["Demand-Side Platform", "DSP", "Our system: values impressions and bids", "Software advertisers use to buy impressions across exchanges."], ["Ad exchange / SSP", "SSP", "OpenX, PubMatic, Magnite, IndexExchange", "Marketplaces that run the auction for publishers' ad slots."],
    ["Impression", "n/a", "One ad view; one bid request", "A single display of an ad to a user."], ["Retargeting", "n/a", "Reaching users who already searched a hotel destination", "Showing ads to people who previously interacted with the advertiser."],
    ["OpenRTB", "n/a", "Format of the bid request the exchange sends", "Industry standard protocol for RTB messages."]]);
  gl("Glossary 2 · Auction and bidding terms", [
    ["First-price auction", "n/a", "Winner pays its own bid", "Auction rule where price paid equals the winning bid (so overbidding hurts)."], ["Clearing price", "z", "Market price needed to win; latent unless we win", "The lowest bid that would have won the impression."],
    ["Bid shading", "n/a", "Bidding below value to keep surplus", "Lowering a bid under your valuation to trade win rate for profit."], ["Right-censoring", "n/a", "Lost auctions only tell us z > our bid", "Knowing only that a value is above a threshold, not its exact value."],
    ["Reserve floor", "n/a", "Minimum CPM we will bid; below it means no-bid", "A price below which a bid is not placed."], ["Win rate", "n/a", "Share of auctions won", "Wins divided by auctions entered."],
    ["Net advertiser surplus", "n/a", "Sum of (true value - payment) on won auctions", "Value gained minus money paid."]]);
  gl("Glossary 3 · Performance and value terms", [
    ["Cost per mille", "CPM", "Price per 1,000 impressions; our bid unit", "Standard price unit for ad inventory."], ["Click-through rate", "CTR", "Probability an impression is clicked (pCTR)", "Clicks divided by impressions."], ["Conversion rate", "CVR", "Probability a click becomes a booking (pCVR)", "Bookings divided by clicks."],
    ["Return on ad spend", "ROAS", "Attributed bookings divided by ad spend", "Revenue earned per dollar of advertising."], ["Target ROAS", "tROAS", "ROAS the advertiser demands (2 to 10x)", "The return level used to discount value into a bid ceiling."], ["Booking value", "V", "Revenue of a booking (LogNormal in the simulation)", "Money a converted stay is worth."],
    ["Attribution factor", "kappa", "Calibration deflating synthetic rates to market CPMs", "Share of booking value credited to the ad."]]);
  gl("Glossary 4 · Machine-learning terms", [
    ["Deep & Cross Network v2", "DCNv2", "Cross layers + deep MLP backbone", "Network that learns feature interactions explicitly and implicitly."], ["Entire Space Multi-Task Model", "ESMM", "Trains CVR through pCTCVR on all impressions", "Multi-task design avoiding sample-selection bias in conversion models."],
    ["Sample selection bias", "SSB", "CVR trained only on clicked rows is biased", "Training population differs from the serving population."], ["Embedding", "n/a", "Learned vector for each category value", "Dense representation of a categorical value."], ["Censored likelihood", "NLL", "Density for wins, survival for losses", "Likelihood that handles partially observed outcomes."],
    ["Log-normal distribution", "n/a", "Model of clearing prices and booking values", "Positive, right-skewed distribution; its log is normal."], ["Survival function", "1-F", "Probability the price exceeds our bid", "Chance that an event happens beyond a threshold."]]);
  gl("Glossary 5 · Evaluation and systems terms", [
    ["Area under ROC curve", "AUC", "Ranking quality of pCTR / pCTCVR", "Chance a random positive scores above a random negative."], ["Expected calibration error", "ECE", "Gap between predicted and observed rates", "Average miscalibration across probability bins."], ["Probability integral transform", "PIT", "Where true price falls in predicted distribution", "Uniform if the predicted distribution is calibrated."],
    ["Mean absolute error", "MAE", "Error of log booking value", "Average absolute prediction error."], ["Mixed precision", "AMP", "bf16 autocast during training", "Using lower-precision numbers to speed up GPU math."], ["CUDA graph", "n/a", "Pre-recorded GPU work replayed per bid", "Removes per-kernel launch overhead for tiny workloads."],
    ["Out-of-vocabulary", "OOV", "Unseen category index 0", "Placeholder for values not seen in training."]]);
  { const s = content("Glossary 6 · Abbreviations");
    const ab = [["AMP", "Automatic Mixed Precision"], ["API", "Application Programming Interface"], ["AUC", "Area Under the ROC Curve"], ["CPM", "Cost Per Mille (1,000 impressions)"], ["CTR / CVR", "Click-Through / Conversion Rate"], ["CUDA", "NVIDIA parallel computing platform"], ["DCN", "Deep & Cross Network"], ["DSP / SSP", "Demand-Side / Supply-Side Platform"], ["E2E", "End-to-end"], ["ECE", "Expected Calibration Error"], ["EDA", "Exploratory Data Analysis"], ["ESMM", "Entire Space Multi-Task Model"],
      ["GPU / VRAM", "Graphics Processing Unit / its memory"], ["JSONL", "JSON Lines (one record per line)"], ["MAE", "Mean Absolute Error"], ["NLL", "Negative Log-Likelihood"], ["OOV", "Out Of Vocabulary"], ["p50/p95/p99", "50th/95th/99th percentile latency"], ["PIT", "Probability Integral Transform"], ["ROAS / tROAS", "Return On Ad Spend / target"], ["RTB", "Real-Time Bidding"], ["SLA", "Service-Level Agreement (10 ms)"], ["SSB", "Sample Selection Bias"], ["kappa, alpha, mu, sigma", "Attribution factor, shading aggressiveness, price location, price spread"]];
    tbl(s, ["Abbrev.", "Expansion"], ab.slice(0, 12), MX, 1.3, 5.9, [1.7, 4.2], { fontSize: 12, rowH: 0.44 }); tbl(s, ["Abbrev.", "Expansion"], ab.slice(12), 6.8, 1.3, 6.0, [1.8, 4.2], { fontSize: 12, rowH: 0.44 }); }

  const file = path.join(__dirname, "RTB_Impression_Valuation_End_to_End.pptx");
  await pres.writeFile({ fileName: file });
  await applyTheme(file, THEME);
  console.log("wrote", file);
})();
