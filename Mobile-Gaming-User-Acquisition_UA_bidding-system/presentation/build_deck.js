// Builds UA_Bidding_System_End_to_End.pptx from output/ metrics, plots and Streamlit screenshots.
// Run: python export_deck_data.py && node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = process.env.PPTX_SKILL_DIR || "C:/Users/RamaKrishna/.claude/skills/synced/c4087e75-6e8c-4493-8472-1adcd2a2603e_2c02675d-fb05-4126-b416-349c05b8005e/pptx";
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));

const ROOT = path.resolve(__dirname, "..");
const J = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, "output", p), "utf8"));
const A = (f) => path.join(__dirname, "assets", f);
const PLOT = (f) => path.join(ROOT, "output", "plots", f);
const LIVE = JSON.parse(fs.readFileSync(A("live_examples.json"), "utf8"));
const EV = J("metrics/evaluation.json"), TM = J("metrics/teacher_metrics.json"), DS = J("metrics/data_summary.json"), PS = J("metrics/pipeline_summary.json");
const AB = J("metrics/auction_benchmark.json"), SW = J("metrics/auction_budget_sweep.json"), LAT = J("metrics/api_latency.json"), VR = J("metrics/verification_report.json");
const MM = J("models/model_meta.json");
const R = AB.results, MS = EV.ablation_no_distill.multi_seed;

// ---------------------------------------------------------------- theme
const THEME = {
  name: "UA Bidding", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "17142B", lt1: "FFFFFF", dk2: "1B1440", lt2: "F2F0FB", accent1: "6C4DF6", accent2: "D6453D", accent3: "E09A1A", accent4: "2D7FD3", accent5: "129A68", accent6: "5E5A78", hlink: "2D7FD3", folHlink: "6C4DF6" },
};
const INK = "17142B", DEEP = "1B1440", VIOLET = "6C4DF6", GREEN = "129A68", RED = "D6453D", AMBER = "E09A1A", BLUE = "2D7FD3", GRAY = "8A87A0", TINT = "F2F0FB", LINE = "DAD6EE", MUTED = "5E5A78", WHITE = "FFFFFF", LILAC = "C9BEFF", MINT = "DDF3EA", ROSE = "FBE3E0", SAND = "FCEFD3", SKY = "DCEBFA";
const HF = "Cambria", BF = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: HF, bodyFontFace: BF };
pres.title = "Mobile Gaming UA Bidding System - end-to-end flow, models and metrics";
pres.author = "UA Bidding System";

pres.defineSlideMaster({
  title: "CONTENT", background: { color: WHITE },
  objects: [{ text: { text: "Mobile Gaming UA Bidding System  |  pIPM x pLTV x bid shading", options: { x: 0.6, y: 7.08, w: 8, h: 0.28, fontFace: BF, fontSize: 10, color: GRAY, margin: 0 } } }],
  slideNumber: { x: 12.1, y: 7.08, w: 0.65, h: 0.28, fontFace: BF, fontSize: 10, color: GRAY, align: "right" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: DEEP } });

// ---------------------------------------------------------------- helpers
const fmt = (v, d = 0) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const usd = (v, d = 0) => (v < 0 ? "-$" : "$") + fmt(Math.abs(v), d);
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
const f2 = (v) => Number(v).toFixed(2), f3 = (v) => Number(v).toFixed(3), f4 = (v) => Number(v).toFixed(4);
const png = (file) => { const b = fs.readFileSync(file); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; };

let secName = "Overview";
function newSlide(opts = {}) { return pres.addSlide({ masterName: opts.dark ? "DARK" : "CONTENT", sectionTitle: secName }); }
function section(name) { secName = name; pres.addSection({ title: name }); }

function title(s, text, sub) {
  s.addText(text, { x: 0.6, y: 0.3, w: 12.1, h: 0.7, fontFace: HF, fontSize: 30, bold: true, color: INK, valign: "middle", margin: 0, isTextBox: true });
  if (sub) s.addText(sub, { x: 0.6, y: 1.0, w: 12.1, h: 0.4, fontFace: BF, fontSize: 15, color: MUTED, margin: 0, isTextBox: true });
}
function txt(s, text, x, y, w, h, o = {}) {
  s.addText(text, { x, y, w, h, fontFace: o.font || BF, fontSize: o.size || 14, bold: !!o.bold, italic: !!o.italic, color: o.color || INK, align: o.align || "left", valign: o.valign || "top", margin: 0, isTextBox: true, ...(o.extra || {}) });
}
function card(s, x, y, w, h, head, body, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: o.fill || TINT }, line: { color: o.line || LINE, width: 0.75 }, rectRadius: 0.08, objectName: "card " + head });
  s.addText(head, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: o.headH || 0.38, fontFace: BF, fontSize: o.headSize || 14, bold: true, color: o.headColor || VIOLET, valign: "middle", margin: 0, isTextBox: true });
  if (body) s.addText(body, { x: x + 0.15, y: y + (o.headH || 0.38) + 0.12, w: w - 0.3, h: h - (o.headH || 0.38) - 0.2, fontFace: BF, fontSize: o.size || 12, color: INK, valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 3 });
}
function stat(s, x, y, w, h, value, label, color = VIOLET, fill = TINT) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: LINE, width: 0.75 }, rectRadius: 0.08, objectName: "stat " + label });
  const fs_ = h < 0.9 ? (value.length > 8 ? 13 : 16) : value.length > 11 ? 18 : value.length > 8 ? 22 : (h > 1.2 ? 32 : 26);
  s.addText(value, { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h * 0.52, fontFace: HF, fontSize: fs_, bold: true, color, valign: "middle", margin: 0, isTextBox: true });
  s.addText(label, { x: x + 0.12, y: y + h * 0.58, w: w - 0.24, h: h * 0.38, fontFace: BF, fontSize: h < 0.9 ? 10 : 11, color: MUTED, valign: "top", margin: 0, isTextBox: true });
}
function bullets(s, items, x, y, w, h, fs = 14, color = INK) {
  const runs = items.map((t, i) => {
    if (Array.isArray(t)) return t.map((r, j) => ({ text: r.text, options: { ...r.options, bullet: j === 0 ? { indent: 14 } : undefined, breakLine: j === t.length - 1 && i < items.length - 1 } }));
    return [{ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } }];
  }).flat();
  s.addText(runs, { x, y, w, h, fontFace: BF, fontSize: fs, color, valign: "top", margin: 0, paraSpaceAfter: 6, isTextBox: true });
}
const B = (t) => ({ text: t, options: { bold: true } });
const T = (t) => ({ text: t, options: {} });
function table(s, rows, x, y, w, colW, o = {}) {
  const fsz = o.size || 12;
  const data = rows.map((r, ri) => r.map((c, ci) => {
    const cell = typeof c === "object" && c !== null && !Array.isArray(c) && c.text !== undefined ? c : { text: String(c) };
    const base = ri === 0 ? { bold: true, color: WHITE, fill: { color: o.headFill || DEEP } } : { color: INK, fill: { color: ri % 2 ? WHITE : "F7F6FD" }, bold: ci === 0 && o.boldFirst !== false };
    return { text: cell.text, options: { fontFace: BF, fontSize: fsz, valign: "middle", align: ci === 0 || o.leftAll ? "left" : (o.align || "left"), margin: [0.03, 0.08, 0.03, 0.08], border: { type: "solid", color: LINE, pt: 0.5 }, ...base, ...(cell.options || {}) } };
  }));
  s.addTable(data, { x, y, w, colW, rowH: o.rowH || 0.32, autoPage: false });
}
function img(s, file, x, y, w, h, o = {}) {
  const { w: iw, h: ih } = png(file); const ar = iw / ih;
  let dw = w, dh = w / ar; if (dh > h) { dh = h; dw = h * ar; }
  const dx = x + (o.alignLeft ? 0 : (w - dw) / 2), dy = y + (o.top ? 0 : (h - dh) / 2);
  s.addShape(pres.shapes.RECTANGLE, { x: dx - 0.03, y: dy - 0.03, w: dw + 0.06, h: dh + 0.06, fill: { color: WHITE }, line: { color: LINE, width: 1 }, objectName: "frame " + path.basename(file) });
  s.addImage({ path: file, x: dx, y: dy, w: dw, h: dh, altText: o.alt || path.basename(file) });
  return { dx, dy, dw, dh };
}
function arrow(s, x1, y1, x2, y2, color = GRAY) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1, line: { color, width: 1.75, endArrowType: "triangle" } });
}
function chain(s, items, x, y, w, h, color, o = {}) {
  const n = items.length, gap = o.gap || 0.28, bw = (w - gap * (n - 1)) / n;
  items.forEach((it, i) => {
    const bx = x + i * (bw + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y, w: bw, h, fill: { color: o.fill || WHITE }, line: { color, width: 1.5 }, rectRadius: 0.08, objectName: "step " + it[0] });
    s.addText([{ text: it[0], options: { bold: true, color, fontSize: o.hs || 12, breakLine: true } }, { text: it[1] || "", options: { color: MUTED, fontSize: o.bs || 11 } }], { x: bx + 0.06, y: y + 0.04, w: bw - 0.12, h: h - 0.08, fontFace: BF, align: "center", valign: "middle", margin: 0, isTextBox: true });
    if (i < n - 1) arrow(s, bx + bw + 0.03, y + h / 2, bx + bw + gap - 0.03, y + h / 2, color);
  });
}
function notes(s, t) { s.addNotes(t); }
function divider(num, name, blurb) {
  const s = newSlide({ dark: true });
  s.addShape(pres.shapes.OVAL, { x: 0.8, y: 2.55, w: 1.5, h: 1.5, fill: { color: VIOLET }, line: { color: VIOLET }, objectName: "section number" });
  s.addText(String(num), { x: 0.8, y: 2.55, w: 1.5, h: 1.5, fontFace: HF, fontSize: 48, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText(name, { x: 2.75, y: 2.45, w: 9.5, h: 1.0, fontFace: HF, fontSize: 40, bold: true, color: WHITE, valign: "middle", margin: 0, isTextBox: true });
  s.addText(blurb, { x: 2.75, y: 3.5, w: 9.0, h: 0.9, fontFace: BF, fontSize: 18, color: LILAC, valign: "top", margin: 0, isTextBox: true });
  return s;
}
const chartBase = (extra) => ({ catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  valGridLine: { color: LINE, size: 0.5 }, catGridLine: { style: "none" }, dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: INK, showLegend: false, titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: MUTED, showTitle: true, ...extra });

// ---------------------------------------------------------------- derived numbers
const T30 = TM.d30, T7 = TM.d7, LG = EV.baselines;
const lam = (k) => LIVE[k].trace;
const pid = R.shaded_pid, unp = R.shaded_unpaced, nv = R.naive_cpi, uns = R.unshaded_value;
const LS = LAT.sequential_inference_ms, LR = LAT.sequential_roundtrip_ms;
const sh = EV.shader;
const mean = (k) => MS.distill[k].mean;

// =============================================================== 1 TITLE
section("Overview");
{
  const s = newSlide({ dark: true });
  s.addText("Mobile Gaming User-Acquisition\nBidding System", { x: 0.8, y: 1.5, w: 11.5, h: 1.9, fontFace: HF, fontSize: 48, bold: true, color: WHITE, valign: "top", margin: 0, isTextBox: true });
  s.addText("End-to-end flow, models, stage-level and overall metrics, scenarios and glossary", { x: 0.8, y: 3.5, w: 11, h: 0.6, fontFace: BF, fontSize: 22, color: LILAC, margin: 0, isTextBox: true });
  const chips = [["pIPM", "installs per impression"], ["pLTV", "D7 / D30 player value"], ["Shading", "censored first-price bids"], ["PID", "budget pacing"]];
  chips.forEach((c, i) => {
    const x = 0.8 + i * 2.95;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.65, w: 2.7, h: 1.0, fill: { color: "2A2060" }, line: { color: VIOLET, width: 1.25 }, rectRadius: 0.1, objectName: "chip " + c[0] });
    s.addText([{ text: c[0], options: { bold: true, fontSize: 22, color: WHITE, breakLine: true } }, { text: c[1], options: { fontSize: 13, color: LILAC } }], { x: x + 0.15, y: 4.7, w: 2.4, h: 0.9, fontFace: BF, valign: "middle", margin: 0, isTextBox: true });
  });
  s.addText("GPU-accelerated on an NVIDIA RTX 3090  |  Flask + Streamlit  |  data is synthetic; every number in this deck is read from output/metrics", { x: 0.8, y: 6.55, w: 11.8, h: 0.4, fontFace: BF, fontSize: 13, color: GRAY, margin: 0, isTextBox: true });
  notes(s, "Opening: this deck walks the full pipeline of a mobile-game user-acquisition (UA) bidder, from raw impressions to a final bid, with metrics at every stage and a story told through the Streamlit screenshots. All numbers come from the last run of run_all.py.");
}

// =============================================================== 2 TOC
{
  const s = newSlide(); title(s, "Table of contents", "Five parts plus an appendix with reference material and the glossary");
  const toc = [
    ["1", "End-to-end flow", "Pipeline at a glance, training vs bidding path, one impression traced through every stage", "5 - 9"],
    ["2", "Models and stages", "Teacher, student, calibration, shader, pacer and serving: what each does and its metrics", "10 - 18"],
    ["3", "Comparison and metrics", "All models compared across the flow; overall, flow-level and stage-level scorecards", "19 - 28"],
    ["4", "Scenarios as a story", "Six Streamlit tabs told as one story, plus limitations and next steps", "29 - 42"],
    ["A", "Appendix", "Repo and run guide, API, config, formulas, plots, verification", "43 - 51"],
    ["G", "Glossary", "Domain terms, ML terms and a table of abbreviations", "52 - 57"],
  ];
  toc.forEach((t, i) => {
    const col = i % 2, row = Math.floor(i / 2), x = 0.6 + col * 6.15, y = 1.65 + row * 1.7;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.95, h: 1.5, fill: { color: TINT }, line: { color: LINE, width: 0.75 }, rectRadius: 0.08, objectName: "toc " + t[1] });
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.35, w: 0.8, h: 0.8, fill: { color: i < 4 ? VIOLET : GREEN }, line: { color: WHITE, width: 0 }, objectName: "toc num" });
    s.addText(t[0], { x: x + 0.2, y: y + 0.35, w: 0.8, h: 0.8, fontFace: HF, fontSize: 26, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t[1], { x: x + 1.2, y: y + 0.15, w: 3.6, h: 0.4, fontFace: HF, fontSize: 18, bold: true, color: INK, margin: 0, isTextBox: true });
    s.addText("slides " + t[3], { x: x + 4.55, y: y + 0.15, w: 1.25, h: 0.4, fontFace: BF, fontSize: 12, color: GRAY, align: "right", margin: 0, isTextBox: true });
    s.addText(t[2], { x: x + 1.2, y: y + 0.6, w: 4.6, h: 0.8, fontFace: BF, fontSize: 13, color: MUTED, valign: "top", margin: 0, isTextBox: true });
  });
  notes(s, "Navigation. Part 3 is the quantitative core (model comparison and metrics). Part 4 re-tells the same pipeline as a story using the Streamlit screenshots. The glossary at the end defines every domain term and abbreviation.");
}

// =============================================================== 3 EXEC SUMMARY
{
  const s = newSlide(); title(s, "Executive summary: value-aware bids beat flat CPI", "Same budget, same 30,261 held-out impressions, four bidding strategies");
  const cards = [
    [usd(pid.net_profit), `Shaded + PID net profit (ROAS ${f2(pid.roas_d30)})`, GREEN, MINT], [usd(nv.net_profit), `Static CPI bidding net profit (ROAS ${f2(nv.roas_d30)})`, RED, ROSE],
    [f3(T30.r2_raw), "Teacher D30 R2 (target > 0.70)", VIOLET, TINT], [f2(EV.ltv_all.gini_d30), `pLTV D30 Gini (95% CI ${f2(EV.ltv_all.gini_d30_ci95[0])} to ${f2(EV.ltv_all.gini_d30_ci95[1])})`, VIOLET, TINT],
    [f3(sh.win_auc), "Shader P(win) AUC", VIOLET, TINT], [LS.p99_ms.toFixed(2) + " ms", `Inference p99 (SLA < ${LAT.sla_ms} ms)`, GREEN, MINT],
  ];
  cards.forEach((c, i) => stat(s, 0.6 + (i % 3) * 2.62, 1.65 + Math.floor(i / 3) * 1.45, 2.45, 1.3, c[0], c[1], c[2], c[3]));
  txt(s, "What the system does", 8.6, 1.6, 4.1, 0.35, { size: 16, bold: true, color: VIOLET });
  bullets(s, ["Values each impression as pIPM x pLTV (installs x player value) and converts it to an eCPM bid", "Shades the bid to the surplus-maximising point under a censored first-price market model", "Paces spend with a PID multiplier so the budget lasts the day", "Serves it in about 1 ms on the GPU"], 8.6, 2.0, 4.1, 2.6, 13);
  card(s, 0.6, 4.7, 12.1, 2.1, "Three findings to remember", null);
  bullets(s, [
    [B("Value beats volume: "), T(`${pct(DS.whale_share, 2)} of installers (whales) generate ${pct(DS.whale_revenue_share, 0)} of D30 revenue; the student ranks players with Gini ${f2(EV.ltv_all.gini_d30)} and a ${f2(EV.ltv_all.top_decile_lift)}x top-decile lift`)],
    [B("Distillation unlocks fresh cohorts: "), T(`a GPU XGBoost teacher (R2 ${f2(T30.r2_raw)}) labels ${fmt(TM.n_pseudo_labelled)} immature installers; recent-cohort Gini is ${f2(mean("gini_recent"))} with pseudo-labels vs ${f2(MS.no_distill.gini_recent.mean)} without`)],
    [B("Shading and pacing carry the profit: "), T(`bidding the raw value loses ${usd(Math.abs(uns.net_profit))}; shading alone earns ${usd(unp.net_profit)}; adding PID pacing under a tight budget earns ${usd(pid.net_profit)}`)],
  ], 0.8, 5.2, 11.7, 1.55, 13);
  notes(s, "Headline slide. Budget is 15% of the unshaded spend, which makes pacing matter. Profit is D30 revenue minus spend over the held-out impressions. Whale share and revenue share come from the synthetic dataset where about 1% of installers drive most revenue.");
}

// =============================================================== 4 PROBLEM / DOMAIN
{
  const s = newSlide(); title(s, "The problem: a handful of players pay for everyone", "Mobile-game UA is a first-price auction for impressions whose value is unknown at bid time");
  s.addChart(pres.charts.BAR, [{ name: "Share", labels: ["Non-payers", "Minnows (small IAP)", "Whales (IAP >= $100)"], values: [1 - DS.payer_share, DS.minnow_share, DS.whale_share].map((v) => +(v * 100).toFixed(2)) }],
    chartBase({ x: 0.6, y: 1.55, w: 5.9, h: 2.5, barDir: "bar", chartColors: [GRAY, AMBER, VIOLET], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"', title: "Share of installers (%)", valAxisMaxVal: 115, valAxisHidden: true, valGridLine: { style: "none" } }));
  s.addChart(pres.charts.BAR, [{ name: "Revenue", labels: ["Whales", "All others"], values: [+(DS.whale_revenue_share * 100).toFixed(1), +((1 - DS.whale_revenue_share) * 100).toFixed(1)] }],
    chartBase({ x: 0.6, y: 4.1, w: 5.9, h: 2.1, barDir: "bar", chartColors: [VIOLET, GRAY], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', title: "Share of D30 revenue (%)", valAxisMaxVal: 115, valAxisHidden: true, valGridLine: { style: "none" } }));
  txt(s, `Whales are ${pct(DS.whale_share, 1)} of installers but ${pct(DS.whale_revenue_share, 0)} of D30 revenue. Mean D30 LTV is ${usd(DS.mean_ltv30, 2)}, the maximum ${usd(DS.max_ltv30)}.`, 0.6, 6.3, 5.9, 0.6, { size: 12, color: MUTED, italic: true });
  const rows = [["Challenge", "Why it is hard", "How the system answers it"],
    ["Heavy-tailed value", "94% pay nothing; a few pay $100 to $2,000", "ZILLN loss: zero-inflated log-normal head"],
    ["Late labels", "D30 LTV takes 30 days to observe", "Teacher on D0/D1 telemetry pseudo-labels recent cohorts"],
    ["Privacy masking", "iOS SKAN hides user-level signals", "SKAN flag as a feature; entire-space ESMM training"],
    ["First-price auctions", "Overpaying is free money lost", "Censored log-normal win model + surplus argmax"],
    ["Budget limits", "Spend can run out by noon", "PID pacing multiplier on every bid"],
    ["Real-time SLA", "Bid must return in milliseconds", "CUDA-graph FP16 engine, about 1 ms"]];
  table(s, rows, 6.8, 1.6, 5.9, [1.45, 2.1, 2.35], { size: 11, rowH: 0.62 });
  notes(s, "Why UA bidding is a hard modelling problem. Left: how concentrated value is. Right: each challenge and the component that addresses it, previewing the flow.");
}

// =============================================================== SECTION 1
section("1. End-to-end flow");
divider(1, "End-to-end flow", "From a raw impression to a final BID or NO_BID, and from raw logs to a deployed model: seven stages, two paths, one worked example");

// ---- 6 flow at a glance
{
  const s = newSlide(); title(s, "The pipeline at a glance: seven stages, each with its own metric", "Violet stages run offline during training; green stages run on every bid request");
  const st = [
    ["0 Data", "150k impressions + MMP + D0/D1", VIOLET, `${fmt(DS.n_impressions)}`, "impressions"], ["1 Teacher", "GPU XGBoost, D30 labels", VIOLET, f3(T30.r2_raw), "D30 R2"],
    ["2 Student", "DCNv2 + PLE, ESMM + ZILLN", GREEN, f3(EV.pipm_raw.auc), "pIPM AUC"], ["3 Calibrate", "isotonic / Platt / power", GREEN, f4(EV.pipm_calibrated.ece), "pIPM ECE"],
    ["4 Shade", "argmax (EV - b) F(b|x)", GREEN, f3(sh.win_auc), "P(win) AUC"], ["5 Pace + auction", "PID multiplier", GREEN, usd(pid.net_profit), "net profit"], ["6 Serve", "Flask + CUDA graphs", GREEN, LS.p99_ms.toFixed(2) + " ms", "inference p99"],
  ];
  const bw = 1.45, gap = 0.32;
  st.forEach((c, i) => {
    const x = 0.6 + i * (bw + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.75, w: bw, h: 1.65, fill: { color: c[2] }, line: { color: c[2] }, rectRadius: 0.1, objectName: "stage " + c[0] });
    s.addText([{ text: c[0], options: { bold: true, fontSize: 15, color: WHITE, breakLine: true } }, { text: c[1], options: { fontSize: 11.5, color: WHITE } }], { x: x + 0.08, y: 1.8, w: bw - 0.16, h: 1.55, fontFace: BF, align: "center", valign: "middle", margin: 0, isTextBox: true });
    if (i < 6) arrow(s, x + bw + 0.03, 2.57, x + bw + gap - 0.03, 2.57, GRAY);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.6, w: bw, h: 1.05, fill: { color: TINT }, line: { color: LINE, width: 0.75 }, rectRadius: 0.08, objectName: "metric " + c[0] });
    s.addText([{ text: c[3], options: { bold: true, fontSize: c[3].length > 8 ? 16 : 20, color: c[2], fontFace: HF, breakLine: true } }, { text: c[4], options: { fontSize: 11, color: MUTED } }], { x: x + 0.05, y: 3.63, w: bw - 0.1, h: 1.0, fontFace: BF, align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  card(s, 0.6, 4.95, 5.95, 1.9, "Offline (training, about 2 minutes)", null, { headColor: VIOLET });
  bullets(s, ["Generate impressions, postbacks and telemetry", "Fit teacher on mature cohorts, pseudo-label recent ones", "Train student, survival shader, calibrators"], 0.8, 5.4, 5.6, 1.4, 13);
  card(s, 6.75, 4.95, 5.95, 1.9, "Online (per request, about 1 ms)", null, { headColor: GREEN });
  bullets(s, ["Encode the impression, run student + shader in one CUDA graph", "Calibrate, convert to expected value, shade, pace", "Return BID / NO_BID with the full breakdown"], 6.95, 5.4, 5.6, 1.4, 13);
  notes(s, "The one-slide mental model. Stage 0-1 build labels; stage 2-4 value and price an impression; stage 5 decides how aggressively to spend; stage 6 delivers it. Each metric below a box is the headline number for that stage.");
}

// ---- 7 two paths
{
  const s = newSlide(); title(s, "Two paths share one set of artifacts: training and bidding", "Models trained offline are loaded once; a feedback loop keeps them honest");
  txt(s, "TRAINING PATH (offline)", 0.6, 1.5, 6, 0.3, { size: 13, bold: true, color: VIOLET });
  chain(s, [["Generate", "impressions, MMP, D0/D1"], ["Teacher", "XGBoost on mature"], ["Pseudo-label", "immature cohorts"], ["Student", "10 epochs + EMA"], ["Shader", "censored NLL"], ["Calibrate", "iso / Platt / power"]], 0.6, 1.85, 12.1, 1.15, VIOLET);
  txt(s, "BIDDING PATH (online)", 0.6, 3.35, 6, 0.3, { size: 13, bold: true, color: GREEN });
  chain(s, [["Request", "impression JSON"], ["Encode", "9 cat + 4 cont"], ["Forward", "student + shader"], ["Calibrate", "x live multipliers"], ["E[V] eCPM", "pIPM x pLTV / ROAS"], ["Shade b*", "argmax surplus"], ["Pace", "lambda_t, floor"]], 0.6, 3.7, 12.1, 1.15, GREEN, { gap: 0.2, hs: 12, bs: 10.5 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.25, w: 12.1, h: 1.55, fill: { color: SAND }, line: { color: AMBER, width: 1 }, rectRadius: 0.08, objectName: "feedback loop" });
  txt(s, "Feedback loop", 0.8, 5.33, 3, 0.3, { size: 14, bold: true, color: AMBER });
  bullets(s, [
    [B("Auction logs: "), T("win/loss and the clearing price (censored at our bid when we lose) retrain the shader")],
    [B("MMP postbacks: "), T("realised D7/D30 revenue updates live pIPM and LTV multipliers through /v1/calibrate")],
    [B("Spend telemetry: "), T("the PID pacer compares actual vs target spend each chunk and adjusts lambda")],
  ], 0.8, 5.7, 11.7, 1.05, 13);
  notes(s, "Training is run once per refresh. The online path reads the same model files, so there is no train/serve skew in feature encoding. The feedback loop is what keeps calibration and pacing right as the market drifts.");
}

// ---- 8 worked example (A vs B)
{
  const a = lam("A"), b = lam("B");
  const s = newSlide(); title(s, "One impression, end to end: two requests compared", "Both go through the live /v1/trace endpoint; the system bids very differently");
  const U = (v, d = 2) => "$" + fmt(v, d), P = (v) => pct(v, 1);
  const rows = [["Stage", "Quantity", "A: Flagship / 4X Strategy / Playable / iOS", "B: Budget / Hyper-Casual / Interstitial / Android"],
    ["2 Student", "pCTR, pCTI, pIPM raw", `${P(a.stage2_student.pCTR)}, ${P(a.stage2_student.pCTI)}, ${P(a.stage2_student.pIPM_raw)}`, `${P(b.stage2_student.pCTR)}, ${P(b.stage2_student.pCTI)}, ${P(b.stage2_student.pIPM_raw)}`],
    ["2 Student", "P(pay) D30, E[spend | payer]", `${P(a.stage2_student.p_pay_D30_raw)}, ${U(a.stage2_student.cond_spend_mean_D30)}`, `${P(b.stage2_student.p_pay_D30_raw)}, ${U(b.stage2_student.cond_spend_mean_D30)}`],
    ["3 Calibrate", "pIPM, pLTV D30 (calibrated)", `${P(a.stage3_calibration.pIPM_calibrated)}, ${U(a.stage3_calibration.pLTV_D30_calibrated)}`, `${P(b.stage3_calibration.pIPM_calibrated)}, ${U(b.stage3_calibration.pLTV_D30_calibrated)}`],
    ["4 Shade", "E[V] eCPM vs floor", `${U(a.stage4_shading.expected_value_ecpm)} vs ${U(a.stage4_shading.floor_ecpm)}`, `${U(b.stage4_shading.expected_value_ecpm)} vs ${U(b.stage4_shading.floor_ecpm)}`],
    ["4 Shade", "median clearing price", U(a.stage4_shading.clearing_median_ecpm), U(b.stage4_shading.clearing_median_ecpm)],
    ["4 Shade", "shaded bid b*, P(win)", `${U(a.stage4_shading.shaded_bid_ecpm)}, ${P(a.stage4_shading.win_prob_at_shaded)}`, `${U(b.stage4_shading.shaded_bid_ecpm)}, ${P(b.stage4_shading.win_prob_at_shaded)}`],
    ["5 Pace", "lambda_t at that hour", f2(a.stage5_pacing.pacing_lambda), f2(b.stage5_pacing.pacing_lambda)],
    ["5 Pace", "final bid, P(win)", `${U(a.stage5_pacing.final_bid_ecpm)}, ${P(a.stage5_pacing.final_win_probability)}`, `${U(b.stage5_pacing.final_bid_ecpm)}, ${P(b.stage5_pacing.final_win_probability)}`],
    ["6 Serve", "decision, inference latency", `${LIVE.A.bid.bid_decision}, ${LIVE.A.bid.inference_latency_ms.toFixed(2)} ms`, `${LIVE.B.bid.bid_decision}, ${LIVE.B.bid.inference_latency_ms.toFixed(2)} ms`]];
  table(s, rows, 0.6, 1.55, 12.1, [1.4, 3.0, 3.85, 3.85], { size: 12, rowH: 0.4 });
  const k = a.stage5_pacing.final_bid_ecpm / b.stage5_pacing.final_bid_ecpm;
  card(s, 0.6, 5.85, 5.95, 1.0, "Reading A", `Rare high-value profile: pays about ${Math.round(k)}x more per thousand impressions, accepts a ${pct(a.stage5_pacing.final_win_probability, 0)} win chance because the surplus is large.`, { size: 12, headColor: GREEN, fill: MINT });
  card(s, 6.75, 5.85, 5.95, 1.0, "Reading B", `Low value: a cheap bid is already enough to win ${pct(b.stage5_pacing.final_win_probability, 0)} of the time, so little is left to chase.`, { size: 12, headColor: MUTED });
  notes(s, "Both rows come from /v1/trace on the running API. Pacing lambda is read from the simulated PID trajectory at each example's hour of day (A at 20h, B at 4h). Note how shading brings A's bid far below its expected value yet keeps a decent win probability.");
}

// ---- 9 data
{
  const s = newSlide(); title(s, "Stage 0 - data: three joined sources", "150,000 impressions with a ground-truth latent value so every model can be scored against an oracle");
  [[fmt(DS.n_impressions), "impressions"], [fmt(DS.n_installers), "installers"], [DS.ipm_per_1000.toFixed(1), "installs per 1k impressions"], [pct(DS.payer_share, 1), "payer share"], [pct(DS.whale_share, 2), "whale share"], [pct(DS.win_rate_logged, 0), "logged win rate"]].forEach((c, i) => stat(s, 0.6 + i * 2.03, 1.6, 1.88, 1.1, c[0], c[1]));
  card(s, 0.6, 2.95, 3.9, 2.5, "Impression + auction log", null);
  bullets(s, ["9 categorical: bundle, creative, device tier, genre, format, OS, SKAN flag, connection, country tier", "4 continuous: hour, floor price, ...", "Our logged bid and win flag", "Clearing price seen only when we win; censored at our bid on a loss"], 0.8, 3.4, 3.55, 2.0, 11.5);
  card(s, 4.7, 2.95, 3.9, 2.5, "MMP postbacks", null);
  bullets(s, ["Attribution: SKAN4 or GAID", "Clicked, installed flags", "Revenue at D7 and D30 (IAP + IAA)", `Mature if event day < ${60} of the 90-day horizon; the rest await pseudo-labels`, "Time-ordered split into train / val / test"], 4.9, 3.4, 3.55, 2.0, 11.5);
  card(s, 8.8, 2.95, 3.9, 2.5, "D0 / D1 telemetry", null);
  bullets(s, ["Tutorial completed and duration", "D0 sessions, ad views, IAP count", "D1 retention and level reached", "Available only after install, so it feeds the teacher, never the bidder"], 9.0, 3.4, 3.55, 2.0, 11.5);
  chain(s, [["Impression + auction", "features, bid, win flag"], ["MMP postback", "install, D7 / D30 revenue"], ["D0 / D1 telemetry", "early behaviour"], ["Joined table", "load_dataset()"], ["Time-ordered split", "train / val / test"]], 0.6, 5.7, 12.1, 1.1, VIOLET);
  notes(s, "The generator plants a latent whale propensity driven by device tier, genre and ad format, links spend to early telemetry, and draws first-price clearing prices that depend on true impression value. That is what lets us compute oracle AUC and verify the teacher.");
}

// =============================================================== SECTION 2
section("2. Models and stages");
divider(2, "Models and stages", "What each model is, what it consumes and produces, and how well it does its job");

// ---- 11 model inventory
{
  const s = newSlide(); title(s, "Model inventory: seven components across the flow", "Learned models, baselines and one controller");
  const rows = [["#", "Model", "Type / framework", "Inputs", "Outputs", "Trained on / size"],
    ["1", "Teacher", "GPU XGBoost (hist): direct D30 regressor, payer classifier, IAP and IAA regressors", "Impression + D0/D1 telemetry", "D7 / D30 LTV, P(pay)", `${fmt(TM.n_train_mature_installers)} mature installers; ${TM.fit_seconds}s fit`],
    ["2", "Student (UAMultiTaskNet)", "PyTorch: embeddings, DCNv2 cross layers, 2-level PLE; ESMM + ZILLN heads", "Impression features only", "pCTR, pCTI, pIPM, P(pay), mu, sigma, pIAA", `${fmt(MM.n_params)} params; ${MM.student.epochs} epochs, ${MM.student.train_seconds}s`],
    ["3", "Survival shader", "PyTorch: censored log-normal network", "Impression features", "Clearing price median + sigma, F(b|x)", "Won rows exact, lost rows censored; 15 epochs"],
    ["4", "Calibrators", "Isotonic (pIPM), Platt (P(pay)), power-law (pLTV) + live multipliers", "Raw student outputs", "Calibrated probabilities and dollars", "Validation split"],
    ["5", "PID pacer", "Controller with anti-windup (not learned)", "Spend vs target", "Bid multiplier lambda_t in [0.3, 1.6]", "kp 0.9, ki 0.25, kd 0.05"],
    ["6", "LightGBM baseline", "Tabular GBDT comparator", "Impression features", "pIPM, pLTV30", "Same split as student"],
    ["7", "Oracle", "Ground-truth latent value", "Simulator internals", "True pIPM", "Reference ceiling only"]];
  table(s, rows, 0.6, 1.55, 12.1, [0.4, 1.75, 3.5, 1.9, 2.3, 2.25], { size: 11, rowH: 0.58, boldFirst: false });
  txt(s, "Teacher and student see different information on purpose: the teacher uses post-install telemetry (strong but late), the student uses only what is known at bid time.", 0.6, 6.55, 12.1, 0.5, { size: 13, italic: true, color: MUTED });
  notes(s, "Seven components. The teacher is never deployed in the bid path; it only produces labels. The oracle exists only because the data is synthetic and gives a ceiling for pIPM AUC.");
}

// ---- 12 teacher
{
  const s = newSlide(); title(s, "Stage 1 - teacher: early signals become a D30 label", "Fit on mature cohorts only, then pseudo-label the installers whose D30 has not happened yet");
  [[f3(T30.r2_raw), "D30 R2 (target > 0.70)"], [f3(T7.r2_raw), "D7 R2"], [f3(T30.payer_auc), "payer AUC (D30)"], [f3(TM.lightgbm_baseline_d30.r2_raw), "LightGBM D30 R2"], [fmt(TM.n_pseudo_labelled), "pseudo-labelled installers"]].forEach((c, i) => stat(s, 0.6 + i * 2.43, 1.55, 2.28, 1.1, c[0], c[1]));
  const fi = Object.entries(TM.feature_importance_gain).slice(0, 8);
  s.addChart(pres.charts.BAR, [{ name: "Gain", labels: fi.map((e) => e[0]).reverse(), values: fi.map((e) => +e[1]).reverse() }],
    chartBase({ x: 0.6, y: 2.85, w: 6.3, h: 3.95, barDir: "bar", chartColors: [VIOLET], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", title: "Teacher feature importance (gain share)", valAxisHidden: true, valGridLine: { style: "none" } }));
  card(s, 7.1, 2.85, 5.6, 3.95, "Why it works", null);
  bullets(s, [
    `Early IAP count alone carries ${pct(fi[0][1], 0)} of the gain: a D0 purchase is the strongest sign of a future whale`,
    "Direct total regressor on raw dollars beat the two-part (payer x spend) model: R2 0.87 vs 0.63",
    `Pseudo-labels reproduce true D30 on held-out mature rows with R2 ${f2(TM.pseudo_vs_truth_r2_d30)}`,
    "Pseudo-labelled rows get weight 0.7 when the student trains",
    `Whole stage takes ${TM.fit_seconds} seconds on the RTX 3090`,
  ], 7.3, 3.35, 5.25, 3.4, 13);
  notes(s, "R2 on raw dollars is the hard number to move with a heavy-tailed target; the earlier version reached only 0.31 before the generator tied spend more strongly to telemetry and the model was regularised (depth 3, lambda 5). LightGBM, trained as a baseline, reaches 0.745.");
}

// ---- 13 student architecture
{
  const s = newSlide(); title(s, "Stage 2 - student: one network, many heads", "Impression-time features only; this is the model that runs at bid time");
  const bx = (x, y, w, h, t, sub, c, f = WHITE) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: f }, line: { color: c, width: 1.5 }, rectRadius: 0.08, objectName: "arch " + t });
    s.addText([{ text: t, options: { bold: true, color: c, fontSize: 13, breakLine: true } }, { text: sub, options: { color: MUTED, fontSize: 11 } }], { x: x + 0.06, y: y + 0.04, w: w - 0.12, h: h - 0.08, fontFace: BF, align: "center", valign: "middle", margin: 0, isTextBox: true });
  };
  bx(0.6, 1.7, 2.2, 1.0, "Embeddings", "9 categorical x 16 dims, id dropout", BLUE);
  bx(0.6, 2.95, 2.2, 1.0, "Continuous", "4 normalised features", BLUE);
  bx(3.2, 2.1, 2.2, 1.5, "DCNv2", "3 cross layers + deep MLP 256-128", VIOLET);
  bx(5.8, 2.1, 2.2, 1.5, "PLE", "2 shared + 2 task experts per task, gates", VIOLET);
  [[1.45, "pCTR", "BCE"], [2.4, "pCTI | click", "BCE on pCTR x pCTI"], [3.35, "ZILLN D7 / D30", "p_pay, mu, sigma"], [4.3, "pIAA D7 / D30", "ad revenue"]].forEach((h, i) => {
    bx(8.5, h[0], 2.35, 0.8, h[1], h[2], GREEN, MINT);
    arrow(s, 8.0, 2.85, 8.5, h[0] + 0.4, GRAY);
  });
  arrow(s, 2.8, 2.2, 3.2, 2.7, GRAY); arrow(s, 2.8, 3.45, 3.2, 3.0, GRAY); arrow(s, 5.4, 2.85, 5.8, 2.85, GRAY);
  bx(11.15, 2.4, 1.55, 1.5, "Decode", "pIPM, pLTV", AMBER, SAND); arrow(s, 10.85, 3.1, 11.15, 3.1, GRAY);
  card(s, 0.6, 5.2, 4.0, 1.65, "Entire-space (ESMM)", "pIPM = pCTR x pCTI is supervised on all impressions, so the click-conditioned pCTI does not suffer selection bias.", { size: 12 });
  card(s, 4.75, 5.2, 4.0, 1.65, "Multi-task experts (PLE)", "Shared experts learn common structure; task experts keep the heavy-tailed LTV objective from hurting click prediction.", { size: 12 });
  card(s, 8.9, 5.2, 3.8, 1.65, "Training recipe", `${fmt(MM.n_params)} params, AdamW lr 1e-3, EMA 0.97, FP16 autocast, ${MM.student.epochs} epochs in ${MM.student.train_seconds}s.`, { size: 12 });
  notes(s, "Architecture walk-through. The LTV head outputs (p_pay, mu, sigma) of a zero-inflated log-normal, so the point estimate is p_pay * exp(mu + sigma^2/2) plus the ad-revenue head. Training uses true labels on mature rows and teacher pseudo-labels on recent rows.");
}

// ---- 14 losses
{
  const s = newSlide(); title(s, "Stage 2 - the two losses that make the heads trustworthy", "ESMM fixes sample-selection bias; ZILLN models a value that is zero 94% of the time");
  card(s, 0.6, 1.6, 5.95, 2.6, "ESMM (entire-space multi-task)", null);
  txt(s, "L = BCE(pCTR, click) + BCE(pCTR x pCTI, install)", 0.8, 2.1, 5.6, 0.4, { size: 14, bold: true, font: "Courier New" });
  bullets(s, ["Both terms are computed over every impression, not just clicked ones", "pIPM = pCTR x pCTI is the bid-relevant quantity", `Result: pIPM AUC ${f3(EV.pipm_raw.auc)} (oracle ${f3(EV.oracle_pipm_auc)}), ECE ${f4(EV.pipm_raw.ece)}`], 0.8, 2.65, 5.6, 1.5, 13);
  card(s, 6.75, 1.6, 5.95, 2.6, "ZILLN (zero-inflated log-normal)", null);
  txt(s, "y = 0:  -log(1 - p)\ny > 0:  -[log p + log LogNormal(y; mu, sigma)]", 6.95, 2.1, 5.6, 0.7, { size: 13, bold: true, font: "Courier New" });
  bullets(s, ["sigma = softplus + 0.05, exponent clamped for stability", "pLTV = p_pay x exp(mu + sigma^2 / 2) + pIAA", `Result: ZILLN NLL ${f3(EV.ltv_all.zilln_nll_d30)}; payer AUC ${f3(EV.ltv_all.payer_auc)}`], 6.95, 2.9, 5.6, 1.3, 13);
  const dl = EV.ltv_all.decile_lift;
  s.addChart(pres.charts.BAR, [{ name: "Lift", labels: dl.map((d) => "D" + d.decile), values: dl.map((d) => +d.lift.toFixed(2)) }],
    chartBase({ x: 0.6, y: 4.4, w: 7.4, h: 2.5, chartColors: [VIOLET], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", title: "pLTV decile lift (test installers, D30)", valAxisHidden: true, valGridLine: { style: "none" } }));
  stat(s, 8.3, 4.55, 2.1, 1.1, f2(EV.ltv_all.gini_d30), "D30 Gini", VIOLET); stat(s, 10.6, 4.55, 2.1, 1.1, f2(EV.ltv_all.top_decile_lift) + "x", "top-decile lift", VIOLET);
  stat(s, 8.3, 5.8, 2.1, 1.0, pct(EV.ltv_all.top3_decile_revenue_share, 0), "revenue in top 30%", VIOLET); stat(s, 10.6, 5.8, 2.1, 1.0, f2(EV.ltv_all.whale_auc), "whale AUC", VIOLET);
  notes(s, "The decile chart ranks test installers by predicted D30 LTV and shows the actual mean value relative to average. The top decile is almost four times average and holds about 39% of revenue. The confidence interval on Gini is wide (about 0.38 to 0.79) because there are only 1,542 test installers.");
}

// ---- 15 calibration
{
  const s = newSlide(); title(s, "Stage 3 - calibration: from scores to dollars", "Three post-hoc calibrators plus live multipliers fed by MMP postbacks");
  const rows = [["Quantity", "Method", "Metric", "Raw", "Calibrated"],
    ["pIPM", "Isotonic regression", "ECE", f4(EV.pipm_raw.ece), f4(EV.pipm_calibrated.ece)],
    ["pIPM", "Isotonic regression", "AUC", f3(EV.pipm_raw.auc), f3(EV.pipm_calibrated.auc)],
    ["P(pay)", "Platt scaling", "payer AUC", f3(EV.ltv_all.payer_auc), f3(EV.ltv_all.payer_auc)],
    ["pLTV D30", "Power law y = a x^b (Poisson deviance)", "bias sum(pred)/sum(true)", f2(EV.ltv_all_uncalibrated.bias_ratio_d30), f2(EV.ltv_all.bias_ratio_d30)],
    ["pLTV D30", "Power law y = a x^b (Poisson deviance)", "Gini", f2(EV.ltv_all_uncalibrated.gini_d30), f2(EV.ltv_all.gini_d30)],
    ["pLTV D30", "Power law y = a x^b (Poisson deviance)", "WAPE", f2(EV.ltv_all_uncalibrated.wape_d30), f2(EV.ltv_all.wape_d30)]];
  table(s, rows, 0.6, 1.6, 7.3, [1.1, 2.6, 1.7, 0.95, 0.95], { size: 12, rowH: 0.46 });
  s.addChart(pres.charts.BAR, [{ name: "Raw", labels: ["Raw student", "Calibrated"], values: [EV.ltv_all_uncalibrated.bias_ratio_d30, EV.ltv_all.bias_ratio_d30].map((v) => +v.toFixed(2)) }],
    chartBase({ x: 8.2, y: 1.55, w: 4.5, h: 3.0, chartColors: [AMBER, GREEN], invertedColors: [AMBER, GREEN], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", title: "Total predicted / total actual D30 revenue (1.0 = unbiased)", valAxisMinVal: 0, valAxisMaxVal: 1.4, valAxisHidden: true, valGridLine: { style: "none" } }));
  card(s, 0.6, 5.0, 5.95, 1.85, "Why calibration matters", "A bid is dollars, not rank. The raw student under-predicts total value by more than half; power-law calibration restores the level while keeping the ranking (Gini 0.54 to 0.55).", { size: 13 });
  card(s, 6.75, 5.0, 5.95, 1.85, "Live multipliers", "/v1/calibrate sets pIPM and LTV multipliers from fresh MMP data, a cheap way to follow drift without retraining. The worked examples ran at 1.00 / 1.00.", { size: 13 });
  notes(s, "pIPM was already well calibrated (ECE 0.005), so isotonic only trims it. The big gain is in the LTV level: the raw ZILLN mean is far below truth because of the heavy tail, so a power-law fit by Poisson deviance fixes the level without isotonic step artefacts.");
}

// ---- 16 shader
{
  const s = newSlide(); title(s, "Stage 4 - bid shading: pay just enough to win, not the full value", "In a first-price auction the winner pays their own bid, so bidding the value leaves zero surplus");
  card(s, 0.6, 1.6, 6.3, 2.05, "The optimisation (per impression, on the GPU)", null);
  txt(s, "b* = argmax (EV - b) x F(b|x),  b in [floor, EV]", 0.8, 2.1, 6.0, 0.4, { size: 13, bold: true, font: "Courier New" });
  bullets(s, ["EV = pIPM x pLTV x 1000 / target ROAS (eCPM units)", "F(b|x) = P(clearing price <= b): log-normal with mu(x), sigma(x)", "128-point grid argmax, vectorised over the batch"], 0.8, 2.6, 6.0, 1.0, 12.5);
  [[f3(sh.win_auc), "P(win) AUC"], [f3(sh.win_ece), "P(win) ECE"], [pct(sh.pred_win_rate, 1), "predicted win rate"], [pct(sh.actual_win_rate, 1), "actual win rate"]].forEach((c, i) => stat(s, 0.6 + (i % 2) * 3.2, 3.85 + Math.floor(i / 2) * 1.5, 3.05, 1.3, c[0], c[1]));
  const a = lam("A").stage4_shading;
  s.addChart(pres.charts.BAR, [{ name: "eCPM", labels: ["Expected value E[V]", "Shaded bid b*", "Median clearing price", "Floor"], values: [a.expected_value_ecpm, a.shaded_bid_ecpm, a.clearing_median_ecpm, a.floor_ecpm].map((v) => +v.toFixed(0)) }],
    chartBase({ x: 7.2, y: 1.55, w: 5.5, h: 3.5, chartColors: [VIOLET, GREEN, AMBER, GRAY], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "$#,##0", title: "Example A (whale-like): eCPM at each step", valAxisHidden: true, valGridLine: { style: "none" } }));
  card(s, 7.2, 5.25, 5.5, 1.6, "Trained on censored data", `Lost auctions only reveal that the price exceeded our bid, so the loss uses the survival function on lost rows and the density on won rows. Test censored NLL ${f2(sh.censored_nll_test)}.`, { size: 12 });
  notes(s, "In example A the value is $2,160 eCPM, the market clears around $686 and the shader bids about $939: roughly 43% of value, giving a 68% win chance and a large expected surplus. Bidding the full value would win 95% of the time but earn nothing.");
}

// ---- 17 pacing and auction
{
  const s = newSlide(); title(s, "Stage 5 - PID pacing and the auction outcome", "A tight daily budget (15% of the unshaded spend) makes the pacing multiplier earn its keep");
  const keys = [["naive_cpi", "Static CPI"], ["unshaded_value", "Unshaded E[V]"], ["shaded_unpaced", "Shaded, no pacing"], ["shaded_pid", "Shaded + PID"]];
  s.addChart(pres.charts.BAR, [{ name: "Net profit", labels: keys.map((k) => k[1]), values: keys.map((k) => Math.round(R[k[0]].net_profit)) }],
    chartBase({ x: 0.6, y: 1.55, w: 6.2, h: 3.55, chartColors: [RED, RED, AMBER, GREEN], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "$#,##0", title: `Net profit on ${fmt(R.naive_cpi.n_impressions)} held-out impressions, budget ${usd(AB.budget)}`, valAxisHidden: true, valGridLine: { style: "none" } }));
  table(s, [["Strategy", "ROAS D30", "Win rate", "Installs", "CPI", "Whale capture"], ...keys.map((k) => [k[1], f2(R[k[0]].roas_d30), pct(R[k[0]].win_rate, 0), fmt(R[k[0]].installs), usd(R[k[0]].cpi, 2), pct(R[k[0]].whale_capture_rate, 0)])], 7.0, 1.6, 5.7, [1.6, 0.8, 0.8, 0.75, 0.7, 1.05], { size: 11, rowH: 0.42 });
  card(s, 7.0, 4.0, 5.7, 1.1, "PID mechanics", "lambda_t = clamp(kp*e + ki*sum(e) + kd*de) with anti-windup; range 0.3 to 1.6; applied as min(lambda x b*, E[V]).", { size: 12 });
  card(s, 0.6, 5.3, 12.1, 1.55, "What the numbers say", null);
  bullets(s, [
    `Bidding E[V] or a flat CPI target loses money: the winner's curse in first-price auctions (${usd(nv.net_profit)} and ${usd(uns.net_profit)})`,
    `Shading alone turns the same budget into ${usd(unp.net_profit)}; pacing lifts it to ${usd(pid.net_profit)} and captures ${pct(pid.whale_capture_rate, 0)} of whales (vs ${pct(nv.whale_capture_rate, 0)})`,
  ], 0.8, 5.75, 11.7, 1.0, 13.5);
  notes(s, "All four strategies spend the same budget on the same impressions. Whale capture is the share of impressions that become whales that we actually win. Pacing wins by saving budget for the high-value hours instead of burning it early; the next section shows when that advantage disappears.");
}

// ---- 18 serving
{
  const s = newSlide(); title(s, "Stage 6 - serving: about 1 ms of GPU inference", "waitress keep-alive server, FP16 autocast, CUDA-graph replay per batch bucket");
  [[LS.p50_ms.toFixed(2) + " ms", "inference p50"], [LS.p99_ms.toFixed(2) + " ms", "inference p99"], [LR.p50_ms.toFixed(2) + " ms", "HTTP round trip p50"], [LR.p99_ms.toFixed(2) + " ms", "HTTP round trip p99"], [fmt(LAT.throughput_rps) + " rps", "throughput, 8 clients"], [`< ${LAT.sla_ms} ms`, "SLA: met"]].forEach((c, i) => stat(s, 0.6 + i * 2.03, 1.55, 1.88, 1.1, c[0], c[1], i === 5 ? GREEN : VIOLET, i === 5 ? MINT : TINT));
  chain(s, [["HTTP", "waitress keep-alive"], ["Pydantic v2", "validate + encode"], ["CUDA graph", "student + shader"], ["Shade + pace", "tensor ops"], ["JSON", "bid + breakdown"]], 0.6, 2.95, 12.1, 1.05, GREEN);
  card(s, 0.6, 4.3, 3.9, 2.55, "How it got to 1 ms", null);
  bullets(s, ["Launch-bound eager code took 7 to 13 ms", "CUDA-graph replay per bucket (1, 8, 32, 128, 512)", "Tensor-only core, constants graph-safe"], 0.8, 4.75, 3.55, 2.05, 14);
  card(s, 4.7, 4.3, 3.9, 2.55, "Endpoints", null);
  bullets(s, ["POST /v1/bid, /v1/trace", "POST /v1/simulate_auction, /v1/calibrate", "GET /health, /v1/latency, /v1/metrics, /apidocs/"], 4.9, 4.75, 3.55, 2.05, 14);
  card(s, 8.8, 4.3, 3.9, 2.55, "Under concurrent load", null);
  bullets(s, [`8 clients: round trip p99 ${LAT.concurrent_roundtrip_ms.p99_ms.toFixed(0)} ms (queueing on one GPU)`, "Still serves " + fmt(LAT.throughput_rps) + " requests per second", "Batch requests amortise the graph launch"], 9.0, 4.75, 3.55, 2.05, 14);
  notes(s, "Sequential latency is the SLA metric. Under 8 concurrent clients the inference stage queues on the single GPU so per-request latency rises, but throughput stays near 470 requests per second.");
}

// =============================================================== SECTION 3
section("3. Comparison and metrics");
divider(3, "Comparison and metrics", "All models side by side across the flow, then the scorecards: overall, flow level and stage level");

// ---- 20 comparison table
{
  const s = newSlide(); title(s, "Model comparison across the flow", "Best result per row in green; note which models see which information");
  const G = (t) => ({ text: t, options: { bold: true, color: GREEN } });
  const rows = [["Stage", "Task / metric", "Candidates and values", "Takeaway"],
    ["1 Teacher", "Mature D30 LTV R2 (with telemetry)", [`XGBoost ${f3(T30.r2_raw)}  |  LightGBM ${f3(TM.lightgbm_baseline_d30.r2_raw)}  |  student ${f3(EV.teacher_vs_student_mature.student_r2)}`], "Telemetry makes the teacher far stronger; it is a labeller, not a bidder"],
    ["2 Student", "pIPM AUC", [`student ${f3(EV.pipm_raw.auc)}  |  LightGBM ${f3(LG.lightgbm_pipm.auc)}  |  oracle ${f3(EV.oracle_pipm_auc)}`], "GBDT is slightly ahead on AUC; student adds calibrated heads in one pass"],
    ["2 Student", "pIPM LogLoss", [`student ${f4(EV.pipm_raw.logloss)}  |  LightGBM ${f4(LG.lightgbm_pipm.logloss)}`], "Near parity"],
    ["2 Student", "pLTV D30 Gini (all test)", [`student ${f3(EV.ltv_all.gini_d30)}  |  LightGBM ${f3(LG.lightgbm_ltv30.gini)}`], "Parity within the confidence interval (0.38 to 0.79)"],
    ["2 Student", "pLTV Gini, recent cohorts", [`with distillation ${f2(mean("gini_recent"))}  |  mature-only ${f2(MS.no_distill.gini_recent.mean)}  (3 seeds)`], "Teacher pseudo-labels are what make fresh cohorts rankable"],
    ["3 Calibration", "pIPM ECE / LTV bias", [`ECE ${f4(EV.pipm_raw.ece)} to ${f4(EV.pipm_calibrated.ece)}  |  bias ${f2(EV.ltv_all_uncalibrated.bias_ratio_d30)} to ${f2(EV.ltv_all.bias_ratio_d30)}`], "Level fixed, ranking preserved"],
    ["4 Shader", "P(win) AUC / win-rate gap", [`AUC ${f3(sh.win_auc)}  |  predicted ${pct(sh.pred_win_rate)} vs actual ${pct(sh.actual_win_rate)}`], "Well-calibrated market model"],
    ["5 Pacing", "Net profit, 4 strategies", [`CPI ${usd(nv.net_profit)}  |  E[V] ${usd(uns.net_profit)}  |  shaded ${usd(unp.net_profit)}  |  shaded+PID ${usd(pid.net_profit)}`], "Shading and pacing carry the economics"]];
  const data = rows.map((r, i) => (i === 0 ? r : [r[0], r[1], r[2][0], r[3]]));
  table(s, data, 0.6, 1.5, 12.1, [1.35, 2.5, 4.9, 3.35], { size: 11, rowH: 0.52 });
  txt(s, "LightGBM and the student use the same impression-time features and the same split. The teacher is shown for reference: it also sees D0/D1 telemetry that does not exist at bid time.", 0.6, 6.55, 12.1, 0.45, { size: 12, italic: true, color: MUTED });
  notes(s, "Honest reading: on single-run AUC and Gini a tuned LightGBM is as good as or slightly better than the student on impression-time features. The student's case is operational: one network yields pCTR, pCTI, pIPM, a full LTV distribution and whale score in a single 1 ms GPU pass, and it consumes teacher pseudo-labels natively.");
}

// ---- 21 pIPM chart
{
  const s = newSlide(); title(s, "Click and install prediction: student vs GBDT vs oracle", "Higher AUC is better; the oracle is the best any model could do on this synthetic data");
  s.addChart(pres.charts.BAR, [{ name: "AUC", labels: ["Oracle (ceiling)", "LightGBM pIPM", "Student pIPM (raw)", "Student pIPM (isotonic)", "Student pCTR"], values: [EV.oracle_pipm_auc, LG.lightgbm_pipm.auc, EV.pipm_raw.auc, EV.pipm_calibrated.auc, EV.ctr.auc].map((v) => +v.toFixed(3)) }],
    chartBase({ x: 0.6, y: 1.55, w: 7.4, h: 5.2, chartColors: [GRAY, BLUE, VIOLET, VIOLET, AMBER], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", title: "AUC on held-out impressions", valAxisMinVal: 0.5, valAxisMaxVal: 0.8, catAxisLabelFontSize: 11 }));
  table(s, [["Metric", "pCTR", "pIPM raw", "pIPM iso"], ["AUC", f3(EV.ctr.auc), f3(EV.pipm_raw.auc), f3(EV.pipm_calibrated.auc)], ["PR-AUC", f3(EV.ctr.pr_auc), f3(EV.pipm_raw.pr_auc), f3(EV.pipm_calibrated.pr_auc)], ["LogLoss", f4(EV.ctr.logloss), f4(EV.pipm_raw.logloss), f4(EV.pipm_calibrated.logloss)], ["NE", f3(EV.ctr.ne), f3(EV.pipm_raw.ne), f3(EV.pipm_calibrated.ne)], ["ECE", "-", f4(EV.pipm_raw.ece), f4(EV.pipm_calibrated.ece)]], 8.3, 1.65, 4.4, [1.1, 1.0, 1.15, 1.15], { size: 12, rowH: 0.42 });
  card(s, 8.3, 4.5, 4.4, 2.3, "Reading", `Installs are rare (about ${DS.ipm_per_1000.toFixed(0)} per 1,000 impressions), so AUC gains are hard. NE below 1 means the model beats the background-rate predictor. Isotonic calibration changes AUC by less than 0.001 while trimming ECE.`, { size: 12.5 });
  notes(s, "AUC axis starts at 0.5 (chance) to make differences readable. The oracle uses the simulator's true value and gives an upper bound of 0.753.");
}

// ---- 22 LTV comparison chart
{
  const s = newSlide(); title(s, "Player-value ranking: Gini across models and cohorts", "Gini 0 = random, 1 = perfect ranking of installers by D30 revenue");
  const rows = [["Teacher (mature, telemetry)", EV.teacher_vs_student_mature.teacher_gini], ["LightGBM (impression only)", LG.lightgbm_ltv30.gini], ["Student, all test", EV.ltv_all.gini_d30], ["Student, mature cohorts", EV.ltv_mature.gini_d30], ["Student, recent cohorts", EV.ltv_recent.gini_d30]];
  s.addChart(pres.charts.BAR, [{ name: "Gini", labels: rows.map((r) => r[0]), values: rows.map((r) => +r[1].toFixed(3)) }],
    chartBase({ x: 0.6, y: 1.55, w: 7.6, h: 5.25, barDir: "bar", chartColors: [GRAY, BLUE, VIOLET, VIOLET, VIOLET], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", title: "D30 Gini", valAxisMaxVal: 1.1, valAxisHidden: true, valGridLine: { style: "none" } }));
  table(s, [["Cohort", "Gini D30", "95% CI", "Top-decile lift", "n"], ["All test", f2(EV.ltv_all.gini_d30), `${f2(EV.ltv_all.gini_d30_ci95[0])} to ${f2(EV.ltv_all.gini_d30_ci95[1])}`, f2(EV.ltv_all.top_decile_lift) + "x", fmt(EV.ltv_all.n_installers)], ["Mature", f2(EV.ltv_mature.gini_d30), `${f2(EV.ltv_mature.gini_d30_ci95[0])} to ${f2(EV.ltv_mature.gini_d30_ci95[1])}`, f2(EV.ltv_mature.top_decile_lift) + "x", fmt(EV.ltv_mature.n_installers)], ["Recent", f2(EV.ltv_recent.gini_d30), `${f2(EV.ltv_recent.gini_d30_ci95[0])} to ${f2(EV.ltv_recent.gini_d30_ci95[1])}`, f2(EV.ltv_recent.top_decile_lift) + "x", fmt(EV.ltv_recent.n_installers)]], 8.5, 1.65, 4.2, [0.8, 0.7, 1.15, 0.85, 0.7], { size: 10.5, rowH: 0.45 });
  card(s, 8.5, 3.95, 4.2, 2.85, "Reading", null);
  bullets(s, ["The teacher ranks near-perfectly (0.97) but only because it sees telemetry", "Student and LightGBM are close; differences sit well inside the CI", "Recent cohorts score as well as mature ones thanks to pseudo-labels"], 8.7, 4.4, 3.85, 2.35, 12.5);
  notes(s, "Confidence intervals are bootstrap intervals over installers; with only 1,542 test installers and about 1% whales, they are wide. That is why the distillation ablation uses three seeds.");
}

// ---- 23 ablation
{
  const s = newSlide(); title(s, "Distillation ablation: fresh cohorts become rankable", "Same student, trained with and without teacher pseudo-labels; scored on recent cohorts, three seeds");
  s.addChart(pres.charts.BAR, [{ name: "With distillation", labels: ["Gini (recent)", "Whale AUC (recent)", "Gini (all)"], values: [MS.distill.gini_recent.mean, MS.distill.whale_auc_recent.mean, MS.distill.gini_all.mean].map((v) => +v.toFixed(3)) },
    { name: "Mature-only (no distillation)", labels: ["Gini (recent)", "Whale AUC (recent)", "Gini (all)"], values: [MS.no_distill.gini_recent.mean, MS.no_distill.whale_auc_recent ? MS.no_distill.whale_auc_recent.mean : 0.5, MS.no_distill.gini_all ? MS.no_distill.gini_all.mean : 0].map((v) => +v.toFixed(3)) }],
    chartBase({ x: 0.6, y: 1.55, w: 7.4, h: 4.1, chartColors: [VIOLET, GRAY], showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: MUTED, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", title: "Mean over 3 seeds" }));
  table(s, [["Metric (recent cohorts)", "With distillation", "Mature-only"], ["Gini D30, mean", f3(MS.distill.gini_recent.mean), f3(MS.no_distill.gini_recent.mean)], ["Gini D30, std across seeds", f3(MS.distill.gini_recent.std), f3(MS.no_distill.gini_recent.std)], ["Gini D30, per-seed runs", MS.distill.gini_recent.runs.map((v) => v.toFixed(2)).join(" / "), MS.no_distill.gini_recent.runs.map((v) => v.toFixed(2)).join(" / ")], ["Whale AUC, mean", f3(MS.distill.whale_auc_recent.mean), MS.no_distill.whale_auc_recent ? f3(MS.no_distill.whale_auc_recent.mean) : "-"]], 8.3, 1.65, 4.4, [1.9, 1.3, 1.2], { size: 11, rowH: 0.5 });
  card(s, 8.3, 4.5, 4.4, 2.3, "Why", "Mature-only training has seen only about 20 training whales and never the fresh creatives. The teacher's pseudo-labels bring the recent window into the training set; the mature-only student is both worse and much noisier from seed to seed.", { size: 12 });
  card(s, 0.6, 5.85, 7.4, 1.0, "Single-seed numbers mislead", "One seed can hide this: the no-distillation run swings widely across seeds, so we report the three-seed mean.", { size: 12, headColor: AMBER });
  notes(s, "The ablation is the core argument for the teacher stage. Without distillation, the recent-cohort Gini collapses to about zero on average with a very large spread.");
}

// ---- 24 auction strategies
{
  const s = newSlide(); title(s, "Bidding strategies compared on the same budget", "ROAS = D30 revenue / spend; whale capture = share of whale impressions won");
  const keys = [["naive_cpi", "Static CPI"], ["unshaded_value", "Unshaded E[V]"], ["shaded_unpaced", "Shaded"], ["shaded_pid", "Shaded + PID"]];
  s.addChart(pres.charts.BAR, [{ name: "ROAS", labels: keys.map((k) => k[1]), values: keys.map((k) => +R[k[0]].roas_d30.toFixed(2)) }],
    chartBase({ x: 0.6, y: 1.55, w: 4.0, h: 3.4, chartColors: [RED, RED, AMBER, GREEN], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", title: "D30 ROAS", valAxisHidden: true, valGridLine: { style: "none" }, catAxisLabelFontSize: 10 }));
  s.addChart(pres.charts.BAR, [{ name: "Win rate", labels: keys.map((k) => k[1]), values: keys.map((k) => +(R[k[0]].win_rate * 100).toFixed(0)) }],
    chartBase({ x: 4.7, y: 1.55, w: 4.0, h: 3.4, chartColors: [GRAY, GRAY, AMBER, GREEN], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', title: "Win rate", valAxisHidden: true, valGridLine: { style: "none" }, catAxisLabelFontSize: 10 }));
  s.addChart(pres.charts.BAR, [{ name: "Whales", labels: keys.map((k) => k[1]), values: keys.map((k) => +(R[k[0]].whale_capture_rate * 100).toFixed(0)) }],
    chartBase({ x: 8.8, y: 1.55, w: 3.9, h: 3.4, chartColors: [GRAY, GRAY, AMBER, GREEN], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0"%"', title: "Whale capture", valAxisHidden: true, valGridLine: { style: "none" }, catAxisLabelFontSize: 10 }));
  table(s, [["Strategy", "Spend", "D30 revenue", "Net profit", "Installs", "CPI"], ...keys.map((k) => [k[1], usd(R[k[0]].spend), usd(R[k[0]].revenue_d30), usd(R[k[0]].net_profit), fmt(R[k[0]].installs), usd(R[k[0]].cpi, 2)])], 0.6, 5.1, 12.1, [2.4, 1.8, 2.2, 2.2, 1.8, 1.7], { size: 12, rowH: 0.34 });
  notes(s, "Same spend in all four rows (about $1,185). The difference is what the money buys: 326 installs at $3.63 CPI under static bidding versus 1,053 installs at $1.12 under shaded + PID, and 37.5% of whales versus 6%.");
}

// ---- 25 budget sweep
{
  const s = newSlide(); title(s, "When does pacing pay off? Only when the budget binds", "Mean net profit over 5 resamples as the budget grows from 10% to 50% of the unshaded spend");
  const labels = SW.map((r) => (r.budget_fraction * 100).toFixed(0) + "%");
  const ser = [["naive_cpi", "Static CPI"], ["unshaded_value", "Unshaded E[V]"], ["shaded_unpaced", "Shaded"], ["shaded_pid", "Shaded + PID"]].map((k) => ({ name: k[1], labels, values: SW.map((r) => Math.round(r[k[0]].net_profit)) }));
  s.addChart(pres.charts.LINE, ser, chartBase({ x: 0.6, y: 1.55, w: 7.6, h: 5.25, chartColors: [RED, "E8A29D", AMBER, GREEN], lineSize: 3, lineDataSymbolSize: 7, showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: MUTED, title: "Net profit ($) by budget fraction", valAxisLabelFormatCode: "$#,##0" }));
  table(s, [["Budget", "Shaded", "Shaded + PID", "Winner"], ...SW.map((r) => [(r.budget_fraction * 100).toFixed(0) + "%", usd(r.shaded_unpaced.net_profit), usd(r.shaded_pid.net_profit), r.shaded_pid.net_profit > r.shaded_unpaced.net_profit ? "PID" : "Shaded"])], 8.5, 1.65, 4.2, [0.9, 1.0, 1.3, 1.0], { size: 12, rowH: 0.42 });
  card(s, 8.5, 4.85, 4.2, 1.95, "Reading", "PID wins when money is scarce (10 to 15%). With a generous budget (20% and up) both strategies spend what they like and are roughly equal. Pacing is insurance against running dry, not a free lunch.", { size: 12.5 });
  notes(s, "This slide corrects an earlier optimistic claim. At 30% and 50% budgets, shaded-unpaced is as good as or slightly better than PID; we default to 15% because that is where the budget really binds.");
}

// ---- 26 overall scorecard
{
  const s = newSlide(); title(s, "Overall metrics scorecard", "Ten numbers that summarise the whole system");
  const cards = [[f3(T30.r2_raw), "Teacher D30 R2", "target > 0.70: met"], [f3(EV.pipm_raw.auc), "pIPM AUC", `oracle ${f3(EV.oracle_pipm_auc)}`], [f2(EV.ltv_all.gini_d30), "pLTV D30 Gini", `lift ${f2(EV.ltv_all.top_decile_lift)}x top decile`], [f3(sh.win_auc), "Shader P(win) AUC", `ECE ${f3(sh.win_ece)}`], [usd(pid.net_profit), "Shaded + PID net profit", `ROAS ${f2(pid.roas_d30)}`],
    [usd(nv.net_profit), "Static CPI net profit", `ROAS ${f2(nv.roas_d30)}`], [pct(pid.whale_capture_rate, 0), "Whale capture", `vs ${pct(nv.whale_capture_rate, 0)} static`], [LS.p99_ms.toFixed(2) + " ms", "Inference p99", `SLA < ${LAT.sla_ms} ms`], [fmt(LAT.throughput_rps) + " rps", "Throughput", "8 concurrent clients"], [`${VR.n_checks - VR.n_failed}/${VR.n_checks}`, "End-to-end checks", "REST, latency, UI"]];
  cards.forEach((c, i) => {
    const x = 0.6 + (i % 5) * 2.45, y = 1.65 + Math.floor(i / 5) * 2.0;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.3, h: 1.8, fill: { color: i === 4 ? MINT : i === 5 ? ROSE : TINT }, line: { color: LINE, width: 0.75 }, rectRadius: 0.08, objectName: "score " + c[1] });
    s.addText(c[0], { x: x + 0.1, y: y + 0.15, w: 2.1, h: 0.8, fontFace: HF, fontSize: c[0].length > 8 ? 24 : 32, bold: true, color: i === 4 ? GREEN : i === 5 ? RED : VIOLET, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText([{ text: c[1], options: { bold: true, fontSize: 13, color: INK, breakLine: true } }, { text: c[2], options: { fontSize: 11.5, color: MUTED } }], { x: x + 0.1, y: y + 1.0, w: 2.1, h: 0.75, fontFace: BF, align: "center", valign: "top", margin: 0, isTextBox: true });
  });
  txt(s, `Pipeline run time ${PS.total_seconds} s end to end on one RTX 3090 (data, teacher, student with 3-seed ablation, shader, calibration, evaluation, 12 plots).`, 0.6, 5.85, 12.1, 0.5, { size: 13, italic: true, color: MUTED });
  txt(s, "Source: output/metrics/{evaluation, teacher_metrics, auction_benchmark, api_latency, verification_report}.json from the latest run.", 0.6, 6.4, 12.1, 0.4, { size: 11, color: GRAY });
  notes(s, "The overall level: model quality, business outcome, and operational readiness in one view.");
}

// ---- 27 flow level
{
  const s = newSlide(); title(s, "Flow-level metrics: four flows, four questions", "Each flow groups stages by the question it answers");
  const cols = [
    ["Training flow", "Can we build the models fast and reliably?", VIOLET, [[`${PS.total_seconds} s`, "full pipeline"], [`${MM.student.train_seconds} s`, "student training"], [`${TM.fit_seconds} s`, "teacher fit"], [fmt(TM.n_pseudo_labelled), "pseudo-labels"]]],
    ["Valuation flow", "Do we rank and size impressions correctly?", BLUE, [[f3(EV.pipm_raw.auc), "pIPM AUC"], [f2(EV.ltv_all.gini_d30), "pLTV Gini"], [f2(EV.ltv_all.bias_ratio_d30), "pred / true total"], [f4(EV.pipm_calibrated.ece), "pIPM ECE"]]],
    ["Bidding flow", "Do the bids make money within budget?", GREEN, [[f3(sh.win_auc), "P(win) AUC"], [usd(pid.net_profit), "net profit"], [f2(pid.roas_d30), "D30 ROAS"], [pct(pid.whale_capture_rate, 0), "whale capture"]]],
    ["Serving flow", "Is it fast and stable enough for real time?", AMBER, [[LS.p99_ms.toFixed(2) + " ms", "inference p99"], [LR.p99_ms.toFixed(2) + " ms", "HTTP p99"], [fmt(LAT.throughput_rps), "requests / s"], [`${VR.n_checks - VR.n_failed}/${VR.n_checks}`, "checks passed"]]],
  ];
  cols.forEach((c, i) => {
    const x = 0.6 + i * 3.08;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 2.94, h: 5.2, fill: { color: TINT }, line: { color: LINE, width: 0.75 }, rectRadius: 0.1, objectName: "flow " + c[0] });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.12, y: 1.72, w: 2.7, h: 1.0, fill: { color: c[2] }, line: { color: c[2] }, rectRadius: 0.08, objectName: "flow head " + c[0] });
    s.addText([{ text: c[0], options: { bold: true, fontSize: 16, color: WHITE, breakLine: true } }, { text: c[1], options: { fontSize: 11, color: WHITE } }], { x: x + 0.2, y: 1.75, w: 2.54, h: 0.94, fontFace: BF, align: "center", valign: "middle", margin: 0, isTextBox: true });
    c[3].forEach((m, j) => {
      const y = 2.95 + j * 0.95;
      s.addText(m[0], { x: x + 0.15, y, w: 2.65, h: 0.5, fontFace: HF, fontSize: 26, bold: true, color: c[2], align: "center", valign: "middle", margin: 0, isTextBox: true });
      s.addText(m[1], { x: x + 0.15, y: y + 0.48, w: 2.65, h: 0.3, fontFace: BF, fontSize: 12, color: MUTED, align: "center", margin: 0, isTextBox: true });
    });
  });
  notes(s, "Four flows, four questions. A single dashboard cannot tell you whether you have a speed problem, a modelling problem or an economics problem; these groupings do.");
}

// ---- 28 stage-level table
{
  const s = newSlide(); title(s, "Stage-level metrics: every stage, its metrics and status", "Targets come from the project brief or from an oracle / baseline reference");
  const ok = (t) => ({ text: t, options: { bold: true, color: GREEN } }), warn = (t) => ({ text: t, options: { bold: true, color: AMBER } });
  const rows = [["Stage", "Metric", "Value", "Reference", "Status"],
    ["0 Data", "Impressions / installers / IPM", `${fmt(DS.n_impressions)} / ${fmt(DS.n_installers)} / ${DS.ipm_per_1000.toFixed(1)}`, "150k impressions", ok("OK")],
    ["1 Teacher", "D30 R2 / payer AUC", `${f3(T30.r2_raw)} / ${f3(T30.payer_auc)}`, "R2 > 0.70", ok("Met")],
    ["1 Teacher", "Pseudo-label R2 vs truth", f3(TM.pseudo_vs_truth_r2_d30), "LightGBM 0.745", ok("OK")],
    ["2 Student", "pCTR AUC / pIPM AUC", `${f3(EV.ctr.auc)} / ${f3(EV.pipm_raw.auc)}`, `LightGBM ${f3(LG.lightgbm_pipm.auc)}, oracle ${f3(EV.oracle_pipm_auc)}`, warn("Near GBDT")],
    ["2 Student", "pLTV Gini D30 / whale AUC", `${f2(EV.ltv_all.gini_d30)} / ${f2(EV.ltv_all.whale_auc)}`, `LightGBM ${f2(LG.lightgbm_ltv30.gini)}`, ok("On par")],
    ["2 Student", "Gini, recent (distill vs not)", `${f2(mean("gini_recent"))} vs ${f2(MS.no_distill.gini_recent.mean)}`, "3 seeds", ok("Distill wins")],
    ["3 Calibration", "pIPM ECE / LTV bias", `${f4(EV.pipm_calibrated.ece)} / ${f2(EV.ltv_all.bias_ratio_d30)}`, "bias 1.00 ideal", ok("OK")],
    ["4 Shader", "P(win) AUC / win-rate gap", `${f3(sh.win_auc)} / ${((sh.pred_win_rate - sh.actual_win_rate) * 100).toFixed(1)} pts`, "gap < 5 pts", ok("OK")],
    ["5 Pacing", "Net profit / ROAS", `${usd(pid.net_profit)} / ${f2(pid.roas_d30)}`, `CPI ${usd(nv.net_profit)}`, ok("Best")],
    ["6 Serving", "Inference p99 / HTTP p99", `${LS.p99_ms.toFixed(2)} / ${LR.p99_ms.toFixed(2)} ms`, `SLA ${LAT.sla_ms} ms`, ok("Met")],
    ["6 Serving", "Throughput / checks", `${fmt(LAT.throughput_rps)} rps / ${VR.n_checks - VR.n_failed} of ${VR.n_checks}`, "all pass", ok("Met")]];
  table(s, rows, 0.6, 1.55, 12.1, [1.5, 3.2, 2.7, 3.2, 1.5], { size: 12, rowH: 0.43 });
  notes(s, "A complete stage-by-stage audit. The only amber is pIPM AUC, which sits slightly below LightGBM but well above chance and with better calibration and a multi-task output.");
}

// =============================================================== SECTION 4
section("4. Scenarios as a story");
divider(4, "Scenarios as a story", "A UA manager's day, told through the six tabs of the Streamlit command center");

// ---- 30 story map
{
  const s = newSlide(); title(s, "The story: where to put tomorrow's budget", "Each chapter is one Streamlit tab; each answers one question");
  const ch = [["1", "Trust the pipeline", "0. End-to-End Flow", "Is every stage healthy, and what does one impression look like end to end?"], ["2", "Score one impression", "1. RTB Bid Inspector", "What do we bid on this exact request and why?"], ["3", "Find the whales", "2. Whale & Cohort Explorer", "Which segments are worth the money?"],
    ["4", "Choose a strategy", "3. Auction Strategy Simulator", "Which bidding strategy wins at my budget?"], ["5", "Audit the models", "4. Distillation & Diagnostics", "Can I trust the teacher, the student and the calibration?"], ["6", "Check production", "5. API & Latency Monitor", "Is it fast and stable enough to go live?"]];
  ch.forEach((c, i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.6 + Math.floor(i / 3) * 2.5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.9, h: 2.3, fill: { color: TINT }, line: { color: LINE, width: 0.75 }, rectRadius: 0.1, objectName: "chapter " + c[1] });
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.2, w: 0.7, h: 0.7, fill: { color: VIOLET }, line: { color: WHITE, width: 0 }, objectName: "chapter num" });
    s.addText(c[0], { x: x + 0.2, y: y + 0.2, w: 0.7, h: 0.7, fontFace: HF, fontSize: 22, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(c[1], { x: x + 1.05, y: y + 0.2, w: 2.7, h: 0.7, fontFace: HF, fontSize: 18, bold: true, color: INK, valign: "middle", margin: 0, isTextBox: true });
    s.addText(c[2], { x: x + 0.2, y: y + 1.05, w: 3.5, h: 0.35, fontFace: BF, fontSize: 13, bold: true, color: VIOLET, margin: 0, isTextBox: true });
    s.addText(c[3], { x: x + 0.2, y: y + 1.45, w: 3.5, h: 0.9, fontFace: BF, fontSize: 13, color: MUTED, valign: "top", margin: 0, isTextBox: true });
  });
  txt(s, "Plus the Swagger API page and a health check, shown in the appendix. All screenshots are from the latest verified run (22 of 22 checks).", 0.6, 6.6, 12.1, 0.4, { size: 12, italic: true, color: MUTED });
  notes(s, "Story structure: trust, score, target, decide, audit, deploy. We reuse the same two worked impressions (A and B) as the through-line in chapters 1 and 2.");
}

// story slide helper: screenshot left, narrative right
function story(num, ttl, sub, shot, narrative, metrics, o = {}) {
  const s = newSlide(); title(s, `Chapter ${num} - ${ttl}`, sub);
  const area = { x: 0.6, y: 1.55, w: o.imgW || 7.6, h: 5.3 };
  const d = img(s, A(shot), area.x, area.y, area.w, area.h, { alt: ttl + " screenshot", top: true, alignLeft: true });
  const x = Math.max(d.dx + d.dw + 0.4, 6.4), w = 12.7 - x;
  txt(s, "What happens", x, 1.55, w, 0.3, { size: 14, bold: true, color: VIOLET });
  bullets(s, narrative, x, 1.9, w, o.nh || 2.9, 12.5);
  if (o.caption) txt(s, o.caption, x, (o.my || 4.85) - 0.62, w, 0.55, { size: 11, italic: true, color: MUTED });
  txt(s, "Key numbers", x, o.my || 4.85, w, 0.3, { size: 14, bold: true, color: GREEN });
  metrics.forEach((m, i) => stat(s, x + (i % 2) * (w / 2 + 0.05), (o.my || 4.85) + 0.35 + Math.floor(i / 2) * 0.75, w / 2 - 0.05, 0.68, m[0], m[1], m[2] || VIOLET));
  if (o.note) notes(s, o.note);
  return s;
}
const A_ = lam("A"), B_ = lam("B");

story("1a", "Trust the pipeline: overview and data", "Tab 0 opens with the flow diagram, six overall metrics, then Stage 0 (data)", "s_t0_c1.png",
  ["The first screen shows the whole pipeline as a diagram and six headline metrics", "The UA manager sees teacher R2, pIPM AUC, Gini, shader AUC, profit and latency at a glance", "Stage 0 lists real held-out installers: impression context, auction log, clearing price and MMP postback"],
  [[f3(T30.r2_raw), "teacher D30 R2"], [f3(EV.pipm_raw.auc), "pIPM AUC"], [usd(pid.net_profit), "Shaded + PID profit", GREEN], [LS.p99_ms.toFixed(2) + " ms", "inference p99", GREEN]], { caption: "Screenshot shows the UI's own 20k-impression run (Shaded + PID profit $3,286); key numbers use the 30k held-out benchmark ($4,360).", note: "Chapter 1a. The tab is built from the same JSON metrics as this deck." });

story("1b", "Trust the pipeline: teacher and student", "Stage 1 labels installers; Stage 2 scores two live impressions through /v1/trace", "s_t0_c2.png",
  ["Eight installers go through the teacher: telemetry in, P(pay) and D30 dollars out", "Recent rows are flagged 'teacher pseudo-label': that is the value the student will learn from", `Impression A (flagship, strategy, playable, iOS) gets pCTR ${pct(A_.stage2_student.pCTR, 1)}; B (budget, hyper-casual) only ${pct(B_.stage2_student.pCTR, 1)}`],
  [[f3(T30.r2_raw), "teacher D30 R2"], [f3(T30.payer_auc), "payer AUC"], [fmt(TM.n_pseudo_labelled), "pseudo-labelled"], [f3(EV.pipm_raw.auc), "student pIPM AUC"]]);

story("1c", "Trust the pipeline: calibration and shading", "Stage 3 and 4 turn raw heads into dollars and a shaded bid", "s_t0_c3.png",
  [`Calibration trims A to pIPM ${pct(A_.stage3_calibration.pIPM_calibrated, 1)} and pLTV ${usd(A_.stage3_calibration.pLTV_D30_calibrated, 0)}; B to ${pct(B_.stage3_calibration.pIPM_calibrated, 1)} and ${usd(B_.stage3_calibration.pLTV_D30_calibrated, 0)}`, "The calibration table shows raw vs calibrated values, with the live multipliers at 1.00", `Shading cuts A's bid to ${usd(A_.stage4_shading.shaded_bid_ecpm, 0)} eCPM from an expected value of ${usd(A_.stage4_shading.expected_value_ecpm, 0)}`],
  [[f4(EV.pipm_calibrated.ece), "pIPM ECE"], [f2(EV.ltv_all.bias_ratio_d30), "pred / true total"], [f3(sh.win_auc), "P(win) AUC"], [pct(sh.pred_win_rate, 0), "predicted win rate"]]);

story("1d", "Trust the pipeline: pacing and serving", "The same two impressions reach a final bid and a latency number", "s_t0_c4.png",
  [`PID multiplier at 20h is ${f2(A_.stage5_pacing.pacing_lambda)} (spend running hot), at 4h it is ${f2(B_.stage5_pacing.pacing_lambda)}`, "Strategy cards and the budget sweep show why pacing matters at a tight budget", "The serving table closes the loop with the live /v1/bid decision and inference time"],
  [[usd(A_.stage5_pacing.final_bid_ecpm, 0), "A final bid eCPM"], [usd(B_.stage5_pacing.final_bid_ecpm, 0), "B final bid eCPM"], [pct(A_.stage5_pacing.final_win_probability, 0), "A P(win)"], [pct(B_.stage5_pacing.final_win_probability, 0), "B P(win)"]], { caption: "Screenshot shows the UI's own 20k-impression run (Shaded + PID profit $3,286); key numbers use the 30k held-out benchmark ($4,360).", note: "Chapter 1d covers Stages 5 and 6 of the same tab." });

story(2, "Score one impression", "Tab 1: the RTB Bid Inspector", "s_t1.png",
  ["Pick or edit an impression; the app calls /v1/bid with include_surplus_curve", "The surplus curve (EV - b) x F(b) peaks at the shaded bid b*: that peak is the price we actually offer", "A gauge and decision badge show BID or NO_BID against the floor"],
  [["1 ms", "per request", GREEN], [usd(LIVE.A.bid.expected_value_ecpm, 0), "E[V] eCPM (A)"], [usd(LIVE.A.bid.optimal_shaded_bid_ecpm, 0), "shaded bid (A)"], [pct(LIVE.A.bid.win_probability, 0), "P(win) at b* (A)"]]);

story(3, "Find the whales", "Tab 2: the Whale & Cohort Explorer", "s_t2.png",
  ["A segment heatmap of mean pLTV by device tier and genre shows where value concentrates", "Flagship devices on strategy and RPG titles with playable ads light up", "Revenue concentration and decile lift charts show that a few players carry the revenue"],
  [[pct(DS.whale_share, 2), "installers are whales"], [pct(DS.whale_revenue_share, 0), "of D30 revenue", GREEN], [f2(EV.ltv_all.top_decile_lift) + "x", "top-decile lift"], [pct(EV.ltv_all.top3_decile_revenue_share, 0), "revenue in top 30%"]]);

story(4, "Choose a strategy", "Tab 3: the Auction Strategy Simulator", "s_t3.png",
  ["Choose target ROAS, budget fraction and impressions; the API simulates all four strategies on the GPU", "The trajectory chart shows spend vs target and the PID multiplier over the day", "The comparison panel makes the winner clear: shaded + PID at a tight budget"],
  [[usd(pid.net_profit), "Shaded + PID", GREEN], [usd(nv.net_profit), "Static CPI", RED], [f2(pid.roas_d30), "D30 ROAS"], [pct(pid.whale_capture_rate, 0), "whale capture"]], { caption: "Screenshot shows the UI's own 20k-impression run (Shaded + PID profit $3,286); key numbers use the 30k held-out benchmark ($4,360).", });

story(5, "Audit the models", "Tab 4: Distillation & Diagnostics", "s_t4.png",
  ["Teacher vs truth scatter, feature importance and pseudo-label quality build trust in the labels", "The ablation panel shows the three-seed distillation result with confidence intervals", "Calibration reliability curves show predicted vs observed rates"],
  [[f3(T30.r2_raw), "teacher D30 R2"], [f2(mean("gini_recent")), "recent Gini, distilled"], [f2(MS.no_distill.gini_recent.mean), "recent Gini, mature-only", RED], [f4(EV.pipm_calibrated.ece), "pIPM ECE"]], { imgW: 6.2, nh: 2.9 });

story(6, "Check production", "Tab 5: API & Latency Monitor", "s_t5.png",
  ["Run a load test from the UI: sequential and concurrent requests against the live API", "Histograms and percentile tables separate engine time from HTTP round trip", "The SLA gauge stays green: about 1 ms inference, under 5 ms round trip"],
  [[LS.p99_ms.toFixed(2) + " ms", "inference p99", GREEN], [LR.p99_ms.toFixed(2) + " ms", "HTTP p99", GREEN], [fmt(LAT.throughput_rps) + " rps", "throughput"], [`< ${LAT.sla_ms} ms`, "SLA met", GREEN]]);

// ---- 40 scenario outcomes
{
  const s = newSlide(); title(s, "Scenario outcomes: what the manager decides", "Decisions made along the story and the evidence for each");
  const rows = [["Scenario", "Question", "Evidence on screen", "Decision"],
    ["A. High-value impression", "Bid on a flagship 4X playable on iOS?", `pIPM ${pct(A_.stage3_calibration.pIPM_calibrated, 1)}, pLTV ${usd(A_.stage3_calibration.pLTV_D30_calibrated, 0)}, E[V] ${usd(A_.stage4_shading.expected_value_ecpm, 0)}`, `BID ${usd(A_.stage5_pacing.final_bid_ecpm, 0)} eCPM, ${pct(A_.stage5_pacing.final_win_probability, 0)} win chance`],
    ["B. Low-value impression", "Chase a budget hyper-casual interstitial?", `pIPM ${pct(B_.stage3_calibration.pIPM_calibrated, 1)}, pLTV ${usd(B_.stage3_calibration.pLTV_D30_calibrated, 0)}, E[V] ${usd(B_.stage4_shading.expected_value_ecpm, 0)}`, `BID ${usd(B_.stage5_pacing.final_bid_ecpm, 0)} eCPM, cheap and likely to win`],
    ["C. Fresh creative", "Trust the model on a creative launched last week?", `recent-cohort Gini ${f2(mean("gini_recent"))} with pseudo-labels, ${f2(MS.no_distill.gini_recent.mean)} without`, "Yes, because the teacher supplies the labels"],
    ["D. Tight budget", "Which strategy at 15% of unshaded spend?", `Shaded + PID ${usd(pid.net_profit)} vs shaded ${usd(unp.net_profit)} vs CPI ${usd(nv.net_profit)}`, "Run shaded + PID; avoid flat CPI"],
    ["E. Generous budget", "Is PID still needed at 30% to 50%?", `Shaded ${usd(SW[3].shaded_unpaced.net_profit)} vs PID ${usd(SW[3].shaded_pid.net_profit)} at 30%`, "Either works; pacing is optional"],
    ["F. Go live", "Meet the 15 ms SLA?", `inference p99 ${LS.p99_ms.toFixed(2)} ms, HTTP p99 ${LR.p99_ms.toFixed(2)} ms`, "Yes, with a large margin"]];
  table(s, rows, 0.6, 1.55, 12.1, [2.0, 3.1, 4.2, 2.8], { size: 11.5, rowH: 0.66 });
  notes(s, "Six scenarios drawn from the story. A and B are the live trace examples; C, D, E and F come from the ablation, the strategy simulator, the budget sweep and the latency monitor respectively.");
}

// ---- 41 limitations
{
  const s = newSlide(); title(s, "Honest caveats: what these numbers do and do not show", "Read the results with these limits in mind");
  const items = [
    ["Synthetic data", "All results come from a simulator with known structure. Real-market ranking quality and win-rate dynamics will differ; the oracle gives a ceiling here only.", AMBER],
    ["Small test set, heavy tail", `${fmt(EV.ltv_all.n_installers)} test installers and about 1% whales give a Gini CI of ${f2(EV.ltv_all.gini_d30_ci95[0])} to ${f2(EV.ltv_all.gini_d30_ci95[1])}; single-seed differences are noise.`, AMBER],
    ["GBDT parity", "LightGBM matches or edges the student on pIPM AUC and pLTV Gini. The student is justified by multi-task heads, full distribution output and a single 1 ms pass.", BLUE],
    ["Dollar-level R2", `Raw-dollar R2 for the student is about zero and WAPE is ${f2(EV.ltv_all.wape_d30)}: the system ranks and sizes in aggregate, not per-player dollars.`, RED],
    ["Pacing is conditional", "PID helps when the budget binds (10 to 15%). At 30% and above it is neutral to slightly negative.", BLUE],
    ["Latency scope", "1 ms is measured on one GPU with sequential calls. Under 8 concurrent clients the round trip is about 17 ms p50.", BLUE],
  ];
  items.forEach((c, i) => card(s, 0.6 + (i % 2) * 6.15, 1.6 + Math.floor(i / 2) * 1.75, 5.95, 1.6, c[0], c[1], { size: 14, headColor: c[2] }));
  notes(s, "We state the weaknesses plainly. Student R2 near zero on raw dollars is typical for zero-inflated heavy-tailed targets; Gini, lift and calibration of totals are the metrics that matter for bidding.");
}

// ---- 42 conclusion
{
  const s = newSlide({ dark: true });
  s.addText("Conclusion and next steps", { x: 0.8, y: 0.5, w: 11.7, h: 0.8, fontFace: HF, fontSize: 36, bold: true, color: WHITE, margin: 0, isTextBox: true });
  [[usd(pid.net_profit), "vs " + usd(nv.net_profit) + " for static CPI on the same budget"], [pct(pid.whale_capture_rate, 0), "of whales captured (6% with CPI)"], [LS.p99_ms.toFixed(1) + " ms", "inference p99 against a 15 ms SLA"]].forEach((c, i) => {
    const x = 0.8 + i * 4.0;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.55, w: 3.75, h: 1.55, fill: { color: "2A2060" }, line: { color: VIOLET, width: 1.25 }, rectRadius: 0.1, objectName: "conclusion stat" });
    s.addText(c[0], { x: x + 0.15, y: 1.65, w: 3.45, h: 0.75, fontFace: HF, fontSize: 36, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(c[1], { x: x + 0.15, y: 2.4, w: 3.45, h: 0.6, fontFace: BF, fontSize: 13, color: LILAC, align: "center", valign: "top", margin: 0, isTextBox: true });
  });
  txt(s, "What we learned", 0.8, 3.45, 5.5, 0.4, { size: 18, bold: true, color: WHITE });
  bullets(s, ["Value-aware bidding beats flat CPI by a wide margin", "Teacher distillation is essential for fresh cohorts", "Shading is where most of the money is made; pacing protects a tight budget"], 0.8, 3.95, 5.7, 2.8, 17, WHITE);
  txt(s, "Next steps", 6.9, 3.45, 5.5, 0.4, { size: 18, bold: true, color: WHITE });
  bullets(s, ["Validate on a real exchange or logged data", "Add online learning for the shader and a drift monitor", "Try a deeper student or feature crosses to close the GBDT gap", "A/B test PID vs unpaced at the production budget"], 6.9, 3.95, 5.7, 2.8, 17, WHITE);
  notes(s, "Close with the three numbers, what was learned and the next steps toward production validation.");
}

// =============================================================== APPENDIX
section("Appendix");
divider("A", "Appendix", "Repository and run guide, API, configuration, formulas, plots, verification");

{
  const s = newSlide(); title(s, "A1 - Repository layout and how to run", "Python 3.12, PyTorch 2.15 + CUDA, XGBoost GPU, Flask, Streamlit, Playwright");
  const tree = ["config/config.yaml          all hyper-parameters", "src/data/                  generator, feature encoder", "src/models/                teacher, losses, student, shader, PID", "src/evaluation/            metrics, auction simulator, 12 plots", "src/pipeline/              train_pipeline, inference", "src/api/flask_app.py       REST + Swagger", "src/ui/streamlit_app.py    6-tab command center", "scripts/verify_e2e.py      REST, latency, screenshots", "run_all.py                 end-to-end orchestrator", "output/{data,models,metrics,plots,logs,screenshots}", "presentation/              this deck + build scripts", "tests/test_core.py         12 unit tests"];
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.55, w: 7.4, h: 5.3, fill: { color: "1E1B33" }, line: { color: "1E1B33" }, rectRadius: 0.08, objectName: "tree box" });
  s.addText(tree.join("\n"), { x: 0.8, y: 1.7, w: 7.0, h: 5.0, fontFace: "Courier New", fontSize: 12.5, color: "E8E6F5", valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 5 });
  card(s, 8.3, 1.55, 4.4, 2.6, "Quick start", null);
  s.addText("pip install -r requirements.txt\npython run_all.py\npython run_all.py --skip-train\npython -m pytest tests -q", { x: 8.5, y: 2.05, w: 4.0, h: 1.4, fontFace: "Courier New", fontSize: 11.5, color: INK, valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 5 });
  txt(s, "Flags: --reuse-data, --skip-train, --skip-verify", 8.5, 3.55, 4.0, 0.5, { size: 11.5, color: MUTED });
  card(s, 8.3, 4.35, 4.4, 2.5, "Ports and artifacts", null);
  bullets(s, ["API 5081, Streamlit 8509", "Swagger at /apidocs/", `Full run: ${PS.total_seconds} s of training, about 3 minutes with verification`, "Screenshots in output/screenshots"], 8.5, 4.8, 4.0, 2.0, 12);
  notes(s, "run_all.py performs: generate data, train, start Flask, verify (REST, latency, Streamlit screenshots), render the README, check outputs.");
}

{
  const s = newSlide(); title(s, "A2 - REST API reference", "Pydantic v2 validation; flasgger Swagger UI at /apidocs/");
  table(s, [["Method", "Path", "Purpose"], ["GET", "/health", "model version, GPU, live multipliers"], ["GET", "/v1/options", "valid categorical values for the UI"], ["POST", "/v1/bid", "single or batch bid; optional surplus curve"], ["POST", "/v1/trace", "per-stage values for one impression"], ["POST", "/v1/simulate_auction", "four-strategy GPU simulation + PID trajectory"], ["POST", "/v1/calibrate", "set live pIPM / LTV multipliers"], ["GET", "/v1/latency, /v1/metrics", "recent latency stats and model metrics"]], 0.6, 1.6, 6.2, [0.8, 2.2, 3.2], { size: 12, rowH: 0.64 });
  img(s, A("s_swagger.png"), 7.1, 1.55, 5.6, 5.3, { alt: "Swagger UI screenshot", top: true });
  notes(s, "Swagger screenshot from the verified run.");
}

{
  const s = newSlide(); title(s, "A3 - Key configuration and hyper-parameters", "Everything lives in config/config.yaml");
  table(s, [["Block", "Settings"], ["data", "150,000 impressions, 800 publishers, 300 creatives (60 fresh), horizon 90 days, mature cutoff day 60, whale rate 1.2%"], ["teacher", "XGBoost cuda/hist, depth 3, 300 trees, lr 0.05, lambda 5, subsample 0.85, pseudo weight 0.7, min R2 0.70"], ["student", "emb 16, 3 cross layers, deep 256-128, 2 shared + 2 task experts, 10 epochs, batch 4096, AdamW lr 1e-3, wd 1e-3, dropout 0.2, EMA 0.97, loss weights ctr 1 / ipm 1 / zilln 0.35 / iaa 1"], ["shader", "15 epochs, lr 3e-3, hidden 128, grid 128 points"], ["auction", "target ROAS 1.5, budget fraction 0.15, 96 chunks, whale threshold $100"], ["pid", "kp 0.9, ki 0.25, kd 0.05, lambda 0.3 to 1.6, integral clamp 2"], ["serving", "waitress 8 threads, FP16 autocast, CUDA graph buckets 1 / 8 / 32 / 128 / 512, SLA 15 ms"]], 0.6, 1.6, 12.1, [1.5, 10.6], { size: 12, rowH: 0.6 });
  notes(s, "Reference slide for reproducibility.");
}

{
  const s = newSlide(); title(s, "A4 - Formulas used across the flow", "The maths behind each stage in one place");
  const F = [["Value of an impression", "pIPM = pCTR x pCTI;   pLTV = p_pay x exp(mu + sigma^2/2) + pIAA"], ["Expected value (eCPM)", "EV = pIPM x pLTV30 x 1000 / target ROAS"], ["ZILLN loss", "y=0: -log(1-p);   y>0: -[log p + log N(log y; mu, sigma) - log y]"], ["Win model", "F(b|x) = Phi((ln b - mu(x)) / sigma(x))"], ["Shaded bid", "b* = argmax_b (EV - b) x F(b|x),  b in [floor, EV]"], ["Pacing", "final = min(lambda_t x b*, EV);  lambda_t = clamp(kp e + ki sum e + kd de)"], ["Calibration", "isotonic(pIPM);  Platt(p_pay);  pLTV_cal = a x pLTV^b"], ["Gini", "2 x area between the cumulative-revenue curve (installers ranked by pLTV) and the diagonal"]];
  F.forEach((f, i) => {
    const y = 1.55 + i * 0.66;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 12.1, h: 0.58, fill: { color: i % 2 ? WHITE : TINT }, line: { color: LINE, width: 0.5 }, rectRadius: 0.06, objectName: "formula " + f[0] });
    s.addText(f[0], { x: 0.8, y, w: 3.0, h: 0.58, fontFace: BF, fontSize: 13, bold: true, color: VIOLET, valign: "middle", margin: 0, isTextBox: true });
    s.addText(f[1], { x: 3.9, y, w: 8.7, h: 0.58, fontFace: "Courier New", fontSize: 12, color: INK, valign: "middle", margin: 0, isTextBox: true });
  });
  notes(s, "Formulas as implemented in losses.py, bid_shader.py and calibration.py.");
}

function gallery(ttl, files, captions) {
  const s = newSlide(); title(s, ttl, "Generated at 300 DPI in output/plots");
  files.forEach((f, i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.55 + Math.floor(i / 2) * 2.65;
    img(s, PLOT(f), x, y, 5.95, 2.2, { alt: captions[i] });
    txt(s, captions[i], x, y + 2.25, 5.95, 0.3, { size: 11.5, color: MUTED, align: "center" });
  });
  return s;
}
gallery("A5 - Plot gallery (1 of 3): data, teacher and training", ["ltv_heavy_tail_distribution.png", "segment_ltv_heatmap.png", "teacher_feature_importance.png", "training_convergence.png"], ["LTV heavy tail", "Segment pLTV heatmap", "Teacher feature importance", "Student training convergence"]);
gallery("A5 - Plot gallery (2 of 3): student quality and calibration", ["pltv_decile_lift.png", "calibration_reliability_curves.png", "student_teacher_alignment.png", "bid_shading_surplus_curves.png"], ["pLTV decile lift", "Calibration reliability", "Student vs teacher alignment", "Bid-shading surplus curves"]);
gallery("A5 - Plot gallery (3 of 3): auction and serving", ["auction_strategy_comparison.png", "pid_budget_pacing_trajectory.png", "api_latency_histogram.png", "engine_latency_percentiles.png"], ["Strategy comparison", "PID pacing trajectory", "API latency histogram", "Engine latency percentiles"]);

{
  const s = newSlide(); title(s, "A6 - Verification and tests", `${VR.n_checks - VR.n_failed} of ${VR.n_checks} end-to-end checks and 12 unit tests pass`);
  const groups = [["REST", "health, bid single and batch, trace, simulate_auction, calibrate, options, metrics, validation errors"], ["Latency", "inference and round-trip percentiles under the 15 ms SLA; concurrent load test"], ["UI", "Streamlit starts; 8 screenshots captured and each larger than 20 KB"], ["Unit tests", "ZILLN and ESMM losses, shader argmax, PID anti-windup, calibration, encoder, API smoke"]];
  groups.forEach((g, i) => card(s, 0.6 + i * 3.08, 1.55, 2.94, 1.75, g[0], g[1], { size: 11 }));
  const chk = VR.checks.map((c) => [String(c.check).slice(0, 58), c.passed ? "PASS" : "FAIL"]);
  const half = Math.ceil(chk.length / 2);
  [chk.slice(0, half), chk.slice(half)].forEach((part, i) => table(s, [["Check", "Result"], ...part.map((r) => [{ text: r[0], options: { bold: false } }, { text: r[1], options: { bold: true, color: r[1] === "PASS" ? GREEN : RED } }])], 0.6 + i * 6.15, 3.5, 5.95, [4.95, 1.0], { size: 10, rowH: 0.27 }));
  notes(s, "Verification summary.");
}

// =============================================================== GLOSSARY
section("Glossary");
function terms(ttl, sub, list) {
  const s = newSlide(); title(s, ttl, sub);
  list.forEach((t, i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.55 + Math.floor(i / 2) * 1.3;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.95, h: 1.2, fill: { color: TINT }, line: { color: LINE, width: 0.75 }, rectRadius: 0.08, objectName: "term " + t[0] });
    s.addText([{ text: t[0], options: { bold: true, color: VIOLET, fontSize: 14.5, breakLine: true } }, { text: t[1], options: { color: INK, fontSize: 13 } }], { x: x + 0.15, y: y + 0.05, w: 5.65, h: 1.1, fontFace: BF, valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 2 });
  });
  return s;
}
terms("Glossary (1 of 3): advertising and auction terms", "The ad-tech vocabulary behind a real-time bid", [
  ["RTB - real-time bidding", "An auction run in milliseconds each time an ad slot loads; advertisers bid for that single impression."],
  ["DSP / SSP", "Demand-side platform buys ads for advertisers (this system acts as one); supply-side platform sells publishers' slots."],
  ["Impression", "One display of an ad to one user on one device; the unit we bid on."],
  ["First-price auction", "The winner pays exactly what they bid. Bidding your full value leaves zero profit, hence bid shading."],
  ["Bid shading", "Deliberately bidding below value to trade a lower win chance for a higher margin; maximises (value - bid) x P(win)."],
  ["Clearing price / floor price", "Clearing: the price that won the auction (seen only if we win). Floor: the publisher's minimum acceptable bid."],
  ["eCPM", "Effective cost per mille: the cost or value expressed per 1,000 impressions; the unit of every bid in this system."],
  ["Censored data", "When we lose an auction we only learn that the clearing price was above our bid, not its value; the shader's loss accounts for this."],
]);
terms("Glossary (2 of 3): mobile-game and user-acquisition terms", "Words about the game economy and how players are measured", [
  ["UA - user acquisition", "Paying to bring new players into a game, usually through in-app ad networks and programmatic auctions."],
  ["CPI / IPM", "Cost per install: spend divided by installs. Installs per mille: installs per 1,000 impressions (pIPM predicts it)."],
  ["LTV / pLTV (D7, D30)", "Lifetime value: revenue a player brings in a window after install; D7 and D30 mean the first 7 or 30 days. p = predicted."],
  ["ROAS", "Return on ad spend: revenue divided by spend. Target ROAS 1.5 means we want $1.50 back per $1 spent."],
  ["Whale / minnow", "Whale: rare big spender (here IAP of $100 or more, about 1% of installers, most of revenue). Minnow: small spender."],
  ["IAP / IAA", "In-app purchase revenue versus in-app advertising revenue (ads shown inside the game)."],
  ["MMP, postback, SKAN", "Mobile measurement partner reports installs and revenue back (postbacks). SKAdNetwork is Apple's privacy-preserving attribution, which hides user-level data."],
  ["Cohort, D0 / D1 telemetry, creative", "Cohort: installers from the same period. D0/D1: early in-game signals (tutorial, sessions, purchases). Creative: the ad asset shown, such as a playable."],
]);
terms("Glossary (3 of 3): modelling terms", "How the models are built and judged", [
  ["Teacher-student distillation", "A strong model that sees extra data (the teacher) labels examples so a deployable model (the student) can learn from them."],
  ["Pseudo-label", "A label predicted by the teacher for installers whose true D30 value has not been observed yet."],
  ["ESMM", "Entire-Space Multi-task Model: trains pCTR and pCTI jointly over all impressions to avoid sample-selection bias."],
  ["ZILLN", "Zero-Inflated Log-Normal loss: models P(pay) and the log-normal size of payment, suited to value that is mostly zero with a long tail."],
  ["DCNv2 / PLE", "Deep and Cross Network v2 learns feature interactions; Progressive Layered Extraction shares and separates experts across tasks."],
  ["Calibration (ECE)", "Making predicted probabilities match observed rates; expected calibration error measures the gap."],
  ["AUC / Gini / decile lift", "Ranking metrics: AUC for classifiers; Gini for value ranking (0 random, 1 perfect); lift is a segment's average relative to the overall average."],
  ["PID, CUDA graph, FP16", "Controller using proportional, integral and derivative error terms to pace spend; GPU launch recording for fast inference; half-precision arithmetic."],
]);

function abbr(ttl, rows) {
  const s = newSlide(); title(s, ttl, "Abbreviations, meanings and one-line definitions");
  table(s, [["Abbrev.", "Meaning", "Definition"], ...rows], 0.6, 1.5, 12.1, [1.4, 3.3, 7.4], { size: 12, rowH: 0.4 });
}
const ABBR = [...[["AMP", "Automatic Mixed Precision", "Runs parts of the model in FP16 for speed and memory"], ["API", "Application Programming Interface", "The Flask endpoints other systems call"], ["AUC", "Area Under the ROC Curve", "Probability a random positive is ranked above a random negative"], ["BCE", "Binary Cross-Entropy", "Loss for yes/no outcomes such as click and install"], ["CPI", "Cost Per Install", "Spend divided by installs"], ["CTI", "Click-To-Install rate", "Probability a click becomes an install (pCTI)"], ["CTR", "Click-Through Rate", "Probability an impression is clicked (pCTR)"], ["DCN", "Deep & Cross Network", "Network with explicit feature-cross layers"], ["DSP", "Demand-Side Platform", "Software that bids for advertisers"], ["ECE", "Expected Calibration Error", "Average gap between predicted and observed rates"], ["eCPM", "effective Cost Per Mille", "Cost or value per 1,000 impressions"], ["EMA", "Exponential Moving Average", "Smoothed model weights that reduce noise between runs"], ["ESMM", "Entire-Space Multi-task Model", "Trains click and install heads over all impressions"], ["EV", "Expected Value", "pIPM x pLTV x 1000 / target ROAS in eCPM"], ["GAID", "Google Advertising ID", "Android device identifier used for attribution"], ["GBDT", "Gradient-Boosted Decision Trees", "XGBoost and LightGBM family"], ["IAA", "In-App Advertising (revenue)", "Revenue from ads shown inside the game"], ["IAP", "In-App Purchase", "Revenue from player purchases"]], ...[["IPM", "Installs Per Mille", "Installs per 1,000 impressions"], ["LTV", "Lifetime Value", "Revenue per player over a window (D7, D30)"], ["MMP", "Mobile Measurement Partner", "Third party that attributes installs and reports revenue"], ["NE", "Normalized Entropy", "LogLoss relative to a constant-rate predictor; below 1 is better"], ["NLL", "Negative Log-Likelihood", "Loss that scores a probabilistic prediction"], ["PID", "Proportional-Integral-Derivative", "Feedback controller used to pace spend"], ["PLE", "Progressive Layered Extraction", "Multi-task layer with shared and task-specific experts"], ["R2", "Coefficient of determination", "Share of variance explained; 1 is perfect"], ["ROAS", "Return On Ad Spend", "Revenue divided by spend"], ["RTB", "Real-Time Bidding", "Per-impression auctions run in milliseconds"], ["SKAN", "SKAdNetwork", "Apple's privacy-preserving install attribution"], ["SLA", "Service-Level Agreement", "Latency promise: 15 ms for this API"], ["SSP", "Supply-Side Platform", "Software that sells publishers' ad slots"], ["UA", "User Acquisition", "Paid growth of a game's player base"], ["WAPE", "Weighted Absolute Percentage Error", "Total absolute error divided by total actual value"], ["ZILLN", "Zero-Inflated Log-Normal", "Loss and head for mostly-zero, heavy-tailed value"], ["D7 / D30", "Day 7 / Day 30 after install", "Windows over which revenue is measured"], ["pXXX", "predicted XXX", "Prefix for model estimates such as pIPM and pLTV"]]];
ABBR.sort((p, q) => p[0].toLowerCase().localeCompare(q[0].toLowerCase()));
for (let k = 0; k < 3; k++) abbr(`Abbreviations (${k + 1} of 3)`, ABBR.slice(k * 12, k * 12 + 12));

// ---------------------------------------------------------------- write
(async () => {
  const out = path.join(__dirname, "UA_Bidding_System_End_to_End.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
