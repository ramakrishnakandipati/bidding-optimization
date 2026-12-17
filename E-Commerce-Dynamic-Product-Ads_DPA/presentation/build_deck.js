// Builds DPA_Profit_Optimizer_End_to_End.pptx from output/ metrics + screenshots.
// Run: node build_deck.js   (after python export_deck_data.py)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR
  ? path.join(process.env.PPTX_SKILL_DIR, "scripts/apply_theme.js")
  : "C:/Users/RamaKrishna/.claude/skills/synced/c4087e75-6e8c-4493-8472-1adcd2a2603e_2c02675d-fb05-4126-b416-349c05b8005e/pptx/scripts/apply_theme.js");

const ROOT = path.resolve(__dirname, "..");
const J = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, "output", p), "utf8"));
const A = (f) => path.join(__dirname, "assets", f);
const D = JSON.parse(fs.readFileSync(A("deck_data.json"), "utf8"));
const SC = JSON.parse(fs.readFileSync(A("scenario_numbers.json"), "utf8"));
const MM = J("metrics/model_metrics.json"), SIM = J("metrics/auction_simulation.json"), LAT = J("metrics/latency_benchmark.json");
const PS = J("metrics/pipeline_summary.json"), RM = J("metrics/retrieval_metrics.json"), SH = J("models/bid_shader.json"), FM = J("features/feature_meta.json");
const E = MM["ESMM-PLE (CUDA)"], X = MM["XGBoost (GPU)"];
const PA = SIM.A_standard_roas, PB = SIM.B_profit_aware, PC = SIM.C_margin_rank_no_shading, LIFT = SIM.lift_B_vs_A;
const LP = LAT.profit_aware, LS = LAT.standard_roas;

// ---------------------------------------------------------------- theme
const THEME = {
  name: "DPA Profit", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "14221E", lt1: "FFFFFF", dk2: "0B3B33", lt2: "EEF4F2", accent1: "0F8B6D", accent2: "C8372D", accent3: "D98A1F", accent4: "2A6FB0", accent5: "7A7F87", accent6: "5B3E8F", hlink: "2A6FB0", folHlink: "5B3E8F" },
};
const INK = "14221E", DEEP = "0B3B33", TEAL = "0F8B6D", RED = "C8372D", AMBER = "D98A1F", BLUE = "2A6FB0", GRAY = "7A7F87", TINT = "EEF4F2", LINE = "D5DEDB", MUTED = "5A6B66", WHITE = "FFFFFF";
const HF = "Cambria", BF = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: HF, bodyFontFace: BF };
pres.title = "DPA Profit Optimizer - end-to-end flow, models and metrics";
pres.author = "DPA Profit Optimizer";

pres.defineSlideMaster({
  title: "CONTENT", background: { color: WHITE },
  objects: [{ text: { text: "DPA Profit Optimizer  |  end-to-end flow", options: { x: 0.6, y: 7.05, w: 7, h: 0.3, fontFace: BF, fontSize: 10, color: GRAY, margin: 0 } } }],
  slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontFace: BF, fontSize: 10, color: GRAY, align: "right" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: DEEP } });

// ---------------------------------------------------------------- helpers
const fmt = (v, d = 0) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const usd = (v, d = 0) => (v < 0 ? "-$" : "$") + fmt(Math.abs(v), d);
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
function pngSize(file) { const b = fs.readFileSync(file); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }

function title(slide, text, sub) {
  slide.addText(text, { x: 0.6, y: 0.3, w: 12.1, h: 0.75, fontFace: HF, fontSize: 30, bold: true, color: INK, valign: "middle", margin: 0, isTextBox: true });
  if (sub) slide.addText(sub, { x: 0.6, y: 1.02, w: 12.1, h: 0.4, fontFace: BF, fontSize: 15, color: MUTED, margin: 0, isTextBox: true });
}
function stat(slide, x, y, w, h, value, label, color = TEAL, name = "stat") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: TINT }, line: { color: LINE, width: 0.75 }, rectRadius: 0.08, objectName: name + " card" });
  slide.addText(value, { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h * 0.55, fontFace: HF, fontSize: value.length > 12 ? 16 : value.length > 9 ? 20 : (h > 1.2 ? 34 : 26), bold: true, color, valign: "middle", margin: 0, isTextBox: true });
  slide.addText(label, { x: x + 0.12, y: y + h * 0.6, w: w - 0.24, h: h * 0.36, fontFace: BF, fontSize: 12, color: MUTED, valign: "top", margin: 0, isTextBox: true });
}
function bullets(slide, items, x, y, w, h, fs = 15, color = INK) {
  const runs = items.map((t, i) => {
    if (Array.isArray(t)) return t.map((r, j) => ({ text: r.text, options: { ...r.options, bullet: j === 0 ? { indent: 14 } : undefined, breakLine: j === t.length - 1 && i < items.length - 1 } }));
    return [{ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } }];
  }).flat();
  slide.addText(runs, { x, y, w, h, fontFace: BF, fontSize: fs, color, valign: "top", paraSpaceAfter: 6, margin: 0, isTextBox: true });
}
function picture(slide, file, x, y, w, h, name) {
  const s = pngSize(A(file)); const r = Math.min(w / s.w, h / s.h);
  const iw = s.w * r, ih = s.h * r;
  slide.addImage({ path: A(file), x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih, altText: name || file, objectName: name || file });
}
function table(slide, header, rows, x, y, w, colW, fs = 13, rowH = 0.36, opts = {}) {
  const hdr = header.map((t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: DEEP }, fontSize: fs, fontFace: BF, valign: "middle" } }));
  const body = rows.map((r, i) => r.map((c, j) => {
    const o = typeof c === "object" && c !== null && !Array.isArray(c) ? c : { text: String(c) };
    return { text: o.text, options: { fontSize: fs, fontFace: BF, color: INK, fill: { color: i % 2 ? WHITE : TINT }, valign: "middle", bold: o.bold || (opts.boldFirst && j === 0), ...(o.options || {}) } };
  }));
  slide.addTable([hdr, ...body], { x, y, w, colW, rowH, border: { type: "solid", pt: 0.5, color: LINE }, margin: [0.03, 0.08, 0.03, 0.08], autoPage: false });
}
function card(slide, x, y, w, h, head, body, color = TEAL, fs = 13) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: WHITE }, line: { color: LINE, width: 1 }, rectRadius: 0.08, shadow: { type: "outer", color: "000000", opacity: 0.12, blur: 6, offset: 2, angle: 90 }, objectName: head + " card" });
  slide.addText(head, { x: x + 0.18, y: y + 0.12, w: w - 0.36, h: 0.4, fontFace: HF, fontSize: head.length > 28 ? 13 : 16, bold: true, color, margin: 0, isTextBox: true });
  slide.addText(body, { x: x + 0.18, y: y + 0.55, w: w - 0.36, h: h - 0.65, fontFace: BF, fontSize: fs, color: INK, valign: "top", margin: 0, isTextBox: true });
}
function chip(slide, x, y, w, text, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.34, fill: { color }, line: { color }, rectRadius: 0.17, objectName: "chip " + text });
  slide.addText(text, { x, y, w, h: 0.34, fontFace: BF, fontSize: 12, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
}
const chartBase = (o = {}) => ({
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontFace: BF, valAxisLabelFontFace: BF, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  valGridLine: { color: "E3E9E7", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontFace: BF, legendFontSize: 12, legendColor: MUTED,
  dataLabelFontFace: BF, dataLabelFontSize: 11, dataLabelColor: INK, ...o,
});

// ---------------------------------------------------------------- slide plan
const plan = [];
const add = (section, ttl, build, toc = false, notes = "") => plan.push({ section, ttl, build, toc, notes });

// ============ opening
add("Opening", "Title", (s) => {
  s.background = { color: DEEP };
  s.addText("E-Commerce DPA Profit Optimizer", { x: 0.8, y: 2.0, w: 11.7, h: 1.2, fontFace: HF, fontSize: 48, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("Bidding on expected net contribution margin instead of revenue: end-to-end flow, models, metrics and scenarios", { x: 0.8, y: 3.3, w: 10.5, h: 1.0, fontFace: BF, fontSize: 22, color: "CFE5DF", margin: 0, isTextBox: true });
  chip(s, 0.8, 4.7, 2.6, "GPU-accelerated (CUDA)", TEAL); chip(s, 3.6, 4.7, 2.3, "ESMM-PLE ranker", BLUE); chip(s, 6.1, 4.7, 2.4, "First-price shading", AMBER);
  s.addText("Reference run on NVIDIA GeForce RTX 3090  |  synthetic data  |  December 2026", { x: 0.8, y: 6.5, w: 11, h: 0.4, fontFace: BF, fontSize: 14, color: "9DBDB5", margin: 0, isTextBox: true });
}, false, "Open with the one-line promise: stop paying for revenue, start paying for profit.");

add("Opening", "Table of contents", (s) => {
  title(s, "Table of contents");
  const names = { Summary: "Executive summary and the problem", Flow: "End-to-end flow, seven stages", Models: "Models and comparison", Metrics: "Overall, flow and stage metrics", Scenarios: "Scenario story with Streamlit screenshots", Appendix: "Appendix", Glossary: "Glossary and abbreviations" };
  const order = ["Summary", "Flow", "Models", "Metrics", "Scenarios", "Appendix", "Glossary"];
  const groups = order.map((k) => {
    const idx = plan.map((p, i) => [p, i]).filter(([p]) => p.section === k);
    return { k, first: idx[0][1] + 1, last: idx[idx.length - 1][1] + 1, items: idx.filter(([p]) => p.toc).map(([p, i]) => `${i + 1} ${p.ttl.replace(/^\d+\.\s*/, "")}`) };
  });
  groups.forEach((g, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.6 + col * 6.2, y = 1.35 + row * 1.4, w = 5.9, h = 1.28;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: TINT }, line: { color: LINE, width: 0.75 }, rectRadius: 0.08, objectName: "toc card " + g.k });
    s.addShape(pres.shapes.OVAL, { x: x + 0.15, y: y + 0.14, w: 0.46, h: 0.46, fill: { color: TEAL }, line: { color: TEAL }, objectName: "toc dot" });
    s.addText(String(i + 1), { x: x + 0.15, y: y + 0.14, w: 0.46, h: 0.46, fontFace: HF, fontSize: 16, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(names[g.k], { x: x + 0.75, y: y + 0.12, w: w - 1.9, h: 0.5, fontFace: BF, fontSize: 16, bold: true, color: INK, valign: "middle", margin: 0, isTextBox: true });
    s.addText(`slides ${g.first}-${g.last}`, { x: x + w - 1.2, y: y + 0.12, w: 1.05, h: 0.5, fontFace: BF, fontSize: 12, color: GRAY, align: "right", valign: "middle", margin: 0, isTextBox: true });
    s.addText(g.items.join("   |   "), { x: x + 0.15, y: y + 0.68, w: w - 0.3, h: 0.55, fontFace: BF, fontSize: 11, color: MUTED, valign: "top", margin: 0, isTextBox: true });
  });
});

// ============ 1. executive summary
add("Summary", "1. Executive summary and the problem", (s) => {
  title(s, "Executive summary: pay for profit, not for revenue", "Same budget, same auctions, same models - a different objective");
  stat(s, 0.6, 1.7, 2.9, 1.5, "+" + Math.round(LIFT.net_profit_lift_pct) + "%", "net profit, margin-aware vs standard ROAS DPA (replay)", TEAL);
  stat(s, 3.7, 1.7, 2.9, 1.5, `${PA.POAS.toFixed(2)} -> ${PB.POAS.toFixed(2)}`, "POAS (contribution margin per ad $)", TEAL);
  stat(s, 6.8, 1.7, 2.9, 1.5, LIFT.ad_spend_change_pct.toFixed(0) + "%", "ad spend for the same auctions", AMBER);
  stat(s, 9.9, 1.7, 2.8, 1.5, LIFT.return_writeoff_change_pct.toFixed(0) + "%", "return write-offs", AMBER);
  bullets(s, [
    [{ text: "Problem: ", options: { bold: true } }, { text: "revenue-based bidding overpays for Revenue Traps - high-price electronics with ~4% net margin and high returns." }],
    [{ text: "Approach: ", options: { bold: true } }, { text: "predict P(click) x P(purchase | click) x expected basket net margin and bid on that profit, shaded for first-price auctions." }],
    [{ text: "System: ", options: { bold: true } }, { text: "Two-Tower retrieval -> ESMM-PLE multi-task ranker -> POAS max CPM -> censored-price bid shading, served by Flask on CUDA." }],
    [{ text: "Evidence: ", options: { bold: true } }, { text: `ESMM pCTCVR AUC ${E.ctcvr.auc.toFixed(3)}; bid latency p50 ${LP.p50_ms.toFixed(1)} ms / p95 ${LP.p95_ms.toFixed(1)} ms vs 15 ms SLA; 21 automated tests pass.` }],
    [{ text: "Caveat: ", options: { bold: true } }, { text: "data and auctions are synthetic; lift shows the mechanism, not production results." }],
  ], 0.6, 3.5, 12.1, 3.3, 16);
}, true, "Headline numbers come from the 20,000-auction expected-value replay on the held-out window.");

add("Summary", "Why revenue bidding loses money", (s) => {
  title(s, "Why ROAS bidding leaks profit", "Net margin % vs price across 5,000 SKUs - Revenue Traps sit at the top right of the price axis with near-zero margin");
  picture(s, "margin_vs_price_scatter.png", 0.6, 1.6, 7.6, 5.2, "margin vs price scatter");
  const rows = D.archetypes.map((a) => [a.archetype.replace("_", " "), fmt(a.n), usd(a.price), pct(a.net), pct(a.ret)]);
  table(s, ["Segment", "SKUs", "Avg price", "Net margin", "Return"], rows, 8.5, 1.7, 4.25, [1.35, 0.6, 0.8, 0.8, 0.7], 12, 0.4);
  const tA = D.sim_by_archetype.find((r) => r.policy === "A_standard_roas" && r.archetype === "revenue_trap");
  const tB = D.sim_by_archetype.find((r) => r.policy === "B_profit_aware" && r.archetype === "revenue_trap");
  card(s, 8.5, 3.75, 4.25, 2.9, "In the replay", `Standard DPA won ${fmt(tA.wins)} Revenue-Trap impressions, spent ${usd(tA.spend)} and lost ${usd(-tA.net)}. Profit-aware won ${fmt(tB.wins)}, spent ${usd(tB.spend)}.`, RED, 14);
}, true, "Revenue Traps are the whole story: the competitor market bids on revenue, so they are expensive AND unprofitable.");

// ============ 2. end-to-end flow
add("Flow", "2. End-to-end flow (high level)", (s) => {
  title(s, "End-to-end flow: offline training, online decisioning", "Everything runs on one machine; models are trained offline and served from GPU memory");
  s.addText("OFFLINE  scripts/run_pipeline.py  (~" + Math.round(PS.total_seconds) + " s)", { x: 0.6, y: 1.55, w: 8, h: 0.3, fontFace: BF, fontSize: 13, bold: true, color: TEAL, margin: 0, isTextBox: true });
  const off = [["1 Data", "catalog, users,\n250k RTB events", TEAL], ["2 Features", "net margin, halo,\nbehaviour (44)", TEAL], ["3 Retrieval", "Two-Tower\nTop-50 + filters", BLUE], ["4 Ranking", "ESMM-PLE + XGBoost\n4 tasks", BLUE], ["5 Shading", "censored win-rate\nmodel", AMBER], ["6 Evaluation", "metrics + auction\nreplay", RED]];
  off.forEach((o, i) => {
    const x = 0.6 + i * 2.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.9, w: 1.8, h: 1.35, fill: { color: o[2] }, line: { color: o[2] }, rectRadius: 0.08, objectName: "offline stage " + o[0] });
    s.addText([{ text: o[0], options: { bold: true, fontSize: 16, breakLine: true } }, { text: o[1], options: { fontSize: 12 } }], { x: x + 0.05, y: 1.95, w: 1.7, h: 1.25, fontFace: BF, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    if (i < off.length - 1) s.addText(">", { x: x + 1.78, y: 2.3, w: 0.3, h: 0.5, fontFace: HF, fontSize: 22, bold: true, color: GRAY, align: "center", margin: 0, isTextBox: true });
  });
  s.addText("artifacts: .pt weights, XGBoost JSON, scaler, bid_shader.json, metrics, plots", { x: 0.6, y: 3.3, w: 11, h: 0.3, fontFace: BF, fontSize: 12, italic: true, color: MUTED, margin: 0, isTextBox: true });
  s.addText("ONLINE  POST /api/v1/bid  (p50 " + LP.p50_ms.toFixed(1) + " ms)", { x: 0.6, y: 3.85, w: 8, h: 0.3, fontFace: BF, fontSize: 13, bold: true, color: TEAL, margin: 0, isTextBox: true });
  const on = [["Bid request", "user, floor CPM,\ntarget POAS, strategy", GRAY], ["Retrieve", "user tower x SKU\nembeddings, filters", BLUE], ["Score", "pCTR, pCVR,\npReturn, margin", BLUE], ["Max CPM + shade", "EP x 1000 / POAS,\nargmax surplus", AMBER], ["Decision", "BID / NO_BID,\ncarousel, latency", TEAL]];
  on.forEach((o, i) => {
    const x = 0.6 + i * 2.45;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.2, w: 2.15, h: 1.35, fill: { color: o[2] }, line: { color: o[2] }, rectRadius: 0.08, objectName: "online stage " + o[0] });
    s.addText([{ text: o[0], options: { bold: true, fontSize: 16, breakLine: true } }, { text: o[1], options: { fontSize: 12 } }], { x: x + 0.05, y: 4.25, w: 2.05, h: 1.25, fontFace: BF, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    if (i < on.length - 1) s.addText(">", { x: x + 2.13, y: 4.6, w: 0.35, h: 0.5, fontFace: HF, fontSize: 22, bold: true, color: GRAY, align: "center", margin: 0, isTextBox: true });
  });
  s.addText("Side channel: POST /api/v1/feed/enrich turns the catalog into margin tiers and normalised value multipliers for Meta CAPI / Google Enhanced Conversions - raw COGS never leaves.", { x: 0.6, y: 5.85, w: 12.1, h: 0.8, fontFace: BF, fontSize: 15, color: INK, margin: 0, isTextBox: true });
}, true, "Offline produces artifacts; online loads them once and answers a bid in single-digit milliseconds.");

add("Flow", "Documentation map", (s) => {
  title(s, "Documentation at a glance", "Where each piece of the system is documented");
  const rows = [
    ["README.md", "Architecture (Mermaid), equations, setup, GPU check, curl samples, results, caveats, screenshots"],
    ["config/config.yaml", "Seeds, data sizes, margin floors, POAS / ROAS targets, model hyper-parameters, CUDA flags, SLA"],
    ["src/ (8 packages)", "utils, data, features, retrieval, models, evaluation, api, ui - one module per stage"],
    ["scripts/run_pipeline.py", "Single command: data -> features -> viz -> train -> evaluate -> artifacts in output/"],
    ["scripts/capture_screenshots.py", "Headless Playwright: launches Flask + Streamlit, checks console / HTTP errors, saves PNGs"],
    ["tests/test_e2e.py", "21 tests: unit-economics math, ESMM identity, GPU tensors, filters, shader invariants, every endpoint"],
    ["/apidocs (Swagger)", "Interactive OpenAPI docs for /health, /bid, /feed/enrich, /metrics, /personas, /simulate/budget"],
    ["output/", "models, plots, features, metrics (JSON/CSV), screenshots, logs (GPU telemetry, API traces)"],
  ];
  table(s, ["Artifact", "What it covers"], rows, 0.6, 1.65, 12.1, [3.3, 8.8], 14, 0.58, { boldFirst: true });
}, true, "Everything is reproducible with fixed seeds (42).");

const stageSlide = (num, name, sub, metricsFn, leftFn) => (s) => {
  title(s, `Stage ${num}: ${name}`, sub);
  metricsFn(s); leftFn(s);
};

add("Flow", "Stage 1: Data", stageSlide(1, "Synthetic e-commerce and RTB data", "50,000 users, 5,000 SKUs, 250,000 impression-click-purchase-return events with a first-price bid log", (s) => {
  const d = PS.data;
  [["250,000", "events (70/10/20 time split)"], [pct(d.ctr, 2), "click-through rate"], [pct(d.cvr_given_click), "purchase rate given click"], [pct(d.return_rate), "return rate"], [`${(d.trap_mean_net_margin_pct * 100).toFixed(0)}% / ${(d.gem_mean_net_margin_pct * 100).toFixed(0)}%`, "trap vs gem net margin"]].forEach((m, i) => stat(s, 0.6 + i * 2.45, 1.6, 2.3, 1.2, m[0], m[1], TEAL, "s1"));
}, (s) => {
  card(s, 0.6, 3.1, 6.0, 3.7, "Example 1: purchase on a Revenue Trap", "Electronics SKU 827: price $787.72, COGS $584.52, shipping $43.07, base return rate 16.4%.\n\nThe shopper clicked and bought on mobile (ex_beta, floor 12.46). Realised net basket margin: $160.13 on a $788 sale.", RED, 14);
  card(s, 6.8, 3.1, 5.95, 3.7, "Example 2: purchase on a Profit Gem", "Luxury Goods SKU 2771 (private-label leather): price $562.80, COGS $204.14, shipping $13.59, return rate 5.7%.\n\nSame funnel, mobile on ex_gamma. Realised net basket margin: $345.07 - more than twice the trap's profit on a cheaper item.", TEAL, 14);
}), true);

add("Flow", "Stage 2: Features", stageSlide(2, "Feature engineering: unit economics and halo value", "Net SKU margin = price - COGS - shipping - price x pReturn;  Expected basket margin = net SKU margin + halo profit", (s) => {
  [[String(FM.feature_cols.length), "model features"], ["175k / 25k / 50k", "train / val / test rows"], [String(D.traps), "Revenue Traps flagged"], [pct(D.fail_floor), "SKUs below the 3% margin floor"], [String(D.rescued), "loss-leaders made positive by halo"]].forEach((m, i) => stat(s, 0.6 + i * 2.45, 1.6, 2.3, 1.2, m[0], m[1], TEAL, "s2"));
}, (s) => {
  const rows = [["Retail price", "$798.24", "$187.16", "$15.08"], ["- COGS", "-$600.26", "-$67.80", "-$14.29"], ["- Shipping", "-$44.25", "-$5.46", "-$5.11"], ["- Price x return rate", "-$125.72", "-$14.62", "-$1.01"], [{ text: "= Net SKU margin", options: { bold: true } }, "$28.01", "$99.28", "-$5.33"], ["+ Halo profit", "$3.54", "$2.94", "$38.62"], [{ text: "= Expected basket margin", options: { bold: true } }, "$31.55", "$102.22", "$33.29"], ["Net margin %", "3.5%", "53.0%", "-35.3%"], ["custom_label_0 tier", "bronze", "platinum", "loss_or_thin"]];
  table(s, ["Step", "Example 1: Revenue Trap", "Example 2: Profit Gem", "Example 3: Loss-leader"], rows, 0.6, 3.05, 12.1, [3.4, 2.9, 2.9, 2.9], 13, 0.34);
  s.addText("The loss-leader loses $5 on its own but its cross-sell halo (+$38.62) makes the basket profitable - the reason the model predicts basket margin, not SKU margin.", { x: 0.6, y: 6.55, w: 12.1, h: 0.45, fontFace: BF, fontSize: 13, italic: true, color: MUTED, margin: 0, isTextBox: true });
}), true);

add("Flow", "Stage 3: Retrieval", stageSlide(3, "GPU Two-Tower retrieval with business filters", "User tower and SKU tower embed into one space; Top-50 by cosine similarity on CUDA, then in-stock and margin-floor filters", (s) => {
  [[pct(RM["recall@50_unfiltered"]), "recall@50 unfiltered"], [pct(RM["recall@50_filtered"]), "recall@50 with filters"], [pct(RM["random_recall@k"]), "random baseline"], [`${(RM.n_pass_filters / 1000).toFixed(1)}k / 5k`, "SKUs pass filters"], [PS.timings_seconds["3_two_tower_retrieval"].toFixed(1) + " s", "training time (torch-cuda)"]].forEach((m, i) => stat(s, 0.6 + i * 2.45, 1.6, 2.3, 1.2, m[0], m[1], BLUE, "s3"));
}, (s) => {
  const ba = SC.bargain_hunter, fr = SC.frequent_returner;
  card(s, 0.6, 3.1, 6.0, 3.7, "Example A: Bargain Hunter", `Top-50 unfiltered contains ${ba.dropped} SKUs that fail the filters (loss-leaders with margins near -57%). 50 clean candidates are returned instead - mostly Accessories priced $33-$140 with 31-42% net margin.\n\nThis persona is where the margin floor does the most work.`, BLUE, 14);
  card(s, 6.8, 3.1, 5.95, 3.7, "Example B: Frequent Returner", `Only ${fr.dropped} of the unfiltered top-50 are dropped (standard Electronics at ~0% margin). Candidates are Electronics priced $68-$143 with 13-21% margin.\n\nRecall is modest (${pct(RM["recall@50_filtered"])} vs 1.0% random) because 30% of impressions are exploratory by construction.`, BLUE, 14);
}), true);

add("Flow", "Stage 4: Ranking", stageSlide(4, "Multi-task ESMM-PLE ranking", "pCTR, pCVR, pCTCVR = pCTR x pCVR, pReturn and basket margin from one CUDA forward pass; XGBoost (GPU) benchmarks the same tasks", (s) => {
  [[E.ctcvr.auc.toFixed(3), "pCTCVR AUC (ESMM)"], [E.ctr.auc.toFixed(3), "pCTR AUC"], [E.return.auc.toFixed(3), "pReturn AUC"], ["$" + E.margin.mae.toFixed(1), "margin MAE (static formula $" + E.margin.static_formula_mae.toFixed(1) + ")"], [E.ctcvr.ece.toFixed(4), "pCTCVR calibration (ECE)"]].forEach((m, i) => stat(s, 0.6 + i * 2.45, 1.6, 2.3, 1.2, m[0], m[1], BLUE, "s4"));
}, (s) => {
  const ba = SC.bargain_hunter, fr = SC.frequent_returner;
  card(s, 0.6, 3.1, 6.0, 3.7, "Example A: Bargain Hunter", `Standard ranks by pCTCVR x price; profit-aware by pCTCVR x margin. Top-3 overlap: ${ba.overlap}/3.\n\nLead SKU 3187 ($108, pCTR 8.4%, pCVR 19.2%, pReturn 9.8%) has margin $48.66 and expected profit $0.78 per impression under both rankers - the 2nd and 3rd picks differ.`, BLUE, 14);
  card(s, 6.8, 3.1, 5.95, 3.7, "Example B: Frequent Returner", `Top-3 overlap: ${fr.overlap}/3. Lead SKU 2570 (Luxury, $152) carries a pReturn of 24.6% - the persona returns 2.6x more - yet its margin ($66.74) still wins.\n\nThe returner's 2nd/3rd picks switch to SKUs 1929 and 2156 with higher net margin ($66-$80) and lower return risk.`, BLUE, 14);
}), true);

add("Flow", "Stage 5: Bid shading", stageSlide(5, "POAS max CPM and first-price bid shading", "Max CPM = Expected Profit x 1000 / Target POAS;  shaded bid = argmax over [floor, Max CPM] of (profit value - bid) x P(win)", (s) => {
  [[SH.sigma.toFixed(2), "win-rate sigma (log scale)"], [fmt(SH.fit_info.n), "auctions used for the fit"], [pct(SH.fit_info.censored_frac), "won (censored) share"], [(PB.ad_spend / PC.ad_spend * 100 - 100).toFixed(0) + "%", "spend vs bidding at max CPM"], [`${PB.POAS.toFixed(2)} vs ${PC.POAS.toFixed(2)}`, "POAS shaded vs unshaded"]].forEach((m, i) => stat(s, 0.6 + i * 2.45, 1.6, 2.3, 1.2, m[0], m[1], AMBER, "s5"));
}, (s) => {
  const ba = SC.bargain_hunter, fr = SC.frequent_returner;
  card(s, 0.6, 3.1, 3.6, 3.7, "Example A: Bargain Hunter", `Expected profit $0.78 per impression -> max CPM $${ba.profit.max.toFixed(0)}.\n\nShaded bid: $${ba.profit.bid.toFixed(0)} with a ${pct(ba.profit.win, 0)} win probability. Standard bids $${ba.standard.bid.toFixed(0)} (${pct(ba.standard.win, 0)} win).`, AMBER, 14);
  card(s, 4.4, 3.1, 3.6, 3.7, "Example B: Frequent Returner", `Expected profit $0.99 per impression -> max CPM $${fr.profit.max.toFixed(0)}.\n\nShaded bid: $${fr.profit.bid.toFixed(0)} at ${pct(fr.profit.win, 0)} win. Standard bids $${fr.standard.bid.toFixed(0)}.`, AMBER, 14);
  picture(s, "bid_shading_curves.png", 8.2, 3.1, 4.6, 3.7, "bid shading curves");
}), true);

add("Flow", "Stage 6: Decision and replay", stageSlide(6, "BID / NO_BID decision and counterfactual replay", "Per-request decisions for both policies, then the same logic replayed on 20,000 held-out auctions", (s) => {
  [[usd(PA.net_profit), "net profit, Standard (A)"], [usd(PB.net_profit), "net profit, Profit-aware (B)"], [`${PA.POAS.toFixed(2)} -> ${PB.POAS.toFixed(2)}`, "POAS"], [`+$${(LIFT.net_profit_delta_ci95[0] / 1000).toFixed(1)}k..${(LIFT.net_profit_delta_ci95[1] / 1000).toFixed(1)}k`, "95% CI of B - A net profit"], [LIFT.return_writeoff_change_pct.toFixed(0) + "%", "return write-offs"]].forEach((m, i) => stat(s, 0.6 + i * 2.45, 1.6, 2.3, 1.2, m[0], m[1], TEAL, "s6"));
}, (s) => {
  const rows = [["Bargain Hunter", `BID @ $${SC.bargain_hunter.standard.bid.toFixed(0)} (win ${pct(SC.bargain_hunter.standard.win, 0)})`, `BID @ $${SC.bargain_hunter.profit.bid.toFixed(0)} (win ${pct(SC.bargain_hunter.profit.win, 0)})`, "-63% bid, same lead SKU"], ["Frequent Returner", `BID @ $${SC.frequent_returner.standard.bid.toFixed(0)} (win ${pct(SC.frequent_returner.standard.win, 0)})`, `BID @ $${SC.frequent_returner.profit.bid.toFixed(0)} (win ${pct(SC.frequent_returner.profit.win, 0)})`, "-63% bid, 1/3 top-3 overlap"], ["General shopper", `BID @ $${SC.general.standard.bid.toFixed(0)}`, `BID @ $${SC.general.profit.bid.toFixed(0)}`, "-55% bid"], ["Frequent Returner, floor $400", "NO_BID", "NO_BID", "floor above both values"]];
  table(s, ["Example", "Standard ROAS DPA", "Profit-aware DPA", "Difference"], rows, 0.6, 3.05, 12.1, [3.2, 3.1, 3.1, 2.7], 13, 0.38);
  const pol = [["A. Standard ROAS DPA", PA], ["B. Profit-aware + shading", PB], ["C. Margin rank, no shading", PC]].map(([n, p]) => [n, usd(p.ad_spend), usd(p.gross_revenue), usd(p.return_write_offs), usd(p.net_profit), p.POAS.toFixed(2)]);
  table(s, ["Replay policy", "Ad spend", "Gross revenue", "Return write-offs", "Net profit", "POAS"], pol, 0.6, 5.3, 12.1, [3.4, 1.7, 1.9, 2.1, 1.6, 1.4], 13, 0.34);
}), true);

add("Flow", "Stage 7: Feed enrichment", stageSlide(7, "Walled-garden feed enrichment", "Meta CAPI and Google Enhanced Conversions receive margin tiers and normalised multipliers - never COGS", (s) => {
  [["5", "margin tiers (platinum .. loss_or_thin)"], ["HMAC", "keyed SKU ids + signatures"], ["0", "raw COGS values in responses (tested)"], ["index 100", "feed-median basket margin"], ["max 3.0x", "value multiplier cap"]].forEach((m, i) => stat(s, 0.6 + i * 2.45, 1.6, 2.3, 1.2, m[0], m[1], TEAL, "s7"));
}, (s) => {
  card(s, 0.6, 3.1, 6.0, 3.7, "Example 1: Meta CAPI", "Three SKUs (trap, gem, loss-leader) -> tiers bronze / platinum / loss_or_thin.\n\nPayload carries content_ids = [hashed_sku_id], currency, value = multiplier x 100 and custom_label_0 = tier. The buyer's value-based bidding now learns that gems are worth more than traps.", TEAL, 14);
  card(s, 6.8, 3.1, 5.95, 3.7, "Example 2: Google Enhanced Conversions", "Same SKUs -> conversion_action = purchase, conversion_value = multiplier x 100, item_id = hashed SKU id, custom_label_0 = tier.\n\nA signature over (hash, multiplier, tier) lets the platform verify the value was not tampered with.", TEAL, 14);
}), true);

// ============ 3. models
add("Models", "3. Models and comparison", (s) => {
  title(s, "Every model in the flow", "Seven components, from the data generator to the policies we compare");
  const rows = [
    ["Latent truth model", "Data", "NumPy generator (calibrated logits)", "Creates clicks, purchases, returns and market prices; kept as ground truth for the replay"],
    ["Unit-economics formulas", "Features", "Closed form", "Net SKU margin and halo profit; the static margin baseline"],
    ["Two-Tower retriever", "Retrieval", "PyTorch CUDA, in-batch softmax", `Top-50 candidates; recall@50 ${pct(RM["recall@50_filtered"])} (filtered)`],
    ["ESMM-PLE ranker", "Ranking", "PyTorch CUDA, bf16 AMP", `4 heads in one pass; pCTCVR AUC ${E.ctcvr.auc.toFixed(3)}`],
    ["XGBoost (4 boosters)", "Ranking", "XGBoost hist, device=cuda", `Benchmark; pCTCVR AUC ${X.ctcvr.auc.toFixed(3)}`],
    ["Win-rate model", "Shading", "Censored log-normal, LBFGS", `Fits P(win | bid); sigma ${SH.sigma.toFixed(2)}`],
    ["Bidding policies A / B / C", "Decision", "Rules on model outputs", `Net profit ${usd(PA.net_profit)} / ${usd(PB.net_profit)} / ${usd(PC.net_profit)}`],
  ];
  table(s, ["Model", "Stage", "Technology", "Role and headline"], rows, 0.6, 1.65, 12.1, [2.6, 1.2, 3.1, 5.2], 13, 0.62, { boldFirst: true });
}, true, "ESMM-PLE is the serving ranker; XGBoost is the benchmark; the win-rate model is what makes shading possible.");

add("Models", "Model comparison: retrieval and ranking", (s) => {
  title(s, "Model comparison across the flow: retrieval and ranking", "Test split, 50,000 held-out impressions (521 purchases for the return and margin tasks)");
  const rows = [
    ["Retrieval", "Recall@50 (filtered)", "Random 1.0%", `Two-Tower ${pct(RM["recall@50_filtered"])}`, "-", "Two-Tower (3.7x random)"],
    ["Ranking: click", "pCTR AUC", "-", E.ctr.auc.toFixed(3), X.ctr.auc.toFixed(3), "XGBoost (+0.009)"],
    ["Ranking: purchase", "pCTCVR AUC", "-", E.ctcvr.auc.toFixed(3), X.ctcvr.auc.toFixed(3), "XGBoost (+0.007)"],
    ["Ranking: purchase", "pCTCVR LogLoss", "-", E.ctcvr.logloss.toFixed(4), X.ctcvr.logloss.toFixed(4), "tie"],
    ["Ranking: calibration", "pCTCVR ECE", "-", E.ctcvr.ece.toFixed(4), X.ctcvr.ece.toFixed(4), "tie"],
    ["Ranking: returns", "pReturn AUC", "-", E.return.auc.toFixed(3), X.return.auc.toFixed(3), "ESMM (+0.002)"],
    ["Ranking: margin", "MAE $ (static formula " + E.margin.static_formula_mae.toFixed(1) + ")", E.margin.static_formula_mae.toFixed(1), E.margin.mae.toFixed(1), X.margin.mae.toFixed(1), "ESMM (-17% vs XGB)"],
    ["Truth agreement", "corr(pCTCVR, true)", "-", E.vs_truth.corr_ctcvr.toFixed(3), X.vs_truth.corr_ctcvr.toFixed(3), "XGBoost"],
  ];
  table(s, ["Stage", "Metric", "Baseline", "ESMM-PLE / Two-Tower", "XGBoost", "Winner"], rows, 0.6, 1.65, 12.1, [1.9, 3.0, 1.3, 2.4, 1.4, 2.1], 13, 0.45);
  s.addText("Why ESMM-PLE serves: one forward pass produces all four heads (GPU latency matters), it trains on the entire impression space, and its margin head beats XGBoost on dollars. XGBoost is slightly better at ranking clicks and purchases, so it stays as the benchmark and a future ensemble member.", { x: 0.6, y: 5.95, w: 12.1, h: 0.95, fontFace: BF, fontSize: 14, color: INK, margin: 0, isTextBox: true });
}, true, "Be honest: XGBoost wins two ranking AUCs by under 0.01; ESMM wins margin accuracy and serving simplicity.");

add("Models", "Model comparison chart", (s) => {
  title(s, "ESMM-PLE vs XGBoost: AUC by task", "Higher is better; both models trained on the same 175k rows and evaluated on the same 50k held-out impressions");
  s.addChart(pres.charts.BAR, [
    { name: "ESMM-PLE (CUDA)", labels: ["pCTR", "pCTCVR", "pReturn"], values: [E.ctr.auc, E.ctcvr.auc, E.return.auc] },
    { name: "XGBoost (GPU)", labels: ["pCTR", "pCTCVR", "pReturn"], values: [X.ctr.auc, X.ctcvr.auc, X.return.auc] },
  ], chartBase({ x: 0.6, y: 1.6, w: 7.4, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [TEAL, AMBER], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0.6, valAxisMaxVal: 0.9, valAxisLabelFormatCode: "0.0", showTitle: true, title: "Test AUC", titleFontFace: HF, titleFontSize: 16, titleColor: INK }));
  card(s, 8.3, 1.7, 4.45, 2.4, "Margin head (MAE, $)", `ESMM-PLE $${E.margin.mae.toFixed(1)}  |  XGBoost $${X.margin.mae.toFixed(1)}  |  static formula $${E.margin.static_formula_mae.toFixed(1)}.\nThe ESMM residual head beats the static formula by ${((1 - E.margin.mae / E.margin.static_formula_mae) * 100).toFixed(0)}%; XGBoost does not.`, BLUE, 14);
  card(s, 8.3, 4.3, 4.45, 2.4, "Reading the gap", "AUC differences are 0.002-0.009 - small for 50k impressions with 521 purchases. The decision between them is serving cost and margin accuracy, not ranking quality.", AMBER, 14);
}, false);

add("Models", "Policy comparison across the flow", (s) => {
  title(s, "Decision policies compared", "20,000 held-out auctions, target POAS 3, ROAS target 4; expected-value outcomes against ground truth");
  s.addChart(pres.charts.BAR, [
    { name: "A. Standard ROAS DPA", labels: ["Ad spend", "Gross revenue", "Return write-offs", "Net profit"], values: [PA.ad_spend, PA.gross_revenue, PA.return_write_offs, PA.net_profit] },
    { name: "B. Profit-aware + shading", labels: ["Ad spend", "Gross revenue", "Return write-offs", "Net profit"], values: [PB.ad_spend, PB.gross_revenue, PB.return_write_offs, PB.net_profit] },
    { name: "C. Margin rank, no shading", labels: ["Ad spend", "Gross revenue", "Return write-offs", "Net profit"], values: [PC.ad_spend, PC.gross_revenue, PC.return_write_offs, PC.net_profit] },
  ], chartBase({ x: 0.6, y: 1.6, w: 7.6, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [GRAY, TEAL, AMBER], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", valAxisLabelFormatCode: "#,##0", showTitle: true, title: "US dollars", titleFontFace: HF, titleFontSize: 16, titleColor: INK }));
  const rows = [["POAS", PA.POAS.toFixed(2), PB.POAS.toFixed(2), PC.POAS.toFixed(2)], ["ROAS", PA.ROAS.toFixed(2), PB.ROAS.toFixed(2), PC.ROAS.toFixed(2)], ["Wins", fmt(PA.wins), fmt(PB.wins), fmt(PC.wins)], ["Avg paid CPM", usd(PA.avg_paid_cpm), usd(PB.avg_paid_cpm), usd(PC.avg_paid_cpm)]];
  table(s, ["", "A", "B", "C"], rows, 8.5, 1.75, 4.25, [1.6, 0.85, 0.9, 0.9], 13, 0.4);
  card(s, 8.5, 3.9, 4.25, 2.85, "Shading, honestly", `Shading (B vs C) cuts spend ${(100 - PB.ad_spend / PC.ad_spend * 100).toFixed(0)}% and lifts POAS, but net profit is ${(100 - PB.net_profit / PC.net_profit * 100).toFixed(0)}% lower than bidding at the max CPM: the win-rate model is noisy (sigma ${SH.sigma.toFixed(2)}). Use shading for efficiency, not as a profit maximiser, on this data.`, AMBER, 13);
}, true);

add("Models", "Where the profit comes from", (s) => {
  title(s, "Net profit by SKU segment and policy", "From the 20,000-auction replay; policy A has no margin floor, B and C exclude SKUs below 3% net margin");
  const segs = ["profit_gem", "standard", "revenue_trap", "loss_leader"];
  const v = (pol, seg) => { const r = D.sim_by_archetype.find((x) => x.policy === pol && x.archetype === seg); return r ? r.net : 0; };
  s.addChart(pres.charts.BAR, [["A_standard_roas", "A. Standard ROAS DPA", GRAY], ["B_profit_aware", "B. Profit-aware + shading", TEAL]].map(([p, n]) => ({ name: n, labels: segs.map((x) => x.replace("_", " ")), values: segs.map((x) => v(p, x)) })),
    chartBase({ x: 0.6, y: 1.6, w: 7.6, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [GRAY, TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", valAxisLabelFormatCode: "#,##0", showTitle: true, title: "Net profit after ad spend (US dollars)", titleFontFace: HF, titleFontSize: 16, titleColor: INK }));
  const tA = D.sim_by_archetype.find((r) => r.policy === "A_standard_roas" && r.archetype === "revenue_trap");
  const ll = D.sim_by_archetype.find((r) => r.policy === "A_standard_roas" && r.archetype === "loss_leader");
  bullets(s, [
    [{ text: "Revenue Traps: ", options: { bold: true } }, { text: `A loses ${usd(-tA.net)}; B nearly avoids them (${usd(v("B_profit_aware", "revenue_trap"))}).` }],
    [{ text: "Profit Gems: ", options: { bold: true } }, { text: `B earns ${usd(v("B_profit_aware", "profit_gem"))} vs ${usd(v("A_standard_roas", "profit_gem"))} for A.` }],
    [{ text: "Standard SKUs: ", options: { bold: true } }, { text: `A loses ${usd(-v("A_standard_roas", "standard"))}, B makes ${usd(v("B_profit_aware", "standard"))}.` }],
    [{ text: "Trade-off: ", options: { bold: true } }, { text: `the 3% margin floor excludes loss-leaders; A earned ${usd(ll.net)} from them via halo. A halo-aware floor is a next step.` }],
  ], 8.5, 1.8, 4.3, 5, 14);
}, false);

// ============ 4. overall metrics
add("Metrics", "4. Overall metrics", (s) => {
  title(s, "Overall metrics scorecard", "Model quality, business impact and serving performance from the last pipeline run");
  s.addText("Model quality (test)", { x: 0.6, y: 1.55, w: 4, h: 0.35, fontFace: HF, fontSize: 16, bold: true, color: TEAL, margin: 0, isTextBox: true });
  table(s, ["Metric", "ESMM", "XGB"], [["pCTR AUC", E.ctr.auc.toFixed(3), X.ctr.auc.toFixed(3)], ["pCTCVR AUC", E.ctcvr.auc.toFixed(3), X.ctcvr.auc.toFixed(3)], ["pReturn AUC", E.return.auc.toFixed(3), X.return.auc.toFixed(3)], ["Margin MAE $", E.margin.mae.toFixed(1), X.margin.mae.toFixed(1)], ["pCTCVR ECE", E.ctcvr.ece.toFixed(4), X.ctcvr.ece.toFixed(4)], ["Recall@50", pct(RM["recall@50_filtered"]), "-"]], 0.6, 1.95, 3.9, [1.9, 1.0, 1.0], 13, 0.4);
  s.addText("Business impact (replay)", { x: 4.8, y: 1.55, w: 4, h: 0.35, fontFace: HF, fontSize: 16, bold: true, color: TEAL, margin: 0, isTextBox: true });
  table(s, ["Metric", "A", "B"], [["Net profit", usd(PA.net_profit), usd(PB.net_profit)], ["POAS", PA.POAS.toFixed(2), PB.POAS.toFixed(2)], ["ROAS", PA.ROAS.toFixed(2), PB.ROAS.toFixed(2)], ["Ad spend", usd(PA.ad_spend), usd(PB.ad_spend)], ["Write-offs", usd(PA.return_write_offs), usd(PB.return_write_offs)], ["Revenue", usd(PA.gross_revenue), usd(PB.gross_revenue)]], 4.8, 1.95, 3.9, [1.5, 1.2, 1.2], 13, 0.4);
  s.addText("Serving (bid request)", { x: 9.0, y: 1.55, w: 4, h: 0.35, fontFace: HF, fontSize: 16, bold: true, color: TEAL, margin: 0, isTextBox: true });
  table(s, ["ms", "profit", "standard"], [["p50", LP.p50_ms.toFixed(1), LS.p50_ms.toFixed(1)], ["p95", LP.p95_ms.toFixed(1), LS.p95_ms.toFixed(1)], ["p99", LP.p99_ms.toFixed(1), LS.p99_ms.toFixed(1)], ["SLA <15", pct(LP.sla_met_frac, 0), pct(LS.sla_met_frac, 0)]], 9.0, 1.95, 3.75, [1.2, 1.25, 1.3], 13, 0.4);
  stat(s, 0.6, 5.0, 2.9, 1.6, "+" + Math.round(LIFT.net_profit_lift_pct) + "%", "net profit lift (B vs A)", TEAL);
  stat(s, 3.7, 5.0, 2.9, 1.6, usd(LIFT.net_profit_delta_ci95[0]) + "+", "lower 95% bound of the profit gain", TEAL);
  stat(s, 6.8, 5.0, 2.9, 1.6, LIFT.ad_spend_change_pct.toFixed(0) + "%", "ad spend", AMBER);
  stat(s, 9.9, 5.0, 2.8, 1.6, PS.total_seconds.toFixed(0) + " s", "full pipeline on RTX 3090", BLUE);
}, true);

add("Metrics", "Flow-level metrics", (s) => {
  title(s, "Flow-level metrics: runtime and stage KPIs", "Per-stage wall-clock time of the pipeline and the headline KPI each stage is judged on");
  const t = PS.timings_seconds; const names = { "1_data_generation": "Data", "2_feature_engineering": "Features", "3_two_tower_retrieval": "Retrieval", "4_esmm_ple_training": "ESMM-PLE", "5_xgboost_gpu_baseline": "XGBoost", "6_feature_visualisation": "Visuals", "7_bid_shader_fit": "Shader fit", "8_evaluation": "Evaluation + replay", "9_latency_benchmark": "Latency bench" };
  const keys = Object.keys(t);
  s.addChart(pres.charts.BAR, [{ name: "seconds", labels: keys.map((k) => names[k] || k), values: keys.map((k) => t[k]) }], chartBase({ x: 0.6, y: 1.6, w: 6.2, h: 5.2, barDir: "bar", chartColors: [TEAL], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisLabelFormatCode: "0", catAxisOrientation: "maxMin", showTitle: true, title: "Stage runtime (seconds)", titleFontFace: HF, titleFontSize: 16, titleColor: INK }));
  const rows = [["1 Data", "CTR / CVR / return", `${pct(PS.data.ctr, 2)} / ${pct(PS.data.cvr_given_click)} / ${pct(PS.data.return_rate)}`], ["2 Features", "traps / halo-rescued", `${D.traps} / ${D.rescued}`], ["3 Retrieval", "recall@50 (filtered)", pct(RM["recall@50_filtered"])], ["4 Ranking", "pCTCVR AUC / MAE $", `${E.ctcvr.auc.toFixed(3)} / ${E.margin.mae.toFixed(1)}`], ["5 Shading", "sigma / spend vs max-CPM", `${SH.sigma.toFixed(2)} / ${(PB.ad_spend / PC.ad_spend * 100 - 100).toFixed(0)}%`], ["6 Decision", "POAS A -> B", `${PA.POAS.toFixed(2)} -> ${PB.POAS.toFixed(2)}`], ["Serving", "p50 / p95 ms", `${LP.p50_ms.toFixed(1)} / ${LP.p95_ms.toFixed(1)}`]];
  table(s, ["Stage", "KPI", "Value"], rows, 7.1, 1.7, 5.65, [1.4, 2.35, 1.9], 13, 0.52, { boldFirst: true });
}, false);

add("Metrics", "Latency and runtime", (s) => {
  title(s, "Serving latency against the 15 ms SLA", "300 bid requests per strategy, four personas, CUDA synchronised timers, fresh process");
  s.addChart(pres.charts.BAR, [{ name: "Profit-aware", labels: ["p50", "p95", "p99"], values: [LP.p50_ms, LP.p95_ms, LP.p99_ms] }, { name: "Standard ROAS", labels: ["p50", "p95", "p99"], values: [LS.p50_ms, LS.p95_ms, LS.p99_ms] }], chartBase({ x: 0.6, y: 1.6, w: 6.6, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [TEAL, GRAY], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 16, valAxisLabelFormatCode: "0", showTitle: true, title: "Latency (ms); SLA = 15 ms", titleFontFace: HF, titleFontSize: 16, titleColor: INK }));
  stat(s, 7.5, 1.7, 2.5, 1.5, LP.p50_ms.toFixed(1) + " ms", "median bid latency", TEAL);
  stat(s, 10.2, 1.7, 2.55, 1.5, pct(LP.sla_met_frac, 0), "requests under 15 ms", TEAL);
  bullets(s, ["Latency covers retrieval (~1 ms), feature assembly + ESMM scoring (~3-5 ms) and shading (~1 ms).", "Features are assembled with a pandas-free numpy path; pandas took the same step from ~9 ms to ~3 ms.", "Timings vary with machine load: earlier runs measured p50 ~6 ms on the same GPU."], 7.5, 3.55, 5.25, 3.2, 14);
}, false);

// ============ 5. scenarios
add("Scenarios", "5. Scenario story", (s) => {
  s.background = { color: DEEP };
  s.addText("A day with the bidding desk", { x: 0.8, y: 1.0, w: 11.5, h: 1.0, fontFace: HF, fontSize: 40, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("Ten scenarios told with the Streamlit dashboard screenshots in output/screenshots/", { x: 0.8, y: 2.0, w: 11.5, h: 0.5, fontFace: BF, fontSize: 20, color: "CFE5DF", margin: 0, isTextBox: true });
  const items = ["1  Open the control room", "2  High-intent luxury buyer", "3  Bargain hunter", "4  Frequent returner", "5  Why shade the bid", "6  Audit the catalog for traps", "7  Can we trust the models?", "8  Feed the walled gardens", "9  Plan a $100k budget", "10 Guardrails: floors and POAS"];
  items.forEach((t, i) => s.addText(t, { x: 0.8 + (i % 2) * 6, y: 3.0 + Math.floor(i / 2) * 0.68, w: 5.6, h: 0.55, fontFace: BF, fontSize: 18, color: WHITE, margin: 0, isTextBox: true }));
}, true);

const scen = (n, ttl, sub, img, imgBox, bullets_, statsArr) => (s) => {
  title(s, `Scenario ${n}: ${ttl}`, sub);
  picture(s, img, imgBox[0], imgBox[1], imgBox[2], imgBox[3], `Streamlit screenshot - ${ttl}`);
  const x = imgBox[0] + imgBox[2] + 0.3, w = 12.75 - x;
  (statsArr || []).forEach((st, i) => stat(s, x, 1.65 + i * 1.3, w, 1.15, st[0], st[1], st[2] || TEAL, "scn"));
  bullets(s, bullets_, x, 1.65 + (statsArr || []).length * 1.3, w, 6.8 - (1.65 + (statsArr || []).length * 1.3), 14);
};
add("Scenarios", "Scenario 1: Control room", scen(1, "open the control room", "Streamlit tab 0 - End-to-End Flow", "e2e_top.png", [0.6, 1.6, 8.0, 5.3],
  ["Overall KPIs and the seven-stage strip load from the last pipeline run.", "Two persona pickers drive the live examples in stages 3-6.", "Every stage below carries its own metrics and two examples."], [["+403%", "net profit vs Standard DPA"], ["1.12 -> 2.56", "POAS"]]));
add("Scenarios", "Scenario 2: Luxury buyer", scen(2, "high-intent luxury buyer", "Streamlit tab 1 - Live RTB Bid Simulator, floor $8, target POAS 3", "t1_lux.png", [0.6, 1.6, 8.0, 5.3],
  ["Interests align: both policies lead with SKU 2910, a $706 private-label leather Profit Gem (net margin $398, $19.13 expected profit per impression).", "Both bid the $2,000 CPM cap at 45% win; profit-aware max CPM is $6,375 - the cap binds, a configuration to raise for luxury.", "Carousel 2/3 differ: profit-aware picks SKUs 2774 and 2768 over standard's 3028 (higher expected profit)."], [["$19.13", "expected profit / impression"], ["2 of 3", "carousel overlap"]]));
add("Scenarios", "Scenario 3: Bargain hunter", scen(3, "bargain hunter", "Streamlit tab 1 - persona switched to Bargain Hunter", "t1_barg.png", [0.6, 1.6, 8.0, 5.3],
  [`Same lead SKU 3187 ($108, margin $48.66) - but Standard bids $${SC.bargain_hunter.standard.bid.toFixed(0)} while profit-aware bids $${SC.bargain_hunter.profit.bid.toFixed(0)}.`, `Win probability only falls ${pct(SC.bargain_hunter.standard.win, 0)} -> ${pct(SC.bargain_hunter.profit.win, 0)}.`, `${SC.bargain_hunter.dropped} of the unfiltered top-50 were loss-leaders removed by the margin floor.`], [["-63%", "bid CPM, same lead SKU", AMBER], ["99% -> 90%", "win probability", AMBER]]));
add("Scenarios", "Scenario 4: Frequent returner", scen(4, "frequent returner", "Streamlit tab 0, stage 6 - decisions for the Frequent Returner example", "e2e_s6.png", [0.6, 1.6, 8.0, 5.3],
  [`pReturn for the lead SKU is 24.6% (this persona returns 2.6x more) yet the SKU still wins on margin ($66.74).`, `Standard bids $${SC.frequent_returner.standard.bid.toFixed(0)}; profit-aware bids $${SC.frequent_returner.profit.bid.toFixed(0)} (max $${SC.frequent_returner.profit.max.toFixed(0)}).`, "Only 1 of 3 carousel SKUs overlaps: the profit ranker swaps in higher-margin, lower-return items."], [["1 / 3", "top-3 overlap"], ["-63%", "bid CPM", AMBER]]));
add("Scenarios", "Scenario 5: Bid shading", scen(5, "why shade the bid", "Streamlit tab 0, stage 5 - win-probability and surplus curves", "e2e_s5.png", [0.6, 1.6, 8.0, 5.3],
  ["Green curve: expected surplus (profit value - bid) x P(win); the dashed green line marks the optimum, the dotted red line the POAS ceiling.", "Bidding below the ceiling gives up little win probability but saves real money.", `Across the replay shading cuts spend ${(100 - PB.ad_spend / PC.ad_spend * 100).toFixed(0)}% and lifts POAS ${PC.POAS.toFixed(2)} -> ${PB.POAS.toFixed(2)}.`], [["-20%", "spend vs max-CPM bid", AMBER], ["2.56", "POAS (vs 2.34)"]]));
add("Scenarios", "Scenario 6: Catalog audit", scen(6, "audit the catalog for Revenue Traps", "Streamlit tab 2 - Catalog Economics and Revenue Traps explorer", "t2.png", [0.6, 1.6, 8.0, 5.3],
  [`${D.traps} Revenue Traps flagged (price >= $300, net margin < 8%); catalog prices reach ${usd(D.trap_price_max)}.`, `${D.rescued} loss-leaders are negative standalone but positive once halo profit is added.`, "Filters by category, price and segment drive the scatter and both drill-down tables."], [[String(D.traps), "Revenue Traps", RED], [String(D.rescued), "halo-rescued SKUs"]]));
add("Scenarios", "Scenario 7: Model trust", scen(7, "can we trust the models?", "Streamlit tab 3 - Model Performance and GPU Telemetry", "t3.png", [0.6, 1.6, 8.0, 5.3],
  ["ESMM-PLE and XGBoost metrics side by side, with ROC, calibration and loss curves loaded from output/.", "Calibration error for pCTCVR is 0.0014 (ESMM) - probabilities can be multiplied into bids.", "VRAM and latency telemetry come from output/logs/gpu_telemetry.jsonl."], [[E.ctcvr.auc.toFixed(3), "pCTCVR AUC"], [E.ctcvr.ece.toFixed(4), "pCTCVR ECE"]]));
add("Scenarios", "Scenario 8: Feed enrichment", scen(8, "feed the walled gardens", "Streamlit tab 4 - Feed Enrichment and CAPI generator", "t4.png", [0.6, 1.6, 8.0, 5.3],
  ["Upload a CSV / JSON feed or sample the catalog; the input table (with COGS) is internal only.", "The sanitised output shows hashed SKU ids, margin tiers and value multipliers.", "Meta CAPI or Google Enhanced Conversions payloads are generated and downloadable."], [["0", "COGS values leaked (tested)"], ["5 tiers", "custom_label_0"]]));
add("Scenarios", "Scenario 9: Budget planning", scen(9, "plan a $100k budget", "Streamlit tab 5 - Auction Counterfactual Simulator", "t5a.png", [0.6, 1.6, 8.0, 5.3],
  ["Same $100,000 budget: Standard nets $12,679 (POAS 1.13); profit-aware nets $155,774 (POAS 2.56).", "Revenue also rises ($378k -> $586k) because cheaper bids buy 2.5x more auctions.", "Return write-offs grow slightly ($44.9k -> $48.3k) - more orders, same discipline."], [["$155,774", "net profit, profit-aware"], ["$12,679", "net profit, Standard", GRAY]]));
add("Scenarios", "Scenario 10: Guardrails", (s) => {
  title(s, "Scenario 10: guardrails - floors and POAS targets", "API behaviour verified with live requests against the Flask service");
  card(s, 0.6, 1.7, 3.9, 2.6, "Floor CPM $400", "Frequent Returner at a $400 floor: both policies answer NO_BID - neither can bid above the floor profitably. The dashboard shows a warning when only Standard would have paid.", RED, 14);
  card(s, 4.7, 1.7, 3.9, 2.6, "Target POAS 8", `Raising the POAS target to 8 lowers the max CPM to $${SC.returner_poas8.max.toFixed(0)}; the shaded bid sits at that ceiling - there is no room left to shade.`, AMBER, 14);
  card(s, 8.8, 1.7, 3.95, 2.6, "Invalid requests", "Unknown persona, negative floor, bad strategy or unknown user_id return 400/404 JSON errors; empty feeds return 400. All covered by tests.", BLUE, 14);
  bullets(s, ["Per-request traces are written to output/logs/api_telemetry.jsonl with latency breakdown and SLA flag.", "Every response carries latency_breakdown_ms (retrieval, ranking, bidding) so slow stages are visible.", "bid_decision is BID only if the shaded bid clears the floor and the surplus is positive."], 0.6, 4.7, 12.1, 2.1, 15);
}, false);

add("Scenarios", "Takeaways and next steps", (s) => {
  title(s, "Takeaways and next steps");
  card(s, 0.6, 1.4, 5.9, 5.3, "What we learned", `Bid on profit: +${Math.round(LIFT.net_profit_lift_pct)}% net profit and POAS ${PA.POAS.toFixed(2)} -> ${PB.POAS.toFixed(2)} on identical auctions.\n\nRevenue Traps drive the loss: Standard DPA lost ${usd(-D.sim_by_archetype.find((r) => r.policy === "A_standard_roas" && r.archetype === "revenue_trap").net)} on them.\n\nESMM-PLE and XGBoost are within 0.01 AUC; ESMM wins margin accuracy and single-pass serving.\n\nShading saves ~20% spend but is not a free profit boost with a noisy win-rate model.`, TEAL, 15);
  card(s, 6.8, 1.4, 5.95, 5.3, "Next steps", "1. Halo-aware margin floor so loss-leaders that drive baskets are not filtered out.\n\n2. Sharper win-rate model (more features, tail-aware distribution) to make shading profit-positive.\n\n3. Raise or make the CPM cap per segment (luxury hits the $2,000 cap).\n\n4. Validate on real impression logs; replace synthetic engagement rates.\n\n5. Ensemble ESMM + XGBoost; try DCNv2 + MMoE; add Redis feature store and OpenRTB 2.5 schema.", BLUE, 15);
}, true);

// ============ appendix
add("Appendix", "Appendix", (s) => {
  s.background = { color: DEEP };
  s.addText("Appendix", { x: 0.8, y: 2.4, w: 11, h: 1.2, fontFace: HF, fontSize: 54, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("A1 Data and archetypes  |  A2 Features  |  A3 Full metrics  |  A4 Curves  |  A5 Feature importance  |  A6 Shading math  |  A7 API reference  |  A8 Repository and run guide  |  A9 Assumptions and limits", { x: 0.8, y: 3.7, w: 11.5, h: 1.2, fontFace: BF, fontSize: 18, color: "CFE5DF", margin: 0, isTextBox: true });
}, true);

add("Appendix", "A1 Data and archetypes", (s) => {
  title(s, "A1: Synthetic data and SKU archetypes", "Generator seed 42; labels come from latent probabilities calibrated to CTR 6% and CVR 12% before sampling");
  const rows = D.archetypes.map((a) => [a.archetype.replace("_", " "), fmt(a.n), usd(a.price), pct(a.gross), pct(a.net), pct(a.ret), usd(a.halo, 1)]);
  table(s, ["Archetype", "SKUs", "Avg price", "Gross margin", "Net margin", "Return rate", "Halo profit"], rows, 0.6, 1.65, 12.1, [2.6, 1.3, 1.7, 1.8, 1.6, 1.6, 1.5], 14, 0.5);
  const cr = D.categories.map((c) => [c.category, fmt(c.n), usd(c.price), pct(c.net), pct(c.ret)]);
  table(s, ["Category", "SKUs", "Avg price", "Net margin", "Return rate"], cr, 0.6, 4.4, 7.4, [2.2, 1.1, 1.4, 1.4, 1.3], 13, 0.4);
  bullets(s, ["50,000 users in 4 personas (luxury, bargain, returner, general).", "250,000 events over 30 days; time-ordered 70/10/20 split.", "First-price log: logged bid, win flag, clearing price shown only on lost auctions (censoring).", "Competitor bids are revenue-driven (implied ROAS 12)."], 8.3, 4.4, 4.45, 2.5, 13);
}, true);

add("Appendix", "A2 Features", (s) => {
  title(s, "A2: The 44 ranking features", "Assembled identically offline (pandas) and online (numpy) - parity is unit-tested");
  const g = [["User (9)", "category view shares x5, avg viewed price (log), historical purchases, historical return rate, preferred device"], ["Context (6)", "floor CPM, hour, day of week, recency days, frequency 7d, cart abandons 30d"], ["SKU economics (12)", "private label, ln price, price, shipping, base return rate, halo multiplier, gross and net margin %, net SKU margin, expected basket margin, halo profit, ln stock"], ["History (3)", "smoothed per-SKU CTR, CVR | click, return | purchase (out-of-fold on train rows)"], ["Cross features (3)", "user's view share of the SKU category, price gap and absolute price gap vs user average"], ["One-hot (11)", "5 categories, 3 devices, 3 exchanges"]];
  table(s, ["Group", "Features"], g, 0.6, 1.65, 12.1, [2.4, 9.7], 14, 0.72, { boldFirst: true });
}, true);

add("Appendix", "A3 Full metrics", (s) => {
  title(s, "A3: Full test metrics", "50,000 test impressions; return and margin tasks use the 521 purchases");
  const row = (n, f) => [n, f(E), f(X)];
  const rows = [row("pCTR AUC", (m) => m.ctr.auc.toFixed(4)), row("pCTR PR-AUC", (m) => m.ctr.pr_auc.toFixed(4)), row("pCTR LogLoss", (m) => m.ctr.logloss.toFixed(4)), row("pCTR ECE", (m) => m.ctr.ece.toFixed(4)), row("pCTCVR AUC", (m) => m.ctcvr.auc.toFixed(4)), row("pCTCVR PR-AUC", (m) => m.ctcvr.pr_auc.toFixed(4)), row("pCTCVR LogLoss", (m) => m.ctcvr.logloss.toFixed(4)), row("pCTCVR Brier", (m) => m.ctcvr.brier.toFixed(4)), row("pReturn AUC", (m) => m.return.auc.toFixed(4)), row("pReturn ECE", (m) => m.return.ece.toFixed(4)), row("Margin MAE $", (m) => m.margin.mae.toFixed(2)), row("Margin RMSE $", (m) => m.margin.rmse.toFixed(2)), row("corr(pCTR, truth)", (m) => m.vs_truth.corr_ctr.toFixed(3)), row("corr(pCTCVR, truth)", (m) => m.vs_truth.corr_ctcvr.toFixed(3)), row("corr(margin, truth)", (m) => m.vs_truth.corr_exp_margin.toFixed(3))];
  table(s, ["Metric", "ESMM-PLE (CUDA)", "XGBoost (GPU)"], rows, 0.6, 1.6, 7.0, [3.0, 2.0, 2.0], 12, 0.32);
  bullets(s, [`ESMM trained ${D.esmm_epochs} epochs (best by validation loss) in ${D.esmm_train_seconds.toFixed(1)} s.`, "pReturn and margin use only 521 test purchases - wide confidence intervals.", `Retrieval recall@50: ${pct(RM["recall@50_unfiltered"])} unfiltered, ${pct(RM["recall@50_filtered"])} filtered.`], 8.0, 1.7, 4.75, 4.5, 14);
}, true);

add("Appendix", "A4 Curves", (s) => {
  title(s, "A4: ROC, calibration and training curves");
  picture(s, "roc_curves.png", 0.6, 1.2, 6.1, 2.8, "ROC curves"); picture(s, "calibration_curves.png", 6.8, 1.2, 6.0, 2.8, "calibration curves");
  picture(s, "pr_curves.png", 0.6, 4.1, 6.1, 2.8, "PR curves"); picture(s, "esmm_loss_curves.png", 6.8, 4.1, 6.0, 2.8, "ESMM loss curves");
}, false);

add("Appendix", "A5 Feature importance", (s) => {
  title(s, "A5: What drives the models", "XGBoost gain importance (GPU) and SHAP for the pCTCVR booster");
  picture(s, "xgb_feature_importance.png", 0.6, 1.5, 7.4, 5.3, "xgb importance"); picture(s, "shap_importance.png", 8.2, 1.5, 4.6, 3.6, "shap importance");
  const top = D.xgb_top.ctcvr.slice(0, 4).map((f) => f.feature).join(", ");
  s.addText("Top pCTCVR features: " + top, { x: 8.2, y: 5.3, w: 4.6, h: 1.4, fontFace: BF, fontSize: 14, color: INK, margin: 0, isTextBox: true });
}, false);

add("Appendix", "A6 Shading math", (s) => {
  title(s, "A6: Bid shading mathematics and fit", "Censored log-normal win-rate regression, fitted by maximum likelihood on the validation window");
  const eq = ["Expected profit:  EP = pCTCVR x Net basket margin", "Max CPM:  MaxCPM = EP x 1000 / Target_POAS", "Market model:  ln(market) = b . [1, exchange, ln pCTCVR, ln price, ln floor, quadratics] + sigma x eps", "Win curve:  W(b) = Phi((ln b - mu) / sigma)", "Shaded bid:  b* = argmax over [floor, MaxCPM] of (EP x 1000 - b) x W(b)", "Likelihood: lost auction -> exact clearing price; won auction -> P(market < bid)"];
  eq.forEach((t, i) => s.addText(t, { x: 0.6, y: 1.5 + i * 0.52, w: 12.1, h: 0.45, fontFace: "Cambria", fontSize: 16, color: INK, margin: 0, isTextBox: true }));
  table(s, ["Fit statistic", "Value"], [["sigma (log scale)", SH.sigma.toFixed(3)], ["auctions", fmt(SH.fit_info.n)], ["won (censored) share", pct(SH.fit_info.censored_frac)], ["final NLL", SH.fit_info.final_nll.toFixed(3)], ["grid points per bid", "200 (CUDA vectorised)"]], 0.6, 4.75, 6.0, [3.2, 2.8], 12, 0.3);
  s.addText("The POAS target enters as the hard ceiling b <= MaxCPM; surplus is measured against the impression's full profit value.", { x: 7.0, y: 4.75, w: 5.7, h: 1.4, fontFace: BF, fontSize: 14, italic: true, color: MUTED, margin: 0, isTextBox: true });
}, true);

add("Appendix", "A7 API reference", (s) => {
  title(s, "A7: Flask API reference", "Swagger UI at /apidocs; default port 5055");
  const rows = [["GET /health", "GPU status, CUDA device, model versions, uptime, live latency"], ["POST /api/v1/bid", "user_profile, auction_context, strategy, top_k, trace -> carousel, bid, BID/NO_BID, latency"], ["POST /api/v1/feed/enrich", "SKU feed -> margin tier, value multiplier, hashed ids, platform payload (no COGS)"], ["GET /api/v1/metrics", "metrics JSON + plot paths + live latency"], ["GET /api/v1/personas", "demo user personas"], ["POST /api/v1/simulate/budget", "budget $10k-$500k counterfactual simulation"], ["GET /output/<file>", "serve saved plots / metrics (png, json, csv only)"]];
  table(s, ["Endpoint", "Purpose"], rows, 0.6, 1.65, 12.1, [3.7, 8.4], 14, 0.58, { boldFirst: true });
}, true);

add("Appendix", "A8 Repository and run guide", (s) => {
  title(s, "A8: Repository and run guide");
  card(s, 0.6, 1.4, 6.0, 5.4, "Layout", "config/config.yaml\nsrc/utils  logger, GPU utils\nsrc/data  synthetic generator\nsrc/features  engineering, visualiser\nsrc/retrieval  Two-Tower (CUDA)\nsrc/models  ESMM-PLE, XGBoost, bid shader\nsrc/evaluation  metrics, replay\nsrc/api  Flask + inference engine\nsrc/ui  Streamlit\nscripts  pipeline, screenshots\ntests  21 tests\noutput  models, plots, metrics, logs, screenshots", TEAL, 14);
  card(s, 6.8, 1.4, 5.95, 5.4, "Run it", "pip install -r requirements.txt\npython scripts/run_pipeline.py\npython -m src.api.flask_app\nstreamlit run src/ui/streamlit_app.py\npython scripts/capture_screenshots.py\npytest tests -q\n\nGPU checks: torch.cuda.is_available(); XGBoost device=cuda. Everything falls back to CPU; FAISS-GPU is optional (torch CUDA matmul otherwise).", BLUE, 14);
}, true);

add("Appendix", "A9 Assumptions and limits", (s) => {
  title(s, "A9: Assumptions and limitations");
  bullets(s, ["Synthetic data: CTR ~6% and CVR|click ~18% are inflated for label density, so CPMs sit on a scaled-up grid; absolute dollars are not production benchmarks.", "The replay uses the generator's ground-truth probabilities and market model - it proves the mechanism, not real-world lift.", "Refunds are written off at full price (matches the Net SKU Margin formula in expectation).", "Two-Tower recall@50 is modest: 30% of impressions are exploratory by construction.", "Shading uses a noisy win-rate model (sigma 0.78); it saves spend but loses ~6% absolute profit vs bidding at max CPM.", "The 3% margin floor excludes loss-leaders; Standard DPA earned $1,171 from them via halo in the replay.", "CPM cap of $2,000 binds for luxury personas.", "FAISS runs as CPU build here; retrieval uses exact CUDA matmul."], 0.6, 1.4, 12.1, 5.4, 15);
}, true);

// ============ glossary
add("Glossary", "Glossary", (s) => {
  s.background = { color: DEEP };
  s.addText("Glossary", { x: 0.8, y: 2.4, w: 11, h: 1.2, fontFace: HF, fontSize: 54, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("Key concepts in plain words  |  Domain terms  |  ML and system terms  |  Abbreviations", { x: 0.8, y: 3.7, w: 11.5, h: 0.8, fontFace: BF, fontSize: 20, color: "CFE5DF", margin: 0, isTextBox: true });
}, true);

add("Glossary", "Key concepts in plain words", (s) => {
  title(s, "Key concepts in plain words", "The six ideas the whole system rests on");
  const c = [
    ["DPA - Dynamic Product Ads", "Ads that automatically show a shopper the specific products they viewed or are likely to buy, built from the product catalog (feed). The advertiser bids for each impression.", TEAL],
    ["ROAS vs POAS", "ROAS = revenue / ad spend. POAS = profit (contribution margin) / ad spend. Two ads with the same ROAS can have very different POAS when margins differ.", AMBER],
    ["Expected net contribution margin", "What a sale is really worth: price - COGS - shipping - refunds, plus cross-sell profit. We bid on this, multiplied by purchase probability.", BLUE],
    ["First-price auction and bid shading", "The winner pays what they bid, so bidding your full value wastes money. Shading lowers the bid to the level that maximises (value - price) x chance of winning.", RED],
    ["Revenue Trap / Profit Gem / Loss-leader", "Trap: high price, razor-thin margin or high returns. Gem: moderate demand but ~55% margin. Loss-leader: sold at a loss to pull in high-margin add-ons (halo).", TEAL],
    ["ESMM (Entire Space Multi-Task Model)", "Trains click and purchase models on all impressions, not only clicked ones, so purchase probability is not biased by who happened to click.", BLUE],
  ];
  c.forEach((e, i) => card(s, 0.6 + (i % 3) * 4.1, 1.5 + Math.floor(i / 3) * 2.75, 3.9, 2.55, e[0], e[1], e[2], 13));
}, true);

const gl = (title_, rows) => (s) => { title(s, title_); table(s, ["Term", "Meaning"], rows, 0.6, 1.3, 12.1, [3.3, 8.8], 12, 0.5, { boldFirst: true }); };
add("Glossary", "Glossary: domain terms (1)", gl("Glossary: domain terms (1 of 2)", [
  ["SKU (stock keeping unit)", "One sellable product variant in the catalog, identified by sku_id."],
  ["Impression", "One display of an ad to a user; the unit that is bought and priced in an ad auction."],
  ["CPM (cost per mille)", "Price paid per 1,000 impressions. Here the max CPM is the highest price at which an impression still meets the POAS target."],
  ["Floor CPM / reserve", "The minimum price the exchange accepts; bids below it cannot win."],
  ["RTB (real-time bidding)", "Auctioning each impression in milliseconds while the page loads."],
  ["Ad exchange", "Marketplace that runs the auction between advertisers and publishers (ex_alpha, ex_beta, ex_gamma here)."],
  ["Win rate / bid landscape", "Probability of winning at a given bid; the curve W(b) learned from past auctions."],
  ["Censored data", "Winning reveals only that the market price was below your bid; losing reveals the price. The win-rate model uses both."],
  ["Carousel", "Several product tiles shown in one ad; ranked by the chosen policy."],
]), true);
add("Glossary", "Glossary: domain terms (2)", gl("Glossary: domain terms (2 of 2)", [
  ["COGS (cost of goods sold)", "What the item costs the retailer to buy or make; never shared with ad platforms."],
  ["Net SKU margin", "Price - COGS - shipping - price x pReturn: profit after expected refunds."],
  ["Halo / basket effect", "A cheap or loss-making item that increases attach rate of high-margin items in the same basket."],
  ["Return write-off", "Revenue refunded because a purchase was returned; counted at full price here."],
  ["Contribution margin", "Revenue minus variable costs (COGS, shipping, returns) before ad spend."],
  ["Net profit (in this deck)", "Contribution margin minus ad spend."],
  ["Margin tier / custom_label_0", "Platinum, gold, silver, bronze or loss_or_thin bucket sent to Meta / Google in place of raw margin."],
  ["Value-based bidding", "Ad-platform optimisation toward conversion value instead of conversion count; fed by normalised value multipliers."],
  ["CAPI / Enhanced Conversions", "Meta Conversions API and Google Enhanced Conversions: server-side channels for sending (hashed) conversion data and values."],
]), true);
add("Glossary", "Glossary: ML and system terms", gl("Glossary: ML and system terms", [
  ["Two-Tower model", "Two neural networks embed users and SKUs into one vector space; similar vectors mean likely interest."],
  ["PLE (Progressive Layered Extraction)", "Multi-task architecture with shared and task-specific expert networks plus gates, reducing task interference."],
  ["pCTR / pCVR / pCTCVR", "P(click | impression), P(purchase | click) and their product P(click and purchase | impression)."],
  ["pReturn", "P(return | purchase) for this user-SKU pair."],
  ["AUC / PR-AUC", "Ranking quality of a probability score (area under ROC / precision-recall curve); 0.5 = random for AUC."],
  ["LogLoss / Brier / ECE", "Probability-quality metrics; ECE is the average gap between predicted and observed rates (calibration)."],
  ["Recall@k", "Share of true clicked items found in the retrieved top-k list."],
  ["MAE / RMSE", "Average absolute / root-mean-square error of the margin prediction in dollars."],
  ["bf16 AMP", "Mixed-precision (bfloat16) training on the GPU for speed."],
  ["p50 / p95 / p99, SLA", "Latency percentiles; the SLA is the 15 ms response-time promise."],
]), true);
add("Glossary", "Abbreviations", (s) => {
  title(s, "Abbreviations");
  const ab = [["AB", "A/B test (counterfactual replay here)"], ["AMP", "Automatic mixed precision"], ["ANN", "Approximate nearest neighbour"], ["API", "Application programming interface"], ["AUC", "Area under the curve"], ["CAPI", "Conversions API (Meta)"], ["COGS", "Cost of goods sold"], ["CPM", "Cost per mille (1,000 impressions)"], ["CTCVR", "Click-through conversion rate"], ["CTR", "Click-through rate"], ["CUDA", "NVIDIA GPU compute platform"], ["CVR", "Conversion rate (given click)"], ["DPA", "Dynamic Product Ads"], ["ECE", "Expected calibration error"], ["ESMM", "Entire Space Multi-Task Model"], ["FAISS", "Facebook AI Similarity Search"], ["GBDT", "Gradient-boosted decision trees"], ["MAE", "Mean absolute error"], ["MMoE", "Multi-gate mixture of experts"], ["PLE", "Progressive Layered Extraction"], ["POAS", "Profit on ad spend"], ["RTB", "Real-time bidding"], ["ROAS", "Return on ad spend"], ["SHAP", "SHapley Additive exPlanations"], ["SKU", "Stock keeping unit"], ["SLA", "Service-level agreement"], ["VRAM", "GPU video memory"], ["XGB", "XGBoost"]];
  const half = Math.ceil(ab.length / 2);
  table(s, ["Abbr.", "Expansion"], ab.slice(0, half), 0.6, 1.3, 5.9, [1.3, 4.6], 12, 0.37, { boldFirst: true });
  table(s, ["Abbr.", "Expansion"], ab.slice(half), 6.85, 1.3, 5.9, [1.3, 4.6], 12, 0.37, { boldFirst: true });
}, true);

// ---------------------------------------------------------------- build
plan.forEach((p, i) => {
  const dark = ["Opening:Title", "Scenarios:5. Scenario story", "Appendix:Appendix", "Glossary:Glossary"].includes(p.section + ":" + p.ttl);
  const slide = pres.addSlide({ masterName: dark ? "DARK" : "CONTENT" });
  p.build(slide);
  slide.addNotes(p.notes || `${p.ttl}. Numbers are read from output/metrics/*.json at build time.`);
});

const outFile = path.join(__dirname, "DPA_Profit_Optimizer_End_to_End.pptx");
pres.writeFile({ fileName: outFile }).then(async () => {
  await applyTheme(outFile, THEME);
  console.log("wrote", outFile, plan.length, "slides");
});
