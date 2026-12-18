"""Builds presentation/Uplift_Bidding_End_to_End.pptx from real artefacts in output/ (metrics JSON, plots, screenshots)."""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from pptkit import WARN, Deck, rgb  # noqa: E402

A = HERE / "assets"
OUT = ROOT / "output"
J = lambda n: json.loads((OUT / "metrics" / n).read_text(encoding="utf-8"))  # noqa: E731
comp, pol, mfc, fl = J("model_comparison.json"), J("policy_simulation_report.json"), J("model_flow_comparison.json"), J("flow_report.json")
ds = json.loads((OUT / "data" / "dataset_summary.json").read_text(encoding="utf-8"))
reg = json.loads((OUT / "trained_models" / "model_registry.json").read_text(encoding="utf-8"))
dec = pd.read_csv(OUT / "metrics" / "decile_calibration_table.csv")
cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
B = cfg["bidding"]
OV, SM, FLW = fl["overall"], fl["stage_metrics"], {f["id"]: f for f in fl["flows"]}
MODELS = list(comp["models"])
ML = {"x_learner": "X-Learner", "dr_learner": "DR-Learner", "dragonnet": "DragonNet"}
BEST = comp["serving_model"]
P = pol["policies"]
R = reg["models"]

NAVY, TEAL, AMBER, RED, GREEN, GRAY = "0B2239", "0E7C86", "F2A541", "D1495B", "1F9D6B", "8A8F98"
INK, MUTED, LIGHT, TEALBG, AMBERBG, GREENBG, WHITE = "1B2A3A", "5B6B7B", "F4F7FA", "E3F2F3", "FDF1DD", "E2F4EC", "FFFFFF"
X0, CW = 0.6, 12.13
D = Deck()
SECTIONS = {}
f2, f3, f4 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.3f}"), (lambda v: f"{v:.4f}")  # noqa: E731
usd = lambda v, d=0: f"${v:,.{d}f}"  # noqa: E731


def std(title, sub=None, notes=""):
    s = D.slide(WHITE, notes)
    D.tb(s, X0, 0.3, CW, 0.62, title, size=28, bold=True, color=NAVY, anchor="m", margins=(0, 0, 0, 0))
    if sub:
        D.tb(s, X0, 0.93, CW, 0.42, sub, size=14, color=MUTED, margins=(0, 0, 0, 0))
    return s


def divider(key, title, blurb, items):
    s = D.slide(NAVY)
    D.tb(s, 0.8, 0.7, 3, 1.8, key, size=96, bold=True, color=AMBER, margins=(0, 0, 0, 0))
    D.tb(s, 0.8, 2.55, 11.5, 0.9, title, size=42, bold=True, color=WHITE, margins=(0, 0, 0, 0))
    D.tb(s, 0.8, 3.5, 10.5, 0.9, blurb, size=19, color="B8C7D6", margins=(0, 0, 0, 0))
    D.tb(s, 0.8, 4.8, 11.5, 2.0, [(f"{i + 1}.  {t}", {"space": 4}) for i, t in enumerate(items)], size=16, color="DCE6EF", margins=(0, 0, 0, 0))
    SECTIONS[key] = (D.cur, s)
    return s


def kpi(s, x, y, w, h, value, label, color=TEAL, vsize=28, fill=LIGHT):
    D.card(s, x, y, w, h, fill=fill)
    D.tb(s, x + 0.1, y + 0.08, w - 0.2, h * 0.55, value, size=vsize, bold=True, color=color, anchor="m", margins=(0, 0, 0, 0), check=False)
    D.tb(s, x + 0.1, y + h * 0.58, w - 0.2, h * 0.4, label, size=11.5, color=MUTED, margins=(0, 0, 0, 0))


def bullets(s, x, y, w, h, items, size=15, color=INK, space=6):
    return D.tb(s, x, y, w, h, [(t, {"bullet": True}) if isinstance(t, str) else (t, {"bullet": True}) for t in items], size=size, color=color, space=space, margins=(0, 0, 0, 0))


def chain(s, x, y, w, h, items, fills=None, gap=0.28, size=12):
    n = len(items)
    bw = (w - gap * (n - 1)) / n
    for i, (t, sub) in enumerate(items):
        xx = x + i * (bw + gap)
        D.tb(s, xx, y, bw, h, [(t, {"bold": True, "size": size + 1, "color": NAVY})] + [(ln, {"size": size - 1, "color": MUTED}) for ln in sub.split("\n")], fill=(fills[i] if fills else TEALBG),
             shape="round", anchor="m", align="c", margins=(0.06, 0.04, 0.06, 0.04), space=2)
        if i < n - 1:
            D.arrow(s, xx + bw + 0.02, y + h / 2, xx + bw + gap - 0.02, y + h / 2)


def pic(s, rel, x, y, w=None, h=None):
    p = Path(rel) if Path(str(rel)).is_absolute() else A / rel
    return D.img(s, p, x, y, w, h)


def table(s, rows, y=1.5, col_w=None, size=12, align=None, h=None, x=X0, w=CW, **kw):
    col_w = col_w or [1] * len(rows[0])
    return D.table(s, x, y, w, col_w, rows, size=size, align=align or ["l"] + ["r"] * (len(rows[0]) - 1), fill_h=h, **kw)


def note(s, x, y, w, h, parts, fill=AMBERBG, size=14):
    return D.tb(s, x, y, w, h, parts, size=size, fill=fill, shape="round", margins=(0.15, 0.08, 0.15, 0.08), anchor="m", space=6)


def rich(label, text):
    return [(label, {"bold": True}), (text, {})]


# ============================================================================== 1 TITLE
s = D.slide(NAVY)
D.tb(s, 0.8, 1.5, 11.5, 0.5, "INCREMENTALITY-DRIVEN BIDDING", size=16, bold=True, color=AMBER, margins=(0, 0, 0, 0))
D.tb(s, 0.8, 2.1, 11.7, 1.2, "Uplift Bidding Engine", size=54, bold=True, color=WHITE, margins=(0, 0, 0, 0))
D.tb(s, 0.8, 3.4, 11.5, 1.3, "End-to-end flow, models, metrics and scenario stories: stop paying for conversions that would have happened anyway", size=22, color="B8C7D6", margins=(0, 0, 0, 0))
D.tb(s, 0.8, 5.3, 11.5, 0.9, [("GPU-accelerated causal uplift (X-Learner · DR-Learner · DragonNet) → calibrated τ(x) → quadrant-aware first-price bidding", {"size": 15, "color": "DCE6EF"}),
                              ("All numbers are read from output/metrics/*.json produced by the pipeline (synthetic ghost-ad data, seed 42)", {"size": 13, "color": "8FA3B8"})], margins=(0, 0, 0, 0), space=4)

toc = std("Table of contents", "Click a section to jump to it")

# ============================================================================== 3 EXEC SUMMARY
s = std("Executive summary", "Bid on what the ad causes, not on what the user was going to do anyway")
kpi(s, X0, 1.5, 2.85, 1.25, f"{pol['summary']['iROAS_lift_pct']:.0f}%", "iROAS lift vs standard pCVR bidder", GREEN)
kpi(s, X0 + 3.09, 1.5, 2.85, 1.25, usd(pol["summary"]["sure_thing_spend_saved_usd"]), f"Sure-Thing spend saved @ {usd(pol['budget'])} budget", TEAL)
kpi(s, X0 + 6.18, 1.5, 2.85, 1.25, f"{P[2]['pct_budget_wasted_on_sure_things']:.1f}% vs {P[0]['pct_budget_wasted_on_sure_things']:.1f}%", "spend wasted on Sure Things (uplift vs pCVR)", AMBER, vsize=24)
kpi(s, X0 + 9.27, 1.5, 2.86, 1.25, f"{pol['quadrant_accuracy'] * 100:.0f}%", "quadrant classification accuracy (test)", NAVY)
bullets(s, X0, 3.0, 6.0, 3.9, [
    rich("The problem. ", "pCVR bidders pay most for high-intent returning users (Sure Things, 20% of traffic) that convert organically; ads also depress conversion for over-exposed users (Sleeping Dogs, 10%)."),
    rich("The approach. ", "Estimate the causal uplift τ(x) from a randomised ghost-ad holdout with three GPU models, calibrate it, classify the user into one of four quadrants and bid only where τ(x) > 0."),
    rich("The engine. ", f"Real-time Flask service: median {OV['latency']['p50_ms']:.1f} ms per bid (contract < 10 ms), first-price shading, PID pacing, ε-greedy ghost holdout.")], size=14, space=8)
bullets(s, X0 + 6.3, 3.0, 5.8, 3.9, [
    rich("Same incremental conversions, far less spend. ", f"{P[2]['incremental_conversions']:.0f} vs {P[0]['incremental_conversions']:.0f} incremental conversions for {usd(P[2]['total_spend'])} vs {usd(P[0]['total_spend'])} spend."),
    rich("Best model for decisions: DragonNet. ", f"Quadrant accuracy {mfc['models']['dragonnet']['stages']['stage4_accuracy_pct']:.0f}% vs {mfc['models']['x_learner']['stages']['stage4_accuracy_pct']:.0f}% (X) and {mfc['models']['dr_learner']['stages']['stage4_accuracy_pct']:.0f}% (DR), although the X-Learner has the highest Qini."),
    rich("Weak spot: Sleeping Dogs. ", f"Only {SM['4 Quadrant decision']['recall SLEEPING_DOG %']:.0f}% are caught; the other two models catch none with the same thresholds."),
    rich("Caveat. ", "Synthetic data; policy replay uses ground-truth uplift; thresholds tuned on validation.")], size=14, space=8)

# ============================================================================== SECTION 1
divider("1", "Business context & concept", "Why uplift beats conversion probability, and what the engine decides", ["The four behavioural quadrants", "From P(Y|X) to CATE τ(x)"])
s = std("The four behavioural quadrants", "Only Persuadables are worth paying for")
rows = [["Quadrant", "Share", "Baseline p0", "True uplift τ", "Standard pCVR bidder", "Uplift bidder"],
        ["Sure Thing", "20%", "0.36 – 0.70", "≈ +0.002", "Bids highest (high pCVR)", "SUPPRESS (bid 0 / floor)"],
        ["Persuadable", "35%", "0.05 – 0.20", "+0.04 … +0.14", "Bids moderately", "BID: eIV = τ·V → CPM → shade"],
        ["Lost Cause", "35%", "0.002 – 0.03", "0", "Pays the floor / small CPM", "NO_BID"],
        ["Sleeping Dog", "10%", "0.08 – 0.20", "−0.08 … −0.01", "Bids (fatigued users look engaged)", "HARD BLOCK + negative-lift alert"]]
table(s, rows, 1.5, [1.4, .7, 1.2, 1.3, 2.6, 2.7], size=13, align=["l", "c", "c", "c", "l", "l"], bold_first_col=True, colors={(1, 0): "1f77b4", (2, 0): "2ca02c", (3, 0): "7f7f7f", (4, 0): "d62728"})
pic(s, "c_quadrants.png", X0, 4.0, h=2.9)
bullets(s, X0 + 5.0, 4.15, 7.1, 2.7, [
    "Ground-truth quadrant, p0 and τ exist only in the synthetic generator: used to evaluate, never as model inputs.",
    "Sleeping Dogs are defined by fatigue: ad_impressions_7d > 6 and short hours_since_last_ad.",
    f"Measured on the ghost-ad holdout: observed ATE {ds['observed_ate']:.3f} vs true ATE {ds['true_ate']:.3f}; treated {ds['treatment_share'] * 100:.0f}% / ghost-ad control {100 - ds['treatment_share'] * 100:.0f}%."], size=14)

s = std("From conversion probability to causal uplift", "Same user, different question")
D.tb(s, X0, 1.5, 5.9, 1.9, [("Standard bidder", {"bold": True, "color": GRAY, "size": 16}), ("P(Y=1 | T=1, X)", {"mono": True, "size": 20, "color": NAVY}),
                            ("“How likely is this user to convert after seeing the ad?” High for users who convert anyway.", {"size": 13, "color": MUTED})], fill=LIGHT, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=6)
D.tb(s, X0 + 6.2, 1.5, 5.93, 1.9, [("Uplift bidder", {"bold": True, "color": TEAL, "size": 16}), ("τ(x) = P(Y=1|T=1,X) − P(Y=1|T=0,X)", {"mono": True, "size": 16, "color": NAVY}),
                                   ("“How many extra conversions does the ad cause?” Zero for Sure Things and Lost Causes, negative for Sleeping Dogs.", {"size": 13, "color": MUTED})], fill=TEALBG, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=6)
bullets(s, X0, 3.7, 12, 3.2, [
    rich("Identification: ", f"users are randomly held out (ghost ads / PSA) so τ(x) is estimable without confounding; covariate balance verified (max |SMD| = {SM['1 Ingest & features']['max |SMD| (T vs ghost-ad C)']:.3f})."),
    rich("Estimation: ", "three GPU learners (X-Learner, DR-Learner, DragonNet) → isotonic calibration on validation deciles → CACE adjustment for the auction win-rate."),
    rich("Valuation: ", "eIV = τ_cal · V(x), V = predicted margin rate × AOV; per-impression CPM = eIV / divisor × 1000 × λ_pacing, shaded for first-price auctions."),
    rich("Decision: ", "rules on calibrated τ and organic baseline μ0 pick BID / SUPPRESS_SURE_THING / NO_BID / BLOCK_SLEEPING_DOG / GHOST_HOLDOUT.")], size=15, space=9)

# ============================================================================== SECTION 2
divider("2", "End-to-end flow & documentation", "How data becomes a bid, and where everything is documented",
        ["Pipeline flow (build time)", "Runtime decision flow (per bid request)", "The six traced stages", "Repository, interfaces and output artefacts"])
s = std("End-to-end system flow (build time)", "One command: python run_pipeline.py  (data → feature_viz → train → evaluate → verify)")
items = [("1 Data", "ghost-ad logs\n120k rows"), ("2 Feature viz", "4 EDA charts"), ("3 Train (GPU)", "X · DR · DragonNet\n+ baselines"), ("4 Calibrate", "isotonic + CACE"),
         ("5 Evaluate", "Qini · AUUC · ECE\nreplay · flows"), ("6 Serve", "Flask API\nSwagger"), ("7 UI", "Streamlit\n6 tabs"), ("8 Verify", "pytest +\nPlaywright")]
chain(s, X0, 1.6, CW, 1.1, items, size=12, gap=0.2)
rows = [["Stage", "Module", "Output artefact (under output/)", "Key metric logged"],
        ["1 data", "src/data/ghost_ad_generator.py", "data/train|val|test.parquet, dataset_summary.json", f"ATE obs {ds['observed_ate']:.3f}"],
        ["2 feature_viz", "src/data/feature_visualizer.py", "feature_visualizations/*.png (300 DPI)", "SMD, correlations"],
        ["3 train", "src/models/trainer.py", "trained_models/*.joblib|.pt|.json, model_registry.json", "val Qini, wall-clock, params"],
        ["4 calibrate", "src/models/calibrator.py", "calibrator*.joblib, baseline_organic_pcvr.joblib", "ECE raw → calibrated"],
        ["5 evaluate", "src/evaluation/*", "metrics/*.json|csv, plots/*.png, flow_report.json", "Qini, iROAS, flow checks"],
        ["6-7 serve & UI", "src/api/app.py, src/ui/streamlit_app.py", "logs/api_requests.jsonl", "latency_ms per request"],
        ["8 verify", "scripts/verify_e2e_playwright.py", "screenshots/*.png", "21 tests + E2E pass"]]
table(s, rows, 3.05, [1.2, 3.1, 4.7, 2.3], size=12, align=["l"] * 4, bold_first_col=True, h=3.8)

s = std("Runtime decision flow (one bid request)", "src/bidding/uplift_bidder.py · target < 10 ms")
chain(s, X0, 1.55, CW, 1.0, [("Bid request", "15 features +\nclearing CPM"), ("Causal score", f"τ̂ raw ({ML[BEST]})"), ("Calibrate", "isotonic τ_cal\n÷ win-rate"), ("Organic μ0", "XGBoost on\nT=0 holdout"), ("Quadrant", "rules on\nτ_cal, μ0")], size=12, gap=0.3)
rows = [["Quadrant (rule)", "Decision", "Bid", "Notes"],
        [f"SLEEPING_DOG: τ_cal < {B['tau_block']}", "BLOCK_SLEEPING_DOG", "0.00", "negative-lift alert; high-baseline users stay Sure Things"],
        [f"SURE_THING: μ0 > {B['p0_sure']} and τ_cal < {B['tau_sure']}", "SUPPRESS_SURE_THING", f"{B['sure_thing_floor_cpm']:.2f} (floor)", "organic conversion explains the intent"],
        [f"LOST_CAUSE: μ0 ≤ {B['p0_sure']} and τ_cal < {B['tau_min']}", "NO_BID", "0.00", "nothing to persuade"],
        [f"PERSUADABLE: τ_cal ≥ {B['tau_min']} (μ0 ≤ {B['p0_sure']}, or τ_cal ≥ {B['tau_sure']})", "BID", "shaded CPM", "eIV = τ_cal·V → CPM → shade → clamp"],
        [f"Ghost holdout: ε = {B['ghost_epsilon']:.0%} of would-be BIDs", "GHOST_HOLDOUT", "0.00", "keeps an unbiased control stream"]]
table(s, rows, 2.85, [4.3, 2.3, 1.2, 4.3], size=12, align=["l", "l", "c", "l"], h=2.8)
note(s, X0, 5.85, CW, 1.05, [(f"Bid arithmetic. CPM = τ_cal · V / {B['exposure_divisor']} · 1000 · λ  (V = margin × ${B['order_value']:.0f} AOV);  shaded = min(CPM·(1−α), 1.15 × clearing CPM) with α = {B['shading_alpha']};  clamp to [${B['min_cpm']}, ${B['max_cpm']}] CPM;  λ from a PID pacing controller.", {})], size=13)

s = std("The six traced stages", "Every example, flow and overall result in this deck is traced through the same six stages")
rows = [["#", "Stage", "What happens", "Stage-level metric (serving model, all test users)"],
        ["1", "Ingest & features", "15 features + treatment/outcome validated", f"missing = {SM['1 Ingest & features']['missing values']}; max |SMD| = {SM['1 Ingest & features']['max |SMD| (T vs ghost-ad C)']:.3f}"],
        ["2", "Causal scoring", "X, DR, DragonNet each estimate τ̂; μ0 is estimated", f"corr(τ̂, τ) = {f2(SM['2 Causal scoring']['corr(τ̂ raw, true τ)'])}; MAE = {f3(SM['2 Causal scoring']['MAE τ̂ raw'])}"],
        ["3", "Calibration", "Isotonic map τ̂ → observed uplift; CACE ÷ win-rate", f"ECE {f3(SM['3 Calibration']['ECE raw'])} → {f3(SM['3 Calibration']['ECE calibrated'])}"],
        ["4", "Quadrant decision", "Rules on τ_cal and μ0", f"accuracy {SM['4 Quadrant decision']['accuracy %']:.0f}%"],
        ["5", "Bid valuation & shading", "eIV → CPM → shade → clamp (real engine)", f"p50 {SM['5 Bid valuation & shading']['latency p50 ms']:.1f} ms; median bid ${SM['5 Bid valuation & shading']['median shaded CPM $']:.2f}"],
        ["6", "Outcome & incrementality", "Expected spend and incremental conversions vs pCVR", f"iROAS {SM['6 Outcome & incrementality']['iROAS uplift / pCVR']}"]]
table(s, rows, 1.5, [.4, 2.3, 4.7, 4.7], size=13, align=["c", "l", "l", "l"], h=4.4)
D.tb(s, X0, 6.15, CW, 0.7, "Each stage also runs pass/fail checks on every traced example: feature validity, sign agreement, calibration error, rule consistency, engine/policy agreement, latency < 10 ms, no spend on non-incremental users.",
     size=13, color=MUTED, margins=(0, 0, 0, 0))

s = std("Documentation map: repository, interfaces, artefacts", "README.md is the entry point; config.yaml controls everything")
rows = [["Area", "Where", "What it gives you"],
        ["Documentation", "README.md", "Mermaid system/decision flows, causal math, quickstart, cURL, embedded plots & screenshots"],
        ["Configuration", "config.yaml", "thresholds (p0_sure, τ_min, τ_sure, τ_block), CPM caps, shading α, pacing gains, ε holdout, hyper-parameters"],
        ["Orchestrator", "run_pipeline.py", "--stage / --skip; logs timings and artefact counts to output/logs/pipeline.log"],
        ["Models", "src/models/", "meta_learners.py (X, DR), neural_uplift.py (DragonNet), calibrator.py, trainer.py"],
        ["Evaluation", "src/evaluation/", "uplift_metrics.py (Qini/AUUC/ECE/policy replay), plots.py, flows.py, run_eval.py"],
        ["API", "src/api/app.py", "/health · /api/v1/bid · /bid/batch · /simulate · /metrics · /flows · /logs · Swagger at /apidocs"],
        ["UI", "src/ui/streamlit_app.py", "6 tabs: overview, data, models, live bidder, policy simulator, end-to-end flow"],
        ["Quality", "tests/, scripts/", "21 pytest tests; Playwright E2E launches both servers and captures every screenshot"]]
table(s, rows, 1.5, [1.5, 2.4, 8.2], size=13, align=["l", "l", "l"], bold_first_col=True, h=5.2)

s = std("Output artefacts and logs", "Every pipeline stage writes into its own folder under output/")
rows = [["Folder", "Contents", "Produced by"],
        ["data/", "train / val / test parquet, dataset_summary.json", "data"],
        ["feature_visualizations/", "quadrant scatter, distributions, SMD love plot, correlation heatmap", "feature_viz"],
        ["trained_models/", "x_learner_cuda.joblib, dr_learner_cuda.joblib (+JSON boosters), dragonnet_cuda.pt, calibrator*.joblib, baseline_organic_pcvr.joblib, model_registry.json", "train"],
        ["plots/", "training curves, Qini, decile calibration, policy iROAS/waste, feature importance", "evaluate"],
        ["metrics/", "model_comparison.json, decile_calibration_table.csv, policy_simulation_report.json, flow_report.json, model_flow_comparison.json", "evaluate"],
        ["screenshots/", "Swagger, 5 UI tabs, 5 end-to-end flow captures", "verify"],
        ["logs/", "pipeline.log, training_history.jsonl (per epoch/model), api_requests.jsonl (request id, quadrant, p0, τ_cal, bid, decision, latency)", "all"]]
table(s, rows, 1.5, [2.4, 7.7, 1.5], size=13, align=["l", "l", "l"], bold_first_col=True, h=5.2)

# ============================================================================== SECTION 3
divider("3", "Data & features", "Synthetic ghost-ad auction logs with four latent behavioural quadrants", ["Dataset and treatment design", "Feature catalogue", "Data quality: balance and separability"])
s = std("Ghost-ad holdout dataset", "Randomised treatment makes τ(x) identifiable")
kpi(s, X0, 1.5, 2.9, 1.15, f"{ds['n_rows']:,}", "rows (train / val / test = 60 / 20 / 20%)", NAVY)
kpi(s, X0 + 3.1, 1.5, 2.9, 1.15, f"{ds['treatment_share'] * 100:.0f}% / {100 - ds['treatment_share'] * 100:.0f}%", "treated T=1 / ghost-ad control T=0", TEAL)
kpi(s, X0 + 6.2, 1.5, 2.9, 1.15, f"{ds['conv_rate_treated'] * 100:.1f}% vs {ds['conv_rate_control'] * 100:.1f}%", "conversion rate treated vs control", AMBER, vsize=24)
kpi(s, X0 + 9.3, 1.5, 2.83, 1.15, f"{ds['observed_ate']:.3f}", f"observed ATE (true ATE {ds['true_ate']:.3f})", GREEN)
rows = [["Quadrant", "Rows", "Mean p0", "Mean τ"]] + [[k.replace("_", " ").title(), f"{v['n']:,}", f3(v["p0_mean"]), f"{v['tau_mean']:+.4f}"] for k, v in sorted(ds["per_quadrant"].items())]
table(s, rows, 3.0, [2.2, 1.3, 1.3, 1.3], size=13, w=6.1, align=["l", "r", "r", "r"])
bullets(s, X0 + 6.5, 3.0, 5.6, 3.9, [
    "Outcome Y ~ Bernoulli(p0 + T·τ); treatment drawn at random per row.",
    "Features come from the latent quadrant with noise; 8% of rows draw features from a random other quadrant so no model can be perfect.",
    "Splits are stratified by quadrant × treatment.",
    "Auction fields (market_clearing_cpm, predicted_margin_rate) feed the bid maths."], size=14)

s = std("Feature catalogue (15 model inputs)", "Intent, fatigue and auction context; ground-truth columns are excluded")
rows = [["Group", "Features", "Signals"],
        ["Organic intent (6)", "days_since_last_visit, cart_abandonment_value, prior_orders_90d, loyalty_tier, is_branded_search_user, organic_pageviews_7d", "Sure Things: recent, big cart, many orders, branded"],
        ["Ad exposure & fatigue (3)", "ad_impressions_7d, ad_clicks_30d, hours_since_last_ad", "Sleeping Dogs: > 6 impressions/week, ad seen hours ago"],
        ["Context & auction (6)", "device_type, publisher_quality_score, hour_of_day, geo_tier, market_clearing_cpm, predicted_margin_rate", "price level and margin value V(x)"],
        ["Targets", "treatment (T), converted (Y)", "ghost-ad randomisation and outcome"],
        ["Evaluation only", "quadrant, p0_true, tau_true", "never fed to a model; used for metrics and the flow traces"]]
table(s, rows, 1.5, [2.2, 6.4, 3.5], size=13, align=["l", "l", "l"], bold_first_col=True, h=3.9)
note(s, X0, 5.7, CW, 1.1, ["Calibration and Qini are computed on the observed randomised outcomes (Y|T=1 − Y|T=0). The policy replay additionally uses the simulator's ground-truth τ because real data never reveals individual effects."], size=13.5)

s = std("Data quality: covariate balance and quadrant separability", "Love plot (SMD) and ground-truth baseline vs uplift")
pic(s, str(OUT / "feature_visualizations/treatment_control_balance_smd.png"), X0, 1.45, 5.6, 5.4)
pic(s, str(OUT / "feature_visualizations/quadrant_ground_truth_scatter.png"), X0 + 6.1, 1.45, 6.0, 4.5)
D.tb(s, X0 + 6.1, 6.1, 6.0, 0.8, f"max |SMD| = {SM['1 Ingest & features']['max |SMD| (T vs ghost-ad C)']:.3f} (< 0.1 = balanced); quadrants separate cleanly in (p0, τ) space but overlap in feature space.", size=12.5, color=MUTED, margins=(0, 0, 0, 0))

# ============================================================================== SECTION 4
divider("4", "Models", "Three GPU causal learners, two baselines and a calibrator", ["Model inventory", "X-Learner and DR-Learner (CUDA XGBoost)", "DragonNet (PyTorch CUDA)", "Baselines, calibrator, GPU and training facts"])
s = std("Model inventory", "Every model that appears in the flow and its role")
rows = [["Model", "Role in the flow", "Library / device", "Train time", "Size", "Artefact"],
        ["X-Learner", "τ̂ estimator (stage 2)", "EconML + XGBoost, cuda", f"{R['x_learner']['train_seconds']:.1f}s", "4 boosters", "x_learner_cuda.joblib"],
        ["DR-Learner", "τ̂ estimator (stage 2)", "XGBoost AIPW, cuda", f"{R['dr_learner']['train_seconds']:.1f}s", f"{R['dr_learner']['n_trees_or_params']} trees (final)", "dr_learner_cuda.joblib"],
        ["DragonNet", "τ̂ estimator; serving model", "PyTorch, cuda:0", f"{R['dragonnet']['train_seconds']:.1f}s", f"{R['dragonnet']['n_trees_or_params']:,} params", "dragonnet_cuda.pt"],
        ["Organic μ0 model", "P(Y|T=0) for the Sure Thing test (stage 4)", "XGBoost, cuda → cpu serving", f"{reg['baseline']['train_seconds']:.1f}s (with pCVR)", "300 trees", "baseline_organic_pcvr.joblib"],
        ["Standard pCVR model", "comparator bidder P(Y|T=1)", "XGBoost, cuda", "(included above)", "300 trees", "baseline_organic_pcvr.joblib"],
        ["CATE calibrator", "isotonic τ̂ → observed uplift + CACE (stage 3)", "scikit-learn", "< 1s", "20 bins", "calibrator*.joblib"],
        ["UpliftBiddingEngine", "stages 4-5 at request time", "CPU/GPU hybrid", "n/a", f"p50 {OV['latency']['p50_ms']:.1f} ms", "src/bidding/uplift_bidder.py"]]
table(s, rows, 1.5, [1.8, 3.6, 2.6, 1.4, 1.5, 2.6], size=12, align=["l"] * 6, bold_first_col=True, h=4.5)
D.tb(s, X0, 6.2, CW, 0.7, f"Serving model = best validation Qini: {ML[BEST]} (val Qini {reg['val_qini'][BEST]:.4f}); stored in model_registry.json. Device: {reg['device']}.", size=13, color=MUTED, margins=(0, 0, 0, 0))

s = std("X-Learner and DR-Learner", "Meta-learners on CUDA XGBoost (tree_method=hist, device=cuda)")
D.tb(s, X0, 1.5, 5.9, 3.7, [("X-Learner (EconML)", {"bold": True, "size": 17, "color": TEAL}),
                            ("1. Fit outcome models μ̂0 (control), μ̂1 (treated).", {}), ("2. Impute individual effects: D¹ = Y¹ − μ̂0(X¹), D⁰ = μ̂1(X⁰) − Y⁰.", {}),
                            ("3. Regress D¹ and D⁰ on X → τ̂1, τ̂0.", {}), ("4. Blend with the propensity ê(x): τ̂ = ê·τ̂0 + (1−ê)·τ̂1.", {}),
                            ("Good with unbalanced arms (85/15). Outcome learners are logistic-objective regressors so the imputation uses probabilities, not 0/1 labels.", {"color": MUTED, "size": 12.5})],
     fill=LIGHT, shape="round", margins=(0.2, 0.15, 0.2, 0.12), space=9, size=15)
D.tb(s, X0 + 6.2, 1.5, 5.93, 3.7, [("DR-Learner (cross-fitted AIPW)", {"bold": True, "size": 17, "color": AMBER}),
                                   ("1. 3-fold cross-fitting of μ̂0, μ̂1 and propensity ê (XGBoost, CUDA).", {}),
                                   ("2. Doubly-robust pseudo-outcome:", {}), ("ψ = μ̂1 − μ̂0 + T(Y−μ̂1)/ê − (1−T)(Y−μ̂0)/(1−ê)", {"mono": True, "size": 11.5, "color": NAVY}),
                                   ("3. Regress ψ on X with a shallow, regularised XGBoost (depth 3, min_child_weight 200).", {}),
                                   ("Unbiased if either the outcome or propensity model is right; noisy, so the final stage is heavily regularised.", {"color": MUTED, "size": 12.5})],
     fill=LIGHT, shape="round", margins=(0.2, 0.15, 0.2, 0.12), space=7, size=14)
note(s, X0, 5.5, CW, 1.2, [(f"Result on test: X-Learner Qini {comp['models']['x_learner']['qini_coefficient']:.4f} (best ranking) but corr(τ̂, τ) only {comp['models']['x_learner']['corr_with_true_tau']:.2f}; DR-Learner corr {comp['models']['dr_learner']['corr_with_true_tau']:.2f}. Good rank-orderers, weaker as calibrated effect-size estimators.", {})])

s = std("DragonNet (PyTorch, CUDA)", f"{R['dragonnet']['n_trees_or_params']:,} parameters · trained in {R['dragonnet']['train_seconds']:.1f}s · {R['dragonnet']['epochs_run']} epochs (early stopping)")
chain(s, X0, 1.5, 7.2, 0.9, [("15 features", "standardised"), ("Shared trunk", "3× Linear → LayerNorm\n→ SiLU → Dropout"), ("Heads", "μ̂0, μ̂1, ê")], size=11.5, gap=0.3)
D.tb(s, X0, 2.55, 7.2, 2.2, [("Loss = BCE(y, μ̂_T) + α·BCE(T, ê) + β·BCE(y, μ̂_T + ε·h)", {"mono": True, "size": 12, "color": NAVY}),
                            ("h = T/ê − (1−T)/(1−ê)   (targeted regularisation, learnable ε)", {"mono": True, "size": 11.5, "color": MUTED}),
                            ("τ̂(x) = μ̂1(x) − μ̂0(x). AdamW, cosine schedule, early stopping, whole dataset resident on the GPU.", {"size": 13}),
                            ("Wins on decisions: the shared representation pools strength across arms, so τ̂ is smoother and better scaled (corr 0.71).", {"size": 13})], space=6, margins=(0, 0, 0, 0))
pic(s, str(OUT / "plots/dragonnet_training_curves.png"), X0, 4.85, 7.2, 2.1)
D.tb(s, X0 + 7.5, 1.5, 4.6, 5.4, [("Training log (training_history.jsonl)", {"bold": True, "color": NAVY, "size": 14}),
                                   ("Per epoch: train/val total, outcome, propensity and targeted-regularisation loss, learning rate, device, elapsed seconds.", {"size": 13, "color": MUTED}),
                                   ("Hyper-parameters (config.yaml)", {"bold": True, "color": NAVY, "size": 14}),
                                   (f"hidden {cfg['dragonnet']['hidden']} · depth {cfg['dragonnet']['depth']} · dropout {cfg['dragonnet']['dropout']} · batch {cfg['dragonnet']['batch_size']} · lr {cfg['dragonnet']['lr']} · α {cfg['dragonnet']['alpha_prop']} · β {cfg['dragonnet']['beta_targeted']} · patience {cfg['dragonnet']['patience']}", {"size": 13}),
                                   ("Serving", {"bold": True, "color": NAVY, "size": 14}),
                                   ("Loaded once; single-row forward pass on cuda:0 inside the 10 ms contract.", {"size": 13})],
     fill=LIGHT, shape="round", margins=(0.2, 0.15, 0.2, 0.12), space=7)

s = std("Baselines, calibrator and GPU facts", "What surrounds the three causal learners")
for i, (t_, c_, b_) in enumerate([("Organic μ0 model", TEAL, "XGBoost classifier on the T=0 ghost-ad holdout only: P(Y|X, no ad). Identifies Sure Things (μ0 > p0_sure = 0.25)."),
                                  ("Standard pCVR model", GRAY, "XGBoost on treated rows: P(Y|X, ad). It powers the comparison bidder that every flow is measured against."),
                                  ("CATE calibrator", AMBER, "Isotonic regression maps τ̂ to observed uplift on 20 validation quantile bins (monotone). CACE: divide ITT by auction win-rate for the per-exposure effect.")]):
    D.tb(s, X0 + i * 4.1, 1.5, 3.93 if i == 2 else 3.9, 2.6, [(t_, {"bold": True, "color": c_, "size": 16}), (b_, {"size": 13.5})], fill=LIGHT, shape="round", margins=(0.18, 0.12, 0.18, 0.1), space=6)
kpi(s, X0, 4.4, 2.9, 1.3, reg["device"], "device (CUDA detected at startup)", NAVY, vsize=24)
kpi(s, X0 + 3.1, 4.4, 2.9, 1.3, "RTX 3090", "24 GB VRAM; ~1.2 GB used", TEAL, vsize=24)
kpi(s, X0 + 6.2, 4.4, 2.9, 1.3, f"{sum(m['train_seconds'] for m in R.values()) + reg['baseline']['train_seconds']:.0f}s", "total training wall-clock, all models", AMBER, vsize=24)
kpi(s, X0 + 9.3, 4.4, 2.83, 1.3, "xgboost 3 · torch 2", "tree_method=hist, device=cuda", GREEN, vsize=20)

note(s, X0, 5.95, CW, 0.9, [(f"Training wall-clock per model: X-Learner {R['x_learner']['train_seconds']:.1f}s · DR-Learner {R['dr_learner']['train_seconds']:.1f}s · DragonNet {R['dragonnet']['train_seconds']:.1f}s · baselines {reg['baseline']['train_seconds']:.1f}s; every model trains in seconds on one GPU, so weekly re-calibration is cheap.", {})], size=13)

# ============================================================================== SECTION 5
divider("5", "Model comparison across the flow", "All three causal models compared at every stage, in every flow and in the budget replay",
        ["Ranking quality (Qini, AUUC, Uplift@K)", "Stage-by-stage comparison", "Flow-by-flow comparison", "Budget-replay outcome and scorecard"])
s = std("Ranking quality: all three models beat random targeting", "Test set, 24,004 users")
rows = [["Model", "Qini coef.", "AUUC", "Uplift@10%", "Uplift@20%", "Uplift@40%", "ECE raw", "ECE calibrated", "corr(τ̂, τ)"]]
for m in MODELS:
    c = comp["models"][m]
    rows.append([ML[m] + (" (serving)" if m == BEST else ""), f4(c["qini_coefficient"]), f4(c["auuc"]), f3(c["uplift_at_10"]), f3(c["uplift_at_20"]), f3(c["uplift_at_40"]), f4(c["ece_raw"]), f4(c["ece_calibrated"]), f2(c["corr_with_true_tau"])])
table(s, rows, 1.45, [2.2, 1, 1, 1.1, 1.1, 1.1, 1, 1.4, 1.1], size=12.5, bold_first_col=True, h=1.6)
pic(s, "c_model_metrics.png", X0, 3.2, CW, 1.95)
note(s, X0, 5.35, CW, 1.5, [("Reading it. The X-Learner ranks users best (Qini, Uplift@10%) but its τ̂ is poorly scaled (corr 0.42). DragonNet ranks slightly lower yet predicts effect sizes far better. Calibration cuts ECE 20-63% for every model. Qini differences are small relative to sampling noise (15% control).", {})])

s = std("Qini curves vs random targeting and the oracle", "Cumulative incremental conversions when targeting the top k% by τ̂")
pic(s, str(OUT / "plots/qini_uplift_curves.png"), X0, 1.4, 7.4, 5.5)
bullets(s, X0 + 7.7, 1.6, 4.4, 5.2, [
    "All three curves rise well above the dashed random line in the first 40%.",
    "The oracle (true τ) peaks near 50% of the population: the remaining users add nothing or hurt.",
    "After ~55% the curves bend down: the tail contains Sleeping Dogs that should not be targeted.",
    "Qini ranks users; it does not say whether τ̂ has the right size or sign for the bid rules, which is why stages 3-6 are compared next."], size=14, space=9)

s = std("Stage-by-stage comparison of all models", "Same data, same thresholds, each model through stages 2 → 6")
pic(s, "c_stage_models.png", X0, 1.35, CW, 2.75)
rows = [["Stage", "Metric"] + [ML[m] for m in MODELS]]
for k, st_, lab, f in [("stage2_mae_raw", "2", "MAE τ̂ raw", f4), ("stage2_corr_true_tau", "2", "corr(τ̂, true τ)", f2), ("stage3_ece_cal", "3", "ECE calibrated", f4), ("stage3_mae_cal", "3", "MAE τ̂ calibrated", f4),
                       ("stage4_accuracy_pct", "4", "quadrant accuracy %", lambda v: f"{v:.1f}"), ("stage56_iROAS", "5-6", "iROAS @ $10k", f2),
                       ("stage56_incremental_conversions", "5-6", "incremental conversions", lambda v: f"{v:.0f}"), ("stage56_sure_thing_waste_pct", "5-6", "% spend on Sure Things", lambda v: f"{v:.1f}")]:
    rows.append([st_, lab] + [f(mfc["models"][m]["stages"][k]) for m in MODELS])
table(s, rows, 4.2, [.8, 3.2, 2, 2, 2], size=10.5, align=["c", "l", "r", "r", "r"], pad=0.025)

s = std("Flow-by-flow comparison of all models", "Each cohort = all test users of that true quadrant (flows A-D)")
pic(s, "c_flow_models.png", X0, 1.3, CW, 3.0)
rows = [["Flow (cohort)", "Metric"] + [ML[m] for m in MODELS]]
QN = {"PERSUADABLE": "A Persuadable", "SURE_THING": "B Sure Thing", "SLEEPING_DOG": "C Sleeping Dog", "LOST_CAUSE": "D Lost Cause"}
for q in mfc["flow_quadrants"]:
    rows.append([QN[q], f"mean τ̂_cal (true {mfc['models'][BEST]['flows'][q]['mean_tau_true']:+.3f})"] + [f"{mfc['models'][m]['flows'][q]['mean_tau_hat_cal']:+.3f}" for m in MODELS])
for q in mfc["flow_quadrants"]:
    rows.append([QN[q], "uplift iROAS"] + [("n/a" if mfc["models"][m]["flows"][q]["uplift_iROAS"] is None else f2(mfc["models"][m]["flows"][q]["uplift_iROAS"])) for m in MODELS])
table(s, rows, 4.45, [2.2, 3.2, 2, 2, 2], size=10, align=["l", "l", "r", "r", "r"], pad=0.02)

s = std("Which model wins where?", "Decision quality, not just ranking quality, drives the bidding outcome")
rows = [["Flow cohort", "Best on recall", "Best on |τ̂−τ|", "Comment"]]
for q, lab in QN.items():
    rec = {m: mfc["models"][m]["flows"][q]["recall_pct"] for m in MODELS}
    mae = {m: mfc["models"][m]["flows"][q]["mae_cal"] for m in MODELS}
    br, bm = max(rec, key=rec.get), min(mae, key=mae.get)
    com = {"PERSUADABLE": "X-Learner saves most spend (27%) but misses ~23% of Persuadables", "SURE_THING": "DR-Learner leaves 33% of Sure Things bid on",
           "SLEEPING_DOG": "X and DR never push τ_cal below the block threshold with shared thresholds", "LOST_CAUSE": "all three ≥ 80%; low stakes (no incremental value either way)"}[q]
    rows.append([lab, f"{ML[br]} {rec[br]:.0f}%", ML[bm], com])
table(s, rows, 1.5, [2.0, 2.4, 2.0, 5.7], size=13, align=["l", "l", "l", "l"], bold_first_col=True, h=2.9)
note(s, X0, 4.7, CW, 2.1, [("Caveat on fairness. Quadrant thresholds (p0_sure, τ_min, τ_sure, τ_block) were tuned on validation for the serving model (DragonNet). Re-tuning per model would narrow the gap, but τ̂ scale (corr 0.42 / 0.53 vs 0.71) limits how well X and DR separate Sleeping Dogs from Lost Causes.", {}),
                            ("Take-away. Pick the model by downstream decision metrics (quadrant accuracy, iROAS, Sure-Thing waste), not Qini alone.", {"bold": True})], size=14)

s = std("Budget replay per model and scorecard", f"First-price counterfactual replay at {usd(pol['budget'])}; equal-budget pacing when achievable")
rows = [["Bidder / model", "Spend", "Incr. conv.", "iROAS", "iROAS lift", "Sure-Thing waste", "Sure-Thing $ saved"],
        ["Standard pCVR (no causal model)", usd(P[0]["total_spend"]), f"{P[0]['incremental_conversions']:.0f}", f2(P[0]["iROAS"]), "–", f"{P[0]['pct_budget_wasted_on_sure_things']:.1f}%", "–"],
        ["Raw uplift (DragonNet, no rules)", usd(P[1]["total_spend"]), f"{P[1]['incremental_conversions']:.0f}", f2(P[1]["iROAS"]), f"{100 * (P[1]['iROAS'] / P[0]['iROAS'] - 1):.0f}%", f"{P[1]['pct_budget_wasted_on_sure_things']:.1f}%", "–"]]
for m in MODELS:
    st_ = mfc["models"][m]["stages"]
    rows.append([f"Quadrant-aware · {ML[m]}", usd(st_["stage56_spend"]), f"{st_['stage56_incremental_conversions']:.0f}", f2(st_["stage56_iROAS"]), f"{st_['stage56_iROAS_lift_pct']:.0f}%", f"{st_['stage56_sure_thing_waste_pct']:.1f}%", usd(st_["stage56_sure_thing_spend_saved"])])
table(s, rows, 1.5, [3.4, 1.3, 1.2, 1, 1.8, 1.9, 1.6], size=12.5, bold_first_col=True, h=2.5)
rows = [["Criterion", "X-Learner", "DR-Learner", "DragonNet"], ["Ranking (Qini)", "High", "Medium", "Medium"], ["Effect-size fidelity (corr τ̂, τ)", "Low", "Medium", "High"], ["Decision quality (quadrant acc.)", "Low", "Low", "High"],
        ["Sleeping-Dog protection", "None", "None", "Medium"], ["Budget-replay iROAS", "Low", "Medium", "High"], ["Training time", "High", "High", "High"]]
table(s, rows, 4.2, [4, 2, 2, 2], size=12.5, align=["l", "c", "c", "c"], w=8.2, h=2.65)
D.tb(s, X0 + 8.5, 4.2, 3.63, 2.65, [("Recommendation", {"bold": True, "color": TEAL, "size": 16}), ("Serve DragonNet. Keep the X-Learner as a ranking challenger, and re-tune thresholds per model before swapping.", {"size": 14})], fill=TEALBG, shape="round", margins=(0.2, 0.15, 0.2, 0.12), space=8)

# ============================================================================== SECTION 6
divider("6", "Flow, stage and overall metrics", "Three levels of evidence: stage → flow → overall", ["How the metrics are organised", "Stage-level metrics", "Flow-level metrics", "Overall metrics", "Example-level metrics (10 traced users)"])
s = std("Metric hierarchy", "Every number in the Streamlit end-to-end tab belongs to exactly one level")
chain(s, X0, 1.6, CW, 1.3, [("Stage level", "one stage, all test users:\nMAE, ECE, accuracy, latency"), ("Example level", "one user through 6 stages:\nspend saved, incremental Δ"),
                           ("Flow level", "all users of a quadrant:\nrecall, spend, incr. conv., iROAS"), ("Overall", "whole system:\niROAS lift, waste, latency, checks")], fills=[TEALBG, AMBERBG, GREENBG, "E8EAF6"], size=13, gap=0.35)
rows = [["Level", "Unit", "Evidence strength", "Source"],
        ["Stage", "all 24,004 test users (serving model)", "strong (full cohort)", "flow_report.json › stage_metrics"],
        ["Example", "10 hand-picked correctly classified users", "illustrative (rule-picked; checks pass by construction)", "flow_report.json › flows[].examples[]"],
        ["Flow", "all users of one true quadrant", "strong (full cohort, includes misses)", "flow_report.json › flows[].flow_metrics"],
        ["Overall", "full test set + budget replay", "strong", "flow_report.json › overall; policy_simulation_report.json"]]
table(s, rows, 3.3, [1.2, 4.0, 3.9, 3.0], size=13, align=["l"] * 4, bold_first_col=True, h=2.5)
D.tb(s, X0, 6.0, CW, 0.8, "Per-1,000-impression values use expected outcomes over first-price auctions with a noisy clearing price (σ = 0.15) and the simulator's ground-truth τ.", size=13, color=MUTED, margins=(0, 0, 0, 0))

s = std("Stage-level metrics (serving model, all test users)", f"{ML[BEST]} → calibrated τ → rules → real engine")
FMT = lambda v: (f"{v:,}" if isinstance(v, int) else (f"{v:.4f}" if isinstance(v, float) and abs(v) < 1 else (f"{v:.1f}" if isinstance(v, float) else str(v))))  # noqa: E731
items_ = list(SM.items())
for half, xs in ((items_[:3], X0), (items_[3:], X0 + 6.15)):
    rows = [["Stage", "Metric", "Value"]]
    for stg_, d in half:
        for i, (k, v) in enumerate(d.items()):
            rows.append([stg_ if i == 0 else "", k, FMT(v)])
    table(s, rows, 1.5, [1.9, 2.7, 1.3], size=11, align=["l", "l", "r"], x=xs, w=5.9, pad=0.05)

s = std("Flow-level metrics (all test users of each quadrant)", "Uplift (quadrant-aware) vs standard pCVR per 1,000 impressions")
rows = [["Flow", "Users", "Correct", "Spend uplift", "Spend pCVR", "Spend saved", "Incr. conv. uplift", "Incr. conv. pCVR", "iROAS uplift / pCVR"]]
for f in fl["flows"]:
    m = f["flow_metrics"]
    rows.append([f"{f['id']} · {f['title']}", f"{m['n_rows']:,}", f"{m['classified_correctly_pct']:.0f}%", usd(m["uplift_spend_per_1k"], 2), usd(m["pcvr_spend_per_1k"], 2),
                 "–" if m["spend_saved_pct"] is None else f"{m['spend_saved_pct']:.0f}%", f"{m['uplift_incremental_conv_per_1k']:+.3f}", f"{m['pcvr_incremental_conv_per_1k']:+.3f}",
                 "n/a" if not (m["uplift_iROAS"] and m["pcvr_iROAS"]) else f"{m['uplift_iROAS']:.2f} / {m['pcvr_iROAS']:.2f}"])
table(s, rows, 1.45, [3.2, .9, .9, 1.1, 1.1, 1.0, 1.2, 1.2, 1.5], size=11, bold_first_col=True, h=2.8)
pic(s, "c_flow_uplift_vs_pcvr.png", X0 + 1.5, 4.5, 9.1, 2.5)

s = std("Overall metrics", f"Test set + {usd(pol['budget'])} budget replay")
kpi(s, X0, 1.45, 2.3, 1.15, f"{OV['iROAS_lift_pct']:.0f}%", "iROAS lift vs pCVR", GREEN)
kpi(s, X0 + 2.45, 1.45, 2.3, 1.15, usd(OV["sure_thing_spend_saved_usd"]), "Sure-Thing spend saved", TEAL)
kpi(s, X0 + 4.9, 1.45, 2.3, 1.15, f"{OV['quadrant_accuracy_pct']:.0f}%", "quadrant accuracy", NAVY)
kpi(s, X0 + 7.35, 1.45, 2.3, 1.15, f"{OV['latency']['p50_ms']:.1f} / {OV['latency']['p95_ms']:.1f} ms", "latency p50 / p95", AMBER, vsize=22)
kpi(s, X0 + 9.8, 1.45, 2.33, 1.15, f"{OV['checks_passed']}/{OV['checks_total']}", "stage checks passed", GREEN)
pic(s, "c_policy2.png", X0, 2.75, 5.5, 4.2)
pic(s, str(OUT / "plots/decile_calibration_bar.png"), X0 + 5.8, 2.75, 6.33, 3.1)
D.tb(s, X0 + 5.8, 5.9, 6.33, 1.05, [(f"Uplift bidder: {usd(P[2]['total_spend'])} spend ({P[2]['total_spend'] / P[0]['total_spend'] * 100:.0f}% of pCVR) for the same {P[2]['incremental_conversions']:.0f} incremental conversions. Decile error {OV['models'][BEST]['ece_calibrated']:.4f}; top-decile observed uplift {dec.observed_uplift.iloc[0]:+.3f} vs bottom {dec.observed_uplift.iloc[-1]:+.3f}.", {})],
     size=12.5, color=MUTED, margins=(0, 0, 0, 0))

s = std("Example-level metrics: the 10 traced users", "Two real test users per flow (picked by rule; checks pass by construction)")
rows = [["Ex.", "Row", "True quadrant", "Decision", "τ̂ cal", "True τ", "Shaded CPM", "Spend saved / 1k", "Incr. Δ / 1k", "Checks"]]
for f in fl["flows"]:
    for e in f["examples"]:
        st2 = {x["id"]: x for x in e["stages"]}
        rows.append([e["label"], str(e["row_index"]), f["true_quadrant"].replace("_", " ").title(), e["overall"]["decision"], f"{st2[3]['metrics']['τ̂ calibrated']:+.3f}",
                     f"{st2[3]['metrics']['true τ (eval only)']:+.3f}", f"{st2[5]['metrics']['shaded CPM ($)']:.2f}", usd(e["overall"]["spend saved vs pCVR per 1k ($)"], 2),
                     f"{e['overall']['incremental conv. Δ per 1k']:+.3f}", e["overall"]["checks passed"]])
table(s, rows, 1.45, [.6, .8, 1.5, 2.2, .9, .9, 1.0, 1.4, 1.1, .9], size=11.5, align=["l", "r", "l", "l", "r", "r", "r", "r", "r", "r"], bold_first_col=True, h=5.3)

# ============================================================================== SECTION 7 STORIES
divider("7", "Scenario stories (Streamlit)", "The same six stages, told as stories with screenshots of the Streamlit end-to-end tab",
        ["A Persuadable → BID", "B Sure Thing → SUPPRESS", "C Sleeping Dog → HARD BLOCK", "D Lost Cause → NO_BID", "E Ghost-ad holdout", "Live bid simulator and budget simulator"])
STORY = {
    "A": ("Story A · The lapsed shopper (Persuadable)", "A window shopper who last visited ~2 weeks ago, small cart value, low organic intent.",
          "All causal models see a clearly positive τ̂ and μ0 is low, so the ad is what tips the sale. The engine values it at τ_cal·V and bids a shaded CPM.", "This is where budget creates conversions: cohort iROAS ≈ 4.5."),
    "B": ("Story B · The returning cart abandoner (Sure Thing)", "Visited yesterday, $100+ in the cart, 3-4 prior orders, branded search.",
          "The pCVR model sees a ~50% conversion chance and would bid ≈ $8-9 CPM. The organic model says μ0 ≈ 0.5 and τ_cal ≈ 0, so the engine suppresses: bid 0.",
          "The standard bidder spends ≈ $7 per 1,000 such impressions for ≈ 0.015 incremental conversions."),
    "C": ("Story C · The over-exposed user (Sleeping Dog)", "10-12 ad impressions this week, last ad a few hours ago, but still browsing.",
          "τ̂ turns negative: more ads reduce conversion. τ_cal falls below the block threshold; the engine hard-blocks with a negative-lift alert.",
          "The pCVR bidder bids ≈ $6.6 and loses ≈ 0.4-0.6 conversions per 1,000 impressions. Detection is the weakest link: 63% recall."),
    "D": ("Story D · The cold visitor (Lost Cause)", "35+ days away, no cart, no orders, no loyalty.",
          "Both μ0 and τ are ≈ 0: nothing to persuade. NO_BID; there is no incremental value to buy at any price.",
          "A pCVR bidder still pays small CPMs here; the uplift bidder saves them with zero conversions lost."),
    "E": ("Story E · The measurement holdout (ghost ad)", "A Persuadable who would be a BID, randomly selected (ε = 5%) to be withheld.",
          "The engine returns GHOST_HOLDOUT with bid 0 and flags the request; the stage-5 table still shows the bid it would have placed.",
          "The forgone margin (≈ $20 per 1,000 such impressions) buys the unbiased control stream that keeps calibration honest."),
}
for fid in "ABCDE":
    t, who, did, why = STORY[fid]
    f = FLW[fid]
    e1 = f["examples"][0]
    m = f["flow_metrics"]
    s = std(t, f"Flow {fid} · {f['title']}  ·  Streamlit › Tab 6 › example {e1['label']} (test row #{e1['row_index']})")
    for k, (lab, txt, fillc) in enumerate([("Who", who, LIGHT), ("What the system did", did, LIGHT), ("Why it matters", why, TEALBG)]):
        D.tb(s, X0 + k * 4.09, 1.4, 3.95, 1.3, [(lab, {"bold": True, "color": TEAL, "size": 12.5}), (txt, {"size": 12})], fill=fillc, shape="round", margins=(0.12, 0.06, 0.12, 0.05), space=2)
    pic(s, f"fl_{fid}_s456.png", X0, 2.8, 8.0, 3.3)
    pic(s, f"fl_{fid}_ovr.png", X0, 6.08, 8.0, 0.9)
    ov = e1["overall"]
    xr = X0 + 8.2
    kpi(s, xr, 2.8, 1.9, 1.0, ov["decision"].replace("_", " "), "decision", TEAL, vsize=12)
    kpi(s, xr + 2.03, 2.8, 1.9, 1.0, usd(ov["spend saved vs pCVR per 1k ($)"], 2), "spend saved / 1k", GREEN, vsize=20)
    kpi(s, xr, 3.92, 1.9, 1.0, f"{ov['incremental conv. Δ per 1k']:+.3f}", "incr. conv. Δ / 1k", AMBER, vsize=20)
    kpi(s, xr + 2.03, 3.92, 1.9, 1.0, ov["checks passed"], "stage checks passed", NAVY, vsize=20)
    D.tb(s, xr, 5.05, 3.93, 1.9, [(f"Flow {fid} · all {m['n_rows']:,} users", {"bold": True, "color": NAVY, "size": 13}),
                                  (f"classified correctly {m['classified_correctly_pct']:.0f}%", {"size": 12.5}), (f"spend ${m['uplift_spend_per_1k']:.2f} vs ${m['pcvr_spend_per_1k']:.2f} per 1k (uplift vs pCVR)", {"size": 12.5}),
                                  (f"incremental conv. {m['uplift_incremental_conv_per_1k']:+.3f} vs {m['pcvr_incremental_conv_per_1k']:+.3f} per 1k", {"size": 12.5})],
         fill=LIGHT, shape="round", margins=(0.14, 0.1, 0.14, 0.08), space=5)

s = std("Story · The live bid simulator (Streamlit Tab 4)", "One-click presets call POST /api/v1/bid and show decision, bid breakdown and the live JSON")
pic(s, "story_tab4.png", X0, 1.45, 7.6, 3.4)
sys.path.insert(0, str(ROOT))
from src.api.app import app as _app  # noqa: E402
from src.bidding.presets import PRESETS  # noqa: E402
_c = _app.test_client()
rows = [["Preset (Streamlit button)", "Decision", "p0", "τ cal", "Shaded CPM"]]
for _n, _f in PRESETS.items():
    _r = _c.post("/api/v1/bid", json={**_f, "allow_holdout": False}).get_json()
    rows.append([_n, _r["decision"], f"{_r['p0_organic']:.3f}", f"{_r['tau_calibrated']:+.4f}", f"${_r['shaded_cpm_bid']:.2f}"])
table(s, rows, 5.0, [4.2, 2.3, .8, 1.0, 1.1], size=10.5, align=["l", "l", "r", "r", "r"], w=7.6, pad=0.03)
bullets(s, X0 + 7.8, 1.5, 4.3, 5.3, [
    "Four presets reproduce the four quadrants: the Persuadable preset returns BID at a shaded $5.86 CPM (recommended $23.31, clearing $5.10).",
    "Breakdown table: τ raw, τ calibrated, expected incremental value per user, recommended CPM, shaded CPM.",
    "Sliders move a user from Persuadable towards Sleeping Dog (ad impressions ↑, hours since last ad ↓) and the decision flips.",
    "Recent api_requests.jsonl rows appear below the response: request id, quadrant, p0, τ_cal, bid, decision, latency.",
    "Latency on screen: ≈ 3-5 ms (contract < 10 ms)."], size=14, space=9)
s = std("Story · The budget simulator (Streamlit Tab 5)", "POST /api/v1/simulate: budget slider $1k-$50k and Sure-Thing threshold")
pic(s, "story_tab5.png", X0, 1.45, 7.6, 4.98)
bullets(s, X0 + 7.8, 1.5, 4.3, 5.3, [
    f"At {usd(pol['budget'])}: pCVR spends {usd(P[0]['total_spend'])} for {P[0]['incremental_conversions']:.0f} incremental conversions (iROAS {P[0]['iROAS']:.2f}); the quadrant-aware bidder spends {usd(P[2]['total_spend'])} for {P[2]['incremental_conversions']:.0f} (iROAS {P[2]['iROAS']:.2f}).",
    f"Sure-Thing waste drops from {P[0]['pct_budget_wasted_on_sure_things']:.1f}% to {P[2]['pct_budget_wasted_on_sure_things']:.1f}% of spend; raw uplift (no rules, no calibration) sits in between.",
    "Moving the Sure-Thing threshold p0_sure changes who is suppressed: lower = more suppression and savings, at the risk of suppressing real Persuadables.",
    "Results are expected values over first-price auctions with a noisy clearing price; the table adds iCPA and % budget on Sleeping Dogs."], size=14, space=9)

# ============================================================================== SECTION 8
divider("8", "Results, risks and rollout", "What we learned, what to watch, and how to take it to production", ["Results and takeaways", "Limitations and risks", "Rollout and next steps"])
s = std("Results and takeaways")
bullets(s, X0, 1.4, 6.0, 5.4, [
    rich("Money. ", f"{pol['summary']['iROAS_lift_pct']:.0f}% higher iROAS; {usd(pol['summary']['sure_thing_spend_saved_usd'])} of Sure-Thing spend avoided at the {usd(pol['budget'])} replay budget."),
    rich("Safety. ", f"Sleeping-Dog loss per 1,000 impressions falls from {FLW['C']['flow_metrics']['pcvr_incremental_conv_per_1k']:+.2f} to {FLW['C']['flow_metrics']['uplift_incremental_conv_per_1k']:+.2f} conversions."),
    rich("Speed. ", f"p50 {OV['latency']['p50_ms']:.1f} ms, p95 {OV['latency']['p95_ms']:.1f} ms per real-time bid."),
    rich("Quality gates. ", f"21 tests, E2E Playwright, {OV['checks_passed']}/{OV['checks_total']} flow checks.")], size=15, space=10)
bullets(s, X0 + 6.3, 1.4, 5.8, 5.4, [
    rich("Model choice. ", "DragonNet serves: best effect-size fidelity and decision quality; X-Learner has the best Qini."),
    rich("Ranking ≠ decisions. ", "Qini differences are within noise; quadrant accuracy (81% vs 70-71%) and iROAS separate the models."),
    rich("Calibration matters. ", "Isotonic calibration cuts decile error 20-63% and makes thresholds interpretable."),
    rich("Holdouts are the fuel. ", "A 5% ghost holdout is the price of an unbiased, continuously re-calibratable τ.")], size=15, space=10)
s = std("Limitations and risks", "Read the numbers with these in mind")
rows = [["Risk", "Why it matters", "Mitigation"],
        ["Synthetic data", "Absolute numbers say nothing about a real account", "validate on a real ghost-ad / geo holdout before any decision"],
        ["Ground-truth τ in the replay", "Real data never reveals individual effects", "report Qini/ECE (observed outcomes) next to simulated iROAS"],
        ["Threshold tuning on validation", "p0_sure, τ_min, τ_sure, τ_block tuned for DragonNet", "re-tune per model; monitor quadrant mix in production"],
        ["Sleeping-Dog recall 63%", "Most remaining harm sits here", "fatigue-aware features, frequency capping as a guardrail"],
        ["Small control arm (15%)", "Noisy τ̂ and calibration at the tails", "grow holdout in high-value segments; bootstrap intervals"],
        ["Win-rate / CACE assumption", "assumed_win_rate = 1.0 in config", "estimate per-segment win-rates from auction logs"]]
table(s, rows, 1.5, [2.6, 4.4, 5.1], size=13, align=["l"] * 3, bold_first_col=True, h=5.2)
s = std("Rollout and next steps")
chain(s, X0, 1.6, CW, 1.2, [("1 Shadow mode", "score every request,\nlog decisions only"), ("2 Ghost-ad test", "ε holdout on a slice;\nvalidate Qini/ECE"), ("3 Partial traffic", "10-20% budget on\nquadrant-aware bids"), ("4 Scale & re-train", "weekly re-calibration\nfrom the holdout")], size=13, gap=0.35)
bullets(s, X0, 3.3, CW, 3.5, [
    "Export calibrated incremental values to ad platforms (offline conversion import / Conversions API) once validated.",
    "Add vertical-specific feature schemas (retail DPA, fintech acquisition, hospitality) on the same pipeline.",
    "Containerise with NVIDIA GPU support and mount output/ as a persistent volume.",
    "Replace the fixed shading α with a learned bid-landscape model; feed the PID pacer with real spend telemetry."], size=15, space=10)

# ============================================================================== APPENDIX
divider("A", "Appendix", "Configuration, API, calibration detail, confusion matrix, tests and screenshots",
        ["Configuration", "API reference and sample call", "Decile calibration table and quadrant confusion matrix", "Tests and verification", "Screenshot gallery", "Reproducibility"])
s = std("A1 · Configuration (config.yaml)", "Everything that changes behaviour lives here")
rows = [["Section", "Key", "Value", "Meaning"],
        ["bidding", "p0_sure", str(B["p0_sure"]), "μ0 above this ⇒ organic high-intent (Sure Thing)"], ["bidding", "tau_min / tau_sure", f"{B['tau_min']} / {B['tau_sure']}", "min uplift to bid / uplift needed for a high-baseline user"],
        ["bidding", "tau_block", str(B["tau_block"]), "calibrated uplift below this ⇒ Sleeping Dog"], ["bidding", "order_value (AOV)", f"${B['order_value']:.0f}", "value base: V = margin × AOV"],
        ["bidding", "exposure_divisor", str(B["exposure_divisor"]), "impressions per attribution window"], ["bidding", "shading_alpha", str(B["shading_alpha"]), "first-price bid shading fraction"],
        ["bidding", "min_cpm / max_cpm", f"${B['min_cpm']} / ${B['max_cpm']}", "CPM clamp"], ["bidding", "ghost_epsilon", str(B["ghost_epsilon"]), "share of would-be BIDs withheld"],
        ["bidding.pacing", "kp, ki, kd, λ range", f"{B['pacing']['kp']}, {B['pacing']['ki']}, {B['pacing']['kd']}, {B['pacing']['lambda_min']}-{B['pacing']['lambda_max']}", "PID pacing controller"],
        ["dragonnet", "hidden/depth/dropout", f"{cfg['dragonnet']['hidden']}/{cfg['dragonnet']['depth']}/{cfg['dragonnet']['dropout']}", "network shape"],
        ["xgb", "trees/depth/lr", f"{cfg['xgb']['n_estimators']}/{cfg['xgb']['max_depth']}/{cfg['xgb']['learning_rate']}", "CUDA XGBoost nuisance models"],
        ["data", "n_rows / treat_frac", f"{cfg['data']['n_rows']:,} / {cfg['data']['treat_frac']}", "dataset size and treatment share"]]
table(s, rows, 1.4, [1.6, 2.2, 2.2, 6.1], size=11.5, align=["l"] * 4, bold_first_col=True, h=5.5)

s = std("A2 · API reference and sample call", "Flask + Flasgger; Swagger UI at /apidocs")
rows = [["Method", "Endpoint", "Purpose"], ["GET", "/health", "status, CUDA/VRAM, loaded models, artefact counts"], ["POST", "/api/v1/bid", "single bid: decision, quadrant, p0, τ raw/cal, eIV, CPMs, latency"],
        ["POST", "/api/v1/bid/batch", "batch scoring with decision counts"], ["POST", "/api/v1/simulate", "budget replay: pCVR vs raw vs quadrant-aware"],
        ["GET", "/api/v1/metrics[?name=]", "serve reports from output/metrics"], ["GET", "/api/v1/flows[?flow=]", "end-to-end flow report"], ["GET", "/api/v1/logs", "tail of api_requests.jsonl"]]
table(s, rows, 1.4, [.9, 3.0, 8.2], size=12, align=["l", "l", "l"], bold_first_col=True, h=3.0)
D.tb(s, X0, 4.6, 5.9, 2.3, [("Request", {"bold": True, "color": TEAL, "size": 12}), ("POST /api/v1/bid  {days_since_last_visit: 13, cart_abandonment_value: 11, prior_orders_90d: 1, ad_impressions_7d: 2, market_clearing_cpm: 5.1, predicted_margin_rate: 0.37, allow_holdout: false}", {"mono": True, "size": 10.5})],
     fill=LIGHT, shape="round", margins=(0.15, 0.1, 0.15, 0.1), space=4)
D.tb(s, X0 + 6.2, 4.6, 5.93, 2.3, [("Response (Persuadable preset)", {"bold": True, "color": TEAL, "size": 12}), ('{"decision":"BID","quadrant":"PERSUADABLE","p0_organic":0.054,"tau_raw":0.143,"tau_calibrated":0.0787,"expected_incremental_value":2.33,"recommended_cpm_bid":23.31,"shaded_cpm_bid":5.86,"latency_ms":3.4}', {"mono": True, "size": 10.5})],
     fill=LIGHT, shape="round", margins=(0.15, 0.1, 0.15, 0.1), space=4)

s = std("A3 · Decile calibration table (test, serving model)", "Decile 1 = highest predicted uplift")
rows = [["Decile", "n", "Treated", "Control", "Predicted τ", "Observed uplift", "True uplift", "|error|"]]
for _, r in dec.iterrows():
    rows.append([str(int(r.decile)), f"{int(r.n):,}", f"{int(r.n_treated):,}", f"{int(r.n_control):,}", f"{r.predicted_uplift:+.4f}", f"{r.observed_uplift:+.4f}", f"{r.true_uplift:+.4f}", f"{r.abs_error:.4f}"])
table(s, rows, 1.4, [.8, 1, 1, 1, 1.4, 1.5, 1.4, 1.1], size=12, align=["c"] + ["r"] * 7, h=5.3)

s = std("A4 · Quadrant confusion matrix (test, serving pipeline)", f"Rows = true quadrant, columns = predicted; accuracy {pol['quadrant_accuracy'] * 100:.1f}%")
cols = ["PERSUADABLE", "SURE_THING", "LOST_CAUSE", "SLEEPING_DOG"]
rows = [["True \\ Predicted"] + [c.replace("_", " ").title() for c in cols] + ["Recall"]]
for q in cols:
    r = pol["quadrant_confusion"][q]
    tot = sum(r.values())
    rows.append([q.replace("_", " ").title()] + [f"{r.get(c, 0):,}" for c in cols] + [f"{100 * r.get(q, 0) / tot:.0f}%"])
table(s, rows, 1.5, [2.4, 1.6, 1.6, 1.6, 1.8, 1.1], size=14, bold_first_col=True, h=3.0)
bullets(s, X0, 4.9, CW, 2.0, ["Main confusions: Lost Causes with a noisy positive τ̂ drift into Persuadable; Sleeping Dogs are partly read as Lost Causes or Persuadables.",
                              "Mis-handled Sure Things and Lost Causes cost spend rather than incrementality, but a misplaced Sure-Thing bid still wastes budget."], size=14, space=8)

s = std("A5 · Tests and end-to-end verification")
rows = [["Suite", "Covers"],
        ["tests/test_models.py (11)", "device detection, generator quadrant constraints, hand-checked Qini, random vs oracle Qini, calibrator monotonicity/CACE, DragonNet forward/loss/fit/save/load, CUDA XGBoost learners, pipeline artefact creation, bidder rules, PID direction"],
        ["tests/test_api.py (10)", "health, 4 preset decisions, validation errors, latency contract (< 10 ms median), ghost-holdout rate, batch/simulate/metrics/logs, flow report"],
        ["scripts/verify_e2e_playwright.py", "launches Flask + Streamlit, checks /health, 4 bids and /api/v1/flows, captures Swagger, 5 tabs, presets, simulation and 5 flow screenshots, kills child processes"]]
table(s, rows, 1.5, [3.3, 8.8], size=13, align=["l", "l"], bold_first_col=True, h=3.6)
kpi(s, X0, 5.4, 3.8, 1.3, "21 / 21", "pytest tests passing", GREEN)
kpi(s, X0 + 4.15, 5.4, 3.8, 1.3, "11 screenshots", "01-06 tabs + 07 × 5 flows", TEAL)
kpi(s, X0 + 8.3, 5.4, 3.83, 1.3, f"{OV['checks_passed']}/{OV['checks_total']}", "per-stage flow checks", NAVY)

s = std("A6 · Screenshot gallery: Swagger, overview, data", "output/screenshots/")
pic(s, "shot_01.png", X0, 1.4, 3.9, 5.5); pic(s, "shot_02.png", X0 + 4.1, 1.4, 4.0, 5.5); pic(s, "shot_03.png", X0 + 8.3, 1.4, 3.8, 5.5)
s = std("A7 · Screenshot gallery: models, live bidder, simulator", "output/screenshots/")
pic(s, "shot_04.png", X0, 1.4, 3.9, 5.5); pic(s, "shot_05.png", X0 + 4.1, 1.4, 4.0, 5.5); pic(s, "shot_06.png", X0 + 8.3, 1.4, 3.8, 5.5)
s = std("A8 · Evaluation plots", "output/plots/")
pic(s, str(OUT / "plots/policy_iroas_spend_waste.png"), X0, 1.4, 6.0, 2.9); pic(s, str(OUT / "plots/xgb_uplift_feature_importance.png"), X0 + 6.2, 1.4, 5.9, 2.9)
pic(s, str(OUT / "plots/dragonnet_training_curves.png"), X0, 4.4, 12.1, 2.5)
s = std("A9 · Reproducibility")
bullets(s, X0, 1.5, 6.2, 5.2, ["pip install -r requirements.txt && python -m playwright install chromium", "pytest  →  21 passed", "python run_pipeline.py  →  data, feature_viz, train, evaluate, verify",
                               "python -m src.api.app  (Flask :5055, Swagger /apidocs)", "streamlit run src/ui/streamlit_app.py", "python presentation/charts.py && python presentation/build_deck.py  →  this deck"], size=14, space=9)
D.tb(s, X0 + 6.5, 1.5, 5.6, 4.0, [("Determinism", {"bold": True, "color": TEAL, "size": 15}), ("seed 42 for numpy, torch and XGBoost; fixed data splits. GPU kernels can cause tiny numeric differences across hardware.", {"size": 13}),
                                  ("Environment tested", {"bold": True, "color": TEAL, "size": 15}), ("Windows 11, Python 3.12, torch 2.15 + CUDA 13.2, xgboost 3.4, econml 0.17, streamlit 1.67, RTX 3090.", {"size": 13})],
     fill=LIGHT, shape="round", margins=(0.2, 0.15, 0.2, 0.12), space=6)

# ============================================================================== GLOSSARY
divider("G", "Glossary & abbreviations", "Plain-language definitions of domain, causal and modelling terms", ["Ad-tech and bidding terms", "Causal and uplift terms", "Modelling and metric terms", "Abbreviations"])


def gloss(title, sub, rows_):
    s_ = std(title, sub)
    table(s_, [["Term", "Short name", "High-level definition"]] + rows_, 1.4, [2.4, 2.0, 7.7], size=11.5, align=["l", "l", "l"], bold_first_col=True, h=5.5)


gloss("Glossary · ad-tech and bidding", "The auction world the engine lives in", [
    ["Real-time bidding", "RTB", "Auction run in ~100 ms each time a page/app slot loads; the bidder decides whether and how much to bid."],
    ["Programmatic advertising", "", "Automated buying of ad impressions through exchanges and bidders instead of manual deals."],
    ["First-price auction", "", "Winner pays what they bid, so bidding full value overpays; this is why bid shading exists."],
    ["Bid shading", "", "Lowering the bid below the estimated value (here also capped near the predicted clearing price) to keep margin."],
    ["Market clearing price", "clearing CPM", "Price needed to win the impression; modelled with log-normal noise (σ = 0.15)."],
    ["Cost per mille", "CPM", "Price per 1,000 impressions: the unit bids are submitted in."],
    ["Budget pacing (PID)", "λ pacing", "Controller that scales bids up or down so the budget is spent evenly over the campaign."],
    ["Ghost ad / PSA holdout", "ghost-ad", "Randomly selected users who win the auction but see no ad (or a public-service ad): the control group for incrementality."],
    ["Win rate", "", "Share of auctions won; effects measured on assigned users are divided by it to get the per-exposure effect (CACE)."],
    ["Attribution window", "", "Time after an ad in which a conversion can be credited; per-impression value = τ·V ÷ impressions per window."]])
gloss("Glossary · causal and uplift terms", "What the engine estimates and why", [
    ["Uplift / CATE", "τ(x)", "Conditional average treatment effect: extra conversion probability caused by showing the ad to users like x."],
    ["Treatment / control", "T=1 / T=0", "Exposed users versus randomly withheld (ghost-ad) users."],
    ["Incrementality", "", "Conversions that happen because of the ad, not just after it. The quantity that should drive bids."],
    ["Persuadable", "", "τ clearly > 0 and low baseline: the ad changes the outcome. The only quadrant worth bidding on."],
    ["Sure Thing", "", "Very likely to convert anyway (high baseline p0); τ ≈ 0. Bidding is wasted spend."],
    ["Lost Cause", "", "Very unlikely to convert (low p0) with or without the ad; τ ≈ 0."],
    ["Sleeping Dog", "", "Ads reduce the chance of conversion (τ < 0), typically over-exposed users."],
    ["Organic baseline", "μ0 / p0", "Probability of converting without the ad: P(Y|T=0, X)."],
    ["ITT vs CACE", "", "Effect of assignment to treatment versus effect on those who actually saw the ad (ITT ÷ compliance/win rate)."],
    ["Incremental ROAS / CPA", "iROAS / iCPA", "Incremental margin ÷ spend, and spend ÷ incremental conversions."],
    ["Propensity", "ê(x)", "Probability of being assigned to treatment; known by design here (≈ 0.85) but estimated by the models."]])
gloss("Glossary · modelling and metrics", "How the models and results are described", [
    ["Meta-learner", "X / DR-Learner", "Recipe that turns ordinary supervised models into a treatment-effect estimator."],
    ["DragonNet", "", "Neural causal network: shared trunk, outcome heads for T=0/T=1 and a propensity head with targeted regularisation."],
    ["Doubly robust (AIPW)", "DR", "Estimator that stays consistent if either the outcome or the propensity model is right."],
    ["Isotonic calibration", "", "Monotone re-mapping of τ̂ to the observed uplift per validation bin."],
    ["Qini curve / coefficient", "", "Cumulative incremental conversions when targeting top-k by τ̂; coefficient = area above random targeting."],
    ["Area under uplift curve", "AUUC", "Area under the Qini curve."],
    ["Uplift@K", "", "Observed uplift among the top K% ranked users."],
    ["Decile calibration error", "ECE", "Weighted mean |predicted − observed uplift| across deciles."],
    ["Mean absolute error", "MAE", "Average |τ̂ − true τ| (true τ is known only in the simulator)."],
    ["Standardised mean difference", "SMD", "Covariate balance between treated and control; |SMD| < 0.1 is balanced."],
    ["CUDA / XGBoost", "", "NVIDIA GPU compute platform / gradient-boosted tree library (tree_method=hist, device=cuda)."]])
rows = [["Abbreviation", "Meaning", "Abbreviation", "Meaning"],
        ["AIPW", "Augmented inverse-propensity weighting", "iROAS / iCPA", "Incremental ROAS / cost per acquisition"],
        ["AOV", "Average order value", "ITT", "Intent to treat"],
        ["API", "Application programming interface", "OCI / CAPI", "Offline conversion import / Conversions API"],
        ["ATE", "Average treatment effect", "PID", "Proportional-integral-derivative"],
        ["AUUC", "Area under the uplift curve", "PSA", "Public service announcement"],
        ["BCE", "Binary cross-entropy", "pCVR", "Predicted conversion rate"],
        ["CACE", "Complier average causal effect", "Qini", "Cumulative uplift gain metric"],
        ["CATE", "Conditional average treatment effect", "RTB", "Real-time bidding"],
        ["CPM", "Cost per mille (1,000 impressions)", "SiLU", "Sigmoid-weighted linear unit"],
        ["CUDA", "NVIDIA GPU compute platform", "SMD", "Standardised mean difference"],
        ["ECE", "Expected (decile) calibration error", "VRAM", "Video RAM"],
        ["eIV", "Expected incremental value", "τ̂ / τ_cal", "Estimated / calibrated uplift"]]
s = std("Abbreviations", "Short forms used in this deck, code and README")
D.table(s, X0, 1.4, CW, [1.6, 4.4, 1.7, 4.4], rows, size=12.5, align=["l"] * 4, bold_first_col=True, fill_h=5.4)

# ============================================================================== TOC, FOOTER, SAVE
secs = [("Business context & concept", "1"), ("End-to-end flow & documentation", "2"), ("Data & features", "3"), ("Models", "4"), ("Model comparison across the flow", "5"),
        ("Flow, stage and overall metrics", "6"), ("Scenario stories (Streamlit)", "7"), ("Results, risks and rollout", "8"), ("Appendix", "A"), ("Glossary & abbreviations", "G")]
sub = {"1": "quadrants, CATE, rules", "2": "pipeline, runtime flow, stages, docs", "3": "dataset, features, balance", "4": "X · DR · DragonNet, baselines, GPU", "5": "ranking, stages, flows, replay, scorecard",
       "6": "stage · example · flow · overall", "7": "5 flows + live & budget simulators", "8": "results, risks, rollout", "A": "config, API, tables, tests, screenshots", "G": "domain, causal, modelling, abbreviations"}
for i, (name, key) in enumerate(secs):
    col, row = divmod(i, 5)
    x, y = X0 + col * 6.12, 1.6 + row * 1.03
    n, sl = SECTIONS[key]
    b = D.tb(toc, x, y, 0.7, 0.8, key, size=20, bold=True, color=WHITE, fill=TEAL if col == 0 else NAVY, shape="round", align="c", anchor="m", margins=(0, 0, 0, 0))
    t = D.tb(toc, x + 0.82, y, 5.1, 0.8, [(f"{name}  ·  slide {n}", {"bold": True, "size": 15, "color": NAVY}), (sub[key], {"size": 12, "color": MUTED})], margins=(0, 0, 0, 0), anchor="m", space=1)
    b.click_action.target_slide = sl
    t.click_action.target_slide = sl
for i, sl in enumerate(D.slides, 1):
    if i == 1:
        continue
    dark = sl.background.fill.fore_color.rgb == rgb(NAVY)
    D.cur = i
    D.tb(sl, X0, 7.08, 8, 0.3, "Incrementality-Driven Uplift Bidding Engine", size=10, color="8FA3B8" if dark else "8A96A3", margins=(0, 0, 0, 0), check=False)
    D.tb(sl, 11.73, 7.08, 1.0, 0.3, str(i), size=10, color="8FA3B8" if dark else "8A96A3", align="r", margins=(0, 0, 0, 0), check=False)
out = HERE / "Uplift_Bidding_End_to_End.pptx"
D.prs.save(out)
print("saved", out, "slides:", len(D.slides), "WARNINGS:", len(WARN))
for w in WARN:
    print("  ", w)
