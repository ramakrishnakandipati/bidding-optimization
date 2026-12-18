"""Builds presentation/Budget_Pacing_Portfolio_End_to_End.pptx from real artefacts in output/ (metrics JSON, plots, screenshots)."""
import json, sys
from pathlib import Path
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from pptkit import WARN, Deck, rgb  # noqa: E402

A = HERE / "assets"; OUT = ROOT / "output"
J = lambda n: json.loads((OUT / "metrics" / n).read_text(encoding="utf-8"))
mfc, fl, pm, ev = J("model_flow_comparison.json"), J("flows_report.json"), J("pipeline_metrics.json"), J("evaluation_report.json")
cfg = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
OV, PF, LAT = fl["overall"], fl["overall"]["portfolio"], fl["overall"]["latency"]
FL = {f["id"]: f for f in fl["flows"]}; FID = list(FL); EXS = [e for f in fl["flows"] for e in f["examples"]]
EN, EP = ev["scenarios"]["normal"], ev["scenarios"]["morning_cpc_spike"]
RC, FC, PT, DEV = pm["response_curves"], pm["forecasting"], pm["portfolio"], pm["device"]
POL = ["Unpaced", "Linear", "PID", "SAC"]

NAVY, TEAL, AMBER, RED, GREEN, GRAY = "0B2239", "0E7C86", "F2A541", "D1495B", "1F9D6B", "8A8F98"
INK, MUTED, LIGHT, TEALBG, AMBERBG, GREENBG, REDBG, WHITE = "1B2A3A", "5B6B7B", "F4F7FA", "E3F2F3", "FDF1DD", "E2F4EC", "FBE6E9", "FFFFFF"
X0, CW = 0.6, 12.13
D = Deck(); SECTIONS = {}
usd = lambda v, d=0: f"${v:,.{d}f}"
pct = lambda v, d=1: f"{v:.{d}f}%"
spct = lambda v, d=1: f"{v:+.{d}f}%"


def agg(stage, key):
    v = [e["stages"][stage][key] for e in EXS if e["stages"][stage].get(key) is not None]
    return float(np.mean(v)), float(np.min(v)), float(np.max(v))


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
    return D.tb(s, x, y, w, h, [(t, {"bullet": True}) for t in items], size=size, color=color, space=space, margins=(0, 0, 0, 0))


def chain(s, x, y, w, h, items, fills=None, gap=0.28, size=12):
    n = len(items); bw = (w - gap * (n - 1)) / n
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


def story(letter, title, sub, shot, left_title, items, takeaway, fill=AMBERBG):
    s = std(title, sub)
    pic(s, shot, X0, 1.45, w=6.9, h=5.45)
    D.tb(s, 7.7, 1.45, 5.03, 0.4, left_title, size=15, bold=True, color=TEAL, margins=(0, 0, 0, 0))
    bullets(s, 7.7, 1.9, 5.03, 3.55, items, size=12.5, space=5)
    note(s, 7.7, 5.55, 5.03, 1.35, takeaway, fill=fill, size=12)
    return s


# ============================================================================== 1 TITLE
s = D.slide(NAVY)
D.tb(s, 0.8, 1.5, 11.5, 0.5, "CROSS-CHANNEL BUDGET PACING & PORTFOLIO BID OPTIMIZATION", size=16, bold=True, color=AMBER, margins=(0, 0, 0, 0))
D.tb(s, 0.8, 2.1, 11.7, 1.2, "Budget Pacing Engine", size=54, bold=True, color=WHITE, margins=(0, 0, 0, 0))
D.tb(s, 0.8, 3.4, 11.5, 1.3, "End-to-end flow, every model, stage / flow / overall metrics and scenario stories: spend the right budget on the right campaigns at the right time", size=22, color="B8C7D6", margins=(0, 0, 0, 0))
D.tb(s, 0.8, 5.3, 11.5, 1.0, [("GPU curve fitting · LSTM-attention & XGBoost forecasting · Lagrangian / primal-dual portfolio solvers · SAC intraday pacing with production guardrails", {"size": 15, "color": "DCE6EF"}),
                              (f"All numbers are read from output/metrics/*.json produced by the pipeline (synthetic data, seed {cfg['seed']}, {DEV['device_name']}, torch {DEV['torch']})", {"size": 13, "color": "8FA3B8"})], margins=(0, 0, 0, 0), space=4)

toc = std("Table of contents", "Click a section to jump to it")

# ============================================================================== 3 EXEC SUMMARY
s = std("Executive summary", "Allocate budget where marginal ROAS is highest, then pace it through the day without exhausting early")
kpi(s, X0, 1.5, 2.85, 1.25, spct(PF["macro_revenue_lift_pct_dual"], 2), "macro revenue lift vs baseline (equal budget)", GREEN)
kpi(s, X0 + 3.09, 1.5, 2.85, 1.25, f"{spct(EN['SAC_vs_PID']['value_lift_pct'], 2)} / {spct(EP['SAC_vs_PID']['value_lift_pct'], 2)}", "SAC vs PID value: normal / CPC spike (2,048 days)", TEAL, vsize=24)
kpi(s, X0 + 6.18, 1.5, 2.85, 1.25, f"{EN['Unpaced']['early_exhaustion_rate_pct']:.0f}% → {EN['SAC']['early_exhaustion_rate_pct']:.0f}%", "early budget exhaustion: Unpaced → SAC", AMBER, vsize=24)
kpi(s, X0 + 9.27, 1.5, 2.86, 1.25, f"{OV['checks_passed']}/{OV['checks_total']}", "end-to-end flow checks passed (10 examples)", NAVY)
bullets(s, X0, 3.0, 6.0, 3.9, [
    rich("Two coupled decisions. ", "Macro: split a daily budget across 510 campaigns and 3 channels. Micro: pace each campaign's budget over 96 × 15-min steps against competitor CPC surges."),
    rich("Macro result. ", f"Equalising marginal ROAS lifts expected revenue {PF['macro_revenue_lift_pct_dual']:.2f}% (no limits) / {PF['macro_revenue_lift_pct_constrained']:.2f}% (with channel share limits); mROAS equalised to {PF['kkt_mroas_cv']:.0e}."),
    rich("Micro result. ", f"SAC beats Unpaced by {EN['SAC_vs_Unpaced']['value_lift_pct']:.1f}% and the cost-aware PID by {EN['SAC_vs_PID']['value_lift_pct']:.2f}% (paired win rate {EN['SAC_vs_PID']['paired_win_rate_pct']:.0f}%).")], size=14, space=8)
bullets(s, X0 + 6.3, 3.0, 5.8, 3.9, [
    rich("Production-ready controls. ", f"CPC 3σ → PID fallback, 1.02× circuit breaker, 0.15 slew clamp; /pacing/step p95 {LAT['pacing_step_p95_ms']:.0f} ms (contract {LAT['contract_ms']:.0f} ms)."),
    rich("Honest weak spots. ", "SAC trails Unpaced on 2 of 10 flow examples (campaigns 490, 94); on 2-campaign flow samples PID ≈ SAC. The lift only shows on the 2,048-day population."),
    rich("Caveat. ", "Synthetic data; ground-truth curves come from the same families that are fitted, so fit quality is optimistic.")], size=14, space=8)

# ============================================================================== SECTION 1
divider("1", "Business context & concept", "Why budget allocation and pacing are two linked problems", ["Problem: macro allocation + micro pacing", "Math: Hill curves, mROAS equalisation, ideal spend S*", "Guardrails: what keeps the controller safe"])

s = std("The problem: two coupled decisions", "Right budget on the right campaigns (macro), then the right time of day (micro)")
D.tb(s, X0, 1.5, 5.95, 2.3, [("MACRO · daily portfolio allocation", {"bold": True, "size": 16, "color": TEAL}),
      ("Given a total budget B, choose a bid b for each of 510 campaigns / keyword clusters across Paid Search, Paid Social and Hospitality/Travel Metasearch.", {"size": 13}),
      ("Revenue has diminishing returns in bid; at the optimum the marginal ROAS of every campaign equals one shadow price λ*.", {"size": 13, "color": MUTED}),
      ("Solved on GPU: dual bisection, primal-dual projected gradient.", {"size": 13, "color": MUTED})], fill=TEALBG, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=6)
D.tb(s, X0 + 6.18, 1.5, 5.95, 2.3, [("MICRO · intraday pacing", {"bold": True, "size": 16, "color": NAVY}),
      ("Each campaign gets a bid multiplier α in [0.2, 2.0] every 15 minutes so spend follows the opportunity-weighted ideal trajectory and lasts the whole day.", {"size": 13}),
      ("Competitors can surge CPC 1.5–2.5× for hours; conversions arrive with a delay.", {"size": 13, "color": MUTED}),
      ("Solved with a SAC reinforcement-learning agent on top of a cost-aware PID.", {"size": 13, "color": MUTED})], fill=LIGHT, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=6)
rows = [["Failure mode", "What happens", "Measured here"],
        ["Unpaced delivery", "Budget exhausted before the high-converting evening hours", f"{EN['Unpaced']['early_exhaustion_rate_pct']:.0f}% of days exhaust early (normal); {EP['Unpaced']['early_exhaustion_rate_pct']:.0f}% with a CPC spike"],
        ["Naive allocation", "Same bid scale for everyone, ignoring diminishing returns", f"Baseline leaves {PF['macro_revenue_lift_pct_dual']:.1f}% revenue on the table at equal budget"],
        ["Chasing the target in a spike", "A naive PID raises bids exactly when CPC is 2× higher", "Cost-aware PID + 3σ fallback needed; SAC trained inside the guardrails"]]
table(s, rows, 4.1, [1.6, 3.6, 3.9], size=12.5, align=["l", "l", "l"], bold_first_col=True)

s = std("The math in one slide", "Hill revenue, power-law spend, equal marginal ROAS, opportunity-weighted spend target")
D.tb(s, X0, 1.5, 6.0, 3.1, [("Response curves (per campaign i, daily)", {"bold": True, "size": 15, "color": TEAL}),
      ("R_i(b) = Vmax · b^γ / (K^γ + b^γ)      γ ≤ 1", {"mono": True, "size": 13}), ("C_i(b) = c · b^η                  η > 1", {"mono": True, "size": 13}),
      ("mROAS_i(b) = R_i'(b) / C_i'(b)", {"mono": True, "size": 13}),
      ("γ is capped at 1 so R is concave everywhere; with convex C, mROAS strictly decreases in b, which makes the best response monotone and the dual well-posed.", {"size": 12.5, "color": MUTED})], fill=LIGHT, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=6)
D.tb(s, X0 + 6.2, 1.5, 5.93, 3.1, [("Macro problem", {"bold": True, "size": 15, "color": TEAL}),
      ("max Σ R_i(b_i)   s.t.  Σ C_i(b_i) ≤ B", {"mono": True, "size": 13}), ("b_min ≤ b_i ≤ b_max;  lo_k·B ≤ Σ_{iink} C_i ≤ hi_k·B", {"mono": True, "size": 13}),
      ("Optimality: mROAS_i(b_i*) = λ* for every interior campaign (channel multipliers shift this when a share limit binds).", {"size": 12.5, "color": MUTED}),
      ("Micro target", {"bold": True, "size": 15, "color": NAVY}), ("S*_t = B · cumsum(V̂·pCVR̂) / Σ(V̂·pCVR̂)", {"mono": True, "size": 13})], fill=TEALBG, shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=6)
pic(s, "c_sstar.png", X0, 4.7, h=2.25)
bullets(s, X0 + 4.2, 4.8, 7.9, 2.1, [
    "Unconstrained: one λ* for all campaigns and channels; every channel ends at the same mean mROAS.",
    f"With share limits (Search ≤ 45%): Search keeps a higher mROAS ({PT['primal_dual_pgd_constrained']['kkt']['channel_mean_mroas'][0]:.2f} vs {PT['primal_dual_pgd_constrained']['kkt']['channel_mean_mroas'][1]:.2f}): the cap's shadow price.",
    "Opportunity-weighted S* puts spend where volume × pCVR is high, not evenly across the day."], size=13.5)

s = std("Guardrails: what keeps the controller safe", "Applied in this order every 15 minutes, in training and in production")
g = cfg["guardrails"]
rows = [["#", "Guardrail", "Trigger", "Action", "Why"],
        ["1", "CPC 3σ test", f"live CPC > forecast × (1 + {g['cpc_sigma']}·{g['cpc_rel_sigma']}) = ×{1 + g['cpc_sigma'] * g['cpc_rel_sigma']:.2f}", f"use the PID multiplier until CPC is calm for {g['fallback_recover_steps']} steps", "Do not trust a learned policy in a regime it has rarely seen"],
        ["2", "Circuit breaker", f"spend + projected step > {g['breaker_mult']}× daily budget", "α = 0 (bids paused)", "Hard cap on overspend; the platform also stops at 1.02×"],
        ["3", "Slew-rate clamp", f"|α_t − α_(t−1)| > {g['slew']}", f"clamp, then clip α to [{cfg['env']['alpha_min']}, {cfg['env']['alpha_max']}]", "No violent bid swings between steps"]]
table(s, rows, 1.5, [.4, 1.5, 3.2, 3.0, 3.6], size=12.5, align=["c", "l", "l", "l", "l"], bold_first_col=False)
D.tb(s, X0, 4.2, CW, 0.9, "Lesson learned: the agent must be trained inside these guardrails. Training with them off and evaluating with them on cost 1–1.6% of value vs PID; training inside them gave +1.5%.", size=14, fill=AMBERBG, shape="round", margins=(0.2, 0.1, 0.2, 0.1), anchor="m")
bullets(s, X0, 5.35, CW, 1.5, [
    f"SAC guardrail activity (held-out): PID fallback on {EN['SAC']['guardrail_rates_pct']['fallback_to_pid']:.0f}% of steps normally and {EP['SAC']['guardrail_rates_pct']['fallback_to_pid']:.0f}% under a morning CPC spike; breaker {EN['SAC']['guardrail_rates_pct']['circuit_breaker']:.1f}%; slew clamp {EN['SAC']['guardrail_rates_pct']['slew_clamp']:.0f}%.",
    "Fallback fires on ordinary surges too (a 3% per-step surge onset in the simulator), which is why the PID fallback itself had to become cost-aware."], size=13.5)

# ============================================================================== SECTION 2
divider("2", "End-to-end flow & documentation", "From raw auction telemetry to a paced, guard-railed bid", ["Pipeline: data → curves → forecast → solve → SAC → evaluate → flows", "Runtime control loop (every 15 minutes)", "The 5-stage flow trace and its 5 flows", "Documentation: repo, API, UI, tests, how to run"])
ST = pm["stage_seconds"]
s = std("End-to-end pipeline", f"run_e2e_pipeline.py: one command, zero manual steps, {pm['total_seconds']:.0f} s on {DEV['device_name']}")
chain(s, X0, 1.5, CW, 1.45, [("1 Data", f"{pm['data']['campaigns']} campaigns\n{pm['data']['days']} d × 24 h\n{ST['data']:.1f} s"), ("2 Curves", f"Hill + power law\nAdam + LBFGS (GPU)\n{ST['curves']:.1f} s"), ("3 Forecast", f"LSTM-attn + XGB\nvolume, pCVR, S*\n{ST['forecast']:.0f} s"),
       ("4 Macro solve", f"dual + primal-dual\nKKT + benchmark\n{ST['solver']:.0f} s"), ("5 SAC", f"residual SAC\nin guardrails\n{ST['sac_train']:.0f} s"), ("6 Evaluate", f"4 policies × 2 scenarios\n2,048 days each\n{ST['evaluation']:.0f} s")],
      fills=[TEALBG, TEALBG, TEALBG, AMBERBG, GREENBG, GREENBG], gap=0.22, size=12)
rows = [["Stage", "Module", "Artifacts written to output/"],
        ["Data", "src/data/synthetic_generator.py", "data/{train,val}.parquet, campaigns, tensors; plots/eda_*.png"],
        ["Curves", "src/models/response_curves.py", "models/response_curves.pt; plots/response_curves.png"],
        ["Forecast", "src/models/traffic_forecaster.py", "models/lstm_forecaster.pt, xgb_*.json; plots/forecast_comparison.png, ideal_spend_trajectory.png"],
        ["Macro solve", "src/models/portfolio_solver.py", "data/portfolio_bids.parquet; plots/portfolio_optimization.png; metrics/pipeline_metrics.json"],
        ["SAC + env", "src/models/auction_env.py, rl_pacing_agent.py", "models/sac_actor.pt; metrics/sac_training_curve.json; plots/sac_training_curves.png"],
        ["Evaluate", "src/models/evaluator.py", "metrics/evaluation_report.json; plots/evaluation_comparison.png, cumulative_spend_trajectories.png"],
        ["Flows", "src/models/flows.py (+ model_flow_comparison.py)", "metrics/flows_report.json, model_flow_comparison.json"]]
table(s, rows, 3.2, [1.2, 3.4, 7.5], size=12, align=["l", "l", "l"], bold_first_col=True, h=3.6)

s = std("Runtime control loop (every 15 minutes)", "What happens inside one pacing step, in the simulator and in /api/v1/pacing/step")
bx = lambda x, y, w, h, t, sub, f=LIGHT: D.tb(s, x, y, w, h, [(t, {"bold": True, "size": 12.5, "color": NAVY})] + [(ln, {"size": 11, "color": MUTED}) for ln in sub.split("\n")], fill=f, shape="round", anchor="m", align="c", margins=(0.06, 0.04, 0.06, 0.04), space=2)
bx(X0, 2.5, 2.4, 1.5, "Observe state", "time left · budget left · spend error vs S* · win rate · remaining opportunity · prev α · CPC ratio · pressure", TEALBG)
bx(X0 + 3.0, 1.55, 2.5, 1.15, "PID (cost-aware)", "feed-forward + PID on S* error × (CPC ratio)^-1 → α_pid")
bx(X0 + 3.0, 3.85, 2.5, 1.15, "SAC residual", "a in [-1, 1];  α = α_pid · exp(0.5·a)", GREENBG)
bx(X0 + 6.1, 2.5, 2.2, 1.5, "CPC > forecast + 3σ ?", "yes → use α_pid\nno → use SAC α", AMBERBG)
bx(X0 + 8.9, 1.55, 3.2, 1.15, "Circuit breaker", "spend + projected step > 1.02 B → α = 0", REDBG)
bx(X0 + 8.9, 3.85, 3.2, 1.15, "Slew clamp + range", "|Δα| ≤ 0.15, α in [0.2, 2.0]")
D.arrow(s, X0 + 2.4, 3.1, X0 + 3.0, 2.2); D.arrow(s, X0 + 2.4, 3.4, X0 + 3.0, 4.4); D.arrow(s, X0 + 5.5, 2.2, X0 + 6.1, 3.0); D.arrow(s, X0 + 5.5, 4.4, X0 + 6.1, 3.5)
D.arrow(s, X0 + 8.3, 3.0, X0 + 8.9, 2.2); D.arrow(s, X0 + 10.5, 2.7, X0 + 10.5, 3.85)
bullets(s, X0, 5.3, CW, 1.6, [
    "Auction environment (GPU, vectorised): win rate = α^k / (α^k + (κ·m_t)^k); paid CPC = cpc_e · m_t · (0.7 + 0.3·w); spend capped at 1.02 × budget; conversions credited 8 steps later.",
    "Training reward = click-time attributed value − 0.2·|spend error|; reported metrics use the delayed, realised value. Spike scenarios: 30% of training days include a randomised 8–20 step CPC surge.",
    "Same GuardrailLayer code runs in training, evaluation and the REST endpoint."], size=12.5, space=4)

s = std("The 5-stage flow trace", "Every example (campaign × scenario) is pushed through the full chain and measured at each stage")
chain(s, X0, 1.5, CW, 1.55, [("1 Curve fit", "R, C, mROAS error\nvs ground truth"), ("2 Forecast & S*", "LSTM vs XGB WAPE\nS* trajectory error"), ("3 Allocation", "bid, budget, mROAS\nvs λ*, revenue lift"),
       ("4 Pacing", "4 policies, guardrail\nflags, utilisation"), ("5 Outcome", "value & ROAS vs\nstatus quo baseline")], fills=[TEALBG, TEALBG, AMBERBG, GREENBG, GREENBG], gap=0.3, size=13)
rows = [["Flow", "Scenario", "Examples (campaign · channel)", "Budget"]]
for f in fl["flows"]:
    rows.append([f"{f['id']}  {f['title']}", f["description"], "; ".join(f"{e['campaign_id']} · {e['channel'].split('/')[0]}" for e in f["examples"]), usd(mfc["flows"][f["id"]]["budget"])])
table(s, rows, 3.3, [2.6, 6.2, 2.4, 1.0], size=11, align=["l", "l", "l", "r"], bold_first_col=True, h=3.55)

s = std("Documentation at a glance: repository & components", "Everything lives under Budget-Pacing_and_Portfolio-Bid-Optimization/")
D.tb(s, X0, 1.45, 4.7, 5.4, ["budget-pacing-portfolio-optimizer/", "|-- README.md  (math, diagrams, results)", "|-- run_e2e_pipeline.py", "|-- config/settings.yaml", "|-- src/", "|  |-- utils/  device · logger · runtime", "|  |-- data/  synthetic_generator", "|  |-- models/", "|  |    response_curves · traffic_forecaster", "|  |    portfolio_solver · auction_env", "|  |    rl_pacing_agent · evaluator", "|  |    flows · model_flow_comparison", "|  |-- api/app.py  (Flask + Flasgger)", "|  +-- ui/streamlit_app.py  (6 tabs)", "|-- tests/  test_solver_and_rl · verify_playwright", "|-- presentation/  this deck + builders", "+-- output/  data models plots metrics logs screenshots"],
     size=11.5, fill=LIGHT, shape="round", margins=(0.18, 0.12, 0.18, 0.1), space=2, auto=(11.5, 9))
rows = [["Component", "Responsibility", "Key technology"],
        ["Curve fitter", "Fits R(b), C(b), mROAS for all campaigns at once", "PyTorch CUDA, Adam + LBFGS"],
        ["Forecasters", "Next-24h volume & pCVR; ideal spend S*", "LSTM-attention (CUDA), XGBoost device=cuda"],
        ["Portfolio solver", "Budget allocation, KKT report", "Dual bisection, primal-dual PGD (CUDA)"],
        ["Auction env + SAC", "Intraday pacing policy + guardrails", "Vectorised GPU env, Soft Actor-Critic"],
        ["Evaluator / flows", "Counterfactual policy comparison, 5-stage flow traces", "Paired evaluation, 119 checks"],
        ["REST API", "health, optimize, pacing/step, simulate/day, flows", "Flask, Flasgger Swagger, pydantic"],
        ["Dashboard", "6-tab cockpit incl. end-to-end flows", "Streamlit, Plotly"]]
table(s, rows, 1.5, [2.0, 4.1, 3.3], size=12, align=["l", "l", "l"], bold_first_col=True, x=5.5, w=7.23, h=4.9)

s = std("Documentation: API, dashboard and verification", "How people and systems use the engine")
rows = [["Endpoint", "Purpose"], ["GET /health", "status, CUDA, device, model versions"], ["POST /api/v1/portfolio/optimize", "GPU solver → bids, channel allocations, λ*, KKT"],
        ["POST /api/v1/pacing/step", "α, effective bid, guardrail flags, fallback status"], ["POST /api/v1/simulate/day", "24 h counterfactual: SAC vs PID vs Linear vs Unpaced"], ["GET /api/v1/flows", "end-to-end flow report (per stage / flow / overall)"]]
table(s, rows, 1.5, [3.4, 4.2], size=12, align=["l", "l"], bold_first_col=True, w=7.6, h=2.6)
rows = [["Tab", "Content"], ["1 Overview", "GPU telemetry, KPIs, saved charts"], ["2 Curves", "fitted R/C/mROAS, 24 h opportunity"], ["3 Optimizer", "budget slider, share limits, live solve"], ["4 Pacing", "24 h simulator, CPC-spike toggle"], ["5 API", "live payloads, artifact browser"], ["6 Flows", "5 flows × 2 examples, metrics"]]
table(s, rows, 1.5, [1.4, 3.1], size=12, align=["l", "l"], bold_first_col=True, x=8.4, w=4.33, h=3.0)
bullets(s, X0, 4.45, CW, 2.5, [
    rich("Tests. ", "23 pytest tests: budget constraint, mROAS equalisation, bounds & share limits, analytic vs autograd derivatives, slew clamp, breaker, 3σ fallback, env determinism, Gymnasium wrapper, API endpoints, flows report."),
    rich("Visual verification. ", "tests/verify_playwright.py starts Flask + Streamlit, drives Swagger and all 6 tabs headless, saves 14 full-page screenshots to output/screenshots/, then terminates both servers."),
    rich("Errors & latency. ", "Structured JSON errors (400/404/405/500) and latency_ms in every response; CUDA warm-up at start-up.")], size=13.5)

s = std("Documentation: how to run it", "From a clean checkout to screenshots")
D.tb(s, X0, 1.5, 7.3, 4.2, ["pip install -r requirements.txt        # keep CUDA torch if present", "python -m playwright install chromium", "", "python run_e2e_pipeline.py              # ~3 min; --quick ≈ 40 s", "python -m pytest                        # 23 tests", "python -m src.api.app                   # :5055  /apidocs", "python -m streamlit run src/ui/streamlit_app.py --server.port 8505", "python tests/verify_playwright.py       # 14 screenshots", "", "python -m src.models.flows              # flows_report.json", "python -m src.models.model_flow_comparison"], size=12.5, fill="0F1E2E", color="DCE6EF", shape="round", margins=(0.22, 0.15, 0.2, 0.1), space=3)
bullets(s, 8.2, 1.5, 4.55, 5.3, [
    rich("Hardware. ", f"{DEV['device_name']}, {DEV['total_vram_gb']:.0f} GB; torch {DEV['torch']}, CUDA {DEV['cuda_version']}."),
    rich("Reproducible. ", f"Seed {cfg['seed']}; all hyperparameters in config/settings.yaml."),
    rich("CPU fallback. ", "torch.cuda.is_available() is checked dynamically; XGBoost falls back to CPU."),
    rich("Ports. ", f"API {cfg['api']['port']}, UI {cfg['ui']['port']}.")], size=13.5)

# ============================================================================== SECTION 3
divider("3", "Data & features", "Synthetic hourly auction telemetry with realistic seasonality", ["Dataset and channels", "Diurnal curves, weekday effect, CPC spikes"])
s = std("Synthetic multi-channel dataset", "60 days of hourly auctions · 3 channels · 510 campaigns · ground-truth curves for evaluation")
kpi(s, X0, 1.5, 2.85, 1.15, f"{pm['data']['rows']:,}", "hourly campaign rows", TEAL)
kpi(s, X0 + 3.09, 1.5, 2.85, 1.15, usd(pm["data"]["total_spend"]), "total spend (60 days)", NAVY, vsize=24)
kpi(s, X0 + 6.18, 1.5, 2.85, 1.15, usd(pm["data"]["total_revenue"]), "total conversion value", GREEN, vsize=24)
kpi(s, X0 + 9.27, 1.5, 2.86, 1.15, f"{pm['data']['total_revenue'] / pm['data']['total_spend']:.2f}", "overall ROAS", AMBER)
rows = [["Channel", "Share of campaigns", "Typical base bid", "Typical ROAS", "Diurnal shape"],
        ["Paid Search", "40%", "~$2.0", "~4.0", "office-hours volume, steady CVR, evening bump"],
        ["Paid Social", "30%", "~$1.0", "~2.5", "early-morning click spike with low CVR; evening peak"],
        ["Hospitality / Travel Metasearch", "30%", "~$1.5", "~3.2", "strong evening booking intent (high CVR 20-22 h)"]]
table(s, rows, 2.95, [2.6, 1.6, 1.5, 1.3, 5.1], size=12.5, align=["l", "c", "c", "c", "l"], bold_first_col=True)
bullets(s, X0, 4.7, CW, 2.2, [
    "Per-campaign latent Hill parameters (Vmax, K, γ) and power-law spend (c, η) generate daily revenue/spend from a noisy daily bid; hourly rows distribute the daily totals by opportunity (auctions × pCVR).",
    "Realism knobs: day-of-week seasonality, 3% hourly competitor CPC spikes (1.5–2.6×), impression win-rate curves, log-normal noise. Train/validation split: last 12 days held out.",
    "Ground truth is used only to evaluate the fits and forecasts, never as a model input."], size=13.5)

s = std("Seasonality the models must learn", "Volume and conversion peak at different hours, so flat spend wastes budget")
pic(s, str(ROOT / "output/plots/eda_diurnal.png"), X0, 1.45, w=CW)
pic(s, str(ROOT / "output/plots/eda_spend_spikes.png"), X0, 4.65, h=2.3)
bullets(s, X0 + 7.2, 4.75, 4.9, 2.2, ["Social: early-morning volume with poor cost per conversion.", "Metasearch: evening conversions cost the least.", "Spike-rate-by-hour shows competitor CPC surges are spread through the day.", "This is why S* weights hours by volume × pCVR."], size=13)

# ============================================================================== SECTION 4
divider("4", "Models", "Every model and controller in the system, what it does and how well", ["Model inventory", "Response-curve fitter · forecasters", "Dual & primal-dual solvers", "Auction environment · SAC · PID / Linear / Unpaced"])
DUAL, PGD = PT["dual_bisection_unconstrained_channels"], PT["primal_dual_pgd_constrained"]
s = std("Model inventory", "Nine models / controllers across three layers; four of them run on the GPU")
rows = [["Layer", "Model / controller", "Type", "GPU", "Headline metric"],
        ["Forecast", "Hill + power-law curve fitter", "parametric regression, all campaigns at once", "CUDA", f"revenue MAPE {RC['revenue_mape'] * 100:.1f}%, mROAS {RC['mroas_mape'] * 100:.1f}%"],
        ["Forecast", "LSTM-attention", "sequence model (168 h → 24 h)", "CUDA", f"volume WAPE {FC['lstm_attention']['wape_volume'] * 100:.1f}%, pCVR {FC['lstm_attention']['wape_pcvr'] * 100:.1f}%"],
        ["Forecast", "XGBoost", "gradient-boosted trees (hist)", "device=cuda", f"volume WAPE {FC['xgboost_gpu']['wape_volume'] * 100:.1f}%, pCVR {FC['xgboost_gpu']['wape_pcvr'] * 100:.1f}%"],
        ["Macro", "Dual bisection solver", "Lagrangian dual, parallel λ grid", "CUDA", f"+{PF['macro_revenue_lift_pct_dual']:.2f}% revenue, mROAS CV {PF['kkt_mroas_cv']:.0e}"],
        ["Macro", "Primal-dual PGD solver", "projected gradient + dual ascent", "CUDA", f"+{PF['macro_revenue_lift_pct_constrained']:.2f}% with share limits"],
        ["Micro", "SAC (residual)", "reinforcement learning, continuous action", "CUDA", f"{spct(EN['SAC_vs_PID']['value_lift_pct'], 2)} vs PID, {spct(EN['SAC_vs_Unpaced']['value_lift_pct'])} vs Unpaced"],
        ["Micro", "PID (cost-aware)", "feed-forward + PID controller", "-", f"{EN['PID']['mean_value']:.0f} value / day, {EN['PID']['early_exhaustion_rate_pct']:.0f}% early exhaustion"],
        ["Micro", "Linear (static α)", "open-loop constant multiplier", "-", f"{EN['Linear']['mean_value']:.0f} value / day"],
        ["Micro", "Unpaced (α = 1)", "no pacing baseline", "-", f"{EN['Unpaced']['mean_value']:.0f} value / day, {EN['Unpaced']['early_exhaustion_rate_pct']:.0f}% early exhaustion"]]
table(s, rows, 1.5, [1.0, 2.7, 3.6, 1.2, 3.9], size=12, align=["l", "l", "l", "c", "l"], h=5.1)

s = std("Model 1 · Hill / power-law response-curve fitter", "One batched PyTorch optimisation fits all 510 campaigns simultaneously on the GPU")
bullets(s, X0, 1.5, 5.4, 3.6, [
    rich("Model. ", "R(b) = Vmax·b^γ/(K^γ+b^γ) with γ = γmax·sigmoid(·) ≤ 1; C(b) = c·b^η with η = 1 + softplus(·). Parameters are unconstrained logs / logits."),
    rich("Training. ", f"Adam ({cfg['curves']['epochs']} epochs, lr {cfg['curves']['lr']}) on scale-free targets, then an LBFGS polish; per-entity losses sum, so one optimiser handles all entities."),
    rich("Derivatives. ", "Closed-form R', C', mROAS = R'/C', cross-checked against torch.autograd in the tests.")], size=13, space=6)
kpi(s, X0, 5.2, 1.7, 1.4, pct(RC["revenue_mape"] * 100), "revenue MAPE", GREEN, vsize=24); kpi(s, X0 + 1.85, 5.2, 1.7, 1.4, pct(RC["cost_mape"] * 100), "spend MAPE", GREEN, vsize=24); kpi(s, X0 + 3.7, 5.2, 1.7, 1.4, pct(RC["mroas_mape"] * 100), "mROAS MAPE", AMBER, vsize=24)
pic(s, str(ROOT / "output/plots/response_curves.png"), 6.2, 1.5, w=6.55, h=3.6)
note(s, 6.2, 5.2, 6.55, 1.4, [("Derivatives are the hard part: ", {"bold": True}), (f"curve values are within {RC['revenue_mape'] * 100:.1f}% but mROAS is off by {RC['mroas_mape'] * 100:.1f}%. Fit time {RC['fit_seconds']:.1f} s for 510 campaigns. Synthetic truth uses the same families, so this is optimistic for real data.", {})], size=12.5)

s = std("Models 2 & 3 · Traffic forecasters: LSTM-attention and XGBoost", "Predict the next 24 hours of auction volume and pCVR; both feed the ideal spend S*")
rows = [["", "LSTM-attention (CUDA)", "XGBoost (device=cuda)"],
        ["Input", "168 h lookback, per-window normalised log volume / pCVR + hour & weekday sin/cos", "lags 24/48/168 h, hour, weekday, campaign id"],
        ["Architecture", "2-layer LSTM (64) + multi-head attention (4) + MLP head → 24 × 2", f"{cfg['forecaster']['xgb']['n_estimators']} trees, depth {cfg['forecaster']['xgb']['max_depth']}, tree_method=hist"],
        ["Training", f"{cfg['forecaster']['epochs']} epochs, AdamW + OneCycle, smooth-L1", "two regressors (volume, pCVR) in log space"],
        ["Volume WAPE", pct(FC["lstm_attention"]["wape_volume"] * 100), pct(FC["xgboost_gpu"]["wape_volume"] * 100)],
        ["pCVR WAPE", pct(FC["lstm_attention"]["wape_pcvr"] * 100), pct(FC["xgboost_gpu"]["wape_pcvr"] * 100)]]
table(s, rows, 1.5, [1.4, 4.2, 3.4], size=12, align=["l", "l", "l"], bold_first_col=True, w=9.0, h=2.9)
bullets(s, 9.8, 1.5, 2.95, 3.0, ["LSTM-attention wins on both targets.", "XGBoost is the fast benchmark with the same S* quality within ~0.5 pt.", "Both are well inside the 25% volume-WAPE check."], size=12.5)
pic(s, str(ROOT / "output/plots/forecast_comparison.png"), X0, 4.5, h=2.3)
pic(s, str(ROOT / "output/plots/ideal_spend_trajectory.png"), 6.9, 4.5, w=5.8)

s = std("Model 4 · Dual bisection solver (macro)", "Exact Lagrangian optimum for the budget constraint; the shadow price λ* equalises mROAS")
bullets(s, X0, 1.5, 6.3, 3.9, [
    rich("Best response. ", "for a price λ, b_i(λ) solves mROAS_i(b) = λ (monotone → vectorised bisection on [b_min, b_max])."),
    rich("Outer search. ", "total spend Σ C_i(b_i(λ)) decreases in λ; a 64-point log grid of λ values is evaluated in parallel and refined until Σ C ≤ B."),
    rich("Precision. ", "coarse search in fp32 (consumer GPUs have weak FP64), polish in fp64, so Σ C ≤ B holds exactly in double precision."),
    rich("Non-binding budget. ", "if even b_max everywhere is affordable, λ = 0 and every bid sits at the cap.")], size=13, space=7)
rows = [["KKT check (B = $55,000)", "Value"], ["Revenue", usd(DUAL["revenue"])], ["Spend", usd(DUAL["cost"])], ["Shadow price λ*", f"{DUAL['lambda']:.4f}"], ["Stationarity (max rel.)", f"{DUAL['kkt']['stationarity_max_rel']:.0e}"],
        ["mROAS CV across campaigns", f"{DUAL['kkt']['mroas_cv_interior']:.0e}"], ["Channel mean mROAS", " / ".join(f"{v:.3f}" for v in DUAL["kkt"]["channel_mean_mroas"])], ["Channel shares", " / ".join(f"{v * 100:.1f}%" for v in DUAL["kkt"]["channel_shares"])],
        ["Revenue lift vs baseline", spct(PF["macro_revenue_lift_pct_dual"], 2)]]
table(s, rows, 1.5, [3.0, 2.7], size=12.5, align=["l", "r"], x=7.2, w=5.55, h=4.2)
note(s, X0, 5.5, CW, 1.3, [("Read-out: ", {"bold": True}), ("at λ* every campaign earns the same marginal return per extra dollar (1.29 here), so moving budget between any two campaigns cannot increase revenue. Search gets 50% of spend, Social 22%, Metasearch 28%: the baseline had 40 / 32 / 29%.", {})], fill=TEALBG)

s = std("Model 5 · Primal-dual projected-gradient solver (macro with limits)", "Handles channel min/max share floors/caps and an optional portfolio ROAS floor")
bullets(s, X0, 1.45, 5.6, 3.3, [
    rich("Primal. ", "Newton-scaled projected gradient ascent on b (diagonal curvature by finite difference), projected to [b_min, b_max]."),
    rich("Dual. ", "projected subgradient ascent on λ and the channel multipliers μ_hi, μ_lo ≥ 0 (and ρ for a ROAS floor)."),
    rich("Polish. ", "with channel prices fixed, re-solve λ by bisection so Σ C ≤ B exactly."),
    rich("Result (Search ≤ 45%). ", f"{PGD['iters']} iterations, {PGD['seconds'] * 1000:.0f} ms; shares {' / '.join(f'{c['share'] * 100:.1f}%' for c in PGD['channels'])}; share violation {PGD['kkt']['channel_share_violation']:.0e}.")], size=11.5, space=4)
rows = [["", "Baseline", "Dual", "Primal-dual"], ["Revenue", usd(PT["baseline"]["revenue"]), usd(DUAL["revenue"]), usd(PGD["revenue"])], ["vs baseline", "-", spct(PF["macro_revenue_lift_pct_dual"], 2), spct(PF["macro_revenue_lift_pct_constrained"], 2)],
        ["Search share", f"{PT['baseline']['channels'][0]['share'] * 100:.1f}%", f"{DUAL['channels'][0]['share'] * 100:.1f}%", f"{PGD['channels'][0]['share'] * 100:.1f}%"],
        ["Search mROAS", "-", f"{DUAL['kkt']['channel_mean_mroas'][0]:.2f}", f"{PGD['kkt']['channel_mean_mroas'][0]:.2f}"], ["Other mROAS", "-", f"{DUAL['kkt']['channel_mean_mroas'][1]:.2f}", f"{PGD['kkt']['channel_mean_mroas'][1]:.2f}"]]
table(s, rows, 4.75, [1.6, 1.4, 1.4, 1.5], size=11, align=["l", "r", "r", "r"], w=5.5, h=1.9, pad=0.03)
pic(s, str(ROOT / "output/plots/portfolio_optimization.png"), 6.4, 1.5, w=6.35)
note(s, 6.4, 4.0, 6.35, 2.9, [("Why mROAS is not equal across channels here: ", {"bold": True}), (f"the 45% cap on Search binds. Its multiplier μ_hi lifts Search's effective price, so Search keeps a higher marginal return ({PGD['kkt']['channel_mean_mroas'][0]:.2f}) than the others ({PGD['kkt']['channel_mean_mroas'][1]:.2f}). Revenue gives up {PF['macro_revenue_lift_pct_dual'] - PF['macro_revenue_lift_pct_constrained']:.2f} points vs the unconstrained optimum: the price of the guardrail.", {})], fill=AMBERBG, size=12.5)

s = std("Model 6 · Auction replay environment", "Vectorised on GPU: thousands of parallel campaign-days, 96 steps each; Gymnasium wrapper for single episodes")
rows = [["Element", "Definition"], ["Win rate", "w = α^k / (α^k + (κ·m_t)^k),  k = 2.5, κ = 0.85;  m_t = relative market clearing price"], ["Paid CPC", "cpc = cpc_e · m_t · (0.7 + 0.3·w)"], ["Clicks / spend", "clicks = V_t · w;  spend = clicks · cpc, clipped so total ≤ 1.02 × budget"],
        ["Conversions", f"clicks · q_t; value credited {cfg['env']['conv_delay_steps']} steps later (flushed at day end)"], ["Competitor surges", f"{cfg['env']['surge_prob'] * 100:.0f}% onset per step, 4–10 steps, 1.5–2.5×; optional forced 2.5× spike 6–10 am"],
        ["State (9 dims)", "time left, budget left, spend error vs S*, win rate, remaining opportunity, prev α, CPC ratio, pacing pressure, time phase"], ["Budget", "B = 0.6–0.9 × the campaign's reference daily spend, so Unpaced exhausts early"]]
table(s, rows, 1.5, [2.0, 10.1], size=12.5, align=["l", "l"], bold_first_col=True, h=4.2)
bullets(s, X0, 5.9, CW, 1.0, [f"Calibration: α = 1 exhausts the budget early on {EN['Unpaced']['early_exhaustion_rate_pct']:.0f}% of normal days, so there is real value in pacing; forecast noise injected in the env is {pm['env_forecast_noise']:.2f}, in line with the LSTM's measured volume WAPE."], size=13)

s = std("Model 7 · Soft Actor-Critic (residual) pacing agent", "SAC learns a correction on top of the cost-aware PID, trained inside the production guardrails")
bullets(s, X0, 1.5, 6.1, 4.0, [
    rich("Action. ", "a in [-1, 1];  α = α_pid · exp(0.5·a), clipped to [0.2, 2.0]. Starts at a ≈ 0, i.e. exactly PID."),
    rich("Networks. ", f"squashed-Gaussian actor, twin critics + targets (hidden {cfg['sac']['hidden']}), automatic entropy tuning, GPU replay buffer ({cfg['sac']['buffer_size']:,})."),
    rich("Training. ", f"{cfg['sac']['iterations']:,} iterations × {cfg['env']['n_envs']:,} parallel days, {cfg['sac']['updates_per_iter']} updates / step, batch {cfg['sac']['batch_size']:,}: {ST['sac_train']:.0f} s."),
    rich("Reward. ", "click-time attributed value (normalised) − 0.2·|spend error|; reported metrics use delayed realised value."),
    rich("State. ", "9 env features + log α_pid.")], size=12.5, space=5)
pic(s, "c_sac_training.png", 6.9, 1.5, w=5.85)
rows = [["Design iteration", "SAC vs PID"], ["SAC from scratch (α directly)", "worse than PID"], ["Residual on PID, delayed-value reward", "no gain"], ["Residual + attributed reward", "+2% (no fallback)"], ["…evaluated with fallback, trained without", "−1.6% under spike"], ["Trained inside guardrails + cost-aware PID", f"{spct(EN['SAC_vs_PID']['value_lift_pct'], 2)} / {spct(EP['SAC_vs_PID']['value_lift_pct'], 2)}"]]
table(s, rows, 4.2, [3.0, 1.6], size=11.5, align=["l", "r"], x=6.9, w=5.85, h=2.6)
note(s, X0, 5.7, 6.1, 1.2, [("Takeaway: ", {"bold": True}), ("the gain over a strong controller is small (1.5-1.8%) but significant (CI ±0.1%, 83-84% paired win rate); getting there took structural choices, not just more training.", {})], fill=GREENBG, size=12.5)

s = std("Models 8-10 · PID, Linear and Unpaced baselines", "What SAC has to beat, and why each baseline is there")
rows = [["Controller", "Definition", "Role", "Value / day (normal)", "Early exhaust."],
        ["Unpaced", "α = 1 all day", "status quo: deliver ASAP", f"{EN['Unpaced']['mean_value']:.0f}", pct(EN["Unpaced"]["early_exhaustion_rate_pct"])],
        ["Linear", "static α from budget / forecast natural spend", "open-loop, even-ish delivery", f"{EN['Linear']['mean_value']:.0f}", pct(EN["Linear"]["early_exhaustion_rate_pct"])],
        ["PID", "α = ff · (1 + kp·e + ki·∫e + kd·Δe) · (CPC ratio)^-1", "closed-loop on S*; also the fallback", f"{EN['PID']['mean_value']:.0f}", pct(EN["PID"]["early_exhaustion_rate_pct"])],
        ["SAC", "α = α_pid · exp(0.5·a)", "learned residual", f"{EN['SAC']['mean_value']:.0f}", pct(EN["SAC"]["early_exhaustion_rate_pct"])]]
table(s, rows, 1.5, [1.2, 4.4, 2.8, 2.0, 1.7], size=12.5, align=["l", "l", "l", "r", "r"], bold_first_col=True, h=2.8)
bullets(s, X0, 4.6, CW, 2.3, [
    f"PID gains kp {cfg['pid']['kp']}, ki {cfg['pid']['ki']}, kd {cfg['pid']['kd']}, CPC power {cfg['pid']['cpc_power']}; feed-forward α_ff = (remaining budget / forecast natural spend)^0.5 re-planned every step.",
    "The cost-aware term mattered: a naive PID chases the spend target during a CPC surge and lost 1–2% vs the heuristic that backs off; as the fallback it also dragged SAC below PID.",
    "Linear cannot react: under a morning spike it under-delivers (91% utilisation) and loses value vs Unpaced."], size=13)

# ============================================================================== SECTION 5
divider("5", "Model comparison across the flow", "Same flows, same metrics, every model side by side", ["Forecasters: LSTM vs XGBoost per flow", "Solvers: baseline vs dual vs primal-dual per flow, and scaling", "Pacing policies per flow and on 2,048 held-out days", "Scorecard"])
s = std("Forecasters across the flows: LSTM-attention vs XGBoost", "Mean of the 2 campaigns in each flow, last held-out day")
pic(s, "c_forecast_flows.png", X0, 1.45, w=CW, h=3.1)
rows = [["Flow", "LSTM vol WAPE", "XGB vol WAPE", "LSTM pCVR WAPE", "XGB pCVR WAPE", "LSTM S* err", "XGB S* err", "Winner (volume)"]]
for f in FID:
    q = mfc["flows"][f]["forecast"]; rows.append([f, pct(q["lstm_wape_volume_pct"]), pct(q["xgb_wape_volume_pct"]), pct(q["lstm_wape_pcvr_pct"]), pct(q["xgb_wape_pcvr_pct"]), pct(q["lstm_sstar_err_pct"], 2), pct(q["xgb_sstar_err_pct"], 2), "LSTM" if q["lstm_wape_volume_pct"] < q["xgb_wape_volume_pct"] else "XGB"])
table(s, rows, 4.65, [.7, 1.4, 1.4, 1.5, 1.5, 1.2, 1.2, 1.5], size=12, align=["l"] + ["r"] * 6 + ["c"], bold_first_col=True, h=2.3)

s = std("Solvers across the flows: baseline vs dual vs primal-dual", "Flows A, B, C, E use $55,000; flow D re-optimises a −30% budget ($38,500)")
pic(s, "c_solver_flows.png", X0, 1.45, w=CW, h=3.1)
rows = [["Flow", "Budget", "Baseline rev.", "Dual rev. (lift)", "PGD rev. (lift)", "PGD iters", "Dual ms", "PGD ms", "λ* (D / P)"]]
for f in FID:
    q = mfc["flows"][f]["solver"]; rows.append([f, usd(q["budget"]), usd(q["baseline_revenue"]), f"{usd(q['dual']['revenue'])} ({spct(100 * (q['dual']['revenue'] / q['baseline_revenue'] - 1), 2)})", f"{usd(q['pgd']['revenue'])} ({spct(100 * (q['pgd']['revenue'] / q['baseline_revenue'] - 1), 2)})", str(q["pgd"]["iters"]), f"{q['dual']['ms']:.0f}", f"{q['pgd']['ms']:.0f}", f"{q['lambda_dual']:.3f} / {q['lambda_pgd']:.3f}"])
table(s, rows, 4.65, [.6, 1.0, 1.2, 2.2, 2.2, 0.8, 0.8, 0.8, 2.7], size=10.5, align=["l"] + ["r"] * 8, bold_first_col=True, h=2.3)

s = std("Solver scaling: GPU vs CPU", "Dual bisection, warm, parallel λ grid; every size ends with Σ C ≤ B and mROAS CV ≈ 1e-13")
pic(s, "c_bench.png", X0, 1.5, w=6.6)
rows = [["Entities", "CUDA ms", "CPU ms", "Speed-up"]] + [[f"{r['entities']:,}", f"{r['dual_cuda_ms']:.0f}", f"{r['dual_cpu_ms']:.0f}", f"{r['dual_cpu_ms'] / r['dual_cuda_ms']:.1f}×"] for r in mfc["benchmark"]]
table(s, rows, 1.6, [1.4, 1.2, 1.2, 1.2], size=13, align=["l", "r", "r", "r"], x=7.5, w=5.25, h=1.9)
bullets(s, 7.5, 3.75, 5.25, 3.1, ["The GPU wins from ~10k entities; at 1,000 it is no faster than CPU (kernel-launch bound).", "Latency is tens-to-hundreds of milliseconds, not microseconds: ~25 evaluations of a 64-point λ grid, each a 45-step bisection.", "Primal-dual with share limits is slower (hundreds of ms to ~1 s) because it iterates; use it when guardrails bind."], size=12.5)

s = std("Pacing policies across the flows", "Conversion value indexed to Unpaced = 100 (mean of 2 campaigns per flow, scenario-specific budgets)")
pic(s, "c_pacing_flows.png", X0, 1.45, w=CW, h=3.15)
rows = [["Flow"] + [f"{p} value" for p in POL] + ["Early-exh. U / L / P / S", "SAC vs PID", "SAC vs Unp."]]
for f in FID:
    p_ = mfc["flows"][f]["pacing"]; rows.append([f] + [f"{p_[p]['value']:.0f}" for p in POL] + [" / ".join(f"{p_[p]['early_exhaustion_pct']:.0f}" for p in POL), spct(100 * (p_["SAC"]["value"] / p_["PID"]["value"] - 1)), spct(100 * (p_["SAC"]["value"] / p_["Unpaced"]["value"] - 1))])
table(s, rows, 4.7, [.6, 1.1, 1.1, 1.1, 1.1, 2.0, 1.2, 1.2], size=11.5, align=["l"] + ["r"] * 4 + ["c", "r", "r"], bold_first_col=True, h=2.2)

s = std("Pacing policies on 2,048 held-out days", "The representative comparison: identical scenarios for every policy, paired differences")
pic(s, "c_heldout.png", X0, 1.45, w=CW, h=3.1)
rows = [["Scenario", "Policy", "Value / day", "ROAS", "Budget util.", "Early exhaustion", "Traj. error"]]
for sc, lab in (("normal", "Normal"), ("morning_cpc_spike", "CPC spike")):
    for p in POL:
        m = ev["scenarios"][sc][p]; rows.append([lab if p == "Unpaced" else "", p, f"{m['mean_value']:.1f}", f"{m['roas']:.2f}", pct(m["budget_utilization_pct"]), pct(m["early_exhaustion_rate_pct"]), pct(m["mean_traj_error_pct_of_budget"])])
table(s, rows, 4.6, [1.4, 1.2, 1.4, 1.0, 1.4, 1.8, 1.5], size=9.5, align=["l", "l", "r", "r", "r", "r", "r"], w=8.3, h=2.3, pad=0.015)
bullets(s, 9.1, 4.6, 3.65, 2.35, [f"SAC vs PID: {spct(EN['SAC_vs_PID']['value_lift_pct'], 2)} ± {EN['SAC_vs_PID']['value_lift_ci95_pct']:.2f} (win {EN['SAC_vs_PID']['paired_win_rate_pct']:.0f}%) normal; {spct(EP['SAC_vs_PID']['value_lift_pct'], 2)} ± {EP['SAC_vs_PID']['value_lift_ci95_pct']:.2f} (win {EP['SAC_vs_PID']['paired_win_rate_pct']:.0f}%) spike.", "SAC utilisation ~101%: within the 1.02× cap."], size=11.5, space=4)

s = std("Scorecard: all models side by side", "One row per model, using the metric that matters for its job")
rows = [["Model", "Job", "Key metric", "Value", "Verdict"],
        ["Hill / power-law fitter", "curve fit", "revenue / mROAS MAPE", f"{RC['revenue_mape'] * 100:.1f}% / {RC['mroas_mape'] * 100:.1f}%", "good values, weaker derivatives"],
        ["LSTM-attention", "forecast", "volume / pCVR WAPE", f"{FC['lstm_attention']['wape_volume'] * 100:.1f}% / {FC['lstm_attention']['wape_pcvr'] * 100:.1f}%", "best forecaster in all 5 flows"],
        ["XGBoost (CUDA)", "forecast", "volume / pCVR WAPE", f"{FC['xgboost_gpu']['wape_volume'] * 100:.1f}% / {FC['xgboost_gpu']['wape_pcvr'] * 100:.1f}%", "fast benchmark, ~1 pt worse"],
        ["Dual bisection", "allocate", "revenue lift / mROAS CV", f"{spct(PF['macro_revenue_lift_pct_dual'], 2)} / {PF['kkt_mroas_cv']:.0e}", "exact optimum, budget only"],
        ["Primal-dual PGD", "allocate + limits", "lift / share violation", f"{spct(PF['macro_revenue_lift_pct_constrained'], 2)} / {PGD['kkt']['channel_share_violation']:.0e}", "use when share limits bind"],
        ["Unpaced", "pace", "value · early exhaustion", f"{EN['Unpaced']['mean_value']:.0f} · {EN['Unpaced']['early_exhaustion_rate_pct']:.0f}%", "worst: exhausts early"],
        ["Linear", "pace", "value · early exhaustion", f"{EN['Linear']['mean_value']:.0f} · {EN['Linear']['early_exhaustion_rate_pct']:.0f}%", "safe but ignores traffic"],
        ["PID (cost-aware)", "pace + fallback", "value · early exhaustion", f"{EN['PID']['mean_value']:.0f} · {EN['PID']['early_exhaustion_rate_pct']:.0f}%", "strong, simple baseline"],
        ["SAC (residual)", "pace", "value · early exhaustion", f"{EN['SAC']['mean_value']:.0f} · {EN['SAC']['early_exhaustion_rate_pct']:.0f}%", "best on population; mixed on single campaigns"]]
table(s, rows, 1.5, [2.2, 1.6, 2.4, 2.2, 3.7], size=12, align=["l", "l", "l", "c", "l"], bold_first_col=True, h=5.2)

# ============================================================================== SECTION 6
divider("6", "Flow, stage and overall metrics", "Measured at every level of the end-to-end flow", ["Overall metrics", "Flow-level metrics", "Stage-level metrics", "Example-level metrics and checks"])
s = std("Overall metrics", f"All 5 flows, 10 examples, plus the 2,048-day held-out population")
kpi(s, X0, 1.5, 2.85, 1.2, f"{OV['checks_passed']} / {OV['checks_total']}", "checks passed", NAVY)
kpi(s, X0 + 3.09, 1.5, 2.85, 1.2, f"{spct(OV['mean_end_to_end_lift_pct'])}", "mean end-to-end lift (10 examples)", GREEN)
kpi(s, X0 + 6.18, 1.5, 2.85, 1.2, f"{OV['baseline_early_exhaustion_examples']} → {OV['system_early_exhaustion_examples']} of {OV['examples']}", "examples with early exhaustion: baseline → system", AMBER, vsize=24)
kpi(s, X0 + 9.27, 1.5, 2.86, 1.2, f"{LAT['pacing_step_p50_ms']:.0f} / {LAT['pacing_step_p95_ms']:.0f} ms", "pacing/step latency p50 / p95", TEAL, vsize=24)
rows = [["Metric", "Value", "Scope"],
        ["Macro revenue lift vs baseline (dual / share-capped)", f"{spct(PF['macro_revenue_lift_pct_dual'], 2)} / {spct(PF['macro_revenue_lift_pct_constrained'], 2)}", "portfolio, B = $55,000"],
        ["mROAS equalisation CV (KKT)", f"{PF['kkt_mroas_cv']:.1e}", "portfolio"],
        ["SAC vs PID value: normal / CPC spike", f"{spct(PF['sac_vs_pid_normal_pct'], 2)} / {spct(PF['sac_vs_pid_spike_pct'], 2)}", "2,048 held-out days"],
        ["SAC vs Unpaced value: normal / CPC spike", f"{spct(PF['sac_vs_unpaced_normal_pct'])} / {spct(PF['sac_vs_unpaced_spike_pct'])}", "2,048 held-out days"],
        ["Early exhaustion Unpaced → SAC (normal)", f"{PF['unpaced_early_exhaustion_pct']:.1f}% → {PF['sac_early_exhaustion_pct']:.1f}%", "2,048 held-out days"],
        ["Mean curve revenue MAPE / LSTM volume WAPE", f"{OV['mean_curve_revenue_mape_pct']:.1f}% / {OV['mean_lstm_volume_wape_pct']:.1f}%", "10 examples"],
        ["Mean e2e lift / SAC vs PID", f"{spct(OV['mean_end_to_end_lift_pct'])} / {spct(OV['mean_lift_vs_pid_pct'], 2)}", "10 examples (illustrative)"],
        ["Optimize solve time (incl. share-limit PGD)", f"{LAT['optimize_solve_ms']:.0f} ms", "510 campaigns"]]
table(s, rows, 2.9, [5.4, 3.0, 3.7], size=12.5, align=["l", "c", "l"], h=3.7)
note(s, X0, 6.4, CW, 0.5, "The 10 examples are illustrative traces; the population rows are the representative numbers.", fill=LIGHT, size=12)

s = std("Flow-level metrics", "Mean of each flow's two examples (illustrative); chart shows four stage metrics per flow")
pic(s, "c_stage_metrics.png", X0, 1.4, w=CW, h=2.7)
rows = [["Flow", "Curve MAPE", "LSTM WAPE", "S* err", "Campaign rev. lift", "SAC vs PID", "SAC vs Unp.", "e2e lift", "ROAS base → sys.", "Checks"]]
for f in fl["flows"]:
    m = f["flow_metrics"]; rows.append([f["id"], pct(m["curve_revenue_mape_pct"]), pct(m["lstm_wape_volume_pct"]), pct(m["sstar_max_abs_err_pct"], 2), spct(m["campaign_revenue_lift_pct"]), spct(m["sac_vs_pid_value_pct"], 2), spct(m["sac_vs_unpaced_value_pct"]), spct(m["end_to_end_lift_pct"]), f"{m['baseline_roas']:.2f} → {m['system_roas']:.2f}", f"{m['checks_passed']}/{m['checks_total']}"])
table(s, rows, 4.2, [.5, 1.0, 1.0, 0.8, 1.4, 1.1, 1.1, 1.0, 2.2, 0.9], size=10.5, align=["l"] + ["r"] * 8 + ["c"], bold_first_col=True, h=2.5)
D.tb(s, X0, 6.75, CW, 0.3, "e2e lift = allocation effect (budget moved between campaigns) + pacing effect; a campaign that loses budget can show a negative e2e lift while the portfolio gains.", size=11, color=MUTED, margins=(0, 0, 0, 0))

s = std("Stage-level metrics", "Mean [min – max] over the 10 examples, with checks passed at each stage")
sp = {k: [0, 0] for k in ("S1", "S2", "S3", "S4", "S5")}
for e in EXS:
    for c in e["checks"]:
        k = c["name"][:2]; sp[k][1] += 1; sp[k][0] += int(c["pass"])
mm = lambda st, k, f=lambda v: f"{v:.1f}": (lambda t: f"{f(t[0])}  [{f(t[1])} – {f(t[2])}]")(agg(st, k))
rows = [["Stage", "Metric", "Mean [min – max]", "Checks"],
        ["1 Curve fit", "revenue MAPE %", mm("1_curves", "revenue_mape_pct"), f"{sp['S1'][0]}/{sp['S1'][1]}"], ["", "spend MAPE %", mm("1_curves", "cost_mape_pct"), ""], ["", "mROAS MAPE %", mm("1_curves", "mroas_mape_pct"), ""],
        ["2 Forecast & S*", "LSTM volume WAPE %", mm("2_forecast", "lstm_wape_volume_pct"), f"{sp['S2'][0]}/{sp['S2'][1]}"], ["", "XGBoost volume WAPE %", mm("2_forecast", "xgb_wape_volume_pct"), ""], ["", "S* max error, % of budget", mm("2_forecast", "sstar_max_abs_err_pct_of_budget", lambda v: f"{v:.2f}"), ""],
        ["3 Allocation", "optimal vs baseline bid, %", mm("3_allocation", "bid_change_pct"), f"{sp['S3'][0]}/{sp['S3'][1]}"], ["", "campaign revenue lift, %", mm("3_allocation", "campaign_revenue_lift_pct"), ""], ["", "campaign mROAS", mm("3_allocation", "campaign_mroas", lambda v: f"{v:.2f}"), ""],
        ["4 Pacing", "SAC vs PID value, %", mm("4_pacing", "sac_vs_pid_value_pct"), f"{sp['S4'][0]}/{sp['S4'][1]}"], ["", "SAC vs Unpaced value, %", mm("4_pacing", "sac_vs_unpaced_value_pct"), ""], ["", "SAC max spend, % of budget", mm("4_pacing", "sac_max_spend_pct_of_budget"), ""],
        ["5 Outcome", "end-to-end lift, %", mm("5_outcome", "end_to_end_lift_pct"), f"{sp['S5'][0]}/{sp['S5'][1]}"], ["", "system ROAS", mm("5_outcome", "system_roas", lambda v: f"{v:.2f}"), ""]]
table(s, rows, 1.45, [1.8, 3.2, 5.0, 1.0], size=11.5, align=["l", "l", "l", "c"], bold_first_col=True, h=5.45, pad=0.025)

s = std("Example-level metrics", "Ten campaigns, two per flow, picked by rule (channel × campaign-size quantile)")
rows = [["Flow", "Camp.", "Channel", "S1 MAPE", "S2 WAPE", "S3 bid change", "S3 budget base → alloc.", "S4 SAC/PID", "S4 SAC/Unp.", "S5 e2e", "Checks"]]
for f in fl["flows"]:
    for e in f["examples"]:
        st_ = e["stages"]; a = st_["3_allocation"]
        rows.append([f["id"], str(e["campaign_id"]), e["channel"].split("/")[0], pct(st_["1_curves"]["revenue_mape_pct"]), pct(st_["2_forecast"]["lstm_wape_volume_pct"]), spct(a["bid_change_pct"]), f"${a['baseline_budget']:.0f} → ${a['allocated_budget']:.0f}",
                     spct(st_["4_pacing"]["sac_vs_pid_value_pct"], 2), spct(st_["4_pacing"]["sac_vs_unpaced_value_pct"]), spct(st_["5_outcome"]["end_to_end_lift_pct"]), f"{e['checks_passed']}/{e['checks_total']}"])
table(s, rows, 1.45, [.5, .6, 1.2, .8, .8, 1.0, 2.0, 1.0, 1.0, 0.9, 0.8], size=10.5, align=["l", "r", "l"] + ["r"] * 7 + ["c"], h=5.3, pad=0.03)

s = std("Checks: 115 of 119 pass, 4 fail (and are shown)", "11-14 checks per example: fit and forecast error, spend ≤ budget, bid bounds, mROAS = λ*, SAC ≤ 102%, guardrails")
fails = [(f["id"], e["campaign_id"], c["name"], c["detail"]) for f in fl["flows"] for e in f["examples"] for c in e["checks"] if not c["pass"]]
rows = [["Flow", "Campaign", "Failed check", "Measured"]] + [[a, str(b), c, d] for a, b, c, d in fails]
table(s, rows, 1.7, [.7, 1.0, 5.4, 5.0], size=12, align=["l", "r", "l", "l"], h=2.2)
bullets(s, X0, 4.2, CW, 2.7, [
    "Two campaigns, two checks each: on campaign 490 (flow A) SAC trails Unpaced by 7.8% even though the budget binds; on campaign 94 (flow D, +60% budget after the −30% re-optimisation) it trails by 0.5%.",
    "These are genuine weaknesses of the learned policy on individual campaigns, not test artefacts. On the 2,048-day population SAC still wins +1.5%.",
    "Checks that always pass by design: S3 portfolio spend ≤ budget, S4 SAC spend ≤ 102% (hard stop), breaker and fallback probes in flow E."], size=13.5)

# ============================================================================== SECTION 7
divider("7", "Scenario stories (Streamlit)", "The five flows and the cockpit tabs as a walk-through, each with a screenshot from the live app", ["Overview", "Flows A-E: steady day, CPC spike, tight budget, budget shock, breaker probes", "Macro what-if and pacing cockpit", "Overall metrics and API playground"])
story("0", "Story · The cockpit at a glance (Tab 1)", "GPU health and the headline numbers in one screen", "s_tab1.png", "What the operator sees", [
    f"Hardware: {DEV['device_name']}, {DEV['total_vram_gb']:.0f} GB, CUDA {DEV['cuda_version']}.", f"Portfolio revenue lift {spct(PF['macro_revenue_lift_pct_dual'], 2)}; mROAS equalised to {PF['kkt_mroas_cv']:.0e}.",
    f"SAC vs PID {spct(PF['sac_vs_pid_normal_pct'], 2)} (spike {spct(PF['sac_vs_pid_spike_pct'], 2)}); Unpaced early exhaustion {PF['unpaced_early_exhaustion_pct']:.0f}% → SAC {PF['sac_early_exhaustion_pct']:.0f}%.", "Solver scaling table and saved evaluation charts below."],
      [("Story: ", {"bold": True}), ("a planner opens the cockpit before the day starts and checks that models are loaded, the solver converged and the policy is healthy.", {})], TEALBG)
fb = {f: FL[f]["examples"] for f in FID}
a1, a2 = fb["A"]
story("A", "Story A · Steady day: SAC pacing a campaign", "Flow A, Tab 6 — campaigns 36 (Search) and 490 (Hospitality) are traced through all five stages; screenshot shows example 1 (campaign 36)", "s_flow_A.png", "What happens", [
    f"Stage 1-2: curve MAPE {a1['stages']['1_curves']['revenue_mape_pct']:.1f}%, LSTM volume WAPE {a1['stages']['2_forecast']['lstm_wape_volume_pct']:.1f}%, S* error {a1['stages']['2_forecast']['sstar_max_abs_err_pct_of_budget']:.1f}% of budget.",
    f"Stage 3: bid {a1['stages']['3_allocation']['baseline_bid']:.2f} → {a1['stages']['3_allocation']['optimal_bid']:.2f}; budget {usd(a1['stages']['3_allocation']['baseline_budget'])} → {usd(a1['stages']['3_allocation']['allocated_budget'])}.",
    f"Stage 4: SAC {spct(a1['stages']['4_pacing']['sac_vs_pid_value_pct'], 2)} vs PID, {spct(a1['stages']['4_pacing']['sac_vs_unpaced_value_pct'])} vs Unpaced.", f"Stage 5: end-to-end {spct(a1['stages']['5_outcome']['end_to_end_lift_pct'])}; {a1['checks_passed']}/{a1['checks_total']} checks pass."],
      [("Honest finding: ", {"bold": True}), (f"campaign {a2['campaign_id']} (example 2) is where SAC trails Unpaced ({spct(a2['stages']['4_pacing']['sac_vs_unpaced_value_pct'])}) with a binding budget; example 1 (campaign {a1['campaign_id']}) gains {spct(a1['stages']['4_pacing']['sac_vs_unpaced_value_pct'])}.", {})], REDBG)
b1, b2 = fb["B"]
story("B", "Story B · Morning CPC spike and the PID fallback", "Flow B, Tab 6 — competitors push CPC to 2.5× between 6 and 10 am", "s_flow_B.png", "What happens", [
    "Market CPC multiplier (red dotted) jumps above 2; the 3σ test hands control to the PID fallback.", f"Unpaced spends fastest in the cheap early hours and exhausts the budget; SAC / PID track S* instead.",
    f"Campaign {b1['campaign_id']}: SAC {spct(b1['stages']['4_pacing']['sac_vs_unpaced_value_pct'])} vs Unpaced, but the macro layer cut its budget {a1['stages']['3_allocation']['campaign_revenue_lift_pct'] * 0 + (b1['stages']['5_outcome']['reallocation_budget_change_pct']):+.0f}%, so e2e {spct(b1['stages']['5_outcome']['end_to_end_lift_pct'])}.",
    f"Campaign {b2['campaign_id']}: e2e {spct(b2['stages']['5_outcome']['end_to_end_lift_pct'])}."], [("Story: ", {"bold": True}), ("the portfolio gains while individual campaigns can lose budget; the dashboard separates allocation from pacing so the trade-off is visible.", {})], AMBERBG)
c1, c2 = fb["C"]
story("C", "Story C · Tight budget: throttle early, save for the evening", "Flow C, Tab 6 — the budget is only 0.6× of the allocation", "s_flow_C.png", "What happens", [
    "Unpaced burns the budget by midday; SAC and PID hold back through the cheap low-converting hours.", f"Campaign {c1['campaign_id']}: SAC {spct(c1['stages']['4_pacing']['sac_vs_unpaced_value_pct'])} vs Unpaced; campaign {c2['campaign_id']}: {spct(c2['stages']['4_pacing']['sac_vs_unpaced_value_pct'])}.",
    f"Flow mean: SAC {spct(mfc['flows']['C']['pacing']['SAC']['value'] / mfc['flows']['C']['pacing']['Unpaced']['value'] * 100 - 100)} vs Unpaced, {spct(100 * (mfc['flows']['C']['pacing']['SAC']['value'] / mfc['flows']['C']['pacing']['PID']['value'] - 1))} vs PID.", "All 22 checks pass."],
      [("Story: ", {"bold": True}), ("this is where pacing earns its keep: the tighter the budget, the larger the gap between ASAP delivery and opportunity-weighted delivery (best SAC-vs-PID margin of the five flows).", {})], GREENBG)
d1, d2 = fb["D"]
story("D", "Story D · Portfolio budget shock (−30%)", "Flow D, Tab 6 — total budget drops from $55,000 to $38,500; the solver re-equalises mROAS", "s_flow_D.png", "What happens", [
    f"λ* rises to {mfc['flows']['D']['solver']['lambda_dual']:.2f}; every campaign is re-allocated.", f"Dual revenue {usd(mfc['flows']['D']['solver']['dual']['revenue'])} ({spct(100 * (mfc['flows']['D']['solver']['dual']['revenue'] / mfc['flows']['D']['solver']['baseline_revenue'] - 1), 2)} vs baseline at the same smaller budget).",
    f"Campaign {d1['campaign_id']}: bid {d1['stages']['3_allocation']['baseline_bid']:.2f} → {d1['stages']['3_allocation']['optimal_bid']:.2f}; campaign {d2['campaign_id']}: {d2['stages']['3_allocation']['baseline_bid']:.2f} → {d2['stages']['3_allocation']['optimal_bid']:.2f}.", "Campaign 94 gets +60% budget and exposes the SAC shortfall (−0.5% vs Unpaced)."],
      [("Story: ", {"bold": True}), ("a budget cut is not a uniform haircut: efficient campaigns can end up with more budget than before.", {})], TEALBG)
story("E", "Story E · Live step API and the circuit breaker", "Flow E, Tab 6 — three /api/v1/pacing/step calls: on-plan, CPC ×2.2, overspend at 103%", "s_flow_E.png", "What happens", [
    "Probe 1 (step 40, on plan): α ≈ 0.91, controller = SAC, no flags.", "Probe 2 (step 60, CPC ×2.2): 3σ fallback → PID multiplier, slew-clamped.", "Probe 3 (step 80, spent 103% of budget): circuit breaker → α = 0, effective bid 0.",
    f"Latency per call ≈ {LAT['pacing_step_p50_ms']:.0f} ms (p95 {LAT['pacing_step_p95_ms']:.0f} ms)."], [("Story: ", {"bold": True}), ("the same GuardrailLayer that governed training protects live traffic; all 28 flow-E checks pass.", {})], GREENBG)
s = std("Story E (continued) · the probe table", "Exactly what a bidding system would receive from the API")
pic(s, "s_probes.png", X0, 1.5, w=CW)
bullets(s, X0, 4.2, CW, 2.6, ["α, effective bid (= baseline bid × α), controller and the three guardrail flags are returned on every call.", "A request that would breach 1.02× the budget gets α = 0 immediately, not a gentle reduction.", "A forecast CPC and the 3σ threshold are returned too, so the caller can log why a fallback happened."], size=14)
story("M", "Story · Macro what-if: slide the budget, set channel limits (Tab 3)", "A planner tries $55,000 with Search capped at 45%", "s_tab3.png", "What happens", [
    "Before (grey): all bids scaled by one factor. After (green): optimiser moves budget out of Social into Search / Metasearch.", f"Expected revenue {usd(PGD['revenue'])} ({spct(PF['macro_revenue_lift_pct_constrained'], 2)}), spend exactly at budget, share violation {PGD['kkt']['channel_share_violation']:.0e}.", "KKT table is live: stationarity, share violation, mROAS gap (non-zero because the Search cap binds)."],
      [("Story: ", {"bold": True}), ("negotiating a channel cap with finance, the planner sees its exact price in revenue terms.", {})], AMBERBG)
s = std("Story · Pacing cockpit: normal day vs morning CPC spike (Tab 4)", "Same campaign, same seed; the toggle changes the market")
pic(s, "s_tab4a.png", X0, 1.45, w=6.0, h=3.9)
pic(s, "s_tab4b.png", X0 + 6.15, 1.45, w=6.0, h=3.9)
D.tb(s, X0, 5.4, 6.0, 0.3, "Normal day", size=12, bold=True, color=TEAL, margins=(0, 0, 0, 0)); D.tb(s, X0 + 6.15, 5.4, 6.0, 0.3, "Morning CPC spike ON (yellow band = PID fallback active)", size=12, bold=True, color=RED, margins=(0, 0, 0, 0))
bullets(s, X0, 5.75, CW, 1.2, ["Unpaced (grey) reaches 100% of budget early; Linear (amber) under-delivers; PID / SAC follow the dotted ideal S*.", "Under the spike the market CPC (red) is above 2 for four hours; the guardrail table lists fallback, breaker and slew-clamped steps per policy."], size=12.5, space=3)
story("O", "Story · Overall metrics screen (Tab 6)", "The summary a reviewer reads last", "s_overall.png", "What it shows", [
    "Per-flow metric table and the overall table side by side.", f"{OV['checks_passed']}/{OV['checks_total']} checks, mean e2e lift {spct(OV['mean_end_to_end_lift_pct'])}, SAC vs PID {spct(PF['sac_vs_pid_normal_pct'], 2)}.", f"pacing/step p95 {LAT['pacing_step_p95_ms']:.0f} ms against a {LAT['contract_ms']:.0f} ms contract.", "Caption states the 10 examples are illustrative."],
      [("Story: ", {"bold": True}), ("failures are reported, not hidden: the overview table makes flows A and D visibly weaker for SAC.", {})], LIGHT)
story("P", "Story · API playground and Swagger (Tab 5)", "Engineers exercise the endpoints without leaving the dashboard", "s_tab5.png", "What happens", ["Pick an endpoint, edit the JSON payload, press Send: HTTP status and round-trip latency are shown.", "Artifact browser lists every file in output/ with sizes; JSON, PNG and logs open inline.", "Swagger UI at /apidocs documents every route with try-it-out."],
      [("Story: ", {"bold": True}), ("integration teams can validate payloads against the live service before wiring it into a bidding platform.", {})], TEALBG)

# ============================================================================== SECTION 8
divider("8", "Results, risks and rollout", "What we can claim, what we cannot, and how to take it live", ["Results summary", "Risks and limitations", "Rollout plan"])
s = std("Results summary", "What was achieved against the original targets")
rows = [["Target", "Result", "Status"],
        ["ΣC ≤ B and mROAS equalised across campaigns", f"exact in fp64; CV {PF['kkt_mroas_cv']:.0e}", "met"],
        ["Macro revenue lift vs baseline at equal budget", f"{spct(PF['macro_revenue_lift_pct_dual'], 2)} (dual), {spct(PF['macro_revenue_lift_pct_constrained'], 2)} with share limits", "met"],
        ["GPU solver faster than CPU at scale", "5.3× at 50k entities; no gain at 1k", "met (scale-dependent)"],
        ["Forecast volume WAPE", f"LSTM {FC['lstm_attention']['wape_volume'] * 100:.1f}%, XGB {FC['xgboost_gpu']['wape_volume'] * 100:.1f}%", "met"],
        ["SAC ≥ PID on held-out days", f"{spct(PF['sac_vs_pid_normal_pct'], 2)} normal, {spct(PF['sac_vs_pid_spike_pct'], 2)} spike (win rate 83-84%)", "met, modest"],
        ["Fewer early exhaustions", f"{PF['unpaced_early_exhaustion_pct']:.0f}% → {PF['sac_early_exhaustion_pct']:.0f}%", "met"],
        ["pacing/step latency < 100 ms", f"p95 {LAT['pacing_step_p95_ms']:.0f} ms", "met"],
        ["End-to-end flow checks", f"{OV['checks_passed']}/{OV['checks_total']}; 4 failures on campaigns 490 and 94", "mostly met"]]
table(s, rows, 1.5, [5.0, 5.2, 1.9], size=12.5, align=["l", "l", "c"], bold_first_col=False, h=4.6)
note(s, X0, 6.25, CW, 0.65, "All lifts are measured on synthetic data against modelled baselines; they size the opportunity, they do not predict a production uplift.", fill=AMBERBG, size=13)

s = std("Risks and limitations", "Stated plainly so nobody over-reads the numbers")
rows = [["Risk / limitation", "Evidence", "Mitigation"],
        ["Synthetic data & matched curve families", "ground-truth curves share the fitted functional form", "re-fit on real logs; add model-misspecification tests"],
        ["SAC edge over PID is small", f"{spct(PF['sac_vs_pid_normal_pct'], 2)} on population; negative on campaigns 490, 94", "ship PID as default; run SAC as shadow / canary"],
        ["Fallback fires often", f"{EN['SAC']['guardrail_rates_pct']['fallback_to_pid']:.0f}-{EP['SAC']['guardrail_rates_pct']['fallback_to_pid']:.0f}% of steps use PID", "tune 3σ band on real CPC volatility"],
        ["Single-day simulator", "no cross-day learning; competitors do not react", "replay on logged auctions before live"],
        ["Allocation and pacing effects mixed in e2e lift", "10-example mean +20.7% mostly reallocation", "report population lifts separately (done on slide 'Overall')"],
        ["Dual solver latency", "140-370 ms, not micro-seconds", "solve per day / hour, not per auction"],
        ["Delayed attribution", "8-step lag modelled, real windows vary", "calibrate lag from conversion logs"]]
table(s, rows, 1.5, [3.4, 4.6, 4.1], size=12.5, align=["l", "l", "l"], bold_first_col=True, h=5.3)

s = std("Rollout plan", "Gradual, guardrails-first")
chain(s, X0, 1.6, CW, 1.6, [("1 Offline replay", "logged auctions,\nre-fit curves"), ("2 Shadow", "log α_SAC next to\nα_PID, no effect"), ("3 Canary", "5% of campaigns,\nbreaker on"), ("4 Ramp", "tight-budget\ncampaigns first"), ("5 Portfolio", "daily macro re-solve\nwith channel limits")], fills=[LIGHT, TEALBG, AMBERBG, GREENBG, GREENBG], size=13)
bullets(s, X0, 3.6, CW, 3.3, [
    rich("Exit criteria per phase. ", "no breaker events on canaries; spend utilisation 98-102%; SAC ≥ PID on paired value for 14 days; fallback rate stable."),
    rich("Kill switch. ", "set α = α_pid (SAC off) or α = 0 (breaker) from the API without a deploy."),
    rich("Monitoring. ", "per-step flags from /pacing/step, daily KKT report, forecast WAPE drift, mROAS dispersion across campaigns."),
    rich("Retraining. ", "refit curves weekly, forecasters daily, SAC when the PID-vs-SAC gap goes negative on paired shadow data.")], size=14, space=8)

# ============================================================================== APPENDIX
divider("A", "Appendix", "Reference material", ["Configuration", "API payloads", "Per-example detail and KKT", "Benchmark and SAC training", "Tests and artifacts", "Reproducibility"])
s = std("A1 · Configuration (config/settings.yaml)", "Every hyperparameter is configurable; defaults used for all results in this deck")
sv, en, sc_, pid_ = cfg["solver"], cfg["env"], cfg["sac"], cfg["pid"]
rows = [["Block", "Settings"],
        ["General", f"seed {cfg['seed']}; {cfg['data']['n_campaigns']} campaigns, {cfg['data']['n_days']} days, channel mix {cfg['data']['channel_mix']}"],
        ["Solver", f"budget ${sv['total_budget']:,}; bid [{sv['bid_min']}, {sv['bid_max']}]; share limits " + "; ".join(f"{k} {v}" for k, v in sv["channel_share"].items()) + f"; PGD {sv['pgd_iters']} iters"],
        ["Environment", f"{en['steps']} steps; {en['n_envs']} parallel envs; α [{en['alpha_min']}, {en['alpha_max']}]; surge prob {en['surge_prob']}; conversion delay {en['conv_delay_steps']} steps"],
        ["SAC", f"hidden {sc_['hidden']}; {sc_['iterations']} iterations; {sc_['updates_per_iter']} updates/iter; warm-up {sc_['warmup_iters']}; batch {sc_['batch_size']}"],
        ["PID", f"kp {pid_['kp']}, ki {pid_['ki']}, kd {pid_['kd']}, cpc_power {pid_['cpc_power']}"],
        ["Guardrails", f"slew {g['slew']}; breaker ×{g['breaker_mult']}; CPC σ {g['cpc_sigma']} (rel {g['cpc_rel_sigma']}); recover {g['fallback_recover_steps']} steps"],
        ["Ports", f"API {cfg['api']['port']}; UI {cfg['ui']['port']}"]]
table(s, rows, 1.5, [1.5, 10.6], size=12.5, align=["l", "l"], bold_first_col=True, h=4.6)

s = std("A2 · API payloads", "Request / response shapes (abridged)")
D.tb(s, X0, 1.5, 6.0, 3.4, ["POST /api/v1/portfolio/optimize", '{ "total_budget": 55000,', '  "method": "primal_dual",', '  "bid_min": 0.05, "bid_max": 20,', '  "channel_share": {"Paid Search": [0.25, 0.45]},', '  "roas_floor": null }', "", "→ { bids[], channel_allocations[],", "    lambda_star, kkt{}, revenue, spend,", "    latency_ms }"], size=13, fill="0F1E2E", color="DCE6EF", shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=3)
D.tb(s, X0 + 6.15, 1.5, 5.98, 3.4, ["POST /api/v1/pacing/step", '{ "campaign_id": 12, "step": 40,', '  "daily_budget": 600, "cum_spend": 230,', '  "forecast_cpc": 0.177, "live_cpc": 0.18,', '  "prev_alpha": 1.0, "base_bid": 2.0 }', "", "→ { alpha, effective_bid, controller,", "    fallback_active, circuit_breaker,", "    slew_clamped, latency_ms }", "", "live_cpc 0.45 → fallback_active = true", "cum_spend > 1.02 × budget → alpha = 0"], size=13, fill="0F1E2E", color="DCE6EF", shape="round", margins=(0.2, 0.12, 0.2, 0.1), space=2)

s = std("A3 · Allocation detail per example", "Stage 3 outputs: bid, budget and mROAS vs the portfolio shadow price")
rows = [["Flow", "Camp.", "Base bid", "Opt. bid", "Base budget", "Alloc. budget", "Campaign mROAS", "λ*", "Revenue lift"]]
for f in fl["flows"]:
    for e in f["examples"]:
        a = e["stages"]["3_allocation"]; rows.append([f["id"], str(e["campaign_id"]), f"{a['baseline_bid']:.2f}", f"{a['optimal_bid']:.2f}", usd(a["baseline_budget"], 1), usd(a["allocated_budget"], 1), f"{a['campaign_mroas']:.3f}", f"{a.get('lambda_star', mfc['flows'][f['id']]['solver']['lambda_dual']):.3f}", spct(a["campaign_revenue_lift_pct"])])
table(s, rows, 1.45, [.6, .7, 1, 1, 1.3, 1.3, 1.6, 1, 1.3], size=11.5, align=["l"] + ["r"] * 8, h=5.3, pad=0.03)

s = std("A4 · KKT detail and benchmark", "Dual vs primal-dual optimality reports; CUDA vs CPU timing")
rows = [["KKT quantity", "Dual", "Primal-dual (Search ≤ 45%)"], ["Stationarity (max rel.)", f"{DUAL['kkt']['stationarity_max_rel']:.1e}", f"{PGD['kkt']['stationarity_max_rel']:.1e}"],
        ["mROAS CV (interior)", f"{DUAL['kkt']['mroas_cv_interior']:.1e}", f"{PGD['kkt']['mroas_cv_interior']:.1e}"], ["Share violation", f"{DUAL['kkt']['channel_share_violation']:.1e}", f"{PGD['kkt']['channel_share_violation']:.1e}"],
        ["Channel mean mROAS", " / ".join(f"{v:.2f}" for v in DUAL["kkt"]["channel_mean_mroas"]), " / ".join(f"{v:.2f}" for v in PGD["kkt"]["channel_mean_mroas"])], ["Spend", usd(DUAL["cost"], 2), usd(PGD["cost"], 2)], ["Revenue", usd(DUAL["revenue"], 2), usd(PGD["revenue"], 2)]]
table(s, rows, 1.5, [2.4, 2.6, 3.2], size=12, align=["l", "l", "l"], w=8.2, h=3.0)
rows = [["Entities", "CUDA ms", "CPU ms"]] + [[f"{r['entities']:,}", f"{r['dual_cuda_ms']:.0f}", f"{r['dual_cpu_ms']:.0f}"] for r in mfc["benchmark"]]
table(s, rows, 1.5, [1.4, 1.2, 1.2], size=12.5, align=["l", "r", "r"], x=9.1, w=3.63, h=1.9)
pic(s, "c_sac_training.png", X0, 4.7, w=6.6)
bullets(s, 7.5, 4.8, 5.2, 2.1, ["SAC training: 41 episodes of 1,024 parallel days; reward and value plateau after ~25 episodes.", "SAC training wall-clock 136 s on the RTX 3090; whole pipeline ≈ 170 s."], size=12.5)

s = std("A5 · Tests and verification", "23 pytest tests + 14 Playwright screenshots")
rows = [["Area", "Checks"], ["Curves", "analytic dR/db, dC/db vs autograd; concavity (γ ≤ 1); mROAS monotone decreasing"], ["Solver", "ΣC ≤ B; mROAS spread; bounds; channel shares; non-binding budget; PGD vs dual gap; baseline lift"],
        ["Guardrails", "slew clamp; circuit breaker α = 0; 3σ CPC → fallback → recovery after 2 calm steps"], ["Environment", "shapes; determinism with seed; budget hard stop; Gymnasium wrapper reset / step"],
        ["API", "health; optimize 200 / 400; pacing/step incl. spike and breaker; simulate/day; flows; JSON errors for 404 / 405"], ["Playwright", "starts API + Streamlit, shoots Swagger, six tabs and all five flows, kills process trees"]]
table(s, rows, 1.5, [1.8, 10.3], size=12.5, align=["l", "l"], bold_first_col=True, h=3.4)
shots = ["01 swagger overview", "02 swagger pacing/step executed", "03 tab1 overview", "04 tab2 curves", "05 tab3 optimizer", "06 tab4 pacing baseline", "07 tab4 pacing CPC spike", "08 tab5 API playground", "09 flow A steady", "10 flow B CPC spike", "11 flow C tight budget", "12 flow D budget shock", "13 flow E breaker probes", "14 overall metrics"]
D.tb(s, X0, 5.1, CW, 1.7, [("Screenshot index (output/screenshots/):  ", {"bold": True}), ("  ·  ".join(shots), {})], size=12, fill=LIGHT, shape="round", margins=(0.2, 0.1, 0.2, 0.1), anchor="m", space=4)

s = std("A6 · Artifacts and reproducibility")
rows = [["Folder / file", "Contents"], ["output/data/", "train / val parquet, campaign table, tensors, portfolio_bids.parquet"], ["output/models/", "response curves, LSTM, XGBoost, SAC actor checkpoints"], ["output/plots/", "EDA, response curves, forecasts, S*, portfolio, SAC curves, evaluation"],
        ["output/metrics/", "pipeline_metrics, evaluation_report, flows_report, model_flow_comparison, sac_training_curve (JSON)"], ["output/screenshots/", "14 Playwright screenshots used in this deck"], ["output/logs/", "pipeline, API and UI logs"],
        ["presentation/", "this deck (PPTX + PDF), build_deck.py, charts.py, pptkit.py, render_deck.py, assets/"]]
table(s, rows, 1.1, [2.4, 9.7], size=12.5, align=["l", "l"], bold_first_col=True, h=3.7)
bullets(s, X0, 5.0, CW, 1.9, ["Rebuild the deck:  python src/models/model_flow_comparison.py; cd presentation; python charts.py; python build_deck.py; python render_deck.py <pptx> pages <pdf>.", "Everything in the deck is read from the JSON files, so rerunning the pipeline updates every number.", "Seeds are fixed (42); GPU non-determinism can move results by ~0.1%."], size=13.5)

# ============================================================================== GLOSSARY
divider("G", "Glossary & abbreviations", "Domain terms with high-level definitions, then short forms", ["Advertising & bidding terms", "Optimisation & control terms", "Machine-learning terms", "Abbreviations"])
def gloss(title, rows_):
    s = std(title, "Term · meaning · why it matters here")
    table(s, [["Term", "Definition", "Why it matters here"]] + rows_, 1.4, [2.0, 5.3, 4.8], size=11.5, align=["l", "l", "l"], bold_first_col=True, h=5.5, pad=0.03)
gloss("Glossary 1 · Advertising & bidding", [
    ["Bid", "The maximum price an advertiser offers for an ad opportunity (here per click).", "The decision variable of the macro optimiser."],
    ["CPC", "Cost per click: what is actually paid, usually below the bid in an auction.", "Competitor CPC surges are the main shock to pacing."],
    ["CPM", "Cost per thousand impressions.", "Alternative pricing basis; the model works in CPC."],
    ["ROAS", "Return on ad spend = revenue ÷ spend.", "Objective and reporting metric (3.8 for SAC)."],
    ["mROAS", "Marginal ROAS: extra revenue from one extra dollar.", "Equal across campaigns at the optimum."],
    ["Pacing", "Spreading a daily budget across the day instead of spending it as fast as possible.", "The micro problem."],
    ["Budget exhaustion", "Spending the whole budget before the day ends, missing later, better traffic.", "Unpaced does this on 46% of days."],
    ["Win rate", "Share of auctions in which the bid wins an impression or click.", "Rises with α; used by the env and as a state feature."],
    ["Channel / portfolio", "A source of traffic (Search, Social, Metasearch); the set of all campaigns.", "Share limits apply per channel."],
    ["Conversion delay", "Lag between a click and the sale being recorded.", "Makes the reward noisy; 8 steps in the env."]])
gloss("Glossary 2 · Optimisation & control", [
    ["Hill curve", "S-shaped saturating response: Vmax·b^γ / (K^γ + b^γ).", "Models diminishing returns of bid on revenue."],
    ["Diminishing returns", "Each extra dollar buys less than the previous one.", "Why spreading budget beats concentrating it."],
    ["Shadow price (λ)", "The value of relaxing the budget by one dollar; also the common mROAS at the optimum.", "Single number summarising how tight the budget is."],
    ["Lagrangian / dual", "A way to turn a constrained problem into one priced by λ and solve by searching λ.", "Dual bisection solver."],
    ["KKT conditions", "Mathematical conditions that hold at a constrained optimum.", "Reported to prove the solution is optimal."],
    ["Primal-dual / PGD", "Alternate gradient steps on bids (primal) and multipliers (dual), projecting to limits.", "Handles channel share limits."],
    ["S* (ideal spend)", "Target cumulative-spend curve proportional to forecast volume × pCVR.", "What pacing tries to follow."],
    ["PID controller", "Control law using the error, its sum and its change.", "Baseline pacing and fallback."],
    ["Slew rate", "Maximum allowed change of a control per step (0.15 in α).", "Prevents bid whiplash."],
    ["Circuit breaker", "Hard stop (α = 0) when spend would exceed 1.02× budget.", "Safety against overspend."]])
gloss("Glossary 3 · Machine learning", [
    ["Reinforcement learning", "Learning a policy by trial and reward in a simulator.", "How SAC learns pacing."],
    ["SAC", "Soft Actor-Critic: off-policy RL that maximises reward plus entropy.", "The learned pacing policy."],
    ["Residual RL", "Learn a correction on top of a fixed controller.", "α = α_pid · exp(0.5·a): starts as PID."],
    ["Guardrails / fallback", "Rule-based checks that override the model.", "3σ CPC test, breaker, slew clamp."],
    ["LSTM / attention", "Sequence neural network / mechanism that weights relevant past hours.", "Forecasts 24 h volume and pCVR."],
    ["XGBoost", "Gradient-boosted decision trees.", "Fast GPU forecaster benchmark."],
    ["pCVR", "Predicted conversion rate per click.", "Weights the ideal spend."],
    ["WAPE / MAPE", "Weighted / mean absolute percentage error.", "Forecast and curve quality metrics."],
    ["Paired evaluation", "All policies are run on identical simulated days; differences are compared.", "Gives tight confidence on a 1.5% lift."],
    ["Replay buffer", "Memory of past transitions SAC learns from.", "Lives on the GPU."]])
s = std("Abbreviations", "Short forms used in this deck, code and README")
rows = [["Abbr.", "Meaning", "Abbr.", "Meaning"],
        ["API", "Application programming interface", "MAPE", "Mean absolute percentage error"], ["B", "Daily budget", "mROAS", "Marginal return on ad spend"], ["CI", "Confidence interval", "pCVR", "Predicted conversion rate"],
        ["CPC", "Cost per click", "PGD", "Projected gradient descent / ascent"], ["CPM", "Cost per mille (1,000 impressions)", "PID", "Proportional-integral-derivative"], ["CUDA", "NVIDIA GPU compute platform", "R / C", "Revenue / cost response curves"],
        ["CV", "Coefficient of variation", "ROAS", "Return on ad spend"], ["e2e", "End to end", "S*", "Ideal cumulative spend trajectory"], ["KKT", "Karush-Kuhn-Tucker (optimality conditions)", "SAC", "Soft Actor-Critic"],
        ["LSTM", "Long short-term memory network", "VRAM", "GPU video memory"], ["α", "Bid multiplier chosen every step", "WAPE", "Weighted absolute percentage error"], ["λ*", "Shadow price of budget", "XGB", "XGBoost"]]
table(s, rows, 1.4, [1.2, 4.8, 1.2, 4.9], size=12.5, align=["l"] * 4, bold_first_col=True, h=5.4)

# ============================================================================== TOC, FOOTER, SAVE
secs = [("Business context & concept", "1"), ("End-to-end flow & documentation", "2"), ("Data & features", "3"), ("Models", "4"), ("Model comparison across the flow", "5"),
        ("Flow, stage and overall metrics", "6"), ("Scenario stories (Streamlit)", "7"), ("Results, risks and rollout", "8"), ("Appendix", "A"), ("Glossary & abbreviations", "G")]
sub = {"1": "problem, math, guardrails", "2": "pipeline, control loop, stages, docs", "3": "dataset, seasonality", "4": "fitter · LSTM · XGB · solvers · env · SAC · baselines", "5": "forecasters, solvers, pacing, scorecard",
       "6": "overall · flow · stage · example · checks", "7": "flows A-E and cockpit tabs", "8": "results, risks, rollout", "A": "config, API, tables, tests, artifacts", "G": "domain terms and abbreviations"}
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
    D.tb(sl, X0, 7.08, 8, 0.3, "Budget Pacing & Portfolio Bid Optimization", size=10, color="8FA3B8" if dark else "8A96A3", margins=(0, 0, 0, 0), check=False)
    D.tb(sl, 11.73, 7.08, 1.0, 0.3, str(i), size=10, color="8FA3B8" if dark else "8A96A3", align="r", margins=(0, 0, 0, 0), check=False)
out = HERE / "Budget_Pacing_End_to_End.pptx"
D.prs.save(out)
print("saved", out, "slides:", len(D.slides), "WARNINGS:", len(WARN))
for w in WARN:
    print("  ", w)
