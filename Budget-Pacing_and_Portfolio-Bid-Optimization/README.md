# Cross-Channel Budget Pacing & Portfolio Bid Optimization

GPU-accelerated (PyTorch/CUDA + XGBoost-CUDA) system with two control layers:

* **Macro** – allocate a daily budget across 500+ campaigns / 3 channels (Paid Search, Paid Social, Hospitality/Travel Metasearch) by equalising marginal ROAS on fitted diminishing-returns curves.
* **Micro** – a Soft-Actor-Critic agent paces spend through the day (96 × 15 min) inside production guardrails (slew clamp, hard circuit breaker, 3σ-CPC PID fallback).

Everything is synthetic data, so absolute numbers only describe this simulator, not a real ad account.

## 1. Problem formulation

Per entity *i* (daily), bid *b*:

* Revenue (Hill): `R_i(b) = Vmax_i · b^γ_i / (K_i^γ_i + b^γ_i)`, with `γ_i ∈ (0, 1]`
* Spend: `C_i(b) = c_i · b^η_i`, `η_i > 1` (convex)
* `mROAS_i(b) = R_i'(b) / C_i'(b)`

> **Design choice:** a Hill curve is only concave beyond its inflection point when γ>1. I cap `γ ≤ 1` in the fit (`curves.gamma_max`) so `R` is concave everywhere; with convex `C`, mROAS is strictly decreasing in `b`, which makes every best-response a monotone root-find and the dual well-posed.

**Macro problem**

```
max_b  Σ R_i(b_i)   s.t.  Σ C_i(b_i) ≤ B,  b_min ≤ b_i ≤ b_max,  lo_k·B ≤ Σ_{i∈k} C_i ≤ hi_k·B   (channel shares)
```

Lagrangian optimum: for interior entities `mROAS_i(b_i*) = λ*` (+ channel multipliers when a share limit binds).

**Micro problem** – maximise conversion value over 96 steps subject to the daily cap, with an opportunity-weighted ideal cumulative spend `S*_t = B · cumsum(V̂·pCVR̂)/Σ(V̂·pCVR̂)`.

## 2. Architecture

```mermaid
flowchart LR
  G["Synthetic generator<br/>3 channels x 510 campaigns x 60d x 24h"] --> RC["GPU Hill/power-law fitter<br/>Adam + LBFGS, all entities batched"]
  G --> F["Forecasters: LSTM-attention + XGBoost-CUDA<br/>volume & pCVR, next 24h"]
  RC --> S["Portfolio solver<br/>dual bisection + primal-dual PGD"]
  S -->|baseline bids b*, daily budgets| P
  F -->|S*_t, forecast CPC| P
  subgraph P["Intraday pacing"]
    E["Vectorised auction replay env<br/>GPU, 96 steps"] <--> A["SAC residual agent"]
  end
  P --> V["Evaluator: SAC vs PID vs Linear vs Unpaced"]
  S & P --> API["Flask API + Swagger"]
  API --> UI["Streamlit 5-tab cockpit"]
  V --> O["(output/: data, models, plots, metrics, logs, screenshots)"]
```

**Control loop (one 15-min step)**

```mermaid
flowchart TD
  O["Observe state: time_remaining, budget_remaining, spend error vs S*, win rate, remaining opportunity, prev alpha, CPC ratio, pacing pressure"] --> PID["PID + feed-forward + CPC-aware term -> alpha_pid"]
  O --> SAC["SAC residual: alpha = alpha_pid * exp(0.5 a)"]
  SAC --> G1{"live CPC > forecast + 3 sigma?"}
  PID --> G1
  G1 -- yes --> FB["use alpha_pid until CPC calm for 2 steps"]
  G1 -- no --> AG["use SAC alpha"]
  FB --> G2{"spend + projected step > 1.02 B?"}
  AG --> G2
  G2 -- yes --> PAUSE["circuit breaker: alpha = 0"]
  G2 -- no --> SL["slew clamp |d alpha| <= 0.15, clip to 0.2..2.0"]
  SL --> ENV["auction env -> spend, wins, delayed conversions"]
  PAUSE --> ENV
  ENV --> O
```

### Implementation notes (deviations / things worth knowing)

* **SAC is residual on top of PID.** A plain SAC (action = α directly) trained from scratch was *worse* than the PID baseline after several thousand iterations. The agent now outputs `a ∈ [-1,1]` and the multiplier is `α = α_pid · exp(0.5·a)`, clipped to `[0.2, 2.0]`. The state is the five specified features plus previous α, live/forecast CPC ratio, forecast pacing pressure, a time phase, and log α_pid.
* **Trained inside the guardrails.** The SAC agent is trained with the same CPC-fallback / breaker / slew layer it runs under in production, with 30 % of training episodes containing a randomised long CPC spike. Training with the guardrails off, then evaluating with them on, lost 1-1.6 % to PID.
* **Training reward uses click-time attributed value** (delay-free credit assignment). **Reported metrics use realised value**, with conversions delayed 8 steps and flushed at day end. With the delayed value as the training reward, SAC did not beat PID.
* **The PID baseline is cost-aware** (`pid.cpc_power=1`: α is scaled by `(live CPC/forecast CPC)^-1`). A naive PID that chases the spend target during a CPC surge was a weak baseline and also a bad fallback, so SAC's reported lift is against the stronger controller.
* **Dual solver speed.** The outer λ search evaluates a 64-point log-grid in parallel and refines it; on CUDA the coarse search runs in fp32 (consumer GPUs have weak FP64) and is polished in fp64 so `ΣC ≤ B` holds exactly. Timings are tens-to-hundreds of milliseconds (table below), not microseconds.
* The curve fitter's `mROAS` MAPE vs ground truth is ~10 %, much higher than revenue (3 %) / cost (1.5 %) – derivatives are the harder quantity to recover.
* Synthetic ground truth is generated from the same Hill/power-law families that are fitted, so fit quality here is optimistic relative to real data.

## 3. Setup

```bash
# use an environment that already has a CUDA build of PyTorch (tested: torch 2.15.0+cu132, RTX 3090)
pip install -r requirements.txt          # does not reinstall CUDA torch if already present
python -m playwright install chromium    # only needed for tests/verify_playwright.py
python -c "import torch; print(torch.cuda.is_available())"
```
Without a GPU everything falls back to CPU (XGBoost uses `device="cpu"`); training takes longer.

```bash
python run_e2e_pipeline.py               # ~3 min on an RTX 3090 (use --quick for a ~40 s smoke run)
python -m pytest                          # 23 tests
python -m src.models.flows                # end-to-end flow report (also run by the pipeline)
python -m src.api.app                     # API on :5055, Swagger at /apidocs
python -m streamlit run src/ui/streamlit_app.py --server.port 8505
python tests/verify_playwright.py         # starts both servers, screenshots, shuts them down
```

## 4. API (curl)

```bash
curl http://127.0.0.1:5055/health

curl -X POST http://127.0.0.1:5055/api/v1/portfolio/optimize -H "Content-Type: application/json" \
  -d '{"total_budget":55000,"method":"primal_dual","channel_share":{"Paid Search":[0.25,0.45],"Paid Social":[0.15,0.45],"Hospitality/Travel Metasearch":[0.15,0.5]}}'

curl -X POST http://127.0.0.1:5055/api/v1/pacing/step -H "Content-Type: application/json" \
  -d '{"campaign_id":3,"step":40,"spent_to_date":80,"daily_budget":200,"live_cpc":0.18,"base_bid":1.07,"prev_alpha":0.9}'

curl "http://127.0.0.1:5055/api/v1/flows?id=B"      # end-to-end flow report (add &series=true for plot data)

curl -X POST http://127.0.0.1:5055/api/v1/simulate/day -H "Content-Type: application/json" \
  -d '{"campaign_id":3,"daily_budget":200,"cpc_spike":true,"seed":7}'
```
Every response carries `latency_ms` and an `X-Latency-Ms` header; errors are structured JSON (`{"error":{"type","message","details"}}`). `pacing/step` returns `alpha`, `effective_bid = b*·alpha`, `flags` (`cpc_3sigma_fallback_to_pid`, `circuit_breaker`, `slew_clamped`), `fallback_active`, and the forecast CPC / threshold used.

## 5. Results (from `output/metrics/*.json`; 510 campaigns, 2048 held-out episodes)

**Models**

| Component | Result |
|---|---|
| GPU curve fit (510 entities, all at once) | 2.6 s; revenue MAPE 3.1 %, cost MAPE 1.5 %, mROAS MAPE 9.6 % |
| LSTM-attention forecaster | volume WAPE 8.0 %, pCVR WAPE 6.4 % |
| XGBoost (`device=cuda`) | volume WAPE 9.2 %, pCVR WAPE 7.3 % |

**Macro solver** (budget $55,000, 510 campaigns)

| Policy | Expected revenue | vs baseline | Channel shares (Search/Social/Meta) |
|---|---|---|---|
| Baseline: all bids scaled by one scalar | $198,638 | – | 39.6 / 31.6 / 28.8 % |
| Dual bisection (no share limits) | $204,302 | **+2.85 %** | 50.0 / 22.2 / 27.8 % |
| Primal-dual PGD (Search ≤ 45 % binds) | $203,970 | **+2.68 %** | 45.0 / 24.5 / 30.5 % |

KKT: dual solve has stationarity ≈ 1e-15 and mROAS coefficient of variation ≈ 2e-13 (all channels at λ* = 1.2895). With Search capped, Search mROAS stays above the others (1.42 vs 1.18) – expected, the cap's shadow price. Budget violation is 0 and share violation ≤ 2e-6.

Dual-solver scaling (warm, `output/metrics/pipeline_metrics.json`):

| Entities | CUDA | CPU |
|---|---|---|
| 1,000 | 142 ms | 191 ms |
| 10,000 | 159 ms | 894 ms |
| 50,000 | 371 ms | 1,971 ms |

**Intraday pacing** (mean per campaign-day; "SAC" runs with all guardrails)

| Scenario | Policy | Value | ROAS | Budget util. | Early exhaustion | Traj. error (% B) |
|---|---|---|---|---|---|---|
| Normal | Unpaced | 328.9 | 3.44 | 101.7 % | **46.2 %** | 13.4 |
| | Linear (static α) | 341.1 | 3.70 | 98.4 % | 0 % | 6.8 |
| | PID (cost-aware) | 359.3 | 3.84 | 99.6 % | 0 % | 2.3 |
| | **SAC** | **364.7** | 3.85 | 100.9 % | 0 % | 1.7 |
| Morning CPC spike (2.5×, 6-10am) | Unpaced | 320.9 | 3.40 | 100.7 % | 22.8 % | 8.5 |
| | Linear | 310.9 | 3.64 | 91.0 % | 0 % | 4.4 |
| | PID | 348.1 | 3.72 | 99.6 % | 0 % | 3.5 |
| | **SAC** | **354.2** | 3.74 | 100.9 % | 0 % | 3.0 |

SAC vs PID: **+1.53 % ± 0.10** (normal, 84 % paired win rate) and **+1.77 % ± 0.11** (spike, 83 %); vs Unpaced +10.9 % / +10.4 %. SAC guardrail activity: PID fallback on 20.6 % / 35.3 % of steps, breaker 0.9 %, slew clamp 15 % / 18 %. The lift over PID is modest and rests on the simulator's assumptions; SAC utilisation runs ~1 % above budget (always ≤ the 1.02× cap).

## 6. End-to-end flows (5 flows × 2 campaigns)

Every example runs the full chain and records metrics + pass/fail checks at each stage (`python -m src.models.flows` → `output/metrics/flows_report.json`; API: `GET /api/v1/flows?id=A&series=true`; UI: **Tab 6**).

```mermaid
flowchart LR
  S1["1 Curve fit<br/>R/C/mROAS error vs truth"] --> S2["2 Forecast and S*<br/>LSTM + XGB WAPE, S* error"] --> S3["3 Macro allocation<br/>bid, budget, mROAS vs lambda*"] --> S4["4 Intraday pacing<br/>SAC / PID / Linear / Unpaced + guardrails"] --> S5["5 Outcome<br/>value and ROAS vs status quo"]
```

| Flow | Scenario | Examples (campaign · channel) |
|---|---|---|
| **A** Steady day · SAC pacing | Normal competition. Macro layer hands the campaign its optimal budget; SAC paces it along the opportunity-weighted trajectory. | 36 · Paid Search; 490 · Hospitality |
| **B** Morning CPC spike · PID fallback | Competitors drive CPC 2.5x for 6-10am. The 3-sigma test hands control to the PID fallback until CPC calms; budget must still last the day. | 66 · Paid Social; 203 · Paid Search |
| **C** Tight budget (0.6x) · throttling | Daily budget is only 60% of the allocation: pacing must throttle early and save spend for the high-pCVR evening hours instead of exhausting at midday. | 379 · Hospitality; 499 · Paid Social |
| **D** Portfolio budget shock (-30%) · re-optimise | Total budget is cut 30%. The macro solver re-equalises mROAS at a higher shadow price and hands every campaign a smaller budget. | 94 · Paid Search; 383 · Paid Social |
| **E** Live step API · circuit breaker | Three live /pacing/step calls: on-plan, a CPC spike (fallback), and an overspend at 103% of budget (breaker pauses bids). | 389 · Hospitality; 293 · Paid Search |

**Per-example, per-stage metrics**

| Flow | Campaign | S1 rev. MAPE | S2 LSTM vol. WAPE | S2 S* err | S3 bid (base→opt) | S3 budget (base→alloc) | S4 SAC vs PID | S4 SAC vs Unpaced | S5 e2e lift | Checks |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 36 | 3.1% | 6.9% | 1.4% | 1.69→2.04 | $84→$106 | -2.2% | +9.4% | +20.0% | 11/11 |
| A | 490 | 4.2% | 7.0% | 2.2% | 1.66→1.50 | $141→$124 | +0.1% | -7.8% | -11.1% | 9/11 |
| B | 66 | 2.1% | 6.3% | 1.5% | 0.88→0.48 | $83→$40 | +0.8% | +44.0% | -42.4% | 12/12 |
| B | 203 | 4.9% | 7.8% | 1.4% | 2.57→2.69 | $131→$140 | -0.7% | +3.0% | +10.8% | 12/12 |
| C | 379 | 5.8% | 8.8% | 2.3% | 1.22→1.60 | $95→$134 | +4.8% | +20.2% | +94.7% | 11/11 |
| C | 499 | 2.6% | 6.8% | 2.2% | 0.88→0.76 | $161→$128 | +2.7% | +41.5% | +5.7% | 11/11 |
| D | 94 | 1.7% | 7.3% | 1.1% | 1.06→1.51 | $56→$90 | -0.3% | -0.5% | +66.3% | 9/11 |
| D | 383 | 3.6% | 7.2% | 1.9% | 0.91→0.86 | $76→$71 | -0.5% | +14.7% | +5.6% | 11/11 |
| E | 389 | 2.8% | 6.5% | 2.0% | 1.41→1.70 | $90→$116 | +5.0% | +25.4% | +34.4% | 14/14 |
| E | 293 | 2.9% | 5.4% | 1.2% | 3.32→3.83 | $154→$189 | +0.1% | +12.7% | +22.4% | 14/14 |

**Per-flow means**

| Flow | Curve MAPE | LSTM WAPE | Campaign rev. lift (macro) | SAC vs PID | SAC vs Unpaced | e2e lift | ROAS baseline→system | Checks |
|---|---|---|---|---|---|---|---|---|
| A | 3.7% | 7.0% | +3.7% | -1.06% | +0.8% | +4.5% | 3.66→3.68 | 20/22 |
| B | 3.5% | 7.0% | -8.3% | +0.05% | +23.5% | -15.8% | 2.98→3.21 | 24/24 |
| C | 4.2% | 7.8% | +4.7% | +3.71% | +30.8% | +50.2% | 2.40→3.26 | 22/22 |
| D | 2.7% | 7.3% | +7.9% | -0.40% | +7.1% | +36.0% | 4.25→4.64 | 20/22 |
| E | 2.9% | 5.9% | +7.4% | +2.53% | +19.0% | +28.4% | 5.34→5.48 | 28/28 |

**Overall**

| Metric | Value |
|---|---|
| Checks passed | 115 / 119 |
| Macro revenue lift vs baseline (dual / share-capped) | 2.85% / 2.68% |
| mROAS equalisation CV | 2.2e-13 |
| SAC vs PID, normal / spike (2048 episodes) | +1.53% / +1.77% |
| SAC vs Unpaced, normal / spike | +10.9% / +10.4% |
| Early exhaustion Unpaced → SAC | 46.2% → 0.0% |
| Examples with early exhaustion, baseline → system | 4 → 0 of 10 |
| Mean curve MAPE / LSTM WAPE | 3.4% / 7.0% |
| Mean e2e lift / vs PID (10 examples) | +20.7% / +0.97% |
| pacing/step latency p50 / p95 (contract 100 ms) | 7 / 8 ms |
| Optimize solve time (incl. share-limit PGD) | 942 ms |

**How to read this.** The 10 examples are illustrative traces chosen by rule (channel + campaign-size quantile), not a random sample; the portfolio rows (2048 held-out episodes) are the representative numbers. The *end-to-end lift* mixes two effects that the table separates in the UI: the macro layer moves budget between campaigns (a campaign can lose budget while the portfolio gains: flow B campaign 66 has −52 % budget and a −42 % e2e lift), and pacing adds on top of that.

**4 of 119 checks fail, and they are real findings, not hidden:**

* flow A, campaign 490: S4 budget binds -> SAC value >= Unpaced (-7.8%)
* flow A, campaign 490: S5 pacing component >= 0 when budget binds (e2e -11.1% = allocation -12.1% budget + pacing -7.8%)
* flow D, campaign 94: S4 budget binds -> SAC value >= Unpaced (-0.5%)
* flow D, campaign 94: S5 pacing component >= 0 when budget binds (e2e +66.3% = allocation +60.0% budget + pacing -0.5%)

The 4 failures are two campaigns (490 in flow A, 94 in flow D), each failing both the S4 and S5 "SAC ≥ Unpaced when the budget binds" checks: SAC trails Unpaced by 7.8 % on campaign 490 and 0.5 % on campaign 94. That is a genuine weakness of the SAC policy on those campaigns, not a test artefact.

## 7. Artifacts

Plots: [evaluation](output/plots/evaluation_comparison.png) · [cumulative spend](output/plots/cumulative_spend_trajectories.png) · [portfolio](output/plots/portfolio_optimization.png) · [response curves](output/plots/response_curves.png) · [forecasts](output/plots/forecast_comparison.png) · [ideal spend S*](output/plots/ideal_spend_trajectory.png) · [SAC training](output/plots/sac_training_curves.png) · [EDA diurnal](output/plots/eda_diurnal.png)

![evaluation](output/plots/evaluation_comparison.png)
![portfolio](output/plots/portfolio_optimization.png)

Screenshots (Playwright, headless; regenerate with `python tests/verify_playwright.py`): [Swagger](output/screenshots/01_swagger_overview.png) · [Swagger pacing/step executed](output/screenshots/02_swagger_pacing_step_executed.png) · [Tab 1](output/screenshots/03_streamlit_tab1_overview.png) · [Tab 2](output/screenshots/04_streamlit_tab2_curves.png) · [Tab 3](output/screenshots/05_streamlit_tab3_optimizer.png) · [Tab 4](output/screenshots/06_streamlit_tab4_pacing_baseline.png) · [Tab 4 CPC spike](output/screenshots/07_streamlit_tab4_pacing_cpc_spike.png) · [Tab 5](output/screenshots/08_streamlit_tab5_api_playground.png) · **Tab 6 flows:** [A steady](output/screenshots/09_streamlit_tab6_flow_A_steady.png) · [B CPC spike](output/screenshots/10_streamlit_tab6_flow_B_cpc_spike.png) · [C tight budget](output/screenshots/11_streamlit_tab6_flow_C_tight_budget.png) · [D budget shock](output/screenshots/12_streamlit_tab6_flow_D_budget_shock.png) · [E breaker probes](output/screenshots/13_streamlit_tab6_flow_E_breaker_probes.png) · [overall metrics](output/screenshots/14_streamlit_tab6_overall_metrics.png)

![tab4](output/screenshots/07_streamlit_tab4_pacing_cpc_spike.png)
![flow B](output/screenshots/10_streamlit_tab6_flow_B_cpc_spike.png)
![flow E](output/screenshots/13_streamlit_tab6_flow_E_breaker_probes.png)
![overall](output/screenshots/14_streamlit_tab6_overall_metrics.png)

Metrics JSON: `output/metrics/{pipeline_metrics,evaluation_report,sac_training_curve}.json`. Checkpoints: `output/models/`. Logs: `output/logs/`.

## 8. Layout

```
config/settings.yaml     all hyperparameters, guardrails, ports
src/utils/               device/seed/VRAM, logging, shared inference runtime (API + UI)
src/data/                synthetic generator
src/models/              response_curves, traffic_forecaster, portfolio_solver, auction_env, rl_pacing_agent, evaluator, flows
src/api/app.py           Flask + Flasgger        src/ui/streamlit_app.py   6-tab UI (Tab 6 = end-to-end flows)
tests/                   test_solver_and_rl.py, verify_playwright.py
run_e2e_pipeline.py      one-command pipeline
```
