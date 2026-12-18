# Bidding Optimization — GPU-Accelerated Bidding Systems Portfolio

A monorepo of eight self-contained, GPU-accelerated (PyTorch/CUDA, XGBoost-CUDA) bidding systems for different advertising verticals. Each folder is an independent project that generates **synthetic data**, trains models, evaluates them offline (counterfactual/replay), and serves results through a **Flask REST API** and a **Streamlit UI**; most also ship a PPTX/PDF presentation and tests. Numbers describe each simulator, not real ad accounts.

> This file is generated from the README of each subfolder. Full per-project documentation is included below (headings demoted two levels; in-page anchor links inside a project section may not resolve — use the section's table of contents by heading name instead).

## High-level overview

All projects share one idea: **bid on the true economic value of an impression, not on a proxy (clicks, revenue, raw conversion rate).** They differ in which value they correct for.

| # | Project | Domain | Core idea |
|---|---|---|---|
| 1 | [RTB & Programmatic Impression Valuation](#1-rtb--programmatic-impression-valuation) | Hospitality retargeting on open exchanges | Two-stage GPU system: DCNv2+ESMM multi-task valuation (pCTR, pCVR, booking value) then censored survival bid shading (log-normal clearing-price model) with a batched `argmax (v-b)·F(b|x)` solver; Flask API + Streamlit studio. |
| 2 | [Mobile Gaming UA Bidding](#2-mobile-gaming-ua-bidding) | Mobile-game user acquisition (iOS SKAN vs Android GAID) | pIPM × pLTV (incl. whale modelling) with censored bid shading and budget pacing on 150k OpenRTB-style impressions. |
| 3 | [E-Commerce Dynamic Product Ads (DPA) Profit Optimizer](#3-e-commerce-dynamic-product-ads-dpa-profit-optimizer) | E-commerce product ads | Bids on expected net contribution margin instead of revenue/ROAS: avoids 'Revenue Traps', favours 'Profit Gems', values loss-leaders via halo basket profit. |
| 4 | [Fintech & Credit-Card Acquisition](#4-fintech--credit-card-acquisition) | Credit-card acquisition | Bids on Expected Approved Value (pCTR·pCVR·pApproval·bounty) to fix adverse selection, with first-price shading, PID pacing and a circuit breaker. |
| 5 | [Value-Based Bidding (pLTV & Margin)](#5-value-based-bidding-pltv--margin) | Hospitality + high-ticket retail | Computes real-time Expected Net Contribution Margin per conversion and ships it to Google Ads (OCI + adjustments) and Meta CAPI so tROAS optimises profit. |
| 6 | [Incrementality-Driven (Uplift) Bidding](#6-incrementality-driven-uplift-bidding) | Causal uplift RTB | Values impressions by causal effect τ(x)=P(Y\|T=1)−P(Y\|T=0): suppresses Sure Things, blocks Sleeping Dogs, funds Persuadables. |
| 7 | [Budget Pacing & Portfolio Bid Optimization](#7-budget-pacing--portfolio-bid-optimization) | Cross-channel (Search, Social, Travel metasearch) | Macro: equalise marginal ROAS across 500+ campaigns on fitted Hill curves. Micro: Soft-Actor-Critic intraday pacing with guardrails. |
| 8 | [Inventory- & Capacity-Aware Bidding](#8-inventory---capacity-aware-bidding) | Perishable inventory / price-contested metasearch | Shadow-price-adjusted bidding `pCVR·(V−λ(inv))·ψ(parity)`: avoids paying for organic sell-outs, bids up on distressed capacity, backs off when undercut. |

### Common architecture

1. **Value model** – predict click / conversion / approval / LTV / uplift / margin (DCNv2, ESMM, XGBoost, LSTM, monotone models).
2. **Bid transform** – convert value to a bid; first-price **bid shading** on censored win-price data where relevant (`b* = argmax (V−b)·F_win(b|x)`).
3. **Control layer** – budget pacing (PID / SAC / dual variables), guardrails and circuit breakers.
4. **Evaluation** – offline counterfactual / replay backtests vs. a naive baseline (ROAS, CPA, profit).
5. **Serving** – Flask API (Swagger) + Streamlit app, Playwright verification, pytest tests.

### How the projects relate

- **Valuation**: RTB (1), Mobile Gaming (2), DPA (3), Fintech (4), Value-Based (5) each define a *value of an impression* for a specific vertical (booking value, pLTV, net margin, approved value, contribution margin).
- **Causal & scarcity corrections**: Incrementality (6) discounts value that would occur anyway; Inventory (8) subtracts the shadow price of scarce capacity.
- **Allocation**: Budget Pacing (7) sits above/beside the others, splitting budget across campaigns/channels and pacing it intraday.

---

## 1. RTB & Programmatic Impression Valuation

*Folder: [`Real-Time-Bidding-(RTB)_and_Programmatic-impression-valuation`](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/)*

### RTB & Programmatic Impression Valuation — Hospitality Retargeting

GPU-accelerated, two-stage Real-Time-Bidding system for open-exchange hospitality retargeting:

1. **Stage 1 — DCNv2 + ESMM** multi-task valuation: pCTR, pCVR, booking value, without post-click sample-selection bias.
2. **Stage 2 — Censored survival bid shading:** log-normal clearing-price model `F(b|x)` trained on right-censored first-price logs, plus a batched GPU solver for `b* = argmax (v−b)·F(b|x)`.
3. **Serving:** Flask REST API (Swagger at `/apidocs`) and a 6-tab Streamlit studio.

#### Quick start
```bash
pip install -r requirements.txt
playwright install chromium
./run_e2e.sh --fast-dev      # ~1.5 min: 25k rows. `./run_e2e.sh --full` = 250k rows
```
`run_e2e.sh` runs: data → feature viz → train both models → eval + plots → pytest → Flask + Streamlit → Playwright screenshots → verification that all 31 expected artifacts exist and are non-empty. Flask on `:5000`, Streamlit on `:8501`.

#### Architecture
```mermaid
flowchart LR
  R[OpenRTB bid request] --> E[Feature encoding<br/>10 categorical + 6 continuous]
  E --> D[DCNv2: low-rank cross ‖ residual deep]
  D --> H1[pCTR] & H2[pCVR] & H3[Booking value V̂]
  H1 & H2 & H3 --> V["v = pCTR·pCVR·V̂·κ / tROAS"]
  E --> S[Clearing-price net → μ(x), σ(x)]
  V --> O["GPU solver: b* = argmax (v−b)·F(b)"]
  S --> O
  O --> G[Guardrails: floor · cap · α · pacing]
  G --> B[Bid response + latency breakdown]
```
Code map: `src/data` (generator, features, viz) · `src/models` (`dcnv2_esmm.py`, `bid_shader.py`, `baselines.py`) · `src/training` · `src/inference/rtb_engine.py` · `api/app.py` · `ui/streamlit_app.py` · `tests/`.

#### Math
**ESMM.** `pCTR = σ(z_ctr)`, `pCVR = σ(z_cvr)`, `pCTCVR = pCTR·pCVR`. Loss over the *entire* impression space:
`L = BCE(pCTR, click) + BCE(pCTCVR, conv) + 0.5·Huber(log V̂, log V | conv=1)`; `V̂ = exp(z_val)`. pCVR is never trained on the clicked subset alone, which removes selection bias.
**DCNv2 cross layer (low rank).** `x_{l+1} = x_0 ⊙ (V_l(U_lᵀ x_l) + b_l) + x_l`.
**Impression value (CPM $).** `v = 1000·pCTR·pCVR·V̂·κ / tROAS`, where κ is an attribution/incrementality calibration stored in `feature_metadata.json`.
**Censored likelihood.** `ln z | x ~ N(μ(x), σ(x)²)`. Won auction (price `z` observed): `−log f(z)`. Lost auction (only own bid `c`): `−log(1 − F(c))` using a stable `log_ndtr`. Lost auctions with a `min_bid_to_win` signal (30%) are treated as an approximate exact observation of `z`.
**Shading.** Grid of 128 log-spaced bids on `[floor, min(v, cap)]`, argmax, then one Newton step on the first-order condition `−F(b) + (v−b)f(b) = 0`. Final bid = `α·b* + (1−α)·v`, clipped to guardrails.

#### Honest notes on the simulated world
* Everything is **synthetic**. Base CTR/CVR are inflated (~5% / ~17%) so that a 25k-row fast-dev run has enough labels; κ deflates these into market-plausible CPMs (median value ≈ $14).
* Clicks/conversions are simulated for the *entire* impression space (not only won ones) so ESMM's selection-bias claim can be checked against the known ground truth (`valuation_metrics.json → esmm_vs_ground_truth`).
* The counterfactual replay uses the simulated true clearing price and true conversion outcomes, so it is exact within the simulation. It does not estimate real-market performance.
* `--fast-dev` models are small-data models: pCTR AUC ≈ 0.665, pCTCVR AUC ≈ 0.707 on 3.7k test rows (only ~40 test conversions). Use `--full` for more meaningful numbers.
* Data lives on the GPU as pinned→device tensors (no `DataLoader`); `cupy`/`cudf` are optional and fall back to numpy/pandas (the numpy path is what was exercised on the dev machine); `torch.compile` is used only when Triton is available.

#### Results (fast-dev run, RTX 3090, CUDA 13.2, torch 2.15)
Counterfactual first-price replay, 3,706 held-out impressions, tROAS 4×:

| Strategy | Win rate | Spend $ | Gross bookings $ | Realized ROAS | Net surplus $ |
|---|---|---|---|---|---|
| A Static segment | 29.9% | 5.39 | 37.3 | 6.9× | 4.9 |
| B Unshaded DCNv2 | 68.7% | 66.34 | 370.0 | 5.6× | 26.4 |
| C DCNv2 + shading | 51.7% | 25.39 | 310.0 | 12.2× | **46.6** |

Shading cut spend by ~62% vs. truth-telling and raised net surplus by ~76%. Realized ROAS on this small test set is noisy (few conversions).
Shader: test censored NLL 1.504 vs. 2.090 for a context-free log-normal; win-prob ECE 0.014; p10–p90 interval covers the true clearing price 76% of the time.

##### GPU latency (server-side, CUDA-graph path; excludes HTTP/JSON)
| Batch | p50 ms | p95 ms | p99 ms | Throughput (imps/s) |
|---|---|---|---|---|
| 1 | 0.53 | 1.03 | 1.20 | 1.7k |
| 100 | 0.74 | 1.05 | 1.28 | 126k |
| 1,000 | 2.02 | 2.28 | 2.34 | 486k |
| 2,500 | 4.13 | 4.44 | 4.57 | 599k |
| 5,000 | 7.63 | 8.08 | 8.27 | 651k |

Isolated surplus solver, 1,000 bids: **p50 1.22 ms / p99 1.93 ms** (target < 2 ms; launch-bound, so p99 is close to the limit). Single bids run through two CUDA graphs (valuation, shading) with stage timing in between. Over HTTP a single `/bid` adds Flask/JSON overhead of a few ms on top; large batches in the Streamlit profiler exceed 10 ms mostly from CPU feature encoding and JSON, and the 10 ms SLA applies to single bids.

#### API
```bash
curl localhost:5000/health
curl -X POST localhost:5000/api/v1/bid -H 'Content-Type: application/json' -d '{
  "bid_request": {"searched_destination":"Miami","days_to_checkin":6,"loyalty_tier":"Gold","exchange":"Magnite",
                  "ad_slot_size":"native","device_os":"iOS","hour_of_day":20,"creative_type":"DynamicRate"},
  "target_roas": 4.0, "reserve_floor_cpm": 0.5, "max_cpm_cap": 60, "alpha": 1.0}'
curl -X POST localhost:5000/api/v1/batch_bid -H 'Content-Type: application/json' -d '{"requests":[{},{}],"target_roas":4}'
curl -X POST localhost:5000/api/v1/simulate_auction -H 'Content-Type: application/json' -d '{"n_impressions":2000}'
curl localhost:5000/api/v1/metrics
```
Endpoints: `/health`, `/api/v1/predict`, `/api/v1/bid`, `/api/v1/batch_bid` (≤5,000), `/api/v1/simulate_auction`, `/api/v1/metrics`, `/api/v1/personas`, Swagger UI at `/apidocs`. Invalid input returns HTTP 400 with JSON details. Unknown categories map to an OOV embedding. Guardrails: the cap can bind for very high-value impressions (e.g. the Miami persona, v≈$172 vs. cap $60); impressions with `v` below the reserve floor are no-bids.

#### End-to-end flow with per-stage metrics and worked examples
The Streamlit **Tab 6 · End-to-End Flow** walks one impression through every stage. Each stage shows at least two worked examples and the measured metrics of that stage (read live from `output/metrics/`). Fast-dev numbers:

```mermaid
flowchart TB
  S0["0 · Auction logs<br/>25,000 rows · win 50% · censored 50% · 249 conversions"] --> S1["1 · Feature encoding<br/>10 categorical + 6 continuous · unseen → OOV"]
  S1 --> S2["2 · DCNv2 + ESMM<br/>AUC pCTR 0.665 · pCTCVR 0.706 · ECE 0.012 · value log-MAE 0.40"]
  S1 --> S3["3 · Clearing price F(b|x)<br/>censored NLL 1.50 vs 2.09 baseline · win-prob ECE 0.014"]
  S2 --> S4["4 · GPU surplus solver<br/>1,000 bids: p50 1.22 ms · p99 1.93 ms"]
  S3 --> S4
  S4 --> S5["5 · Guardrails<br/>floor · cap · alpha · pacing"]
  S5 --> S6["6 · First-price auction<br/>surplus C $47.1 vs B $26.0 · spend C $25.8 vs B $67.0"]
  S6 --> T["Overall · single bid p50 0.53 ms / p99 1.20 ms (SLA 10 ms)"]
```

| Stage | Example 1 | Example 2 | Stage metrics |
|---|---|---|---|
| 0 Logs (censoring) | Won: Cancun/PubMatic, price observed | Lost + min-bid-to-win signal (Las_Vegas); a third row shows plain right-censoring | 50% censored, 30% of losses carry a signal |
| 1 Encoding | Miami Booker → index/standardised values | Low-Margin Prospect → index/standardised values | 115 embedding rows, κ = 0.0072 |
| 2 Valuation | Miami Booker: pCTR 22.6%, pCVR 29.3%, v = $172 CPM | Low-Margin: pCTR 2.7%, pCVR 11.5%, v = $6.13 CPM | AUC 0.665 / 0.706, ECE 0.012 / 0.004 |
| 3 Clearing price | Miami: μ 4.02, σ 0.51 (p50 ≈ $56) | Low-Margin: μ 0.17, σ 0.32 (p50 ≈ $1.2) | NLL gain 0.59, p10–p90 coverage 76% |
| 4 Shading | Miami: shade 54%, P(win) 75% | Low-Margin: shade 69%, P(win) 93% | solver p50 1.22 ms |
| 5 Guardrails | Miami: b* $78 → capped at $60 | Casual Blog: v $0.45 < floor → no-bid; Low-Margin passes through | stage latencies (feature / valuation / shading) |
| 6 Auction | Replay where shading wins cheaper than unshaded | Replay where shading loses (the cost of shading) | C vs B: −62% spend, +81% surplus |

Overall (3,706 held-out impressions, tROAS 4×): C vs B spend −62%, surplus +81%; C vs A surplus +855%; realized ROAS 12.0× (noisy on this small test set); single-bid p50/p99 0.53/1.20 ms.
The example selection in stage 6 is automatic: Example 1 is the first impression where both shaded and unshaded bids win and shading is profitable; Example 2 is the first where unshaded wins and shaded loses. The metric-annotated diagram is also on Tab 5.

![end-to-end flow](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/screenshots/07_streamlit_tab6_end_to_end_flow.png)

#### Output directory map
| Path | Contents |
|---|---|
| `output/models/` | `dcnv2_esmm_best.pt`, `bid_shader_best.pt`, `feature_metadata.json` (vocab, scalers, κ) |
| `output/feature_visualizations/` | 5 EDA PNGs (300 DPI) |
| `output/plots/` | 6 training/eval/latency PNGs |
| `output/screenshots/` | Swagger + 6 Streamlit tab captures |
| `output/metrics/` | `training_history.csv`, `shading_history.csv`, `valuation_metrics.json`, `shading_metrics.json`, `auction_counterfactual_comparison.json`, `gpu_latency_benchmarks.json` |
| `output/logs/` | `pipeline.log`, `train_*.jsonl`, `evaluation_audit.log`, `api_telemetry.jsonl` |

##### Visuals
![ctr/cvr](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/feature_visualizations/01_ctr_cvr_by_intent_and_creative.png)
![censored](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/feature_visualizations/02_censored_vs_observed_clearing_prices.png)
![lift](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/feature_visualizations/03_feature_cross_lift_heatmap.png)
![value](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/feature_visualizations/04_booking_value_distributions.png)
![cardinality](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/feature_visualizations/05_sparse_feature_cardinality_and_drift.png)

![curves](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/plots/01_training_validation_curves.png)
![calibration](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/plots/02_pctr_pcvr_calibration_and_roc.png)
![cross](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/plots/03_dcnv2_cross_layer_importance.png)
![shading](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/plots/04_bid_shading_surplus_curves.png)
![strategies](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/plots/05_auction_strategy_comparison.png)
![latency](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/plots/06_gpu_inference_latency_profile.png)

![swagger](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/screenshots/01_flask_swagger_api.png)
![tab1](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/screenshots/02_streamlit_tab1_live_bid_inspector.png)
![tab2](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/screenshots/03_streamlit_tab2_auction_strategy_arena.png)
![tab3](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/screenshots/04_streamlit_tab3_batch_latency_profiler.png)
![tab4](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/screenshots/05_streamlit_tab4_diagnostics_and_visuals.png)
![tab5](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/screenshots/06_streamlit_tab5_architecture_playground.png)
![tab6](Real-Time-Bidding-%28RTB%29_and_Programmatic-impression-valuation/output/screenshots/07_streamlit_tab6_end_to_end_flow.png)

#### Tests
`pytest -q tests` — 17 tests: model shapes and ESMM identities, shader optimality vs. brute force (σ ∈ {0.15, 0.4, 0.8}), guardrails/α, censored-NLL parameter recovery, API schema/validation/batch limits, and a single-request p99 < 10 ms assertion. `tests/capture_screenshots.py` additionally fails on any browser console/page error.


---

## 2. Mobile Gaming UA Bidding

*Folder: [`Mobile-Gaming-User-Acquisition_UA_bidding-system`](Mobile-Gaming-User-Acquisition_UA_bidding-system/)*

### GPU-Accelerated Mobile Gaming UA Bidding System (pIPM × pLTV + Censored Bid Shading)

End-to-end **real-time bidding and player-valuation platform for mobile-game user acquisition (UA)**. For every ad impression offered in a first-price auction it answers three questions in about one millisecond on the GPU:

1. **How likely is this impression to become an install?** → `pIPM` (installs per impression).
2. **How much will that player be worth?** → `pLTV` (predicted 7-day and 30-day lifetime value, including the rare "whales" who generate most revenue).
3. **What is the best price to bid?** → a *shaded* bid that maximises expected profit, paced so that the daily budget lasts all day.

Everything runs on synthetic but realistic data (150 k OpenRTB-style impressions with iOS SKAdNetwork vs Android GAID cohorts) and is fully reproducible with `python run_all.py`. All numbers in this file come from the latest verified run.

#### Contents

1. [System architecture](#1-system-architecture)
2. [End-to-end flow with worked examples](#2-end-to-end-flow-with-worked-examples)
3. [Stage-by-stage description](#3-stage-by-stage-description)
4. [Mathematical reference (formulas and parameters)](#4-mathematical-reference-formulas-and-parameters)
5. [Repository layout and quick start](#5-repository-layout-and-quick-start)
6. [Benchmarks](#6-benchmarks-measured-on-this-machine)
7. [REST API](#7-rest-api-swagger-ui-at-apidocs)
8. [Streamlit command center](#8-streamlit-ua-command-center)
9. [Diagnostic plots](#9-diagnostic-plots-300-dpi-outputplots)
10. [Design notes and honest caveats](#10-design-notes--honest-caveats)

> **Reading guide.** Section 1 is the big picture, Section 2 follows two concrete impressions through the system, Section 3 explains each stage in depth, and Section 4 defines every symbol in the formulas.
> A glossary of domain terms and abbreviations is also in the presentation deck (`presentation/UA_Bidding_System_End_to_End.pptx`).

---

#### 1. System architecture

![System architecture](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/diagrams/architecture.png)

The system is a classic **train offline, serve online** design with five layers:

| # | Layer | What lives here | Main files |
|---|---|---|---|
| 1 | **Data** | A simulator writes three joined tables: the impression and auction log, MMP postbacks (revenue at D7/D30) and D0/D1 in-game telemetry. Ground-truth columns (`gt_*`) are kept only for evaluation. | `src/data/synthetic_generator.py`, `src/data/features.py` |
| 2 | **Offline training** | One pipeline trains the teacher, the student, the survival shader and the calibrators, then evaluates everything and renders 12 plots. | `src/pipeline/train_pipeline.py`, `src/models/*` |
| 3 | **Artifacts** | Model weights, the feature encoder (vocabularies) and calibrator parameters. Training and serving share the *same* encoder file, so there is no train/serve skew. | `output/models/` |
| 4 | **Serving** | A Flask app behind `waitress` (HTTP keep-alive) validates requests with Pydantic v2 and calls `UAEngine`, which keeps the models resident on the GPU and replays CUDA graphs for the whole valuate-calibrate-shade computation. | `src/api/flask_app.py`, `src/pipeline/inference.py` |
| 5 | **Consumers** | An exchange or DSP calls `/v1/bid`; the Streamlit command center and the verification script (`verify_e2e.py`, with Playwright screenshots) call the same REST API. | `src/ui/streamlit_app.py`, `scripts/verify_e2e.py` |

`run_all.py` orchestrates the lot: generate data → train → start the API → verify (REST tests, latency, UI screenshots) → refresh this README.

##### Why two models see different information

The **teacher** may look at D0/D1 telemetry (tutorial completion, sessions, D1 retention, level reached, ad views, purchases in the first day). That signal is strong but only exists *after* an install, so the teacher can never run at bid time. Its job is to label installers whose D30 revenue has not been observed yet. The **student** only receives impression-time features (publisher, creative, device, format, OS, hour, floor price, …) and is the only model on the serving path. This is *teacher–student distillation*: the student learns fresh cohorts without waiting 30 days.

##### Training path

![Training flow](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/diagrams/training_flow.png)

1. The data are split **in time**: the earliest 90 % of days are *mature* (their D30 value is known); installs from the most recent 30 days are *immature*.
2. The teacher is fit on mature installers and predicts D7/D30 revenue for immature ones (**pseudo-labels**).
3. The student trains on true labels (mature) plus the teacher's labels (immature, weight 0.7).
4. The survival shader learns the market-clearing-price distribution from the auction log, treating lost auctions as *right-censored* observations.
5. Calibrators are fitted on the validation split, then everything is scored on the held-out test split and in a vectorised auction simulator.

##### Student network

![Student architecture](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/diagrams/student_architecture.png)

Nine categorical features are embedded (16 dims each; high-cardinality publisher and creative ids get *id dropout* so the model also works for unseen ids) and concatenated with four continuous features (`sin`/`cos` of the hour of day and two normalised log floor-price features). A **DCNv2** block (three explicit cross layers plus a 256-128 MLP) models feature interactions such as *flagship GPU × strategy genre × playable ad*. A two-level **PLE** (progressive layered extraction) block then routes the representation through shared experts and per-task experts, so the heavy-tailed LTV objective cannot hurt click prediction. Four heads read it out: pCTR, pCTI, a ZILLN LTV head (D7 and D30) and an ad-revenue head (pIAA).

##### Bid request path

![Bid request path](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/diagrams/bid_path.png)

The online path is a single CUDA-graph replay per batch bucket (1 / 8 / 32 / 128 / 512 rows), so the GPU does the forward passes of the student and the shader, the calibration, the expected-value conversion and the 128-point shading grid without returning to Python. `POST /v1/calibrate` feeds fresh MMP cohorts into *live multipliers* that rescale pIPM and pLTV without retraining.

---

#### 2. End-to-end flow with worked examples

![End-to-end flow with stage metrics](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/diagrams/e2e_flow.png)

The picture above is generated from the latest metrics and two live `/v1/trace` calls. **Example A** is a high-value request (Flagship GPU, 4X Strategy, Playable ad, iOS/SKAN, 20:00, tier-1 country, floor $6). **Example B** is a low-value one (Budget device, Hyper-Casual, Interstitial, Android, 04:00, tier-3 country, floor $3).

| Stage | Quantity | A: high value | B: low value |
|---|---|---|---|
| 2 Student | pCTR, pCTI → pIPM (raw) | 11.38 %, 64.02 % → 7.28 % | 6.01 %, 34.81 % → 2.09 % |
| 2 Student | P(pay) D30, E[spend given payer], pIAA | 52.65 %, $100.14, $0.26 | 2.84 %, $31.46, $0.22 |
| 2 Student | whale score P(IAP ≥ $100) | 12.80 % | 0.15 % |
| 3 Calibration | pIPM calibrated | 5.73 % | 2.90 % |
| 3 Calibration | pLTV D30 before → after power-law | $76.55 → $56.54 | $1.35 → $5.03 |
| 4 Shading | E[V] vs floor (eCPM) | $2,160.01 vs $6.00 | $97.17 vs $3.00 |
| 4 Shading | median market clearing price (eCPM) | $686.26 | $6.66 |
| 4 Shading | shaded bid b\*, P(win) at b\* | $938.84, 67.8 % | $14.86, 96.2 % |
| 4 Shading | P(win) if we bid the full E[V] | 95.5 % (zero surplus) | 100 % (zero surplus) |
| 5 Pacing | PID multiplier λ at that hour → final bid | 0.66 → $622.65 (P(win) 44.3 %) | 1.01 → $14.94 (P(win) 96.3 %) |
| 6 Serving | decision, inference time | BID, 1.34 ms | BID, 1.11 ms |

**How to read it.** A is rare and valuable: the model expects a 5.7 % install chance and a $56 player, so E[V] is $2,160 eCPM, but the market usually clears near $686, so shading brings the bid down to $939 (about 43 % of value) while keeping a 68 % chance to win. The pacer then scales the bid by λ = 0.66 because spend was running ahead of target at 20:00. B is worth little and clears cheaply; a $15 bid already wins 96 % of the time.

##### The same flow in the Streamlit app (Tab 0)

Tab 0 shows exactly these numbers with live API calls. Panels, top to bottom:

**Overall metrics and Stage 0 (data) — real held-out installers with auction log and MMP postback**

![Flow panel 1](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/screenshots/flow_1_overview_data.png)

**Stage 1 (teacher) and Stage 2 (student) — mature installers use true D30, recent ones use the teacher's pseudo-label; two live impressions through the student**

![Flow panel 2](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/screenshots/flow_2_teacher_student.png)

**Stage 3 (calibration) and Stage 4 (bid shading) — raw vs calibrated values and the optimal shaded bid**

![Flow panel 3](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/screenshots/flow_3_calibration_shading.png)

**Stage 5 (PID pacing and auction outcome) and Stage 6 (serving) — strategy comparison, budget sweep, final `/v1/bid` response**

![Flow panel 4](Mobile-Gaming-User-Acquisition_UA_bidding-system/docs/screenshots/flow_4_pacing_serving.png)

The full-page capture is `output/screenshots/tab0_end_to_end_flow.png`.

---

#### 3. Stage-by-stage description

Each stage lists its purpose, inputs and outputs, how it works, the config keys that control it (`config/config.yaml`) and the metrics from the latest run (full tables in [Section 6](#6-benchmarks-measured-on-this-machine)).

##### Stage 0 · Data generation (`src/data/synthetic_generator.py`)

**Purpose.** Produce a controllable market in which the truth is known, so every model can be compared with an oracle.

**What is generated.**
* **Impressions (150 000)** with nine categorical features (publisher bundle, creative, device tier, genre, ad format, OS, SKAN privacy flag, connection type, country tier), hour of day and a publisher floor price. Click and install flags follow a click → install chain, so `pIPM = pCTR × pCTI`.
* **Latent player value.** A hidden whale propensity grows with device tier, genre (strategy, RPG), ad format (playable) and time of day. About 94 % of installers pay nothing, about 5 % are *minnows* (small purchases) and about 1 % are *whales* (purchases of $100 or more) who produce roughly 86 % of D30 revenue. Revenue has an in-app-purchase part (IAP) and an in-app-advertising part (IAA).
* **First-price auction log.** Our logged bid, a win flag, and the market clearing price drawn from a log-normal distribution whose centre depends on the true impression value. The price is **observed only when we win**; on a loss it is *censored* (we only know it exceeded our bid).
* **MMP postbacks.** Attribution (SKAN4 or GAID) and D7/D30 revenue. Cohorts are *mature* if their event day is before day 60 of a 90-day horizon; later cohorts have no D30 label yet.
* **D0/D1 telemetry.** Tutorial completion and duration, D0 sessions, D0 ad views, D0 purchases, D1 retention and level reached. It is correlated with eventual spend, available only for installers and used **only** by the teacher.

**Key config.** `data.n_impressions` (150 000), `horizon_days` (90), `mature_cutoff_day` (60), `whale_rate` (0.012), `n_fresh_creatives` (60 creatives launched only in the recent window to create drift), `val_frac`/`test_frac` (0.10/0.20).

**Output.** `output/data/*.parquet` plus `data_summary.json` (IPM 49.4 per 1 000 impressions, payer share 6.3 %, whale share 1.16 %).

##### Stage 1 · Teacher distillation (`src/models/teacher_distill.py`)

**Purpose.** Solve the *delayed-label problem*: the recent cohorts that matter most have no D30 revenue yet.

**How it works.**
1. A GPU **XGBoost** (`device="cuda"`, `tree_method="hist"`) ensemble is fit on mature installers only, using impression features **and** D0/D1 telemetry.
2. For each horizon (D7, D30) there is a *direct total-LTV regressor* (the one reported and used), plus a payer classifier and IAP / IAA regressors for the pseudo-label components.
3. Strong regularisation (depth 3, L2 λ = 5, subsampling 0.85) keeps it from over-fitting the ~20 whales in the training set; this lifted D30 R² from 0.31 to 0.87.
4. Predictions for immature installers become **pseudo-labels** for the student. A LightGBM model on the same inputs is the baseline.

**Key config.** `teacher.n_estimators` 300, `max_depth` 3, `learning_rate` 0.05, `reg_lambda` 5.0, `min_r2` 0.70 (acceptance bar), `pseudo_weight` 0.7 (loss weight of pseudo-labelled rows in the student).

**Metrics.** D30 R² **0.872** (target > 0.70), payer AUC 0.963, D7 R² 0.427, LightGBM D30 R² 0.745; 2 551 installers pseudo-labelled; pseudo-labels reproduce true D30 on held-out mature rows with R² 0.84. Early purchases (`d0_iap_count`) carry about 49 % of the importance.

##### Stage 2 · Student: DCNv2 + PLE multi-task network (`src/models/multitask_net.py`, `losses.py`)

**Purpose.** Predict, from impression-time features only, everything the bidder needs: pCTR, pCTI, pIPM, P(pay), the size of a payment, ad revenue and a whale score, for D7 and D30.

**Heads and losses.**
* **ESMM (entire-space multi-task).** `pCTR` is supervised on clicks, and the *product* `pCTR × pCTI` on installs, both over **all** impressions. Training pCTI only on clicked rows would be biased by who clicks; the product avoids that.
* **ZILLN (zero-inflated log-normal) head.** A payer-probability `p` and a log-normal payment size `(μ, σ)`. Non-payers contribute `−log(1−p)`, payers contribute `−[log p + log LogNormal(y; μ, σ)]`. Point estimate: `pLTV = p · exp(μ + σ²/2) + pIAA`.
* **IAA head.** Ad revenue is smoother, so it uses a plain regression loss.

**Training recipe.** AdamW (lr 1e-3, weight decay 1e-3), dropout 0.2, id dropout 0.05, batch 4 096, 10 epochs (~12 s on an RTX 3090), FP16 autocast, **EMA weight averaging** (decay 0.97) to reduce seed noise, loss weights ctr 1 / ipm 1 / zilln 0.35 / iaa 1. Mature rows use true labels; immature rows use teacher pseudo-labels weighted 0.7. A no-distillation ablation is retrained with 3 seeds.

**Key config.** `student.emb_dim` 16, `cross_layers` 3, `deep_dims` [256, 128], `expert_dim` 128, `n_shared_experts` 2, `n_task_experts` 2, `epochs` 10, `ema_decay` 0.97, `ablation_seeds` 3.

**Metrics.** pCTR AUC 0.625, pIPM AUC **0.659** (oracle 0.753, LightGBM 0.673), pLTV D30 Gini **0.547** (95 % CI 0.38–0.79), top-decile lift 3.9×, whale AUC 0.74. On fresh cohorts, Gini is 0.61 with distillation vs 0.01 without (3-seed mean).

##### Stage 3 · Post-hoc calibration (`src/models/calibration.py`)

**Purpose.** Turn ranking scores into *dollars and probabilities you can bid with*. A bid is money, so over- or under-prediction directly costs profit.

| Quantity | Method | Why |
|---|---|---|
| pIPM | **Isotonic regression** (monotone step function) | pIPM is already well calibrated; isotonic trims the residual (ECE 0.0049 → 0.0043). |
| P(pay) | **Platt scaling** (logistic fit on the logit) | smooth, avoids isotonic ties on a rare event. |
| pLTV D30 | **Power law** `y = a·x^b` fitted by Poisson deviance | the raw ZILLN mean under-predicts total revenue by more than half (Σpred/Σtrue 0.46) because the tail is heavy; the power law restores the level (1.08) while keeping the ranking (Gini 0.54 → 0.55). Isotonic was rejected because its steps create ties in the scatter. |
| Live | `LiveMultipliers` (pIPM and LTV scalars) | `/v1/calibrate` folds fresh MMP cohorts into multipliers at serve time, cheaply following drift without retraining. |

##### Stage 4 · Censored first-price bid shading (`src/models/bid_shader.py`)

**Purpose.** In a first-price auction the winner pays their *own* bid, so bidding the full value `E[V]` leaves zero profit. Shading finds the bid that maximises expected surplus.

**How it works.**
1. A small network predicts the clearing price distribution `c | x ~ LogNormal(μ(x), σ(x))` (embeddings 8-d, MLP 128-128).
2. It is trained by **censored maximum likelihood**: for a *won* auction the loss is the log-density at the observed price; for a *lost* auction (we only know `c > bid`) it is the log *survival* probability.
3. At bid time, `E[V] = pIPM × pLTV30 × 1000 / target ROAS` (an eCPM, i.e. value per 1 000 impressions, discounted by the required return).
4. The optimal bid `b* = argmax (E[V] − b) · F(b|x)` is found by evaluating a **(N × 128) grid** of candidate bids in `[floor, E[V]]` at once on the GPU. Impressions with `E[V] ≤ floor` get `NO_BID`.

**Key config.** `shader.epochs` 15, `lr` 3e-3, `hidden` 128, `emb_dim` 8, `grid_points` 128, `auction.target_roas` 1.5.

**Metrics.** Win-probability AUC **0.900**, ECE 0.043; predicted vs actual win rate 49.6 % vs 51.4 %; test censored NLL 2.21.

##### Stage 5 · PID pacing and auction simulation (`src/models/bid_shader.py`, `src/evaluation/auction_sim.py`)

**Purpose.** Spend the daily budget evenly instead of burning it in the first hours on low-value traffic.

**How it works.** The day is cut into 96 chunks. After each chunk a PID controller compares *cumulative spend* with a linear target and updates a bid multiplier λ (range 0.3–1.6): under-spending raises λ, over-spending lowers it. The integral term is clamped (**anti-windup**) so a long shortfall cannot make it explode. The final bid is `min(λ · b*, E[V])`, never above value.

**Auction simulator.** A vectorised GPU first-price auction on 30 261 held-out impressions compares four strategies at the *same* budget, using **realised** D30 revenue: static CPI bidding, unshaded `bid = E[V]`, shaded without pacing, and shaded with PID.

**Key config.** `pid.kp` 0.9, `ki` 0.25, `kd` 0.05, `lam_min` 0.3, `lam_max` 1.6, `integral_clamp` 2.0, `auction.budget_fraction` 0.15 (daily budget as a fraction of the unshaded spend), `n_chunks` 96.

**Metrics.** Net profit: static CPI −$599, unshaded E[V] −$592, shaded $1 421, **shaded + PID $4 360** (ROAS 4.71, 38 % of whales captured). Pacing only helps when the budget binds; at 20 % of unshaded spend and above, shading alone matches or beats it (budget sweep in Section 6).

##### Stage 6 · Serving (`src/api/flask_app.py`, `src/pipeline/inference.py`)

**Purpose.** Return a bid inside a millisecond-scale SLA (15 ms).

**How it works.** Requests are validated by Pydantic v2 and encoded with the training-time `FeatureEncoder`. `UAEngine` runs student + shader + calibration + shading under FP16 autocast and **CUDA-graph replay** per batch bucket, avoiding the kernel-launch overhead that made a naive eager forward take 7–13 ms. The server is `waitress` (HTTP keep-alive) rather than Werkzeug, whose connection-per-request behaviour exhausted Windows ephemeral ports under load tests. Swagger docs are served at `/apidocs/`.

**Metrics.** Inference p50/p95/p99 = 1.09 / 1.52 / 1.84 ms, HTTP round trip p99 5.04 ms, 469 requests/s with 8 clients, 22 of 22 end-to-end checks pass.

---

#### 4. Mathematical reference (formulas and parameters)

Formulas are written in LaTeX (rendered by GitHub). Every symbol is defined in the table that follows its formula.

##### 4.1 Value of an impression

$$
\mathrm{pIPM}(x)=\mathrm{pCTR}(x)\cdot\mathrm{pCTI}(x),\qquad
\mathrm{pLTV}(x)=p_{\text{pay}}(x)\cdot e^{\,\mu(x)+\sigma(x)^2/2}+\mathrm{pIAA}(x)
$$

| Symbol | Meaning |
|---|---|
| $x$ | impression-time feature vector (categoricals + continuous, known before the bid) |
| pCTR | probability the impression is clicked |
| pCTI | probability a click becomes an install (click-to-install) |
| pIPM | probability the impression becomes an install (installs per impression) |
| $p_{\text{pay}}$ | probability the installer makes any in-app purchase within the horizon |
| $\mu,\ \sigma$ | log-mean and log-standard-deviation of the purchase amount given that the player pays |
| $e^{\mu+\sigma^2/2}$ | mean of a log-normal distribution, i.e. the expected spend of a paying player |
| pIAA | predicted in-app *advertising* revenue per installer |

##### 4.2 ESMM loss (click and install, entire impression space)

$$
\mathcal{L}_{\text{ESMM}}=w_{\text{ctr}}\,\mathrm{BCE}\big(\mathrm{pCTR},\,y_{\text{click}}\big)+w_{\text{ipm}}\,\mathrm{BCE}\big(\mathrm{pCTR}\cdot\mathrm{pCTI},\,y_{\text{install}}\big)
$$

| Symbol | Meaning |
|---|---|
| $\mathrm{BCE}(p,y)$ | binary cross-entropy $-[y\log p+(1-y)\log(1-p)]$ |
| $y_{\text{click}},\ y_{\text{install}}$ | observed 0/1 outcomes for **every** impression |
| $w_{\text{ctr}},\ w_{\text{ipm}}$ | loss weights (both 1 in `config.yaml`) |

Training pCTI only on clicked rows would learn $P(\text{install}\mid\text{click, clicked})$ on a biased subset; supervising the *product* on all impressions removes that sample-selection bias.

##### 4.3 ZILLN loss (zero-inflated log-normal)

$$
\mathcal{L}_{\text{ZILLN}}(y)=
\begin{cases}
-\log(1-p) & y=0\\[4pt]
-\Big[\log p-\log y-\log\sigma-\tfrac12\log 2\pi-\dfrac{(\log y-\mu)^2}{2\sigma^2}\Big] & y>0
\end{cases}
\qquad \sigma=\operatorname{softplus}(z_\sigma)+\varepsilon
$$

| Symbol | Meaning |
|---|---|
| $y$ | in-app purchase revenue (D7 or D30); exactly 0 for about 94 % of installers |
| $p$ | $\sigma(z_{\text{pay}})$, the probability that $y>0$ |
| $\mu,\ \sigma$ | log-normal parameters of $y$ given $y>0$ |
| $z_\sigma$ | raw network output; softplus keeps $\sigma>0$ |
| $\varepsilon$ | small floor (0.05) preventing a collapsing variance |

The exponent $\mu+\sigma^2/2$ is clamped at 10 to avoid overflow, and rows are weighted (1 for true labels, 0.7 for teacher pseudo-labels). The total student loss is $\mathcal{L}_{\text{ESMM}}+0.35\,\mathcal{L}_{\text{ZILLN}}+\mathcal{L}_{\text{IAA}}$.

##### 4.4 Calibration

$$
\text{Platt:}\ \ \hat p=\sigma\big(a\cdot\operatorname{logit}(p)+b\big)\qquad
\text{Power law:}\ \ \hat y=a\,x^{b},\ \ (a,b)=\arg\min_{a,b}\ \tfrac1n\sum_i\big(\hat y_i-y_i\log\hat y_i\big)
$$

| Symbol | Meaning |
|---|---|
| $p,\ \hat p$ | raw and calibrated probability |
| $a,\ b$ | fitted calibration parameters (Platt: slope and intercept on the logit; power law: scale and exponent, $b\in[0.3,1.5]$) |
| $x,\ \hat y$ | raw and calibrated LTV in dollars |
| $\hat y-y\log\hat y$ | the *Poisson deviance*, which tolerates zeros and a heavy tail; $b<1$ shrinks over-confident large predictions |

Isotonic regression (used for pIPM) fits the best monotone non-decreasing step function from raw scores to observed rates.

##### 4.5 Expected value of an impression (eCPM)

$$
E[V](Mobile-Gaming-User-Acquisition_UA_bidding-system/x)=\frac{\mathrm{pIPM}(x)\cdot\mathrm{pLTV}_{30}(x)\cdot 1000}{\mathrm{ROAS}_{\text{target}}}
$$

| Symbol | Meaning |
|---|---|
| $E[V]$ | the most we are willing to pay, expressed per 1 000 impressions (eCPM) |
| $\mathrm{pLTV}_{30}$ | calibrated 30-day player value in dollars |
| $\times 1000$ | converts a per-impression value to a per-mille value, the unit exchanges use |
| $\mathrm{ROAS}_{\text{target}}$ | required return on ad spend (1.5 means we want $1.50 back per $1 spent); dividing by it leaves a margin |

##### 4.6 Censored survival model of the clearing price

$$
F(b\mid x)=P(c\le b\mid x)=\Phi\!\Big(\frac{\ln b-\mu_c(x)}{\sigma_c(x)}\Big)
$$

$$
\mathcal{L}_{\text{cens}}=
\begin{cases}
-\Big[-\tfrac12 z^2-\ln\sigma_c-\tfrac12\ln 2\pi-\ln c\Big],\ \ z=\dfrac{\ln c-\mu_c}{\sigma_c} & \text{won: price } c \text{ observed}\\[10pt]
-\ln\big(1-F(b_{\text{lost}}\mid x)\big) & \text{lost: only } c>b_{\text{lost}} \text{ is known}
\end{cases}
$$

| Symbol | Meaning |
|---|---|
| $c$ | market clearing price (the winning bid) in eCPM |
| $\mu_c(x),\ \sigma_c(x)$ | network outputs: log-median and log-spread of the clearing price for impression $x$ |
| $\Phi$ | standard normal cumulative distribution function |
| $F(b\mid x)$ | probability that a bid of $b$ wins (the *win probability* curve) |
| $b_{\text{lost}}$ | our losing bid, a lower bound on the unseen price (**right-censoring**) |

Ignoring the censoring would train only on auctions we won, i.e. on prices that were low enough to win, and systematically under-estimate the market.

##### 4.7 Optimal shaded bid

$$
b^\*(x)=\operatorname*{arg\,max}_{b\in[\text{floor},\,E[V]]}\ \underbrace{\big(E[V]-b\big)}_{\text{margin if we win}}\ \cdot\ \underbrace{F(b\mid x)}_{\text{probability of winning}}
$$

| Symbol | Meaning |
|---|---|
| $b^\*$ | the shaded bid: the best trade-off between a thin margin and a high win chance |
| floor | publisher's minimum acceptable bid; if $E[V]\le$ floor the decision is `NO_BID` |
| $E[V]-b$ | profit per thousand impressions if the auction is won (first price: we pay $b$) |

At $b=E[V]$ the margin is zero; at a very low $b$ the win probability is near zero; the product peaks in between. The maximisation is exact on a 128-point grid evaluated for all impressions in parallel.

##### 4.8 PID pacing

$$
e_t=5\cdot\frac{S^{\text{target}}_t-S_t}{B},\qquad
\lambda_t=\operatorname{clip}\Big(1+k_p\,e_t+k_i\sum_{s\le t}e_s+k_d\,(e_t-e_{t-1}),\ \lambda_{\min},\ \lambda_{\max}\Big),\qquad
b_t^{\text{final}}=\min\big(\lambda_t\,b^\*,\ E[V]\big)
$$

| Symbol | Meaning |
|---|---|
| $S_t,\ S^{\text{target}}_t$ | cumulative spend so far and the linear-in-traffic target spend at chunk $t$ |
| $B$ | daily budget in dollars; the factor 5 scales the error to a convenient range |
| $e_t$ | normalised spend error; positive when under-spending |
| $k_p,\ k_i,\ k_d$ | proportional (0.9), integral (0.25) and derivative (0.05) gains |
| $\sum e_s$ | running integral, clamped to $\pm2$ (**anti-windup**) |
| $\lambda_{\min},\ \lambda_{\max}$ | allowed multiplier range, 0.3 to 1.6 |

##### 4.9 Evaluation metrics

| Metric | Definition | Reading |
|---|---|---|
| **AUC** | probability a random positive is scored above a random negative | 0.5 = chance, 1 = perfect |
| **LogLoss / NE** | cross-entropy; *normalised entropy* divides by the entropy of the base rate | NE < 1 beats a constant-rate predictor |
| **ECE** | $\sum_k \frac{n_k}{n}\,\lvert \bar p_k-\bar y_k\rvert$ over probability bins | average calibration gap; lower is better |
| **Gini** (value ranking) | area between the cumulative-revenue curve (installers ranked by predicted LTV) and the diagonal, divided by the same area for a perfect ranking | 0 = random, 1 = perfect; robust to a heavy tail |
| **Decile lift** | mean actual LTV in a predicted-score decile ÷ overall mean | 3.9× means the top decile is 3.9 times average |
| **WAPE** | $\sum\lvert\hat y_i-y_i\rvert/\sum y_i$ | total absolute error relative to total revenue |
| **Σpred / Σtrue** | total predicted ÷ total actual revenue | 1.0 = unbiased in aggregate |
| **ROAS** | revenue ÷ spend | > 1 earns money |
| **Whale capture** | share of whale-generating impressions we win | higher = better targeting of high-value players |

---

#### 5. Repository layout and quick start

```text
config/config.yaml            hyper-parameters, auction settings, target ROAS, PID gains, ports
src/utils/                    logger.py (rotating JSON+console logs), device.py (CUDA, AMP, GPU telemetry, latency)
src/data/                     synthetic_generator.py, features.py (shared encoder)
src/models/                   teacher_distill.py, losses.py (ZILLN, ESMM), multitask_net.py (DCNv2+PLE),
                              calibration.py, bid_shader.py (survival net, grid shading, PID pacer)
src/evaluation/               metrics.py, visualizer.py (300-DPI plots), auction_sim.py (vectorised GPU auctions)
src/pipeline/                 train_pipeline.py (end-to-end), inference.py (serving engine + CUDA graphs)
src/api/flask_app.py          REST API + Swagger UI (/apidocs/)
src/ui/streamlit_app.py       6-tab command center (end-to-end flow + 5 operational tabs)
scripts/verify_e2e.py         REST tests, latency SLA, load test, Playwright screenshots
scripts/render_diagrams.py    renders docs/diagrams/*.png (Graphviz) and the flow screenshot panels
tests/                        pytest unit tests (losses, shader, pacer, calibration, API contract)
presentation/                 PowerPoint + PDF deck (end-to-end flow, models, metrics, story, glossary)
docs/{diagrams,screenshots}/  README images
run_all.py                    master orchestrator
output/{data,models,metrics,plots,logs,screenshots}/
```

```bash
pip install -r requirements.txt
python -m playwright install chromium
python run_all.py                  # data -> train -> evaluate -> plots -> API -> verify -> README
python -m pytest tests -q          # unit tests
python -m src.api.flask_app        # API only   (http://127.0.0.1:5081/apidocs/)
python -m streamlit run src/ui/streamlit_app.py --server.port 8509
python scripts/render_diagrams.py  # refresh docs/diagrams (needs Graphviz `dot` on PATH)
```

CUDA is used whenever available (PyTorch AMP; `torch.compile` with automatic eager fallback, which on Windows without Triton logs a warning and runs eager; XGBoost `device="cuda"`); everything falls back to CPU otherwise.

---

#### 6. Benchmarks (measured on this machine)


<!-- BENCH:START -->
_Auto-generated by `run_all.py` on 2026-12-17 15:43 · GPU: NVIDIA GeForce RTX 3090 · torch 2.15.0+cu132 · student `11.9s` train, AMP=True, torch.compile=False._

###### Data

| impressions | installers | IPM (installs/1k imps) | payer share | whale share | whale share of D30 revenue | mean D30 LTV | max D30 LTV |
|---|---|---|---|---|---|---|---|
| 150,000 | 7,415 | 49.4 | 6.3% | 1.16% | 86% | $6.89 | $2,092 |

###### Stage 1 · D0/D1 telemetry teacher (GPU XGBoost, `device=cuda`)

| target | R² (raw $) | R² (log1p) | MAE ($) | payer AUC |
|---|---|---|---|---|
| D30 LTV | **0.872** (> 0.70 ✔) | 0.349 | 3.33 | 0.963 |
| D7 LTV | 0.427 | 0.107 | 2.79 | 0.958 |

LightGBM baseline on the same inputs: D30 R² = 0.745. Pseudo-labelled immature installers: 2,551.

###### Stage 2 · Student (impression-time features only: DCNv2 + PLE + ESMM + ZILLN)

| head | AUC | PR-AUC | LogLoss | Normalized Entropy | ECE |
|---|---|---|---|---|---|
| pCTR | 0.625 | 0.163 | 0.3201 | 0.972 | – |
| pIPM = pCTR×pCTI (raw) | 0.659 | 0.099 | 0.1934 | 0.961 | 0.0049 |
| pIPM (isotonic) | 0.659 | 0.093 | 0.1938 | 0.963 | 0.0043 |

Oracle pIPM AUC (generator ground-truth probabilities): 0.753. LightGBM pIPM baseline AUC: 0.673.

| pLTV D30 evaluated on | installers | Gini [95% CI] | top-decile lift | top-30% revenue capture | WAPE | Σpred/Σtrue | ZILLN NLL | payer AUC | whale AUC |
|---|---|---|---|---|---|---|---|---|---|
| all test installers | 1,542 | 0.547 [0.38, 0.79] | 3.9× | 60% | 1.84 | 1.08 | 0.522 | 0.794 | 0.742 |
| mature cohorts (true D30) | 1,023 | 0.495 [0.29, 0.81] | 3.7× | 52% | 2.04 | 1.33 | 0.493 | 0.796 | 0.765 |
| recent cohorts D1–D29 (pseudo-labelled in training) | 519 | 0.612 [0.38, 0.83] | 4.2× | 61% | 1.59 | 0.78 | 0.578 | 0.789 | 0.709 |

LightGBM LTV baseline Gini (impression features only): 0.566. Teacher (with D0/D1 telemetry, not available at bid time) vs student on mature test cohorts: R² 0.87 vs -0.01, Gini 0.97 vs 0.49. A raw-dollar R² is dominated by ~1% whales and is not the metric the bidder is optimised for; ranking (Gini/decile lift) and calibration are.

**Distillation ablation** (fresh D1–D29 cohorts, 3 seeds, mean ± std): Gini 0.61 ± 0.05 with teacher pseudo-labels vs 0.01 ± 0.34 trained on mature cohorts only; whale AUC 0.68 vs 0.35.

###### Stage 3 · Censored first-price shader

| censored NLL (test) | win-prob AUC | win-prob LogLoss | win-prob ECE | predicted / actual win rate |
|---|---|---|---|---|
| 2.206 | 0.900 | 0.409 | 0.043 | 49.6% / 51.4% |

###### Auction benchmark (30,261 held-out impressions, target ROAS 1.5, daily budget $1,185, realised D30 revenue)

| strategy | net profit | spend | D30 revenue | **actual D30 ROAS** | win rate | **whale capture** | installs | CPI |
|---|---|---|---|---|---|---|---|---|
| Static CPI bidding | $-599 | $1,185 | $585 | 0.49 | 24% | 6% | 326 | $3.63 |
| Unshaded pIPM×pLTV (bid = E[V]) | $-592 | $1,185 | $593 | 0.50 | 21% | 6% | 285 | $4.16 |
| Censored shading (no pacing) | $1,421 | $1,185 | $2,606 | 2.20 | 64% | 25% | 929 | $1.28 |
| **Censored shading + PID pacing** | $4,360 | $1,177 | $5,537 | 4.71 | 75% | 38% | 1053 | $1.12 |

###### Budget sweep (mean net profit over 5 resamples of 20k impressions; pacing matters when the budget binds)

| daily budget (× unshaded spend) | Static CPI | Unshaded E[V] | Shaded (no pacing) | **Shaded + PID** |
|---|---|---|---|---|
| 0.10 | $-122 | $-285 | $293 ± 174 | **$1,706** ± 996 |
| 0.15 | $-354 | $-360 | $1,062 ± 118 | **$3,051** ± 801 |
| 0.20 | $-313 | $-526 | $4,031 ± 743 | **$3,210** ± 983 |
| 0.30 | $-704 | $-656 | $3,979 ± 741 | **$3,501** ± 842 |
| 0.50 | $-745 | $-1,235 | $3,979 ± 741 | **$3,916** ± 840 |

###### Serving latency (Flask + waitress, FP16 autocast, CUDA-graph replay, RTX GPU)

| metric | p50 | p95 | p99 | SLA |
|---|---|---|---|---|
| model inference (valuation + calibration + shading) | 1.09 ms | 1.52 ms | 1.84 ms | < 15 ms ✔ |
| HTTP round-trip incl. JSON | 3.59 ms | 4.45 ms | 5.04 ms | < 15 ms ✔ |

Concurrent load (8 clients, no think time): 469 req/s; inference p99 18.3 ms includes queueing on the single GPU stream.

###### Verification

`scripts/verify_e2e.py`: **22/22 checks passed** (all green).

<!-- BENCH:END -->

---

---

#### 7. REST API (Swagger UI at `/apidocs/`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | CUDA status, device, VRAM, model versions, calibration state |
| POST | `/v1/bid` | single / batch (≤512) OpenRTB-style valuation → pCTR, pCTI, pIPM, pPay, pLTV D7/D30, E[V] eCPM, shaded bid, P(win), expected surplus, `BID`/`NO_BID`, `inference_latency_ms` (`include_surplus_curve` returns the optimisation curve) |
| POST | `/v1/simulate_auction` | vectorised GPU benchmark: Static CPI vs Unshaded pIPM×pLTV vs Shaded (+PID) → net profit, actual D30 ROAS, whale capture, win rate, trajectories |
| POST | `/v1/calibrate` | fold hourly MMP cohorts (or simulated drift) into live pIPM / LTV multipliers (`reset` supported) |
| POST | `/v1/trace` | stage-by-stage trace of one impression (student heads → calibration → E[V] → shading → pacing) |
| GET | `/v1/latency`, `/v1/metrics`, `/v1/options` | rolling latency stats, offline metrics, enum values |

```bash
curl -s -X POST http://127.0.0.1:5081/v1/bid -H "Content-Type: application/json" -d '{
  "impression": {"publisher_genre": "4X Strategy", "ad_format": "Playable", "device_tier": "Flagship GPU",
                 "os": "iOS", "skan_privacy_flag": 1, "connection_type": "Wi-Fi", "hour_of_day": 21,
                 "country_tier": 1, "floor_price_ecpm": 6.0},
  "target_roas": 1.5, "pacing_lambda": 1.0 }'
```

![Swagger UI](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/screenshots/flask_swagger_ui.png)

---

#### 8. Streamlit UA command center

| Tab | Content |
|---|---|
| 0. End-to-End Flow | the whole pipeline as one page: overall metrics, then Stage 0–6 (data → teacher → student → calibration → shading → pacing/auction → serving), each with its own metrics and **two worked examples** (8 real held-out installers for the teacher stage; two live impressions – high-value *Flagship·4X·Playable·iOS* vs low-value *Budget·Hyper-Casual·Interstitial·Android* – traced through every stage via `POST /v1/trace`) |
| 1. RTB Bid Inspector | controls for genre / GPU tier / format / OS+SKAN / floor / ROAS; pIPM, pLTV D30, E[V], shaded bid, whale-score gauges; live surplus curve with b* |
| 2. Whale & Cohort Explorer | heavy-tail LTV histogram, decile lift, configurable segment heatmaps (Flagship × 4X × Playable vs Budget × Hyper-Casual) |
| 3. Auction Strategy Simulator | live A/B/C auction run on the API: cumulative profit, ROAS, budget pacing and λ trajectories |
| 4. Distillation & Diagnostics | teacher importance, student vs teacher scatter, reliability curves, distillation ablation, GPU training log |
| 5. API & Latency Monitor | health, JSON payload tester for `/v1/bid`, load test with p50/p95/p99 histograms, live calibration controls |

##### End-to-end flow (Tab 0)

See [Section 2](#2-end-to-end-flow-with-worked-examples) for the stage-by-stage panels. 
Each stage shows its metrics and concrete examples: the Stage 1 table lists mature installers (true D30 label) next to recent ones (teacher pseudo-label used for training); Stages 2–6 show the same two impressions moving from raw heads (pCTR, pCTI, P(pay), E[spend|payer]) through calibration, E[V], the censored-shading optimum b*, the PID multiplier λ_t at their hour, and the final `/v1/bid` response with latency.

![End-to-end flow](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/screenshots/tab0_end_to_end_flow.png)

**Tab 1 – RTB Bid Inspector**

![Tab 1](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/screenshots/tab1_bid_inspector.png)

**Tab 2 – Whale & Cohort Explorer**

![Tab 2](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/screenshots/tab2_cohort_explorer.png)

**Tab 3 – Auction Strategy Simulator**

![Tab 3](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/screenshots/tab3_auction_simulator.png)

**Tab 4 – Distillation & Diagnostics**

![Tab 4](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/screenshots/tab4_distillation_diagnostics.png)

**Tab 5 – API & Latency Monitor**

![Tab 5](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/screenshots/tab5_api_latency_monitor.png)

---

#### 9. Diagnostic plots (300 DPI, `output/plots/`)

| | |
|---|---|
| ![LTV heavy tail](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/ltv_heavy_tail_distribution.png) | ![Decile lift](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/pltv_decile_lift.png) |
| ![Calibration](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/calibration_reliability_curves.png) | ![Surplus curves](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/bid_shading_surplus_curves.png) |
| ![Pacing](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/pid_budget_pacing_trajectory.png) | ![Strategies](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/auction_strategy_comparison.png) |
| ![Teacher importance](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/teacher_feature_importance.png) | ![Student vs teacher](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/student_teacher_alignment.png) |
| ![Training](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/training_convergence.png) | ![Heatmap](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/segment_ltv_heatmap.png) |
| ![Engine latency](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/engine_latency_percentiles.png) | ![API latency](Mobile-Gaming-User-Acquisition_UA_bidding-system/output/plots/api_latency_histogram.png) |

Metrics: `output/metrics/{evaluation.json, evaluation_summary.csv, teacher_metrics.json, auction_benchmark.json, api_latency.json, verification_report.json, training_history.json}`.
Models: `output/models/` (`student_dcnv2_ple.pt`, `bid_shader.pt`, `teacher_xgb_*.json`, `encoder.json`, `calibrators.json`). Logs: `output/logs/`.

---

#### 10. Design notes & honest caveats

* **Synthetic data.** Numbers show the *mechanics* (distillation, calibration, shading, pacing) on a controlled generator, not real-market performance. The generator hides unobservable per-impression noise, so even oracle probabilities only reach AUC ≈ 0.75.
* **Heavy tails make single-split Gini noisy.** ~1% whales ⇒ only ~10 whales in the held-out recent cohorts. Gini is reported with a bootstrap 95% interval and the distillation ablation is averaged over several seeds; raw-dollar R² is reported but is not the optimisation target.
* **Why unshaded bidding loses.** In a first-price auction paying `bid = E[V]` pays far above the clearing price on high-value impressions and suffers the winner's curse on model error; shading (and shrinking pLTV tails with the power-law calibrator) is what restores a positive margin. Static CPI bidding ignores LTV heterogeneity altogether.
* **PID pacing matters when the budget binds.** With a tight daily budget, static and unshaded bidders burn it in the first hours on low-value traffic and unpaced shading runs dry before the evening whale hours; PID keeps spend on the target curve and wins clearly. With a generous budget unpaced shading never exhausts it, and PID's forced spending then *lowers* margin – the budget-sweep table shows both regimes. Net profit on ~1% whales is lumpy; sweep rows average 5 resamples.
* **Serving latency.** The model is ~500 k parameters, so a naive eager forward is launch-bound (~7–13 ms on Windows/WDDM). The valuate → calibrate → shade path is captured in CUDA graphs per batch bucket (1/8/32/128/512), giving ~1 ms. The dev server of Flask is replaced by `waitress` (keep-alive); the Werkzeug dev server opens a new TCP connection per request and exhausts Windows ephemeral ports under load tests.
* **Determinism.** Seeds are fixed, but GPU embedding back-prop uses atomics, so repeated runs differ slightly (EMA weight averaging keeps this small).


---

## 3. E-Commerce Dynamic Product Ads (DPA) Profit Optimizer

*Folder: [`E-Commerce-Dynamic-Product-Ads_DPA`](E-Commerce-Dynamic-Product-Ads_DPA/)*

### DPA Profit Optimizer

GPU-accelerated **E-Commerce Dynamic Product Ads (DPA)** bidding on **expected net contribution margin** instead of revenue (ROAS).
It stops ad buyers from overpaying for high-price / low-margin / high-return SKUs ("Revenue Traps") and shifts spend to
high-margin "Profit Gems", while still valuing loss-leaders that drive halo basket profit.

$$\text{Expected Profit}_{u,i,c} = P(\text{click}\mid u,i,c)\;\times\;P(\text{purchase}\mid u,i,c,\text{click})\;\times\;\text{Expected Basket Net Margin}_i$$

#### Architecture

The system has two halves that share one set of artifacts: an **offline pipeline** that generates data, trains and evaluates every model, and an
**online service** that loads those artifacts onto the GPU once and answers a bid request in single-digit milliseconds.

![System architecture](E-Commerce-Dynamic-Product-Ads_DPA/docs/diagrams/architecture.png)

| Layer | Component | Responsibility | Code |
|---|---|---|---|
| Offline | Synthetic generator | 5,000 SKUs (traps, gems, loss-leaders), 50,000 users in 4 personas, 250,000 impression events with a first-price bid log; latent true probabilities kept for unbiased replay | `src/data/synthetic_generator.py` |
| Offline | Feature engineering | Net SKU margin, halo profit, expected basket margin, behaviour aggregates, 44 model features, out-of-fold SKU history, scaler, feature store | `src/features/feature_engineering.py` |
| Offline | Two-Tower retriever | User and SKU towers trained with in-batch sampled softmax; embeddings kept on the GPU | `src/retrieval/two_tower_gpu.py` |
| Offline | ESMM-PLE ranker | One multi-task network: pCTR, pCVR, pReturn and basket-margin heads, bf16 AMP | `src/models/esmm_ple_ranker.py` |
| Offline | XGBoost GPU | Four boosters (`device="cuda"`) benchmarking the same tasks | `src/models/gbdt_ranker.py` |
| Offline | Bid shader | Censored log-normal win-rate model, fitted by LBFGS on the validation window | `src/models/bid_shader.py` |
| Offline | Evaluator | AUC, calibration, margin error, 20,000-auction counterfactual replay, budget simulation | `src/evaluation/evaluator.py` |
| Artifacts | `output/` | Weights, scaler, shader parameters, feature store, metrics JSON/CSV, plots, logs, screenshots | |
| Online | Flask API + `InferenceEngine` | Request validation, GPU-resident models, per-request latency and SLA tracking, traces | `src/api/flask_app.py` |
| Online | Streamlit dashboard | Six tabs calling the API (or the in-process engine) | `src/ui/streamlit_app.py` |

**Design choices that matter**

* **Bid on profit, not revenue.** Expected profit per impression is `pCTR x pCVR x expected basket net margin`; a bid can never exceed `MaxCPM = EP x 1000 / target POAS`.
* **Entire-space training (ESMM).** pCTCVR = pCTR x pCVR is trained on all impressions, so the purchase estimate is not biased toward users who happened to click.
* **Margin head is a residual.** It learns the correction to the static `expected_basket_margin` formula, so it can only improve on the formula, not drift from it.
* **Shading is bounded by POAS.** The shaded bid maximises `(profit value - bid) x P(win)` between the floor and `MaxCPM`; the POAS target is a hard ceiling.
* **Honest evaluation.** The replay scores every policy against the generator's ground-truth probabilities and market prices with common random numbers, not against the model's own predictions.
* **Latency.** Serving uses a pandas-free numpy feature builder (ranking latency about 8.7 ms to 3 ms); the benchmark runs in a fresh process with CUDA-synchronised timers.
* **Privacy.** `/api/v1/feed/enrich` returns only keyed-HMAC SKU ids, margin tiers and normalised multipliers; raw COGS never leaves the service (tested).

##### Request sequence

![Bid request sequence](E-Commerce-Dynamic-Product-Ads_DPA/docs/diagrams/bid_sequence.png)

##### Model internals

ESMM-PLE shares experts across tasks while keeping task-specific experts, mixed by per-task softmax gates:

![ESMM-PLE architecture](E-Commerce-Dynamic-Product-Ads_DPA/docs/diagrams/esmm_ple.png)

##### Counterfactual replay

![Replay design](E-Commerce-Dynamic-Product-Ads_DPA/docs/diagrams/replay.png)

Diagram sources are Mermaid files in `docs/diagrams/*.mmd`; the PNGs are rendered from them with `python scripts/render_diagrams.py --mermaid <path to mermaid.min.js>`
(this keeps the diagrams visible in any Markdown viewer, including those that do not render Mermaid).

#### End-to-end flow (Streamlit tab 0)

![End-to-end flow with stage metrics](E-Commerce-Dynamic-Product-Ads_DPA/docs/diagrams/e2e_flow.png)

The dashboard's first tab walks one impression through the whole system. Every stage shows its own metrics from the last pipeline run plus
live examples (stages 3-6 use two personas you pick; stages 1, 2, 7 use real catalog / event rows).

| Stage | What it shows | Metrics at that stage | Examples |
|---|---|---|---|
| 1. Data | Catalog economics, users, 250k auction events | users/SKUs, CTR 5.97%, CVR 17.9%, return 10.5%, trap vs gem net margin 4.1% / 53.7% | purchase on a Revenue Trap ($160 realised margin) vs on a Profit Gem ($345) |
| 2. Features | Net SKU margin and halo build-up, margin tier | 44 features, 175k/25k/50k split, 421 traps flagged, 26.8% of SKUs fail the margin floor, 605 loss-leaders rescued by halo | Trap (3.5%, bronze), Gem (53%, platinum), Loss-leader (-35% standalone, +$38.6 halo) |
| 3. Retrieval | Two-Tower Top-50 + stock / margin filters | recall@50 4.3% unfiltered, 3.7% filtered (random 1%), 3,477 / 5,000 SKUs pass filters | two personas: kept candidates and which SKUs the filters dropped |
| 4. Ranking | ESMM-PLE vs XGBoost; revenue ranking vs profit ranking | pCTCVR AUC 0.811 / 0.818, return AUC 0.743 / 0.741, margin MAE $30.2 / $36.2 | two personas: top-3 by pCTCVR x price vs by pCTCVR x margin, with overlap |
| 5. Bid shading | Max CPM, win-rate curve, shaded bid | win-rate sigma 0.78, 25k fit auctions, shading vs max-CPM bid: spend -20%, POAS 2.56 vs 2.34 | two personas: P(win) / surplus curves with shaded bid and max CPM marked |
| 6. Decision + replay | BID / NO_BID per policy, 20k-auction replay | net profit $1,358 -> $6,837, POAS 1.12 -> 2.56, write-offs -58%, CI of lift [$5,172, $5,762] | two personas: Standard vs Profit-Aware decisions, bids and latency |
| 7. Feed / CAPI | Margin tiers + value multipliers, COGS hidden | tier counts, "no raw COGS in response" check | Meta CAPI payload and Google Enhanced Conversions payload |
| Overall | Model quality, business impact, latency, per-stage runtime | p50/p95/p99 bid latency, SLA share, ~32 s total pipeline | - |

`/api/v1/bid` accepts `"trace": true` to return the per-stage details (`trace.retrieval`, `trace.ranking`, `trace.bidding`) that this tab renders.

##### Walkthrough with screenshots

Each stage of the flow as it appears in tab 0 (crops of `output/screenshots/tab0_end_to_end_flow.png`):

**Overall KPIs and the seven-stage strip**

![Overall metrics and flow strip](E-Commerce-Dynamic-Product-Ads_DPA/docs/screenshots/e2e_top.png)

**Stage 3 - retrieval and filters (two personas)**

![Stage 3](E-Commerce-Dynamic-Product-Ads_DPA/docs/screenshots/e2e_s3.png)

**Stage 4 - revenue ranking vs profit ranking, ESMM-PLE vs XGBoost**

![Stage 4](E-Commerce-Dynamic-Product-Ads_DPA/docs/screenshots/e2e_s4.png)

**Stage 5 - win-probability and surplus curves with the shaded bid**

![Stage 5](E-Commerce-Dynamic-Product-Ads_DPA/docs/screenshots/e2e_s5.png)

**Stage 6 - BID / NO_BID decisions for Standard vs Profit-Aware**

![Stage 6](E-Commerce-Dynamic-Product-Ads_DPA/docs/screenshots/e2e_s6.png)

**Live bid simulator - luxury buyer (cap binds) vs bargain hunter (bid cut 63%)**

| Luxury buyer | Bargain hunter |
|---|---|
| ![Luxury buyer](E-Commerce-Dynamic-Product-Ads_DPA/docs/screenshots/t1_lux.png) | ![Bargain hunter](E-Commerce-Dynamic-Product-Ads_DPA/docs/screenshots/t1_barg.png) |

##### Screenshots (`output/screenshots/`)

![End-to-end flow](E-Commerce-Dynamic-Product-Ads_DPA/output/screenshots/tab0_end_to_end_flow.png)

| | |
|---|---|
| ![Bid simulator](E-Commerce-Dynamic-Product-Ads_DPA/output/screenshots/tab1_bid_simulator.png) | ![Catalog](E-Commerce-Dynamic-Product-Ads_DPA/output/screenshots/tab2_catalog_economics.png) |
| ![Model performance](E-Commerce-Dynamic-Product-Ads_DPA/output/screenshots/tab3_model_performance.png) | ![Feed enrichment](E-Commerce-Dynamic-Product-Ads_DPA/output/screenshots/tab4_feed_enrichment.png) |
| ![Auction simulator](E-Commerce-Dynamic-Product-Ads_DPA/output/screenshots/tab5_auction_simulator.png) | ![Swagger](E-Commerce-Dynamic-Product-Ads_DPA/output/screenshots/flask_swagger_ui.png) |

#### Mathematics

| Quantity | Formula |
|---|---|
| Net SKU margin | $\text{Price} - \text{COGS} - \text{Shipping} - \text{Price}\times pReturn$ |
| Halo profit | $\min\big((m_{halo}-1)\times 20,\;60\big)$ |
| Expected basket margin | $\text{Net SKU margin} + \text{halo profit}$ |
| ESMM | $pCTCVR = pCTR \times pCVR$; loss $=\text{BCE}(pCTR, y_{click}) + \text{BCE}(pCTR\,pCVR, y_{buy})$ over the **entire impression space**, plus masked BCE for $pReturn$ and masked Huber for margin (purchased rows only) |
| Expected profit | $EP = pCTCVR \times \text{Predicted Net Basket Margin}$ |
| Max profitable CPM | $\text{MaxCPM} = EP\times 1000 / \text{Target POAS}$ |
| Win-rate curve | $\ln(\text{market}) = \beta^\top\phi + \sigma\varepsilon$, $W(b)=\Phi\big((\ln b-\mu)/\sigma\big)$; fitted by censored MLE (lost auctions: exact clearing price; won auctions: $\text{market}<\text{bid}$) |
| Shaded bid | $b^{*} = \arg\max_{\text{floor}\le b\le \text{MaxCPM}} (EP\times1000 - b)\,W(b)$ — the POAS target is the hard ceiling, surplus is measured against the impression's profit value |
| POAS / ROAS | $\text{contribution margin}/\text{ad spend}$ ; $\text{revenue}/\text{ad spend}$ |
| Standard DPA (Policy A) | rank by $pCTCVR\times \text{Price}$, bid $=\text{revenue CPM}/\text{ROAS target}$, no shading |

#### Setup

```bash
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # install a CUDA build of torch first for GPU (https://pytorch.org)
playwright install chromium                             # only for scripts/capture_screenshots.py
```

Verify the GPU stack:

```bash
python - <<'EOF'
import torch, xgboost
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available(): print(torch.cuda.get_device_name(0))
import xgboost as xgb, numpy as np
m = xgb.XGBClassifier(tree_method="hist", device="cuda", n_estimators=5).fit(np.random.rand(200, 4), np.random.randint(0, 2, 200))
print("xgboost", xgboost.__version__, "GPU OK")
EOF
```

Everything falls back to CPU when CUDA is unavailable. `faiss-gpu` is used when installed (Linux/conda); otherwise retrieval is exact
CUDA matrix multiplication in PyTorch. `cupy`/`cudf` are optional.

#### Run

```bash
python scripts/run_pipeline.py            # data -> features -> train -> eval -> artifacts in output/   (~30-40 s on an RTX 3090)
python scripts/run_pipeline.py --quick    # small smoke test
python -m src.api.flask_app               # API on :5055, Swagger UI at /apidocs
streamlit run src/ui/streamlit_app.py     # dashboard on :8501 (uses the API when running, else in-process GPU engine)
python scripts/capture_screenshots.py     # Playwright: launches both, checks for console/HTTP errors, saves output/screenshots/
pytest tests -q
```

All seeds are fixed to 42 (NumPy, PyTorch, CUDA, XGBoost). Hyper-parameters, POAS targets, margin floors and CUDA flags live in `config/config.yaml`.

#### API (curl)

```bash
curl -s localhost:5055/health

curl -s -X POST localhost:5055/api/v1/bid -H "Content-Type: application/json" -d '{
  "user_profile": {"persona": "luxury_buyer"},
  "auction_context": {"floor_cpm": 8.0, "target_poas": 3.0, "device": "mobile", "exchange": "ex_alpha"},
  "strategy": "profit_aware", "top_k": 3}'
# strategy = "standard_roas" gives the revenue-ROAS baseline; user_profile may also be {"user_id": 123}

curl -s -X POST localhost:5055/api/v1/feed/enrich -H "Content-Type: application/json" -d '{
  "platform": "meta",
  "skus": [{"sku_id": "A1", "price": 129.0, "cogs": 40.0, "shipping_cost": 8.0, "return_rate": 0.06, "halo_multiplier": 1.1}]}'

curl -s localhost:5055/api/v1/metrics
curl -s localhost:5055/api/v1/personas
curl -s -X POST localhost:5055/api/v1/simulate/budget -H "Content-Type: application/json" -d '{"budget": 100000}'
```

`/api/v1/bid` (add `"trace": true` for stage-by-stage details) returns `carousel[]` (`pCTR`, `pCVR`, `pReturn`, `Net_Margin`, ...), `Shaded_Bid_CPM`, `max_profitable_cpm`, `bid_decision`,
`inference_latency_ms` with a retrieval/ranking/bidding breakdown, and an SLA flag against 15 ms. Request traces go to
`output/logs/api_telemetry.jsonl`; GPU metadata and VRAM to `output/logs/gpu_telemetry.jsonl`.

`/api/v1/feed/enrich` never returns raw COGS, shipping or margin dollars: only a keyed-HMAC SKU id, a margin tier (`custom_label_0`),
a value multiplier normalised to the feed median (index 100 = median) and an HMAC signature. Change `api.feed_secret` in the config before real use.

#### Results from the reference run (RTX 3090)

Synthetic data: 50,000 users, 5,000 SKUs (492 Revenue Traps at ~4% net margin, 548 Profit Gems at ~54%, 432 loss-leaders), 250,000 events, time-ordered 70/10/20 split.

| Held-out test | ESMM-PLE (CUDA) | XGBoost (GPU) |
|---|---|---|
| pCTR AUC | 0.727 | 0.736 |
| pCTCVR AUC | 0.811 | 0.818 |
| pReturn AUC | 0.743 | 0.741 |
| Margin MAE ($) | 30.2 | 36.2 |

Counterfactual auction replay (20,000 held-out auctions, expected-value outcomes, target POAS 3, ROAS target 4):

| Policy | Ad spend | Net profit | POAS | Return write-offs |
|---|---|---|---|---|
| A. Standard ROAS DPA | $11,123 | $1,358 | 1.12 | $4,990 |
| B. Margin-aware + shading | $4,374 | $6,837 | 2.56 | $2,120 |
| Ablation: margin ranking, bid at MaxCPM (no shading) | $5,436 | $7,292 | 2.34 | $2,402 |

Bootstrap 95% CI of the net-profit difference B − A: [+$5,172, +$5,762]. Shading cuts spend ~20% and lifts POAS versus bidding at MaxCPM, at a ~6%
lower absolute profit; the win-rate model is only as sharp as the ranker (σ ≈ 0.78 in log space), so on this data shading is a POAS-efficiency lever rather than a profit maximiser.
Median `/bid` latency is ~9 ms (p95 ≈ 12 ms, 99% of requests under the 15 ms SLA; varies with machine load). Two-Tower recall@50 is 3.7% with business filters (random: 1%).

#### Caveats

* Data is synthetic. Engagement rates are inflated (CTR ≈ 6%, CVR|click ≈ 18%) to give enough purchase/return labels, so CPM values are on a scaled-up grid and absolute dollars should not be read as production benchmarks.
* The replay evaluates policies against the generator's latent ground-truth probabilities and market-price model; it demonstrates the mechanism, not real-world lift.
* Refunds are written off at full price in the margin definition (matching the Net SKU Margin formula in expectation).

#### Presentation

`presentation/DPA_Profit_Optimizer_End_to_End.pptx` (49 slides): table of contents, executive summary, end-to-end flow with stage metrics and two examples per stage,
all models and their comparison across the flow, overall / flow-level / stage-level metrics, a ten-scenario story told with the Streamlit screenshots,
appendix (A1-A9) and a glossary with abbreviations. Rebuild with `python presentation/export_deck_data.py && cd presentation && node build_deck.js`
(needs `npm install pptxgenjs`; numbers are read from `output/`).

#### Layout

```
config/config.yaml   src/{utils,data,features,retrieval,models,evaluation,api,ui}   scripts/   tests/   output/{models,plots,features,metrics,screenshots,logs}
```


---

## 4. Fintech & Credit-Card Acquisition

*Folder: [`Fintech_and_Credit-Card-Acquisition`](Fintech_and_Credit-Card-Acquisition/)*

### Fintech & Credit-Card Acquisition — Expected-Approved-Value RTB Bidder

GPU-accelerated programmatic bidding for credit-card acquisition. It solves **adverse selection**: subprime / cash-advance
inventory has the *best* click and application rates but is almost never approved by underwriting, so a classic CPA bidder
overpays for it. This system bids on **Expected Approved Value** instead.

```
V_imp(x) = pCTR(x) · pCVR(x) · pApproval(x) · E[V_bounty(x)]          (per impression; ×1000 for CPM)
b*(x)    = argmax_{0≤b≤V_imp} (V_imp − b) · F_win(b | x)               (censored first-price shading)
b_final  = b*(x) / (1 + λ_t) · m_breaker(x)                            (PID pacing + OE circuit breaker)
```

#### Architecture

```mermaid
flowchart LR
  A[Bid request / OpenRTB-style JSON] --> E[Feature encoder<br/>protected attrs excluded]
  E --> M[ESMM + DCNv2 + PLE<br/>pCTR · pCVR · pApproval · E bounty]
  E --> S[Censored log-normal shader<br/>mu x , sigma x]
  M --> C[Isotonic calibration]
  C --> V[V_imp = product]
  V --> G[GPU grid: argmax V-b F b]
  S --> G
  G --> P[PID pacer λ_t]
  P --> B[Circuit breaker<br/>OE per publisher / SSP]
  B --> D{BID / DROP_UNPROFITABLE /<br/>THROTTLED_CIRCUIT_BREAKER}
```

| Path | Role |
|---|---|
| `src/data/generate_fintech_rtb_data.py` | 150k synthetic requests, adverse-selection ground truth, delayed underwriting, censored first-price log, audit-only protected attribute |
| `src/models/esmm_dcn_ple.py` | DCNv2 cross+deep → 2-level PLE → 4 heads; ESMM entire-space loss with delayed-feedback weights; AMP + GradScaler |
| `src/models/censored_bid_shader.py` | Censored log-normal NLL (won: log f, lost: log(1−F)) |
| `src/models/xgb_baseline.py` | Staged CUDA XGBoost (`hist`, `device=cuda`) |
| `src/models/calibration_and_fairness.py` | Isotonic calibrators (on-device lookup) + ECOA audit |
| `src/bidding/valuation_engine.py` | EV, GPU grid shading (CuPy → torch fallback), PID pacer, auction replay |
| `src/bidding/circuit_breaker.py` | Rolling OE per publisher/SSP → penalty or hard throttle |
| `src/training/train_pipeline.py`, `plots.py` | Training, evaluation, ablation, audits, plots |
| `src/api/flask_app.py` | Flask + Flasgger (`/apidocs`) |
| `src/ui/streamlit_app.py` | 6-tab dashboard (5 specified tabs + End-to-End Flow) |
| `scripts/` , `run_all.py` | End-to-end run + Playwright verification |

#### Mathematical formulation

**ESMM entire-space loss** (click → application → approval chain, every term over all impressions):

$$\mathcal{L}=\mathrm{BCE}(y_{click},\hat p_{CTR})+\mathrm{BCE}(y_{app},\hat p_{CTR}\hat p_{CVR})+w_{delay}\,\mathrm{BCE}(y_{approve},\hat p_{CTR}\hat p_{CVR}\hat p_{Appr})+\lambda_{aux}\,\mathcal{L}_{cond}+\lambda_b\,\mathrm{Huber}(\hat V_{bounty},V\mid approved)$$

`L_cond` (conditional BCE of pCVR|click and pApproval|application) is a small auxiliary stabiliser because approved
applications are very sparse (~0.1 % of impressions). The bounty head only trains on approved rows.

**Delayed-feedback importance weighting.** Approved applications take far longer to decide (manual KYC) than declines, so
dropping or zero-labelling "pending" rows biases pApproval downward. Pending decisions are *masked* from the approval term
and observed ones get `w = 1 / F_y(age)`, where `F_y` is the empirical decision-delay CDF for outcome `y`, estimated on fully
matured applications (clipped at 8).

**Censored survival model.** Clearing price `z | x ~ LogNormal(μ(x), σ(x))`; won auctions contribute `log f(z|x)`, lost ones
`log(1 − F(b|x))`; `F_win(b|x)=Φ((ln b − μ)/σ)`.

**PID pacing.** `err = (spend − planned)/budget + w·(eCAC_expected − target)/target`; `λ_t = clip(Kp·err + Ki·∫err + Kd·Δerr, λmin, λmax)`.

**Circuit breaker.** `OE = Σ observed approvals / Σ pApproval` over the last 400 decided applications (needs ≥60 applications and ≥5 expected
approvals). `OE < 0.65` → bid × OE/0.65; `OE < 0.40` → hard throttle.

**ECOA audit.** `shadow_protected_group` is stored in a separate file, never in the feature schema; the audit asserts it is absent
from features and tensor widths, and computes the Adverse Impact Ratio `AIR_g = rate_g / rate_ref ≥ 0.80` on BID-selection rates, a
within-publisher AIR, and a proxy-leakage AUC.

#### Setup & run

```bash
pip install -r requirements.txt            # CUDA build of PyTorch recommended; python -m playwright install chromium
python run_all.py                          # data -> train -> pytest -> API+UI -> Playwright -> shutdown
#  or: bash scripts/run_e2e_pipeline.sh
python run_all.py --reuse-data --skip-train --skip-tests   # only start servers + verify
```
Manual: `python src/api/flask_app.py` (port 5000), `streamlit run src/ui/streamlit_app.py` (port 8501), `pytest tests -q`.
All artefacts land in `output/{data,models,metrics,plots,screenshots,logs}` (data/models/logs are git-ignored).

#### API (Swagger UI at `http://127.0.0.1:5000/apidocs/`)

```bash
curl -s localhost:5000/health
curl -s -X POST localhost:5000/api/v1/bid -H 'Content-Type: application/json' -d '{
  "publisher_category":"Travel_Rewards","ssp_id":"ssp_alpha","ad_slot_position":"above_fold",
  "content_credit_intent_score":0.72,"device_tier":"high","os_type":"ios","hour_of_day":20,
  "clean_room_match_flag":1,"in_market_travel_propensity":0.65,"estimated_liquidity_bucket":"high"}'
curl -s -X POST localhost:5000/api/v1/bid/batch -H 'Content-Type: application/json' \
  -d '{"requests":[{"publisher_category":"Personal_Finance"},{"publisher_category":"Cash_Advance_Subprime"}]}'
curl -s -X POST localhost:5000/api/v1/simulation/auction-replay -H 'Content-Type: application/json' -d '{"n_impressions":20000,"seed":7}'
curl -s localhost:5000/api/v1/governance/audit
```
Also: `POST /api/v1/trace` (stage-by-stage explanation of one decision, optional what-if `simulate_oe`), `GET /api/v1/model/metrics`, `GET /api/v1/circuit-breaker`, `POST /api/v1/circuit-breaker/inject|reset`.
A `/api/v1/bid` response carries `pCTR, pCVR, pApproval, expected_bounty, gross_ev_cpm, optimal_shaded_bid_cpm, final_paced_bid_cpm,
win_probability, bid_decision, inference_latency_ms` (see `output/logs/sample_bid_response.json`).

**Latency / device note.** At startup the engine benchmarks batch-size-1 on CUDA and CPU and routes single requests to the faster one
(on this RTX 3090: CPU ≈ 1.1 ms vs CUDA ≈ 4.1 ms because of kernel-launch overhead; both are under the 15 ms SLA). Batches ≥ 8 and the
replay always run on the GPU. `torch.compile` is attempted only where Triton exists (not on stock Windows); CuPy is used for the grid search
when installed, otherwise the identical torch-CUDA kernel runs.

#### Results (held-out days; numbers from this repo's run, single seed)

Evaluation uses simulator ground truth; pCVR/pApproval are scored on latent counterfactual labels so the whole impression space is covered.

| Model | Head | ROC-AUC | PR-AUC | LogLoss | ECE |
|---|---|---|---|---|---|
| ESMM DCNv2+PLE (calibrated) | pCTR | 0.619 | 0.024 | 0.0807 | 0.0028 |
| XGBoost CUDA | pCTR | 0.639 | 0.027 | 0.0811 | 0.0040 |
| ESMM DCNv2+PLE | pCVR\|click | 0.628 | 0.260 | 0.475 | 0.039 |
| XGBoost CUDA | pCVR\|click | 0.631 | 0.262 | 0.521 | 0.087 |
| ESMM DCNv2+PLE | pApproval\|app | 0.722 | 0.454 | 0.567 | 0.059 |
| XGBoost CUDA | pApproval\|app | 0.685 | 0.438 | 0.688 | 0.144 |
| ESMM (calibrated) | approved / impression | 0.785 | 0.0032 | 0.0076 | 0.0006 |
| XGBoost CUDA | approved / impression | 0.757 | 0.0029 | 0.0082 | 0.0009 |

Honest reading: click signal in the synthetic data is weak, so CTR/CVR AUCs are modest and XGBoost is on par there; ESMM is better
calibrated and better on the approval/value heads. Approved applications are only ~170 in 150k rows, so approval metrics are noisy.
Isotonic calibration helped only pCTR (cross-fit on validation); pCVR/pApproval pass through raw.

**Delayed-feedback ablation (pApproval bias vs truth, funnel-weighted):** IPW −6 % · drop pending −19 % · pending-as-reject −32 %
(LogLoss 0.567 / 0.536 / 0.665; raw AUC is similar across variants — the damage is in calibration).

**Censored shader:** test NLL 2.645 vs 3.501 for a global log-normal; win-probability AUC 0.897, predicted vs observed win rate 0.562 / 0.561.

**Counterfactual replay** (20k–30k held-out impressions, same budget $2,901):

| | Spend | Clicks | Applications | Approved | eCAC | Net issuer surplus |
|---|---|---|---|---|---|---|
| Naive CPA | $2,901 | 106 | 35 | 8 | $363 | $99 |
| Approval-aware | $2,629 | 228 | 57 | 21 | $125 | $4,571 |

Naive CPA puts ~25 % of its spend into subprime, which produces nearly no approvals. The replay is small (tens of approvals), so treat the
magnitude as illustrative. **ECOA:** feature exclusion PASS; AIR Cohort_B 0.93 / Cohort_C 0.92 (≥ 0.80) → compliant on this synthetic audit.

#### End-to-end flow (Streamlit tab 6)

Every bid passes nine stages; tab 6 (`POST /api/v1/trace`) draws the flow for real requests and shows, next to each stage's output,
the **held-out metric that validates that stage**. Four scenario flows, two examples each:

| Stage | What happens | Held-out metric shown beside it |
|---|---|---|
| 1 Request / features | encode 9 categorical + 5 continuous inputs; protected attributes never enter | protected columns leaked: none · width 14 = schema 14 · PASS |
| 2 ESMM DCNv2+PLE | pCTR, pCVR\|click, pApproval\|app, E[bounty] | ROC-AUC 0.619 / 0.628 / 0.722 (XGBoost 0.639 / 0.631 / 0.685) |
| 3 Isotonic calibration | per-head isotonic map (only where cross-fit helps) | ECE raw→final: pCTR 0.0025→0.0027 (isotonic), pCVR 0.0387 (raw), pApproval 0.0586 (raw) |
| 4 Valuation | `V_imp = pCTR·pCVR·pApproval·bounty` | approved/impression ROC-AUC 0.785 (XGBoost 0.757) · bounty MAE $134 |
| 5 Clearing-price model | LogNormal(μ, σ) from the censored survival net | test NLL 2.645 vs 3.501 global · win AUC 0.897 · win rate pred/obs 0.562/0.561 |
| 6 Surplus shading | `b* = argmax (V−b)·F(b)` on a 256-point GPU grid | replay win rate 66 % · cost/application $46 (naive $83) |
| 7 PID pacing | `b*/(1+λ)` | replay spend $2,629 of $2,901 budget · λ −0.25…−0.01 |
| 8 Circuit breaker | OE penalty < 0.65, throttle < 0.40 | seeded OE: Personal_Finance 1.11, Travel_Rewards 0.99 |
| 9 Decision | `BID` / `DROP_UNPROFITABLE` / `THROTTLED_CIRCUIT_BREAKER` | replay eCAC $125 vs $363 naive · ECOA min AIR 0.92 · warm latency 1.1 ms |

| Flow | Example | pApproval | EV (CPM) | median clearing | b\* | λ | breaker | final bid | decision |
|---|---|---|---|---|---|---|---|---|---|
| **A** prime → profitable BID | A1 Travel_Rewards, prime liquidity | 64.6 % | $984.0 | $238 | $370.5 | 0 | OK | $370.5 | BID |
| | A2 Personal_Finance, high intent | 50.7 % | $779.1 | $178 | $281.1 | 0 | OK | $281.1 | BID |
| **B** subprime CPA trap | B1 intent 0.95, low liquidity | 0.0 % | $0.2 | $186 | $0.0 | 0 | OK | $0 | DROP_UNPROFITABLE |
| | B2 clean-room match, medium liquidity | 0.8 % | $9.8 | $194 | $9.3 | 0 | OK | $0 | DROP_UNPROFITABLE |
| **C** supply-quality breaker | C1 Personal_Finance, OE 0.55 | 49.8 % | $746.2 | $222 | $324.8 | 0 | PENALTY ×0.85 | $274.9 | BID (shaded further) |
| | C2 Travel_Rewards, OE 0.30 | 56.8 % | $851.8 | $231 | $344.1 | 0 | THROTTLE | $0 | THROTTLED_CIRCUIT_BREAKER |
| **D** pacing pressure | D1 Travel_Rewards, λ = +1.0 | 57.7 % | $778.8 | $252 | $357.3 | +1.0 | OK | $178.7 | BID |
| | D2 Personal_Finance, λ = −0.2 | 45.3 % | $633.3 | $210 | $295.5 | −0.2 | OK | $369.4 | BID |

**Overall (held-out replay, same $2,901 budget):** eCAC $125 vs $363 · approved cards 21 vs 8 · net issuer surplus $4,571 vs $99 ·
spend $2,629 vs $2,901 · min AIR 0.92 · warm latency 1.1 ms (< 15 ms SLA). In B2 the subprime click/application propensity is high
(pCTR 2.6 %, pCVR 24.6 %) but pApproval is 0.8 %, so expected value is $9.8 CPM against a $194 median market price: the shader finds no
profitable bid. Flow C's what-if OE does not touch the live breaker; the live monitor is in tab 4.

![flow A](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab6_flow_A.png)
![flow B](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab6_flow_B.png)
![flow C](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab6_flow_C.png)
![flow D](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab6_flow_D.png)

##### Plots (`output/plots/`)
`cpa_trap_funnel.png` · `calibration_curves.png` · `model_comparison.png` · `bid_shading_curves.png` · `replay_comparison.png` · `pid_pacing.png` ·
`oe_ratio.png` · `ecoa_air.png` · `delayed_feedback_ablation.png` · `training_curves.png`

![funnel](Fintech_and_Credit-Card-Acquisition/output/plots/cpa_trap_funnel.png)
![replay](Fintech_and_Credit-Card-Acquisition/output/plots/replay_comparison.png)

##### Screenshots (`output/screenshots/`, captured by Playwright)
![swagger](Fintech_and_Credit-Card-Acquisition/output/screenshots/swagger_apidocs.png)
![tab1](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab1_live_bid_simulator.png)
![tab2](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab2_adverse_selection_replay.png)
![tab3](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab3_model_diagnostics.png)
![tab4](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab4_circuit_breaker.png)
![tab5](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab5_fair_lending_ecoa.png)
![tab6](Fintech_and_Credit-Card-Acquisition/output/screenshots/tab6_end_to_end_flow.png)

#### Caveats
* Data is synthetic; labels are drawn for every impression (full-information), the auction log is then censored for training.
* Replay assumes first-price payment at own bid and instantaneous decision feedback to the circuit breaker.
* The PID λ sits at its lower bound in the default replay because the approval-aware bidder is not budget-constrained (it only buys positive-surplus inventory).


---

## 5. Value-Based Bidding (pLTV & Margin)

*Folder: [`Value-Based-Bidding_ for-Predicted-LTV-pLTV_and_Margin-Optimization`](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/)*

### Value-Based Bidding for pLTV & Margin Optimization

GPU-accelerated system that computes a real-time **Expected Net Contribution Margin** (`V_bid`) for every conversion and ships it
to Google Ads (OCI + RETRACTION/RESTATEMENT adjustments) and Meta CAPI, so tROAS bidding optimizes *profit* instead of gross revenue.

> **All data is synthetic** (Hospitality + High-Ticket Retail generator). Metrics demonstrate the mechanics; they are not
> real-world performance claims. The gross-vs-VBB comparison is a *stylised* fixed-budget replay (see [Simulation](#bidding-simulation-method)).

#### Architecture

```mermaid
flowchart LR
  A[Synthetic generator<br/>120k bookings/orders] --> B[Feature engineering<br/>embeddings idx, margin erosion,<br/>censoring weights]
  B --> C1[PyTorch Multi-Task Hurdle Net<br/>CUDA + AMP]
  B --> C2[XGBoost 3-stage hurdle<br/>hist + device=cuda]
  C1 --> D[Isotonic calibration]
  C2 --> D
  D --> E[VBB engine<br/>V_raw → floor → whale cap → buckets]
  E --> F[OCI formatter]
  F --> G1[Google UploadClickConversions]
  F --> G2[Google ConversionAdjustments<br/>RETRACTION / RESTATEMENT]
  F --> G3[Meta CAPI Purchase]
  E --> H[Flask API :5000 + Swagger]
  E --> I[Streamlit :8501]
```

```mermaid
sequenceDiagram
  participant Ad as Ad platform
  participant Site as Checkout
  participant API as VBB API
  participant GPU as CUDA models
  Site->>API: POST /score/single (order attrs)
  API->>GPU: P(cancel), P(repeat), E[M_repeat]
  GPU-->>API: calibrated outputs
  API-->>Site: V_bid + Google OCI JSON
  Site->>Ad: upload conversion (value = V_bid)
  Note over Site,Ad: later: cancellation → RETRACTION, upgrade → RESTATEMENT
```

#### Math

Per conversion with gross value $G$, tier margin $M$, variable cost $C_{var}$:

$$V_{raw}=\big[(G M-C_{var})(1-\hat P_c)\big]+\big[(1-\hat P_c)\,\hat P_r\,\widehat{\mathbb E}[M_{rep}]\,\gamma\big]$$

$$V_{bid}=\min\big(V_{max},\ \max(V_{min},\ V_{raw})\big),\qquad V_{min}=0.50,\ V_{max}=2500,\ \gamma=0.90$$

Optional value bucketing maps $V_{bid}$ to 7 log-spaced tiers. tROAS translation:
$\text{tROAS}_{net}=\text{tROAS}_{gross}\cdot\sum V_{bid}/\sum G$.

Tweedie deviance ($p=1.5$) for the conditional repeat margin: $d(y,\mu)=2\big[\tfrac{y^{2-p}}{(1-p)(2-p)}-\tfrac{y\mu^{1-p}}{1-p}+\tfrac{\mu^{2-p}}{2-p}\big]\ge 0$.

| Symbol | Meaning | Where |
|---|---|---|
| $\hat P_c$ | calibrated P(cancel) | head 1 / XGB stage 1 |
| $\hat P_r$ | calibrated P(repeat ∣ not cancelled), loss masked on cancelled rows | head 2 / stage 2 |
| $\widehat{\mathbb E}[M_{rep}]$ | Tweedie-trained repeat margin, trained on non-cancelled repeaters only | head 3 / stage 3 |
| $\gamma$ | 90-day discount | `vbb.gamma_discount` |
| $V_{min},V_{max}$ | floor / whale cap (fixed or p99) | `vbb.*` |

The PyTorch net uses entity embeddings → LayerNorm → SiLU residual MLP, with Kendall learned-uncertainty task weighting and
post-hoc isotonic calibration. The GBDT baseline uses `tree_method="hist"`, `device="cuda"`, `reg:tweedie` (power 1.5).

#### Results (time-ordered 15% holdout, n = 18,000)

Serving model chosen on **validation** MAE (not holdout): **xgboost** (118.39 vs 118.58 — effectively a tie).

| metric | PyTorch MT-Net | XGBoost hurdle |
|---|---|---|
| AUROC cancel | 0.7368 | 0.7378 |
| AUROC repeat | 0.7213 | 0.7194 |
| Brier cancel / repeat | 0.1604 / 0.1306 | 0.1605 / 0.1308 |
| Calibration drift cancel (ΣP̂/Σy) | 0.983 | 1.001 |
| Tweedie deviance (repeat margin) | 7.28 | 7.18 |
| Spearman(V̂_bid, V_actual) | 0.692 | 0.692 |
| Top / bottom decile lift | 5.64 / −0.02 | 5.64 / −0.02 |
| V drift (ΣV̂_raw/ΣV_actual) | 0.992 | 0.959 |

The two families are statistically indistinguishable here; the generator's noise floor caps AUROC (~0.74).

![model comparison](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/plots/model_comparison.png)
![cancel calibration](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/plots/calibration_cancel.png) ![repeat calibration](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/plots/calibration_repeat.png)
![decile lift](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/plots/decile_lift.png) ![tweedie residuals](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/plots/tweedie_residuals.png)

##### Bidding simulation method
Each conversion has a market cost `0.12·G^0.85·lognormal(0.3)`. A bidder ranks by `signal / cost` (the tROAS rule) and buys until the
budget (35% of the cost of all conversions) is spent; outcomes are the ground-truth net margins. Wasted spend = cost of cancelled or
unprofitable (`V ≤ cost`) acquisitions. Same cost draw for both strategies.

| | Gross-revenue bidding | VBB |
|---|---|---|
| Spend | $193,936 | $193,839 |
| Realized net margin | $2,154,447 | **$2,631,590 (+22.1%)** |
| Net-margin ROAS | 11.11 | **13.58** |
| Wasted-spend share | 30.4% | **21.5%** |
| Cancel rate of acquired | 27.2% | 20.9% |

tROAS recalibration: gross 4.00 → **net 1.20** (ΣV_bid/ΣG = 0.300). ![gross vs vbb](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/plots/gross_vs_vbb.png) ![by channel](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/plots/by_channel_roas.png)

##### GPU benchmark (RTX 3090 24 GB, 120k rows, 18 epochs before early stop)

| | GPU | CPU | speed-up |
|---|---|---|---|
| PyTorch net (s/epoch) | 0.68 | 2.83 | **4.2×** |
| XGBoost 3-stage (s) | 1.5 | 1.9 | 1.26× (data too small for large GPU gains) |
| Inference (rows/s, 100k) | PyTorch 219k · XGBoost 264k | | |

Peak VRAM for PyTorch training: 79.5 MiB. Both fall back to CPU automatically (`VBB_FORCE_CPU=1` or no CUDA).

#### Quick start
```bash
pip install -r requirements.txt && python -m playwright install chromium
python scripts/run_pipeline.py            # data → train → evaluate → plots → OCI payloads  (~1.5 min on RTX 3090)
python -m src.api.app                     # API :5000, docs at /apidocs
streamlit run ui/streamlit_app.py         # UI :8501
python scripts/build_flows.py             # end-to-end flow traces → output/metrics/e2e_flows.{md,json}
python scripts/verify_e2e.py              # pytest + live API checks + Playwright screenshots (all tabs + 4 flows)
```
Pipeline flags: `--rows N`, `--epochs N`, `--cpu`, `--no-bench`.

#### API
```bash
curl localhost:5000/api/v1/health
curl -X POST localhost:5000/api/v1/score/single -H 'Content-Type: application/json' -d '{
  "gross_value":640,"tier_margin_rate":0.42,"variable_fulfillment_cost":70,"room_or_sku_tier":"Deluxe/Mid",
  "channel":"Paid Search Non-Brand","promo_discount_pct":0.1,"length_of_stay_or_units":3,"lead_time_days":45,
  "is_refundable":1,"gclid":"Cj0KCQ-demo","email":"guest@example.com"}'
curl -X POST localhost:5000/api/v1/score/batch -H 'Content-Type: application/json' \
  -d '{"events":[{"gross_value":640,"tier_margin_rate":0.42,"variable_fulfillment_cost":70}],"min_bid_value":0.5,"max_bid_value":2500,"bucketing":false}'
curl -X POST localhost:5000/api/v1/oci/adjustment -H 'Content-Type: application/json' \
  -d '{"order_id":"CNV-1","adjustment_type":"RESTATEMENT","restatement_value":410,"gclid":"x","conversion_time":"2025-03-01 10:00:00"}'
curl -X POST localhost:5000/api/v1/simulate/troas -H 'Content-Type: application/json' -d '{"gross_troas":4.0,"budget_fraction":0.35}'
```
Errors are `{"error","details"}` with 422 (validation), 413 (batch > 10,000), 404. Every response carries `latency_ms` and an `X-Latency-Ms` header.

![swagger](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/00_swagger_apidocs.png)

#### UI
Six tabs: executive overview, live scorer, diagnostics, batch lab, OCI inspector, **end-to-end flow**.

| | |
|---|---|
| ![t1](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/01_executive_overview.png) | ![t2](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/02_live_scorer_waterfall.png) |
| ![t3](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/03_model_diagnostics.png) | ![t4](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/04_batch_signal_shaping.png) |
| ![t5](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/05_oci_inspector.png) | ![t6](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/06_end_to_end_flow_A.png) |

#### End-to-end flow (Streamlit tab 6)

Tab **6 · End-to-End Flow** traces real holdout conversions through every stage: **1** ingest & features → **2** GPU model scoring → **3** VBB valuation → **4** guardrails → **5** OCI payloads → **6** post-conversion event (RETRACTION / RESTATEMENT / realised outcome). Each stage shows its own metrics, each example and flow ends with overall metrics, and the tab closes with all-example and holdout-wide numbers. Regenerate the full trace with `python scripts/build_flows.py` → [`output/metrics/e2e_flows.md`](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/metrics/e2e_flows.md) / `.json`.

4 flows × 2 examples. Examples are real holdout rows **picked by rule** (illustrative, not random) — the holdout-wide block below is the evidence.

| Flow | Example | P(cancel) | P(repeat) | V_raw → V_bid | Stage 5 payload checks | Stage 6 event | V_actual | VBB error vs gross-signal error |
|---|---|---|---|---|---|---|---|---|
| A | A1 · Hospitality, Gold/Platinum loyalty | 0.268 | 0.313 | $534.04 → $534.04 | 6/6 | repeat $0.00 | $563.67 | $29.63 vs $768.10 (96.1% lower) |
| A | A2 · High-ticket retail, Pro/Flagship | 0.116 | 0.205 | $691.23 → $691.23 | 6/6 | repeat $483.34 | $1,128.55 | $437.32 vs $540.61 (19.1% lower) |
| B | B1 · Hospitality, refundable + long lead | 0.507 | 0.172 | $301.02 → $301.02 | 6/6 | RETRACTION (−$301.02) | $0.00 | $301.02 vs $1,427.25 (78.9% lower) |
| B | B2 · Retail, promo-heavy cancel | 0.440 | 0.050 | $74.24 → $74.24 | 6/6 | RETRACTION (−$74.24) | $0.00 | $74.24 vs $634.34 (88.3% lower) |
| C | C1 · Hospitality Deluxe → Suite | 0.440 | 0.086 | $122.11 → $122.11 | 6/6 | RESTATEMENT 122.11→256.15 (+109.8%) | $204.88 | $82.77 vs $537.75 (84.6% lower) |
| C | C2 · Retail Mid → Pro | 0.162 | 0.123 | $78.67 → $78.67 | 6/6 | RESTATEMENT 78.67→174.93 (+122.4%) | $84.90 | $6.23 vs $299.00 (97.9% lower) |
| D | D1 · Floor: negative-margin retail | 0.062 | 0.150 | $-25.42 → $0.50 | 6/6 | clamp: floor | $-29.38 | $29.88 vs $317.10 (90.6% lower) |
| D | D2 · Cap: whale Penthouse | 0.435 | 0.123 | $2,557.44 → $2,500.00 | 6/6 | clamp: cap | $4,191.66 | $1,691.66 vs $3,485.27 (51.5% lower) |

**Per-flow overall**

| Flow | Σ V_bid | Σ V_actual | MAE VBB | MAE gross signal | payload checks |
|---|---|---|---|---|---|
| A · Kept, high-value booking | $1,225.27 | $1,692.22 | $233.47 | $654.36 | 12/12 |
| B · High cancellation risk → RETRACTION | $375.26 | $0.00 | $187.63 | $1,030.80 | 12/12 |
| C · Guest upgrade → RESTATEMENT | $200.78 | $289.78 | $44.50 | $418.38 | 12/12 |
| D · Guardrails: floor & whale cap | $2,500.50 | $4,162.28 | $860.77 | $1,901.19 | 12/12 |

**Overall**

| scope | metric | value |
|---|---|---|
| 8 examples | MAE VBB vs gross signal | $331.59 vs $1,001.18 (66.9% lower) |
| 8 examples | payload schema checks | 48/48 |
| holdout (n=18,000) | MAE VBB vs gross signal | $125.68 vs $504.15 (75.1% lower) |
| holdout | Spearman vs V_actual | VBB 0.692 · gross signal 0.590 |
| holdout | head AUROC cancel / repeat | 0.738 / 0.719 |
| holdout | value drift ΣV̂/ΣV | 0.959 |
| holdout | floored / capped share | 13.1% / 0.48% |
| holdout (sim) | net-margin uplift · profit uplift | +22.1% · +24.3% |
| holdout (sim) | wasted-spend share gross → VBB | 30.4% → 21.5% |
| holdout (sim) | tROAS | 4.00 → 1.20 |

Gross-signal error = what a revenue-based system implicitly claims (`|G − V_actual|`); the 8 examples are small by design, so lean on the holdout rows.

| Flow A · kept | Flow B · retraction |
|---|---|
| ![A](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/06_end_to_end_flow_A.png) | ![B](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/06_end_to_end_flow_B.png) |
| **Flow C · restatement** | **Flow D · guardrails** |
| ![C](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/06_end_to_end_flow_C.png) | ![D](Value-Based-Bidding_%20for-Predicted-LTV-pLTV_and_Margin-Optimization/output/screenshots/06_end_to_end_flow_D.png) |

#### tROAS rollout checklist
- [ ] Conversion action for `V_bid` created **separately** (don't overwrite the gross action) and set as primary only for the test arm.
- [ ] Shadow mode: upload `V_bid` for 2–4 weeks; confirm ΣV_bid/ΣG matches the ratio used for the tROAS translation.
- [ ] Set the new target = gross tROAS × ΣV_bid/ΣG; expect a learning period (typically 1–2 weeks) after the switch.
- [ ] Run a 50/50 campaign experiment (draft/experiment) on *realized* net margin, not platform-reported value.
- [ ] Verify floor/cap: <1–2% floored; whale cap hit rate low; consider bucketing only for low-volume campaigns.
- [ ] Wire cancellations → RETRACTION and upgrades → RESTATEMENT (Google needs the original `orderId`; adjustments must follow the original upload, allow for processing lag).
- [ ] Monitor drift (ΣV̂/ΣV_actual in 0.9–1.1) weekly; retrain on matured (≥90-day) cohorts; use censoring weights for recent ones.
- [ ] Review consent/PII: only SHA-256-normalized identifiers are sent.

#### Notes & known limits
- Google conversion action IDs, customer ID and Meta pixel in `config/config.yaml` are placeholders; payloads are schema-shaped but never sent anywhere.
- GPU inference runs on one dedicated thread (`ScoringService._pool`): XGBoost/CUDA hard-crashed the Flask process when a second request thread touched the booster.
- Flask's built-in server is used for the demo; run behind gunicorn/waitress (single GPU worker) in production.
- Out of scope: Docker/NVIDIA Container Toolkit setup, B2B/SaaS ($0 checkout) variant.


---

## 6. Incrementality-Driven (Uplift) Bidding

*Folder: [`Incrementality-Driven_ Uplift_Bidding`](Incrementality-Driven_%20Uplift_Bidding/)*

### Incrementality-Driven (Uplift) Bidding Engine

GPU-accelerated RTB bidding that values an impression by its **causal effect**, not its conversion probability:

$$\tau(x) = P(Y=1 \mid T=1, X=x) - P(Y=1 \mid T=0, X=x)$$

Standard pCVR bidders pay the most for "Sure Things" (users who would convert anyway). This system suppresses them, hard-blocks "Sleeping Dogs" (τ < 0), and allocates budget to "Persuadables" using calibrated uplift, expected net margin V(x) and first-price bid shading.

#### Architecture

```mermaid
flowchart LR
  A[Ghost-Ad / PSA holdout logs<br/>85% T=1, 15% T=0] --> B[GPU feature + split]
  B --> C1[CUDA XGBoost X-Learner]
  B --> C2[CUDA XGBoost DR-Learner]
  B --> C3[PyTorch CUDA DragonNet]
  B --> C4[Organic μ0 + pCVR baselines]
  C1 & C2 & C3 --> D[Isotonic CATE calibrator<br/>+ CACE win-rate adjustment]
  D --> E[Evaluation: Qini, AUUC, Uplift@K, ECE,<br/>policy replay]
  D --> F[UpliftBiddingEngine]
  C4 --> F
  F --> G[Flask API + Swagger]
  G --> H[Streamlit 5-tab UI]
  E --> I[(output/metrics, output/plots)]
```

##### RTB decision flow

```mermaid
flowchart TD
  R[Bid request] --> S[τ raw → isotonic τ cal ÷ win-rate<br/>μ0 organic]
  S --> Q{τ cal < τ_block<br/>and not high baseline?}
  Q -- yes --> D1[SLEEPING_DOG<br/>HARD BLOCK + negative-lift alert, bid 0]
  Q -- no --> H{μ0 > p0_sure?}
  H -- yes --> T{τ cal ≥ τ_sure?}
  T -- no --> D2[SURE_THING<br/>SUPPRESS, bid 0 / defensive floor]
  T -- yes --> P
  H -- no --> L{τ cal ≥ τ_min?}
  L -- no --> D3[LOST_CAUSE<br/>NO_BID]
  L -- yes --> P[PERSUADABLE]
  P --> V[eIV = τ cal · V, CPM = eIV/divisor · 1000 · λ_pacing]
  V --> SH[First-price shading:<br/>min value·1-α, 1.15·clearing; clamp min..max CPM]
  SH --> G{ε-greedy ghost holdout?}
  G -- yes --> D4[GHOST_HOLDOUT, bid 0]
  G -- no --> D5[BID shaded CPM]
```

#### Math

* **Outcome heads** μ̂₀(x), μ̂₁(x); **propensity** ê(x). CATE τ̂ = μ̂₁ − μ̂₀.
* **X-Learner**: impute D¹ = Y¹ − μ̂₀(X¹), D⁰ = μ̂₁(X⁰) − Y⁰, fit τ̂₁, τ̂₀, blend with ê (EconML, CUDA XGBoost nuisances).
* **DR-Learner** (cross-fitted AIPW): ψ = μ̂₁ − μ̂₀ + T(Y−μ̂₁)/ê − (1−T)(Y−μ̂₀)/(1−ê); regress ψ on X.
* **DragonNet**: shared LayerNorm/SiLU/Dropout trunk, two outcome heads, propensity head, loss
  `BCE(y, μ_T) + α·BCE(T, ê) + β·BCE(y, μ_T + ε·h)`, h = T/ê − (1−T)/(1−ê) (targeted regularisation).
* **Calibration**: isotonic regression of τ̂ → observed uplift (Y|T=1 − Y|T=0) on validation quantile bins; CACE = ITT / win-rate.
* **Value**: eIV = τ_cal · V(x), V = margin rate × AOV. Because τ is conversion uplift over an attribution window, per-impression value divides by `exposure_divisor` (impressions per window) before ×1000 → CPM.
* **Qini**: Q(k) = Y_T(k) − Y_C(k)·N_T(k)/N_C(k) over the top-k by τ̂; Qini coefficient = area between curve and random line (÷N); AUUC = area under the curve (÷N).

#### Quickstart

```bash
pip install -r requirements.txt
python -m playwright install chromium

pytest                                    # unit + API tests (GPU used when available)
python run_pipeline.py                    # data -> feature_viz -> train -> evaluate -> verify
python run_pipeline.py --skip verify      # without the browser verification
python run_pipeline.py --stage train      # a single stage

python -m src.api.app                     # Flask API   http://127.0.0.1:5055  (Swagger: /apidocs)
streamlit run src/ui/streamlit_app.py     # dashboard   http://localhost:8501
python scripts/verify_e2e_playwright.py   # launch both, verify, capture screenshots
```

GPU: PyTorch with CUDA and XGBoost ≥ 2 (`tree_method="hist"`, `device="cuda"`). The device is detected at startup and logged (`cuda:0` or CPU fallback). Tested on an RTX 3090, torch 2.15+cu132, xgboost 3.4.

Everything is configured in [`config.yaml`](Incrementality-Driven_%20Uplift_Bidding/config.yaml) (thresholds, CPM caps, shading α, pacing gains, ε holdout, output paths).

#### cURL

```bash
curl -s localhost:5055/health

curl -s -X POST localhost:5055/api/v1/bid -H 'Content-Type: application/json' -d '{
  "days_since_last_visit": 13, "cart_abandonment_value": 11, "prior_orders_90d": 1, "loyalty_tier": 1,
  "organic_pageviews_7d": 6, "ad_impressions_7d": 2, "hours_since_last_ad": 34,
  "market_clearing_cpm": 5.1, "predicted_margin_rate": 0.37, "allow_holdout": false}'

curl -s -X POST localhost:5055/api/v1/bid/batch -H 'Content-Type: application/json' \
  -d '{"requests":[{"ad_impressions_7d":10,"hours_since_last_ad":3},{"days_since_last_visit":37}],"allow_holdout":false}'

curl -s -X POST localhost:5055/api/v1/simulate -H 'Content-Type: application/json' \
  -d '{"budget":10000,"sure_thing_threshold":0.25}'

curl -s localhost:5055/api/v1/metrics?name=model_comparison
curl -s 'localhost:5055/api/v1/flows?flow=B'       # end-to-end flow report (A-E)
```

Decisions: `BID`, `SUPPRESS_SURE_THING`, `NO_BID` (lost cause), `BLOCK_SLEEPING_DOG`, `GHOST_HOLDOUT`.

#### End-to-end flows (Streamlit tab 6, `output/metrics/flow_report.json`, `GET /api/v1/flows`)

Five flows, **two real test-set users each**, traced through six stages. Each stage reports its own metrics and pass/fail checks; each example ends with overall metrics, each flow ends with metrics over **all** test users of that quadrant, and a final block gives overall system metrics.

```mermaid
flowchart LR
  S1[1 Ingest & features] --> S2[2 Causal scoring<br/>X · DR · DragonNet] --> S3[3 Calibration<br/>isotonic + CACE] --> S4[4 Quadrant decision] --> S5[5 Bid valuation & shading<br/>real engine] --> S6[6 Auction outcome &<br/>incrementality vs pCVR]
```

| Flow | Scenario | Decision | Classified correctly | Spend / 1k imps (uplift vs pCVR) | Incr. conv / 1k (uplift vs pCVR) |
|---|---|---|---|---|---|
| A | Persuadable | BID | 87% | $4.32 vs $5.06 | +0.630 vs +0.733 |
| B | Sure Thing | SUPPRESS_SURE_THING | 84% | $0.64 vs $7.03 | +0.002 vs +0.016 |
| C | Sleeping Dog | BLOCK_SLEEPING_DOG | 63% | $0.15 vs $5.06 | −0.011 vs **−0.370** |
| D | Lost Cause | NO_BID | 80% | $0.46 vs $3.75 | 0.000 vs 0.000 |
| E | Ghost-ad holdout (ε=5%) | GHOST_HOLDOUT | 87% | forgone value of withheld BIDs | measurement stream |

Per-stage metrics: (1) raw features and treatment/outcome, (2) μ̂₀, pCVR, τ̂ from all three models vs true τ, (3) raw vs calibrated τ̂ error, (4) predicted vs true quadrant and the rule that fired, (5) V, eIV, recommended vs shaded CPM, win probability, real-engine decision and latency, (6) per-1,000-impression spend, incremental conversions/margin and iROAS vs the standard pCVR bidder (spend saved, Sure-Thing waste avoided, negative-lift harm avoided). Overall: iROAS lift 167%, $2,535 Sure-Thing spend saved, quadrant accuracy 81%, engine latency p50 ≈ 2–4 ms, 120/120 stage checks passed.

Note: the 10 examples are chosen by rule among correctly classified users, so their checks pass by construction; the flow-level and overall numbers (which include the misclassified users) are the honest evidence. Sleeping Dog detection is the weakest (63%).

#### Presentation (`presentation/`)

`presentation/Uplift_Bidding_End_to_End.pptx` (+ `.pdf`): 61 slides covering the end-to-end flow, documentation map, all models, model comparison across stages/flows, stage/flow/overall metrics, Streamlit scenario stories, appendix, glossary and abbreviations. Rebuild with `python presentation/charts.py && python presentation/build_deck.py` (then `python presentation/render_deck.py Uplift_Bidding_End_to_End.pptx render Uplift_Bidding_End_to_End.pdf` from that folder).

#### Output artifacts

| Folder | Contents |
|---|---|
| `output/data` | `train/val/test.parquet`, `dataset_summary.json` (ground-truth `quadrant`, `p0_true`, `tau_true` are for evaluation only) |
| `output/trained_models` | `x_learner_cuda.joblib`, `dr_learner_cuda.joblib` (+ XGBoost JSON boosters), `dragonnet_cuda.pt`, `calibrator*.joblib`, `baseline_organic_pcvr.joblib`, `model_registry.json` |
| `output/feature_visualizations` | quadrant scatter, distributions, SMD love plot, correlation heatmap |
| `output/plots` | training curves, Qini, decile calibration, policy comparison, feature importance |
| `output/metrics` | `model_comparison.json`, `decile_calibration_table.csv`, `policy_simulation_report.json`, `flow_report.json` |
| `output/logs` | `pipeline.log`, `training_history.jsonl`, `api_requests.jsonl` |
| `output/screenshots` | Playwright captures of Swagger, the 5 UI tabs and the 5 end-to-end flows |

#### Results (default config, seed 42, 120k rows)

| Model | Qini coef. | AUUC | Uplift@10% | ECE raw → calibrated |
|---|---|---|---|---|
| GPU X-Learner | 0.00772 | 0.02060 | 0.106 | 0.033 → 0.012 |
| GPU DR-Learner | 0.00657 | 0.01946 | 0.074 | 0.024 → 0.014 |
| CUDA DragonNet | 0.00626 | 0.01914 | 0.088 | 0.023 → 0.018 |

All three beat random targeting. The serving model is chosen by **validation** Qini (DragonNet here, which also has the best correlation with true τ, 0.71); on this particular test split the X-Learner scores slightly higher, which is within sampling noise at 15% control.

Counterfactual replay at a $10,000 budget (first-price auctions, ground-truth τ; traffic fixed, λ paced to the same budget when possible):

| Policy | Spend | Incremental conv. | iROAS | % spend on Sure Things |
|---|---|---|---|---|
| Standard pCVR | $10,000 | 445.5 | 1.36 | 28.0% |
| Raw Uplift | $7,387 | 479.3 | 1.99 | 18.3% |
| Quadrant-Aware Calibrated | $3,729 | 445.5 | 3.65 | 7.1% |

The quadrant-aware bidder matches the pCVR bidder's incremental conversions with ~63% less spend (it cannot spend the full budget because shaded bids are capped near the clearing price). Predicted-vs-true quadrant accuracy is ~81%.

Caveats: data is synthetic, so absolute numbers say nothing about a real account; the incremental effects in the replay use the simulator's ground truth, and thresholds (`p0_sure`, `tau_min`, `tau_sure`, `tau_block`) were tuned on the validation split.

#### Visuals

![Quadrants](Incrementality-Driven_%20Uplift_Bidding/output/feature_visualizations/quadrant_ground_truth_scatter.png)
![Distributions](Incrementality-Driven_%20Uplift_Bidding/output/feature_visualizations/feature_distributions_by_quadrant.png)
![Balance](Incrementality-Driven_%20Uplift_Bidding/output/feature_visualizations/treatment_control_balance_smd.png)
![Correlation](Incrementality-Driven_%20Uplift_Bidding/output/feature_visualizations/feature_correlation_heatmap.png)

![Training](Incrementality-Driven_%20Uplift_Bidding/output/plots/dragonnet_training_curves.png)
![Qini](Incrementality-Driven_%20Uplift_Bidding/output/plots/qini_uplift_curves.png)
![Deciles](Incrementality-Driven_%20Uplift_Bidding/output/plots/decile_calibration_bar.png)
![Policy](Incrementality-Driven_%20Uplift_Bidding/output/plots/policy_iroas_spend_waste.png)
![Importance](Incrementality-Driven_%20Uplift_Bidding/output/plots/xgb_uplift_feature_importance.png)

##### Screenshots

![Swagger](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/01_swagger_api_docs.png)
![Overview](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/02_tab1_overview.png)
![Features](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/03_tab2_feature_viz.png)
![Qini tab](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/04_tab3_qini_eval.png)
![Live bidder](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/05_tab4_live_bidder.png)
![Policy simulator](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/06_tab5_policy_sim.png)

End-to-end flow tab (one screenshot per flow):

![Flow A](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/07_tab6_flow_A_persuadable_bid.png)
![Flow B](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/07_tab6_flow_B_sure_thing_suppress.png)
![Flow C](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/07_tab6_flow_C_sleeping_dog_block.png)
![Flow D](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/07_tab6_flow_D_lost_cause_no_bid.png)
![Flow E](Incrementality-Driven_%20Uplift_Bidding/output/screenshots/07_tab6_flow_E_ghost_holdout.png)


---

## 7. Budget Pacing & Portfolio Bid Optimization

*Folder: [`Budget-Pacing_and_Portfolio-Bid-Optimization`](Budget-Pacing_and_Portfolio-Bid-Optimization/)*

### Cross-Channel Budget Pacing & Portfolio Bid Optimization

GPU-accelerated (PyTorch/CUDA + XGBoost-CUDA) system with two control layers:

* **Macro** – allocate a daily budget across 500+ campaigns / 3 channels (Paid Search, Paid Social, Hospitality/Travel Metasearch) by equalising marginal ROAS on fitted diminishing-returns curves.
* **Micro** – a Soft-Actor-Critic agent paces spend through the day (96 × 15 min) inside production guardrails (slew clamp, hard circuit breaker, 3σ-CPC PID fallback).

Everything is synthetic data, so absolute numbers only describe this simulator, not a real ad account.

#### 1. Problem formulation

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

#### 2. Architecture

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

##### Implementation notes (deviations / things worth knowing)

* **SAC is residual on top of PID.** A plain SAC (action = α directly) trained from scratch was *worse* than the PID baseline after several thousand iterations. The agent now outputs `a ∈ [-1,1]` and the multiplier is `α = α_pid · exp(0.5·a)`, clipped to `[0.2, 2.0]`. The state is the five specified features plus previous α, live/forecast CPC ratio, forecast pacing pressure, a time phase, and log α_pid.
* **Trained inside the guardrails.** The SAC agent is trained with the same CPC-fallback / breaker / slew layer it runs under in production, with 30 % of training episodes containing a randomised long CPC spike. Training with the guardrails off, then evaluating with them on, lost 1-1.6 % to PID.
* **Training reward uses click-time attributed value** (delay-free credit assignment). **Reported metrics use realised value**, with conversions delayed 8 steps and flushed at day end. With the delayed value as the training reward, SAC did not beat PID.
* **The PID baseline is cost-aware** (`pid.cpc_power=1`: α is scaled by `(live CPC/forecast CPC)^-1`). A naive PID that chases the spend target during a CPC surge was a weak baseline and also a bad fallback, so SAC's reported lift is against the stronger controller.
* **Dual solver speed.** The outer λ search evaluates a 64-point log-grid in parallel and refines it; on CUDA the coarse search runs in fp32 (consumer GPUs have weak FP64) and is polished in fp64 so `ΣC ≤ B` holds exactly. Timings are tens-to-hundreds of milliseconds (table below), not microseconds.
* The curve fitter's `mROAS` MAPE vs ground truth is ~10 %, much higher than revenue (3 %) / cost (1.5 %) – derivatives are the harder quantity to recover.
* Synthetic ground truth is generated from the same Hill/power-law families that are fitted, so fit quality here is optimistic relative to real data.

#### 3. Setup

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

#### 4. API (curl)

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

#### 5. Results (from `output/metrics/*.json`; 510 campaigns, 2048 held-out episodes)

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

#### 6. End-to-end flows (5 flows × 2 campaigns)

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

#### 7. Artifacts

Plots: [evaluation](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/evaluation_comparison.png) · [cumulative spend](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/cumulative_spend_trajectories.png) · [portfolio](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/portfolio_optimization.png) · [response curves](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/response_curves.png) · [forecasts](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/forecast_comparison.png) · [ideal spend S*](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/ideal_spend_trajectory.png) · [SAC training](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/sac_training_curves.png) · [EDA diurnal](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/eda_diurnal.png)

![evaluation](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/evaluation_comparison.png)
![portfolio](Budget-Pacing_and_Portfolio-Bid-Optimization/output/plots/portfolio_optimization.png)

Screenshots (Playwright, headless; regenerate with `python tests/verify_playwright.py`): [Swagger](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/01_swagger_overview.png) · [Swagger pacing/step executed](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/02_swagger_pacing_step_executed.png) · [Tab 1](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/03_streamlit_tab1_overview.png) · [Tab 2](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/04_streamlit_tab2_curves.png) · [Tab 3](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/05_streamlit_tab3_optimizer.png) · [Tab 4](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/06_streamlit_tab4_pacing_baseline.png) · [Tab 4 CPC spike](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/07_streamlit_tab4_pacing_cpc_spike.png) · [Tab 5](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/08_streamlit_tab5_api_playground.png) · **Tab 6 flows:** [A steady](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/09_streamlit_tab6_flow_A_steady.png) · [B CPC spike](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/10_streamlit_tab6_flow_B_cpc_spike.png) · [C tight budget](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/11_streamlit_tab6_flow_C_tight_budget.png) · [D budget shock](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/12_streamlit_tab6_flow_D_budget_shock.png) · [E breaker probes](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/13_streamlit_tab6_flow_E_breaker_probes.png) · [overall metrics](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/14_streamlit_tab6_overall_metrics.png)

![tab4](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/07_streamlit_tab4_pacing_cpc_spike.png)
![flow B](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/10_streamlit_tab6_flow_B_cpc_spike.png)
![flow E](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/13_streamlit_tab6_flow_E_breaker_probes.png)
![overall](Budget-Pacing_and_Portfolio-Bid-Optimization/output/screenshots/14_streamlit_tab6_overall_metrics.png)

Metrics JSON: `output/metrics/{pipeline_metrics,evaluation_report,sac_training_curve}.json`. Checkpoints: `output/models/`. Logs: `output/logs/`.

#### 8. Layout

```
config/settings.yaml     all hyperparameters, guardrails, ports
src/utils/               device/seed/VRAM, logging, shared inference runtime (API + UI)
src/data/                synthetic generator
src/models/              response_curves, traffic_forecaster, portfolio_solver, auction_env, rl_pacing_agent, evaluator, flows
src/api/app.py           Flask + Flasgger        src/ui/streamlit_app.py   6-tab UI (Tab 6 = end-to-end flows)
tests/                   test_solver_and_rl.py, verify_playwright.py
run_e2e_pipeline.py      one-command pipeline
```


---

## 8. Inventory- & Capacity-Aware Bidding

*Folder: [`Inventory_and_Capacity-Aware_Bidding`](Inventory_and_Capacity-Aware_Bidding/)*

### GPU-Accelerated Inventory- & Capacity-Aware Bidding Engine

Static ROAS bidding assumes every conversion is worth its margin. For **perishable supply** (hotel rooms, expiring stock) and **price-contested auctions** (metasearch / Shopping) that is wrong in three ways:

1. it pays for clicks on inventory that **would sell out organically** (the paid sale just displaces a free one),
2. it under-bids on **distressed, expiring capacity** that really needs the sale,
3. it keeps bidding when a competitor **undercuts our price**, where conversion collapses.

This repo prices all three with a **shadow-price-adjusted expected net margin**:

```
Bid_CPC(i,t) = pCVR(p_self, p_comp, inv_t) · ( V_i,t − λ_t(inv_t) ) · ψ(parity_i,t)        Bid_imp = pCTR · Bid_CPC
```

Everything (PyTorch nets, vectorised Negative-Binomial survival solver, XGBoost) runs on CUDA and falls back to CPU automatically.

**Contents:** [Architecture](#architecture) · [Math](#mathematical-formulation) · [Run](#run) · [Results](#results-held-out-last-18-dates-regenerate-with-run_e2e_pipelinepy) · [Flows](#end-to-end-flows-5-flows--2-examples) · [Architecture in depth](#architecture-in-depth) · [Stages & flows explained](#stages-and-flows-explained) · [Parameters](#parameters-explained) · [Model comparison](#model-comparison) · [Metrics glossary](#metrics-glossary) · [Layout](#layout). A 66-slide walkthrough (PPTX + PDF) is in `presentation/`.

#### Architecture

```mermaid
flowchart LR
  G[synthetic_generator<br/>200 items x 90 dates, 54k auctions] --> D[(output/data)]
  D --> S[demand_shadow_price<br/>NB demand net + GPU sell-out solver]
  D --> X[parity_pcvr_xgb<br/>XGBoost CUDA pCTR / pCVR]
  D --> M[monotonicity_net<br/>sign-constrained pCVR NN]
  S & X & M --> B[capacity_bidder<br/>lambda, psi, guardrails, GPU batch + 1ms single]
  B --> API[Flask API + Swagger<br/>/api/v1/bid/*, webhook]
  B --> UI[Streamlit 6-tab command center<br/>incl. end-to-end flows]
  B --> E[counterfactual_sim<br/>3 policies] --> P[plotting -> output/plots]
  API <-- inventory-alert webhook --> O[(override store / circuit breaker)]
  O --> B
```

#### Mathematical formulation

* **Organic demand to expiry** `D ~ NB(μ, α)`, `Var = μ + αμ²`; `(μ, α)` from a PyTorch MLP trained by NB negative log-likelihood. `μ` is parameterised as `forecast · exp(correction)`.
* **Sell-out probability** (exact, GPU, float64 log-space PMF sum): `P_sell = P(D ≥ remaining − safety_stock)`.
* **Shadow price** `λ = P_sell · E[V_organic]`, with `E[V_organic] = V_inc` (incrementality-adjusted unit margin `V_inc = margin·(1−ρ)`, ρ=20 % direct-booking cannibalisation). Hence **incremental margin `V_inc − λ = V_inc(1 − P_sell) → 0`** as capacity fills.
* **EMSRa-style protection level** `y* = min{y : P(D ≥ y) ≤ r}` (`protection_level`, used as a cross-check).
* **Parity**: `gap = (p_self − p_comp)/p_self`. `ψ(gap) = exp(−8·max(gap,0))`.
* **pCVR** = logit-blend of (a) XGBoost with `monotone_constraints` (gap ↓, leader ↑, rank ↓) and (b) a NN `logit = f_free(ctx) − Σ_k a_k·softplus(w_k·[gap, rank, 1−leader] + b_k)` with `a_k, w_k > 0` ⇒ **strictly decreasing in price disadvantage by construction**.
* **Guardrails** (priority order): `THROTTLE_CAPACITY_FULL` (remaining ≤ safety stock or `P_sell ≥ 0.85` or webhook override → zero-bid / −85 %), `SUPPRESS_PRICE_DISADVANTAGE` (gap > 3 % and expected profit/click below threshold), `BOOST_DISTRESSED_INVENTORY` (≤14 days, load < 60 %, at parity → +20…40 % capped at 90 % of incremental value), else `STANDARD_COMPETITIVE_BID`. Bid modifier is relative to the static ROAS bid.

#### Setup

```bash
pip install -r requirements.txt            # install the torch build matching your CUDA driver, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.is_available())"
playwright install chromium                # only for tests/verify_playwright.py
```
No GPU? Everything runs on CPU unchanged (`CUDA_VISIBLE_DEVICES="" pytest` passes).

#### Run

```bash
python run_e2e_pipeline.py                 # data -> train -> backtest -> plots -> flows (~9 s on an RTX 3090); --quick for a smoke run
python -m src.evaluation.flows             # rebuild only the end-to-end flow report
python -m src.api.app                      # API on :5055, Swagger at /apidocs
streamlit run src/ui/streamlit_app.py --server.port 8515
pytest                                     # 27 tests
python tests/verify_playwright.py          # headless browser check + screenshots
```

##### API examples
```bash
curl -s localhost:5055/health
curl -s -X POST localhost:5055/api/v1/bid/single -H 'Content-Type: application/json' -d '{
  "item_id": 7, "vertical": "hospitality_room", "total_capacity": 100, "remaining_units": 40,
  "days_to_expiration": 12, "organic_demand_forecast": 25, "unit_net_margin": 80,
  "self_price": 200, "lowest_competitor_price": 198, "second_lowest_price": 205}'
curl -s -X POST localhost:5055/api/v1/bid/batch -H 'Content-Type: application/json' -d '{"items":[{"item_id":1,"total_capacity":100,"remaining_units":30,"days_to_expiration":9,"organic_demand_forecast":18,"unit_net_margin":60,"self_price":150,"lowest_competitor_price":149}]}'
curl -s -X POST localhost:5055/api/v1/webhook/inventory-alert -H 'Content-Type: application/json' -d '{"item_id":7,"event_type":"stockout"}'   # or group_booking + units, restock
curl -s "localhost:5055/api/v1/flows?id=B&series=true"      # end-to-end flow report (A-E; omit id for all; rebuild=true recomputes)
curl -s localhost:5055/api/v1/metrics/summary ; curl -s localhost:5055/metrics
```

#### Results (held-out last 18 dates; regenerate with `run_e2e_pipeline.py`)

Model quality (validation): pCTR AUC 0.683 / ECE 0.008; pCVR|click XGBoost AUC 0.725 / ECE 0.008, monotone NN AUC 0.731 / ECE 0.016; sell-out AUC 0.84.
Serving: single item **p50 1.6 ms / p95 2.9 ms**; **50,000 items in 0.13 s** on the RTX 3090.

Counterfactual replay, expected-value estimator (a bid wins if it ≥ the logged clearing CPC):

| Policy | Won | Spend | Total net margin | **Incremental net margin** | **Wasted spend** | RevPAM (incr.) |
|---|---|---|---|---|---|---|
| Static ROAS | 64 % | $286.8k | $307.3k | −$3.0k | $147.4k | −0.00 |
| Heuristic rules | 43 % | $242.6k | **$344.9k** | $42.8k | $102.2k | 0.06 |
| **GPU capacity-aware** | 21 % | $146.9k | $313.8k | **$137.6k** | **$30.9k** | 0.19 |

Capacity-aware vs static: **+$140.6k incremental net margin, −79 % wasted spend, −49 % spend**. Honest caveats: (i) the heuristic bidder has the highest *total* (non-incremental) margin here — the capacity-aware policy wins on incremental margin because it stops paying for sales that would have happened anyway; (ii) all data is synthetic and the incrementality / cannibalisation mechanism is part of the simulator, so absolute dollars are illustrative; (iii) the distressed-clearance rate is low and similar across policies (~1 %) — the boost action covers only ~3 % of auctions. Realized-outcome replay (sampled binary outcomes) is saved alongside in `output/metrics/backtest.json`.

![policy comparison](Inventory_and_Capacity-Aware_Bidding/output/plots/policy_comparison_net_margin.png)
![shadow price surface](Inventory_and_Capacity-Aware_Bidding/output/plots/shadow_price_surface.png)
![parity curve](Inventory_and_Capacity-Aware_Bidding/output/plots/price_parity_pcvr_curve.png)
![bid multiplier heatmap](Inventory_and_Capacity-Aware_Bidding/output/plots/bid_multiplier_heatmap.png)
![calibration](Inventory_and_Capacity-Aware_Bidding/output/plots/calibration_curves.png)

##### UI / API screenshots (Playwright, headless Chromium)
`output/screenshots/swagger_apidocs.png`, `streamlit_tab1_live_bid_parity.png`, `streamlit_tab2_elasticity_load_factor.png`, `streamlit_tab3_parity_matrix.png`, `streamlit_tab4_batch_circuit_breaker.png`, `streamlit_tab4_after_webhook.png`, `streamlit_tab5_backtest_diagnostics.png`, **Tab 6 end-to-end flows:** `streamlit_tab6_flows_overview.png`, `streamlit_tab6_flow_A_throttle.png`, `..._B_boost.png`, `..._C_suppress.png`, `..._D_standard.png`, `..._E_live_breaker.png`, `streamlit_tab6_overall_metrics.png`

![tab1](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab1_live_bid_parity.png)

#### End-to-end flows (5 flows × 2 examples)

Every example runs the full chain and records metrics + pass/fail checks at each stage (`python -m src.evaluation.flows` → `output/metrics/flows_report.json`; also run by the pipeline; API `GET /api/v1/flows?id=A&series=true`; UI **Tab 6**).

| Stage | What is measured |
|---|---|
| S1 Inventory & price state | the real held-out auction (item, date, load, days out, price gap, rank, margin) |
| S2 Organic demand & shadow price | NB μ/α, P(sell-out) vs realized flag & true probability, λ, incremental margin; segment calibration gap & Brier |
| S3 Parity-aware pCVR | XGBoost / monotone-NN / blended pCVR vs ground truth, ψ(parity), strict-monotone check over −10…+15 % gap, segment MAE |
| S4 Bid & guardrail action | action vs expected, CPC, static ROAS bid, modifier %, expected profit/click, segment guardrail hit-rate |
| S5 Auction replay outcome | Static ROAS vs Heuristic vs Capacity-aware on the flow's held-out auctions: incremental margin, wasted spend, spend, units cleared |

Flows A–D are replayed on held-out **test** auctions; the two examples of each flow are the hospitality and e-commerce halves of the flow's segment (a representative real auction near the segment median is traced stage by stage). Flow E drives the live circuit-breaker override store.

| Flow | Scenario / expected action | Example 1 | Example 2 |
|---|---|---|---|
| **A** | Near-full, strong organic demand → `THROTTLE_CAPACITY_FULL` | Hospitality · item 144 · 16d out | Ecommerce · item 60 · 9d out |
| **B** | Distressed expiring inventory at parity → `BOOST_DISTRESSED_INVENTORY` | Hospitality · item 35 · 4d out | Ecommerce · item 151 · 2d out |
| **C** | Undercut by a competitor (price disadvantage) → `SUPPRESS_PRICE_DISADVANTAGE` | Hospitality · item 69 · 3d out | Ecommerce · item 180 · 28d out |
| **D** | Healthy mid-curve, competitive price → `STANDARD_COMPETITIVE_BID` | Hospitality · item 32 · 51d out | Ecommerce · item 0 · 53d out |
| **E** | Live inventory alert · circuit breaker → `THROTTLE_CAPACITY_FULL` | Hospitality · group_booking: -172 units | Ecommerce · stockout |

##### Per-flow metrics (pooled over both examples)

| Flow | Segment auctions | Guardrail hit-rate | pCVR MAE | Sell-out calib. gap | Δ incremental margin vs Static | Wasted spend vs Static | Spend vs Static | Checks |
|---|---|---|---|---|---|---|---|---|
| A | 1,555 | 87% | 0.0140 | 0.008 | $37,421 | -100% | -100% | 20/20 |
| B | 337 | 100% | 0.0228 | 0.039 | $8,987 | +64% | +49% | 20/20 |
| C | 1,783 | 100% | 0.0070 | 0.058 | $16,709 | -100% | -100% | 19/20 |
| D | 1,329 | 100% | 0.0125 | 0.054 | $8,147 | -50% | -29% | 19/20 |
| E | live probes | 2/2 events throttled | – | – | – | – | – | 14/14 |

##### Per-example stage metrics (key values)

| Flow · example | S2 P(sell-out) pred / true | S2 λ | S3 adj. pCVR vs true | S4 action · CPC vs static (mod.) | S5 Δ incr. margin vs Static | Checks |
|---|---|---|---|---|---|---|
| A1 · Hospitality · item 144 · 16d out | 0.98 / 0.88 | $50.40 | 0.007 vs 0.000 | THROTTLE · $0.00 vs $4.32 (-100%) | $33,388 | 10/10 |
| A2 · Ecommerce · item 60 · 9d out | 0.97 / 0.94 | $21.06 | 0.028 vs 0.027 | THROTTLE · $0.02 vs $2.56 (-99%) | $4,032 | 10/10 |
| B1 · Hospitality · item 35 · 4d out | 0.00 / 0.00 | $0.03 | 0.194 vs 0.231 | BOOST · $5.93 vs $3.40 (+74%) | $8,591 | 10/10 |
| B2 · Ecommerce · item 151 · 2d out | 0.00 / 0.00 | $0.00 | 0.165 vs 0.187 | BOOST · $3.80 vs $3.03 (+25%) | $396 | 10/10 |
| C1 · Hospitality · item 69 · 3d out | 0.00 / 0.00 | $0.01 | 0.009 vs 0.001 | SUPPRESS · $0.00 vs $5.16 (-100%) | $14,698 | 10/10 |
| C2 · Ecommerce · item 180 · 28d out | 0.60 / 0.45 | $7.35 | 0.007 vs 0.000 | SUPPRESS · $0.00 vs $1.88 (-100%) | $2,012 | 9/10 |
| D1 · Hospitality · item 32 · 51d out | 0.51 / 0.47 | $21.98 | 0.112 vs 0.109 | STANDARD · $2.40 vs $4.49 (-46%) | $7,573 | 9/10 |
| D2 · Ecommerce · item 0 · 53d out | 0.28 / 0.14 | $1.96 | 0.073 vs 0.087 | STANDARD · $0.36 vs $0.75 (-52%) | $574 | 10/10 |
| E1 · Hospitality · group_booking: -172 units | 0.38 → 1.00 | $25.15 → $66.96 | unchanged | STANDARD → THROTTLE → STANDARD ($2.70 → $0.00 → $2.70) | $2.70 CPC avoided per click | 7/7 |
| E2 · Ecommerce · stockout | 0.27 → 0.27 | $1.72 → $1.72 | unchanged | STANDARD → THROTTLE → STANDARD ($0.16 → $0.00 → $0.16) | $0.16 CPC avoided per click | 7/7 |

##### Overall metrics

* **Stage checks passed: 92/94** — by stage: S1 10/10, S2 16/18, S3 26/26, S4 20/20, S5 20/20.
* Full held-out test (10,800 auctions): capacity-aware vs Static ROAS **+$140,645** incremental net margin, **−79%** wasted spend, -49% spend.
* Flows A–D pooled (5,004 auctions): incremental net margin $60,105 (capacity-aware) vs $-11,159 (Static ROAS).
* Mean guardrail hit-rate 97% · mean pCVR MAE 0.0141 · mean sell-out calibration gap 0.040 · single-item p50 2.91 ms.
* **Checks that fail (reported, not hidden):** flow C (Ecommerce · item 180 · 28d out) S2 Organic demand & shadow price — sell-out probability in the flow's expected regime `P_sell=0.60 (<0.50)`; flow D (Hospitality · item 32 · 51d out) S2 Organic demand & shadow price — sell-out probability in the flow's expected regime `P_sell=0.51 (<0.50)`. Both are the demand model predicting a sell-out probability slightly above the flow's 0.5 regime boundary for one representative auction; the segment-level calibration checks pass.
* Flow B deliberately **spends more** than Static ROAS (boost trades spend for clearance); its S5 check is therefore *incremental units cleared ≥ Static*, not wasted spend.

![overall flow metrics](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab6_overall_metrics.png)

Flow screenshots: [A throttle](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab6_flow_A_throttle.png) · [B boost](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab6_flow_B_boost.png) · [C suppress](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab6_flow_C_suppress.png) · [D standard](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab6_flow_D_standard.png) · [E live breaker](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab6_flow_E_live_breaker.png) · [overall](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab6_overall_metrics.png)

![flow A](Inventory_and_Capacity-Aware_Bidding/output/screenshots/streamlit_tab6_flow_A_throttle.png)

#### Architecture in depth

The system has **four layers**. Each layer has one job and communicates through plain arrays/dicts, so the same maths serves a single request, a 50k-item batch, the backtest and the flow report.

| Layer | Modules | Responsibility |
|---|---|---|
| 1 Data | `src/data/synthetic_generator.py` | 54,000 auction rows (200 items × 90 expiration dates × 3). Contains the *observable* features and the *hidden truth* (`true_pctr`, `true_pcvr`, `true_sellout_prob`, `true_mu`, `true_alpha`) used only for evaluation. Split by date: train / validation / test = 34,800 / 8,400 / 10,800 rows. |
| 2 Models | `src/models/*` | NB demand net (μ, α), XGBoost pCTR and pCVR (CUDA), monotone-constrained pCVR NN, plus the exact NB survival solver. |
| 3 Decision | `src/optimizer/capacity_bidder.py` | One numpy/tensor core: `prepare` → `feature_matrix` → λ, ψ, CPC, guardrail action. Wrapped by `score_single` (CPU, ~2 ms) and `score_batch` (GPU, 50k in ≈0.1 s). Holds the thread-safe `OverrideStore` (circuit breaker). |
| 4 Delivery & proof | `src/api`, `src/ui`, `src/evaluation`, `tests/` | Flask + Swagger API, 6-tab Streamlit app, counterfactual replay, 5-flow report, model comparison, pytest and Playwright checks. |

##### Request path (one auction)

```mermaid
sequenceDiagram
  participant C as Caller (API / UI / replay)
  participant O as OverrideStore
  participant D as NB demand net
  participant S as Survival solver
  participant P as pCVR XGB + NN
  participant G as Guardrails
  C->>O: item_id
  O-->>C: override? (stockout / reduced units)
  C->>D: capacity, remaining, days, load, forecast
  D-->>C: mu, alpha
  C->>S: mu, alpha, remaining - safety
  S-->>C: P_sell, lambda = P_sell * V_inc
  C->>P: gap, rank, leader, load, days, stock
  P-->>C: adj_pcvr (logit blend)
  C->>G: CPC candidate, P_sell, gap, days, load
  G-->>C: action + optimal_cpc + modifier vs Static ROAS
```

##### Design decisions

* **One shared core** – single, batch, replay and flows call the same code, so they cannot drift (tested: single and batch agree on action and CPC).
* **Monotonicity by construction** – XGBoost `monotone_constraints` plus sign-constrained NN weights, blended in logit space; strictness is *tested*, not hoped for.
* **Exact, not approximate, scarcity** – the sell-out probability is a log-space PMF sum in float64, chunked on the GPU; `protection_level` (EMSRa-style) is a cross-check.
* **Guardrails bound the models** – a hard throttle, a suppress rule and a 90 % value cap limit the damage of any prediction error.
* **Honest evaluation** – the replay reports an *expected* estimator (true probabilities, low variance, headline) and a *realized* one (sampled outcomes), and flow checks that fail are published.
* **Graceful degradation** – CUDA is used when present, otherwise CPU with identical results; the single-item path is CPU on purpose (GPU launch overhead exceeds the maths).

#### Stages and flows explained

The flow framework turns "does it work?" into five checkable questions that every example answers in order.

| Stage | Question it answers | Main inputs → outputs | Example checks |
|---|---|---|---|
| **S1** Inventory & price state | What does this auction look like? | held-out row → load factor, days to expiry, price gap, rank, margin | example belongs to its flow's segment |
| **S2** Organic demand & shadow price | How likely is the stock to sell out without us, and what is a sale worth? | NB net → μ, α → `P_sell` → λ, incremental margin | `P_sell` within the flow's regime and \|pred − true\| < 0.15; segment calibration gap |
| **S3** Parity-aware pCVR | How likely is a click to convert at this price gap? | XGB / NN / blend vs truth, ψ | strictly decreasing over −10…+15 % gap, CPC never rises, MAE < 0.04 |
| **S4** Bid & guardrail action | What do we bid and why? | candidate CPC, λ, ψ → action, CPC, modifier vs Static | action equals the expected one; segment hit-rate ≥ 50 % |
| **S5** Auction replay outcome | Did it pay off vs Static ROAS and Heuristic? | policy replay on the flow's held-out auctions | incremental margin ≥ Static; wasted spend ≤ Static (B: units cleared ≥ Static) |

| Flow | Business situation | Why the engine acts this way | Segment rule on the test set |
|---|---|---|---|
| **A** Throttle | Stock almost full, strong organic demand | a paid sale only displaces a free one: λ ≈ V_inc so the incremental value is ≈ 0 | true sell-out probability ≥ 0.85 |
| **B** Boost | ≤ 14 days left, load < 60 %, at parity | the unit perishes unless we win the click; λ ≈ 0, bid up to +20–40 % (cap 90 % of value) | days ≤ 14, load < 0.6, gap ≤ 0.5 %, sell-out prob < 0.5 |
| **C** Suppress | > 3–5 % above the cheapest competitor | conversion collapses, expected profit per click < threshold: stand down | gap > 5 %, sell-out prob < 0.5 |
| **D** Standard | Healthy mid-curve, near parity | no rule fires: shadow-price-adjusted CPC is the bid | −5 % ≤ gap ≤ 0, days > 14, sell-out prob < 0.5 |
| **E** Live breaker | Ops alert mid-day (group booking, stockout) | webhook writes an override; next request is throttled; restock clears it | three probes per example: on-plan → event → restock |

**How examples are chosen:** flows A–D split their held-out segment into hospitality and e-commerce halves; the traced auction is the one nearest the half's median load/days/gap, so it is representative, not cherry-picked. Flow E uses reserved item ids ≥ 10⁹, and the flow asserts that no override is left behind.

#### Parameters explained

All values live in `config/settings.yaml` (bidder / economics / models) and are read by every module, so the README, tests, API and deck stay consistent.

##### Business and guardrail parameters

| Parameter | Value | Meaning | Effect when you raise it |
|---|---|---|---|
| `safety_stock_frac` / `min_safety_stock` | 0.05 / 1 | units held back from paid sales (share of capacity, at least N) | throttle earlier; less overselling risk |
| `sellout_throttle_prob` | 0.85 | P(sell-out) at which the bid is cut | throttle later (more paid spend on scarce stock) |
| `throttle_modifier` | -0.85 | bid change applied when throttled by probability (hard stock-out = zero bid) | closer to 0 = a softer throttle |
| `max_parity_loss_pct` | 0.03 | price gap above which suppress is considered | tolerate a bigger price disadvantage |
| `min_profit_threshold` | $0.02 | expected profit per click below which a disadvantaged bid is suppressed | suppress more often |
| `distressed_days` | 14 | days to expiry within which stock counts as distressed | boost window gets longer |
| `target_load_factor` | 0.6 | load below which distressed stock is boosted | boost applies to fuller inventory |
| `boost_min` / `boost_max` | 0.2 / 0.4 | urgency multiplier range (+20 % to +40 %) | more aggressive clearance |
| `parity_tolerance_pct` | 0.005 | gap counted as "at parity" for boosting | boost allowed with a slightly higher price |
| `target_roas` | 4.0 | Static ROAS divisor: static bid = item CVR × price ÷ target | lower baseline bids |
| `max_cpc_frac_of_margin` | 0.9 | cap: CPC ≤ this × pCVR × V_inc | less safety margin on boosted bids |
| `base_cannibalization` (ρ) | 0.2 | share of paid conversions that would have booked directly anyway; V_inc = margin × (1 − ρ) | paid clicks look less valuable |
| `parity_decay` (k) | 8.0 | steepness of ψ = exp(−k·max(gap, 0)) | bids shrink faster as we get pricier |
| `organic_value_ratio` | 1.0 | value of the organic sale we would give up, relative to V_inc | λ rises, incremental margin falls |
| `market_cpc_frac` / `static_pcvr` | 0.05 / 0.075 | simulator clearing-CPC share of margin and the prior CVR of the static bidder | synthetic-market realism |

##### Model and data parameters

| Group | Parameter | Value | Meaning |
|---|---|---|---|
| `shadow` | `epochs` | 40 | training epochs of the NB demand net |
| `shadow` | `batch_size` | 4096 | mini-batch size |
| `shadow` | `lr` | 0.002 | AdamW learning rate |
| `shadow` | `hidden` | 64 | MLP width |
| `shadow` | `max_demand_support` | 400 | upper bound of the NB PMF sum |
| `xgb` | `n_estimators` | 300 | trees (early stopping picks the best iteration) |
| `xgb` | `max_depth` | 5 | tree depth |
| `xgb` | `learning_rate` | 0.08 | shrinkage |
| `monotone_net` | `epochs` | 80 | training epochs of the monotone NN |
| `monotone_net` | `lr` | 0.005 | learning rate |
| `monotone_net` | `hidden` | 48 | width of the free MLP part |
| `data` | `n_items` | 200 | items (≈ 60 % hospitality / 40 % e-commerce) |
| `data` | `n_days` | 90 | expiration dates per item |
| `data` | `rows_per_item_day` | 3 | auction rows per item-date |
| `data` | `test_frac_days` | 0.2 | share of last dates held out for test |
| `data` | `val_frac_days` | 0.15 | share of dates used for validation |

##### Quantities in the formulas

| Symbol / field | Meaning |
|---|---|
| `V` / `unit_net_margin` | revenue minus cost of one unit before ad cost |
| `V_inc` | incrementality-adjusted margin `V·(1−ρ)` |
| `μ`, `α` | mean and over-dispersion of organic demand to expiry (NB: Var = μ + αμ²) |
| `P_sell` | probability organic demand covers all remaining units minus safety stock |
| `λ` | shadow price = `P_sell · V_inc · organic_value_ratio`; the opportunity cost of a paid sale |
| `gap` / `price_gap_pct` | (own − lowest competitor) / own; positive = we are pricier |
| `ψ` | parity shading factor in (0, 1] |
| `adj_pcvr` | blended, parity-aware conversion probability per click |
| `optimal_cpc` | `min(pCVR·(V_inc−λ)·ψ, 0.9·pCVR·V_inc)` before guardrail overrides |
| `bid_modifier_pct` | optimal CPC relative to the Static ROAS bid |
| `load_factor` | 1 − remaining / capacity |

#### Model comparison

Every model is scored on the same held-out test set and on the held-out segment of each flow (`src/evaluation/model_flow_comparison.py` → `output/metrics/model_flow_comparison.json`).

##### Models at a glance

| # | Model | Role | Framework · device | Validation metrics |
|---|---|---|---|---|
| 1 | NB demand net | μ, α of organic demand | PyTorch MLP · GPU | NB-NLL 5.39, sell-out AUC 0.840, Brier 0.162 |
| 2 | XGBoost pCTR | click probability | XGBoost hist · CUDA | AUC 0.683, LogLoss 0.369, ECE 0.008 |
| 3 | XGBoost pCVR | conversion given click, monotone in gap | XGBoost hist · CUDA | AUC 0.725, LogLoss 0.320, ECE 0.008 |
| 4 | Monotone NN pCVR | strictly decreasing in gap | PyTorch · GPU | AUC 0.731, LogLoss 0.319, ECE 0.016 |
| 5 | **Blended pCVR (production)** | logit average of 3 and 4 | no extra weights | best MAE overall (below) |
| – | Static item-mean, Heuristic rules | baselines | numpy | – |

##### pCVR models × flows – MAE vs ground-truth conversion probability (lower is better)

| Segment (rows) | Static item-mean | XGBoost | Monotone NN | Blended (production) | Best |
|---|---|---|---|---|---|
| A near-full (1,555) | 0.0851 | 0.0195 | 0.0211 | **0.0140** | Blended |
| B distressed (337) | 0.0828 | 0.0257 | 0.0301 | **0.0228** | Blended |
| C undercut (1,783) | 0.1123 | 0.0115 | **0.0049** | 0.0070 | Monotone NN |
| D standard (1,329) | 0.0477 | 0.0173 | 0.0132 | **0.0125** | Blended |
| All test (10,800) | 0.0796 | 0.0173 | 0.0190 | **0.0148** | Blended |

##### pCVR detail on the full test set

| Model | MAE vs truth | Bias | LogLoss (clicked) | AUC (clicked) | Strictly ↓ in gap* | Non-increasing in gap* |
|---|---|---|---|---|---|---|
| Static item-mean | 0.0796 | +0.0339 | 0.4360 | 0.4799 | n/a | n/a |
| XGBoost | 0.0173 | +0.0040 | 0.3250 | 0.6902 | 0% | 100% |
| Monotone NN | 0.0190 | +0.0047 | 0.3225 | 0.7081 | 100% | 100% |
| Blended (production) | 0.0148 | +0.0027 | 0.3211 | 0.7060 | 100% | 100% |

\* share of sampled in-stock test contexts where pCVR decreases with the price gap (sold-out rows are forced to 0 and excluded from the strict test).

##### Demand / sell-out models × flows

| Segment | NB demand MAE | Poisson MAE | NB sell-out Brier | Poisson Brier | NB P(sell) bias | Poisson bias |
|---|---|---|---|---|---|---|
| A near-full | 80.58 | 82.19 | **0.050** | 0.055 | -0.008 | +0.049 |
| B distressed | 26.77 | 26.81 | **0.084** | 0.113 | +0.039 | +0.010 |
| C undercut | 52.80 | 53.02 | **0.149** | 0.182 | +0.058 | +0.007 |
| D standard | 56.92 | 57.03 | **0.161** | 0.194 | +0.054 | -0.000 |
| All test | 69.33 | 70.11 | **0.154** | 0.199 | +0.039 | +0.096 |

##### pCTR models (full test)

| Model | MAE vs truth | LogLoss | AUC |
|---|---|---|---|
| XGBoost (GPU) | 0.0142 | 0.3824 | 0.6832 |
| Constant (train mean) | 0.0692 | 0.4097 | – |

##### Bidding policies × flows (expected-value replay)

| Flow | Policy | Won | Spend | Incremental units | Incremental net margin | Wasted spend |
|---|---|---|---|---|---|---|
| A | Static ROAS | 54% | $40,781 | 57 | -$37,494 | $39,306 |
|  | Heuristic | 24% | $19,961 | 53 | -$16,838 | $18,546 |
|  | **Capacity-aware** | 0% | $156 | 1 | -$74 | $136 |
| B | Static ROAS | 65% | $14,598 | 621 | $24,616 | $1,178 |
|  | Heuristic | 68% | $15,526 | 658 | $25,974 | $1,179 |
|  | **Capacity-aware** | 88% | $21,725 | 892 | $33,603 | $1,926 |
| C | Static ROAS | 67% | $16,952 | 4 | -$16,709 | $16,952 |
|  | Heuristic | 0% | $0 | 0 | $0 | $0 |
|  | **Capacity-aware** | 0% | $0 | 0 | $0 | $0 |
| D | Static ROAS | 67% | $54,256 | 1,291 | $18,429 | $13,008 |
|  | Heuristic | 67% | $54,256 | 1,291 | $18,429 | $13,008 |
|  | **Capacity-aware** | 52% | $38,547 | 1,120 | $26,576 | $6,537 |

##### Scorecard

| Question | A | B | C | D | All test |
|---|---|---|---|---|---|
| Best pCVR error | Blended | Blended | Monotone NN | Blended | Blended |
| Best sell-out Brier | NB demand net | NB demand net | NB demand net | NB demand net | NB demand net |
| Best incremental margin | Capacity-aware | Capacity-aware | Heuristic | Capacity-aware | Capacity-aware |
| Lowest wasted spend | Capacity-aware | Static | Heuristic | Capacity-aware | Capacity-aware |
| Highest total net margin | Heuristic | Capacity-aware | Heuristic | Static | Heuristic |

**Reading it:** the blend is the best or near-best pCVR everywhere (the NN alone wins the steep undercut segment C); the NB net beats Poisson-on-forecast in every slice; capacity-aware wins on *incremental* margin, while the Heuristic bidder can show a higher *total* margin because it keeps winning cheap auctions that would have sold anyway. Both views are reported on purpose.

**Recommendation:** ship NB demand net + blended pCVR + capacity-aware optimizer; keep XGBoost alone for pCTR, and the NN alone for audits that need strict monotone what-if curves.

**Model structure & cost:** training 2.3 s (NB net) · 0.4 s (XGBoost) · 2.7 s (monotone NN); serving p50 2.64 ms single (CPU), 50k batch 78 ms (GPU).

#### Metrics glossary

| Metric | Meaning | Good when |
|---|---|---|
| MAE vs truth | mean absolute error between predicted and *true* probability (available because data is synthetic) | low |
| LogLoss / Brier | probabilistic accuracy of predictions against observed outcomes | low |
| ROC-AUC | ability to rank converters above non-converters | high (0.5 = random) |
| ECE | expected calibration error: gap between predicted and observed rates across deciles | low (< 0.02) |
| Sell-out Brier / calibration gap | accuracy of `P_sell` against the realized organic sell-out flag / true probability | low |
| Incremental net margin | paid conversions × margin × (1 − cannibalised) − spend | high |
| Wasted spend | spend on auctions that were sold out, uncompetitive or would have converted organically | low |
| Total net margin | margin on all paid conversions minus spend (includes sales that would have happened anyway) | context only |
| Distressed clearance | units sold in the distressed window per available unit | high |
| RevPAM | incremental net margin per available unit of capacity | high |
| Guardrail hit-rate | share of segment auctions where the action equals the flow's expected action | high (≥ 50 % required) |
| Stage checks | pass/fail assertions per stage (94 in total) | all pass |

#### Layout
```
config/settings.yaml          hyper-parameters, guardrail thresholds, GPU flags
src/utils                     gpu_utils (device, VRAM, seeding), logger (JSON logs)
src/data                      synthetic_generator (booking curve, NB demand, parity collapse, cannibalisation truth)
src/models                    demand_shadow_price, parity_pcvr_xgb, monotonicity_net
src/optimizer                 capacity_bidder (core + guardrails + override store), scenarios
src/evaluation                counterfactual_sim, plotting, flows (5 flows x 2 examples, stage/flow/overall metrics)
src/api/app.py                Flask + Flasgger     src/ui/streamlit_app.py   6-tab UI (Tab 6 = end-to-end flows)
src/evaluation/model_flow_comparison.py   model x flow comparison (pCVR, demand, pCTR, policies)
tests/                        test_models_and_bidder.py, verify_playwright.py
presentation/                 66-slide deck (PPTX + PDF), build scripts, assets
output/                       models, data, plots, metrics, screenshots, logs
```
Notes: webhook overrides live in process memory (single API worker); the Streamlit app scores in-process and also POSTs webhooks to the API when it is reachable.


---
