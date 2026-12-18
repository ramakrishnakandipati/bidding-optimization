# GPU-Accelerated Inventory- & Capacity-Aware Bidding Engine

Static ROAS bidding assumes every conversion is worth its margin. For **perishable supply** (hotel rooms, expiring stock) and **price-contested auctions** (metasearch / Shopping) that is wrong in three ways:

1. it pays for clicks on inventory that **would sell out organically** (the paid sale just displaces a free one),
2. it under-bids on **distressed, expiring capacity** that really needs the sale,
3. it keeps bidding when a competitor **undercuts our price**, where conversion collapses.

This repo prices all three with a **shadow-price-adjusted expected net margin**:

```
Bid_CPC(i,t) = pCVR(p_self, p_comp, inv_t) · ( V_i,t − λ_t(inv_t) ) · ψ(parity_i,t)        Bid_imp = pCTR · Bid_CPC
```

Everything (PyTorch nets, vectorised Negative-Binomial survival solver, XGBoost) runs on CUDA and falls back to CPU automatically.

## Architecture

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

## Mathematical formulation

* **Organic demand to expiry** `D ~ NB(μ, α)`, `Var = μ + αμ²`; `(μ, α)` from a PyTorch MLP trained by NB negative log-likelihood. `μ` is parameterised as `forecast · exp(correction)`.
* **Sell-out probability** (exact, GPU, float64 log-space PMF sum): `P_sell = P(D ≥ remaining − safety_stock)`.
* **Shadow price** `λ = P_sell · E[V_organic]`, with `E[V_organic] = V_inc` (incrementality-adjusted unit margin `V_inc = margin·(1−ρ)`, ρ=20 % direct-booking cannibalisation). Hence **incremental margin `V_inc − λ = V_inc(1 − P_sell) → 0`** as capacity fills.
* **EMSRa-style protection level** `y* = min{y : P(D ≥ y) ≤ r}` (`protection_level`, used as a cross-check).
* **Parity**: `gap = (p_self − p_comp)/p_self`. `ψ(gap) = exp(−8·max(gap,0))`.
* **pCVR** = logit-blend of (a) XGBoost with `monotone_constraints` (gap ↓, leader ↑, rank ↓) and (b) a NN `logit = f_free(ctx) − Σ_k a_k·softplus(w_k·[gap, rank, 1−leader] + b_k)` with `a_k, w_k > 0` ⇒ **strictly decreasing in price disadvantage by construction**.
* **Guardrails** (priority order): `THROTTLE_CAPACITY_FULL` (remaining ≤ safety stock or `P_sell ≥ 0.85` or webhook override → zero-bid / −85 %), `SUPPRESS_PRICE_DISADVANTAGE` (gap > 3 % and expected profit/click below threshold), `BOOST_DISTRESSED_INVENTORY` (≤14 days, load < 60 %, at parity → +20…40 % capped at 90 % of incremental value), else `STANDARD_COMPETITIVE_BID`. Bid modifier is relative to the static ROAS bid.

## Setup

```bash
pip install -r requirements.txt            # install the torch build matching your CUDA driver, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.cuda.is_available())"
playwright install chromium                # only for tests/verify_playwright.py
```
No GPU? Everything runs on CPU unchanged (`CUDA_VISIBLE_DEVICES="" pytest` passes).

## Run

```bash
python run_e2e_pipeline.py                 # data -> train -> backtest -> plots -> flows (~9 s on an RTX 3090); --quick for a smoke run
python -m src.evaluation.flows             # rebuild only the end-to-end flow report
python -m src.api.app                      # API on :5055, Swagger at /apidocs
streamlit run src/ui/streamlit_app.py --server.port 8515
pytest                                     # 26 tests
python tests/verify_playwright.py          # headless browser check + screenshots
```

### API examples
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

## Results (held-out last 18 dates; regenerate with `run_e2e_pipeline.py`)

Model quality (validation): pCTR AUC 0.683 / ECE 0.008; pCVR|click XGBoost AUC 0.725 / ECE 0.008, monotone NN AUC 0.731 / ECE 0.016; sell-out AUC 0.84.
Serving: single item **p50 1.6 ms / p95 2.9 ms**; **50,000 items in 0.13 s** on the RTX 3090.

Counterfactual replay, expected-value estimator (a bid wins if it ≥ the logged clearing CPC):

| Policy | Won | Spend | Total net margin | **Incremental net margin** | **Wasted spend** | RevPAM (incr.) |
|---|---|---|---|---|---|---|
| Static ROAS | 64 % | $286.8k | $307.3k | −$3.0k | $147.4k | −0.00 |
| Heuristic rules | 43 % | $242.6k | **$344.9k** | $42.8k | $102.2k | 0.06 |
| **GPU capacity-aware** | 21 % | $146.9k | $313.8k | **$137.6k** | **$30.9k** | 0.19 |

Capacity-aware vs static: **+$140.6k incremental net margin, −79 % wasted spend, −49 % spend**. Honest caveats: (i) the heuristic bidder has the highest *total* (non-incremental) margin here — the capacity-aware policy wins on incremental margin because it stops paying for sales that would have happened anyway; (ii) all data is synthetic and the incrementality / cannibalisation mechanism is part of the simulator, so absolute dollars are illustrative; (iii) the distressed-clearance rate is low and similar across policies (~1 %) — the boost action covers only ~3 % of auctions. Realized-outcome replay (sampled binary outcomes) is saved alongside in `output/metrics/backtest.json`.

![policy comparison](output/plots/policy_comparison_net_margin.png)
![shadow price surface](output/plots/shadow_price_surface.png)
![parity curve](output/plots/price_parity_pcvr_curve.png)
![bid multiplier heatmap](output/plots/bid_multiplier_heatmap.png)
![calibration](output/plots/calibration_curves.png)

### UI / API screenshots (Playwright, headless Chromium)
`output/screenshots/swagger_apidocs.png`, `streamlit_tab1_live_bid_parity.png`, `streamlit_tab2_elasticity_load_factor.png`, `streamlit_tab3_parity_matrix.png`, `streamlit_tab4_batch_circuit_breaker.png`, `streamlit_tab4_after_webhook.png`, `streamlit_tab5_backtest_diagnostics.png`, **Tab 6 end-to-end flows:** `streamlit_tab6_flows_overview.png`, `streamlit_tab6_flow_A_throttle.png`, `..._B_boost.png`, `..._C_suppress.png`, `..._D_standard.png`, `..._E_live_breaker.png`, `streamlit_tab6_overall_metrics.png`

![tab1](output/screenshots/streamlit_tab1_live_bid_parity.png)

## End-to-end flows (5 flows × 2 examples)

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

### Per-flow metrics (pooled over both examples)

| Flow | Segment auctions | Guardrail hit-rate | pCVR MAE | Sell-out calib. gap | Δ incremental margin vs Static | Wasted spend vs Static | Spend vs Static | Checks |
|---|---|---|---|---|---|---|---|---|
| A | 1,555 | 87% | 0.0140 | 0.008 | $37,421 | -100% | -100% | 20/20 |
| B | 337 | 100% | 0.0228 | 0.039 | $8,987 | +64% | +49% | 20/20 |
| C | 1,783 | 100% | 0.0070 | 0.058 | $16,709 | -100% | -100% | 19/20 |
| D | 1,329 | 100% | 0.0125 | 0.054 | $8,147 | -50% | -29% | 19/20 |
| E | live probes | 2/2 events throttled | – | – | – | – | – | 14/14 |

### Per-example stage metrics (key values)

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

### Overall metrics

* **Stage checks passed: 92/94** — by stage: S1 10/10, S2 16/18, S3 26/26, S4 20/20, S5 20/20.
* Full held-out test (10,800 auctions): capacity-aware vs Static ROAS **+$140,645** incremental net margin, **−79%** wasted spend, -49% spend.
* Flows A–D pooled (5,004 auctions): incremental net margin $60,105 (capacity-aware) vs $-11,159 (Static ROAS).
* Mean guardrail hit-rate 97% · mean pCVR MAE 0.0141 · mean sell-out calibration gap 0.040 · single-item p50 2.91 ms.
* **Checks that fail (reported, not hidden):** flow C (Ecommerce · item 180 · 28d out) S2 Organic demand & shadow price — sell-out probability in the flow's expected regime `P_sell=0.60 (<0.50)`; flow D (Hospitality · item 32 · 51d out) S2 Organic demand & shadow price — sell-out probability in the flow's expected regime `P_sell=0.51 (<0.50)`. Both are the demand model predicting a sell-out probability slightly above the flow's 0.5 regime boundary for one representative auction; the segment-level calibration checks pass.
* Flow B deliberately **spends more** than Static ROAS (boost trades spend for clearance); its S5 check is therefore *incremental units cleared ≥ Static*, not wasted spend.

![overall flow metrics](output/screenshots/streamlit_tab6_overall_metrics.png)

Flow screenshots: [A throttle](output/screenshots/streamlit_tab6_flow_A_throttle.png) · [B boost](output/screenshots/streamlit_tab6_flow_B_boost.png) · [C suppress](output/screenshots/streamlit_tab6_flow_C_suppress.png) · [D standard](output/screenshots/streamlit_tab6_flow_D_standard.png) · [E live breaker](output/screenshots/streamlit_tab6_flow_E_live_breaker.png) · [overall](output/screenshots/streamlit_tab6_overall_metrics.png)

![flow A](output/screenshots/streamlit_tab6_flow_A_throttle.png)

## Layout
```
config/settings.yaml          hyper-parameters, guardrail thresholds, GPU flags
src/utils                     gpu_utils (device, VRAM, seeding), logger (JSON logs)
src/data                      synthetic_generator (booking curve, NB demand, parity collapse, cannibalisation truth)
src/models                    demand_shadow_price, parity_pcvr_xgb, monotonicity_net
src/optimizer                 capacity_bidder (core + guardrails + override store), scenarios
src/evaluation                counterfactual_sim, plotting, flows (5 flows x 2 examples, stage/flow/overall metrics)
src/api/app.py                Flask + Flasgger     src/ui/streamlit_app.py   6-tab UI (Tab 6 = end-to-end flows)
tests/                        test_models_and_bidder.py, verify_playwright.py
output/                       models, data, plots, metrics, screenshots, logs
```
Notes: webhook overrides live in process memory (single API worker); the Streamlit app scores in-process and also POSTs webhooks to the API when it is reachable.
