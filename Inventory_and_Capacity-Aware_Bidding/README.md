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
  B --> UI[Streamlit 5-tab command center]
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
python run_e2e_pipeline.py                 # data -> train -> backtest -> plots (~8 s on an RTX 3090); --quick for a smoke run
python -m src.api.app                      # API on :5055, Swagger at /apidocs
streamlit run src/ui/streamlit_app.py --server.port 8515
pytest                                     # 22 tests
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
`output/screenshots/swagger_apidocs.png`, `streamlit_tab1_live_bid_parity.png`, `streamlit_tab2_elasticity_load_factor.png`, `streamlit_tab3_parity_matrix.png`, `streamlit_tab4_batch_circuit_breaker.png`, `streamlit_tab4_after_webhook.png`, `streamlit_tab5_backtest_diagnostics.png`

![tab1](output/screenshots/streamlit_tab1_live_bid_parity.png)

## Layout
```
config/settings.yaml          hyper-parameters, guardrail thresholds, GPU flags
src/utils                     gpu_utils (device, VRAM, seeding), logger (JSON logs)
src/data                      synthetic_generator (booking curve, NB demand, parity collapse, cannibalisation truth)
src/models                    demand_shadow_price, parity_pcvr_xgb, monotonicity_net
src/optimizer                 capacity_bidder (core + guardrails + override store), scenarios
src/evaluation                counterfactual_sim, plotting
src/api/app.py                Flask + Flasgger     src/ui/streamlit_app.py   5-tab UI
tests/                        test_models_and_bidder.py, verify_playwright.py
output/                       models, data, plots, metrics, screenshots, logs
```
Notes: webhook overrides live in process memory (single API worker); the Streamlit app scores in-process and also POSTs webhooks to the API when it is reachable.
