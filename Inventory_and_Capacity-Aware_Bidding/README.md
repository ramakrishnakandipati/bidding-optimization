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

**Contents:** [Architecture](#architecture) · [Math](#mathematical-formulation) · [Run](#run) · [Results](#results-held-out-last-18-dates-regenerate-with-run_e2e_pipelinepy) · [Flows](#end-to-end-flows-5-flows--2-examples) · [Architecture in depth](#architecture-in-depth) · [Stages & flows explained](#stages-and-flows-explained) · [Parameters](#parameters-explained) · [Model comparison](#model-comparison) · [Metrics glossary](#metrics-glossary) · [Layout](#layout). A 66-slide walkthrough (PPTX + PDF) is in `presentation/`.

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
pytest                                     # 27 tests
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

## Architecture in depth

The system has **four layers**. Each layer has one job and communicates through plain arrays/dicts, so the same maths serves a single request, a 50k-item batch, the backtest and the flow report.

| Layer | Modules | Responsibility |
|---|---|---|
| 1 Data | `src/data/synthetic_generator.py` | 54,000 auction rows (200 items × 90 expiration dates × 3). Contains the *observable* features and the *hidden truth* (`true_pctr`, `true_pcvr`, `true_sellout_prob`, `true_mu`, `true_alpha`) used only for evaluation. Split by date: train / validation / test = 34,800 / 8,400 / 10,800 rows. |
| 2 Models | `src/models/*` | NB demand net (μ, α), XGBoost pCTR and pCVR (CUDA), monotone-constrained pCVR NN, plus the exact NB survival solver. |
| 3 Decision | `src/optimizer/capacity_bidder.py` | One numpy/tensor core: `prepare` → `feature_matrix` → λ, ψ, CPC, guardrail action. Wrapped by `score_single` (CPU, ~2 ms) and `score_batch` (GPU, 50k in ≈0.1 s). Holds the thread-safe `OverrideStore` (circuit breaker). |
| 4 Delivery & proof | `src/api`, `src/ui`, `src/evaluation`, `tests/` | Flask + Swagger API, 6-tab Streamlit app, counterfactual replay, 5-flow report, model comparison, pytest and Playwright checks. |

### Request path (one auction)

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

### Design decisions

* **One shared core** – single, batch, replay and flows call the same code, so they cannot drift (tested: single and batch agree on action and CPC).
* **Monotonicity by construction** – XGBoost `monotone_constraints` plus sign-constrained NN weights, blended in logit space; strictness is *tested*, not hoped for.
* **Exact, not approximate, scarcity** – the sell-out probability is a log-space PMF sum in float64, chunked on the GPU; `protection_level` (EMSRa-style) is a cross-check.
* **Guardrails bound the models** – a hard throttle, a suppress rule and a 90 % value cap limit the damage of any prediction error.
* **Honest evaluation** – the replay reports an *expected* estimator (true probabilities, low variance, headline) and a *realized* one (sampled outcomes), and flow checks that fail are published.
* **Graceful degradation** – CUDA is used when present, otherwise CPU with identical results; the single-item path is CPU on purpose (GPU launch overhead exceeds the maths).

## Stages and flows explained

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

## Parameters explained

All values live in `config/settings.yaml` (bidder / economics / models) and are read by every module, so the README, tests, API and deck stay consistent.

### Business and guardrail parameters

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

### Model and data parameters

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

### Quantities in the formulas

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

## Model comparison

Every model is scored on the same held-out test set and on the held-out segment of each flow (`src/evaluation/model_flow_comparison.py` → `output/metrics/model_flow_comparison.json`).

### Models at a glance

| # | Model | Role | Framework · device | Validation metrics |
|---|---|---|---|---|
| 1 | NB demand net | μ, α of organic demand | PyTorch MLP · GPU | NB-NLL 5.39, sell-out AUC 0.840, Brier 0.162 |
| 2 | XGBoost pCTR | click probability | XGBoost hist · CUDA | AUC 0.683, LogLoss 0.369, ECE 0.008 |
| 3 | XGBoost pCVR | conversion given click, monotone in gap | XGBoost hist · CUDA | AUC 0.725, LogLoss 0.320, ECE 0.008 |
| 4 | Monotone NN pCVR | strictly decreasing in gap | PyTorch · GPU | AUC 0.731, LogLoss 0.319, ECE 0.016 |
| 5 | **Blended pCVR (production)** | logit average of 3 and 4 | no extra weights | best MAE overall (below) |
| – | Static item-mean, Heuristic rules | baselines | numpy | – |

### pCVR models × flows – MAE vs ground-truth conversion probability (lower is better)

| Segment (rows) | Static item-mean | XGBoost | Monotone NN | Blended (production) | Best |
|---|---|---|---|---|---|
| A near-full (1,555) | 0.0851 | 0.0195 | 0.0211 | **0.0140** | Blended |
| B distressed (337) | 0.0828 | 0.0257 | 0.0301 | **0.0228** | Blended |
| C undercut (1,783) | 0.1123 | 0.0115 | **0.0049** | 0.0070 | Monotone NN |
| D standard (1,329) | 0.0477 | 0.0173 | 0.0132 | **0.0125** | Blended |
| All test (10,800) | 0.0796 | 0.0173 | 0.0190 | **0.0148** | Blended |

### pCVR detail on the full test set

| Model | MAE vs truth | Bias | LogLoss (clicked) | AUC (clicked) | Strictly ↓ in gap* | Non-increasing in gap* |
|---|---|---|---|---|---|---|
| Static item-mean | 0.0796 | +0.0339 | 0.4360 | 0.4799 | n/a | n/a |
| XGBoost | 0.0173 | +0.0040 | 0.3250 | 0.6902 | 0% | 100% |
| Monotone NN | 0.0190 | +0.0047 | 0.3225 | 0.7081 | 100% | 100% |
| Blended (production) | 0.0148 | +0.0027 | 0.3211 | 0.7060 | 100% | 100% |

\* share of sampled in-stock test contexts where pCVR decreases with the price gap (sold-out rows are forced to 0 and excluded from the strict test).

### Demand / sell-out models × flows

| Segment | NB demand MAE | Poisson MAE | NB sell-out Brier | Poisson Brier | NB P(sell) bias | Poisson bias |
|---|---|---|---|---|---|---|
| A near-full | 80.58 | 82.19 | **0.050** | 0.055 | -0.008 | +0.049 |
| B distressed | 26.77 | 26.81 | **0.084** | 0.113 | +0.039 | +0.010 |
| C undercut | 52.80 | 53.02 | **0.149** | 0.182 | +0.058 | +0.007 |
| D standard | 56.92 | 57.03 | **0.161** | 0.194 | +0.054 | -0.000 |
| All test | 69.33 | 70.11 | **0.154** | 0.199 | +0.039 | +0.096 |

### pCTR models (full test)

| Model | MAE vs truth | LogLoss | AUC |
|---|---|---|---|
| XGBoost (GPU) | 0.0142 | 0.3824 | 0.6832 |
| Constant (train mean) | 0.0692 | 0.4097 | – |

### Bidding policies × flows (expected-value replay)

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

### Scorecard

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

## Metrics glossary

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

## Layout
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
