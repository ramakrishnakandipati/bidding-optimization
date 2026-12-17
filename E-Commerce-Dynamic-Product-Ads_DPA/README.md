# DPA Profit Optimizer

GPU-accelerated **E-Commerce Dynamic Product Ads (DPA)** bidding on **expected net contribution margin** instead of revenue (ROAS).
It stops ad buyers from overpaying for high-price / low-margin / high-return SKUs ("Revenue Traps") and shifts spend to
high-margin "Profit Gems", while still valuing loss-leaders that drive halo basket profit.

$$\text{Expected Profit}_{u,i,c} = P(\text{click}\mid u,i,c)\;\times\;P(\text{purchase}\mid u,i,c,\text{click})\;\times\;\text{Expected Basket Net Margin}_i$$

## Architecture

The system has two halves that share one set of artifacts: an **offline pipeline** that generates data, trains and evaluates every model, and an
**online service** that loads those artifacts onto the GPU once and answers a bid request in single-digit milliseconds.

![System architecture](docs/diagrams/architecture.png)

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

### Request sequence

![Bid request sequence](docs/diagrams/bid_sequence.png)

### Model internals

ESMM-PLE shares experts across tasks while keeping task-specific experts, mixed by per-task softmax gates:

![ESMM-PLE architecture](docs/diagrams/esmm_ple.png)

### Counterfactual replay

![Replay design](docs/diagrams/replay.png)

Diagram sources are Mermaid files in `docs/diagrams/*.mmd`; the PNGs are rendered from them with `python scripts/render_diagrams.py --mermaid <path to mermaid.min.js>`
(this keeps the diagrams visible in any Markdown viewer, including those that do not render Mermaid).

## End-to-end flow (Streamlit tab 0)

![End-to-end flow with stage metrics](docs/diagrams/e2e_flow.png)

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

### Walkthrough with screenshots

Each stage of the flow as it appears in tab 0 (crops of `output/screenshots/tab0_end_to_end_flow.png`):

**Overall KPIs and the seven-stage strip**

![Overall metrics and flow strip](docs/screenshots/e2e_top.png)

**Stage 3 - retrieval and filters (two personas)**

![Stage 3](docs/screenshots/e2e_s3.png)

**Stage 4 - revenue ranking vs profit ranking, ESMM-PLE vs XGBoost**

![Stage 4](docs/screenshots/e2e_s4.png)

**Stage 5 - win-probability and surplus curves with the shaded bid**

![Stage 5](docs/screenshots/e2e_s5.png)

**Stage 6 - BID / NO_BID decisions for Standard vs Profit-Aware**

![Stage 6](docs/screenshots/e2e_s6.png)

**Live bid simulator - luxury buyer (cap binds) vs bargain hunter (bid cut 63%)**

| Luxury buyer | Bargain hunter |
|---|---|
| ![Luxury buyer](docs/screenshots/t1_lux.png) | ![Bargain hunter](docs/screenshots/t1_barg.png) |

### Screenshots (`output/screenshots/`)

![End-to-end flow](output/screenshots/tab0_end_to_end_flow.png)

| | |
|---|---|
| ![Bid simulator](output/screenshots/tab1_bid_simulator.png) | ![Catalog](output/screenshots/tab2_catalog_economics.png) |
| ![Model performance](output/screenshots/tab3_model_performance.png) | ![Feed enrichment](output/screenshots/tab4_feed_enrichment.png) |
| ![Auction simulator](output/screenshots/tab5_auction_simulator.png) | ![Swagger](output/screenshots/flask_swagger_ui.png) |

## Mathematics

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

## Setup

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

## Run

```bash
python scripts/run_pipeline.py            # data -> features -> train -> eval -> artifacts in output/   (~30-40 s on an RTX 3090)
python scripts/run_pipeline.py --quick    # small smoke test
python -m src.api.flask_app               # API on :5055, Swagger UI at /apidocs
streamlit run src/ui/streamlit_app.py     # dashboard on :8501 (uses the API when running, else in-process GPU engine)
python scripts/capture_screenshots.py     # Playwright: launches both, checks for console/HTTP errors, saves output/screenshots/
pytest tests -q
```

All seeds are fixed to 42 (NumPy, PyTorch, CUDA, XGBoost). Hyper-parameters, POAS targets, margin floors and CUDA flags live in `config/config.yaml`.

## API (curl)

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

## Results from the reference run (RTX 3090)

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

## Caveats

* Data is synthetic. Engagement rates are inflated (CTR ≈ 6%, CVR|click ≈ 18%) to give enough purchase/return labels, so CPM values are on a scaled-up grid and absolute dollars should not be read as production benchmarks.
* The replay evaluates policies against the generator's latent ground-truth probabilities and market-price model; it demonstrates the mechanism, not real-world lift.
* Refunds are written off at full price in the margin definition (matching the Net SKU Margin formula in expectation).

## Presentation

`presentation/DPA_Profit_Optimizer_End_to_End.pptx` (49 slides): table of contents, executive summary, end-to-end flow with stage metrics and two examples per stage,
all models and their comparison across the flow, overall / flow-level / stage-level metrics, a ten-scenario story told with the Streamlit screenshots,
appendix (A1-A9) and a glossary with abbreviations. Rebuild with `python presentation/export_deck_data.py && cd presentation && node build_deck.js`
(needs `npm install pptxgenjs`; numbers are read from `output/`).

## Layout

```
config/config.yaml   src/{utils,data,features,retrieval,models,evaluation,api,ui}   scripts/   tests/   output/{models,plots,features,metrics,screenshots,logs}
```
