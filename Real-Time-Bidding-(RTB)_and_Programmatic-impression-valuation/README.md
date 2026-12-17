# RTB & Programmatic Impression Valuation — Hospitality Retargeting

GPU-accelerated, two-stage Real-Time-Bidding system for open-exchange hospitality retargeting:

1. **Stage 1 — DCNv2 + ESMM** multi-task valuation: pCTR, pCVR, booking value, without post-click sample-selection bias.
2. **Stage 2 — Censored survival bid shading:** log-normal clearing-price model `F(b|x)` trained on right-censored first-price logs, plus a batched GPU solver for `b* = argmax (v−b)·F(b|x)`.
3. **Serving:** Flask REST API (Swagger at `/apidocs`) and a 5-tab Streamlit studio.

## Quick start
```bash
pip install -r requirements.txt
playwright install chromium
./run_e2e.sh --fast-dev      # ~1.5 min: 25k rows. `./run_e2e.sh --full` = 250k rows
```
`run_e2e.sh` runs: data → feature viz → train both models → eval + plots → pytest → Flask + Streamlit → Playwright screenshots → verification that all 30 expected artifacts exist and are non-empty. Flask on `:5000`, Streamlit on `:8501`.

## Architecture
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

## Math
**ESMM.** `pCTR = σ(z_ctr)`, `pCVR = σ(z_cvr)`, `pCTCVR = pCTR·pCVR`. Loss over the *entire* impression space:
`L = BCE(pCTR, click) + BCE(pCTCVR, conv) + 0.5·Huber(log V̂, log V | conv=1)`; `V̂ = exp(z_val)`. pCVR is never trained on the clicked subset alone, which removes selection bias.
**DCNv2 cross layer (low rank).** `x_{l+1} = x_0 ⊙ (V_l(U_lᵀ x_l) + b_l) + x_l`.
**Impression value (CPM $).** `v = 1000·pCTR·pCVR·V̂·κ / tROAS`, where κ is an attribution/incrementality calibration stored in `feature_metadata.json`.
**Censored likelihood.** `ln z | x ~ N(μ(x), σ(x)²)`. Won auction (price `z` observed): `−log f(z)`. Lost auction (only own bid `c`): `−log(1 − F(c))` using a stable `log_ndtr`. Lost auctions with a `min_bid_to_win` signal (30%) are treated as an approximate exact observation of `z`.
**Shading.** Grid of 128 log-spaced bids on `[floor, min(v, cap)]`, argmax, then one Newton step on the first-order condition `−F(b) + (v−b)f(b) = 0`. Final bid = `α·b* + (1−α)·v`, clipped to guardrails.

## Honest notes on the simulated world
* Everything is **synthetic**. Base CTR/CVR are inflated (~5% / ~17%) so that a 25k-row fast-dev run has enough labels; κ deflates these into market-plausible CPMs (median value ≈ $14).
* Clicks/conversions are simulated for the *entire* impression space (not only won ones) so ESMM's selection-bias claim can be checked against the known ground truth (`valuation_metrics.json → esmm_vs_ground_truth`).
* The counterfactual replay uses the simulated true clearing price and true conversion outcomes, so it is exact within the simulation. It does not estimate real-market performance.
* `--fast-dev` models are small-data models: pCTR AUC ≈ 0.665, pCTCVR AUC ≈ 0.707 on 3.7k test rows (only ~40 test conversions). Use `--full` for more meaningful numbers.
* Data lives on the GPU as pinned→device tensors (no `DataLoader`); `cupy`/`cudf` are optional and fall back to numpy/pandas (the numpy path is what was exercised on the dev machine); `torch.compile` is used only when Triton is available.

## Results (fast-dev run, RTX 3090, CUDA 13.2, torch 2.15)
Counterfactual first-price replay, 3,706 held-out impressions, tROAS 4×:

| Strategy | Win rate | Spend $ | Gross bookings $ | Realized ROAS | Net surplus $ |
|---|---|---|---|---|---|
| A Static segment | 29.9% | 5.39 | 37.3 | 6.9× | 4.9 |
| B Unshaded DCNv2 | 68.7% | 66.34 | 370.0 | 5.6× | 26.4 |
| C DCNv2 + shading | 51.7% | 25.39 | 310.0 | 12.2× | **46.6** |

Shading cut spend by ~62% vs. truth-telling and raised net surplus by ~76%. Realized ROAS on this small test set is noisy (few conversions).
Shader: test censored NLL 1.504 vs. 2.090 for a context-free log-normal; win-prob ECE 0.014; p10–p90 interval covers the true clearing price 76% of the time.

### GPU latency (server-side, CUDA-graph path; excludes HTTP/JSON)
| Batch | p50 ms | p95 ms | p99 ms | Throughput (imps/s) |
|---|---|---|---|---|
| 1 | 0.53 | 1.03 | 1.20 | 1.7k |
| 100 | 0.74 | 1.05 | 1.28 | 126k |
| 1,000 | 2.02 | 2.28 | 2.34 | 486k |
| 2,500 | 4.13 | 4.44 | 4.57 | 599k |
| 5,000 | 7.63 | 8.08 | 8.27 | 651k |

Isolated surplus solver, 1,000 bids: **p50 1.22 ms / p99 1.93 ms** (target < 2 ms; launch-bound, so p99 is close to the limit). Single bids run through two CUDA graphs (valuation, shading) with stage timing in between. Over HTTP a single `/bid` adds Flask/JSON overhead of a few ms on top; large batches in the Streamlit profiler exceed 10 ms mostly from CPU feature encoding and JSON, and the 10 ms SLA applies to single bids.

## API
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

## Output directory map
| Path | Contents |
|---|---|
| `output/models/` | `dcnv2_esmm_best.pt`, `bid_shader_best.pt`, `feature_metadata.json` (vocab, scalers, κ) |
| `output/feature_visualizations/` | 5 EDA PNGs (300 DPI) |
| `output/plots/` | 6 training/eval/latency PNGs |
| `output/screenshots/` | Swagger + 5 Streamlit tab captures |
| `output/metrics/` | `training_history.csv`, `shading_history.csv`, `valuation_metrics.json`, `shading_metrics.json`, `auction_counterfactual_comparison.json`, `gpu_latency_benchmarks.json` |
| `output/logs/` | `pipeline.log`, `train_*.jsonl`, `evaluation_audit.log`, `api_telemetry.jsonl` |

### Visuals
![ctr/cvr](output/feature_visualizations/01_ctr_cvr_by_intent_and_creative.png)
![censored](output/feature_visualizations/02_censored_vs_observed_clearing_prices.png)
![lift](output/feature_visualizations/03_feature_cross_lift_heatmap.png)
![value](output/feature_visualizations/04_booking_value_distributions.png)
![cardinality](output/feature_visualizations/05_sparse_feature_cardinality_and_drift.png)

![curves](output/plots/01_training_validation_curves.png)
![calibration](output/plots/02_pctr_pcvr_calibration_and_roc.png)
![cross](output/plots/03_dcnv2_cross_layer_importance.png)
![shading](output/plots/04_bid_shading_surplus_curves.png)
![strategies](output/plots/05_auction_strategy_comparison.png)
![latency](output/plots/06_gpu_inference_latency_profile.png)

![swagger](output/screenshots/01_flask_swagger_api.png)
![tab1](output/screenshots/02_streamlit_tab1_live_bid_inspector.png)
![tab2](output/screenshots/03_streamlit_tab2_auction_strategy_arena.png)
![tab3](output/screenshots/04_streamlit_tab3_batch_latency_profiler.png)
![tab4](output/screenshots/05_streamlit_tab4_diagnostics_and_visuals.png)
![tab5](output/screenshots/06_streamlit_tab5_architecture_playground.png)

## Tests
`pytest -q tests` — 17 tests: model shapes and ESMM identities, shader optimality vs. brute force (σ ∈ {0.15, 0.4, 0.8}), guardrails/α, censored-NLL parameter recovery, API schema/validation/batch limits, and a single-request p99 < 10 ms assertion. `tests/capture_screenshots.py` additionally fails on any browser console/page error.
