# GPU-Accelerated Mobile Gaming UA Bidding System (pIPM × pLTV + Censored Bid Shading)

End-to-end **Real-Time Bidding & valuation platform for mobile-game User Acquisition**. It jointly predicts
**install probability (pIPM)** and **Day-7 / Day-30 lifetime value (pLTV)** from impression-time features only, so the bidder
spends aggressively on high-retention, high-LTV players (whales) and **shades** its bids in first-price auctions.

* **Stage 1 – Teacher → student distillation.** A GPU XGBoost model that sees D0/D1 in-game telemetry (tutorial, sessions, D1 retention, level, ad views, IAP count) predicts D30 LTV for cohorts that have not matured yet. Its pseudo-labels let the serving model learn fresh creative / publisher trends without waiting 30 days.
* **Stage 2 – DCNv2 + PLE multi-task student** with **ESMM** heads (pCTR, pCTI, pIPM = pCTR × pCTI over the *entire impression space*) and a **ZILLN** (zero-inflated log-normal) LTV head for D7/D30.
* **Stage 3 – First-price censored bid shading** (GPU log-normal survival model trained on won + right-censored lost auctions), exact vectorised surplus maximisation, and a **PID budget pacer**.
* Served by a **Flask + Swagger** API (FP16 autocast, CUDA-graph replay) and explored in a **Streamlit command center** (end-to-end flow tab + 5 operational tabs).

Everything is synthetic (150 k OpenRTB-style impressions incl. iOS SKAN 4.0 vs Android GAID cohorts) and fully reproducible: `python run_all.py`.

---

## Architecture

```mermaid
flowchart LR
    subgraph DATA["Synthetic data  ·  output/data"]
        G[synthetic_generator<br/>150k impressions] --> IMP[(impressions.parquet)]
        G --> MMP[(mmp_postbacks.parquet<br/>D7/D30 LTV)]
        G --> TEL[(d0d1_telemetry.parquet<br/>training-only)]
    end
    subgraph S1["Stage 1 · Teacher (GPU XGBoost)"]
        IMP --> T[Teacher: impression + D0/D1 telemetry]
        TEL --> T
        MMP -->|mature cohorts: true D30| T
        T -->|pseudo-labels| PL[(immature cohorts D1-D29)]
    end
    subgraph S2["Stage 2 · Student (PyTorch, AMP)"]
        IMP --> EMB[Embeddings + continuous]
        EMB --> DCN[DCNv2 cross + deep]
        DCN --> PLE[PLE shared / task experts]
        PLE --> H1[pCTR]
        PLE --> H2[pCTI]
        H1 --> IPM["pIPM = pCTR x pCTI  (ESMM)"]
        H2 --> IPM
        PLE --> ZL["ZILLN: p_pay, mu, sigma + pIAA<br/>D7 and D30"]
        MMP -->|true labels| ZL
        PL -->|soft labels| ZL
    end
    subgraph S3["Stage 3 · Bidding"]
        IPM --> EV["E[V] = pIPM x pLTV x 1000 / target ROAS"]
        ZL --> EV
        IMP --> SV[Censored log-normal survival net F(b|x)]
        EV --> SH["b* = argmax (E[V]-b)·F(b|x)  (GPU grid)"]
        SV --> SH
        SH --> PID[PID pacer lambda_t]
        PID --> BID{{BID / NO_BID}}
    end
    BID --> API[Flask API + Swagger]
    API --> UI[Streamlit 5-tab UA Command Center]
```

### Serving path

```mermaid
sequenceDiagram
    participant DSP as Exchange / DSP
    participant API as Flask (waitress, keep-alive)
    participant ENG as UAEngine (CUDA graph)
    DSP->>API: POST /v1/bid {impression, target_roas, pacing_lambda}
    API->>API: Pydantic v2 validation
    API->>ENG: encode -> student (fp16) + shader -> calibrate -> E[V] -> grid shading
    ENG-->>API: pCTR, pCTI, pIPM, pPay, pLTV D7/D30, E[V], b*, P(win), surplus
    API-->>DSP: BID / NO_BID + inference_latency_ms
    Note over API,ENG: POST /v1/calibrate folds hourly MMP cohorts into live pIPM / LTV multipliers
```

### Key formulas

* ESMM: `pIPM = σ(z_ctr) · σ(z_cti)`; both losses are computed on the entire impression space (no post-click selection bias).
* ZILLN NLL: `y = 0 → −log(1−p)`; `y > 0 → −[log p − log y − log σ − ½log 2π − (log y − μ)² / 2σ²]`, `σ = softplus(z_σ) + ε`.
* `pLTV(x) = p_pay · exp(μ + σ²/2) + pIAA`, then post-hoc calibration (Platt on `p_pay`, power-law on pLTV, isotonic on pIPM).
* `E[V] = pIPM · pLTV_D30 · 1000 / target_ROAS` (eCPM), `b* = argmax_{b∈[floor, E[V]]} (E[V] − b)·F(b|x)` evaluated on a (N × 128) GPU grid.
* Censored survival NLL: won → `−log LogNormalPDF(c)`, lost → `−log(1 − F(bid))`.

---

## Repository layout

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
tests/                        pytest unit tests (losses, shader, pacer, calibration, API contract)
run_all.py                    master orchestrator
output/{data,models,metrics,plots,logs,screenshots}/
```

## Quick start

```bash
pip install -r requirements.txt
python -m playwright install chromium
python run_all.py                  # data -> train -> evaluate -> plots -> API -> verify -> README
python -m pytest tests -q          # unit tests
python -m src.api.flask_app        # API only   (http://127.0.0.1:5081/apidocs/)
python -m streamlit run src/ui/streamlit_app.py --server.port 8509
```

CUDA is used whenever available (PyTorch AMP, `torch.compile` with automatic eager fallback – on Windows without Triton it logs a warning and runs eager –,
XGBoost `device="cuda"`); everything falls back to CPU otherwise.

---

## Benchmarks (measured on this machine)

<!-- BENCH:START -->
_Auto-generated by `run_all.py` on 2026-12-17 15:06 · GPU: NVIDIA GeForce RTX 3090 · torch 2.15.0+cu132 · student `11.9s` train, AMP=True, torch.compile=False._

#### Data

| impressions | installers | IPM (installs/1k imps) | payer share | whale share | whale share of D30 revenue | mean D30 LTV | max D30 LTV |
|---|---|---|---|---|---|---|---|
| 150,000 | 7,415 | 49.4 | 6.3% | 1.16% | 86% | $6.89 | $2,092 |

#### Stage 1 · D0/D1 telemetry teacher (GPU XGBoost, `device=cuda`)

| target | R² (raw $) | R² (log1p) | MAE ($) | payer AUC |
|---|---|---|---|---|
| D30 LTV | **0.872** (> 0.70 ✔) | 0.349 | 3.33 | 0.963 |
| D7 LTV | 0.427 | 0.107 | 2.79 | 0.958 |

LightGBM baseline on the same inputs: D30 R² = 0.745. Pseudo-labelled immature installers: 2,551.

#### Stage 2 · Student (impression-time features only: DCNv2 + PLE + ESMM + ZILLN)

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

#### Stage 3 · Censored first-price shader

| censored NLL (test) | win-prob AUC | win-prob LogLoss | win-prob ECE | predicted / actual win rate |
|---|---|---|---|---|
| 2.206 | 0.900 | 0.409 | 0.043 | 49.6% / 51.4% |

#### Auction benchmark (30,261 held-out impressions, target ROAS 1.5, daily budget $1,185, realised D30 revenue)

| strategy | net profit | spend | D30 revenue | **actual D30 ROAS** | win rate | **whale capture** | installs | CPI |
|---|---|---|---|---|---|---|---|---|
| Static CPI bidding | $-599 | $1,185 | $585 | 0.49 | 24% | 6% | 326 | $3.63 |
| Unshaded pIPM×pLTV (bid = E[V]) | $-592 | $1,185 | $593 | 0.50 | 21% | 6% | 285 | $4.16 |
| Censored shading (no pacing) | $1,421 | $1,185 | $2,606 | 2.20 | 64% | 25% | 929 | $1.28 |
| **Censored shading + PID pacing** | $4,360 | $1,177 | $5,537 | 4.71 | 75% | 38% | 1053 | $1.12 |

#### Budget sweep (mean net profit over 5 resamples of 20k impressions; pacing matters when the budget binds)

| daily budget (× unshaded spend) | Static CPI | Unshaded E[V] | Shaded (no pacing) | **Shaded + PID** |
|---|---|---|---|---|
| 0.10 | $-122 | $-285 | $293 ± 174 | **$1,706** ± 996 |
| 0.15 | $-354 | $-360 | $1,062 ± 118 | **$3,051** ± 801 |
| 0.20 | $-313 | $-526 | $4,031 ± 743 | **$3,210** ± 983 |
| 0.30 | $-704 | $-656 | $3,979 ± 741 | **$3,501** ± 842 |
| 0.50 | $-745 | $-1,235 | $3,979 ± 741 | **$3,916** ± 840 |

#### Serving latency (Flask + waitress, FP16 autocast, CUDA-graph replay, RTX GPU)

| metric | p50 | p95 | p99 | SLA |
|---|---|---|---|---|
| model inference (valuation + calibration + shading) | 1.09 ms | 1.52 ms | 1.84 ms | < 15 ms ✔ |
| HTTP round-trip incl. JSON | 3.59 ms | 4.45 ms | 5.04 ms | < 15 ms ✔ |

Concurrent load (8 clients, no think time): 469 req/s; inference p99 18.3 ms includes queueing on the single GPU stream.

#### Verification

`scripts/verify_e2e.py`: **22/22 checks passed** (all green).

<!-- BENCH:END -->

---

## REST API (Swagger UI at `/apidocs/`)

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

![Swagger UI](output/screenshots/flask_swagger_ui.png)

---

## Streamlit UA Command Center

| Tab | Content |
|---|---|
| 0. End-to-End Flow | the whole pipeline as one page: overall metrics, then Stage 0–6 (data → teacher → student → calibration → shading → pacing/auction → serving), each with its own metrics and **two worked examples** (8 real held-out installers for the teacher stage; two live impressions – high-value *Flagship·4X·Playable·iOS* vs low-value *Budget·Hyper-Casual·Interstitial·Android* – traced through every stage via `POST /v1/trace`) |
| 1. RTB Bid Inspector | controls for genre / GPU tier / format / OS+SKAN / floor / ROAS; pIPM, pLTV D30, E[V], shaded bid, whale-score gauges; live surplus curve with b* |
| 2. Whale & Cohort Explorer | heavy-tail LTV histogram, decile lift, configurable segment heatmaps (Flagship × 4X × Playable vs Budget × Hyper-Casual) |
| 3. Auction Strategy Simulator | live A/B/C auction run on the API: cumulative profit, ROAS, budget pacing and λ trajectories |
| 4. Distillation & Diagnostics | teacher importance, student vs teacher scatter, reliability curves, distillation ablation, GPU training log |
| 5. API & Latency Monitor | health, JSON payload tester for `/v1/bid`, load test with p50/p95/p99 histograms, live calibration controls |

### End-to-end flow (Tab 0)

Each stage shows its metrics and concrete examples: the Stage 1 table lists mature installers (true D30 label) next to recent ones (teacher pseudo-label used for training); Stages 2–6 show the same two impressions moving from raw heads (pCTR, pCTI, P(pay), E[spend|payer]) through calibration, E[V], the censored-shading optimum b*, the PID multiplier λ_t at their hour, and the final `/v1/bid` response with latency.

![End-to-end flow](output/screenshots/tab0_end_to_end_flow.png)

![Tab 1](output/screenshots/tab1_bid_inspector.png)
![Tab 3](output/screenshots/tab3_auction_simulator.png)
![Tab 4](output/screenshots/tab4_distillation_diagnostics.png)

(Tabs 2 and 5: `output/screenshots/tab2_cohort_explorer.png`, `output/screenshots/tab5_api_latency_monitor.png`.)

---

## Diagnostic plots (300 DPI, `output/plots/`)

| | |
|---|---|
| ![LTV heavy tail](output/plots/ltv_heavy_tail_distribution.png) | ![Decile lift](output/plots/pltv_decile_lift.png) |
| ![Calibration](output/plots/calibration_reliability_curves.png) | ![Surplus curves](output/plots/bid_shading_surplus_curves.png) |
| ![Pacing](output/plots/pid_budget_pacing_trajectory.png) | ![Strategies](output/plots/auction_strategy_comparison.png) |
| ![Teacher importance](output/plots/teacher_feature_importance.png) | ![Student vs teacher](output/plots/student_teacher_alignment.png) |
| ![Training](output/plots/training_convergence.png) | ![Heatmap](output/plots/segment_ltv_heatmap.png) |
| ![Engine latency](output/plots/engine_latency_percentiles.png) | ![API latency](output/plots/api_latency_histogram.png) |

Metrics: `output/metrics/{evaluation.json, evaluation_summary.csv, teacher_metrics.json, auction_benchmark.json, api_latency.json, verification_report.json, training_history.json}`.
Models: `output/models/` (`student_dcnv2_ple.pt`, `bid_shader.pt`, `teacher_xgb_*.json`, `encoder.json`, `calibrators.json`). Logs: `output/logs/`.

---

## Design notes & honest caveats

* **Synthetic data.** Numbers show the *mechanics* (distillation, calibration, shading, pacing) on a controlled generator, not real-market performance. The generator hides unobservable per-impression noise, so even oracle probabilities only reach AUC ≈ 0.75.
* **Heavy tails make single-split Gini noisy.** ~1% whales ⇒ only ~10 whales in the held-out recent cohorts. Gini is reported with a bootstrap 95% interval and the distillation ablation is averaged over several seeds; raw-dollar R² is reported but is not the optimisation target.
* **Why unshaded bidding loses.** In a first-price auction paying `bid = E[V]` pays far above the clearing price on high-value impressions and suffers the winner's curse on model error; shading (and shrinking pLTV tails with the power-law calibrator) is what restores a positive margin. Static CPI bidding ignores LTV heterogeneity altogether.
* **PID pacing matters when the budget binds.** With a tight daily budget, static and unshaded bidders burn it in the first hours on low-value traffic and unpaced shading runs dry before the evening whale hours; PID keeps spend on the target curve and wins clearly. With a generous budget unpaced shading never exhausts it, and PID's forced spending then *lowers* margin – the budget-sweep table shows both regimes. Net profit on ~1% whales is lumpy; sweep rows average 5 resamples.
* **Serving latency.** The model is ~500 k parameters, so a naive eager forward is launch-bound (~7–13 ms on Windows/WDDM). The valuate → calibrate → shade path is captured in CUDA graphs per batch bucket (1/8/32/128/512), giving ~1 ms. The dev server of Flask is replaced by `waitress` (keep-alive); the Werkzeug dev server opens a new TCP connection per request and exhausts Windows ephemeral ports under load tests.
* **Determinism.** Seeds are fixed, but GPU embedding back-prop uses atomics, so repeated runs differ slightly (EMA weight averaging keeps this small).
