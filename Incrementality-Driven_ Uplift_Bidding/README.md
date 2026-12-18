# Incrementality-Driven (Uplift) Bidding Engine

GPU-accelerated RTB bidding that values an impression by its **causal effect**, not its conversion probability:

$$\tau(x) = P(Y=1 \mid T=1, X=x) - P(Y=1 \mid T=0, X=x)$$

Standard pCVR bidders pay the most for "Sure Things" (users who would convert anyway). This system suppresses them, hard-blocks "Sleeping Dogs" (τ < 0), and allocates budget to "Persuadables" using calibrated uplift, expected net margin V(x) and first-price bid shading.

## Architecture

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

### RTB decision flow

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

## Math

* **Outcome heads** μ̂₀(x), μ̂₁(x); **propensity** ê(x). CATE τ̂ = μ̂₁ − μ̂₀.
* **X-Learner**: impute D¹ = Y¹ − μ̂₀(X¹), D⁰ = μ̂₁(X⁰) − Y⁰, fit τ̂₁, τ̂₀, blend with ê (EconML, CUDA XGBoost nuisances).
* **DR-Learner** (cross-fitted AIPW): ψ = μ̂₁ − μ̂₀ + T(Y−μ̂₁)/ê − (1−T)(Y−μ̂₀)/(1−ê); regress ψ on X.
* **DragonNet**: shared LayerNorm/SiLU/Dropout trunk, two outcome heads, propensity head, loss
  `BCE(y, μ_T) + α·BCE(T, ê) + β·BCE(y, μ_T + ε·h)`, h = T/ê − (1−T)/(1−ê) (targeted regularisation).
* **Calibration**: isotonic regression of τ̂ → observed uplift (Y|T=1 − Y|T=0) on validation quantile bins; CACE = ITT / win-rate.
* **Value**: eIV = τ_cal · V(x), V = margin rate × AOV. Because τ is conversion uplift over an attribution window, per-impression value divides by `exposure_divisor` (impressions per window) before ×1000 → CPM.
* **Qini**: Q(k) = Y_T(k) − Y_C(k)·N_T(k)/N_C(k) over the top-k by τ̂; Qini coefficient = area between curve and random line (÷N); AUUC = area under the curve (÷N).

## Quickstart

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

Everything is configured in [`config.yaml`](config.yaml) (thresholds, CPM caps, shading α, pacing gains, ε holdout, output paths).

## cURL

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

## End-to-end flows (Streamlit tab 6, `output/metrics/flow_report.json`, `GET /api/v1/flows`)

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

## Presentation (`presentation/`)

`presentation/Uplift_Bidding_End_to_End.pptx` (+ `.pdf`): 61 slides covering the end-to-end flow, documentation map, all models, model comparison across stages/flows, stage/flow/overall metrics, Streamlit scenario stories, appendix, glossary and abbreviations. Rebuild with `python presentation/charts.py && python presentation/build_deck.py` (then `python presentation/render_deck.py Uplift_Bidding_End_to_End.pptx render Uplift_Bidding_End_to_End.pdf` from that folder).

## Output artifacts

| Folder | Contents |
|---|---|
| `output/data` | `train/val/test.parquet`, `dataset_summary.json` (ground-truth `quadrant`, `p0_true`, `tau_true` are for evaluation only) |
| `output/trained_models` | `x_learner_cuda.joblib`, `dr_learner_cuda.joblib` (+ XGBoost JSON boosters), `dragonnet_cuda.pt`, `calibrator*.joblib`, `baseline_organic_pcvr.joblib`, `model_registry.json` |
| `output/feature_visualizations` | quadrant scatter, distributions, SMD love plot, correlation heatmap |
| `output/plots` | training curves, Qini, decile calibration, policy comparison, feature importance |
| `output/metrics` | `model_comparison.json`, `decile_calibration_table.csv`, `policy_simulation_report.json`, `flow_report.json` |
| `output/logs` | `pipeline.log`, `training_history.jsonl`, `api_requests.jsonl` |
| `output/screenshots` | Playwright captures of Swagger, the 5 UI tabs and the 5 end-to-end flows |

## Results (default config, seed 42, 120k rows)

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

## Visuals

![Quadrants](output/feature_visualizations/quadrant_ground_truth_scatter.png)
![Distributions](output/feature_visualizations/feature_distributions_by_quadrant.png)
![Balance](output/feature_visualizations/treatment_control_balance_smd.png)
![Correlation](output/feature_visualizations/feature_correlation_heatmap.png)

![Training](output/plots/dragonnet_training_curves.png)
![Qini](output/plots/qini_uplift_curves.png)
![Deciles](output/plots/decile_calibration_bar.png)
![Policy](output/plots/policy_iroas_spend_waste.png)
![Importance](output/plots/xgb_uplift_feature_importance.png)

### Screenshots

![Swagger](output/screenshots/01_swagger_api_docs.png)
![Overview](output/screenshots/02_tab1_overview.png)
![Features](output/screenshots/03_tab2_feature_viz.png)
![Qini tab](output/screenshots/04_tab3_qini_eval.png)
![Live bidder](output/screenshots/05_tab4_live_bidder.png)
![Policy simulator](output/screenshots/06_tab5_policy_sim.png)

End-to-end flow tab (one screenshot per flow):

![Flow A](output/screenshots/07_tab6_flow_A_persuadable_bid.png)
![Flow B](output/screenshots/07_tab6_flow_B_sure_thing_suppress.png)
![Flow C](output/screenshots/07_tab6_flow_C_sleeping_dog_block.png)
![Flow D](output/screenshots/07_tab6_flow_D_lost_cause_no_bid.png)
![Flow E](output/screenshots/07_tab6_flow_E_ghost_holdout.png)
