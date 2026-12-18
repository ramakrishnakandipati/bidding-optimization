# Value-Based Bidding for pLTV & Margin Optimization

GPU-accelerated system that computes a real-time **Expected Net Contribution Margin** (`V_bid`) for every conversion and ships it
to Google Ads (OCI + RETRACTION/RESTATEMENT adjustments) and Meta CAPI, so tROAS bidding optimizes *profit* instead of gross revenue.

> **All data is synthetic** (Hospitality + High-Ticket Retail generator). Metrics demonstrate the mechanics; they are not
> real-world performance claims. The gross-vs-VBB comparison is a *stylised* fixed-budget replay (see [Simulation](#bidding-simulation-method)).

## Architecture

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

## Math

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

## Results (time-ordered 15% holdout, n = 18,000)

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

![model comparison](output/plots/model_comparison.png)
![cancel calibration](output/plots/calibration_cancel.png) ![repeat calibration](output/plots/calibration_repeat.png)
![decile lift](output/plots/decile_lift.png) ![tweedie residuals](output/plots/tweedie_residuals.png)

### Bidding simulation method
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

tROAS recalibration: gross 4.00 → **net 1.20** (ΣV_bid/ΣG = 0.300). ![gross vs vbb](output/plots/gross_vs_vbb.png) ![by channel](output/plots/by_channel_roas.png)

### GPU benchmark (RTX 3090 24 GB, 120k rows, 18 epochs before early stop)

| | GPU | CPU | speed-up |
|---|---|---|---|
| PyTorch net (s/epoch) | 0.68 | 2.83 | **4.2×** |
| XGBoost 3-stage (s) | 1.5 | 1.9 | 1.26× (data too small for large GPU gains) |
| Inference (rows/s, 100k) | PyTorch 219k · XGBoost 264k | | |

Peak VRAM for PyTorch training: 79.5 MiB. Both fall back to CPU automatically (`VBB_FORCE_CPU=1` or no CUDA).

## Quick start
```bash
pip install -r requirements.txt && python -m playwright install chromium
python scripts/run_pipeline.py            # data → train → evaluate → plots → OCI payloads  (~1.5 min on RTX 3090)
python -m src.api.app                     # API :5000, docs at /apidocs
streamlit run ui/streamlit_app.py         # UI :8501
python scripts/build_flows.py             # end-to-end flow traces → output/metrics/e2e_flows.{md,json}
python scripts/verify_e2e.py              # pytest + live API checks + Playwright screenshots (all tabs + 4 flows)
```
Pipeline flags: `--rows N`, `--epochs N`, `--cpu`, `--no-bench`.

## API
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

![swagger](output/screenshots/00_swagger_apidocs.png)

## UI
Six tabs: executive overview, live scorer, diagnostics, batch lab, OCI inspector, **end-to-end flow**.

| | |
|---|---|
| ![t1](output/screenshots/01_executive_overview.png) | ![t2](output/screenshots/02_live_scorer_waterfall.png) |
| ![t3](output/screenshots/03_model_diagnostics.png) | ![t4](output/screenshots/04_batch_signal_shaping.png) |
| ![t5](output/screenshots/05_oci_inspector.png) | ![t6](output/screenshots/06_end_to_end_flow_A.png) |

## End-to-end flow (Streamlit tab 6)

Tab **6 · End-to-End Flow** traces real holdout conversions through every stage: **1** ingest & features → **2** GPU model scoring → **3** VBB valuation → **4** guardrails → **5** OCI payloads → **6** post-conversion event (RETRACTION / RESTATEMENT / realised outcome). Each stage shows its own metrics, each example and flow ends with overall metrics, and the tab closes with all-example and holdout-wide numbers. Regenerate the full trace with `python scripts/build_flows.py` → [`output/metrics/e2e_flows.md`](output/metrics/e2e_flows.md) / `.json`.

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
| ![A](output/screenshots/06_end_to_end_flow_A.png) | ![B](output/screenshots/06_end_to_end_flow_B.png) |
| **Flow C · restatement** | **Flow D · guardrails** |
| ![C](output/screenshots/06_end_to_end_flow_C.png) | ![D](output/screenshots/06_end_to_end_flow_D.png) |

## tROAS rollout checklist
- [ ] Conversion action for `V_bid` created **separately** (don't overwrite the gross action) and set as primary only for the test arm.
- [ ] Shadow mode: upload `V_bid` for 2–4 weeks; confirm ΣV_bid/ΣG matches the ratio used for the tROAS translation.
- [ ] Set the new target = gross tROAS × ΣV_bid/ΣG; expect a learning period (typically 1–2 weeks) after the switch.
- [ ] Run a 50/50 campaign experiment (draft/experiment) on *realized* net margin, not platform-reported value.
- [ ] Verify floor/cap: <1–2% floored; whale cap hit rate low; consider bucketing only for low-volume campaigns.
- [ ] Wire cancellations → RETRACTION and upgrades → RESTATEMENT (Google needs the original `orderId`; adjustments must follow the original upload, allow for processing lag).
- [ ] Monitor drift (ΣV̂/ΣV_actual in 0.9–1.1) weekly; retrain on matured (≥90-day) cohorts; use censoring weights for recent ones.
- [ ] Review consent/PII: only SHA-256-normalized identifiers are sent.

## Notes & known limits
- Google conversion action IDs, customer ID and Meta pixel in `config/config.yaml` are placeholders; payloads are schema-shaped but never sent anywhere.
- GPU inference runs on one dedicated thread (`ScoringService._pool`): XGBoost/CUDA hard-crashed the Flask process when a second request thread touched the booster.
- Flask's built-in server is used for the demo; run behind gunicorn/waitress (single GPU worker) in production.
- Out of scope: Docker/NVIDIA Container Toolkit setup, B2B/SaaS ($0 checkout) variant.
