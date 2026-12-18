# End-to-end flows (holdout examples)

Examples are real holdout conversions picked by rule (illustrative, not random); the holdout-wide block at the end is the evidence.

## Flow A · Kept, high-value booking

_A healthy conversion is scored, uploaded at its margin-based value and is never cancelled; the 90-day repeat is the upside._

### A1 · Hospitality, Gold/Platinum loyalty (`CNV-00085757`)

**1 · Ingest & features** — Hospitality · Suite/Pro · Paid Search Non-Brand · lead 18d · promo 0%

| metric | value |
|---|---|
| gross_value $ | 1,331.77 |
| margin rate | 0.484 |
| variable cost $ | 80.77 |
| immediate margin before risk $ | 563.67 |
| margin / gross | 0.423 |
| lead time (d) | 18 |
| refundable | 1 |
| promo % | 0 |

**2 · Model scoring (GPU)** — xgboost hurdle: P(cancel), P(repeat | stay), E[repeat margin]

| metric | value |
|---|---|
| P(cancel) | 0.2682 |
| holdout observed cancel rate @ this P | 0.2863 |
| P(repeat | stay) | 0.313 |
| holdout observed repeat rate @ this P | 0.2963 |
| E[repeat margin] $ | 589.53 |
| head AUROC cancel / repeat | 0.738 / 0.719 |
| head Brier cancel / repeat | 0.160 / 0.131 |
| calibration drift cancel / repeat | 1.001 / 0.974 |
| inference latency ms | 67.80 |

**3 · VBB valuation** — V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ

| metric | value |
|---|---|
| immediate net margin $ | 412.51 |
| cancel haircut $ | 151.17 |
| pLTV uplift (γ=0.90) $ | 121.54 |
| V_raw $ | 534.04 |
| V_raw percentile in holdout | 88.8% |
| holdout Spearman(V̂, V_actual) | 0.692 |
| holdout top-decile lift | 5.64 |
| holdout value drift ΣV̂/ΣV | 0.959 |

**4 · Guardrails** — clamp to [$0.50, $2,500] · reason: none

| metric | value |
|---|---|
| V_raw $ | 534.04 |
| V_bid $ | 534.04 |
| clamped | no |
| clamp reason | none |
| clamp adjustment $ | -0 |
| holdout floored share | 13.1% |
| holdout capped share | 0.48% |

**5 · OCI payloads** — Google UploadClickConversions + Meta CAPI Purchase

| metric | value |
|---|---|
| schema checks passed | 6/6 |
| google required keys | ✓ |
| google datetime format | ✓ |
| google value == V_bid | ✓ |
| identifier is SHA-256 | ✓ |
| meta Purchase + value | ✓ |
| meta predicted_ltv present | ✓ |

**6 · Post-conversion event** — No adjustment (booking kept)

| metric | value |
|---|---|
| realised repeat margin 90d $ | 0 |
| repeat happened | no |
| pLTV predicted $ | 121.54 |

**Overall · this example**

| metric | value |
|---|---|
| V_bid $ | 534.04 |
| V_actual $ | 563.67 |
| gross signal $ | 1,331.77 |
| |V_bid − V_actual| $ | 29.63 |
| |gross − V_actual| $ | 768.10 |
| error reduction vs gross | 96.1% |
| V_bid / V_actual | 0.947 |
| stage checks passed | 6/6 payload · unclamped |
| end-to-end ms | 67.80 |

### A2 · High-ticket retail, Pro/Flagship (`CNV-00027885`)

**1 · Ingest & features** — High-Ticket Retail · Penthouse/Flagship · Paid Search Brand · lead 21d · promo 0%

| metric | value |
|---|---|
| gross_value $ | 1,669.16 |
| margin rate | 0.441 |
| variable cost $ | 90.39 |
| immediate margin before risk $ | 645.21 |
| margin / gross | 0.387 |
| lead time (d) | 21 |
| refundable | 0 |
| promo % | 0 |

**2 · Model scoring (GPU)** — xgboost hurdle: P(cancel), P(repeat | stay), E[repeat margin]

| metric | value |
|---|---|
| P(cancel) | 0.1155 |
| holdout observed cancel rate @ this P | 0.1266 |
| P(repeat | stay) | 0.2049 |
| holdout observed repeat rate @ this P | 0.199 |
| E[repeat margin] $ | 738.83 |
| head AUROC cancel / repeat | 0.738 / 0.719 |
| head Brier cancel / repeat | 0.160 / 0.131 |
| calibration drift cancel / repeat | 1.001 / 0.974 |
| inference latency ms | 20.20 |

**3 · VBB valuation** — V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ

| metric | value |
|---|---|
| immediate net margin $ | 570.71 |
| cancel haircut $ | 74.50 |
| pLTV uplift (γ=0.90) $ | 120.53 |
| V_raw $ | 691.23 |
| V_raw percentile in holdout | 91.9% |
| holdout Spearman(V̂, V_actual) | 0.692 |
| holdout top-decile lift | 5.64 |
| holdout value drift ΣV̂/ΣV | 0.959 |

**4 · Guardrails** — clamp to [$0.50, $2,500] · reason: none

| metric | value |
|---|---|
| V_raw $ | 691.23 |
| V_bid $ | 691.23 |
| clamped | no |
| clamp reason | none |
| clamp adjustment $ | -0 |
| holdout floored share | 13.1% |
| holdout capped share | 0.48% |

**5 · OCI payloads** — Google UploadClickConversions + Meta CAPI Purchase

| metric | value |
|---|---|
| schema checks passed | 6/6 |
| google required keys | ✓ |
| google datetime format | ✓ |
| google value == V_bid | ✓ |
| identifier is SHA-256 | ✓ |
| meta Purchase + value | ✓ |
| meta predicted_ltv present | ✓ |

**6 · Post-conversion event** — No adjustment (booking kept)

| metric | value |
|---|---|
| realised repeat margin 90d $ | 483.34 |
| repeat happened | yes |
| pLTV predicted $ | 120.53 |

**Overall · this example**

| metric | value |
|---|---|
| V_bid $ | 691.23 |
| V_actual $ | 1,128.55 |
| gross signal $ | 1,669.16 |
| |V_bid − V_actual| $ | 437.32 |
| |gross − V_actual| $ | 540.61 |
| error reduction vs gross | 19.1% |
| V_bid / V_actual | 0.612 |
| stage checks passed | 6/6 payload · unclamped |
| end-to-end ms | 20.20 |

**Flow A overall**

| metric | value |
|---|---|
| examples | 2 |
| Σ V_bid $ | 1,225.27 |
| Σ V_actual $ | 1,692.22 |
| MAE VBB $ | 233.47 |
| MAE gross signal $ | 654.36 |
| payload checks | 12/12 |

## Flow B · High cancellation risk → RETRACTION

_A refundable, long-lead, promo-heavy booking is haircut at upload time; when it later cancels, a RETRACTION removes the value._

### B1 · Hospitality, refundable + long lead (`CNV-00006541`)

**1 · Ingest & features** — Hospitality · Suite/Pro · Performance Max · lead 45d · promo 4%

| metric | value |
|---|---|
| gross_value $ | 1,427.25 |
| margin rate | 0.442 |
| variable cost $ | 93.77 |
| immediate margin before risk $ | 537.22 |
| margin / gross | 0.376 |
| lead time (d) | 45 |
| refundable | 1 |
| promo % | 4.10 |

**2 · Model scoring (GPU)** — xgboost hurdle: P(cancel), P(repeat | stay), E[repeat margin]

| metric | value |
|---|---|
| P(cancel) | 0.5073 |
| holdout observed cancel rate @ this P | 0.5124 |
| P(repeat | stay) | 0.1722 |
| holdout observed repeat rate @ this P | 0.1588 |
| E[repeat margin] $ | 475.96 |
| head AUROC cancel / repeat | 0.738 / 0.719 |
| head Brier cancel / repeat | 0.160 / 0.131 |
| calibration drift cancel / repeat | 1.001 / 0.974 |
| inference latency ms | 18.90 |

**3 · VBB valuation** — V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ

| metric | value |
|---|---|
| immediate net margin $ | 264.68 |
| cancel haircut $ | 272.54 |
| pLTV uplift (γ=0.90) $ | 36.34 |
| V_raw $ | 301.02 |
| V_raw percentile in holdout | 80.5% |
| holdout Spearman(V̂, V_actual) | 0.692 |
| holdout top-decile lift | 5.64 |
| holdout value drift ΣV̂/ΣV | 0.959 |

**4 · Guardrails** — clamp to [$0.50, $2,500] · reason: none

| metric | value |
|---|---|
| V_raw $ | 301.02 |
| V_bid $ | 301.02 |
| clamped | no |
| clamp reason | none |
| clamp adjustment $ | 0 |
| holdout floored share | 13.1% |
| holdout capped share | 0.48% |

**5 · OCI payloads** — Google UploadClickConversions + Meta CAPI Purchase

| metric | value |
|---|---|
| schema checks passed | 6/6 |
| google required keys | ✓ |
| google datetime format | ✓ |
| google value == V_bid | ✓ |
| identifier is SHA-256 | ✓ |
| meta Purchase + value | ✓ |
| meta predicted_ltv present | ✓ |

**6 · Post-conversion event** — Cancellation → RETRACTION

| metric | value |
|---|---|
| value removed (V_bid) $ | 301.02 |
| value a gross-bidding system would retract $ | 1,427.25 |
| over-credit avoided vs gross $ | 1,126.23 |
| residual value after retraction $ | 0 |

**Overall · this example**

| metric | value |
|---|---|
| V_bid $ | 301.02 |
| V_actual $ | 0 |
| gross signal $ | 1,427.25 |
| |V_bid − V_actual| $ | 301.02 |
| |gross − V_actual| $ | 1,427.25 |
| error reduction vs gross | 78.9% |
| V_bid / V_actual | n/a (V_actual = 0) |
| stage checks passed | 6/6 payload · unclamped |
| end-to-end ms | 18.90 |

### B2 · Retail, promo-heavy cancel (`CNV-00110109`)

**1 · Ingest & features** — High-Ticket Retail · Suite/Pro · Performance Max · lead 24d · promo 24%

| metric | value |
|---|---|
| gross_value $ | 634.34 |
| margin rate | 0.262 |
| variable cost $ | 41.02 |
| immediate margin before risk $ | 125.11 |
| margin / gross | 0.197 |
| lead time (d) | 24 |
| refundable | 1 |
| promo % | 23.80 |

**2 · Model scoring (GPU)** — xgboost hurdle: P(cancel), P(repeat | stay), E[repeat margin]

| metric | value |
|---|---|
| P(cancel) | 0.4404 |
| holdout observed cancel rate @ this P | 0.4489 |
| P(repeat | stay) | 0.0504 |
| holdout observed repeat rate @ this P | 0.0688 |
| E[repeat margin] $ | 166.57 |
| head AUROC cancel / repeat | 0.738 / 0.719 |
| head Brier cancel / repeat | 0.160 / 0.131 |
| calibration drift cancel / repeat | 1.001 / 0.974 |
| inference latency ms | 18.30 |

**3 · VBB valuation** — V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ

| metric | value |
|---|---|
| immediate net margin $ | 70.01 |
| cancel haircut $ | 55.10 |
| pLTV uplift (γ=0.90) $ | 4.22 |
| V_raw $ | 74.24 |
| V_raw percentile in holdout | 52.7% |
| holdout Spearman(V̂, V_actual) | 0.692 |
| holdout top-decile lift | 5.64 |
| holdout value drift ΣV̂/ΣV | 0.959 |

**4 · Guardrails** — clamp to [$0.50, $2,500] · reason: none

| metric | value |
|---|---|
| V_raw $ | 74.24 |
| V_bid $ | 74.24 |
| clamped | no |
| clamp reason | none |
| clamp adjustment $ | 0 |
| holdout floored share | 13.1% |
| holdout capped share | 0.48% |

**5 · OCI payloads** — Google UploadClickConversions + Meta CAPI Purchase

| metric | value |
|---|---|
| schema checks passed | 6/6 |
| google required keys | ✓ |
| google datetime format | ✓ |
| google value == V_bid | ✓ |
| identifier is SHA-256 | ✓ |
| meta Purchase + value | ✓ |
| meta predicted_ltv present | ✓ |

**6 · Post-conversion event** — Cancellation → RETRACTION

| metric | value |
|---|---|
| value removed (V_bid) $ | 74.24 |
| value a gross-bidding system would retract $ | 634.34 |
| over-credit avoided vs gross $ | 560.10 |
| residual value after retraction $ | 0 |

**Overall · this example**

| metric | value |
|---|---|
| V_bid $ | 74.24 |
| V_actual $ | 0 |
| gross signal $ | 634.34 |
| |V_bid − V_actual| $ | 74.24 |
| |gross − V_actual| $ | 634.34 |
| error reduction vs gross | 88.3% |
| V_bid / V_actual | n/a (V_actual = 0) |
| stage checks passed | 6/6 payload · unclamped |
| end-to-end ms | 18.30 |

**Flow B overall**

| metric | value |
|---|---|
| examples | 2 |
| Σ V_bid $ | 375.26 |
| Σ V_actual $ | 0 |
| MAE VBB $ | 187.63 |
| MAE gross signal $ | 1,030.80 |
| payload checks | 12/12 |

## Flow C · Guest upgrade → RESTATEMENT

_After upload the guest/customer upgrades tier; the order is re-scored and a RESTATEMENT raises the uploaded value._

### C1 · Hospitality Deluxe → Suite (`CNV-00053753`)

**1 · Ingest & features** — Hospitality · Deluxe/Mid · Performance Max · lead 4d · promo 9%

| metric | value |
|---|---|
| gross_value $ | 742.63 |
| margin rate | 0.385 |
| variable cost $ | 81.18 |
| immediate margin before risk $ | 204.88 |
| margin / gross | 0.276 |
| lead time (d) | 4 |
| refundable | 1 |
| promo % | 8.90 |

**2 · Model scoring (GPU)** — xgboost hurdle: P(cancel), P(repeat | stay), E[repeat margin]

| metric | value |
|---|---|
| P(cancel) | 0.4404 |
| holdout observed cancel rate @ this P | 0.4494 |
| P(repeat | stay) | 0.0855 |
| holdout observed repeat rate @ this P | 0.0873 |
| E[repeat margin] $ | 173.45 |
| head AUROC cancel / repeat | 0.738 / 0.719 |
| head Brier cancel / repeat | 0.160 / 0.131 |
| calibration drift cancel / repeat | 1.001 / 0.974 |
| inference latency ms | 18.40 |

**3 · VBB valuation** — V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ

| metric | value |
|---|---|
| immediate net margin $ | 114.65 |
| cancel haircut $ | 90.23 |
| pLTV uplift (γ=0.90) $ | 7.46 |
| V_raw $ | 122.11 |
| V_raw percentile in holdout | 62.6% |
| holdout Spearman(V̂, V_actual) | 0.692 |
| holdout top-decile lift | 5.64 |
| holdout value drift ΣV̂/ΣV | 0.959 |

**4 · Guardrails** — clamp to [$0.50, $2,500] · reason: none

| metric | value |
|---|---|
| V_raw $ | 122.11 |
| V_bid $ | 122.11 |
| clamped | no |
| clamp reason | none |
| clamp adjustment $ | -0 |
| holdout floored share | 13.1% |
| holdout capped share | 0.48% |

**5 · OCI payloads** — Google UploadClickConversions + Meta CAPI Purchase

| metric | value |
|---|---|
| schema checks passed | 6/6 |
| google required keys | ✓ |
| google datetime format | ✓ |
| google value == V_bid | ✓ |
| identifier is SHA-256 | ✓ |
| meta Purchase + value | ✓ |
| meta predicted_ltv present | ✓ |

**6 · Post-conversion event** — Upgrade Deluxe/Mid → Suite/Pro → RESTATEMENT

| metric | value |
|---|---|
| upgraded gross $ | 1,136.81 |
| upgraded P(cancel) | 0.4437 |
| original V_bid $ | 122.11 |
| restated V_bid $ | 256.15 |
| Δ value $ | 134.04 |
| Δ value % | +109.8% |

**Overall · this example**

| metric | value |
|---|---|
| V_bid $ | 122.11 |
| V_actual $ | 204.88 |
| gross signal $ | 742.63 |
| |V_bid − V_actual| $ | 82.77 |
| |gross − V_actual| $ | 537.75 |
| error reduction vs gross | 84.6% |
| V_bid / V_actual | 0.596 |
| stage checks passed | 6/6 payload · unclamped |
| end-to-end ms | 18.40 |

### C2 · Retail Mid → Pro (`CNV-00104310`)

**1 · Ingest & features** — High-Ticket Retail · Deluxe/Mid · Paid Search Brand · lead 6d · promo 0%

| metric | value |
|---|---|
| gross_value $ | 383.90 |
| margin rate | 0.311 |
| variable cost $ | 34.38 |
| immediate margin before risk $ | 84.90 |
| margin / gross | 0.221 |
| lead time (d) | 6 |
| refundable | 1 |
| promo % | 0 |

**2 · Model scoring (GPU)** — xgboost hurdle: P(cancel), P(repeat | stay), E[repeat margin]

| metric | value |
|---|---|
| P(cancel) | 0.1624 |
| holdout observed cancel rate @ this P | 0.157 |
| P(repeat | stay) | 0.1233 |
| holdout observed repeat rate @ this P | 0.1203 |
| E[repeat margin] $ | 81.35 |
| head AUROC cancel / repeat | 0.738 / 0.719 |
| head Brier cancel / repeat | 0.160 / 0.131 |
| calibration drift cancel / repeat | 1.001 / 0.974 |
| inference latency ms | 18.30 |

**3 · VBB valuation** — V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ

| metric | value |
|---|---|
| immediate net margin $ | 71.11 |
| cancel haircut $ | 13.79 |
| pLTV uplift (γ=0.90) $ | 7.56 |
| V_raw $ | 78.67 |
| V_raw percentile in holdout | 54.0% |
| holdout Spearman(V̂, V_actual) | 0.692 |
| holdout top-decile lift | 5.64 |
| holdout value drift ΣV̂/ΣV | 0.959 |

**4 · Guardrails** — clamp to [$0.50, $2,500] · reason: none

| metric | value |
|---|---|
| V_raw $ | 78.67 |
| V_bid $ | 78.67 |
| clamped | no |
| clamp reason | none |
| clamp adjustment $ | -0 |
| holdout floored share | 13.1% |
| holdout capped share | 0.48% |

**5 · OCI payloads** — Google UploadClickConversions + Meta CAPI Purchase

| metric | value |
|---|---|
| schema checks passed | 6/6 |
| google required keys | ✓ |
| google datetime format | ✓ |
| google value == V_bid | ✓ |
| identifier is SHA-256 | ✓ |
| meta Purchase + value | ✓ |
| meta predicted_ltv present | ✓ |

**6 · Post-conversion event** — Upgrade Deluxe/Mid → Suite/Pro → RESTATEMENT

| metric | value |
|---|---|
| upgraded gross $ | 616.66 |
| upgraded P(cancel) | 0.1624 |
| original V_bid $ | 78.67 |
| restated V_bid $ | 174.93 |
| Δ value $ | 96.26 |
| Δ value % | +122.4% |

**Overall · this example**

| metric | value |
|---|---|
| V_bid $ | 78.67 |
| V_actual $ | 84.90 |
| gross signal $ | 383.90 |
| |V_bid − V_actual| $ | 6.23 |
| |gross − V_actual| $ | 299.00 |
| error reduction vs gross | 97.9% |
| V_bid / V_actual | 0.927 |
| stage checks passed | 6/6 payload · unclamped |
| end-to-end ms | 18.30 |

**Flow C overall**

| metric | value |
|---|---|
| examples | 2 |
| Σ V_bid $ | 200.78 |
| Σ V_actual $ | 289.78 |
| MAE VBB $ | 44.50 |
| MAE gross signal $ | 418.38 |
| payload checks | 12/12 |

## Flow D · Guardrails: floor & whale cap

_Negative-margin conversions are floored to V_min so tROAS keeps them; whale outliers are capped at V_max to protect pacing._

### D1 · Floor: negative-margin retail (`CNV-00041088`)

**1 · Ingest & features** — High-Ticket Retail · Standard/Base · Paid Search Brand · lead 6d · promo 2%

| metric | value |
|---|---|
| gross_value $ | 287.72 |
| margin rate | 0.12 |
| variable cost $ | 63.91 |
| immediate margin before risk $ | -29.38 |
| margin / gross | -0.102 |
| lead time (d) | 6 |
| refundable | 0 |
| promo % | 1.60 |

**2 · Model scoring (GPU)** — xgboost hurdle: P(cancel), P(repeat | stay), E[repeat margin]

| metric | value |
|---|---|
| P(cancel) | 0.062 |
| holdout observed cancel rate @ this P | 0.073 |
| P(repeat | stay) | 0.1504 |
| holdout observed repeat rate @ this P | 0.1411 |
| E[repeat margin] $ | 16.86 |
| head AUROC cancel / repeat | 0.738 / 0.719 |
| head Brier cancel / repeat | 0.160 / 0.131 |
| calibration drift cancel / repeat | 1.001 / 0.974 |
| inference latency ms | 18.30 |

**3 · VBB valuation** — V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ

| metric | value |
|---|---|
| immediate net margin $ | -27.56 |
| cancel haircut $ | -1.82 |
| pLTV uplift (γ=0.90) $ | 2.14 |
| V_raw $ | -25.42 |
| V_raw percentile in holdout | 0.0% |
| holdout Spearman(V̂, V_actual) | 0.692 |
| holdout top-decile lift | 5.64 |
| holdout value drift ΣV̂/ΣV | 0.959 |

**4 · Guardrails** — clamp to [$0.50, $2,500] · reason: floor

| metric | value |
|---|---|
| V_raw $ | -25.42 |
| V_bid $ | 0.5 |
| clamped | yes |
| clamp reason | floor |
| clamp adjustment $ | 25.92 |
| holdout floored share | 13.1% |
| holdout capped share | 0.48% |

**5 · OCI payloads** — Google UploadClickConversions + Meta CAPI Purchase

| metric | value |
|---|---|
| schema checks passed | 6/6 |
| google required keys | ✓ |
| google datetime format | ✓ |
| google value == V_bid | ✓ |
| identifier is SHA-256 | ✓ |
| meta Purchase + value | ✓ |
| meta predicted_ltv present | ✓ |

**6 · Post-conversion event** — No adjustment (booking kept)

| metric | value |
|---|---|
| realised repeat margin 90d $ | 0 |
| repeat happened | no |
| pLTV predicted $ | 2.14 |

**Overall · this example**

| metric | value |
|---|---|
| V_bid $ | 0.5 |
| V_actual $ | -29.38 |
| gross signal $ | 287.72 |
| |V_bid − V_actual| $ | 29.88 |
| |gross − V_actual| $ | 317.10 |
| error reduction vs gross | 90.6% |
| V_bid / V_actual | n/a (V_actual = 0) |
| stage checks passed | 6/6 payload · clamped |
| end-to-end ms | 18.30 |

### D2 · Cap: whale Penthouse (`CNV-00038444`)

**1 · Ingest & features** — Hospitality · Penthouse/Flagship · Paid Search Non-Brand · lead 3d · promo 0%

| metric | value |
|---|---|
| gross_value $ | 7,676.93 |
| margin rate | 0.589 |
| variable cost $ | 330.05 |
| immediate margin before risk $ | 4,191.66 |
| margin / gross | 0.546 |
| lead time (d) | 3 |
| refundable | 1 |
| promo % | 0 |

**2 · Model scoring (GPU)** — xgboost hurdle: P(cancel), P(repeat | stay), E[repeat margin]

| metric | value |
|---|---|
| P(cancel) | 0.4353 |
| holdout observed cancel rate @ this P | 0.4497 |
| P(repeat | stay) | 0.1233 |
| holdout observed repeat rate @ this P | 0.1203 |
| E[repeat margin] $ | 3,040.72 |
| head AUROC cancel / repeat | 0.738 / 0.719 |
| head Brier cancel / repeat | 0.160 / 0.131 |
| calibration drift cancel / repeat | 1.001 / 0.974 |
| inference latency ms | 18.30 |

**3 · VBB valuation** — V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ

| metric | value |
|---|---|
| immediate net margin $ | 2,366.84 |
| cancel haircut $ | 1,824.82 |
| pLTV uplift (γ=0.90) $ | 190.59 |
| V_raw $ | 2,557.44 |
| V_raw percentile in holdout | 99.5% |
| holdout Spearman(V̂, V_actual) | 0.692 |
| holdout top-decile lift | 5.64 |
| holdout value drift ΣV̂/ΣV | 0.959 |

**4 · Guardrails** — clamp to [$0.50, $2,500] · reason: cap

| metric | value |
|---|---|
| V_raw $ | 2,557.44 |
| V_bid $ | 2,500.00 |
| clamped | yes |
| clamp reason | cap |
| clamp adjustment $ | -57.44 |
| holdout floored share | 13.1% |
| holdout capped share | 0.48% |

**5 · OCI payloads** — Google UploadClickConversions + Meta CAPI Purchase

| metric | value |
|---|---|
| schema checks passed | 6/6 |
| google required keys | ✓ |
| google datetime format | ✓ |
| google value == V_bid | ✓ |
| identifier is SHA-256 | ✓ |
| meta Purchase + value | ✓ |
| meta predicted_ltv present | ✓ |

**6 · Post-conversion event** — No adjustment (booking kept)

| metric | value |
|---|---|
| realised repeat margin 90d $ | 0 |
| repeat happened | no |
| pLTV predicted $ | 190.59 |

**Overall · this example**

| metric | value |
|---|---|
| V_bid $ | 2,500.00 |
| V_actual $ | 4,191.66 |
| gross signal $ | 7,676.93 |
| |V_bid − V_actual| $ | 1,691.66 |
| |gross − V_actual| $ | 3,485.27 |
| error reduction vs gross | 51.5% |
| V_bid / V_actual | 0.596 |
| stage checks passed | 6/6 payload · clamped |
| end-to-end ms | 18.30 |

**Flow D overall**

| metric | value |
|---|---|
| examples | 2 |
| Σ V_bid $ | 2,500.50 |
| Σ V_actual $ | 4,162.28 |
| MAE VBB $ | 860.77 |
| MAE gross signal $ | 1,901.19 |
| payload checks | 12/12 |

## Overall · all examples

| metric | value |
|---|---|
| examples | 8 |
| MAE VBB $ | 331.59 |
| MAE gross signal $ | 1,001.18 |
| error reduction vs gross | 66.9% |
| payload schema checks | 48/48 |
| mean P(cancel) of examples | 0.304 |
| actual cancel share of examples | 0.25 |

## Holdout-wide reference

| metric | value |
|---|---|
| model | xgboost |
| n_holdout | 18000 |
| auroc_cancel | 0.7378 |
| brier_cancel | 0.1605 |
| drift_cancel | 1.00 |
| auroc_repeat | 0.7194 |
| brier_repeat | 0.1308 |
| drift_repeat | 0.9743 |
| tweedie_deviance | 7.18 |
| spearman_vbb | 0.6916 |
| spearman_gross | 0.5896 |
| mae_vbb | 125.68 |
| mae_gross_signal | 504.15 |
| value_drift | 0.9593 |
| floored_share | 0.1313 |
| capped_share | 0.004778 |
| top_decile_lift | 5.64 |
| net_margin_uplift_pct | 0.2215 |
| net_profit_uplift_pct | 0.2434 |
| wasted_share_gross | 0.3041 |
| wasted_share_vbb | 0.2155 |
| net_margin_roas_gross | 11.11 |
| net_margin_roas_vbb | 13.58 |
| net_troas | 1.20 |
| gross_troas | 4.00 |