# Fintech & Credit-Card Acquisition — Expected-Approved-Value RTB Bidder

GPU-accelerated programmatic bidding for credit-card acquisition. It solves **adverse selection**: subprime / cash-advance
inventory has the *best* click and application rates but is almost never approved by underwriting, so a classic CPA bidder
overpays for it. This system bids on **Expected Approved Value** instead.

```
V_imp(x) = pCTR(x) · pCVR(x) · pApproval(x) · E[V_bounty(x)]          (per impression; ×1000 for CPM)
b*(x)    = argmax_{0≤b≤V_imp} (V_imp − b) · F_win(b | x)               (censored first-price shading)
b_final  = b*(x) / (1 + λ_t) · m_breaker(x)                            (PID pacing + OE circuit breaker)
```

## Architecture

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
| `src/ui/streamlit_app.py` | 5-tab dashboard |
| `scripts/` , `run_all.py` | End-to-end run + Playwright verification |

## Mathematical formulation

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

## Setup & run

```bash
pip install -r requirements.txt            # CUDA build of PyTorch recommended; python -m playwright install chromium
python run_all.py                          # data -> train -> pytest -> API+UI -> Playwright -> shutdown
#  or: bash scripts/run_e2e_pipeline.sh
python run_all.py --reuse-data --skip-train --skip-tests   # only start servers + verify
```
Manual: `python src/api/flask_app.py` (port 5000), `streamlit run src/ui/streamlit_app.py` (port 8501), `pytest tests -q`.
All artefacts land in `output/{data,models,metrics,plots,screenshots,logs}` (data/models/logs are git-ignored).

## API (Swagger UI at `http://127.0.0.1:5000/apidocs/`)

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
Also: `GET /api/v1/model/metrics`, `GET /api/v1/circuit-breaker`, `POST /api/v1/circuit-breaker/inject|reset`.
A `/api/v1/bid` response carries `pCTR, pCVR, pApproval, expected_bounty, gross_ev_cpm, optimal_shaded_bid_cpm, final_paced_bid_cpm,
win_probability, bid_decision, inference_latency_ms` (see `output/logs/sample_bid_response.json`).

**Latency / device note.** At startup the engine benchmarks batch-size-1 on CUDA and CPU and routes single requests to the faster one
(on this RTX 3090: CPU ≈ 1.1 ms vs CUDA ≈ 4.1 ms because of kernel-launch overhead; both are under the 15 ms SLA). Batches ≥ 8 and the
replay always run on the GPU. `torch.compile` is attempted only where Triton exists (not on stock Windows); CuPy is used for the grid search
when installed, otherwise the identical torch-CUDA kernel runs.

## Results (held-out days; numbers from this repo's run, single seed)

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

### Plots (`output/plots/`)
`cpa_trap_funnel.png` · `calibration_curves.png` · `model_comparison.png` · `bid_shading_curves.png` · `replay_comparison.png` · `pid_pacing.png` ·
`oe_ratio.png` · `ecoa_air.png` · `delayed_feedback_ablation.png` · `training_curves.png`

![funnel](output/plots/cpa_trap_funnel.png)
![replay](output/plots/replay_comparison.png)

### Screenshots (`output/screenshots/`, captured by Playwright)
![swagger](output/screenshots/swagger_apidocs.png)
![tab1](output/screenshots/tab1_live_bid_simulator.png)
![tab2](output/screenshots/tab2_adverse_selection_replay.png)
![tab3](output/screenshots/tab3_model_diagnostics.png)
![tab4](output/screenshots/tab4_circuit_breaker.png)
![tab5](output/screenshots/tab5_fair_lending_ecoa.png)

## Caveats
* Data is synthetic; labels are drawn for every impression (full-information), the auction log is then censored for training.
* Replay assumes first-price payment at own bid and instantaneous decision feedback to the circuit breaker.
* The PID λ sits at its lower bound in the default replay because the approval-aware bidder is not budget-constrained (it only buys positive-surplus inventory).
