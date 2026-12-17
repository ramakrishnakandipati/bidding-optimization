# GPU-Accelerated Mobile Gaming UA Bidding System (pIPM × pLTV + Censored Bid Shading)

End-to-end **real-time bidding and player-valuation platform for mobile-game user acquisition (UA)**. For every ad impression offered in a first-price auction it answers three questions in about one millisecond on the GPU:

1. **How likely is this impression to become an install?** → `pIPM` (installs per impression).
2. **How much will that player be worth?** → `pLTV` (predicted 7-day and 30-day lifetime value, including the rare "whales" who generate most revenue).
3. **What is the best price to bid?** → a *shaded* bid that maximises expected profit, paced so that the daily budget lasts all day.

Everything runs on synthetic but realistic data (150 k OpenRTB-style impressions with iOS SKAdNetwork vs Android GAID cohorts) and is fully reproducible with `python run_all.py`. All numbers in this file come from the latest verified run.

## Contents

1. [System architecture](#1-system-architecture)
2. [End-to-end flow with worked examples](#2-end-to-end-flow-with-worked-examples)
3. [Stage-by-stage description](#3-stage-by-stage-description)
4. [Mathematical reference (formulas and parameters)](#4-mathematical-reference-formulas-and-parameters)
5. [Repository layout and quick start](#5-repository-layout-and-quick-start)
6. [Benchmarks](#6-benchmarks-measured-on-this-machine)
7. [REST API](#7-rest-api-swagger-ui-at-apidocs)
8. [Streamlit command center](#8-streamlit-ua-command-center)
9. [Diagnostic plots](#9-diagnostic-plots-300-dpi-outputplots)
10. [Design notes and honest caveats](#10-design-notes--honest-caveats)

> **Reading guide.** Section 1 is the big picture, Section 2 follows two concrete impressions through the system, Section 3 explains each stage in depth, and Section 4 defines every symbol in the formulas.
> A glossary of domain terms and abbreviations is also in the presentation deck (`presentation/UA_Bidding_System_End_to_End.pptx`).

---

## 1. System architecture

![System architecture](docs/diagrams/architecture.png)

The system is a classic **train offline, serve online** design with five layers:

| # | Layer | What lives here | Main files |
|---|---|---|---|
| 1 | **Data** | A simulator writes three joined tables: the impression and auction log, MMP postbacks (revenue at D7/D30) and D0/D1 in-game telemetry. Ground-truth columns (`gt_*`) are kept only for evaluation. | `src/data/synthetic_generator.py`, `src/data/features.py` |
| 2 | **Offline training** | One pipeline trains the teacher, the student, the survival shader and the calibrators, then evaluates everything and renders 12 plots. | `src/pipeline/train_pipeline.py`, `src/models/*` |
| 3 | **Artifacts** | Model weights, the feature encoder (vocabularies) and calibrator parameters. Training and serving share the *same* encoder file, so there is no train/serve skew. | `output/models/` |
| 4 | **Serving** | A Flask app behind `waitress` (HTTP keep-alive) validates requests with Pydantic v2 and calls `UAEngine`, which keeps the models resident on the GPU and replays CUDA graphs for the whole valuate-calibrate-shade computation. | `src/api/flask_app.py`, `src/pipeline/inference.py` |
| 5 | **Consumers** | An exchange or DSP calls `/v1/bid`; the Streamlit command center and the verification script (`verify_e2e.py`, with Playwright screenshots) call the same REST API. | `src/ui/streamlit_app.py`, `scripts/verify_e2e.py` |

`run_all.py` orchestrates the lot: generate data → train → start the API → verify (REST tests, latency, UI screenshots) → refresh this README.

### Why two models see different information

The **teacher** may look at D0/D1 telemetry (tutorial completion, sessions, D1 retention, level reached, ad views, purchases in the first day). That signal is strong but only exists *after* an install, so the teacher can never run at bid time. Its job is to label installers whose D30 revenue has not been observed yet. The **student** only receives impression-time features (publisher, creative, device, format, OS, hour, floor price, …) and is the only model on the serving path. This is *teacher–student distillation*: the student learns fresh cohorts without waiting 30 days.

### Training path

![Training flow](docs/diagrams/training_flow.png)

1. The data are split **in time**: the earliest 90 % of days are *mature* (their D30 value is known); installs from the most recent 30 days are *immature*.
2. The teacher is fit on mature installers and predicts D7/D30 revenue for immature ones (**pseudo-labels**).
3. The student trains on true labels (mature) plus the teacher's labels (immature, weight 0.7).
4. The survival shader learns the market-clearing-price distribution from the auction log, treating lost auctions as *right-censored* observations.
5. Calibrators are fitted on the validation split, then everything is scored on the held-out test split and in a vectorised auction simulator.

### Student network

![Student architecture](docs/diagrams/student_architecture.png)

Nine categorical features are embedded (16 dims each; high-cardinality publisher and creative ids get *id dropout* so the model also works for unseen ids) and concatenated with four continuous features (`sin`/`cos` of the hour of day and two normalised log floor-price features). A **DCNv2** block (three explicit cross layers plus a 256-128 MLP) models feature interactions such as *flagship GPU × strategy genre × playable ad*. A two-level **PLE** (progressive layered extraction) block then routes the representation through shared experts and per-task experts, so the heavy-tailed LTV objective cannot hurt click prediction. Four heads read it out: pCTR, pCTI, a ZILLN LTV head (D7 and D30) and an ad-revenue head (pIAA).

### Bid request path

![Bid request path](docs/diagrams/bid_path.png)

The online path is a single CUDA-graph replay per batch bucket (1 / 8 / 32 / 128 / 512 rows), so the GPU does the forward passes of the student and the shader, the calibration, the expected-value conversion and the 128-point shading grid without returning to Python. `POST /v1/calibrate` feeds fresh MMP cohorts into *live multipliers* that rescale pIPM and pLTV without retraining.

---

## 2. End-to-end flow with worked examples

![End-to-end flow with stage metrics](docs/diagrams/e2e_flow.png)

The picture above is generated from the latest metrics and two live `/v1/trace` calls. **Example A** is a high-value request (Flagship GPU, 4X Strategy, Playable ad, iOS/SKAN, 20:00, tier-1 country, floor $6). **Example B** is a low-value one (Budget device, Hyper-Casual, Interstitial, Android, 04:00, tier-3 country, floor $3).

| Stage | Quantity | A: high value | B: low value |
|---|---|---|---|
| 2 Student | pCTR, pCTI → pIPM (raw) | 11.38 %, 64.02 % → 7.28 % | 6.01 %, 34.81 % → 2.09 % |
| 2 Student | P(pay) D30, E[spend given payer], pIAA | 52.65 %, $100.14, $0.26 | 2.84 %, $31.46, $0.22 |
| 2 Student | whale score P(IAP ≥ $100) | 12.80 % | 0.15 % |
| 3 Calibration | pIPM calibrated | 5.73 % | 2.90 % |
| 3 Calibration | pLTV D30 before → after power-law | $76.55 → $56.54 | $1.35 → $5.03 |
| 4 Shading | E[V] vs floor (eCPM) | $2,160.01 vs $6.00 | $97.17 vs $3.00 |
| 4 Shading | median market clearing price (eCPM) | $686.26 | $6.66 |
| 4 Shading | shaded bid b\*, P(win) at b\* | $938.84, 67.8 % | $14.86, 96.2 % |
| 4 Shading | P(win) if we bid the full E[V] | 95.5 % (zero surplus) | 100 % (zero surplus) |
| 5 Pacing | PID multiplier λ at that hour → final bid | 0.66 → $622.65 (P(win) 44.3 %) | 1.01 → $14.94 (P(win) 96.3 %) |
| 6 Serving | decision, inference time | BID, 1.34 ms | BID, 1.11 ms |

**How to read it.** A is rare and valuable: the model expects a 5.7 % install chance and a $56 player, so E[V] is $2,160 eCPM, but the market usually clears near $686, so shading brings the bid down to $939 (about 43 % of value) while keeping a 68 % chance to win. The pacer then scales the bid by λ = 0.66 because spend was running ahead of target at 20:00. B is worth little and clears cheaply; a $15 bid already wins 96 % of the time.

### The same flow in the Streamlit app (Tab 0)

Tab 0 shows exactly these numbers with live API calls. Panels, top to bottom:

**Overall metrics and Stage 0 (data) — real held-out installers with auction log and MMP postback**

![Flow panel 1](docs/screenshots/flow_1_overview_data.png)

**Stage 1 (teacher) and Stage 2 (student) — mature installers use true D30, recent ones use the teacher's pseudo-label; two live impressions through the student**

![Flow panel 2](docs/screenshots/flow_2_teacher_student.png)

**Stage 3 (calibration) and Stage 4 (bid shading) — raw vs calibrated values and the optimal shaded bid**

![Flow panel 3](docs/screenshots/flow_3_calibration_shading.png)

**Stage 5 (PID pacing and auction outcome) and Stage 6 (serving) — strategy comparison, budget sweep, final `/v1/bid` response**

![Flow panel 4](docs/screenshots/flow_4_pacing_serving.png)

The full-page capture is `output/screenshots/tab0_end_to_end_flow.png`.

---

## 3. Stage-by-stage description

Each stage lists its purpose, inputs and outputs, how it works, the config keys that control it (`config/config.yaml`) and the metrics from the latest run (full tables in [Section 6](#6-benchmarks-measured-on-this-machine)).

### Stage 0 · Data generation (`src/data/synthetic_generator.py`)

**Purpose.** Produce a controllable market in which the truth is known, so every model can be compared with an oracle.

**What is generated.**
* **Impressions (150 000)** with nine categorical features (publisher bundle, creative, device tier, genre, ad format, OS, SKAN privacy flag, connection type, country tier), hour of day and a publisher floor price. Click and install flags follow a click → install chain, so `pIPM = pCTR × pCTI`.
* **Latent player value.** A hidden whale propensity grows with device tier, genre (strategy, RPG), ad format (playable) and time of day. About 94 % of installers pay nothing, about 5 % are *minnows* (small purchases) and about 1 % are *whales* (purchases of $100 or more) who produce roughly 86 % of D30 revenue. Revenue has an in-app-purchase part (IAP) and an in-app-advertising part (IAA).
* **First-price auction log.** Our logged bid, a win flag, and the market clearing price drawn from a log-normal distribution whose centre depends on the true impression value. The price is **observed only when we win**; on a loss it is *censored* (we only know it exceeded our bid).
* **MMP postbacks.** Attribution (SKAN4 or GAID) and D7/D30 revenue. Cohorts are *mature* if their event day is before day 60 of a 90-day horizon; later cohorts have no D30 label yet.
* **D0/D1 telemetry.** Tutorial completion and duration, D0 sessions, D0 ad views, D0 purchases, D1 retention and level reached. It is correlated with eventual spend, available only for installers and used **only** by the teacher.

**Key config.** `data.n_impressions` (150 000), `horizon_days` (90), `mature_cutoff_day` (60), `whale_rate` (0.012), `n_fresh_creatives` (60 creatives launched only in the recent window to create drift), `val_frac`/`test_frac` (0.10/0.20).

**Output.** `output/data/*.parquet` plus `data_summary.json` (IPM 49.4 per 1 000 impressions, payer share 6.3 %, whale share 1.16 %).

### Stage 1 · Teacher distillation (`src/models/teacher_distill.py`)

**Purpose.** Solve the *delayed-label problem*: the recent cohorts that matter most have no D30 revenue yet.

**How it works.**
1. A GPU **XGBoost** (`device="cuda"`, `tree_method="hist"`) ensemble is fit on mature installers only, using impression features **and** D0/D1 telemetry.
2. For each horizon (D7, D30) there is a *direct total-LTV regressor* (the one reported and used), plus a payer classifier and IAP / IAA regressors for the pseudo-label components.
3. Strong regularisation (depth 3, L2 λ = 5, subsampling 0.85) keeps it from over-fitting the ~20 whales in the training set; this lifted D30 R² from 0.31 to 0.87.
4. Predictions for immature installers become **pseudo-labels** for the student. A LightGBM model on the same inputs is the baseline.

**Key config.** `teacher.n_estimators` 300, `max_depth` 3, `learning_rate` 0.05, `reg_lambda` 5.0, `min_r2` 0.70 (acceptance bar), `pseudo_weight` 0.7 (loss weight of pseudo-labelled rows in the student).

**Metrics.** D30 R² **0.872** (target > 0.70), payer AUC 0.963, D7 R² 0.427, LightGBM D30 R² 0.745; 2 551 installers pseudo-labelled; pseudo-labels reproduce true D30 on held-out mature rows with R² 0.84. Early purchases (`d0_iap_count`) carry about 49 % of the importance.

### Stage 2 · Student: DCNv2 + PLE multi-task network (`src/models/multitask_net.py`, `losses.py`)

**Purpose.** Predict, from impression-time features only, everything the bidder needs: pCTR, pCTI, pIPM, P(pay), the size of a payment, ad revenue and a whale score, for D7 and D30.

**Heads and losses.**
* **ESMM (entire-space multi-task).** `pCTR` is supervised on clicks, and the *product* `pCTR × pCTI` on installs, both over **all** impressions. Training pCTI only on clicked rows would be biased by who clicks; the product avoids that.
* **ZILLN (zero-inflated log-normal) head.** A payer-probability `p` and a log-normal payment size `(μ, σ)`. Non-payers contribute `−log(1−p)`, payers contribute `−[log p + log LogNormal(y; μ, σ)]`. Point estimate: `pLTV = p · exp(μ + σ²/2) + pIAA`.
* **IAA head.** Ad revenue is smoother, so it uses a plain regression loss.

**Training recipe.** AdamW (lr 1e-3, weight decay 1e-3), dropout 0.2, id dropout 0.05, batch 4 096, 10 epochs (~12 s on an RTX 3090), FP16 autocast, **EMA weight averaging** (decay 0.97) to reduce seed noise, loss weights ctr 1 / ipm 1 / zilln 0.35 / iaa 1. Mature rows use true labels; immature rows use teacher pseudo-labels weighted 0.7. A no-distillation ablation is retrained with 3 seeds.

**Key config.** `student.emb_dim` 16, `cross_layers` 3, `deep_dims` [256, 128], `expert_dim` 128, `n_shared_experts` 2, `n_task_experts` 2, `epochs` 10, `ema_decay` 0.97, `ablation_seeds` 3.

**Metrics.** pCTR AUC 0.625, pIPM AUC **0.659** (oracle 0.753, LightGBM 0.673), pLTV D30 Gini **0.547** (95 % CI 0.38–0.79), top-decile lift 3.9×, whale AUC 0.74. On fresh cohorts, Gini is 0.61 with distillation vs 0.01 without (3-seed mean).

### Stage 3 · Post-hoc calibration (`src/models/calibration.py`)

**Purpose.** Turn ranking scores into *dollars and probabilities you can bid with*. A bid is money, so over- or under-prediction directly costs profit.

| Quantity | Method | Why |
|---|---|---|
| pIPM | **Isotonic regression** (monotone step function) | pIPM is already well calibrated; isotonic trims the residual (ECE 0.0049 → 0.0043). |
| P(pay) | **Platt scaling** (logistic fit on the logit) | smooth, avoids isotonic ties on a rare event. |
| pLTV D30 | **Power law** `y = a·x^b` fitted by Poisson deviance | the raw ZILLN mean under-predicts total revenue by more than half (Σpred/Σtrue 0.46) because the tail is heavy; the power law restores the level (1.08) while keeping the ranking (Gini 0.54 → 0.55). Isotonic was rejected because its steps create ties in the scatter. |
| Live | `LiveMultipliers` (pIPM and LTV scalars) | `/v1/calibrate` folds fresh MMP cohorts into multipliers at serve time, cheaply following drift without retraining. |

### Stage 4 · Censored first-price bid shading (`src/models/bid_shader.py`)

**Purpose.** In a first-price auction the winner pays their *own* bid, so bidding the full value `E[V]` leaves zero profit. Shading finds the bid that maximises expected surplus.

**How it works.**
1. A small network predicts the clearing price distribution `c | x ~ LogNormal(μ(x), σ(x))` (embeddings 8-d, MLP 128-128).
2. It is trained by **censored maximum likelihood**: for a *won* auction the loss is the log-density at the observed price; for a *lost* auction (we only know `c > bid`) it is the log *survival* probability.
3. At bid time, `E[V] = pIPM × pLTV30 × 1000 / target ROAS` (an eCPM, i.e. value per 1 000 impressions, discounted by the required return).
4. The optimal bid `b* = argmax (E[V] − b) · F(b|x)` is found by evaluating a **(N × 128) grid** of candidate bids in `[floor, E[V]]` at once on the GPU. Impressions with `E[V] ≤ floor` get `NO_BID`.

**Key config.** `shader.epochs` 15, `lr` 3e-3, `hidden` 128, `emb_dim` 8, `grid_points` 128, `auction.target_roas` 1.5.

**Metrics.** Win-probability AUC **0.900**, ECE 0.043; predicted vs actual win rate 49.6 % vs 51.4 %; test censored NLL 2.21.

### Stage 5 · PID pacing and auction simulation (`src/models/bid_shader.py`, `src/evaluation/auction_sim.py`)

**Purpose.** Spend the daily budget evenly instead of burning it in the first hours on low-value traffic.

**How it works.** The day is cut into 96 chunks. After each chunk a PID controller compares *cumulative spend* with a linear target and updates a bid multiplier λ (range 0.3–1.6): under-spending raises λ, over-spending lowers it. The integral term is clamped (**anti-windup**) so a long shortfall cannot make it explode. The final bid is `min(λ · b*, E[V])`, never above value.

**Auction simulator.** A vectorised GPU first-price auction on 30 261 held-out impressions compares four strategies at the *same* budget, using **realised** D30 revenue: static CPI bidding, unshaded `bid = E[V]`, shaded without pacing, and shaded with PID.

**Key config.** `pid.kp` 0.9, `ki` 0.25, `kd` 0.05, `lam_min` 0.3, `lam_max` 1.6, `integral_clamp` 2.0, `auction.budget_fraction` 0.15 (daily budget as a fraction of the unshaded spend), `n_chunks` 96.

**Metrics.** Net profit: static CPI −$599, unshaded E[V] −$592, shaded $1 421, **shaded + PID $4 360** (ROAS 4.71, 38 % of whales captured). Pacing only helps when the budget binds; at 20 % of unshaded spend and above, shading alone matches or beats it (budget sweep in Section 6).

### Stage 6 · Serving (`src/api/flask_app.py`, `src/pipeline/inference.py`)

**Purpose.** Return a bid inside a millisecond-scale SLA (15 ms).

**How it works.** Requests are validated by Pydantic v2 and encoded with the training-time `FeatureEncoder`. `UAEngine` runs student + shader + calibration + shading under FP16 autocast and **CUDA-graph replay** per batch bucket, avoiding the kernel-launch overhead that made a naive eager forward take 7–13 ms. The server is `waitress` (HTTP keep-alive) rather than Werkzeug, whose connection-per-request behaviour exhausted Windows ephemeral ports under load tests. Swagger docs are served at `/apidocs/`.

**Metrics.** Inference p50/p95/p99 = 1.09 / 1.52 / 1.84 ms, HTTP round trip p99 5.04 ms, 469 requests/s with 8 clients, 22 of 22 end-to-end checks pass.

---

## 4. Mathematical reference (formulas and parameters)

Formulas are written in LaTeX (rendered by GitHub). Every symbol is defined in the table that follows its formula.

### 4.1 Value of an impression

$$
\mathrm{pIPM}(x)=\mathrm{pCTR}(x)\cdot\mathrm{pCTI}(x),\qquad
\mathrm{pLTV}(x)=p_{\text{pay}}(x)\cdot e^{\,\mu(x)+\sigma(x)^2/2}+\mathrm{pIAA}(x)
$$

| Symbol | Meaning |
|---|---|
| $x$ | impression-time feature vector (categoricals + continuous, known before the bid) |
| pCTR | probability the impression is clicked |
| pCTI | probability a click becomes an install (click-to-install) |
| pIPM | probability the impression becomes an install (installs per impression) |
| $p_{\text{pay}}$ | probability the installer makes any in-app purchase within the horizon |
| $\mu,\ \sigma$ | log-mean and log-standard-deviation of the purchase amount given that the player pays |
| $e^{\mu+\sigma^2/2}$ | mean of a log-normal distribution, i.e. the expected spend of a paying player |
| pIAA | predicted in-app *advertising* revenue per installer |

### 4.2 ESMM loss (click and install, entire impression space)

$$
\mathcal{L}_{\text{ESMM}}=w_{\text{ctr}}\,\mathrm{BCE}\big(\mathrm{pCTR},\,y_{\text{click}}\big)+w_{\text{ipm}}\,\mathrm{BCE}\big(\mathrm{pCTR}\cdot\mathrm{pCTI},\,y_{\text{install}}\big)
$$

| Symbol | Meaning |
|---|---|
| $\mathrm{BCE}(p,y)$ | binary cross-entropy $-[y\log p+(1-y)\log(1-p)]$ |
| $y_{\text{click}},\ y_{\text{install}}$ | observed 0/1 outcomes for **every** impression |
| $w_{\text{ctr}},\ w_{\text{ipm}}$ | loss weights (both 1 in `config.yaml`) |

Training pCTI only on clicked rows would learn $P(\text{install}\mid\text{click, clicked})$ on a biased subset; supervising the *product* on all impressions removes that sample-selection bias.

### 4.3 ZILLN loss (zero-inflated log-normal)

$$
\mathcal{L}_{\text{ZILLN}}(y)=
\begin{cases}
-\log(1-p) & y=0\\[4pt]
-\Big[\log p-\log y-\log\sigma-\tfrac12\log 2\pi-\dfrac{(\log y-\mu)^2}{2\sigma^2}\Big] & y>0
\end{cases}
\qquad \sigma=\operatorname{softplus}(z_\sigma)+\varepsilon
$$

| Symbol | Meaning |
|---|---|
| $y$ | in-app purchase revenue (D7 or D30); exactly 0 for about 94 % of installers |
| $p$ | $\sigma(z_{\text{pay}})$, the probability that $y>0$ |
| $\mu,\ \sigma$ | log-normal parameters of $y$ given $y>0$ |
| $z_\sigma$ | raw network output; softplus keeps $\sigma>0$ |
| $\varepsilon$ | small floor (0.05) preventing a collapsing variance |

The exponent $\mu+\sigma^2/2$ is clamped at 10 to avoid overflow, and rows are weighted (1 for true labels, 0.7 for teacher pseudo-labels). The total student loss is $\mathcal{L}_{\text{ESMM}}+0.35\,\mathcal{L}_{\text{ZILLN}}+\mathcal{L}_{\text{IAA}}$.

### 4.4 Calibration

$$
\text{Platt:}\ \ \hat p=\sigma\big(a\cdot\operatorname{logit}(p)+b\big)\qquad
\text{Power law:}\ \ \hat y=a\,x^{b},\ \ (a,b)=\arg\min_{a,b}\ \tfrac1n\sum_i\big(\hat y_i-y_i\log\hat y_i\big)
$$

| Symbol | Meaning |
|---|---|
| $p,\ \hat p$ | raw and calibrated probability |
| $a,\ b$ | fitted calibration parameters (Platt: slope and intercept on the logit; power law: scale and exponent, $b\in[0.3,1.5]$) |
| $x,\ \hat y$ | raw and calibrated LTV in dollars |
| $\hat y-y\log\hat y$ | the *Poisson deviance*, which tolerates zeros and a heavy tail; $b<1$ shrinks over-confident large predictions |

Isotonic regression (used for pIPM) fits the best monotone non-decreasing step function from raw scores to observed rates.

### 4.5 Expected value of an impression (eCPM)

$$
E[V](x)=\frac{\mathrm{pIPM}(x)\cdot\mathrm{pLTV}_{30}(x)\cdot 1000}{\mathrm{ROAS}_{\text{target}}}
$$

| Symbol | Meaning |
|---|---|
| $E[V]$ | the most we are willing to pay, expressed per 1 000 impressions (eCPM) |
| $\mathrm{pLTV}_{30}$ | calibrated 30-day player value in dollars |
| $\times 1000$ | converts a per-impression value to a per-mille value, the unit exchanges use |
| $\mathrm{ROAS}_{\text{target}}$ | required return on ad spend (1.5 means we want $1.50 back per $1 spent); dividing by it leaves a margin |

### 4.6 Censored survival model of the clearing price

$$
F(b\mid x)=P(c\le b\mid x)=\Phi\!\Big(\frac{\ln b-\mu_c(x)}{\sigma_c(x)}\Big)
$$

$$
\mathcal{L}_{\text{cens}}=
\begin{cases}
-\Big[-\tfrac12 z^2-\ln\sigma_c-\tfrac12\ln 2\pi-\ln c\Big],\ \ z=\dfrac{\ln c-\mu_c}{\sigma_c} & \text{won: price } c \text{ observed}\\[10pt]
-\ln\big(1-F(b_{\text{lost}}\mid x)\big) & \text{lost: only } c>b_{\text{lost}} \text{ is known}
\end{cases}
$$

| Symbol | Meaning |
|---|---|
| $c$ | market clearing price (the winning bid) in eCPM |
| $\mu_c(x),\ \sigma_c(x)$ | network outputs: log-median and log-spread of the clearing price for impression $x$ |
| $\Phi$ | standard normal cumulative distribution function |
| $F(b\mid x)$ | probability that a bid of $b$ wins (the *win probability* curve) |
| $b_{\text{lost}}$ | our losing bid, a lower bound on the unseen price (**right-censoring**) |

Ignoring the censoring would train only on auctions we won, i.e. on prices that were low enough to win, and systematically under-estimate the market.

### 4.7 Optimal shaded bid

$$
b^\*(x)=\operatorname*{arg\,max}_{b\in[\text{floor},\,E[V]]}\ \underbrace{\big(E[V]-b\big)}_{\text{margin if we win}}\ \cdot\ \underbrace{F(b\mid x)}_{\text{probability of winning}}
$$

| Symbol | Meaning |
|---|---|
| $b^\*$ | the shaded bid: the best trade-off between a thin margin and a high win chance |
| floor | publisher's minimum acceptable bid; if $E[V]\le$ floor the decision is `NO_BID` |
| $E[V]-b$ | profit per thousand impressions if the auction is won (first price: we pay $b$) |

At $b=E[V]$ the margin is zero; at a very low $b$ the win probability is near zero; the product peaks in between. The maximisation is exact on a 128-point grid evaluated for all impressions in parallel.

### 4.8 PID pacing

$$
e_t=5\cdot\frac{S^{\text{target}}_t-S_t}{B},\qquad
\lambda_t=\operatorname{clip}\Big(1+k_p\,e_t+k_i\sum_{s\le t}e_s+k_d\,(e_t-e_{t-1}),\ \lambda_{\min},\ \lambda_{\max}\Big),\qquad
b_t^{\text{final}}=\min\big(\lambda_t\,b^\*,\ E[V]\big)
$$

| Symbol | Meaning |
|---|---|
| $S_t,\ S^{\text{target}}_t$ | cumulative spend so far and the linear-in-traffic target spend at chunk $t$ |
| $B$ | daily budget in dollars; the factor 5 scales the error to a convenient range |
| $e_t$ | normalised spend error; positive when under-spending |
| $k_p,\ k_i,\ k_d$ | proportional (0.9), integral (0.25) and derivative (0.05) gains |
| $\sum e_s$ | running integral, clamped to $\pm2$ (**anti-windup**) |
| $\lambda_{\min},\ \lambda_{\max}$ | allowed multiplier range, 0.3 to 1.6 |

### 4.9 Evaluation metrics

| Metric | Definition | Reading |
|---|---|---|
| **AUC** | probability a random positive is scored above a random negative | 0.5 = chance, 1 = perfect |
| **LogLoss / NE** | cross-entropy; *normalised entropy* divides by the entropy of the base rate | NE < 1 beats a constant-rate predictor |
| **ECE** | $\sum_k \frac{n_k}{n}\,\lvert \bar p_k-\bar y_k\rvert$ over probability bins | average calibration gap; lower is better |
| **Gini** (value ranking) | area between the cumulative-revenue curve (installers ranked by predicted LTV) and the diagonal, divided by the same area for a perfect ranking | 0 = random, 1 = perfect; robust to a heavy tail |
| **Decile lift** | mean actual LTV in a predicted-score decile ÷ overall mean | 3.9× means the top decile is 3.9 times average |
| **WAPE** | $\sum\lvert\hat y_i-y_i\rvert/\sum y_i$ | total absolute error relative to total revenue |
| **Σpred / Σtrue** | total predicted ÷ total actual revenue | 1.0 = unbiased in aggregate |
| **ROAS** | revenue ÷ spend | > 1 earns money |
| **Whale capture** | share of whale-generating impressions we win | higher = better targeting of high-value players |

---

## 5. Repository layout and quick start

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
scripts/render_diagrams.py    renders docs/diagrams/*.png (Graphviz) and the flow screenshot panels
tests/                        pytest unit tests (losses, shader, pacer, calibration, API contract)
presentation/                 PowerPoint + PDF deck (end-to-end flow, models, metrics, story, glossary)
docs/{diagrams,screenshots}/  README images
run_all.py                    master orchestrator
output/{data,models,metrics,plots,logs,screenshots}/
```

```bash
pip install -r requirements.txt
python -m playwright install chromium
python run_all.py                  # data -> train -> evaluate -> plots -> API -> verify -> README
python -m pytest tests -q          # unit tests
python -m src.api.flask_app        # API only   (http://127.0.0.1:5081/apidocs/)
python -m streamlit run src/ui/streamlit_app.py --server.port 8509
python scripts/render_diagrams.py  # refresh docs/diagrams (needs Graphviz `dot` on PATH)
```

CUDA is used whenever available (PyTorch AMP; `torch.compile` with automatic eager fallback, which on Windows without Triton logs a warning and runs eager; XGBoost `device="cuda"`); everything falls back to CPU otherwise.

---

## 6. Benchmarks (measured on this machine)


<!-- BENCH:START -->
_Auto-generated by `run_all.py` on 2026-12-17 15:43 · GPU: NVIDIA GeForce RTX 3090 · torch 2.15.0+cu132 · student `11.9s` train, AMP=True, torch.compile=False._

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

---

## 7. REST API (Swagger UI at `/apidocs/`)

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

## 8. Streamlit UA command center

| Tab | Content |
|---|---|
| 0. End-to-End Flow | the whole pipeline as one page: overall metrics, then Stage 0–6 (data → teacher → student → calibration → shading → pacing/auction → serving), each with its own metrics and **two worked examples** (8 real held-out installers for the teacher stage; two live impressions – high-value *Flagship·4X·Playable·iOS* vs low-value *Budget·Hyper-Casual·Interstitial·Android* – traced through every stage via `POST /v1/trace`) |
| 1. RTB Bid Inspector | controls for genre / GPU tier / format / OS+SKAN / floor / ROAS; pIPM, pLTV D30, E[V], shaded bid, whale-score gauges; live surplus curve with b* |
| 2. Whale & Cohort Explorer | heavy-tail LTV histogram, decile lift, configurable segment heatmaps (Flagship × 4X × Playable vs Budget × Hyper-Casual) |
| 3. Auction Strategy Simulator | live A/B/C auction run on the API: cumulative profit, ROAS, budget pacing and λ trajectories |
| 4. Distillation & Diagnostics | teacher importance, student vs teacher scatter, reliability curves, distillation ablation, GPU training log |
| 5. API & Latency Monitor | health, JSON payload tester for `/v1/bid`, load test with p50/p95/p99 histograms, live calibration controls |

### End-to-end flow (Tab 0)

See [Section 2](#2-end-to-end-flow-with-worked-examples) for the stage-by-stage panels. 
Each stage shows its metrics and concrete examples: the Stage 1 table lists mature installers (true D30 label) next to recent ones (teacher pseudo-label used for training); Stages 2–6 show the same two impressions moving from raw heads (pCTR, pCTI, P(pay), E[spend|payer]) through calibration, E[V], the censored-shading optimum b*, the PID multiplier λ_t at their hour, and the final `/v1/bid` response with latency.

![End-to-end flow](output/screenshots/tab0_end_to_end_flow.png)

**Tab 1 – RTB Bid Inspector**

![Tab 1](output/screenshots/tab1_bid_inspector.png)

**Tab 2 – Whale & Cohort Explorer**

![Tab 2](output/screenshots/tab2_cohort_explorer.png)

**Tab 3 – Auction Strategy Simulator**

![Tab 3](output/screenshots/tab3_auction_simulator.png)

**Tab 4 – Distillation & Diagnostics**

![Tab 4](output/screenshots/tab4_distillation_diagnostics.png)

**Tab 5 – API & Latency Monitor**

![Tab 5](output/screenshots/tab5_api_latency_monitor.png)

---

## 9. Diagnostic plots (300 DPI, `output/plots/`)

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

## 10. Design notes & honest caveats

* **Synthetic data.** Numbers show the *mechanics* (distillation, calibration, shading, pacing) on a controlled generator, not real-market performance. The generator hides unobservable per-impression noise, so even oracle probabilities only reach AUC ≈ 0.75.
* **Heavy tails make single-split Gini noisy.** ~1% whales ⇒ only ~10 whales in the held-out recent cohorts. Gini is reported with a bootstrap 95% interval and the distillation ablation is averaged over several seeds; raw-dollar R² is reported but is not the optimisation target.
* **Why unshaded bidding loses.** In a first-price auction paying `bid = E[V]` pays far above the clearing price on high-value impressions and suffers the winner's curse on model error; shading (and shrinking pLTV tails with the power-law calibrator) is what restores a positive margin. Static CPI bidding ignores LTV heterogeneity altogether.
* **PID pacing matters when the budget binds.** With a tight daily budget, static and unshaded bidders burn it in the first hours on low-value traffic and unpaced shading runs dry before the evening whale hours; PID keeps spend on the target curve and wins clearly. With a generous budget unpaced shading never exhausts it, and PID's forced spending then *lowers* margin – the budget-sweep table shows both regimes. Net profit on ~1% whales is lumpy; sweep rows average 5 resamples.
* **Serving latency.** The model is ~500 k parameters, so a naive eager forward is launch-bound (~7–13 ms on Windows/WDDM). The valuate → calibrate → shade path is captured in CUDA graphs per batch bucket (1/8/32/128/512), giving ~1 ms. The dev server of Flask is replaced by `waitress` (keep-alive); the Werkzeug dev server opens a new TCP connection per request and exhausts Windows ephemeral ports under load tests.
* **Determinism.** Seeds are fixed, but GPU embedding back-prop uses atomics, so repeated runs differ slightly (EMA weight averaging keeps this small).
