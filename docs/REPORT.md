# M3 — Batch drift reports and the statistics trap

**MLOps · ESIB · Fall 2026 · UCI Bike Sharing (hourly)**

---

## Executive summary

A weekly batch job compares production data with a reference using Evidently. Out of the box, with the
training period as reference, it flags **all 95 production weeks** as drifted (706 column-level alerts). Only
**13 weeks** really degrade, judged by a scale-free error SLO. The alert's precision is 14 %.

Three traps explain the flood, and each is demonstrated on the real data:

1. **The reference trap.** A winter reference makes every season, and every week without a holiday, look like
   drift. Drift is a property of the data; degradation depends on the model × data. The same drift costs a
   naive model 89 bad weeks and the champion 13.
2. **The statistics trap.** p-values measure *sample size*, not *drift magnitude*. Two years whose weather differs
   negligibly (Wasserstein 0.08) give KS p = 10⁻¹¹. Worse, hourly weather is autocorrelated (ρ₁ = 0.98): in an A/A
   test with no drift by definition, KS fires on 100 % of one-week temperature blocks.
3. **The aggregation trap.** Evidently's dataset-level verdict counts drifted columns without asking which ones
   the model uses. Its AUC against real degradation is 0.31–0.54 for every reference and every test: a coin flip.

**Recommendation.** Alert on the error SLO itself (counts arrive every hour, so the week's WAPE is known when
the batch runs). Keep drift reports as the *diagnostic* layer, configured with effect-size tests on
model-relevant columns against the data the model learnt from. The best drift rule, calibrated on 2011 and
evaluated on unseen 2012 weeks, raises 4 alerts, 3 of them correct (vs 52 alerts out of the box).

---

## 1. Setup

### 1.1 Data and split

| | |
|---|---|
| Dataset | UCI #275 Bike Sharing, hourly, 17,379 rows, 2011–2012, Washington D.C. (CC BY 4.0) |
| Integrity | SHA-256, row count, total rentals (3,292,679) and `casual + registered = cnt` checked on load |
| Missing hours | 165 hours absent from the source, kept missing (never imputed as zero) |
| Training | 2011-01-08 → 2011-02-28 (Jan 1–7 only feed the 7-day lag history) |
| Validation | 2011-02-15 → 2011-02-28, time-ordered hold-out inside the training period |
| Production | 95 full ISO weeks, Monday 2011-03-07 → Sunday 2012-12-30 |
| Seed | 42 everywhere; library versions pinned |

### 1.2 Model

A day-ahead `HistGradientBoostingRegressor` (scikit-learn), registered in MLflow as
`bike-demand-regressor@champion`. To predict hour *t* it only uses rentals known at *t − 24 h*.

The key modelling decision is the target. Demand grew 65 % from 2011 to 2012 and is 3–4× higher in summer than in
the training months; trees cannot extrapolate above the largest training count (327/h). The model therefore
predicts the **log-ratio** of the count to a weekly baseline (mean of the same hour over the previous 7 days):

    y = log1p(cnt) − log1p(base),     ŷcnt = expm1(log1p(base) + ŷ)

Features: hour, weekday (categorical), working day, holiday, weather situation (categorical), temperature,
feeling temperature, humidity, wind speed, and `r24` = log-ratio of yesterday's count to the weekly baseline
(demand momentum). Hyper-parameters were selected by rolling-origin CV (3 weekly folds, 18 configurations).

| Validation (2011-02-15 → 02-28) | MAE | WAPE |
|---|---|---|
| Champion (log-ratio) | **22.3** | **0.271** |
| Naive baseline (repeat the weekly baseline) | 33.5 | — |
| Raw-count model (same features, no ratio) | 24.3 | — |

Offline validation barely separates the champion from the raw-count model. Production separates them completely
(§2.4).

### 1.3 What "really degraded" means

MAE grows with demand even when the model is equally good. A rule "MAE above 1.25 × validated MAE" calls
**91 of 95 weeks** degraded, mostly measuring the season (Figure 3). We use the scale-free **WAPE**
(MAE / mean demand) with an SLO tied to the validated model version:

> **degraded(week) ⇔ WAPE(week) > 1.25 × 0.271 = 0.339**

This gives **13 degraded weeks** (22 at 15 % tolerance, 9 at 40 %). A model-free cross-check, the skill against
the naive baseline, is reported alongside.

### 1.4 The pipeline

* **Training job** — CV, validation, registration, `@champion` alias. The **reference dataset** (training
  period with inputs, out-of-fold predictions and actuals) and the model card are logged *with the model
  version*, so a drift report is always computed against the data that version learnt from.
* **Inference service** (FastAPI) — loads `@champion`, computes lag features from the actuals it receives on
  `/feedback`, logs every prediction to SQLite, exposes Prometheus metrics.
* **Replay** — time-ordered, as a day-ahead loop: each simulated midnight it requests tomorrow's 24 forecasts,
  then sends the true counts hour by hour.
* **Weekly batch job** — for every completed week: MAE/WAPE/skill and an Evidently `DataDriftPreset` report
  against **3 references** (fixed = training period; rolling = previous 4 weeks; previous year = same 7 days
  364 days earlier, 2012 only), scored with **4 test families** (Evidently default; KS/χ²; Wasserstein/Jensen–
  Shannon; PSI). 960 Evidently reports in total, 240 HTML reports, a summary table, MLflow metrics per week.
* **Verification** — a full replay through the API, monitored from the prediction log, reproduces the offline
  results with a maximum difference of **0.0** on every metric across all 95 weeks (no training/serving skew).
  The whole stack also runs under Docker Compose (Appendix A).

Monitored columns: the 10 model inputs plus the prediction (11 columns). Evidently declares dataset drift when
≥ 50 % of columns drift.

---

## 2. Q1 — With the fixed reference, how many weeks are flagged, and how many really degrade?

**Answer: 95 of 95 weeks are flagged; 13 of them really degrade (precision 14 %, 706 column alerts).**

![Figure 1](figures/q1_timeline.png)
*Figure 1 — Top: weekly WAPE and the SLO. Middle: share of drifted columns, Evidently default vs the fixed
reference. Bottom: column-level drift flags; red lines mark the degraded weeks.*

| Fixed reference, test family | Tests Evidently used | Weeks flagged | Flagged ∧ degraded | Column alerts |
|---|---|---|---|---|
| Evidently default | Wasserstein / Jensen–Shannon | **95** | 13 | 706 |
| KS / χ² (p < 0.05) | KS / χ² | 94 | 13 | 725 |
| Wasserstein / JS (≥ 0.1) | Wasserstein / JS | 95 | 13 | 706 |
| PSI (≥ 0.1) | PSI | 95 | 13 | 693 |

Recall is trivially 100 % because every week is flagged. The heatmap shows why:

* **Weather columns drift every week** (temperature, feeling temperature, humidity, wind speed). Against a
  January–February reference, spring, summer and autumn are all "drift". This is real covariate shift, but a
  ratio model does not care: temperature has a permutation importance of 0.035, against 0.16 for `r24`.
* **`holiday` drifts every week.** The training period contains 2 holidays in 52 days (4 %). An ordinary week with
  *no* holiday has a Jensen–Shannon distance of ≈ 0.12 from that, above the 0.1 threshold. In this
  configuration, the *absence* of a holiday is reported as drift.
* **`prediction` drifts almost every week**, because demand (and thus the forecast) grows. That is the model
  working, not failing.
* **`hr` and `weekday` never drift**: every week contains every hour and day. They are the model's 2nd and 3rd
  most important inputs, and they can never raise an alarm.

**The 13 degraded weeks** are calendar and weather shocks the model never saw in January–February:

| Week | WAPE | Context (from the data) |
|---|---|---|
| 2011-04-11 | 0.374 | holiday (DC Emancipation Day) + 27 h of heavy weather |
| 2011-07-04 | 0.342 | Independence Day, 35 °C |
| 2011-07-18 | 0.451 | heat wave, 39.4 °C (skill −0.35: worse than the naive baseline) |
| 2011-08-22 | 0.401 | 13 missing hours (system outage), heavy weather |
| 2011-09-05 | 0.424 | Labor Day + 59 h of heavy weather |
| 2011-10-24 | 0.409 | 35 h of heavy weather |
| 2011-12-19 | 0.474 | week before Christmas (no holiday flag) |
| 2012-02-27 | 0.347 | 21 h of heavy weather |
| 2012-06-18 | 0.349 | heat, 37.7 °C |
| 2012-07-02 | 0.388 | Independence Day + 41 °C (skill −0.40) |
| 2012-11-19 | 0.439 | Thanksgiving |
| 2012-12-17 | 0.398 | week before Christmas |
| 2012-12-24 | 0.704 | Christmas + 32 h of heavy weather |

### 2.1 Same drift, different model

![Figure 2](figures/q1_ablation.png)
*Figure 2 — The raw-count model faces exactly the same input drift and breaches the SLO in 89/95 weeks; the
champion in 13.*

This ablation is the conceptual core of Q1: a drift report describes the data, not the model. Whether a drift
matters depends on the model's design. The same report is "right" for one model and noise for the other.

### 2.2 The MAE trap

![Figure 3](figures/q1_mae_trap.png)
*Figure 3 — A raw-MAE rule calls 91/95 weeks degraded; the scale-free WAPE rule, 13.*

---

## 3. Q2 — The sample-size trap: why p-values become useless

A p-value answers "if the two samples came from *the same* distribution, how surprising is this difference?".
It does not answer "is the difference big enough to matter?". Three experiments show it on the real data.

### 3.1 Hourly vs aggregated data

![Figure 4](figures/q2a_hourly_vs_daily.png)
*Figure 4 — The same KS test, same weeks, same fixed reference, on hourly rows (n ≈ 168 per week vs 1,176)
and on daily means (n = 7 vs 52).*

Humidity is flagged in 93 % of weeks on hourly rows, but in 33 % on daily means; wind speed 80 % vs 13 %. The
underlying weeks are identical; only *n* changed. (Temperature stays flagged at both granularities because its
seasonal shift is genuinely large.) Note that aggregation is not a cure: with n = 7 the test has almost no power.
Either way the verdict is set by the sample size.

### 3.2 Growing windows: the textbook curve on real data

![Figure 5](figures/q2b_growing_windows.png)
*Figure 5 — 2011 vs 2012, random iid samples of growing size from each year. Left: median KS p-value.
Right: median Wasserstein distance.*

Over two full years the weather climate barely changed: Wasserstein 0.08 and PSI 0.036 for temperature, both
below every usual effect-size threshold. Yet:

| Hours sampled per year | 24 | 168 | 672 | 1,344 | 2,688 | full year (8,645) |
|---|---|---|---|---|---|---|
| KS flags "drift" (temp) | 2.5 % | 8 % | 24 % | 70 % | 100 % | p = 10⁻¹¹ |
| Wasserstein (temp) | 0.30 | 0.14 | 0.10 | 0.09 | 0.08 | 0.08 |

The true difference never changes; only *n* does. With enough rows, every real-world difference, however
negligible, becomes "significant". The right-hand panel shows the mirror problem: **distance measures are biased
upwards on small samples**. With 168 independent hours, the Wasserstein noise floor is already ≈ 0.14, above
Evidently's 0.1 threshold. So a weekly report at the default threshold flags noise even with effect sizes.

### 3.3 The A/A test: autocorrelation breaks the test's assumption

![Figure 6](figures/q2c_aa_test.png)
*Figure 6 — Inside the training period (no drift by definition), each contiguous 7-day block is tested
against the rest.*

| Column | lag-1 autocorrelation | effective n of a week | KS false alarms, contiguous week | …random 168 hours |
|---|---|---|---|---|
| temp | 0.98 | 1.9 | **100 %** | 1.5 % |
| atemp | 0.96 | 3.3 | 98 % | 1.5 % |
| hum | 0.95 | 4.1 | 93 % | 1.5 % |
| windspeed | 0.81 | 18 | 67 % | 3.3 % |
| prediction | 0.81 | 18 | 72 % | 4.5 % |
| r24 | 0.71 | 29 | 35 % | 6.0 % |

KS assumes independent observations. A week of hourly temperatures is 168 rows but, because each hour is almost
a copy of the previous one, it carries the information of about **two** independent observations
(n_eff = n(1 − ρ)/(1 + ρ)). Randomly drawn hours (iid by construction) reject at the nominal ~5 %; real
contiguous weeks reject almost always. Judging the same KS statistic with n_eff removes the false alarms (green
bars), but also most of the power. The structural fix is not a better p-value; it is an effect size with a
threshold calibrated on what matters (§4).

### 3.4 Multiple testing

With 11 columns tested every week at α = 0.05, the chance of at least one false column alarm per week is
1 − 0.95¹¹ = **43 %** *even with iid data*: about 29 false column alerts a year from chance alone. Bonferroni
(α = 0.0045) would control it, but does nothing against §3.2 and §3.3.

### 3.5 A hidden trap in the tool

Evidently's default test depends on the reference size: **KS/χ² when the reference has ≤ 1,000 rows,
Wasserstein/JS above**. The fixed reference (1,176 rows) is therefore scored with distances, the rolling
reference (672 rows) and the previous-year week (168 rows) with p-values. Comparing references with default
settings silently compares two different statistics. Every comparison in this report is also run with the test
fixed explicitly.

---

## 4. Q3 — Which reference and threshold make alerts match real degradation?

### 4.1 Method

Alerting is treated as a classifier of "degraded week". Every candidate signal is first scored threshold-free
with ROC AUC; thresholds are then **tuned on 2011 only** (maximise F1, ties → fewer alerts) and **evaluated on
the 52 weeks of 2012**, which the threshold never saw (6 degraded weeks). The previous-year reference exists
only in 2012; it was tuned on January–June and tested on July–December.

### 4.2 No reference makes the dataset-level verdict work

![Figure 7](figures/q3_auc_heatmap.png)
*Figure 7 — ROC AUC of each drift signal against degraded weeks (0.5 = coin flip). First column: the share of
drifted columns, which Evidently's dataset-drift verdict is based on.*

| Reference | Weeks flagged, Evidently default | Flagged ∧ degraded | AUC of drift share (KS / Wass. / PSI) |
|---|---|---|---|
| Fixed (training period) | 95 / 95 | 13 / 13 | 0.41 / 0.54 / 0.49 |
| Rolling (previous 4 weeks) | 57 / 95 | 7 / 13 | 0.50 / 0.44 / 0.45 |
| Previous year (same week) | 24 / 50 | 1 / 6 | 0.35 / 0.38 / 0.31 |

* **Fixed** answers "is production different from what the model learnt?". It always is (seasons), so it can
  only be useful with the right columns and thresholds.
* **Rolling** answers "did something change since last month?". It catches sudden events (holiday weeks:
  `workingday` AUC 0.71) but adapts to slow drift and has no notion of what the model knows. It suits pipeline
  incidents, not model health.
* **Previous year** is *worse than random* (AUC 0.31–0.38). The degraded weeks are largely holiday weeks, and
  the same week one year earlier contains the same holiday: this reference removes exactly the calendar effects
  that hurt a model trained on January–February (`holiday` AUC with KS: 0.08). A reference is only meaningful
  relative to what the model learnt.

### 4.3 What does work: model-aware columns and effect sizes

![Figure 8](figures/q3_feature_importance.png)
*Figure 8 — Permutation importance on the validation period.*

The columns that carry signal are the ones close to the target: **`r24`**, yesterday's demand relative to the
weekly baseline (AUC 0.78 with Wasserstein vs the fixed reference), and the calendar columns against the rolling
reference. Importance-weighting all columns helps (AUC 0.56–0.72) but dilutes `r24` with the weather columns.

![Figure 9](figures/q3_threshold_sweep.png)
*Figure 9 — Calibration period. Left: the dataset-level drift share never rises above the base rate except by
silencing all but one week. Right: PSI of `r24` separates degraded weeks.*

### 4.4 Out-of-sample comparison

![Figure 10](figures/q3_alert_frontier.png)
*Figure 10 — Alerts raised vs degraded weeks caught on unseen 2012 weeks.*

| Policy (2012, 52 weeks, 6 degraded) | Alerts | Caught | Precision | Recall |
|---|---|---|---|---|
| Out of the box: fixed, Evidently default | 52 | 6 | 12 % | 100 % |
| Rolling 4 weeks, Evidently default | 27 | 3 | 11 % | 50 % |
| Previous year, Evidently default (50 weeks) | 24 | 1 | 4 % | 17 % |
| Best calibrated drift share (rolling, threshold 73 %) | 8 | 2 | 25 % | 33 % |
| Importance-weighted drift (fixed, Wasserstein) | 7 | 2 | 29 % | 33 % |
| **Fixed reference · PSI(`r24`) ≥ 0.33** | **4** | **3** | **75 %** | **50 %** |
| Early warning: WAPE of Mon–Wed > SLO (known Thursday) | 13 | 3 | 23 % | 50 % |
| **Weekly WAPE SLO check** (known when the batch runs) | 6 | 6 | 100 % | 100 % |

### 4.5 Answer

* **Reference: fixed** (the training data saved with the model version), because the question is "can this
  model still be trusted?". Rolling is the right reference for a *different* question (sudden pipeline or
  behaviour changes); previous-year must not be used for this model.
* **Test and threshold: an effect size (PSI or Wasserstein), not a p-value, on the model-relevant column
  `r24`, with a threshold calibrated against degradation** (PSI ≥ 0.33). On unseen 2012 data, 4 alerts, 3
  true. That is 13× fewer alerts than out of the box, and 6× the precision.
* **No reference/threshold combination makes the *dataset-level* drift verdict match degradation.** The
  share-of-drifted-columns statistic is uninformative here (AUC ≈ 0.5).
* **The best alert is not a drift alert.** True counts arrive every hour, so the week's WAPE is available when
  the batch job runs. The SLO check is exact by construction. Drift reports remain valuable as the diagnostic
  layer (*why* did this week degrade: heat, holiday, outage?) and as an early warning when labels are late.

---

## 5. Recommended monitoring policy

| Layer | Signal | Reference | Threshold | Action |
|---|---|---|---|---|
| 1 · Outcome (primary) | weekly WAPE | validated WAPE of the model version | > 1.25 × | page on-call; open the week's drift report |
| 2 · Model-aware drift | PSI of `r24` | fixed (training period) | ≥ 0.33 (calibrated) | ticket: demand shock, check calendar/weather |
| 3 · Diagnostics (no alert) | all columns, Wasserstein/JS + PSI | fixed and rolling | report only | root-cause analysis, retraining evidence |
| 4 · Pipeline health | schema, missing hours, row counts | rolling | hard rules | page on-call (data incident) |

Recalibrate layer 2 whenever a new model version is promoted, using the same out-of-sample protocol.
Retraining evidence for this model: the degraded weeks are holidays, heat and storms, all absent from a
January–February training set. Training on a full year (or adding holiday-proximity and temperature-regime
features) is the remedy, not a reaction to weekly weather drift.

---

## 6. Limitations and threats to validity

* **13 degraded weeks (6 in the test year)** is a small number of positive examples. Out-of-sample precision and
  recall are reported as counts so the uncertainty is visible; the ranking of approaches (AUC ≈ 0.5 for the
  dataset-level share vs 0.67–0.78 for `r24` against the fixed reference) is the robust result, not the exact thresholds.
* **The SLO tolerance (25 %) is a business choice.** At 15 % there are 22 degraded weeks, at 40 % nine. The
  conclusions hold at all three.
* **`r24` is derived from past demand.** It is a near-label signal, which is why it works. In a setting where
  labels arrive late, it would arrive late too.
* **Week-level context** (outage, heavy weather, holidays) is read from the dataset itself. External events are
  mentioned only where the data shows them (e.g. missing hours).
* **One model family.** The ablation shows conclusions depend on the model; they were not repeated for other
  learners.

---

## 7. Reproducibility

`make all` (or `docker compose up` + `docker compose run --rm experiments`) regenerates every number and figure
in this report from the raw file: deterministic seed, pinned versions, configuration in one YAML file. 23
automated tests cover data integrity, leakage (features at *t* never read the last 23 hours), drift-test
semantics (including Evidently's size-dependent default), the API contract, training/serving skew and the
dashboard.

---

## Appendix A — Stack evidence

* MLflow registry (Docker stack): `bike-demand-regressor`, version 1, alias `@champion`
  (`docs/evidence/docker_mlflow_registry.png`).
* Live replay through the API: 16,018 predictions; weekly job in `--source log --loop` mode; results identical
  to the offline pipeline (maximum absolute difference 0.0 on MAE, WAPE, drift share and every column score).
* Dashboard, Evidently reports, MLflow monitoring metrics: `docs/evidence/`.
