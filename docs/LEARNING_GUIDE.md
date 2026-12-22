# Learning guide — understand every piece of M3

This guide teaches you everything in the project, from first principles, in the order you need it. Read it
once top to bottom, then use it as a reference. Each section ends with **"Say it in one sentence"**: the
sentence to use if the instructor asks.

---

## Part 1 — The big picture

### 1.1 What problem is this project about?

A model is trained once, then used for months. The world keeps changing. **Monitoring** answers: *can we still
trust the model this week?*

The ideal is to measure the model's error directly. That requires the **true answer** (the label), which often
arrives late (did this loan default? we know in 2 years). So teams also watch the **inputs**: if the input data
starts looking different from the training data, that's a warning sign. This is **drift detection**.

The trap this project is about: input drift is *not* the same thing as the model getting worse. A team that
alerts on every drift ends up "drowning in alerts" and starts ignoring them, including the real ones.

> **Say it in one sentence:** Drift is a property of the data; degradation is a property of the model on that
> data. The job of monitoring is to alert on the second, using the first only when it predicts the second.

### 1.2 Vocabulary of drift

| Term | Meaning | Bike example |
|---|---|---|
| **Covariate (data) drift** | The input distribution P(X) changes | Summer is warmer than the winter training data |
| **Prior (label) drift** | The target distribution P(y) changes | Ridership grows 65 % in a year |
| **Concept drift** | The relation P(y given X) changes | In winter, warmer means more riders; in a heat wave, warmer means *fewer* |
| **Degradation** | The model's error gets worse | WAPE goes above the SLO |

Only degradation costs money. The other three may or may not cause it, depending on the model.

---

## Part 2 — The data and the model

### 2.1 The dataset

UCI Bike Sharing: Capital Bikeshare in Washington D.C., 2011–2012, one row per hour (17,379 rows). Columns:
hour, weekday, holiday, working day, weather situation (1 = clear … 4 = heavy rain/snow), temperature, feeling
temperature, humidity, wind speed (all scaled 0–1), and the target `cnt` = rentals in that hour.

165 hours are missing from the file (hours with no rentals, outages such as hurricanes). We keep them **missing**,
not zero, because we cannot tell "nobody rode" from "the system was down". That matters for lag features and
for the weekly error.

The loader checks the file's **SHA-256 hash**, row count and total rentals. If someone hands you a modified copy,
the code refuses to run instead of silently producing wrong reports. (The UCI site was unreachable while
building, so a GitHub mirror was used, and these checks prove it is byte-identical to the official file.)

### 2.2 The split — why time order matters

Brief: *train on January–February 2011; the following weeks are production.*

* **Never shuffle time series.** If you train on random hours, the model sees Tuesday 9 am and is tested on
  Tuesday 8 am of the same day: it looks great offline and fails in production. All our splits are by time.
* **Training:** 2011-01-08 → 2011-02-28. January 1–7 is used only as *history* for the lag features.
* **Validation:** the last two weeks of the training period (Feb 15–28), a **time-ordered hold-out**.
* **Hyper-parameters:** chosen by **rolling-origin CV**: train on weeks 1..k, validate on week k+1, for the last 3
  weeks before validation. This imitates how the model is really used.
* **Production:** 95 full weeks (Monday to Sunday) from 2011-03-07 to 2012-12-30.

### 2.3 Day-ahead features and leakage

Bikes are moved the day before, so to predict hour *t* we may only use counts known at *t − 24 h*.

* `base` = mean count at the same hour over the previous 7 days (t−24h, t−48h, …, t−168h).
* `r24` = log1p(count 24 h ago) − log1p(base): "was yesterday busier or quieter than usual?"

**Leakage** = using information at training time that you would not have at prediction time. A unit test proves
there is none: it changes the count at hour *t* and checks that no feature for hours *t … t+23* changes.

### 2.4 The most important modelling decision: the ratio target

Gradient-boosted **trees cannot extrapolate**. A tree predicts by averaging training targets in a leaf. If the
largest count it ever saw is 327, it can never predict 800, even in July 2012 when 800 is normal.

The naive model (predict the raw count) therefore degrades every week from April 2011 onward (89/95 weeks
breach the SLO). The fix is to predict a **ratio**:

    y = log1p(cnt) − log1p(base)

The tree learns *relative* effects ("rain cuts demand by 30 %", "8 am on a working day is 2.5× the weekly
average"). These transfer to any demand level; `base` carries the level. We invert at the end:
`prediction = expm1(log1p(base) + ŷ)`.

**Why `log1p`?** log turns ratios into differences, so a tree's additive splits model multiplicative effects;
`log1p(x) = log(1 + x)` is defined at x = 0 (an hour with 0 rentals).

> **Say it in one sentence:** Because trees cannot extrapolate beyond the training range and demand grew 65 %,
> I predict the log-ratio to a weekly baseline, which makes the model invariant to the demand level.

### 2.5 The metrics

* **MAE** (mean absolute error) = average |actual − predicted|, in bikes per hour. Easy to explain, but it
  **scales with demand**: summer MAE is 3× winter MAE even for an equally good model.
* **WAPE** (weighted absolute percentage error) = Σ|error| / Σ actual = MAE / mean demand. Scale-free, so we
  can compare January with July. Unlike MAPE, it does not explode on hours with 0–2 rentals.
* **Skill** = 1 − MAE_model / MAE_naive. Positive = better than "repeat last week's average".
* **SLO** (service-level objective): an explicit promise. Ours: *WAPE ≤ 1.25 × the validated WAPE (0.271),
  i.e. ≤ 0.339*. A week above it is **degraded**. 13 of 95 weeks are.

> **Say it in one sentence:** I define degradation on WAPE, not MAE, because MAE grows with demand: a raw-MAE
> rule calls 91 of 95 weeks degraded while the model is fine.

---

## Part 3 — The MLOps tools

### 3.1 MLflow

| Concept | What it is | In this project |
|---|---|---|
| **Experiment / run** | A run records parameters, metrics and files (artifacts) of one execution | `m3-training` (training), `m3-weekly-monitoring` (batch runs) |
| **Model registry** | Named models with numbered versions | `bike-demand-regressor` v1 |
| **Alias** | A movable pointer to a version | `@champion`: the API and batch job load `models:/bike-demand-regressor@champion` |
| **pyfunc** | A generic "predict" wrapper | `BikeDemandModel` takes features + base and returns rentals |
| **Signature** | The input schema MLflow enforces | Caught a real bug: int vs float `weathersit` |

**Why save the reference with the model version?** A drift report compares production with *the data the model
learnt from*. If v2 is trained on 2011, its reference must be 2011, not January. Storing `reference.parquet`
and `model_card.json` as artifacts of the model's run makes this automatic: load the champion, get its reference.

**Why out-of-fold predictions in the reference?** The reference includes a `prediction` column so we can monitor
prediction drift. In-sample predictions are smoother than real ones, so each training week is predicted by a
model trained on the other weeks.

### 3.2 Evidently

`Report([DataDriftPreset()]).run(current_data=week, reference_data=reference)`:

1. For **each column**, Evidently runs a test and decides "drifted" or not.
2. It counts the drifted columns. If ≥ 50 % (`drift_share`) drifted → **dataset drift**.

The test per column depends on the column type and, **by default, on the reference size**:

| Reference rows | Numerical column | Categorical column |
|---|---|---|
| ≤ 1,000 | KS test, drift if p < 0.05 | χ² (or Z-test if binary), drift if p < 0.05 |
| > 1,000 | Wasserstein distance (normed), drift if ≥ 0.1 | Jensen–Shannon distance, drift if ≥ 0.1 |

Our fixed reference has 1,176 rows → distances; the rolling reference has 672 → p-values. So comparing them
"with defaults" compares two different statistics. We therefore also run every reference with the test forced
(`num_method`, `cat_method`, `method`).

Each Evidently HTML report embeds the same 3.5 MB JavaScript renderer. The batch job stores it once in
`reports/evidently/_assets/` and references it, so 240 reports take 141 MB instead of about 1 GB.

### 3.3 FastAPI service, replay and the batch job

* **API** (`service/app.py`): `/predict/batch` receives tomorrow's 24 hours (weather + calendar), computes the lag
  features **itself** from the counts received on `/feedback`, predicts, and writes each prediction to SQLite.
  `/metrics` exposes Prometheus counters (requests, latency, predicted values). `/reload` re-reads `@champion`
  (hot model swap after a promotion).
* **Replay** (`scripts/replay.py`): plays 2011–2012 in time order like production: at each simulated midnight it
  asks for the next day's forecasts, then sends the real counts hour by hour.
* **Batch job** (`bikemon.batch`): **idempotent** (re-running does not duplicate work) and **incremental**
  (processes only completed weeks not yet in the summary). With `--loop` it behaves like a weekly cron job
  while the replay runs.
* **Skew test:** monitoring the API's log gives *exactly* the same numbers as offline scoring (difference 0.0).
  That proves the service computes features identically to training: no **training/serving skew**.

### 3.4 Docker Compose

One image (pinned dependencies) for every service; `docker-compose.yml` starts them in order using healthchecks:
`mlflow` (healthy) → `trainer` (completed successfully) → `api` (healthy) → `replay` + `monitor`; `dashboard` and
`reports` serve the outputs. Volumes keep MLflow's database and the reports across restarts.

---

## Part 4 — The statistics you must master

### 4.1 Hypothesis tests and p-values

A test starts from a **null hypothesis** H₀ ("both samples come from the same distribution") and computes a
**p-value**: *if H₀ were true, the probability of seeing a difference at least this large*. Small p → we reject
H₀ → "drift".

What a p-value is **not**: it is not the size of the difference, nor the probability that drift is real.

### 4.2 The KS test

The **Kolmogorov–Smirnov** statistic D is the largest vertical gap between the two empirical cumulative
distribution functions (0 = identical, 1 = no overlap). The p-value depends on D **and on the sample sizes**:
for a fixed D, more rows → smaller p. Roughly, the threshold D needed for p < 0.05 shrinks like 1/√n.

### 4.3 Why p-values become useless for monitoring (the "statistics trap")

1. **Sample size.** Real data are never *exactly* the same distribution. With enough rows, any tiny difference
   gives p ≈ 0. Our Figure 5: 2011 vs 2012 temperature, a negligible difference (Wasserstein 0.08), gives
   p = 10⁻¹¹ on the full years, and "no drift" on 24 hours. The verdict tracks *n*, not the drift.
2. **Autocorrelation.** KS assumes the rows are **independent**. Hourly temperature is not: each hour is almost
   the previous one (lag-1 autocorrelation ρ = 0.98). The **effective sample size** is

       n_eff = n × (1 − ρ) / (1 + ρ) = 168 × 0.02 / 1.98 ≈ 1.9

   A week of temperatures is 168 rows but only about 2 independent observations, so KS is overconfident by a
   factor of ~90. Our A/A test proves it: comparing weeks of the *training* period with the rest of the training
   period (no drift by definition), KS fires 100 % of the time; with randomly drawn (independent) hours, 1.5 %.
3. **Multiple testing.** 11 columns × α = 0.05 → 43 % chance per week of at least one false alarm, even with
   perfectly independent data.
4. **Granularity.** The same weeks tested on hourly rows (n = 168) or daily means (n = 7) give different verdicts
   (humidity: 93 % vs 33 % of weeks flagged). Aggregation lowers *n* and power; it does not fix the logic.

> **Say it in one sentence:** A p-value measures how sure we are that two distributions differ, and with
> enough (or autocorrelated) data we are always sure; what monitoring needs is how *much* they differ, which
> is an effect size.

### 4.4 Effect sizes (distances)

* **Wasserstein distance (normed)**, the "earth mover's distance": the average amount you need to move
  probability mass to turn one distribution into the other, divided by the reference standard deviation.
  0.1 = a shift of a tenth of a standard deviation.
* **Jensen–Shannon distance** (categorical): a symmetric, bounded (0–1) measure of how different two category
  distributions are.
* **PSI** (Population Stability Index), banking's standard: bin the reference into 10 quantiles, compare the
  shares: PSI = Σ (cur% − ref%) × ln(cur% / ref%). Rule of thumb: < 0.1 stable, 0.1–0.25 moderate,
  > 0.25 major shift.

Effect sizes do not shrink to zero with *n*, but they have their own small-sample problem: **they are biased
upwards on small samples** (noise looks like distance). Our Figure 5, right: with 168 random hours the
Wasserstein noise floor is ≈ 0.14, already above Evidently's 0.1 threshold. **Thresholds must be calibrated**,
not taken from defaults.

### 4.5 Evaluating an alert rule

An alert rule is a **classifier**: it predicts "degraded" or "not degraded" for each week.

* **Precision** = of the alerts raised, how many were real (on-call trust).
* **Recall** = of the real degraded weeks, how many we caught.
* **F1** = harmonic mean of precision and recall (used to pick thresholds).
* **ROC AUC** = probability that a random degraded week gets a higher drift score than a random healthy one.
  0.5 = coin flip, 1.0 = perfect. It evaluates a signal **without choosing a threshold**.
* **Out-of-sample calibration**: we tuned thresholds on 2011 and measured on 2012. Tuning and measuring on the
  same weeks would overfit (only 13 positives).

---

## Part 5 — The three answers, explained

### Q1 — Fixed reference: how many weeks flagged, how many degraded?

**95/95 flagged, 13 degraded (precision 14 %).** Why everything is flagged:
* weather columns differ from January–February every week (seasons);
* `holiday`: the reference has 4 % holiday hours; a normal week has 0 %, which is a JS distance ≈ 0.12 ≥ 0.1;
* `prediction` grows with demand.
The 13 degraded weeks are holidays, heat waves (up to 41 °C), storms/outages and pre-Christmas weeks: things a
January–February training set never contained.

The ablation (raw-count model: 89 bad weeks under the same drift) proves that whether a drift matters depends on
the model.

### Q2 — The sample-size trap

See Part 4.3. Three experiments: hourly vs daily, growing windows (p collapses, effect size flat), A/A test
(autocorrelation). Plus Evidently's size-dependent default test.

### Q3 — Which reference and threshold?

* **The dataset-level drift share never works** (AUC 0.31–0.54, all 12 reference × test combinations).
* **Previous-year reference is worse than random** (AUC ≈ 0.35): last year's same week has the same holiday, so
  it hides exactly the calendar effects that hurt this model.
* **What works:** fixed reference + effect size (PSI) on `r24`, threshold 0.33 calibrated on 2011: in 2012, 4
  alerts, 3 true (75 % precision, 50 % recall) vs 52 alerts out of the box.
* **Best of all:** labels arrive hourly, so alert on the weekly WAPE SLO directly, and use drift reports to
  explain *why*.

---

## Part 6 — Walk through the code (what each file does, in one line)

| File | One line |
|---|---|
| `configs/config.yaml` | Every date, feature, threshold and seed; change it, rerun, every number follows |
| `src/bikemon/data.py` | Load + validate (hash, rows, totals, ranges); complete hourly grid; missing stays missing |
| `src/bikemon/features.py` | Lag features (≥ 24 h old), ratio target and inverse, float64 model input |
| `src/bikemon/train.py` | Rolling-origin CV → validation → refit → reference (out-of-fold) → MLflow + `@champion` |
| `src/bikemon/model.py` | pyfunc wrapper so `load_model()` returns rentals directly |
| `src/bikemon/scoring.py` | Scored timeline from offline scoring or from the API's prediction log |
| `src/bikemon/drift.py` | Evidently wrapper → typed result; 3 references; shared HTML bundle; PSI and Wasserstein |
| `src/bikemon/batch.py` | The weekly job: performance + 3 refs × 4 tests per week; idempotent; `--loop` |
| `src/bikemon/metrics.py` | MAE, WAPE, skill, the SLO |
| `src/bikemon/experiments/` | One script per question; `run_all` prints the headline numbers |
| `service/app.py` | FastAPI: predict, feedback, reload, metrics; logs every prediction |
| `scripts/replay.py` | Time-ordered day-ahead replay through the API |
| `dashboard/app.py` | Streamlit: overview, week by week, drill-down with the Evidently report, Q2, Q3 |
| `tests/` | Integrity, leakage, drift semantics, API contract, skew, dashboard |

---

## Part 7 — Run it yourself (do this at least twice before the demo)

```bash
# Local
python3.13 -m venv .venv && source .venv/bin/activate
make install
make test            # 19 fast tests, seconds
make all             # ≈ 12 min: train → batch (95 weeks) → experiments
make dashboard       # open http://localhost:8501

# Docker
docker compose up --build -d
docker compose logs -f replay monitor
# MLflow :5000 · API :8000/docs · dashboard :8501 · reports :8080
docker compose run --rm experiments
docker compose down
```

Things to look at in MLflow: Experiments → `m3-training` → the run → artifacts `monitoring/reference.parquet`,
`model_card.json`; Models → `bike-demand-regressor` → alias `@champion`; `m3-weekly-monitoring` → a run →
metrics `wape`, `drift_share__fixed__default` plotted against step (= week).

---

## Part 8 — Check yourself

1. Why does a raw-count tree model fail in summer 2012? *(Trees can't extrapolate above the training max.)*
2. Why is `holiday` flagged in every week? *(4 % in the reference vs 0 % in a normal week: JS ≈ 0.12 ≥ 0.1.)*
3. What is the effective sample size of a week of hourly temperatures, and why? *(≈ 2; ρ = 0.98.)*
4. Why is the previous-year reference worse than random for this model? *(It shares the holidays that hurt
   a model trained on Jan–Feb.)*
5. Why calibrate on 2011 and test on 2012? *(Avoid overfitting a threshold to 13 positives.)*
6. When would drift monitoring be the *primary* alert? *(When labels arrive late: credit, churn, medical.)*
7. What did the live replay prove? *(No training/serving skew: identical results, difference 0.0.)*
8. Why WAPE and not MAPE? *(MAPE explodes on hours with ~0 rentals.)*
9. Evidently default on a 672-row reference uses which test? *(KS / χ², because ≤ 1,000 rows.)*
10. What would you change to reduce the 13 degraded weeks? *(Train on a full year, add holiday-proximity and
    temperature-regime features; not react to weekly weather drift.)*
