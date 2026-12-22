# Defence Q&A: likely questions, crisp answers

## Design

**Why not just train on raw counts like everyone else?**
Trees cannot predict above the largest target they saw (327/h in Jan–Feb). Demand reaches 977/h in 2012. The raw
model breaches the SLO in 89/95 weeks. Predicting the log-ratio to a weekly baseline makes the model invariant
to the demand level; it breaches the SLO in 13. Both look similar on validation (MAE 22.3 vs 24.3): offline
validation could not have told them apart.

**Isn't using lagged counts cheating?**
No. The brief says real counts are known at the end of each hour. I only use counts at least 24 h old (day-ahead
planning). A unit test changes the count at *t* and asserts no feature at *t … t+23* changes.

**Why WAPE and a 25 % tolerance?**
MAE scales with demand (91/95 weeks would be "degraded" with a raw-MAE rule). WAPE is scale-free and robust to
hours with ~0 rentals (unlike MAPE). 25 % is a business tolerance; I report 15 % (22 weeks) and 40 % (9 weeks),
and the conclusions do not change.

**Why is the reference stored with the model in MLflow?**
Drift is relative to what the model learnt. When v2 is promoted, its own training data becomes the reference
automatically. It also gives auditability: any weekly report can be reproduced from the model version alone.

**Why out-of-fold predictions in the reference?**
In-sample predictions fit the training data too well and are smoother than production predictions, which would
create artificial prediction drift.

**Why validate on the last two weeks instead of a random 20 %?**
Random splits leak future information in time series (neighbouring hours are nearly identical). A time-ordered
hold-out mimics deployment.

## Statistics

**What exactly is wrong with p-values for drift?**
A p-value measures evidence against "identical distributions", not the size of the difference. Real
distributions are never identical, so with enough data p → 0 (2011 vs 2012 temperature: Wasserstein 0.08,
p = 10⁻¹¹). And KS assumes independent rows: hourly weather has ρ₁ = 0.98, so 168 rows ≈ 2 independent
observations, and KS fires on 100 % of no-drift weeks in my A/A test.

**Then just use daily data?**
Daily means give n = 7: almost no power, and the verdict is still driven by n (humidity flagged 93 % of weeks
hourly, 33 % daily, same weeks). Changing the granularity changes the answer without changing the reality.

**Then correct the p-value for autocorrelation?**
I did (n_eff = n(1−ρ)/(1+ρ)). False alarms vanish, but so does nearly all power, and it still answers the wrong
question. Effect sizes with calibrated thresholds answer the right one.

**Aren't distances also sample-size dependent?**
Yes, in the opposite direction: they are biased upwards on small samples. With 168 random hours the Wasserstein
noise floor is ≈ 0.14, above Evidently's default 0.1. That's why thresholds must be calibrated against
degradation instead of taken from defaults.

**What's the multiple-testing issue?**
11 columns at α = 0.05: 43 % chance per week of at least one false column alarm under perfect independence.

**What did you discover about Evidently's defaults?**
The default test depends on reference size: ≤ 1,000 rows → KS/χ² p-values; > 1,000 → Wasserstein/JS distances.
My fixed reference (1,176 rows) gets distances, the rolling one (672) p-values. A unit test pins this behaviour.

## Results

**Why is `holiday` drifted every single week?**
The reference has 2 holidays in 52 days (4 %). A normal week has 0 % holidays: JS distance ≈ 0.12 ≥ 0.1. The
absence of a holiday is reported as drift.

**Why is the previous-year reference worse than random?**
The degraded weeks are mostly holiday weeks; the same week one year earlier contains the same holiday, so drift
*decreases* exactly when the model fails. That reference removes seasonality and calendar effects; this model
never learnt them (trained on Jan–Feb), so they're precisely what hurts it.

**Why does `r24` work as a drift signal?**
It's the model's most important input (permutation importance 0.16) and it's built from recent demand, so it moves
when demand behaves unusually (holidays, storms, heat). It's close to the label. Weather columns drift every
week but matter little to a ratio model.

**Isn't 3/4 on 2012 too few to trust?**
Yes, 6 positives in the test year is small. That's why I report counts, and why the robust conclusion is the
ranking: the dataset-level drift share has AUC ≈ 0.5 across 12 configurations, `r24` against the fixed reference 0.67–0.78.

**So is drift monitoring useless?**
No. It's the wrong *primary alert* when labels arrive quickly, as they do here. It's the right tool to *explain*
a degradation (which inputs moved), to detect pipeline incidents (schema, missing data), and to warn early when
labels are delayed (credit, churn, medicine).

**What would you do to fix the 13 degraded weeks?**
Retrain on a full year (holidays, heat), add holiday-proximity features (the pre-Christmas weeks have no holiday
flag) and a temperature-regime feature. Recalibrate the drift thresholds for the new version with the same
2011/2012 protocol.

## Engineering

**How do you know there's no training/serving skew?**
The same `lag_features` and `model_input` functions are used in training and in the API. I replayed both years
through the API and monitored from its prediction log: every weekly metric matched offline scoring with a
maximum difference of 0.0. A test also compares online and offline predictions for one day.

**What bug did integration testing catch?**
MLflow's signature enforcement rejected integer `weathersit` from the API because the training frame stored it
as float (NaN-reindexed grid). Unit tests on offline scoring never saw it. Fix: a single `model_input()` that casts
to float64 everywhere.

**Is the batch job safe to re-run?**
Yes: idempotent and incremental. It skips weeks already in the summary; `--full-refresh` recomputes everything.
In Docker it runs in `--loop` mode like a cron job.

**How big is the output and why?**
240 Evidently HTML reports. Each embeds a 3.5 MB JS renderer; I store it once and reference it, so ≈ 1 GB → 141 MB,
and every report still opens standalone.

**Reproducibility?**
Seed 42, pinned versions, one YAML config, hash-validated data, `make all` regenerates every number and figure.
