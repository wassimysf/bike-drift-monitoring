# Live demo script (10 minutes)

**Before the session:** `docker compose up --build -d` and let the replay and monitor finish (≈ 10 min), then
`docker compose run --rm experiments`. Open five tabs: MLflow :5000, API :8000/docs, dashboard :8501, reports
:8080, and the repo in your editor. Have `make test` output ready in a terminal.

| Time | Show | Say |
|---|---|---|
| 0:00 | README table | "The team is drowning in drift alerts. Out of the box, Evidently flags all 95 weeks; only 13 really degrade. I'll show why, and the fix." |
| 0:45 | `docker compose ps` | "Seven services: MLflow, a one-shot trainer, the FastAPI service, a replay, the weekly monitor, a dashboard and a reports server. Healthchecks enforce the start order." |
| 1:30 | MLflow → Models → `bike-demand-regressor` | "Version 1 carries the `@champion` alias. The API and the batch job load the alias, not a file path." |
| 2:00 | MLflow → run → artifacts `monitoring/` | "The reference dataset and the model card are logged *with* the model version. A drift report is always computed against the data that version learnt from." |
| 2:30 | API `/docs` → `POST /predict` (example body) → Execute | "Day-ahead prediction. The service computes its lag features from the actuals it received on `/feedback`, with the same function as training. Every prediction is logged." |
| 3:15 | `docker compose logs monitor` | "The weekly batch job polls the prediction log and processes each completed week: Evidently against three references, four test families." |
| 3:45 | Dashboard → Overview | "95 flagged, 13 degraded, 14 % precision. Top: WAPE and the SLO. Bottom: the column flags. Weather drifts every week, and `holiday` drifts every week because a week *without* a holiday differs from a reference with 4 % holidays." |
| 4:45 | Dashboard → Drill-down → week 2011-07-18 → show Evidently report | "A real degraded week: heat wave, 39 °C, the model is worse than the naive baseline. Here's Evidently's own report for that week." |
| 5:30 | Dashboard → Q2 | "The statistics trap. Same two years, more rows: p goes to 10⁻¹¹ while the effect size stays at 0.08. And the A/A test: no drift by definition, KS fires 100 % of the time, because a week of hourly temperatures is worth about two independent observations." |
| 7:00 | Dashboard → Q3 heatmap | "Evidently's drift share is a coin flip against degradation, for every reference and test. The previous-year reference is worse than random: last year's same week has the same holiday." |
| 7:45 | Q3 frontier | "Calibrated on 2011, tested on 2012: PSI on `r24` against the fixed reference gives 4 alerts, 3 true, vs 52. And since counts arrive hourly, the primary alert should be the WAPE SLO itself; drift reports explain *why*." |
| 8:45 | Terminal: `make test` | "22 tests: data integrity, no leakage, drift semantics including Evidently's size-dependent default, API contract, and a skew test: the live replay reproduces the offline numbers with a difference of exactly zero." |
| 9:30 | README → recommendation table | "Four layers: outcome SLO, model-aware drift, diagnostics, pipeline health. Questions?" |

**If something breaks live:** everything is also generated offline. `make dashboard` serves the same results
from `reports/`, and every Evidently report opens directly from `reports/index.html`.
