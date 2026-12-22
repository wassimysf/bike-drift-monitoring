# M3 — Batch drift reports and the statistics trap

**MLOps · ESIB · Fall 2026** — UCI Bike Sharing (hourly), weekly Evidently drift reports, MLflow registry,
FastAPI service, Docker Compose.

> *A city bike service predicts hourly rentals to place bikes. Every week, a batch job checks whether the data
> has drifted. After a few weeks, the team is drowning in drift alerts.*

This repository reproduces that situation end to end, explains it with evidence, and fixes it.

| | Out-of-the-box Evidently (fixed reference) | This project's recommendation |
|---|---|---|
| Weeks flagged as drifted | **95 / 95** | — |
| Weeks that really degrade (WAPE SLO) | 13 | 13 |
| Precision of the drift alert | 14 % | 75 % (on unseen 2012 data) |
| Alerts raised in 2012 | 52 | 4 drift alerts + the SLO check |
| AUC of Evidently's drift share vs degradation | 0.31 – 0.54 (every reference × test) | 0.78 (Wasserstein of `r24`) |

**Headline findings**

1. **Q1.** With the training period as reference, Evidently flags *every* week (95/95, 706 column alerts). Only
   13 weeks breach the error SLO. Seasons look like drift; a week without a holiday looks like drift.
2. **Q2.** p-values measure sample size, not drift. Two years with a negligible weather difference
   (Wasserstein 0.08) give KS p = 10⁻¹¹. In an A/A test with *no drift by definition*, KS fires on **100 %** of
   one-week temperature blocks (vs 1.5 % for iid hours): hourly weather has lag-1 autocorrelation 0.98, so
   168 hours carry the information of ~2 independent observations.
3. **Q3.** No reference or threshold on the dataset-level drift share matches degradation (AUC ≈ 0.5). What
   works: an effect-size test (PSI/Wasserstein) on the column the model relies on (`r24`), against the data
   the model learnt from (fixed reference), with a threshold calibrated on 2011 and validated on 2012 — and the
   WAPE SLO itself as the primary alert, since true counts arrive every hour.

📄 Full report: [`docs/REPORT.md`](docs/REPORT.md) ([PDF](docs/REPORT.pdf)) · 🎓 Learning guide: [`docs/LEARNING_GUIDE.md`](docs/LEARNING_GUIDE.md)
· 🎤 Demo script: [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) · ❓ Defence Q&A: [`docs/DEFENSE_QA.md`](docs/DEFENSE_QA.md)

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline
      D[(hour.csv<br/>sha256-validated)] --> T[trainer<br/>bikemon.train]
      T -->|model + reference.parquet<br/>+ model_card.json| M[(MLflow<br/>registry @champion)]
    end
    subgraph Online
      R[replay<br/>scripts/replay.py] -->|POST /predict/batch<br/>tomorrow's 24 h| A[api<br/>FastAPI]
      R -->|POST /feedback<br/>actual counts, hourly| A
      M -->|load @champion| A
      A -->|prediction log| L[(SQLite<br/>predictions + actuals)]
    end
    subgraph Weekly batch
      L --> B[monitor<br/>bikemon.batch --loop]
      M -->|reference saved<br/>with the model version| B
      B -->|Evidently HTML ×3 references| H[reports server :8080]
      B -->|weekly_summary.parquet| S[dashboard :8501]
      B -->|step-wise metrics| M
    end
```

| Service | Port | Role |
|---|---|---|
| `mlflow` | 5000 | tracking server + model registry (`bike-demand-regressor@champion`) |
| `trainer` | — | one-shot: CV, validation, registration, reference dataset |
| `api` | 8000 | FastAPI: `/predict`, `/predict/batch`, `/feedback`, `/reload`, `/metrics`, `/docs` |
| `replay` | — | replays 2011–2012 in time order as a day-ahead planning loop |
| `monitor` | — | the weekly batch job, polling the prediction log for completed weeks |
| `dashboard` | 8501 | Streamlit: week-by-week drift vs WAPE, drill-down, Q2, Q3 |
| `reports` | 8080 | every weekly Evidently HTML report |

## Quick start

### Docker (the demo)

```bash
docker compose up --build -d          # ≈ 3 min to build the first time
docker compose logs -f replay monitor # watch weeks being monitored live
docker compose run --rm experiments   # Q1–Q3 analyses + figures (after the monitor has caught up)
```

Then open MLflow (http://localhost:5000), the API docs (http://localhost:8000/docs), the dashboard
(http://localhost:8501) and the reports (http://localhost:8080).
`REPLAY_SPEED=20 docker compose up -d` replays 20 simulated days per second (default 10).
Linux hosts whose user is not UID 1000: `APP_UID=$(id -u) docker compose up --build -d`.

### Local (no Docker)

```bash
python3.13 -m venv .venv && source .venv/bin/activate
make install
make all        # train (≈ 1 min) → weekly batch, 95 weeks × 3 references × 4 tests (≈ 8 min) → experiments (≈ 3 min)
make test-all   # 22 tests
make dashboard  # http://localhost:8501
```

Everything is deterministic (seed 42, pinned versions): `make all` reproduces every number in the report.

## Repository layout

```
configs/config.yaml          single source of truth: dates, features, thresholds, seed
data/raw/hour.csv            UCI #275, validated by SHA-256, row count and total rentals
src/bikemon/
  data.py                    loading, validation, complete hourly grid (missing ≠ zero)
  features.py                day-ahead lag features + log-ratio target (shared offline/online)
  train.py                   rolling-origin CV, hold-out validation, MLflow registration, reference
  model.py                   MLflow pyfunc wrapper (features + base → rentals)
  scoring.py                 offline scoring or prediction-log replay (identical by test)
  drift.py                   Evidently wrapper, 3 references, 4 test families, shared-bundle HTML
  batch.py                   the weekly batch job (idempotent, incremental, --loop)
  metrics.py                 MAE, WAPE, skill, degradation SLO
  experiments/q1_*.py …      one script per report question; run_all.py
service/app.py               FastAPI inference service + Prometheus metrics
scripts/replay.py            time-ordered replay through the API
dashboard/app.py             Streamlit dashboard
docker/Dockerfile            one pinned image for every service
docker-compose.yml           the full stack
tests/                       data integrity, leakage, drift semantics, API contract, skew, dashboard
docs/                        report, learning guide, demo script, defence Q&A, figures, evidence
reports/                     generated: weekly_summary.{parquet,csv}, Evidently HTML, experiment outputs
```

## Key design decisions

| Decision | Why |
|---|---|
| **Day-ahead log-ratio target** (`log1p(cnt) − log1p(weekly baseline)`) | Ridership grew 65 % in a year; trees cannot extrapolate above the training maximum (327/h). A raw-count model breaches the SLO in 89/95 weeks; the ratio model in 13. |
| **Degradation = WAPE > 1.25 × validated WAPE** | MAE scales with demand: a raw-MAE rule calls 91/95 weeks "degraded". WAPE is scale-free; 25 % is the SLO tolerance (sensitivity at 15/40 %). |
| **Reference saved with the model version** | A drift report is only meaningful against the data *that* model learnt from. |
| **Out-of-fold predictions in the reference** | In-sample predictions are smoother than production ones and would bias prediction drift. |
| **Three references × four test families, all with Evidently** | The question is *which* reference and threshold; the grid answers it with real reports, not assumptions. |
| **Thresholds calibrated on 2011, evaluated on 2012** | Tuning and scoring on the same weeks would overfit 13 positive examples. |
| **Shared Evidently JS bundle** | Each report embeds a 3.5 MB renderer; sharing it cuts 240 reports from ≈ 1 GB to 141 MB. |
| **One feature function for training and serving** | No training/serving skew; a replay through the API reproduces the offline results to 0.0 difference. |

## Data

UCI Machine Learning Repository #275, *Bike Sharing Dataset* (Fanaee-T & Gama, 2013), CC BY 4.0. Capital
Bikeshare, Washington D.C., 2011–2012, 17,379 hourly rows. Training: 2011-01-08 → 2011-02-28 (the first week of
January only provides lag history); validation: 2011-02-15 → 2011-02-28 (time-ordered hold-out); production:
95 full ISO weeks from 2011-03-07 to 2012-12-30.
