# M3 — Batch drift reports and the statistics trap
# `make help` lists every target.

PY      ?= python3
export PYTHONPATH := src:.
export MLFLOW_DISABLE_TELEMETRY := true

.DEFAULT_GOAL := help
.PHONY: help install train batch experiments all test test-all lint dashboard api replay mlflow-ui \
        up down logs demo clean clean-all

help: ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

install: ## install pinned dependencies (local, no Docker)
	$(PY) -m pip install -r requirements-dev.txt

# ------------------------------------------------------------------ pipeline (local)
train: ## train, validate, register @champion in MLflow (+ reference dataset)
	$(PY) -m bikemon.train

batch: ## weekly Evidently batch job over all 95 production weeks (~8 min)
	$(PY) -m bikemon.batch --full-refresh

experiments: ## Q1, Q2, Q3 analyses + every report figure (~3 min)
	$(PY) -m bikemon.experiments.run_all

all: train batch experiments ## full reproduction from scratch

# ------------------------------------------------------------------ quality
test: ## fast tests (no trained model needed)
	$(PY) -m pytest -q -m "not slow"

test-all: ## all tests incl. end-to-end (needs `make all`)
	$(PY) -m pytest -q

lint: ## ruff
	ruff check src service scripts tests dashboard

# ------------------------------------------------------------------ services (local)
api: ## FastAPI service on :8000
	uvicorn service.app:app --port 8000

replay: ## replay 2011-2012 through the API (20 simulated days / s)
	$(PY) scripts/replay.py --url http://localhost:8000 --speed 20

dashboard: ## Streamlit dashboard on :8501
	streamlit run dashboard/app.py

mlflow-ui: ## MLflow UI on :5000 over the local registry
	mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000

# ------------------------------------------------------------------ Docker
up: ## full stack: mlflow -> trainer -> api -> replay + monitor, dashboard, reports
	docker compose up --build -d
	@echo "MLflow http://localhost:5001 | API http://localhost:8000/docs | Dashboard http://localhost:8501 | Reports http://localhost:8080"

logs: ## follow replay + monitor logs
	docker compose logs -f replay monitor

demo: up ## stack + experiments once the monitor has caught up
	docker compose run --rm experiments

down: ## stop the stack (keeps volumes)
	docker compose down

clean: ## remove generated outputs (keeps the raw data)
	rm -rf reports/* artifacts/* docs/figures/*.png

clean-all: clean ## also wipe the local MLflow registry and Docker volumes
	rm -rf mlruns
	-docker compose down -v
