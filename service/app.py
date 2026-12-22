"""Inference service: day-ahead hourly bike demand.

Endpoints
---------
GET  /health            liveness + which model version is loaded
GET  /model             model card of the loaded @champion version
POST /predict           one hour  -> predicted rentals (logged)
POST /predict/batch     many hours (e.g. tomorrow's 24 hours) in one call
POST /feedback          actual rentals for one or more hours (late labels)
POST /reload            re-resolve @champion in the registry (hot model swap)
GET  /metrics           Prometheus metrics (requests, latency, predictions)

The service computes its own lag features from the actuals it has received via
/feedback, with the same `bikemon.features.lag_features` function used in
training, so there is no training/serving skew. Every prediction is written to
the SQLite prediction log that the weekly batch job reads.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from bikemon import tracking
from bikemon.config import load_config
from bikemon.features import lag_features, model_input

CFG = load_config()
DB_PATH = Path(os.environ.get("PREDICTION_DB", CFG.path("prediction_db")))

REGISTRY = CollectorRegistry()  # own registry: safe to import/reload (tests, workers)
REQUESTS = Counter("bike_requests_total", "Prediction requests", ["endpoint"], registry=REGISTRY)
LATENCY = Histogram("bike_request_latency_seconds", "Request latency", ["endpoint"], registry=REGISTRY)
PREDICTIONS = Histogram("bike_predicted_rentals", "Predicted hourly rentals",
                        buckets=(10, 25, 50, 100, 200, 300, 500, 750, 1000), registry=REGISTRY)
MISSING_LAGS = Counter("bike_missing_lag_total", "Prediction requests rejected for missing lag history",
                       registry=REGISTRY)
MODEL_VERSION = Gauge("bike_model_version", "Loaded model version", registry=REGISTRY)


class HourFeatures(BaseModel):
    ts: datetime = Field(..., description="Start of the hour to forecast", examples=["2011-07-04T08:00:00"])
    holiday: int = Field(..., ge=0, le=1)
    workingday: int = Field(..., ge=0, le=1)
    weathersit: int = Field(..., ge=1, le=4)
    temp: float = Field(..., ge=0, le=1, description="normalised temperature (t/41)")
    atemp: float = Field(..., ge=0, le=1, description="normalised feeling temperature (t/50)")
    hum: float = Field(..., ge=0, le=1)
    windspeed: float = Field(..., ge=0, le=1)


class Actual(BaseModel):
    ts: datetime
    cnt: int = Field(..., ge=0)


class State:
    lock = threading.Lock()
    model = None
    version: str | None = None
    card: dict = {}
    actuals: dict[pd.Timestamp, float] = {}


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    return con


def _init_db() -> None:
    feats = ", ".join(f"{f} REAL" for f in CFG.features)
    with _db() as con:
        con.execute(f"""CREATE TABLE IF NOT EXISTS predictions (
            request_id TEXT PRIMARY KEY, ts TEXT, model_version TEXT, {feats},
            base REAL, prediction REAL, created_at REAL)""")
        con.execute("CREATE TABLE IF NOT EXISTS actuals (ts TEXT PRIMARY KEY, cnt REAL, received_at REAL)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_pred_ts ON predictions(ts)")
        rows = con.execute("SELECT ts, cnt FROM actuals").fetchall()
    State.actuals = {pd.Timestamp(ts): cnt for ts, cnt in rows}


def _load_model(retries: int = 60, wait: float = 5.0) -> None:
    last = None
    for _ in range(retries):
        try:
            model, mv, _ref, card = tracking.load_champion(CFG)
            with State.lock:
                State.model, State.version, State.card = model, str(mv.version), card
            MODEL_VERSION.set(int(mv.version))
            return
        except Exception as exc:  # registry not ready yet (e.g. training still running)
            last = exc
            time.sleep(wait)
    raise RuntimeError(f"could not load @champion: {last!r}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_db()
    _load_model(retries=int(os.environ.get("MODEL_LOAD_RETRIES", 60)))
    yield


app = FastAPI(title="Bike demand forecaster (M3)", version="1.0.0", lifespan=lifespan)


def _featurize(hours: list[HourFeatures]) -> pd.DataFrame:
    df = pd.DataFrame([h.model_dump() for h in hours])
    df["ts"] = pd.to_datetime(df["ts"]).dt.tz_localize(None).dt.floor("h")
    df["hr"] = df["ts"].dt.hour
    df["weekday"] = (df["ts"].dt.dayofweek + 1) % 7
    with State.lock:
        counts = pd.Series(State.actuals, dtype=float)
    if counts.empty:
        counts = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    counts = counts.sort_index()
    idx = pd.DatetimeIndex(df["ts"])
    if len(counts):
        full = pd.date_range(min(counts.index.min(), idx.min() - pd.Timedelta(days=8)),
                             max(counts.index.max(), idx.max()), freq="h")
        counts = counts.reindex(full)
        lags = lag_features(counts, idx)
    else:
        lags = pd.DataFrame({"base": float("nan"), "lag24": float("nan"), "r24": float("nan")}, index=idx)
    df = df.join(lags.reset_index(drop=True))
    return df


def _predict(hours: list[HourFeatures], endpoint: str) -> list[dict]:
    t0 = time.perf_counter()
    if State.model is None:
        raise HTTPException(503, "model not loaded")
    df = _featurize(hours)
    if df["base"].isna().any():
        MISSING_LAGS.inc(int(df["base"].isna().sum()))
        raise HTTPException(422, "no lag history for some hours: send /feedback for the previous 7 days first")
    with State.lock:
        model, version = State.model, State.version
    df["prediction"] = model.predict(model_input(df, CFG.features))
    now = time.time()
    df["request_id"] = [uuid.uuid4().hex for _ in range(len(df))]
    cols = ["request_id", "ts", "model_version", *CFG.features, "base", "prediction", "created_at"]
    rec = df.assign(model_version=version, created_at=now, ts=df["ts"].dt.strftime("%Y-%m-%d %H:%M:%S"))
    with _db() as con:
        con.executemany(f"INSERT INTO predictions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                        rec[cols].itertuples(index=False, name=None))
    for p in df["prediction"]:
        PREDICTIONS.observe(float(p))
    REQUESTS.labels(endpoint).inc(len(df))
    LATENCY.labels(endpoint).observe(time.perf_counter() - t0)
    return [{"request_id": r.request_id, "ts": r.ts.isoformat(), "prediction": round(float(r.prediction), 2),
             "model_version": version} for r in df.itertuples()]


@app.get("/health")
def health():
    return {"status": "ok" if State.model is not None else "loading", "model_version": State.version,
            "actuals_known": len(State.actuals)}


@app.get("/model")
def model_card():
    return {"model_version": State.version, **State.card}


@app.post("/predict")
def predict(hour: HourFeatures):
    return _predict([hour], "predict")[0]


@app.post("/predict/batch")
def predict_batch(hours: list[HourFeatures]):
    return _predict(hours, "predict_batch")


@app.post("/feedback")
def feedback(actuals: list[Actual]):
    now = time.time()
    rows = [(pd.Timestamp(a.ts).tz_localize(None).floor("h"), float(a.cnt)) for a in actuals]
    with _db() as con:
        con.executemany("INSERT OR REPLACE INTO actuals (ts, cnt, received_at) VALUES (?, ?, ?)",
                        [(ts.strftime("%Y-%m-%d %H:%M:%S"), c, now) for ts, c in rows])
    with State.lock:
        State.actuals.update(dict(rows))
    return {"received": len(rows)}


@app.post("/reload")
def reload():
    _load_model(retries=1)
    return {"model_version": State.version}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
