"""Produce the scored timeline (inputs + prediction + actual) for every hour.

Two interchangeable sources:

* ``offline`` — score the whole production period with the @champion model.
  Fast; used by the experiments.
* ``log``     — read what the FastAPI service actually predicted during the
  replay (SQLite prediction log joined with the late-arriving actuals). This is
  the real MLOps loop: the batch job monitors what production *saw*.

A unit test asserts both sources give the same predictions.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, load_config
from .data import load_hourly
from .features import build_frame, model_input


def score_offline(model, reference: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    p = cfg["periods"]
    frame = build_frame(load_hourly(cfg))
    prod = frame.loc[(frame.index >= p["train_end"]) & (frame.index < p["production_end"])]
    prod = prod[prod["observed"] & prod["base"].notna()].copy()
    prod["prediction"] = model.predict(model_input(prod, cfg.features))
    prod["split"] = "production"
    return _with_reference(prod, reference, cfg)


def score_from_log(db_path: Path, reference: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    with sqlite3.connect(db_path) as con:
        preds = pd.read_sql("SELECT * FROM predictions", con, parse_dates=["ts"])
        actuals = pd.read_sql("SELECT ts, cnt FROM actuals", con, parse_dates=["ts"])
    # one prediction per hour: keep the latest request for that hour
    preds = preds.sort_values("created_at").drop_duplicates("ts", keep="last")
    df = preds.merge(actuals, on="ts", how="left").set_index("ts").sort_index()
    df["observed"] = df["cnt"].notna()
    df["split"] = "production"
    return _with_reference(df, reference, cfg)


def _with_reference(prod: pd.DataFrame, reference: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Prepend the training period (with its out-of-fold predictions)."""
    cols = cfg.features + ["base", "cnt", "prediction"]
    ref = reference[cols].copy()
    ref["split"] = reference["split"]
    out = pd.concat([ref, prod[cols + ["split"]]]).sort_index()
    out.index.name = "ts"
    return out[~out.index.duplicated(keep="last")]


def production_weeks(cfg: Config | None = None, until: pd.Timestamp | None = None) -> list[pd.Timestamp]:
    """Mondays of every *full* production week (optionally only those ended before `until`)."""
    cfg = cfg or load_config()
    p = cfg["periods"]
    end = pd.Timestamp(p["production_end"])
    weeks = list(pd.date_range(p["first_production_week"], end - pd.Timedelta(days=7), freq="W-MON"))
    if until is not None:
        weeks = [w for w in weeks if w + pd.Timedelta(hours=167) <= until]
    return weeks


def week_slice(scored: pd.DataFrame, week: pd.Timestamp) -> pd.DataFrame:
    cur = scored.loc[(scored.index >= week) & (scored.index < week + pd.Timedelta(days=7))]
    return cur[cur["cnt"].notna() & np.isfinite(cur["prediction"])]
