"""Shared loaders for the experiments (one place, so every figure uses the same data)."""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from .. import tracking
from ..config import load_config
from ..scoring import score_offline


@lru_cache(maxsize=1)
def champion():
    return tracking.load_champion(load_config())


@lru_cache(maxsize=1)
def scored() -> pd.DataFrame:
    model, _mv, reference, _card = champion()
    return score_offline(model, reference, load_config())


def card() -> dict:
    return champion()[3]


def reference() -> pd.DataFrame:
    return champion()[2]


def summary() -> pd.DataFrame:
    cfg = load_config()
    s = pd.read_parquet(cfg.path("reports") / "weekly_summary.parquet")
    s["week"] = pd.to_datetime(s["week"])
    return s


def weekly_performance() -> pd.DataFrame:
    """One row per week: performance columns only."""
    s = summary()
    cols = ["week", "week_index", "n_hours", "mean_demand", "mae", "wape", "mae_naive", "skill", "degraded"]
    return s[cols].drop_duplicates("week").set_index("week").sort_index()


def save_json(obj: dict, name: str) -> None:
    out = load_config().path("reports") / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(obj, indent=2, default=str))
