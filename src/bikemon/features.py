"""Feature engineering shared by training, batch scoring and the online service.

The model is a **day-ahead** forecaster: to predict hour *t* it may only use
rentals observed up to *t − 24h* (the bikes must be moved the day before).

Why a ratio target?  Ridership grew by ~65% from 2011 to 2012 and peaks in
summer at 3–4× the January level. Tree ensembles cannot extrapolate above the
largest target seen in training (327 rentals/hour in Jan–Feb 2011), so a model
trained on raw counts degrades every single week after March and never recovers.
That would make *every* drift alert look justified, which is not the lesson.

Instead the model predicts the log-ratio between the count and a weekly
baseline (mean count at the same hour over the previous 7 days)::

    base_t = mean(cnt_{t-24}, cnt_{t-48}, ..., cnt_{t-168})
    y_t    = log1p(cnt_t) - log1p(base_t)
    ŷcnt_t = expm1(log1p(base_t) + ŷ_t)

The trees learn *relative* effects (rain cuts demand by x%, 8 am on a working day
is y× the weekly mean...), which transfer across demand levels. This is the
single most important modelling decision of the project; the report shows the
naive alternative as an ablation.

The same functions are used offline and inside the FastAPI service, so there is
no training/serving skew by construction (and a unit test checks it).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_DAYS = tuple(range(1, 8))
MIN_LAG_HOURS = 24


def lag_features(counts: pd.Series, at: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Compute baseline and momentum features from an hourly count series.

    Parameters
    ----------
    counts : hourly series indexed by timestamp (NaN = unknown hour).
    at : timestamps to compute features for (default: the index of `counts`).

    Only values at least 24 h in the past are read, so the features at *t*
    never depend on cnt_t (no leakage). Missing lags are skipped in the mean.
    """
    counts = counts.asfreq("h")
    at = counts.index if at is None else pd.DatetimeIndex(at)
    lagged = np.column_stack([
        counts.reindex(at - pd.Timedelta(hours=24 * k)).to_numpy(dtype=float) for k in LAG_DAYS
    ])
    with np.errstate(all="ignore"):
        valid = (~np.isnan(lagged)).sum(axis=1)
        base = np.where(valid > 0, np.nansum(lagged, axis=1) / np.maximum(valid, 1), np.nan)
    lag24 = lagged[:, 0]
    r24 = np.log1p(lag24) - np.log1p(base)
    return pd.DataFrame({"base": base, "lag24": lag24, "r24": r24}, index=at)


def build_frame(hourly: pd.DataFrame) -> pd.DataFrame:
    """Add lag features and the training target to the hourly frame."""
    out = hourly.copy()
    out = out.join(lag_features(out["cnt"]))
    out["y"] = np.log1p(out["cnt"]) - np.log1p(out["base"])
    return out


def model_input(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """The exact frame the registered model expects: features + base, all float64.

    One helper used by training (signature), batch scoring and the API, so the
    MLflow schema check can never see an int column in one place and a float in
    another (a bug the live replay test caught).
    """
    return frame[list(features) + ["base"]].astype("float64")


def to_count(base: np.ndarray | pd.Series, y_hat: np.ndarray) -> np.ndarray:
    """Invert the log-ratio target into a non-negative rental count."""
    return np.clip(np.expm1(np.log1p(np.asarray(base, dtype=float)) + y_hat), 0, None)
