"""Performance metrics and the definition of a *really degraded* week.

MAE alone is misleading here. Summer demand is 3–4× winter demand, so an equally
good model has a 3–4× larger MAE in July than in February. If "degraded" meant
"MAE above the validation MAE", every summer week would be degraded by
construction, and every summer drift alert would look justified.

We therefore define degradation on the **WAPE** (weighted absolute percentage
error = MAE / mean actual demand), which is scale-free, against a service-level
objective (SLO) tied to the validated model version:

    degraded(week)  <=>  WAPE(week) > (1 + tolerance) * WAPE(validation)

with tolerance = 25% (sensitivity analysis at 15% and 40% in the report).
A second, model-free check is reported alongside: the *skill* against the
naive baseline (1 - MAE_model / MAE_naive); skill < 0 means the model is worse
than simply repeating last week's average.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y: np.ndarray, y_hat: np.ndarray) -> float:
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    m = ~(np.isnan(y) | np.isnan(y_hat))
    return float(np.mean(np.abs(y[m] - y_hat[m]))) if m.any() else float("nan")


def wape(y: np.ndarray, y_hat: np.ndarray) -> float:
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    m = ~(np.isnan(y) | np.isnan(y_hat))
    denom = np.sum(np.abs(y[m]))
    return float(np.sum(np.abs(y[m] - y_hat[m])) / denom) if denom > 0 else float("nan")


def performance(frame: pd.DataFrame, pred_col: str = "prediction") -> dict[str, float]:
    """MAE, WAPE, naive-baseline MAE and skill on a scored frame."""
    obs = frame[frame["cnt"].notna()]
    out = {
        "n_hours": int(len(obs)),
        "mean_demand": float(obs["cnt"].mean()) if len(obs) else float("nan"),
        "mae": mae(obs["cnt"], obs[pred_col]),
        "wape": wape(obs["cnt"], obs[pred_col]),
        "mae_naive": mae(obs["cnt"], obs["base"]),
    }
    out["skill"] = 1 - out["mae"] / out["mae_naive"] if out["mae_naive"] else float("nan")
    return out


def degraded(week_wape: pd.Series | float, val_wape: float, tolerance: float) -> pd.Series | bool:
    return week_wape > (1 + tolerance) * val_wape
