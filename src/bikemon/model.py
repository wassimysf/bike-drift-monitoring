"""Estimator factory and the MLflow pyfunc wrapper.

The registered model takes the model features *plus* the `base` column and returns
a rental count, so any consumer (API, batch job, notebook) gets counts directly
from `mlflow.pyfunc.load_model("models:/bike-demand-regressor@champion")`.
"""
from __future__ import annotations

from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import to_count


def make_estimator(features: list[str], categorical: list[str], seed: int,
                   max_iter: int = 300, **params: Any) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=max_iter,
        categorical_features=[features.index(c) for c in categorical],
        random_state=seed,
        **params,
    )


class BikeDemandModel(mlflow.pyfunc.PythonModel):
    """pyfunc wrapper: features + base -> predicted hourly rentals."""

    def __init__(self, features: list[str] | None = None):
        self.features = features
        self.estimator = None

    def load_context(self, context):  # called by mlflow when loading
        import joblib

        bundle = joblib.load(context.artifacts["estimator"])
        self.estimator = bundle["estimator"]
        self.features = bundle["features"]

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        X = model_input[self.features].astype(float)
        y_hat = self.estimator.predict(X)
        return to_count(model_input["base"].to_numpy(dtype=float), y_hat)
