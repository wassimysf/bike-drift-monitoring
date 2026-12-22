"""Thin MLflow helpers: experiment setup, champion loading, reference retrieval."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

from .config import Config, load_config  # noqa: E402


def setup(cfg: Config | None = None) -> MlflowClient:
    cfg = cfg or load_config()
    mlflow.set_tracking_uri(cfg.tracking_uri)
    return MlflowClient()


def ensure_experiment(name: str, cfg: Config | None = None) -> str:
    cfg = cfg or load_config()
    setup(cfg)
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        kwargs = {}
        if cfg.tracking_uri.startswith("sqlite"):
            root = cfg.local_artifact_root
            root.mkdir(parents=True, exist_ok=True)
            kwargs["artifact_location"] = (root / name).as_uri()
        return mlflow.create_experiment(name, **kwargs)
    return exp.experiment_id


def champion_uri(cfg: Config | None = None) -> str:
    cfg = cfg or load_config()
    return f"models:/{cfg['model']['name']}@{cfg['model']['alias']}"


def load_champion(cfg: Config | None = None):
    """Return (pyfunc model, model version, reference frame, metadata dict)."""
    cfg = cfg or load_config()
    client = setup(cfg)
    mv = client.get_model_version_by_alias(cfg["model"]["name"], cfg["model"]["alias"])
    model = mlflow.pyfunc.load_model(champion_uri(cfg))
    local = Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="monitoring"))
    reference = pd.read_parquet(local / "reference.parquet")
    meta = json.loads((local / "model_card.json").read_text())
    return model, mv, reference, meta
