"""Configuration loading.

One YAML file (configs/config.yaml) drives the whole project. Paths are resolved
relative to the project root so the code runs the same from a laptop shell, from
pytest, and inside a Docker container (where the root is /app).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(os.environ.get("BIKEMON_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    # --- convenience accessors -------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    def path(self, key: str) -> Path:
        """Absolute path for an entry of the `paths:` section (created on demand)."""
        p = PROJECT_ROOT / self.raw["paths"][key]
        target = p.parent if p.suffix else p
        target.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def raw_data_path(self) -> Path:
        return PROJECT_ROOT / self.raw["data"]["raw_path"]

    @property
    def tracking_uri(self) -> str:
        uri = os.environ.get("MLFLOW_TRACKING_URI") or self.raw["mlflow"]["tracking_uri"]
        prefix = "sqlite:///"
        if uri.startswith(prefix) and not uri[len(prefix):].startswith("/"):
            db = PROJECT_ROOT / uri[len(prefix):]
            db.parent.mkdir(parents=True, exist_ok=True)
            uri = prefix + str(db)
        return uri

    @property
    def local_artifact_root(self) -> Path:
        return PROJECT_ROOT / "mlruns" / "artifacts"

    @property
    def features(self) -> list[str]:
        return list(self.raw["model"]["features"])


@lru_cache(maxsize=4)
def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path or os.environ.get("BIKEMON_CONFIG", DEFAULT_CONFIG))
    with open(path, encoding="utf-8") as fh:
        return Config(yaml.safe_load(fh))
