import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")


@pytest.fixture(scope="session")
def cfg():
    from bikemon.config import load_config
    return load_config()


@pytest.fixture(scope="session")
def hourly(cfg):
    from bikemon.data import load_hourly
    return load_hourly(cfg)


@pytest.fixture(scope="session")
def champion_available(cfg):
    from bikemon import tracking
    try:
        tracking.setup(cfg).get_model_version_by_alias(cfg["model"]["name"], cfg["model"]["alias"])
        return True
    except Exception:
        return False
