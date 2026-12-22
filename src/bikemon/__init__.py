"""bikemon: batch drift monitoring for the UCI Bike Sharing demand model (M3)."""
import os as _os

# Quiet, offline-friendly MLflow defaults (must be set before mlflow is imported).
for _k, _v in {"MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1", "DO_NOT_TRACK": "true"}.items():
    _os.environ.setdefault(_k, _v)

__version__ = "1.0.0"
