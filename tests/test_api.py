"""API contract tests with a stub model (no registry needed)."""
import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient


class StubModel:
    def predict(self, X):
        assert (X.dtypes == "float64").all()  # the schema contract the real model enforces
        return np.asarray(X["base"]) * 1.0


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_DB", str(tmp_path / "pred.db"))
    import service.app as app_module
    app_module = importlib.reload(app_module)
    app_module._init_db()
    app_module.State.model, app_module.State.version, app_module.State.actuals = StubModel(), "test", {}
    return TestClient(app_module.app), app_module


HOUR = {"holiday": 0, "workingday": 1, "weathersit": 1, "temp": 0.5, "atemp": 0.5, "hum": 0.5, "windspeed": 0.1}


def test_health(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"


def test_predict_requires_lag_history(client):
    c, _ = client
    r = c.post("/predict", json={"ts": "2011-03-01T08:00:00", **HOUR})
    assert r.status_code == 422


def test_feedback_then_predict_and_log(client):
    c, mod = client
    hist = [{"ts": f"2011-02-{d:02d}T08:00:00", "cnt": 100 + d} for d in range(22, 29)]
    assert c.post("/feedback", json=hist).json() == {"received": 7}
    r = c.post("/predict", json={"ts": "2011-03-01T08:00:00", **HOUR})
    assert r.status_code == 200
    expected = np.mean([100 + d for d in range(22, 29)])  # stub returns the weekly baseline
    assert r.json()["prediction"] == pytest.approx(expected, abs=0.01)
    import sqlite3
    with sqlite3.connect(mod.DB_PATH) as con:
        assert con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1


def test_input_validation(client):
    c, _ = client
    assert c.post("/predict", json={"ts": "2011-03-01T08:00:00", **{**HOUR, "temp": 3}}).status_code == 422


def test_metrics_endpoint(client):
    c, _ = client
    assert "bike_requests_total" in c.get("/metrics").text
