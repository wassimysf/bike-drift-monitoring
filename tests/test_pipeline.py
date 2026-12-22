"""End-to-end checks against the registered @champion (skipped before `make train`)."""
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow


def test_champion_reference_and_card(cfg, champion_available):
    if not champion_available:
        pytest.skip("run `make train` first")
    from bikemon import tracking
    _model, _mv, ref, card = tracking.load_champion(cfg)
    assert ref.index.min() >= pd.Timestamp(cfg["periods"]["train_start"])
    assert ref.index.max() < pd.Timestamp(cfg["periods"]["train_end"])
    assert ref["prediction"].notna().all()
    assert 0.1 < card["val_wape"] < 0.5
    assert card["val_mae"] < card["val_mae_naive_baseline"]  # beats the naive baseline


def test_online_features_equal_offline_features(cfg, hourly, champion_available):
    """Training/serving skew test: the API's feature path gives the same prediction."""
    if not champion_available:
        pytest.skip("run `make train` first")
    import importlib
    import os
    import tempfile

    from bikemon import tracking
    from bikemon.features import build_frame, model_input

    model, _mv, _ref, _card = tracking.load_champion(cfg)
    frame = build_frame(hourly)
    day = frame.loc["2012-07-02"].dropna(subset=["cnt", "base"])
    offline = model.predict(model_input(day, cfg.features))

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["PREDICTION_DB"] = f"{tmp}/p.db"
        import service.app as app_module
        app_module = importlib.reload(app_module)
        app_module._init_db()
        app_module.State.model = model
        hist = hourly.loc["2012-06-24":"2012-07-01"].dropna(subset=["cnt"])
        app_module.State.actuals = {ts: float(c) for ts, c in hist["cnt"].items()}
        from bikemon.config import load_config  # noqa: F401
        hours = [app_module.HourFeatures(ts=ts.to_pydatetime(), **{k: (int(r[k]) if k in ("holiday", "workingday", "weathersit") else float(r[k]))
                 for k in ["holiday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]})
                 for ts, r in day.iterrows()]
        online = [r["prediction"] for r in app_module._predict(hours, "test")]
    np.testing.assert_allclose(online, np.round(offline, 2), atol=0.006)
