import numpy as np
import pandas as pd

from bikemon.features import build_frame, lag_features, model_input, to_count


def test_no_leakage_features_ignore_the_last_23_hours(hourly):
    """Changing the count at t must not change any feature at t .. t+23 (day-ahead)."""
    counts = hourly["cnt"].copy()
    t = pd.Timestamp("2011-06-15 12:00")
    window = pd.date_range(t, t + pd.Timedelta(hours=23), freq="h")
    before = lag_features(counts, window)
    counts.loc[t] = counts.loc[t] * 10 + 1000
    after = lag_features(counts, window)
    pd.testing.assert_frame_equal(before, after)
    # ...but it does change the feature 24 h later
    later = pd.DatetimeIndex([t + pd.Timedelta(hours=24)])
    assert not lag_features(hourly["cnt"], later).equals(lag_features(counts, later))


def test_baseline_is_the_mean_of_the_same_hour_over_seven_days(hourly):
    t = pd.Timestamp("2012-05-10 08:00")
    manual = np.nanmean([hourly["cnt"].get(t - pd.Timedelta(days=k), np.nan) for k in range(1, 8)])
    assert np.isclose(lag_features(hourly["cnt"], pd.DatetimeIndex([t]))["base"].iloc[0], manual)


def test_target_round_trip(hourly):
    f = build_frame(hourly).dropna(subset=["y", "base"])
    np.testing.assert_allclose(to_count(f["base"], f["y"].to_numpy()), f["cnt"], rtol=1e-9)


def test_model_input_is_float64(hourly, cfg):
    f = build_frame(hourly).dropna(subset=["base"]).head(3)
    mi = model_input(f, cfg.features)
    assert list(mi.columns) == cfg.features + ["base"]
    assert (mi.dtypes == "float64").all()
