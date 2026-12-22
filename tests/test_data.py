import pandas as pd
import pytest

from bikemon.data import DataValidationError, validate_raw


def test_raw_file_is_the_official_dataset(cfg):
    df = pd.read_csv(cfg.raw_data_path)
    validate_raw(df, cfg, cfg.raw_data_path)  # raises on any mismatch


def test_tampered_data_is_rejected(cfg):
    df = pd.read_csv(cfg.raw_data_path)
    with pytest.raises(DataValidationError):
        validate_raw(df.iloc[:-1], cfg)  # one row missing
    bad = df.copy()
    bad.loc[0, "temp"] = 1.5
    with pytest.raises(DataValidationError):
        validate_raw(bad, cfg)


def test_hourly_grid_is_complete_and_missing_hours_stay_missing(hourly):
    assert len(hourly) == 731 * 24
    assert hourly.index.is_monotonic_increasing
    assert int((~hourly["observed"]).sum()) == 731 * 24 - 17379
    assert hourly.loc[~hourly["observed"], "cnt"].isna().all()  # never imputed as 0


def test_weekday_follows_dataset_convention(hourly):
    # 2011-01-01 was a Saturday; the dataset encodes Sunday = 0, Saturday = 6
    assert hourly.loc["2011-01-01 00:00", "weekday"] == 6
    assert hourly.loc["2011-01-02 00:00", "weekday"] == 0
