"""Data access and validation for the UCI Bike Sharing hourly dataset (UCI #275).

Design choices worth knowing for the defence:

* **Validate before you trust.** The raw file is checked against its SHA-256,
  row count and total rentals. A silently truncated or modified copy fails loudly
  instead of producing plausible-looking but wrong drift reports.
* **Time is the index.** Rows are keyed by an hourly timestamp. 165 hours are
  absent from the original file (hours with no rentals, and outages such as
  Hurricane Sandy on 29–30 Oct 2012). We keep them as missing, never as zero,
  because we cannot tell "nobody rode" from "the system was down".
* **Weeks are ISO weeks** (Monday 00:00 to Sunday 23:00), the unit of the batch job.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import Config, load_config

RAW_COLUMNS = [
    "instant", "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
    "casual", "registered", "cnt",
]


class DataValidationError(RuntimeError):
    """Raised when the raw data does not match the documented dataset."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_raw(df: pd.DataFrame, cfg: Config, path: Path | None = None) -> None:
    """Schema, volume and integrity checks on the raw file."""
    dcfg = cfg["data"]
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise DataValidationError(f"missing columns: {sorted(missing)}")
    if len(df) != dcfg["expected_rows"]:
        raise DataValidationError(f"expected {dcfg['expected_rows']} rows, got {len(df)}")
    if int(df["cnt"].sum()) != dcfg["expected_total_cnt"]:
        raise DataValidationError("total rentals do not match the official dataset")
    if not (df["casual"] + df["registered"] == df["cnt"]).all():
        raise DataValidationError("cnt != casual + registered on some rows")
    for col, lo, hi in [("temp", 0, 1), ("atemp", 0, 1), ("hum", 0, 1), ("windspeed", 0, 1),
                        ("hr", 0, 23), ("weekday", 0, 6), ("weathersit", 1, 4)]:
        if df[col].min() < lo or df[col].max() > hi:
            raise DataValidationError(f"{col} outside documented range [{lo}, {hi}]")
    if path is not None and dcfg.get("sha256") and sha256(path) != dcfg["sha256"]:
        raise DataValidationError("SHA-256 mismatch: not the official hour.csv")


def load_hourly(cfg: Config | None = None, validate: bool = True) -> pd.DataFrame:
    """Load hour.csv, validate it, and return a frame indexed by hourly timestamp.

    The index is the *complete* hourly grid (17,544 hours for 2011–2012); hours
    missing from the source have NaN in every column except the calendar ones
    that can be derived from the timestamp (hr, weekday).
    """
    cfg = cfg or load_config()
    path = cfg.raw_data_path
    df = pd.read_csv(path, parse_dates=["dteday"])
    if validate:
        validate_raw(df, cfg, path)
    df["ts"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    df = df.set_index("ts").sort_index()
    grid = pd.date_range(df.index.min().normalize(), df.index.max().normalize()
                         + pd.Timedelta(hours=23), freq="h", name="ts")
    df = df.reindex(grid)
    df["observed"] = df["cnt"].notna()
    # Calendar fields are knowable for every hour, observed or not.
    df["hr"] = df.index.hour
    df["weekday"] = (df.index.dayofweek + 1) % 7  # dataset convention: 0 = Sunday
    return df


def week_start(ts: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Monday 00:00 of the ISO week containing each timestamp."""
    ts = pd.Series(pd.DatetimeIndex(ts))
    return (ts.dt.normalize() - pd.to_timedelta(ts.dt.dayofweek, unit="D")).values
