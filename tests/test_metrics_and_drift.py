import numpy as np
import pandas as pd
import pytest

from bikemon.drift import build_reference, evidently_drift, psi, wasserstein_normed
from bikemon.metrics import degraded, mae, wape
from bikemon.scoring import production_weeks

NUM, CAT = ["x", "y"], ["c"]


def _frame(rng, n, shift=0.0, p=(0.5, 0.5)):
    return pd.DataFrame({"x": rng.normal(shift, 1, n), "y": rng.normal(0, 1, n),
                         "c": rng.choice([0, 1], n, p=list(p))})


def test_mae_wape_and_slo():
    y, yh = np.array([10, 20, np.nan, 30]), np.array([12, 18, 5, 33])
    assert mae(y, yh) == pytest.approx(7 / 3)
    assert wape(y, yh) == pytest.approx(7 / 60)
    assert degraded(0.40, 0.30, 0.25) and not degraded(0.37, 0.30, 0.25)


def test_wasserstein_matches_evidently():
    rng = np.random.default_rng(0)
    ref, cur = _frame(rng, 1500), _frame(rng, 300, shift=0.3)
    res = evidently_drift(cur, ref, NUM, CAT, method="wasserstein")
    assert res.columns["x"]["score"] == pytest.approx(wasserstein_normed(ref["x"], cur["x"]), rel=1e-6)


def test_drift_verdicts_follow_test_semantics():
    rng = np.random.default_rng(1)
    ref = _frame(rng, 2000)
    same = evidently_drift(_frame(rng, 2000), ref, NUM, CAT, method="ks")
    shifted = evidently_drift(_frame(rng, 2000, shift=1.0), ref, NUM, CAT, method="ks")
    assert not same.columns["x"]["drifted"] and shifted.columns["x"]["drifted"]
    assert shifted.columns["x"]["method"] == "ks" and shifted.columns["c"]["method"] == "chisquare"
    # distance semantics: drift when the distance is >= threshold
    wd = evidently_drift(_frame(rng, 2000, shift=1.0), ref, NUM, CAT, method="wasserstein")
    assert wd.columns["x"]["score"] >= 0.1 and wd.columns["x"]["drifted"]


def test_evidently_default_switches_test_with_reference_size():
    """The trap documented in the report: <=1000 reference rows -> KS, otherwise Wasserstein."""
    rng = np.random.default_rng(2)
    small = evidently_drift(_frame(rng, 168), _frame(rng, 672), NUM, CAT, method="default")
    large = evidently_drift(_frame(rng, 168), _frame(rng, 1300), NUM, CAT, method="default")
    assert small.columns["x"]["method"] == "ks"
    assert large.columns["x"]["method"] == "wasserstein"


def test_psi_is_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) == pytest.approx(0, abs=1e-9)
    assert psi(a, a + 1) > 0.25


def test_references(cfg):
    weeks = production_weeks(cfg)
    assert len(weeks) == 95 and weeks[0] == pd.Timestamp("2011-03-07") and weeks[-1] == pd.Timestamp("2012-12-24")
    idx = pd.date_range("2011-01-08", "2012-12-31", freq="h")
    scored = pd.DataFrame({"prediction": 1.0}, index=idx)
    fixed = scored.iloc[:10]
    assert build_reference("fixed", weeks[0], fixed, scored) is fixed
    roll = build_reference("rolling", weeks[10], fixed, scored)
    assert roll.index.min() == weeks[10] - pd.Timedelta(weeks=4) and roll.index.max() < weeks[10]
    assert build_reference("previous_year", weeks[0], fixed, scored) is None  # no 2010 data
    py = build_reference("previous_year", pd.Timestamp("2012-07-02"), fixed, scored)
    assert py.index.min() == pd.Timestamp("2011-07-04")  # 364 days earlier: same weekday
