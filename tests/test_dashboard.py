"""Smoke test: the dashboard renders every tab without exceptions."""
import pytest

pytestmark = pytest.mark.slow


def test_dashboard_renders(cfg):
    if not (cfg.path("reports") / "weekly_summary.parquet").exists():
        pytest.skip("run `make batch` first")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.metric) >= 5
