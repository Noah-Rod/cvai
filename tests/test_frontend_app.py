"""Smoke test of the Streamlit app: every tab renders without an exception (no API running)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")  # the frontend extra
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "src" / "jass_cv" / "frontend" / "app.py"


@pytest.mark.parametrize("tab", ["📁 Upload image", "📷 Camera snapshot", "🎥 Live camera"])
def test_every_tab_renders(monkeypatch, tab):
    monkeypatch.setenv("JASS_API_URL", "http://127.0.0.1:9")  # nothing listens there
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["source"] = tab
    at.run()
    assert not at.exception
    assert [e.value for e in at.error] == ["API not reachable"]
    assert ("Smoothing (frames)" in [s.label for s in at.slider]) == (tab == "🎥 Live camera")
