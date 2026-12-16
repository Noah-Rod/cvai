"""Startup must not crash in `auto` mode: under Docker a crash means a restart loop."""

from pathlib import Path

import pytest

from jass_cv.config import Settings
from jass_cv.detector import DummyDetector, load_detector


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


@pytest.mark.parametrize(
    "path",
    [
        "models/does-not-exist.pt",
        "models",  # a folder, e.g. JASS_MODEL_PATH=models/
        "",  # JASS_MODEL_PATH= left empty, which is "."
    ],
)
def test_auto_falls_back_without_usable_weights(path):
    assert isinstance(load_detector(_settings(model_path=Path(path))), DummyDetector)


def test_auto_falls_back_when_weights_cannot_be_loaded(tmp_path):
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not a model")
    pytest.importorskip("ultralytics")
    assert isinstance(load_detector(_settings(model_path=broken)), DummyDetector)


def test_yolo_backend_still_requires_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_detector(_settings(model_backend="yolo", model_path=tmp_path / "missing.pt"))


@pytest.mark.parametrize("value", ["Auto", " auto", "auto\r", "DUMMY"])
def test_backend_value_is_forgiving(monkeypatch, value):
    monkeypatch.setenv("JASS_MODEL_BACKEND", value)
    assert Settings(_env_file=None).model_backend == value.strip().lower()
