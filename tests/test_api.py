import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from jass_cv.config import get_settings
from jass_cv.template_matcher import CardNotFoundError


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("JASS_MODEL_BACKEND", "dummy")
    get_settings.cache_clear()
    from jass_cv.api.main import app

    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def _jpeg(w=320, h=240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "green").save(buf, format="JPEG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model"] == "dummy"


def test_classes(client):
    assert len(client.get("/classes").json()) == 36


def test_predict(client):
    r = client.post("/predict", files={"file": ("x.jpg", _jpeg())})
    assert r.status_code == 200
    body = r.json()
    assert (body["image_width"], body["image_height"]) == (320, 240)
    assert body["prediction"]["card"] == "rosen_ass"
    assert body["prediction"]["display_name"] == "Rosen Ass"
    assert body["prediction"]["confidence"] == 0.99
    assert "top_predictions" not in body
    assert "confidence_threshold" not in body
    assert "uncertainty" not in body["prediction"]


def test_predict_annotated(client):
    r = client.post("/predict/annotated", files={"file": ("x.jpg", _jpeg())})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    Image.open(io.BytesIO(r.content)).verify()


def test_predict_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("x.txt", b"not an image")})
    assert r.status_code == 400


def test_predict_returns_clear_error_when_card_is_ambiguous(client):
    class AmbiguousDetector:
        name = "template-matcher"
        score_type = "similarity"

        def predict(self, image):
            raise CardNotFoundError("More than one card boundary was found.")

    client.app.state.detector = AmbiguousDetector()
    response = client.post("/predict", files={"file": ("x.jpg", _jpeg())})

    assert response.status_code == 422
    assert "More than one card boundary" in response.json()["detail"]


def test_hand_diff(client):
    r = client.post(
        "/hand/diff", json={"before": ["rosen_ass", "eicheln_6"], "after": ["eicheln_6"]}
    )
    assert r.json() == {"played": ["rosen_ass"], "appeared": []}
    assert client.post("/hand/diff", json={"before": ["joker"], "after": []}).status_code == 422
