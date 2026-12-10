"""Streamlit interface for one-card classification."""

from __future__ import annotations

import io
import json
import os

import requests
import streamlit as st
from PIL import Image, ImageOps

from jass_cv.schemas import PredictionResponse

API_URL = os.getenv("JASS_API_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="Jass Card Classifier", page_icon="🃏", layout="wide")
st.title("Jass Card Classifier")


@st.cache_data(ttl=10, show_spinner=False)
def api_health(url: str) -> dict | None:
    try:
        return requests.get(f"{url}/health", timeout=3).json()
    except requests.RequestException:
        return None


def call_predict(image_bytes: bytes, filename: str) -> PredictionResponse:
    response = requests.post(
        f"{API_URL}/predict", files={"file": (filename, image_bytes)}, timeout=60
    )
    response.raise_for_status()
    return PredictionResponse.model_validate(response.json())


with st.sidebar:
    st.header("Model")
    st.caption(f"API: `{API_URL}`")
    health = api_health(API_URL)
    if health is None:
        st.error("API not reachable")
    else:
        st.success(f"Model: `{health['model']}`")
        if health["model"] == "dummy":
            st.warning("Dummy model active — predictions are fake. Set `JASS_MODEL_BACKEND=template` to use the card references.")

upload_tab, camera_tab = st.tabs(["Upload image", "Camera snapshot"])
with upload_tab:
    uploaded = st.file_uploader("Upload one card photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
with camera_tab:
    snapshot = st.camera_input("Take a photo of one card")

source = uploaded or snapshot
if source is None:
    st.info("Upload or take a photo containing one Jass card.")
    st.stop()

raw = source.getvalue()
image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
try:
    with st.spinner("Classifying card…"):
        result = call_predict(raw, source.name or "image.jpg")
except requests.RequestException as exc:
    detail = None
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            detail = exc.response.json().get("detail")
        except ValueError:
            pass
    st.error(f"Prediction failed: {detail or exc}")
    st.stop()

left, right = st.columns([3, 2])
with left:
    st.image(image, width="stretch")
with right:
    st.metric("Predicted card", result.prediction.display_name)
    if result.prediction.similarity is not None:
        score = result.prediction.similarity
        score_label = "Similarity"
    else:
        score = result.prediction.confidence
        score_label = "Confidence"
    assert score is not None
    st.progress(
        score,
        text=f"{score_label} {score:.1%}",
    )
    st.caption(f"Label: `{result.prediction.card}`")
    st.caption(f"{result.inference_ms:.0f} ms · {result.model}")
    st.download_button(
        "Download JSON", json.dumps(result.model_dump(), indent=2),
        file_name="card-prediction.json", mime="application/json",
    )
