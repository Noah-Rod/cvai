"""Streamlit frontend. Talks to the API only (no model in this container).

Three ways to get a hand in: upload a photo, take a snapshot, or the live camera. In the
live camera the browser streams camera frames to the API and draws the boxes over the
video (live_camera.py); the hand is voted over the last few frames.

Run locally:  streamlit run src/jass_cv/frontend/app.py
"""

from __future__ import annotations

import io
import json
import os

import requests
import streamlit as st
from PIL import Image, ImageOps

from jass_cv.cards import card_by_label
from jass_cv.drawing import draw_detections
from jass_cv.frontend.live import HISTORY_FRAMES, LiveState
from jass_cv.frontend.live_camera import live_camera
from jass_cv.hand import diff_hands
from jass_cv.schemas import PredictionResponse

API_URL = os.getenv("JASS_API_URL", "http://localhost:8000").rstrip("/")
SUIT_BADGE = {"eicheln": "green", "schilten": "blue", "rosen": "red", "schellen": "orange"}
TABS = ("📁 Upload image", "📷 Camera snapshot", "🎥 Live camera")

st.set_page_config(page_title="Jass Card Detector", page_icon="🃏", layout="wide")
st.title("🃏 Jass Card Detector")


@st.cache_data(ttl=10, show_spinner=False)
def api_health(url: str) -> dict | None:
    try:
        return requests.get(f"{url}/health", timeout=3).json()
    except requests.RequestException:
        return None


def call_predict(image_bytes: bytes, filename: str, conf: float, iou: float, max_cards: int):
    params = {"conf": conf, "iou": iou, "dedupe": True}
    if max_cards:
        params["max_cards"] = max_cards
    r = requests.post(
        f"{API_URL}/predict", files={"file": (filename, image_bytes)}, params=params, timeout=60
    )
    r.raise_for_status()
    return PredictionResponse.model_validate(r.json())


def names(labels: list[str]) -> str:
    return ", ".join(card_by_label(label).display_name for label in labels) or "–"


def badges(labels: list[str]) -> str:
    """Cards as badges in their suit colour (markdown)."""
    cards = [card_by_label(label) for label in labels]
    return " ".join(f":{SUIT_BADGE[c.suit]}-badge[{c.display_name}]" for c in cards) or "–"


def remember(hand: list[str]) -> None:
    st.session_state["previous_hand"] = list(hand)


def forget() -> None:
    st.session_state.pop("previous_hand", None)


def hand_tracking(hand: list[str], since: str) -> None:
    """Game tracking: remember the hand, play a card, then see which card is gone."""
    previous = st.session_state.get("previous_hand")
    if previous is not None:
        diff = diff_hands(previous, hand)
        st.markdown(f"**Played since {since}:** {badges(diff.played)}")
        if diff.appeared:
            st.warning(f"New since {since} (recognition error?): {names(diff.appeared)}")
    b1, b2 = st.columns(2)
    b1.button(
        "Remember this hand",
        on_click=remember,
        args=(hand,),
        help="Play a card next, then see here which one it was",
    )
    if previous is not None:
        b2.button("Forget", on_click=forget)


def show_photo(source, conf: float, iou: float, max_cards: int) -> None:
    raw = source.getvalue()
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    try:
        with st.spinner("Detecting…"):
            result = call_predict(raw, source.name or "image.jpg", conf, iou, max_cards)
    except requests.RequestException as e:
        st.error(f"Prediction failed: {e}")
        return

    left, right = st.columns([3, 2])
    with left:
        st.image(draw_detections(image, result.detections), width="stretch")
    with right:
        c1, c2 = st.columns(2)
        c1.metric("Cards found", len(result.cards))
        c2.metric("Inference", f"{result.inference_ms:.0f} ms")
        st.markdown(f"**Hand:** {badges(result.cards)}")
        hand_tracking(result.cards, "last photo")

        if result.detections:
            st.dataframe(
                [{"card": d.display_name, "confidence": d.confidence} for d in result.detections],
                hide_index=True,
                width="stretch",
            )
        st.download_button(
            "Download JSON",
            json.dumps(result.model_dump(), indent=2),
            file_name="detections.json",
            mime="application/json",
        )


@st.fragment  # a new camera frame reruns only this part of the page
def live_view() -> None:
    # Streamlit can merge a click outside the fragment (tab, slider) into the rerun of a
    # camera frame, so that only this fragment reruns. So read the settings from Session
    # State rather than from arguments, and rerun the whole app if the tab has changed.
    if st.session_state.get("source") != TABS[2]:
        st.rerun()
    state = st.session_state
    max_cards, window = int(state["max_cards"]), int(state["window"])
    live: LiveState = state.setdefault("live", LiveState())

    def on_frame() -> None:
        frame = state["live_camera"].get("frame")
        if frame:
            conf, iou, n = state["conf"], state["iou"], int(state["max_cards"])
            live.process(frame, lambda jpeg: call_predict(jpeg, "frame.jpg", conf, iou, n))

    left, right = st.columns([3, 2])
    with left:
        live_camera(key="live_camera", data=live.component_data(), on_frame=on_frame)
    with right:
        result = live.result if live.error is None else None
        hand = live.hand(window, max_cards or None)
        c1, c2, c3 = st.columns(3)
        c1.metric("Cards in hand", len(hand))
        c2.metric("In this frame", len(result.detections) if result else "–")
        c3.metric("Inference", f"{result.inference_ms:.0f} ms" if result else "–")
        if live.error:
            st.error(f"Prediction failed: {live.error}")
        st.markdown(f"**Hand:** {badges(hand)}")
        hand_tracking(hand, "remembered hand")
        rule = (
            f"the {max_cards} cards seen most often"
            if max_cards
            else "the cards seen in at least half"
        )
        st.caption(
            f"Hand = {rule} of the last {window} frames, so it changes a moment after the "
            "cards do. Hold the fan still for a second."
        )


with st.sidebar:
    st.header("Settings")
    st.caption(f"API: `{API_URL}`")
    health = api_health(API_URL)
    if health is None:
        st.error("API not reachable")
    else:
        st.success(f"Model: `{health['model']}`")
        if health["model"] == "dummy":
            st.warning("Dummy model active — results are fake. Put weights in `models/best.pt`.")
    conf = st.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.05, key="conf")
    iou = st.slider("NMS IoU threshold", 0.0, 1.0, 0.45, 0.05, key="iou")
    max_cards = st.number_input(
        "Cards in hand (0 = unknown)",
        min_value=0,
        max_value=12,
        value=0,
        help="If you know how many cards you hold, only the N most confident cards are kept.",
        key="max_cards",
    )

# Tabs track which one is open, so only the open tab runs (and only it uses the camera).
upload_tab, snapshot_tab, live_tab = st.tabs(TABS, key="source", on_change="rerun")
with upload_tab:
    uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if upload_tab.open:
        if uploaded is None:
            st.info("Upload an image to detect cards.")
        else:
            show_photo(uploaded, conf, iou, int(max_cards))
with snapshot_tab:
    if snapshot_tab.open:
        snapshot = st.camera_input("Take a picture")
        if snapshot is None:
            st.info("Take a snapshot to detect cards.")
        else:
            show_photo(snapshot, conf, iou, int(max_cards))
with live_tab:
    if live_tab.open:
        with st.sidebar:
            st.subheader("Live camera")
            st.slider(
                "Smoothing (frames)",
                1,
                HISTORY_FRAMES,
                5,
                help="A card is in the hand if it was seen in at least half of the last N "
                "frames. More frames: steadier, but slower to notice a played card.",
                key="window",
            )
        live_view()
