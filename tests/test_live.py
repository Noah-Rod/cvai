import base64

import pytest

from jass_cv.detector import make_detection
from jass_cv.frontend.live import HISTORY_FRAMES, LiveState, overlay_box
from jass_cv.schemas import PredictionResponse


def _result(*class_ids: int) -> PredictionResponse:
    dets = [make_detection(i, 0.9, (10, 20, 110, 220)) for i in class_ids]
    return PredictionResponse(
        model="test",
        image_width=640,
        image_height=360,
        inference_ms=12.0,
        detections=dets,
        cards=sorted(d.label for d in dets),
    )


def _frame(session: str, frame_id: int, jpeg: bytes = b"jpeg") -> dict:
    return {"session": session, "id": frame_id, "jpeg": base64.b64encode(jpeg).decode()}


def test_process_sends_the_decoded_frame_and_acknowledges_it():
    live, seen = LiveState(), []

    def predict(jpeg: bytes) -> PredictionResponse:
        seen.append(jpeg)
        return _result(0, 1)

    live.process(_frame("s1", 7, b"\xff\xd8frame"), predict)
    assert seen == [b"\xff\xd8frame"]
    ack = live.component_data()["ack"]
    assert (ack["session"], ack["id"], ack["width"], ack["height"]) == ("s1", 7, 640, 360)
    assert len(ack["boxes"]) == 2 and ack["error"] is None


def test_hand_is_voted_over_the_window():
    live = LiveState()
    for i, ids in enumerate([(0, 1), (0, 1, 2), (0,), (0, 1)]):  # 2 flickers in once
        live.process(_frame("s", i + 1), lambda _, ids=ids: _result(*ids))
    assert live.hand(window=4) == ["eicheln_6", "eicheln_7"]
    assert live.hand(window=1) == ["eicheln_6", "eicheln_7"]
    assert live.hand(window=2) == ["eicheln_6", "eicheln_7"]  # half of 2 frames is enough
    assert live.hand(window=4, max_cards=1) == ["eicheln_6"]


def test_a_new_camera_session_starts_a_new_history():
    live = LiveState()
    live.process(_frame("old", 1), lambda _: _result(5))
    live.process(_frame("new", 1), lambda _: _result(0))
    assert live.hand(window=HISTORY_FRAMES) == ["eicheln_6"]


def test_history_is_bounded():
    live = LiveState()
    for i in range(HISTORY_FRAMES + 10):
        live.process(_frame("s", i + 1), lambda _: _result(0))
    assert len(live.history) == HISTORY_FRAMES


def test_a_failed_frame_is_acknowledged_with_an_error_and_keeps_the_hand():
    live = LiveState()
    live.process(_frame("s", 1), lambda _: _result(0))

    def broken(_: bytes) -> PredictionResponse:
        raise ConnectionError("API down")

    live.process(_frame("s", 2), broken)
    assert live.error == "API down"
    ack = live.component_data()["ack"]
    assert ack["id"] == 2 and ack["error"] and ack["boxes"] == []  # browser backs off, no boxes
    assert live.hand(window=5) == ["eicheln_6"]  # a hiccup doesn't forget the hand

    live.process(_frame("s", 3), lambda _: _result(0))
    assert live.error is None and live.component_data()["ack"]["error"] is None


@pytest.mark.parametrize("polygon", [None, [[1, 2], [3, 4], [5, 6], [7, 8]]])
def test_overlay_box_uses_the_rotated_box_when_there_is_one(polygon):
    box = overlay_box(make_detection(18, 0.876, (10, 20, 30, 40), polygon=polygon))
    assert box["text"] == "Rosen 6 0.88"
    assert box["color"] == "#dc143c"  # rosen: crimson, as in the photo view
    expected = polygon or [[10, 20], [30, 20], [30, 40], [10, 40]]
    assert box["points"] == expected
