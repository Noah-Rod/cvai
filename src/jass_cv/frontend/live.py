"""Live camera mode: what the app remembers between frames. No Streamlit here, so it is testable.

The browser sends one camera frame at a time (see live_camera.js). `LiveState.process` runs
it through the detector, keeps the recent results for `stable_hand`, and `component_data`
tells the browser which boxes to draw and that the next frame may come.
"""

from __future__ import annotations

import base64
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from jass_cv.drawing import SUIT_COLORS
from jass_cv.hand import stable_hand
from jass_cv.schemas import Detection, PredictionResponse

Predict = Callable[[bytes], PredictionResponse]  # JPEG bytes -> API answer

HISTORY_FRAMES = 15  # longest smoothing window
MAX_SIDE = 1280  # frames are scaled down to this before upload (the model sees 640 anyway)
JPEG_QUALITY = 0.85


@dataclass
class LiveState:
    session: str = ""  # changes whenever the camera (re)starts
    frame_id: int = 0
    result: PredictionResponse | None = None
    error: str | None = None
    history: deque[list[Detection]] = field(default_factory=lambda: deque(maxlen=HISTORY_FRAMES))

    def process(
        self, frame: dict[str, Any], predict: Callable[[bytes], PredictionResponse]
    ) -> None:
        """Detect the cards in one camera frame: `{"session", "id", "jpeg": base64}`."""
        session = str(frame.get("session", ""))
        if session != self.session:  # new camera stream: don't vote with the old one's frames
            self.session, self.result = session, None
            self.history.clear()
        self.frame_id = int(frame.get("id", 0))
        try:
            result = predict(base64.b64decode(frame["jpeg"]))
        except Exception as e:  # shown in the app; the camera keeps running
            self.error = str(e) or type(e).__name__
            return
        self.error = None
        self.result = result
        self.history.append(result.detections)

    def hand(self, window: int, max_cards: int | None = None) -> list[str]:
        """The hand voted over the last `window` frames."""
        frames = list(self.history)[-window:] if window > 0 else []
        return stable_hand(frames, max_cards=max_cards)

    def component_data(self) -> dict[str, Any]:
        """Data for the browser: the answer to the last frame and the upload settings."""
        result = None if self.error else self.result
        return {
            "ack": {
                "session": self.session,
                "id": self.frame_id,
                "width": result.image_width if result else 0,
                "height": result.image_height if result else 0,
                "boxes": [overlay_box(d) for d in result.detections] if result else [],
                # short: the full message is shown next to the video
                "error": "Detection failed, see the error message." if self.error else None,
            },
            "max_side": MAX_SIDE,
            "quality": JPEG_QUALITY,
        }


def overlay_box(d: Detection) -> dict[str, Any]:
    """A detection as the browser draws it: outline (rotated box if any), label, suit colour."""
    b = d.bbox
    points = d.polygon or [(b.x1, b.y1), (b.x2, b.y1), (b.x2, b.y2), (b.x1, b.y2)]
    r, g, bl = SUIT_COLORS.get(d.suit, (255, 255, 255))
    return {
        "text": f"{d.display_name} {d.confidence:.2f}",
        "color": f"#{r:02x}{g:02x}{bl:02x}",
        "points": [[round(x, 1), round(y, 1)] for x, y in points],
    }
