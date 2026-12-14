"""The live camera as a Streamlit component (st.components.v2: inline HTML/CSS/JS, no build step).

The JavaScript (live_camera.js) runs in the browser: it opens the camera, shows the video,
sends one JPEG frame at a time as the trigger value `frame`, and draws the boxes it gets back
in `data` (see `LiveState.component_data`).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

HTML = """
<div class="live-camera">
  <div class="bar">
    <button class="toggle" type="button">Start camera</button>
    <select class="device" title="Camera" hidden></select>
    <span class="status"></span>
  </div>
  <div class="stage">
    <video class="video off" autoplay muted playsinline></video>
    <canvas class="overlay"></canvas>
    <div class="message">Camera off</div>
  </div>
</div>
"""

CSS = """
.live-camera { font-family: inherit; color: var(--st-text-color); }
.bar { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem; }
.bar button, .bar select {
  font: inherit; color: inherit; background: var(--st-secondary-background-color);
  border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.4));
  border-radius: var(--st-button-radius, 0.5rem); padding: 0.3rem 0.75rem;
}
.bar button { cursor: pointer; }
.bar button:hover { border-color: var(--st-primary-color); color: var(--st-primary-color); }
.bar select { max-width: 22rem; }
.status { font-size: 0.875rem; opacity: 0.75; }
.stage {
  position: relative; background: #111; border-radius: var(--st-base-radius, 0.5rem);
  overflow: hidden; min-height: 12rem;
}
.video { display: block; width: 100%; max-height: 75vh; object-fit: contain; }
.video.off { visibility: hidden; aspect-ratio: 16 / 9; }
.overlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.message {
  position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
  max-width: 85%; padding: 0.5rem 0.9rem; border-radius: 0.5rem; text-align: center;
  color: #eee; background: rgba(0, 0, 0, 0.55);
}
.message.error { background: rgba(160, 20, 40, 0.9); color: #fff; }
.message[hidden] { display: none; }
"""

_mount = st.components.v2.component(
    "jass_cv.live_camera",
    html=HTML,
    css=CSS,
    js=(Path(__file__).with_name("live_camera.js")).read_text(encoding="utf-8"),
)


def live_camera(*, key: str, data: dict, on_frame) -> None:
    """Show the live camera. `on_frame` runs (before the rerun) whenever a frame arrives;
    read the frame from `st.session_state[key]["frame"]`."""
    _mount(key=key, data=data, on_frame_change=on_frame)
