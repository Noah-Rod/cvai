// Live camera for the Streamlit frontend (st.components.v2, see live_camera.py).
//
// The browser owns the camera, so this works the same with `make start` (Docker) and with
// Streamlit on the host: any camera the browser sees (built-in, USB, phone as webcam).
// Python never touches the camera: it gets JPEG frames and answers with boxes to draw.
//
// Flow control: one frame in flight at a time. Python acknowledges a frame by echoing its
// session and id in `data.ack`, then the next frame is sent. A frame whose answer never
// arrives (e.g. a rerun swallowed it) is replaced after RETRY_MS.

const KEY = Symbol.for("jass-cv.live-camera");
const STORAGE_KEY = "jass-cv.live-camera.device";
const RETRY_MS = 4000;
const ERROR_BACKOFF_MS = 2000;
const MIN_INTERVAL_MS = 100; // at most ~10 frames per second
const KEEP_ALIVE_MS = 1500; // a remount within this time keeps the camera running

export default function (component) {
  const { name, parentElement, data, setTriggerValue } = component;
  const cameras = (window[KEY] ??= new Map());
  let cam = cameras.get(name);
  if (!cam) {
    cam = new LiveCamera(() => cameras.delete(name));
    cameras.set(name, cam);
  }
  cam.attach(parentElement);
  cam.send = setTriggerValue;
  cam.update(data ?? {});
  // Streamlit runs this on unmount, but also for a render that was superseded while it
  // loaded, and a burst of reruns can remount the component. So let go only once the
  // component has left the page, and keep the camera running for a moment in case it
  // comes straight back: no camera restart, no black frame.
  return () =>
    setTimeout(() => {
      if (!parentElement.isConnected) cam.detach(parentElement);
    }, 0);
}

class LiveCamera {
  constructor(onRelease) {
    this.onRelease = onRelease;
    this.root = null;
    this.releaseTimer = null;
    this.released = false;
    this.grab = document.createElement("canvas");

    this.data = {};
    this.send = null;
    this.stream = null;
    this.session = "";
    this.sentId = 0;
    this.sentAt = 0;
    this.waiting = false;
    this.result = null; // last acknowledged frame of this session: size + boxes
    this.fps = 0;
    this.lastAckAt = 0;
    this.timer = null;
    this.starting = false;
    this.startToken = 0;
    this.autostarted = false;
    this.error = "";

    this.onDeviceChange = () => this.listDevices();
    navigator.mediaDevices?.addEventListener?.("devicechange", this.onDeviceChange);
    this.resizeObserver = new ResizeObserver(() => this.draw());
  }

  // Bind to the component's DOM (again, after a remount).
  attach(root) {
    if (this.root === root) return;
    clearTimeout(this.releaseTimer);
    this.resizeObserver.disconnect();
    this.root = root;
    const $ = (selector) => root.querySelector(selector);
    this.video = $(".video");
    this.overlay = $(".overlay");
    this.select = $(".device");
    this.button = $(".toggle");
    this.status = $(".status");
    this.message = $(".message");
    this.button.onclick = () => (this.stream || this.starting ? this.stop() : this.start());
    this.select.onchange = () => {
      localStorage.setItem(STORAGE_KEY, this.select.value);
      this.start();
    };
    this.resizeObserver.observe(this.video);
    if (this.stream) {
      this.video.srcObject = this.stream;
      this.video.play().catch(() => {});
      this.listDevices();
    }
    this.render();
  }

  detach(root) {
    if (this.root !== root) return; // already attached to a newer mount
    this.root = null;
    this.resizeObserver.disconnect();
    this.releaseTimer = setTimeout(() => this.release(), KEEP_ALIVE_MS);
  }

  release() {
    this.stop();
    this.released = true;
    navigator.mediaDevices?.removeEventListener?.("devicechange", this.onDeviceChange);
    this.onRelease();
  }

  update(data) {
    this.data = data;
    const ack = data.ack;
    if (this.stream && ack?.session === this.session && ack.id > (this.result?.id ?? 0)) {
      this.result = ack; // a late answer to a replaced frame is still worth drawing
      this.draw();
    }
    if (this.waiting && ack?.session === this.session && ack.id === this.sentId) {
      this.waiting = false;
      const now = performance.now();
      if (this.lastAckAt) this.fps = 0.8 * this.fps + 0.2 * (1000 / (now - this.lastAckAt));
      this.lastAckAt = now;
      const wait = ack.error ? ERROR_BACKOFF_MS : MIN_INTERVAL_MS - (now - this.sentAt);
      this.schedule(Math.max(0, wait));
    }
    if (!this.autostarted && data.autostart !== false) {
      this.autostarted = true;
      this.start();
    }
    this.render();
  }

  async start() {
    this.stop();
    const token = ++this.startToken;
    this.error = "";
    if (!navigator.mediaDevices?.getUserMedia) {
      this.error =
        "The browser only allows the camera on a secure page. Open the app via " +
        "http://localhost:8501 on this computer (or serve it over https).";
      this.render();
      return;
    }
    this.starting = true;
    this.render();
    const wanted = this.select.value || localStorage.getItem(STORAGE_KEY) || "";
    const video = { width: { ideal: 1920 }, height: { ideal: 1080 } };
    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: wanted ? { ...video, deviceId: { exact: wanted } } : video,
        });
      } catch (e) {
        // The remembered camera is gone (unplugged): fall back to any camera.
        if (!wanted || !["NotFoundError", "OverconstrainedError"].includes(e.name)) throw e;
        localStorage.removeItem(STORAGE_KEY);
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video });
      }
      if (token !== this.startToken || this.released) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      this.stream = stream;
      this.starting = false;
      this.session = Math.random().toString(36).slice(2, 10);
      this.sentId = 0;
      this.fps = 0;
      this.lastAckAt = 0;
      this.video.srcObject = stream;
      await this.video.play().catch(() => {});
      await this.listDevices();
      this.schedule(0);
    } catch (e) {
      if (token !== this.startToken) return;
      this.starting = false;
      this.error = cameraError(e);
    }
    this.render();
  }

  stop() {
    this.startToken++;
    this.starting = false;
    clearTimeout(this.timer);
    this.timer = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
    this.waiting = false;
    this.result = null;
    this.draw();
    this.render();
  }

  async listDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter(
      (d) => d.kind === "videoinput",
    );
    const current = this.stream?.getVideoTracks()[0]?.getSettings().deviceId ?? "";
    this.select.replaceChildren(
      ...devices.map(
        (d, i) =>
          new Option(d.label || `Camera ${i + 1}`, d.deviceId, false, d.deviceId === current),
      ),
    );
    this.select.disabled = devices.length < 2;
    this.select.hidden = devices.length === 0;
  }

  schedule(ms) {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.tick(), ms);
  }

  tick() {
    this.timer = null;
    if (!this.stream || !this.send) return;
    const now = performance.now();
    if (this.waiting && now - this.sentAt < RETRY_MS) {
      this.schedule(RETRY_MS - (now - this.sentAt));
      return;
    }
    const v = this.video;
    if (!this.root || document.hidden || v.readyState < 2 || !v.videoWidth) {
      this.schedule(200);
      return;
    }
    const maxSide = this.data.max_side || 1280;
    const scale = Math.min(1, maxSide / Math.max(v.videoWidth, v.videoHeight));
    const width = Math.round(v.videoWidth * scale);
    const height = Math.round(v.videoHeight * scale);
    this.grab.width = width;
    this.grab.height = height;
    this.grab.getContext("2d").drawImage(v, 0, 0, width, height);
    const jpeg = this.grab.toDataURL("image/jpeg", this.data.quality || 0.85).split(",")[1];
    this.sentId += 1;
    this.sentAt = now;
    this.waiting = true;
    this.send("frame", { session: this.session, id: this.sentId, width, height, jpeg });
    this.schedule(RETRY_MS);
  }

  // Where the video picture is inside the <video> element (object-fit: contain).
  videoRect() {
    const v = this.video;
    const ew = v.clientWidth;
    const eh = v.clientHeight;
    if (!v.videoWidth || !ew || !eh) return null;
    const s = Math.min(ew / v.videoWidth, eh / v.videoHeight);
    const w = v.videoWidth * s;
    const h = v.videoHeight * s;
    return { ew, eh, x: (ew - w) / 2, y: (eh - h) / 2, w, h };
  }

  draw() {
    const c = this.overlay;
    const rect = this.videoRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round((rect?.ew ?? 0) * dpr);
    const ch = Math.round((rect?.eh ?? 0) * dpr);
    if (c.width !== cw || c.height !== ch) {
      c.width = cw;
      c.height = ch;
    }
    const ctx = c.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, c.width, c.height);
    const r = this.result;
    if (!rect || !this.stream || !r || r.session !== this.session || !r.width) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const sx = rect.w / r.width;
    const sy = rect.h / r.height;
    const line = Math.max(2, Math.round(Math.min(rect.w, rect.h) / 250));
    const fontPx = Math.max(12, Math.round(Math.min(rect.w, rect.h) / 30));
    const pad = Math.max(2, Math.round(fontPx / 5));
    ctx.font = `600 ${fontPx}px system-ui, sans-serif`;
    ctx.textBaseline = "top";
    ctx.lineJoin = "round";
    for (const box of r.boxes ?? []) {
      const pts = box.points.map(([x, y]) => [rect.x + x * sx, rect.y + y * sy]);
      ctx.strokeStyle = box.color;
      ctx.lineWidth = line;
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.stroke();

      const left = Math.min(...pts.map((p) => p[0]));
      const top = Math.min(...pts.map((p) => p[1]));
      const tw = ctx.measureText(box.text).width + 2 * pad;
      const th = fontPx + 2 * pad;
      const tx = Math.min(Math.max(rect.x, left), rect.x + rect.w - tw);
      const ty = top - th >= rect.y ? top - th : top;
      ctx.fillStyle = box.color;
      ctx.fillRect(tx, ty, tw, th);
      ctx.fillStyle = "#fff";
      ctx.fillText(box.text, tx + pad, ty + pad);
    }
  }

  render() {
    const live = Boolean(this.stream);
    this.button.textContent = live || this.starting ? "Stop camera" : "Start camera";
    this.video.classList.toggle("off", !live);
    const error = this.error || (live && this.result?.error) || "";
    const message = error || (live ? "" : this.starting ? "Starting camera…" : "Camera off");
    this.message.textContent = message;
    this.message.hidden = !message;
    this.message.classList.toggle("error", Boolean(error));
    if (live) {
      const v = this.video;
      const size = v.videoWidth ? `${v.videoWidth}×${v.videoHeight}` : "";
      const fps = this.result?.error
        ? "retrying…"
        : this.fps
          ? `${this.fps.toFixed(1)} fps`
          : "waiting for the first result…";
      this.status.textContent = ["● live", size, fps].filter(Boolean).join(" · ");
    } else {
      this.status.textContent = "";
    }
  }
}

function cameraError(e) {
  switch (e?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera access was blocked. Allow the camera for this page (icon in the address bar) and press Start camera.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera found. Connect a camera and press Start camera.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is busy. Close other apps that use it (video calls, live_detect.py) and press Start camera.";
    default:
      return `Could not start the camera: ${e?.message || e}`;
  }
}
