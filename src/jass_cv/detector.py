"""Detector abstraction.

Everything that consumes predictions (API, live tool, frontend) talks to `Detector`, so the
model implementation can be swapped (YOLO .pt, ONNX, a two-stage detector+classifier, ...)
without touching the apps.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from jass_cv.cards import CARDS, CLASS_NAMES, card_by_id
from jass_cv.config import Settings
from jass_cv.schemas import BBox, Detection
from jass_cv.template_matcher import CardNotFoundError, TemplateMatcher

log = logging.getLogger(__name__)


class Detector(Protocol):
    name: str

    def predict(self, image: Image.Image) -> tuple[str, float]: ...


def make_detection(
    class_id: int,
    confidence: float,
    box: tuple[float, ...],
    polygon: list[list[float]] | None = None,
) -> Detection:
    card = card_by_id(class_id)
    x1, y1, x2, y2 = (float(v) for v in box)
    return Detection(
        class_id=card.class_id,
        label=card.label,
        display_name=card.display_name,
        suit=card.suit,
        rank=card.rank,
        confidence=round(float(confidence), 4),
        bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
        polygon=[(round(float(x), 1), round(float(y), 1)) for x, y in polygon] if polygon else None,
    )


def dedupe_by_card(detections: list[Detection]) -> list[Detection]:
    """A Jass deck contains every card exactly once, so keep only the best box per card."""
    best: dict[int, Detection] = {}
    for d in detections:
        if d.class_id not in best or d.confidence > best[d.class_id].confidence:
            best[d.class_id] = d
    return sorted(best.values(), key=lambda d: -d.confidence)


class DummyDetector:
    """Returns one fixed, fake prediction. Lets the API/frontend run before a model exists."""

    name = "dummy"
    score_type = "confidence"

    def predict(self, image: Image.Image) -> tuple[str, float]:
        return "rosen_ass", 0.99


class YoloDetector:
    """Whole-card classifier that returns the single highest-scoring card."""

    def __init__(self, weights: Path, device: str = "cpu", img_size: int = 640) -> None:
        from ultralytics import YOLO  # heavy import, keep it lazy

        self.model = YOLO(str(weights))
        self.device = device
        self.img_size = img_size
        self.name = weights.name
        self.score_type = "confidence"
        self.names = self._class_names(self.model, weights)
        self.predict(Image.new("RGB", (img_size, img_size)))  # warm-up

    def _class_names(self, model, weights: Path) -> dict[int, str]:
        return _validated_class_names(model, weights)

    def predict(self, image: Image.Image) -> tuple[str, float]:
        result = self.model.predict(
            image, imgsz=self.img_size, device=self.device, verbose=False
        )[0]
        top_index = int(result.probs.top1)
        confidence = float(result.probs.top1conf)
        return self.names[top_index], confidence


class YoloObjectDetector:
    """Return one card detection per box from a YOLO detect or OBB checkpoint."""

    def __init__(self, weights: Path, device: str = "cpu", img_size: int = 640) -> None:
        from ultralytics import YOLO  # heavy import, keep it lazy

        self.model = YOLO(str(weights))
        self.device = device
        self.img_size = img_size
        self.name = weights.name
        self.names = _validated_class_names(self.model, weights)

    @staticmethod
    def _array(values) -> np.ndarray:
        if hasattr(values, "cpu"):
            values = values.cpu()
        if hasattr(values, "numpy"):
            values = values.numpy()
        return np.asarray(values)

    def detections_from_result(self, result) -> list[Detection]:
        obb = getattr(result, "obb", None)
        if obb is not None:
            classes = self._array(obb.cls).astype(int)
            confidences = self._array(obb.conf).astype(float)
            polygons = self._array(obb.xyxyxyxy).astype(float)
            detections = []
            for class_id, confidence, polygon in zip(classes, confidences, polygons, strict=True):
                points = polygon.tolist()
                detections.append(
                    make_detection(class_id, confidence, _poly_bounds(points), points)
                )
            return dedupe_by_card(detections)

        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        classes = self._array(boxes.cls).astype(int)
        confidences = self._array(boxes.conf).astype(float)
        xyxy = self._array(boxes.xyxy).astype(float)
        detections = [
            make_detection(class_id, confidence, tuple(box))
            for class_id, confidence, box in zip(classes, confidences, xyxy, strict=True)
        ]
        return dedupe_by_card(detections)

    def predict(self, image: Image.Image, conf: float = 0.25, iou: float = 0.45) -> list[Detection]:
        result = self.model.predict(
            image, imgsz=self.img_size, device=self.device, conf=conf, iou=iou, verbose=False
        )[0]
        return self.detections_from_result(result)


def _validated_class_names(model, weights: Path) -> dict[int, str]:
    names = {int(index): str(label) for index, label in dict(getattr(model, "names", None) or {}).items()}
    if set(names) != set(range(len(CARDS))):
        raise ValueError(
            f"{weights.name} has {len(names)} indexed classes, expected {len(CARDS)} Jass cards"
        )
    if tuple(names[index] for index in range(len(CARDS))) != CLASS_NAMES:
        raise ValueError(f"{weights.name} class order does not match the Jass card labels")
    return names


def _poly_bounds(poly: list[list[float]]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def load_detector(settings: Settings) -> Detector:
    backend = settings.model_backend
    if backend == "dummy":
        return DummyDetector()
    if backend == "template":
        return TemplateMatcher(settings.template_dir)
    if backend == "auto" and TemplateMatcher.has_templates(settings.template_dir):
        return TemplateMatcher(settings.template_dir)
    if settings.model_path.exists():
        return YoloDetector(settings.model_path, settings.device, settings.img_size)
    if backend == "yolo":
        raise FileNotFoundError(f"Model weights not found: {settings.model_path}")
    log.warning("No weights at %s — falling back to DummyDetector", settings.model_path)
    return DummyDetector()
