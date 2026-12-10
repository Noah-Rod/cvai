"""Identify one card by comparing a rectified face with the 36 reference images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from jass_cv.card_localization import find_card_quads
from jass_cv.cards import CARDS
from jass_cv.geometry import FACE_H, FACE_W, face_rect


class CardNotFoundError(ValueError):
    """Raised when an image does not contain one clearly locatable card."""


class TemplateMatcher:
    """Perspective-correct a single card, then match it against all face templates."""

    name = "template-matcher"
    score_type = "similarity"

    def __init__(self, templates_dir: Path) -> None:
        self.templates_dir = Path(templates_dir)
        self.templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        missing = []
        for card in CARDS:
            path = self.templates_dir / f"{card.label}.png"
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                missing.append(path.name)
                continue
            image = cv2.resize(image, (FACE_W, FACE_H), interpolation=cv2.INTER_AREA)
            self.templates.append((card.label, image, self._edges(image)))
        if missing:
            raise FileNotFoundError(
                f"Template backend needs all 36 card faces in {self.templates_dir}; "
                f"missing or unreadable: {', '.join(missing)}"
            )

    @staticmethod
    def has_templates(templates_dir: Path) -> bool:
        return all((Path(templates_dir) / f"{card.label}.png").is_file() for card in CARDS)

    @staticmethod
    def _edges(image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(gray, 45, 135)

    @staticmethod
    def _full_frame_faces(image: np.ndarray) -> list[np.ndarray]:
        height, width = image.shape[:2]
        portrait_ratio = FACE_H / FACE_W
        ratio = height / max(width, 1)
        if abs(ratio - portrait_ratio) < 0.06:
            face = cv2.resize(image, (FACE_W, FACE_H), interpolation=cv2.INTER_AREA)
            return [face, cv2.rotate(face, cv2.ROTATE_180)]
        if abs((1 / max(ratio, 1e-6)) - portrait_ratio) < 0.06:
            face = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            face = cv2.resize(face, (FACE_W, FACE_H), interpolation=cv2.INTER_AREA)
            return [face, cv2.rotate(face, cv2.ROTATE_180)]
        return []

    @staticmethod
    def _rectified_faces(image: np.ndarray, quad: np.ndarray) -> list[np.ndarray]:
        """Try every cyclic orientation so cards photographed upside-down still match."""
        faces = []
        for base in (quad, quad[::-1]):
            for offset in range(4):
                ordered = np.roll(base, -offset, axis=0).astype(np.float32)
                transform = cv2.getPerspectiveTransform(ordered, face_rect())
                face = cv2.warpPerspective(image, transform, (FACE_W, FACE_H))
                faces.append(face)
        return faces

    def predict(self, image: Image.Image) -> tuple[str, float]:
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        quads = find_card_quads(bgr)
        if len(quads) > 1:
            raise CardNotFoundError(
                "More than one card boundary was found; upload a photo containing one fully visible card."
            )
        if quads:
            card_fill = cv2.contourArea(quads[0]) / max(bgr.shape[0] * bgr.shape[1], 1)
            views = self._full_frame_faces(bgr) if card_fill >= 0.9 else []
            if not views:
                views = self._rectified_faces(bgr, quads[0])
        else:
            # Allow tight reference-style crops whose border is cropped out, but only after
            # checking the image for multiple card boundaries.
            views = self._full_frame_faces(bgr)
            if not views:
                raise CardNotFoundError(
                    "No card boundary was found; upload a photo containing one fully visible card."
                )

        best_label = ""
        best_score = -1.0
        for view in views:
            view = cv2.resize(view, (FACE_W, FACE_H), interpolation=cv2.INTER_AREA)
            edge_view = self._edges(view)
            for label, template, template_edges in self.templates:
                color_score = float(
                    cv2.matchTemplate(view, template, cv2.TM_CCOEFF_NORMED)[0, 0]
                )
                edge_score = float(
                    cv2.matchTemplate(edge_view, template_edges, cv2.TM_CCOEFF_NORMED)[0, 0]
                )
                score = 0.7 * color_score + 0.3 * edge_score
                if score > best_score:
                    best_label = label
                    best_score = score
        return best_label, float(np.clip((best_score + 1) / 2, 0, 1))
