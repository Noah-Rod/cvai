"""Find card-shaped quadrilaterals in a photo."""

from __future__ import annotations

import cv2
import numpy as np

from jass_cv.geometry import FACE_H, FACE_W


def find_card_quads(image_bgr: np.ndarray, min_area_ratio: float = 0.06) -> list[np.ndarray]:
    """Return likely card quads in descending area order, with duplicate contours removed."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        return []

    height, width = image_bgr.shape[:2]
    expected_ratio = max(FACE_W, FACE_H) / min(FACE_W, FACE_H)
    gray = cv2.GaussianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if threshold.mean() > 127:
        threshold = 255 - threshold
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = _quads_from_contours(contours, width, height, expected_ratio, min_area_ratio)

    if not candidates:
        edges = cv2.Canny(gray, 30, 100)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates = _quads_from_contours(contours, width, height, expected_ratio, min_area_ratio)

    # Thresholding and edge detection can find several nested contours for the same face.
    # Keep the largest contour for each overlapping card-shaped region.
    unique: list[np.ndarray] = []
    for area, quad in sorted(candidates, key=lambda item: item[0], reverse=True):
        duplicate = False
        for kept in unique:
            intersection, _ = cv2.intersectConvexConvex(quad, kept)
            smaller_area = min(cv2.contourArea(quad), cv2.contourArea(kept))
            if smaller_area > 0 and intersection / smaller_area >= 0.75:
                duplicate = True
                break
        if not duplicate:
            unique.append(quad)
    return unique


def _quads_from_contours(
    contours: list[np.ndarray],
    width: int,
    height: int,
    expected_ratio: float,
    min_area_ratio: float,
) -> list[tuple[float, np.ndarray]]:
    minimum_area = min_area_ratio * width * height
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < minimum_area:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        points = approx.reshape(4, 2).astype(np.float32)
        edges = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        side_a = float((edges[0] + edges[2]) / 2)
        side_b = float((edges[1] + edges[3]) / 2)
        ratio = max(side_a, side_b) / max(min(side_a, side_b), 1.0)
        if abs(ratio - expected_ratio) > 0.55:
            continue
        center = points.mean(axis=0)
        order = np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
        candidates.append((area, points[order]))
    return candidates
