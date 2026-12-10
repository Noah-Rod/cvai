"""Synthetic generator for single cards, table spreads, and fanned Jass hands.

Every image gets exact labels for free: the full card outline (`quad`), the rank/suit
corner (`corner_quad`), the visible part (`visible_bbox`) and how much of the card and of
its corner is visible. `python -m jass_cv.dataset export` turns these into YOLO datasets
for the different box variants we compare.

  # pipeline smoke test without real card photos
  python -m jass_cv.synth --out data/synth/smoke --n 50 --placeholder-cards
  # real run: needs data/cards/<label>.png (see tools/extract_cards.py)
  python -m jass_cv.synth --out data/synth/v2-mixed --n 3000 --aug full

Output:  <out>/{train,val}/images/*.jpg  and  <out>/{train,val}/annotations.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from jass_cv.cards import CARDS, Card
from jass_cv.geometry import FACE_H, FACE_W, corner_rect, face_rect, transform

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SCENE_TYPES = ("single", "table_spread", "hand_fan")


@dataclass
class SynthConfig:
    size: tuple[int, int] = (1024, 768)  # long side, short side; orientation is random
    min_cards: int = 3
    max_cards: int = 12
    table_min_cards: int = 2
    table_max_cards: int = 8
    card_height: tuple[float, float] = (0.45, 0.8)  # card height / image short side
    spread_deg: tuple[float, float] = (5.0, 13.0)  # angle between neighbouring cards
    pivot_depth: tuple[float, float] = (0.8, 1.3)  # pivot below card top, in card heights
    rotation_deg: tuple[float, float] = (-25.0, 25.0)
    perspective: float = 0.10  # corner jitter of the global homography, fraction of size
    thumb_prob: float = 0.85
    aug: str = "full"  # none | basic | full   (ablation knob for experiment 1)


# ---------------------------------------------------------------------------- assets


def _rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)
    cv2.rectangle(mask, (0, radius), (w, h - radius), 255, -1)
    for cx, cy in [
        (radius, radius),
        (w - radius, radius),
        (radius, h - radius),
        (w - radius, h - radius),
    ]:
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask


FACE_MASK = _rounded_mask(FACE_W, FACE_H, radius=FACE_W // 22)

_SUIT_BGR = {
    "eicheln": (40, 110, 40),
    "schilten": (180, 110, 20),
    "rosen": (40, 30, 200),
    "schellen": (20, 150, 220),
}
_RANK_SHORT = {
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "banner": "10",
    "under": "U",
    "ober": "O",
    "koenig": "K",
    "ass": "A",
}


def _suit_symbol(img: np.ndarray, suit: str, center: tuple[int, int], r: int) -> None:
    color, (x, y) = _SUIT_BGR[suit], center
    if suit == "eicheln":
        cv2.circle(img, (x, y), r, color, -1)
    elif suit == "schilten":
        cv2.rectangle(img, (x - r, y - r), (x + r, y + r), color, -1)
    elif suit == "rosen":
        pts = np.int32([[x, y - r], [x + r, y], [x, y + r], [x - r, y]])
        cv2.fillConvexPoly(img, pts, color)
    else:
        pts = np.int32([[x, y - r], [x + r, y + r], [x - r, y + r]])
        cv2.fillConvexPoly(img, pts, color)


def placeholder_face(card: Card) -> np.ndarray:
    """Fake card face (rank + suit symbol in the corner) so the pipeline runs without photos."""
    img = np.full((FACE_H, FACE_W, 3), 238, np.uint8)
    color = _SUIT_BGR[card.suit]
    cv2.rectangle(img, (8, 8), (FACE_W - 9, FACE_H - 9), color, 3)
    cv2.putText(img, _RANK_SHORT[card.rank], (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
    _suit_symbol(img, card.suit, (38, 98), 18)
    _suit_symbol(img, card.suit, (FACE_W // 2, FACE_H // 2 - 40), 60)
    cv2.putText(
        img, card.display_name, (40, FACE_H // 2 + 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2
    )
    return img


def load_faces(cards_dir: Path | None, placeholder: bool) -> dict[int, np.ndarray]:
    if placeholder:
        return {c.class_id: placeholder_face(c) for c in CARDS}
    faces, missing = {}, []
    for c in CARDS:
        path = next(
            (p for p in sorted(cards_dir.glob(f"{c.label}.*")) if p.suffix.lower() in IMAGE_EXTS),
            None,
        )
        if path is None:
            missing.append(c.label)
            continue
        faces[c.class_id] = cv2.resize(
            cv2.imread(str(path)), (FACE_W, FACE_H), interpolation=cv2.INTER_AREA
        )
    if missing:
        raise SystemExit(
            f"Missing card images in {cards_dir}: {', '.join(missing)}\n"
            "Create them with tools/extract_cards.py or use --placeholder-cards."
        )
    return faces


def _list_images(folder: Path | None) -> list[Path]:
    if folder is None or not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


# ---------------------------------------------------------------------------- matrices


def _t(x: float, y: float) -> np.ndarray:
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def _r(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def _s(f: float) -> np.ndarray:
    return np.diag([f, f, 1.0])


def _roi(pts: np.ndarray, w: int, h: int, pad: int) -> tuple[int, int, int, int]:
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
    return int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1))


# ---------------------------------------------------------------------------- generator


class HandGenerator:
    def __init__(
        self,
        faces: dict[int, np.ndarray],
        cfg: SynthConfig,
        backgrounds: list[Path] = (),
        hands: list[Path] = (),
        seed: int = 0,
    ) -> None:
        self.faces, self.cfg = faces, cfg
        self.backgrounds = list(backgrounds)
        self.hands = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in hands]
        self.hands = [h for h in self.hands if h is not None and h.ndim == 3 and h.shape[2] == 4]
        self.rng = np.random.default_rng(seed)

    def u(self, lo_hi: tuple[float, float]) -> float:
        return float(self.rng.uniform(*lo_hi))

    # -- background -------------------------------------------------------------
    def background(self, w: int, h: int) -> np.ndarray:
        if self.backgrounds:
            img = cv2.imread(str(self.backgrounds[self.rng.integers(len(self.backgrounds))]))
            if img is not None:
                s = max(w / img.shape[1], h / img.shape[0]) * self.u((1.0, 1.5))
                img = cv2.resize(img, (math.ceil(img.shape[1] * s), math.ceil(img.shape[0] * s)))
                x = self.rng.integers(img.shape[1] - w + 1)
                y = self.rng.integers(img.shape[0] - h + 1)
                return img[y : y + h, x : x + w].copy()
        # procedural fallback: gradient + blobs + noise
        c0, c1 = self.rng.integers(0, 256, 3), self.rng.integers(0, 256, 3)
        t = np.linspace(0, 1, w if self.rng.random() < 0.5 else h, dtype=np.float32)
        grad = (c0[None] * (1 - t[:, None]) + c1[None] * t[:, None]).astype(np.float32)
        img = np.broadcast_to(grad[None] if len(t) == w else grad[:, None], (h, w, 3)).copy()
        for _ in range(self.rng.integers(0, 8)):
            center = (int(self.rng.integers(w)), int(self.rng.integers(h)))
            axes = (int(self.rng.integers(10, w // 3)), int(self.rng.integers(10, h // 3)))
            color = self.rng.integers(0, 256, 3).tolist()
            cv2.ellipse(img, center, axes, float(self.rng.uniform(0, 180)), 0, 360, color, -1)
        img += self.rng.normal(0, 6, img.shape).astype(np.float32)
        return np.clip(cv2.GaussianBlur(img, (0, 0), 2), 0, 255).astype(np.uint8)

    def table_background(self, w: int, h: int) -> np.ndarray:
        """Use a real surface photo when available, otherwise synthesize felt or wood grain."""
        if self.backgrounds:
            return self.background(w, h)
        if self.rng.random() < 0.5:
            base = self.rng.integers([24, 48, 24], [72, 118, 74], dtype=np.uint8)
            noise = self.rng.normal(0, 5, (h, w, 3)).astype(np.float32)
            noise += self.rng.normal(0, 2, (h, 1, 1)).astype(np.float32)
        else:
            base = self.rng.integers([28, 58, 96], [70, 135, 190], dtype=np.uint8)
            grain = self.rng.normal(0, 7, (1, w, 1)).astype(np.float32)
            grain = cv2.resize(grain, (w, h), interpolation=cv2.INTER_CUBIC)
            if grain.ndim == 2:  # OpenCV squeezes the singleton channel on resize.
                grain = grain[..., None]
            noise = grain + self.rng.normal(0, 3, (h, w, 3)).astype(np.float32)
        surface = np.broadcast_to(base, (h, w, 3)).astype(np.float32) + noise
        return np.clip(surface, 0, 255).astype(np.uint8)

    # -- layout -------------------------------------------------------------------
    def layout(self, n: int, w: int, h: int) -> tuple[list[np.ndarray], np.ndarray, float]:
        """Homographies face→image for n fanned cards (index 0 = left/bottom of the pile)."""
        cfg = self.cfg
        pivot = np.array([FACE_W * self.u((0.3, 0.6)), FACE_H * self.u(cfg.pivot_depth)])
        spread = self.u(cfg.spread_deg)
        fan = []
        for i in range(n):
            angle = (i - (n - 1) / 2) * spread + self.rng.normal(0, 0.8)
            slide = _t(self.rng.normal(0, 0.01 * FACE_W), self.rng.normal(0, 0.02 * FACE_H))
            fan.append(_r(angle) @ _t(*-pivot) @ slide)  # pivot ends up at the origin

        pts = np.concatenate([transform(face_rect(), m) for m in fan])
        center = (pts.min(0) + pts.max(0)) / 2
        card_h = self.u(cfg.card_height) * min(w, h)
        sim = _t(w / 2, h / 2) @ _r(self.u(cfg.rotation_deg)) @ _s(card_h / FACE_H) @ _t(*-center)

        jitter = self.rng.uniform(-cfg.perspective, cfg.perspective, (4, 2)) * [w, h]
        img_rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        persp = cv2.getPerspectiveTransform(img_rect, np.float32(img_rect + jitter))
        hs = [persp @ sim @ m for m in fan]

        # fit the whole fan inside the image at a random position
        pts = np.concatenate([transform(face_rect(), m) for m in hs])
        lo, hi = pts.min(0), pts.max(0)
        f = min(1.0, 0.96 * w / (hi[0] - lo[0]), 0.96 * h / (hi[1] - lo[1]))
        lo, hi = lo * f, hi * f
        tx = self.rng.uniform(-lo[0], w - hi[0]) if w - hi[0] > -lo[0] else -lo[0]
        ty = self.rng.uniform(-lo[1], h - hi[1]) if h - hi[1] > -lo[1] else -lo[1]
        fit = _t(tx, ty) @ _s(f)
        hs = [fit @ m for m in hs]
        pivot_img = transform(np.zeros((1, 2)), fit @ persp @ sim)[0]
        return hs, pivot_img, card_h * f

    def spread_layout(self, n: int, w: int, h: int) -> tuple[list[np.ndarray], np.ndarray, float]:
        """Place fully visible cards in jittered table cells without card overlap."""
        cols = max(1, math.ceil(math.sqrt(n * w / h)))
        rows = math.ceil(n / cols)
        cell_w, cell_h = w / cols, h / rows
        cells = [(row, col) for row in range(rows) for col in range(cols)]
        self.rng.shuffle(cells)
        transforms = []
        max_card_h = 0.0

        for row, col in cells[:n]:
            angle = self.u((-18, 18))
            radians = math.radians(angle)
            cos_a, sin_a = abs(math.cos(radians)), abs(math.sin(radians))
            extent_w = FACE_W * cos_a + FACE_H * sin_a
            extent_h = FACE_W * sin_a + FACE_H * cos_a
            scale = min(cell_w * 0.70 / extent_w, cell_h * 0.70 / extent_h)
            scale *= self.u((0.82, 0.98))
            card_w, card_h = FACE_W * scale, FACE_H * scale
            center = np.array([
                (col + 0.5) * cell_w + self.rng.uniform(-0.04, 0.04) * cell_w,
                (row + 0.5) * cell_h + self.rng.uniform(-0.04, 0.04) * cell_h,
            ])
            corners = np.float32([
                [-card_w / 2, -card_h / 2], [card_w / 2, -card_h / 2],
                [card_w / 2, card_h / 2], [-card_w / 2, card_h / 2],
            ])
            rotation = np.array([
                [math.cos(radians), -math.sin(radians)],
                [math.sin(radians), math.cos(radians)],
            ])
            corners = corners @ rotation.T + center
            corners += self.rng.uniform(-0.012, 0.012, corners.shape) * [card_w, card_h]
            transforms.append(cv2.getPerspectiveTransform(face_rect(), corners.astype(np.float32)))
            max_card_h = max(max_card_h, card_h)

        jitter = min(self.cfg.perspective, 0.035)
        img_rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        warped_rect = img_rect + self.rng.uniform(-jitter, jitter, (4, 2)) * [w, h]
        perspective = cv2.getPerspectiveTransform(img_rect, warped_rect.astype(np.float32))
        transforms = [perspective @ matrix for matrix in transforms]
        points = np.concatenate([transform(face_rect(), matrix) for matrix in transforms])
        low, high = points.min(axis=0), points.max(axis=0)
        fit_scale = min(1.0, 0.96 * w / max(high[0] - low[0], 1),
                        0.96 * h / max(high[1] - low[1], 1))
        low, high = low * fit_scale, high * fit_scale
        tx = self.rng.uniform(-low[0], w - high[0]) if w - high[0] > -low[0] else -low[0]
        ty = self.rng.uniform(-low[1], h - high[1]) if h - high[1] > -low[1] else -low[1]
        fit = _t(tx, ty) @ _s(fit_scale)
        transforms = [fit @ matrix for matrix in transforms]
        return transforms, np.array([w / 2, h / 2]), max_card_h * fit_scale

    # -- occluder (thumb / hand) ------------------------------------------------
    def occluder(self, canvas, idmap, pivot, quads, card_h) -> None:
        towards = np.concatenate(quads).mean(0) - pivot
        towards /= np.linalg.norm(towards) + 1e-6
        side = np.array([-towards[1], towards[0]])
        center = (
            pivot + towards * card_h * self.u((0.15, 0.4)) + side * card_h * self.u((-0.25, 0.1))
        )
        h, w = idmap.shape
        mask = np.zeros((h, w), np.float32)
        layer = np.zeros_like(canvas)
        if self.hands and self.rng.random() < 0.7:
            hand = self.hands[self.rng.integers(len(self.hands))]
            s = card_h * self.u((0.5, 0.9)) / max(hand.shape[:2])
            m = cv2.getRotationMatrix2D((hand.shape[1] / 2, hand.shape[0] / 2), self.u((0, 360)), s)
            m[:, 2] += center - np.array([hand.shape[1] / 2, hand.shape[0] / 2])
            warped = cv2.warpAffine(hand, m, (w, h))
            layer, mask = warped[..., :3], warped[..., 3].astype(np.float32) / 255
        else:  # skin-coloured thumb ellipse
            hsv = np.uint8(
                [
                    [
                        [
                            self.rng.integers(5, 20),
                            self.rng.integers(60, 150),
                            self.rng.integers(110, 230),
                        ]
                    ]
                ]
            )
            layer[:] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
            axes = (int(card_h * self.u((0.22, 0.32))), int(card_h * self.u((0.1, 0.15))))
            angle = math.degrees(math.atan2(towards[1], towards[0])) + self.rng.normal(0, 20)
            cv2.ellipse(mask, tuple(int(v) for v in center), axes, angle, 0, 360, 1.0, -1)
            shade = cv2.GaussianBlur(mask, (0, 0), axes[1] / 2)
            layer = (layer * (0.75 + 0.25 * shade[..., None])).astype(np.uint8)
            mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
        canvas[:] = (canvas * (1 - mask[..., None]) + layer * mask[..., None]).astype(np.uint8)
        idmap[mask > 0.5] = 0

    # -- photometric augmentation --------------------------------------------------
    def photometric(self, img: np.ndarray) -> np.ndarray:
        level = self.cfg.aug
        if level == "none":
            return img
        f = img.astype(np.float32)
        f = f * self.u((0.7, 1.25)) + self.u((-30, 30))  # contrast / brightness
        f *= self.rng.uniform(0.9, 1.1, 3)  # white balance
        if level == "full":
            h, w = f.shape[:2]
            temp = self.u((-0.12, 0.12))  # colour temperature
            f[..., 0] *= 1 - temp
            f[..., 2] *= 1 + temp
            a = self.u((0, 2 * math.pi))  # uneven lighting
            ramp = (
                np.cos(a) * np.linspace(-1, 1, w)[None] + np.sin(a) * np.linspace(-1, 1, h)[:, None]
            )
            f *= (1 + self.u((0, 0.35)) * ramp)[..., None]
            if self.rng.random() < 0.5:  # defocus or motion blur
                if self.rng.random() < 0.5:
                    f = cv2.GaussianBlur(f, (0, 0), self.u((0.5, 2.0)))
                else:
                    k = int(self.rng.integers(5, 13))
                    kernel = np.zeros((k, k), np.float32)
                    kernel[k // 2] = 1 / k
                    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), self.u((0, 180)), 1)
                    f = cv2.filter2D(f, -1, cv2.warpAffine(kernel, rot, (k, k)))
            f += self.rng.normal(0, self.u((0, 8)), f.shape)  # sensor noise
        return np.clip(f, 0, 255).astype(np.uint8)

    # -- one sample -------------------------------------------------------------
    def sample(
        self, scene_type: str = "hand_fan", single_card_id: int | None = None
    ) -> tuple[np.ndarray, list[dict]]:
        cfg = self.cfg
        if scene_type not in SCENE_TYPES:
            raise ValueError(f"unknown scene type: {scene_type}")
        long, short = cfg.size
        w, h = (long, short) if self.rng.random() < 0.5 else (short, long)
        if scene_type == "single":
            n = 1
            class_id = int(single_card_id) if single_card_id is not None else int(self.rng.integers(len(CARDS)))
            if not 0 <= class_id < len(CARDS):
                raise ValueError(f"invalid single-card class id: {class_id}")
            ids = np.asarray([class_id])
            hs, pivot, card_h = self.layout(n, w, h)
        elif scene_type == "table_spread":
            n = int(self.rng.integers(cfg.table_min_cards, cfg.table_max_cards + 1))
            ids = self.rng.choice(len(CARDS), n, replace=False)
            hs, pivot, card_h = self.spread_layout(n, w, h)
        else:
            n = int(self.rng.integers(cfg.min_cards, cfg.max_cards + 1))
            ids = self.rng.choice(len(CARDS), n, replace=False)
            hs, pivot, card_h = self.layout(n, w, h)

        canvas = self.table_background(w, h) if scene_type != "hand_fan" else self.background(w, h)
        idmap = np.zeros((h, w), np.int16)
        full_area, rois = [], []
        pad = int(card_h * 0.05) + 2
        for k, (cid, hm) in enumerate(zip(ids, hs, strict=True), start=1):
            # work only inside the card's bounding box (+ shadow margin): ~10x faster
            x0, y0, x1, y1 = _roi(transform(face_rect(), hm), w, h, pad)
            local = _t(-x0, -y0) @ hm
            size = (x1 - x0, y1 - y0)
            mask = cv2.warpPerspective(FACE_MASK, local, size).astype(np.float32) / 255
            roi = canvas[y0:y1, x0:x1]
            if cfg.aug == "full":  # soft drop shadow of this card onto what's below
                shadow = cv2.GaussianBlur(mask, (0, 0), card_h * 0.02)
                shadow = np.roll(shadow, (int(card_h * 0.01), int(card_h * 0.01)), (0, 1))
                roi[:] = (roi * (1 - 0.35 * shadow[..., None])).astype(np.uint8)
            face = cv2.warpPerspective(self.faces[int(cid)], local, size, flags=cv2.INTER_LINEAR)
            roi[:] = (roi * (1 - mask[..., None]) + face * mask[..., None]).astype(np.uint8)
            idmap[y0:y1, x0:x1][mask > 0.5] = k
            full_area.append(max(1, int((mask > 0.5).sum())))
            rois.append((x0, y0, x1, y1))

        quads = [transform(face_rect(), hm) for hm in hs]
        if scene_type == "hand_fan" and self.rng.random() < cfg.thumb_prob:
            self.occluder(canvas, idmap, pivot, quads, card_h)

        cards = []
        for k, (cid, hm, quad) in enumerate(zip(ids, hs, quads, strict=True), start=1):
            x0, y0, x1, y1 = rois[k - 1]
            corner = transform(corner_rect(), hm)
            visible = idmap[y0:y1, x0:x1] == k
            corner_mask = np.zeros(visible.shape, np.uint8)
            cv2.fillConvexPoly(corner_mask, np.round(corner - [x0, y0]).astype(np.int32), 1)
            corner_area = max(1, int(corner_mask.sum()))
            ys, xs = np.nonzero(visible)
            card = CARDS[int(cid)]
            cards.append(
                {
                    "class_id": card.class_id,
                    "label": card.label,
                    "layer": k - 1,
                    "quad": np.round(quad, 1).tolist(),
                    "corner_quad": np.round(corner, 1).tolist(),
                    "visible": round(len(xs) / full_area[k - 1], 4),
                    "corner_visible": round(
                        int((visible & (corner_mask > 0)).sum()) / corner_area, 4
                    ),
                    "visible_bbox": (
                        [
                            int(xs.min()) + x0,
                            int(ys.min()) + y0,
                            int(xs.max()) + x0 + 1,
                            int(ys.max()) + y0 + 1,
                        ]
                        if len(xs)
                        else None
                    ),
                }
            )
        return self.photometric(canvas), cards


# ---------------------------------------------------------------------------- CLI


_WORKER: HandGenerator | None = None


def _init_worker(args: tuple, out: Path) -> None:
    # runs in every worker process (Windows "spawn" re-imports this module, so pass everything)
    global _WORKER
    _WORKER = HandGenerator(*args)
    _WORKER.out = out


def _render(job: tuple[int, int, str, str, int | None]) -> tuple[str, dict]:
    """Render one image. Seeded per image, so the output doesn't depend on --workers."""
    seed, index, split, scene_type, single_card_id = job
    gen = _WORKER
    gen.rng = np.random.default_rng([seed, index])
    img, cards = gen.sample(scene_type, single_card_id=single_card_id)
    name = f"{split}_{index:06d}.jpg"
    q = int(gen.rng.integers(70, 95)) if gen.cfg.aug == "full" else 95
    cv2.imwrite(str(gen.out / split / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, q])
    record = {
        "file": f"images/{name}",
        "width": img.shape[1],
        "height": img.shape[0],
        "scene_type": scene_type,
        "cards": cards,
    }
    return split, record


def generate(
    out: Path,
    n: int,
    val_fraction: float,
    gen_args: tuple,
    seed: int = 0,
    workers: int = 1,
    scene_types: tuple[str, ...] = SCENE_TYPES,
) -> None:
    """gen_args = (faces, cfg, backgrounds, hands) for HandGenerator."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    if not scene_types or any(scene not in SCENE_TYPES for scene in scene_types):
        raise ValueError(f"scene_types must be selected from {SCENE_TYPES}")

    n_val = round(n * val_fraction)
    jobs = []
    split_sizes = (("train", n - n_val), ("val", n_val))
    for split, count in split_sizes:
        # Each split is independently balanced, with type counts differing by at most one.
        split_seed = seed + (1 if split == "val" else 0)
        scene_rng = np.random.default_rng([split_seed, 19])
        scene_order = list(scene_rng.permutation(scene_types))
        card_rng = np.random.default_rng([split_seed, 23])
        card_order = list(card_rng.permutation(len(CARDS)))
        single_index = 0
        for local_index in range(count):
            scene_type = scene_order[local_index % len(scene_order)]
            single_card_id = None
            if scene_type == "single":
                single_card_id = card_order[single_index % len(card_order)]
                single_index += 1
                if single_index % len(card_order) == 0:
                    card_rng.shuffle(card_order)
            jobs.append((seed, len(jobs), split, scene_type, single_card_id))
    files = {}
    for split in ("train", "val"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        files[split] = open(out / split / "annotations.jsonl", "w", encoding="utf-8")
    try:
        if workers > 1:
            # "spawn" everywhere: what Windows does anyway, and fork + OpenCV threads can deadlock
            ctx = mp.get_context("spawn")
            with ctx.Pool(workers, _init_worker, (gen_args, out)) as pool:
                results = pool.imap(_render, jobs, chunksize=8)
                _write(results, files, len(jobs))
        else:
            _init_worker(gen_args, out)
            _write(map(_render, jobs), files, len(jobs))
    finally:
        for fh in files.values():
            fh.close()


def _write(results, files: dict, total: int) -> None:
    for done, (split, record) in enumerate(results, start=1):
        files[split].write(json.dumps(record) + "\n")
        if done % 250 == 0 or done == total:
            print(f"{done}/{total}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000, help="number of images (train + val)")
    ap.add_argument("--val", type=float, default=0.1, help="validation fraction")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cards-dir", type=Path, default=Path("data/cards"))
    ap.add_argument("--backgrounds-dir", type=Path, default=Path("data/backgrounds"))
    ap.add_argument(
        "--hands-dir",
        type=Path,
        default=Path("data/hands"),
        help="RGBA PNG cut-outs of thumbs/hands (optional)",
    )
    ap.add_argument("--placeholder-cards", action="store_true", help="use fake card faces")
    ap.add_argument("--aug", choices=["none", "basic", "full"], default="full")
    ap.add_argument("--min-cards", type=int, default=3)
    ap.add_argument("--max-cards", type=int, default=12)
    ap.add_argument(
        "--table-min-cards", type=int, default=2,
        help="minimum cards in a non-overlapping table_spread scene",
    )
    ap.add_argument(
        "--table-max-cards", type=int, default=8,
        help="maximum cards in a non-overlapping table_spread scene",
    )
    ap.add_argument(
        "--scene-type", choices=("all", *SCENE_TYPES), default="all",
        help="scene to generate; all makes a balanced mix of single, table_spread, hand_fan",
    )
    ap.add_argument("--no-thumb", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)

    cfg = SynthConfig(
        aug=args.aug,
        min_cards=args.min_cards,
        max_cards=args.max_cards,
        table_min_cards=args.table_min_cards,
        table_max_cards=args.table_max_cards,
        thumb_prob=0.0 if args.no_thumb else SynthConfig.thumb_prob,
    )
    if cfg.min_cards < 1 or cfg.max_cards < cfg.min_cards:
        ap.error("--min-cards/--max-cards must satisfy 1 <= min <= max")
    if cfg.table_min_cards < 2 or cfg.table_max_cards < cfg.table_min_cards:
        ap.error("--table-min-cards/--table-max-cards must satisfy 2 <= min <= max")
    backgrounds, hands = _list_images(args.backgrounds_dir), _list_images(args.hands_dir)
    print(f"backgrounds: {len(backgrounds) or 'procedural'}  hand cut-outs: {len(hands)}")
    gen_args = (load_faces(args.cards_dir, args.placeholder_cards), cfg, backgrounds, hands)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"config": asdict(cfg), "args": {k: str(v) for k, v in vars(args).items()}}
    (args.out / "config.json").write_text(json.dumps(meta, indent=2))
    scene_types = SCENE_TYPES if args.scene_type == "all" else (args.scene_type,)
    generate(
        args.out, args.n, args.val, gen_args, seed=args.seed, workers=args.workers,
        scene_types=scene_types,
    )
    print(f"done → {args.out}")


if __name__ == "__main__":
    main()
