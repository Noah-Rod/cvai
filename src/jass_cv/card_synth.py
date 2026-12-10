"""Generate labeled synthetic images with exactly one Jass card per image."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from jass_cv.cards import CARDS
from jass_cv.geometry import FACE_H, FACE_W
from jass_cv.synth import FACE_MASK, HandGenerator, SynthConfig, load_faces

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_SIZE = 512


def render_card(generator: HandGenerator, class_id: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rngg = generator.rng
    generator.rng = rng
    try:
        canvas = generator.background(OUTPUT_SIZE, OUTPUT_SIZE)
        scale = float(rng.uniform(0.48, 0.76)) * OUTPUT_SIZE / FACE_H
        width, height = FACE_W * scale, FACE_H * scale
        angle = float(rng.uniform(-35, 35))
        theta = np.deg2rad(angle)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        corners = np.float32([
            [-width / 2, -height / 2], [width / 2, -height / 2],
            [width / 2, height / 2], [-width / 2, height / 2],
        ]) @ rotation.T
        corners += np.array([OUTPUT_SIZE / 2, OUTPUT_SIZE / 2])
        corners += rng.uniform(-9, 9, corners.shape) * scale
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        fit = min(1.0, (OUTPUT_SIZE * 0.92) / max(hi[0] - lo[0], hi[1] - lo[1]))
        corners = (corners - (lo + hi) / 2) * fit + OUTPUT_SIZE / 2
        source = np.float32([[0, 0], [FACE_W, 0], [FACE_W, FACE_H], [0, FACE_H]])
        matrix = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
        warped = cv2.warpPerspective(generator.faces[class_id], matrix, (OUTPUT_SIZE, OUTPUT_SIZE))
        mask = cv2.warpPerspective(FACE_MASK, matrix, (OUTPUT_SIZE, OUTPUT_SIZE)).astype(np.float32) / 255
        shadow = cv2.GaussianBlur(mask, (0, 0), 5)
        canvas = (canvas * (1 - 0.24 * shadow[..., None])).astype(np.uint8)
        canvas = (canvas * (1 - mask[..., None]) + warped * mask[..., None]).astype(np.uint8)
        return generator.photometric(canvas)
    finally:
        generator.rng = rngg


def generate_dataset(
    cards_dir: Path,
    out: Path,
    per_card: int = 50,
    seed: int = 0,
    backgrounds_dir: Path | None = None,
    holdout_per_card: int = 20,
    extra_per_card: dict[str, int] | None = None,
) -> None:
    if per_card < 1 or holdout_per_card < 1:
        raise ValueError("training and holdout counts must be at least one per card")
    faces = load_faces(cards_dir, placeholder=False)
    backgrounds = sorted(backgrounds_dir.glob("*")) if backgrounds_dir and backgrounds_dir.is_dir() else []
    backgrounds = [p for p in backgrounds if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    cfg = SynthConfig(size=(OUTPUT_SIZE, OUTPUT_SIZE), aug="full")
    generator = HandGenerator(faces, cfg, backgrounds=backgrounds)
    for card in CARDS:
        for split, count, split_seed in (
            ("train", per_card + (extra_per_card or {}).get(card.label, 0), seed),
            ("synthetic-holdout", holdout_per_card, seed + 1_000_003),
        ):
            dest = out / split / card.label
            dest.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                image_seed = split_seed + card.class_id * 10_000 + index
                image = render_card(generator, card.class_id, image_seed)
                path = dest / f"{split}-{card.label}_{index:03d}.jpg"
                if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise OSError(f"Could not write synthetic image: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=Path, default=ROOT / "data" / "cards")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "card-classification-synthetic")
    parser.add_argument("--per-card", type=int, default=50)
    parser.add_argument("--holdout-per-card", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backgrounds", type=Path, default=ROOT / "data" / "backgrounds")
    args = parser.parse_args()
    generate_dataset(
        args.cards, args.out, args.per_card, args.seed, args.backgrounds,
        holdout_per_card=args.holdout_per_card,
    )
    print(
        f"Generated {len(CARDS) * args.per_card} training and "
        f"{len(CARDS) * args.holdout_per_card} synthetic holdout images in {args.out}"
    )


if __name__ == "__main__":
    main()
