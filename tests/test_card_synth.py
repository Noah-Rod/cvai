from pathlib import Path

import cv2
from PIL import Image, ImageChops

from jass_cv.card_synth import generate_dataset
from jass_cv.cards import CARDS
from jass_cv.synth import load_faces, placeholder_face


def test_generates_distinct_single_card_train_and_holdout_splits(tmp_path: Path):
    cards_dir = tmp_path / "cards"
    cards_dir.mkdir()
    for card in CARDS:
        assert cv2.imwrite(str(cards_dir / f"{card.label}.png"), placeholder_face(card))

    out = tmp_path / "dataset"
    generate_dataset(cards_dir, out, per_card=2, seed=7, holdout_per_card=1)

    train_files = list((out / "train").glob("*/*.jpg"))
    holdout_files = list((out / "synthetic-holdout").glob("*/*.jpg"))
    assert len(train_files) == len(CARDS) * 2
    assert len(holdout_files) == len(CARDS)
    assert all(len(list((out / "train" / card.label).glob("*.jpg"))) == 2 for card in CARDS)
    assert all(len(list((out / "synthetic-holdout" / card.label).glob("*.jpg"))) == 1 for card in CARDS)
    assert not (out / "val").exists()
    assert {path.name for path in train_files}.isdisjoint({path.name for path in holdout_files})
    originals = load_faces(cards_dir, placeholder=False)
    for card in CARDS:
        synthetic = Image.open(out / "train" / card.label / f"train-{card.label}_000.jpg").convert("RGB")
        original = Image.fromarray(cv2.cvtColor(originals[card.class_id], cv2.COLOR_BGR2RGB))
        assert synthetic.size == (512, 512)
        assert ImageChops.difference(synthetic.resize(original.size), original).getbbox()
