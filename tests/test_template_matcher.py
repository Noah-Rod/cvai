from pathlib import Path

import pytest
from PIL import Image, ImageOps

from jass_cv.cards import CARDS
from jass_cv.template_matcher import CardNotFoundError, TemplateMatcher


@pytest.fixture(scope="module")
def matcher():
    return TemplateMatcher(Path("data/cards"))


def test_reference_faces_match_all_36_labels(matcher):
    correct = 0
    for card in CARDS:
        image = Image.open(Path("data/cards") / f"{card.label}.png")
        prediction, similarity = matcher.predict(image)
        correct += prediction == card.label
        assert 0 <= similarity <= 1
    assert correct == 36


def test_wide_photo_with_one_card_is_localized(matcher):
    label = "rosen_ass"
    card = Image.open(Path("data/cards") / f"{label}.png").convert("RGB")
    photo = ImageOps.expand(card, border=80, fill=(24, 90, 44))

    prediction, similarity = matcher.predict(photo)

    assert prediction == label
    assert 0 <= similarity <= 1


def test_photo_without_a_card_is_rejected(matcher):
    blank = Image.new("RGB", (640, 480), (32, 90, 45))
    with pytest.raises(CardNotFoundError, match="No card boundary"):
        matcher.predict(blank)


def test_photo_with_multiple_cards_is_rejected(matcher):
    first = Image.open(Path("data/cards/rosen_ass.png")).convert("RGB")
    second = Image.open(Path("data/cards/eicheln_6.png")).convert("RGB")
    canvas = Image.new("RGB", (first.width * 2 + 180, first.height + 160), (24, 90, 44))
    canvas.paste(first, (30, 80))
    canvas.paste(second, (first.width + 120, 80))

    with pytest.raises(CardNotFoundError, match="More than one card"):
        matcher.predict(canvas)
