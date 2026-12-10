import json

import cv2
import numpy as np
import pytest

from jass_cv.dataset import VARIANTS, export, label_lines, read_annotations
from jass_cv.geometry import corner_quad_from_card_quad, corner_rect
from jass_cv.synth import HandGenerator, SynthConfig, _shift, generate, load_faces


@pytest.fixture(scope="module")
def synth_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    # no close-ups: the checks below assume the whole fan is inside the image
    cfg = SynthConfig(size=(320, 240), closeup_prob=0.0)
    gen_args = (load_faces(None, placeholder=True), cfg, [], [])
    generate(out, n=6, val_fraction=0.34, gen_args=gen_args, seed=1)
    return out


def test_output_independent_of_workers(tmp_path):
    gen_args = (load_faces(None, placeholder=True), SynthConfig(size=(160, 120)), [], [])
    generate(tmp_path / "a", n=4, val_fraction=0.5, gen_args=gen_args, seed=3, workers=1)
    generate(tmp_path / "b", n=4, val_fraction=0.5, gen_args=gen_args, seed=3, workers=2)
    for split in ("train", "val"):
        a = (tmp_path / "a" / split / "annotations.jsonl").read_text()
        assert a == (tmp_path / "b" / split / "annotations.jsonl").read_text()


def test_generator_writes_consistent_annotations(synth_dir):
    records = list(read_annotations(synth_dir / "train")) + list(
        read_annotations(synth_dir / "val")
    )
    assert len(records) == 6
    for r in records:
        assert (synth_dir / "train" / r["file"]).exists() or (
            synth_dir / "val" / r["file"]
        ).exists()
        assert 3 <= len(r["cards"]) <= 12
        assert len({c["class_id"] for c in r["cards"]}) == len(r["cards"])  # no duplicate cards
        for c in r["cards"]:
            assert 0 <= c["visible"] <= 1 and 0 <= c["corner_visible"] <= 1
            quad = np.array(c["quad"])
            assert quad.shape == (4, 2)
            assert (quad >= -1).all() and (quad[:, 0] <= r["width"] + 1).all()
        # the top card of the fan is drawn last, so most of it is visible
        assert max(r["cards"], key=lambda c: c["layer"])["visible"] > 0.5


def test_corner_quad_derivable_from_card_quad(synth_dir):
    card = next(read_annotations(synth_dir / "train"))["cards"][0]
    np.testing.assert_allclose(
        corner_quad_from_card_quad(card["quad"]), card["corner_quad"], atol=0.5
    )
    assert corner_rect().shape == (4, 2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_export_variants(synth_dir, tmp_path, variant):
    yaml_path = export(
        tmp_path / variant, variant, {"train": [synth_dir / "train"], "val": [synth_dir / "val"]}
    )
    assert "names:" in yaml_path.read_text()
    labels = list((tmp_path / variant / "labels" / "train").glob("*.txt"))
    assert len(labels) == 4
    n_values = 9 if variant.endswith("obb") else 5
    for f in labels:
        for line in f.read_text().splitlines():
            values = line.split()
            assert len(values) == n_values
            assert 0 <= int(values[0]) < 36
            assert all(0 <= float(v) <= 1 for v in values[1:])
    stats = json.loads((tmp_path / variant / "export.json").read_text())["stats"]
    assert stats["train"]["boxes"] > 0


def test_label_lines_filters_hidden_corners():
    record = {
        "width": 100,
        "height": 100,
        "cards": [
            {
                "class_id": 0,
                "quad": [[10, 10], [40, 10], [40, 60], [10, 60]],
                "corner_visible": 0.1,
            },
            {
                "class_id": 1,
                "quad": [[50, 10], [80, 10], [80, 60], [50, 60]],
            },  # real label: no ratios
        ],
    }
    assert [ln.split()[0] for ln in label_lines(record, "corner_aabb")] == ["1"]
    assert len(label_lines(record, "full_obb")) == 2


def _inside_fraction(quad, w: int, h: int) -> float:
    """Share of a polygon's area that lies inside a w x h image (rasterised with a margin)."""
    pad = 2 * max(w, h)
    canvas = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.fillConvexPoly(canvas, np.round(np.asarray(quad) + pad).astype(np.int32), 1)
    return canvas[pad : pad + h, pad : pad + w].sum() / max(1, canvas.sum())


def test_closeup_cards_cut_off_by_the_edge_count_as_partly_visible():
    cfg = SynthConfig(
        size=(320, 240), closeup_prob=1.0, closeup_overflow=(0.15, 0.15), thumb_prob=0.0
    )
    gen = HandGenerator(load_faces(None, placeholder=True), cfg, seed=5)
    cut = []
    for _ in range(8):
        img, cards = gen.sample()
        h, w = img.shape[:2]
        for c in cards:
            inside = _inside_fraction(c["corner_quad"], w, h)
            if inside < 0.95:
                cut.append((c["corner_visible"], inside))
    assert cut, "close-ups should cut some corners off at the image edge"
    # a corner can't be more visible than the part of it that is in the image
    assert all(visible <= inside + 0.03 for visible, inside in cut)


def test_shadow_shift_does_not_wrap_round():
    img = np.zeros((6, 6), np.float32)
    img[-1, :] = 1  # e.g. the shadow of a card cut off at the bottom edge
    shifted = _shift(img, 2)
    assert shifted[:2].sum() == 0 and shifted[:, :2].sum() == 0  # np.roll would put it on top
    np.testing.assert_array_equal(_shift(img, 0), img)


def test_glare_only_lightens_cards():
    gen = HandGenerator(load_faces(None, placeholder=True), SynthConfig(), seed=2)
    f = np.full((60, 80, 3), 100, np.float32)
    cards = np.zeros((60, 80), bool)
    cards[:, :40] = True
    out = gen.glare(f, cards)
    np.testing.assert_allclose(out[:, 46:], 100, atol=1e-3)  # off the cards (beyond the blur)
    assert out[:, :40].max() > 120 and out.min() >= 100 - 1e-3
