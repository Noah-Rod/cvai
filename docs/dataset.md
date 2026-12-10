# Data

Three kinds of data. Card photos are in git; generated data (`data/synth/`, `data/exports/`) is
git-ignored (see `data/README.md`).

| Data | Used for | Effort |
|---|---|---|
| 36 card faces (`data/cards/`) | input of the generator | 36 photos + 1 command |
| Synthetic hands (`data/synth/`) | training + validation | generated |
| Real POV photos (`data/real/test/`) | **test only** (all experiments), 5–6 photos | photos + card list |

## Classes

36 classes = 4 suits × 9 ranks, ids fixed in `src/jass_cv/cards.py`:

| id | label | | id | label | | id | label | | id | label |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | eicheln_6 | | 9 | schilten_6 | | 18 | rosen_6 | | 27 | schellen_6 |
| 1 | eicheln_7 | | 10 | schilten_7 | | 19 | rosen_7 | | 28 | schellen_7 |
| 2 | eicheln_8 | | 11 | schilten_8 | | 20 | rosen_8 | | 29 | schellen_8 |
| 3 | eicheln_9 | | 12 | schilten_9 | | 21 | rosen_9 | | 30 | schellen_9 |
| 4 | eicheln_banner | | 13 | schilten_banner | | 22 | rosen_banner | | 31 | schellen_banner |
| 5 | eicheln_under | | 14 | schilten_under | | 23 | rosen_under | | 32 | schellen_under |
| 6 | eicheln_ober | | 15 | schilten_ober | | 24 | rosen_ober | | 33 | schellen_ober |
| 7 | eicheln_koenig | | 16 | schilten_koenig | | 25 | rosen_koenig | | 34 | schellen_koenig |
| 8 | eicheln_ass | | 17 | schilten_ass | | 26 | rosen_ass | | 35 | schellen_ass |

## 1. Card faces

1. Photograph each card **upright**, from straight above, on a dark, plain background, with
   no glare. Name each JPEG `image_<suit><rank>.jpg`. Suit codes: `E` = Eicheln, `S` =
   Schilten, `R` = Rosen, `G` = Schellen. Rank codes: `6`, `7`, `8`, `9`, `B` = Banner,
   `U` = Under, `O` = Ober, `K` = König, `A` = Ass. For example, `image_SU.jpg` is
   Schellen Under and `image_EA.jpg` is Eicheln Ass. The extractor writes standard label
   names such as `data/cards/schellen_under.png`. Keep the photos in `data/raw-cards/`.
2. `uv run --extra synth python tools/extract_cards.py --input data/raw-cards --out data/cards`
3. Open `data/cards/_overview.jpg`. Every card should be straight and upright. The red box
   should cover rank + suit symbol in the corner; if it doesn't, adjust `CORNER_REGION` (and
   the card ratio `FACE_W/FACE_H`) in `src/jass_cv/geometry.py`.

### Corner region

`CORNER_REGION = (0.0, 0.0, 0.20, 0.42)` (fractions of the face) was picked with

```bash
uv run --extra synth python tools/corner_region_report.py --n 300
```

which measures two things per candidate box: how far each card's corner crop is from the
closest other card's (RMS pixel distance, higher = easier to tell apart) and how many corners
stay at least 60 % visible in synthetic fans (the threshold the `corner_*` exports use).
Excerpt (300 synthetic hands, real faces):

| Box (w × h) | closest pair | mean nearest-neighbour | corners visible |
|---|---|---|---|
| 0.24 × 0.24 (old default) | 0.036 Eicheln Under ~ Schilten Under | 0.087 | 84.6 % |
| 0.20 × 0.36 | 0.044 Eicheln Under ~ Rosen Under | 0.088 | 89.4 % |
| **0.20 × 0.42 (chosen)** | 0.050 Eicheln Under ~ Rosen Under | 0.089 | 87.6 % |
| 0.24 × 0.42 | 0.055 Schellen 8 ~ Schellen 9 | 0.094 | 76.7 % |
| 0.30 × 0.36 | 0.051 Schellen 8 ~ Schellen 9 | 0.095 | 63.8 % |

Width is expensive: each card in a fan covers the right side of the card below it, so a
wider box is hidden much sooner. Height is cheap and adds the suit symbol below the index.
The chosen box beats the old default on both measures
([before/after on synthetic hands](img/corner-before-after.jpg): green = corner ≥ 60 % visible,
red = dropped from the corner labels). The price: upright boxes
(`corner_aabb`) of neighbouring cards overlap more (mean IoU 0.20 → 0.30). That does not hurt
detection, because non-maximum suppression is per class and two cards in a hand never share a
class.

Expected weak spots of the corner variants (worth a slide in experiment 2):
- **Under**: the corner shows "UN…" and, on Eicheln/Rosen Under, almost nothing of the suit.
- **Banner**: "10" plus part of the banner; the suit symbol is often only partly inside.
- **Ass**: no rank index at all, only ornament.
- **Schellen 8 vs 9** (and other neighbouring numbers): only the index digit differs.

Optional but valuable for realism:

- `data/backgrounds/`: 50–200 photos of what's behind a hand in POV (tables, floors, laps,
  rooms). Your own phone photos are best.
- `data/hands/`: a few RGBA PNG cut-outs of thumbs/hands (e.g. cut out with any
  background-removal tool). Used as occluders instead of the default skin-coloured ellipse.

## 2. Synthetic hands

```bash
uv run --extra synth python -m jass_cv.synth --out data/synth/v1 --n 3000 --aug full
# smoke test without card photos:
uv run --extra synth python -m jass_cv.synth --out data/synth/smoke --n 50 --placeholder-cards
```

Each image has 3–12 cards (`--min-cards/--max-cards`) fanned around a pivot, a random
rotation, perspective, a thumb, and photometric augmentation (`--aug none|basic|full`).
`--seed` makes it reproducible; `--workers` parallelises it (default: all cores but one).

`--gen` picks the generator version (default `v2`), so an experiment keeps the data it
started with:

| Version | What changed | Used by |
|---|---|---|
| `v1` | fan always fully inside the image, card height 0.35–0.8 of the short side | exp1, exp2 |
| `v2` | also small cards (from 0.2), close-ups (20 %: big cards, the fan runs past the edge), glare on the cards (35 % of `--aug full`) | `gen2` |

v2 came after the first real test photos: most misses were cards washed out by glare and a
close-up. Because those photos motivated it, say so when reporting `gen2` results.
`--gen v1` reproduces the v1 images exactly.

Every card in `annotations.jsonl` has:

| Field | Meaning |
|---|---|
| `quad` | 4 corners of the full card (TL, TR, BR, BL as printed), also where hidden |
| `corner_quad` | the rank/suit corner region |
| `visible` | fraction of the card that is visible |
| `corner_visible` | fraction of the corner that is visible |
| `visible_bbox` | upright box of the visible pixels |
| `layer` | 0 = bottom of the fan |

**Look at the images before training** (open a few in `data/synth/v1/train/images`). Do they
look like your real photos? That's the main lever for experiment 1.

## 3. Export to YOLO (one dataset per box variant)

```bash
uv run --extra synth python -m jass_cv.dataset export --variant corner_obb \
    --train data/synth/v1/train --val data/synth/v1/val --out data/exports/v1-corner_obb
```

Variants: `full_aabb`, `full_obb`, `visible_aabb`, `corner_aabb`, `corner_obb` (see
[architecture.md](architecture.md#experiment-2-what-should-the-box-cover)). Cards whose
corner is less than 60 % visible get no corner box (`--min-corner-visible`). Cards that are
almost fully hidden (< 5 % visible) get no box at all (`--min-visible`).
Images are hard-linked, not copied, so the five exports cost almost no disk space.

## 4. Real test photos

We train on synthetic data only. The real photos are a small test set (**5–6 photos**) that
shows how far the synthetic training gets us; they are never used for training.

### Capture protocol

- **Own POV**: hold the fan as you would in a game; phone at eye position.
- With so few photos, make each one different: number of cards (3–12), which cards, fan
  width, lighting (daylight, lamp, evening), background, both of your hands.
- **Don't tune on them**: settle the generator and the confidence threshold before looking at
  the test results, or say in the presentation that you tuned afterwards.

### Test set: just write down the cards

The evaluation only needs to know *which cards are in the hand*, not boxes:

```
data/real/test/images/IMG_0001.jpg ...
data/real/test/hands.csv
  file,cards
  IMG_0001.jpg,rosen_ass rosen_6 eicheln_under schellen_koenig schilten_9
```

Don't type it: tick the cards per photo in a small page that writes `hands.csv` for you.

```bash
uv run --extra frontend streamlit run tools/label_hands.py -- --images data/real/test/images
```

Every click is saved. **Copy previous photo** starts from the previous photo's cards, so in a
"photo → play a card → photo" sequence you only untick the played card, and the page shows
which card was played since the previous photo (a quick check that you didn't mistype).

Tips: lay the hand on the table and take a top-down photo for reference, then fan it and take
the POV photo. On an iPhone set *Settings → Camera → Formats → Most Compatible* so photos are
JPEG, not HEIC.

### Table photos (not used yet)

`data/real/table/images/` holds 6 top-down photos of cards lying on a table (dark table and
marble), with the cards in each photo in `data/real/table/cards.csv` (same format as
`hands.csv`). They are not a POV hand, so no tool or experiment reads them yet. Three photos
show the same 17 cards (4869 is rearranged); together the photos cover 33 of the 36 cards
(Eicheln 7, Eicheln Under and Schilten Under are missing). To check the labels:

```bash
uv run --extra frontend streamlit run tools/label_hands.py -- --images data/real/table/images --hands data/real/table/cards.csv
```

### Optional extension: real training photos with Label Studio

Not part of the plan. If there is time left, real photos with boxes can be added to the
synthetic training data (repeat `--train`: `--train data/synth/v1/train --train
data/real/train`). They need their own photos, never the test photos.

```bash
docker compose --profile label up -d labelstudio      # http://localhost:8080
```

1. Create a project and paste `labeling/label_studio_config.xml` under
   *Settings → Labeling Interface → Code*.
2. Import the photos as they come from the phone (no need to rotate them: the converter
   applies the EXIF orientation, like Label Studio does when it shows them).
3. For each card, click the 4 corners **top-left, top-right, bottom-right, bottom-left as
   printed on the card**, including estimated hidden corners. Choose the card label.
4. Export as **JSON** (not JSON-MIN), then:

```bash
uv run --extra synth python tools/labelstudio_to_annotations.py \
    --export export.json --images photos/real/train --out data/real/train \
    --preview data/real/train-preview
```

Open a few images in `data/real/train-preview/`: every card outline is drawn in its suit
colour, the corner box in white and a dot on the corner you clicked first (it must be the
card's printed top-left corner). Photos are written upright to `data/real/train/images/`.

The corner box is computed from the outline, so these photos work for every box variant
except `visible_aabb`. The converter is tested against an export built like Label Studio's
(`tests/test_labelstudio.py`: upload prefixes, local-storage paths, sideways phone photos,
cancelled annotations); do the preview check on your first real export anyway.

### Realism check: synthetic vs real

Once you have some real photos, compare them with the synthetic hands:

```bash
uv run --extra synth python tools/compare_synth_real.py \
    --real data/real/test/images --synth data/synth/v1-aug_full --out runs/compare
```

`runs/compare/sheet.jpg` puts both side by side; `runs/compare/report.md` compares
brightness, contrast, saturation, sharpness and colour cast and says what to change in the
augmentation (`HandGenerator.photometric` in `src/jass_cv/synth.py`) where the real photos
fall outside the middle 80 % of the synthetic ones. Backgrounds, thumbs and fan shape aren't
measured; judge those on the sheet.
