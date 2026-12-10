# Architecture

## Goal

The app's primary path identifies **one Jass card per photo** by matching it to the 36 reference
faces in `data/cards/`. A separate YOLO experiment uses synthetic images to study scenes with
one card, cards spread apart on a table, or a fanned hand. The detector experiment does not
replace the one-card matcher used by the API and frontend.

The project is a small **study** with an app as its demo:

> *Can a detector trained only on synthetic images recognise the cards of a real fanned
> hand, and which kind of box is best for heavily overlapping cards?*

## Decisions

| # | Topic | Decision | Why |
|---|---|---|---|
| D1 | App use case | One visible card per photo; tight crops or wider photos with one card | Direct reference matching avoids relying on a poorly performing classifier for this path |
| D2 | What we label | **Compared experimentally** (experiment 2) | Corners are readable but sometimes not enough, so the answer isn't obvious |
| D3 | Training data | **Synthetic** (own generator) + a few real photos | Labels for free, any amount; the generator is our own CV work |
| D4 | Labeling | **Label Studio, self-hosted** (`docker compose --profile label`) | Only needed for the small real set; data stays local |
| D5 | Scene model | Ultralytics YOLO11n (upright boxes) / YOLO11n-obb (rotated boxes); API defaults to `TemplateMatcher` | Keep one-card matching separate from multi-card scene experiments |
| D6 | Training compute | Same `tools/train.py` locally on Windows (CPU, slow) **or on the school GPU hub** (JupyterHub), driven by `tools/run_experiments.py`; Kaggle as fallback | No GPU in the laptops; experiments need ~8 runs; the hub has no weekly quota and needs no dataset uploads |
| D7 | Serving | OpenCV template similarity in the API; YOLO weights are used by detector tools | The app can identify a reference crop without a training checkpoint |
| D8 | Live view | OpenCV desktop tool now; in-browser live view is a stretch goal | Browser live view is nice-to-have |
| D9 | Data & weights storage | Card photos in git; generated data (`data/synth`, `data/exports`) git-ignored; weights as GitHub Release assets | Card photos are small and needed by everyone; generated data is reproducible from cards + seed |
| D10 | Deliverables | Live demo + final presentation | |

## Pipeline

```mermaid
flowchart LR
    subgraph data["Data (person A)"]
        photos["36 card photos"] --> extract["tools/extract_cards.py<br/>(outline → perspective warp)"]
        extract --> faces[("data/cards")]
        faces --> matcher["TemplateMatcher<br/>localize · rectify · compare"]
        faces --> synth["jass_cv.synth<br/>single · table spread · hand fan<br/>perspective · lighting · blur"]
        bg[("backgrounds / hand cut-outs")] --> synth
        synth --> ann[("synthetic annotations<br/>scene type · quad · corner · visibility")]
        real["real POV photos"] --> ls["Label Studio"] --> conv["labelstudio_to_annotations.py"] --> realann[("real annotations")]
        real --> csv[("test: hands.csv<br/>card list per photo")]
    end
    subgraph exp["Experiments (person B)"]
        ann --> export["jass_cv.dataset export<br/>5 box variants"]
        realann --> export
        export --> train["tools/train.py<br/>(local or GPU hub)"]
        train --> weights[("models/*.pt")]
        weights --> eval["tools/evaluate.py<br/>card P/R/F1 · exact-hand accuracy"]
        csv --> eval
    end
    subgraph app["One-card app"]
        matcher --> api["FastAPI<br/>similarity"]
        api --> fe["Streamlit<br/>single prediction"]
    end
```

## The two experiments

### Experiment 1: how well does synthetic data transfer to real photos?

Train the same model (best box variant from experiment 2, or `corner_obb` as default) on:

| Run | Training data |
|---|---|
| 1a | synthetic, `--aug none` (clean renders) |
| 1b | synthetic, `--aug basic` (brightness/contrast) |
| 1c | synthetic, `--aug full` (+ colour temperature, uneven light, blur, noise, shadows, JPEG) |
| 1d | 1c + ~20 real labeled photos |
| 1e | 1c + ~50 real labeled photos |

Optional extra factors: real background photos vs procedural backgrounds; thumb occluder on/off.

### Experiment 2: what should the box cover?

The generator knows the full geometry of every card, so all variants come from **the same
images**. Only the labels differ:

| Variant | Box | Expected trade-off |
|---|---|---|
| `full_aabb` | upright, whole card incl. hidden part | boxes of neighbouring cards overlap almost completely |
| `full_obb` | rotated, whole card | fits rotated cards, still mostly hidden |
| `visible_aabb` | upright, visible part only | honest, but odd shapes (synthetic only) |
| `corner_aabb` | upright, rank/suit corner | small, rarely hidden, but sometimes ambiguous |
| `corner_obb` | rotated, rank/suit corner | probably the best fit for a fan |

Plan for 4 runs (e.g. `full_aabb`, `full_obb`, `corner_aabb`, `corner_obb`). `visible_aabb`
is optional.

### How we measure (identical for all runs)

Different box types can't be compared with box mAP, so the main metric is
**task-level**, on **real photos only** (`tools/evaluate.py`):

- **card precision / recall / F1**: is the predicted set of cards the true hand?
- **exact-hand accuracy**: share of photos where *every* card is right
- with and without telling the model the hand size (`--known-count`)
- per-card recall and likely confusions (Under/Ober, 6–9, suits)

Box mAP on the synthetic validation split is reported as a secondary number.

## Code structure

```
src/jass_cv/
  cards.py        36 classes (single source of truth)
  geometry.py     card quad, corner region, homographies
  synth.py        balanced single / table / fan scene generator
  dataset.py      annotation format + export to the 5 YOLO variants
  detector.py     Template backend plus YOLO classifier and scene-box adapters
  hand.py         pick the hand (dedupe, top-N), diff two hands, score a hand
  api/main.py     FastAPI: /predict, /predict/annotated, /hand/diff, /classes, /health
  frontend/app.py Streamlit: hand view, "which card was played?"
tools/
  extract_cards.py            card photos → straightened faces
  corner_region_report.py     compare corner regions (distinctiveness vs visibility)
  labelstudio_to_annotations.py
  train.py                    YOLO training (local / Docker / GPU hub / Kaggle)
  run_experiments.py          all experiment runs: generate → export → train → evaluate
  evaluate.py                 task-level evaluation on real photos
  live_detect.py              live webcam dev tool
labeling/label_studio_config.xml
```

Principles that stay from the scaffold:

- The **`Detector` interface** is the only seam between model and apps.
- **`cards.py` is the only place class ids are defined**; tests check the Label Studio
  config against it.
- The **frontend only talks to the API**. The dummy detector keeps the apps runnable
  without a model.

## Known limitations / risks

- **Reference photos vs new photos**: 36/36 on the stored card crops checks template coverage,
  but does not establish accuracy on new phone photos, glare, shadows or camera angles.
- **Synthetic vs real**: real hands have curved cards, real thumbs and fingers, glare and
  motion blur. Experiment 1 measures how big this gap is; real background photos and hand
  cut-outs (`data/hands/*.png`) are the main levers.
- **Corner definition**: `CORNER_REGION` in `geometry.py` is tuned to our deck with
  `tools/corner_region_report.py` (see [dataset.md](dataset.md#corner-region)). Under, Banner
  and Ass show little that identifies them in the top-left corner.
- **Fan direction**: the generator assumes cards fanned left to right with each card on top
  of the previous one (the top-left corner stays visible). Mirror it if one of you fans the
  other way.
- **Compute**: ~8–10 training runs. Use the GPU hub for the experiments, local CPU for smoke tests.
