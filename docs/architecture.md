# Architecture

## Goal

Recognise the cards of a **fanned Jass hand, photographed from the player's own point of
view**. The hand holds a variable number of cards (e.g. 9 in Schieber, 12 in three-player
Jass, fewer after playing). A photo taken after each card is played tells which card
it was.

The project is a small **study** with an app as its demo:

> *Can a detector trained only on synthetic images recognise the cards of a real fanned
> hand, and which kind of box is best for heavily overlapping cards?*

## Decisions

| # | Topic | Decision | Why |
|---|---|---|---|
| D1 | Use case | Fanned hand, own POV, variable hand size | One focused, hard CV problem (overlap, rotation, cards that look alike) |
| D2 | What we label | **Compared experimentally** (experiment 2) | Corners are readable but sometimes not enough, so the answer isn't obvious |
| D3 | Training data | **Synthetic only** (own generator); 5–6 real photos as the test set | Labels for free, any amount; the generator is our own CV work; the real photos measure how far synthetic data alone gets us |
| D4 | Labeling | **No boxes on real photos**: the test set is a card list per photo (`hands.csv`) | The evaluation is task-level, so a card list is enough. Label Studio (`docker compose --profile label`) stays as an optional extension for real training photos |
| D5 | Model | Ultralytics YOLO11n (upright boxes) / YOLO11n-obb (rotated boxes) | Fast path, both box types, same code; AGPL is fine for a course project |
| D6 | Training compute | Same `tools/train.py` locally on Windows (CPU, slow) **or on the school GPU hub** (JupyterHub), driven by `tools/run_experiments.py`; Kaggle as fallback | No GPU in the laptops; experiments need ~6 runs; the hub has no weekly quota and needs no dataset uploads |
| D7 | Serving | PyTorch inside the API, local only | No deployment, so image size doesn't matter |
| D8 | Live view | In the browser: the app's *Live camera* tab (custom Streamlit component). The browser owns the camera and sends one JPEG frame at a time; the frontend asks the API and the boxes are drawn over the video. `live_detect.py` (OpenCV window) stays as a dev tool | Works with `make start`, since Docker Desktop can't pass a webcam into a container; any camera the browser sees; the frontend still only talks to the API |
| D9 | Data & weights storage | Card photos in git; generated data (`data/synth`, `data/exports`) git-ignored; weights as GitHub Release assets | Card photos are small and needed by everyone; generated data is reproducible from cards + seed |
| D10 | Deliverables | Live demo + final presentation | |

## Pipeline

```mermaid
flowchart LR
    subgraph data["Data (person A)"]
        photos["36 card photos"] --> extract["tools/extract_cards.py<br/>(outline → perspective warp)"]
        extract --> faces[("data/cards")]
        faces --> synth["jass_cv.synth<br/>fan layout · occlusion · thumb<br/>lighting · blur · noise"]
        bg[("backgrounds / hand cut-outs")] --> synth
        synth --> ann[("synthetic annotations<br/>quad · corner · visibility")]
        real["5–6 real POV photos"] --> csv[("test: hands.csv<br/>card list per photo")]
    end
    subgraph exp["Experiments (person B)"]
        ann --> export["jass_cv.dataset export<br/>5 box variants"]
        export --> train["tools/train.py<br/>(local or GPU hub)"]
        train --> weights[("models/*.pt")]
        weights --> eval["tools/evaluate.py<br/>card P/R/F1 · exact-hand accuracy"]
        csv --> eval
    end
    subgraph app["Demo"]
        weights --> api["FastAPI"]
        api --> fe["Streamlit<br/>photo · live camera<br/>hand · played card"]
        api --> live["live_detect.py"]
    end
```

## The two experiments

### Experiment 1: how well does synthetic data transfer to real photos?

Train the same model (best box variant from experiment 2, or `corner_obb` as default) on
synthetic data with three levels of augmentation and test it on the real photos:

| Run | Training data |
|---|---|
| 1a | synthetic, `--aug none` (clean renders) |
| 1b | synthetic, `--aug basic` (brightness/contrast) |
| 1c | synthetic, `--aug full` (+ colour temperature, uneven light, blur, noise, shadows, JPEG) |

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

The real test set is small (5–6 photos, ~50 cards), so the scores are indicative: card F1 is
the main number, and every test photo is shown with its predictions in the error analysis.

## Code structure

```
src/jass_cv/
  cards.py        36 classes (single source of truth)
  geometry.py     card quad, corner region, homographies
  synth.py        synthetic fanned-hand generator
  dataset.py      annotation format + export to the 5 YOLO variants
  detector.py     Detector interface: YoloDetector (upright + rotated), DummyDetector
  hand.py         pick the hand (dedupe, top-N), vote over video frames, diff and score hands
  api/main.py     FastAPI: /predict, /predict/annotated, /hand/diff, /classes, /health
  frontend/app.py Streamlit: photo / snapshot / live camera, "which card was played?"
  frontend/live.py            live camera: frame → API → boxes, hand voted over frames
  frontend/live_camera.py/.js browser camera component (st.components.v2)
tools/
  extract_cards.py            card photos → straightened faces
  corner_region_report.py     compare corner regions (distinctiveness vs visibility)
  labelstudio_to_annotations.py  Label Studio JSON export → annotations.jsonl (+ previews)
  label_hands.py              Streamlit page: tick the cards per test photo → hands.csv
  compare_synth_real.py       synthetic vs real: contact sheet + image statistics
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

- **Synthetic vs real**: real hands have curved cards, real thumbs and fingers, glare and
  motion blur. Experiment 1 measures how big this gap is; real background photos and hand
  cut-outs (`data/hands/*.png`) are the main levers.
- **Corner definition**: `CORNER_REGION` in `geometry.py` is tuned to our deck with
  `tools/corner_region_report.py` (see [dataset.md](dataset.md#corner-region)). Under, Banner
  and Ass show little that identifies them in the top-left corner.
- **Fan direction**: the generator assumes cards fanned left to right with each card on top
  of the previous one (the top-left corner stays visible). Mirror it if one of you fans the
  other way.
- **Compute**: ~6 training runs. Use the GPU hub for the experiments, local CPU for smoke tests.
