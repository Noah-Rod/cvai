# Project plan: 2 people × ~15 h

Deliverables: **live demo + final presentation** (research question, pipeline, results of
both experiments, failure cases, live demo).

Already in place (scaffold): API, Streamlit frontend with "which card was played", live
tool, Docker, CI, generator v1, export to 5 box variants, training and evaluation scripts.
So the hours go into **data, experiments and analysis**, not plumbing.

## Scope: synthetic training, real photos only as a test

We train **only on synthetic images** and test the models on **8 real photos** of fanned
hands. The real photos are never used for training; they are a pure evaluation of how far
synthetic data alone gets us.

- Ground truth for a test photo is just its card list in `data/real/test/hands.csv`, so no
  boxes need to be drawn.
- **Out of scope:** real training photos, labeling in Label Studio, adding real photos to
  experiment 1. The Label Studio setup stays in the repo as an optional extension.
- **Don't tune on the test photos:** settle the generator and the confidence threshold
  before looking at the test results. If we change something after seeing them, we say so
  in the presentation.

## Tracks

- **A: Synthetic data & transfer to real photos (experiment 1)**
- **B: Box variants, evaluation & demo (experiment 2)**

| # | Task | A | B |
|---|---|---|---|
| 0 | Kickoff: walk through the repo, run the smoke pipeline on both laptops, agree on the photo protocol | 1 h | 1 h |
| 1 | Photograph the 36 cards, extract faces, tune `CORNER_REGION` *(done)* | 1.5 h | – |
| 2 | Generator realism: background photos, thumb/hand cut-outs, compare synthetic vs real side by side, fix what looks off | 3.5 h | – |
| 3 | Real test photos: 5–6 fanned hands (both people's hands, different backgrounds and light) + `hands.csv` | 0.5 h | 0.5 h |
| 4 | GPU hub set up, `tools/run_experiments.py` end to end (generate → export → train → evaluate → download) | – | 1.5 h |
| 5 | Experiment 2: train 4 box variants, evaluate on the real photos, pick the winner | – | 3 h |
| 6 | Experiment 1: aug none / basic / full with the winning variant | 3 h | – |
| 7 | Error analysis: every test photo with its predictions, confusions, which cards fail and why, effect of known hand size | 2.5 h | 2.5 h |
| 8 | Demo: best model in the app, demo script (fan → photo → play a card → photo) | 0.5 h | 3 h |
| 9 | Presentation: slides, results tables/plots, rehearsal | 2.5 h | 3.5 h |
| | **Total** | **15 h** | **15 h** |

Training runs: 4 (exp. 2) + 2 (exp. 1, "aug full" is the exp. 2 run) = **6 runs**, each
~30–60 min on the GPU hub (estimate). Start them early and let them run while you do other
tasks (commands in [training.md](training.md#experiment-runs-on-the-gpu-hub)).

## Milestones

| Milestone | Done when |
|---|---|
| M0 Scaffold | stack + pipeline run end to end with placeholder cards *(done)* |
| M1 Data v1 | 36 real card faces *(done)*, 3,000 synthetic hands, 5–6 real test photos with `hands.csv` |
| M2 Baseline | first model trained on synthetic only, evaluated on the real photos *(done)* |
| M3 Experiments | both experiments run, results tables filled in *(done)* |
| M4 Demo | best model in the app, presentation ready |

## Results

All scores on the 8 real test photos in `data/real/test` (65 cards), with `--imgsz 640`.
Report card F1 first: with 8 photos, exact-hand accuracy moves in steps of 12.5 % per photo.
"Known count" means the evaluation is told how many cards the hand has (`--known-count`).

Experiment 2: box variant (same synthetic data, generator v1, `--aug full`):

| Variant | card P | card R | card F1 | card F1 (known count) | exact-hand acc. | exact-hand acc. (known count) | val mAP50 (synthetic) |
|---|---|---|---|---|---|---|---|
| full_aabb | 0.735 | 0.769 | 0.752 | 0.723 | 0.125 | 0.125 | 0.988 |
| full_obb | 0.616 | 0.692 | 0.652 | 0.661 | 0.000 | 0.125 | 0.934 |
| **corner_aabb** | **0.898** | 0.677 | **0.772** | **0.797** | 0.000 | 0.000 | 0.994 |
| corner_obb | 0.774 | 0.631 | 0.695 | 0.667 | 0.000 | 0.000 | 0.982 |

`corner_aabb` wins on card F1 and has by far the fewest wrong guesses. Axis-aligned boxes beat
oriented ones for both the full card and the corner.

Experiment 1: augmentation of the synthetic data (`corner_aabb`, generator v1):

| Training data | card F1 | card F1 (known count) | exact-hand acc. | exact-hand acc. (known count) | val mAP50 (synthetic) |
|---|---|---|---|---|---|
| synthetic, aug none | 0.511 | 0.517 | 0.000 | 0.000 | 0.996 |
| synthetic, aug basic | 0.653 | 0.672 | 0.000 | 0.125 | 0.996 |
| synthetic, aug full | 0.772 | 0.797 | 0.000 | 0.000 | 0.994 |

Each step of augmentation adds 0.12–0.14 card F1 on the real photos, while the synthetic
validation score stays at 0.99+. The synthetic score says nothing about how well a model
transfers to real photos.

### Generator v2 (changed after seeing the test results)

The `corner_aabb` misses were mostly in the photos with glare and in the close-up, so we added
glare and close-ups to the generator (v2, see `docs/dataset.md`). **This was designed after
looking at the test misses**, so part of the gain can be tuning to these 8 photos.

| Generator | card P | card R | card F1 | card F1 (known count) | exact-hand acc. | exact-hand acc. (known count) | val mAP50 (synthetic) |
|---|---|---|---|---|---|---|---|
| v1 (`exp2-corner_aabb`) | 0.898 | 0.677 | 0.772 | 0.797 | 0.000 | 0.000 | 0.994 |
| **v2 (`gen2-corner_aabb`)** | **0.911** | **0.785** | **0.843** | **0.835** | **0.125** | **0.250** | 0.978 |

Missed cards per photo (`corner_aabb`, without known count):

| Photo | v1 | v2 | Still missed with v2 |
|---|---|---|---|
| IMG_4859 | 3 | 2 | schellen_6, schellen_8 |
| IMG_4860 | 4 | 3 | rosen_ass, rosen_koenig, rosen_under |
| IMG_4861 | 5 | 4 | rosen_6, rosen_8, rosen_ass, rosen_banner |
| IMG_4862 | 5 | 3 | eicheln_koenig, eicheln_ober, eicheln_under |
| IMG_4863 | 1 | 0 | |
| IMG_4864 | 1 | 0 | |
| IMG_4865 | 1 | 1 | schellen_6 |
| IMG_4866 | 1 | 1 | eicheln_9 |
| **Total** | **21** | **14** | |

v2 finds one or two more cards in six of the eight photos. The four hard photos (4859–4862)
still hold 12 of the 14 misses. `schellen_6` is missed in two photos and turns up in the
confusions of five runs (as `schellen_ober`, `schilten_ober` or `schellen_ass`).

## Risks

| Risk | Mitigation |
|---|---|
| Synthetic images look too different from real ones → poor transfer | real backgrounds + hand cut-outs; a poor transfer is still a result: show why in the error analysis |
| Only 8 test photos → scores are noisy | report card F1 (65 cards), show every test photo with its predictions, present the numbers as indicative |
| Results tuned on the test photos → too optimistic | settle generator and threshold first; say so if we change them afterwards |
| Training too slow on the laptops | GPU hub (Kaggle as fallback); local only for smoke tests |
| Corner region ambiguous for some cards | that's a finding for experiment 2; full-card variants as fallback |
