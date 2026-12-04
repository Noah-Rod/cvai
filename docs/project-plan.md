# Project plan: 2 people × ~15 h

Deliverables: **live demo + final presentation** (research question, pipeline, results of
both experiments, failure cases, live demo).

Already in place (scaffold): API, Streamlit frontend with "which card was played", live
tool, Docker, CI, generator v1, export to 5 box variants, training and evaluation scripts.
So the hours go into **data, experiments and analysis**, not plumbing.

## Scope: synthetic training, real photos only as a test

We train **only on synthetic images** and test the models on **5–6 real photos** of fanned
hands. The real photos are never used for training; they are a pure evaluation of how far
synthetic data alone gets us.

- Ground truth for a test photo is just its card list in `data/real/test/hands.csv`, so no
  boxes need to be drawn.
- **Out of scope:** real training photos, labeling in Label Studio, the "+ 20 / + 50 real"
  runs of experiment 1. The code for them stays in the repo but isn't used.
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
tasks. Start experiment 1 by run name, because the `exp1` target also includes the real-photo
runs:

```bash
python tools/run_experiments.py exp1-corner_obb-aug_none exp1-corner_obb-aug_basic --variant corner_obb
```

(Replace `corner_obb` with the winner of experiment 2.)

## Milestones

| Milestone | Done when |
|---|---|
| M0 Scaffold | stack + pipeline run end to end with placeholder cards *(done)* |
| M1 Data v1 | 36 real card faces *(done)*, 3,000 synthetic hands, 5–6 real test photos with `hands.csv` |
| M2 Baseline | first model trained on synthetic only, evaluated on the real photos |
| M3 Experiments | both experiments run, results tables filled in |
| M4 Demo | best model in the app, presentation ready |

## Results tables (fill in)

All scores on the 5–6 real test photos (~50 cards). Report card F1 first: with so few photos,
exact-hand accuracy moves in steps of ~17 % per photo.

Experiment 2: box variant (same synthetic data, `--aug full`):

| Variant | card F1 | exact-hand acc. | exact-hand acc. (known count) | val mAP50 (synthetic) |
|---|---|---|---|---|
| full_aabb | | | | |
| full_obb | | | | |
| corner_aabb | | | | |
| corner_obb | | | | |

Experiment 1: augmentation of the synthetic data (best variant):

| Training data | card F1 | exact-hand acc. |
|---|---|---|
| synthetic, aug none | | |
| synthetic, aug basic | | |
| synthetic, aug full | | |

## Risks

| Risk | Mitigation |
|---|---|
| Synthetic images look too different from real ones → poor transfer | real backgrounds + hand cut-outs; a poor transfer is still a result: show why in the error analysis |
| Only 5–6 test photos → scores are noisy | report card F1 (~50 cards), show every test photo with its predictions, present the numbers as indicative |
| Results tuned on the test photos → too optimistic | settle generator and threshold first; say so if we change them afterwards |
| Training too slow on the laptops | GPU hub (Kaggle as fallback); local only for smoke tests |
| Corner region ambiguous for some cards | that's a finding for experiment 2; full-card variants as fallback |
