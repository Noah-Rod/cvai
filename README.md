# jass-cv: identify Jass cards in photos

Match a photo containing one Swiss German Jass card to one of 36 reference faces, and train a
separate detector experiment for synthetic single cards, table spreads, and fanned hands.

Course project (CV/AI, 2 people × ~15 h) built as a small study:

> *Can a detector trained only on synthetic images recognise the cards of a real fanned
> hand, and which kind of box is best for heavily overlapping cards?*

| Part | What | Where |
|---|---|---|
| **Synthetic data generator** | balanced single cards, non-overlapping table spreads, and fanned hands; exact labels for free | `src/jass_cv/synth.py` |
| **Dataset export** | 5 box variants from the same images (whole card / visible part / corner, upright / rotated) | `src/jass_cv/dataset.py` |
| **Training & evaluation** | YOLO11 (upright + rotated boxes); task-level evaluation on real photos | `tools/train.py`, `tools/evaluate.py` |
| **Prediction API** | FastAPI: `/predict`, `/predict/annotated`, `/hand/diff` | `src/jass_cv/api/` |
| **Frontend** | Streamlit: photo/snapshot → hand, "played since last photo" | `src/jass_cv/frontend/` |
| **Live-feed dev tool** | OpenCV window on webcam/video, local model or via the API | `tools/live_detect.py` |
| **Labeling** | Label Studio (self-hosted) for the real photos | `labeling/`, compose profile `label` |

**Status:** the default API matches one card against the 36 reference faces in `data/cards/`.
The detector training experiment is separate and can be run with `make train-scenes`.

## Quickstart: app (Docker Desktop)

```bash
make start
```

Frontend <http://localhost:8501> · API docs <http://localhost:8000/docs>

Stop the app with `make stop`. Other useful commands are `make status`, `make logs`, and
`make restart`. Docker Compose reads `.env` when present; all environment variables are
optional. The Makefile requires GNU Make and Docker Compose.

Run `make train` (one round) or `make train X=3` to train the optional single-card classifier. Each round
generates 50 synthetic training and 20 synthetic holdout images per class; the 36 `data/cards/`
crops are real validation only. Reports include synthetic per-card F1 and separately show real-crop
accuracy. Weak synthetic classes get 25 more training examples in the next round. Synthetic scores
are useful for finding confusions but do not guarantee accuracy on new camera photos. Training
uses an NVIDIA GPU. Restart the API after training to load promoted weights.

Run `make train-scenes` to train the YOLO scene detector on the balanced three-scene synthetic
dataset. This experiment uses `data/real/test` for evaluation when its labels are present; it does
not replace the default one-card template matcher.

To use a trained model, set `JASS_MODEL_PATH=models/<name>.pt` in `.env` and run
`docker compose restart api`.

## Quickstart: data & training (Windows / Linux / macOS, with uv)

```bash
make train
```

Live webcam (runs on the host, not in Docker):

```bash
uv run --extra live python tools/live_detect.py --weights models/smoke.pt
uv run --extra live python tools/live_detect.py --api http://localhost:8000
```

Keys: `q` quit · `s` save frame to `captures/` · `p` pause · `+`/`-` confidence.

## Development

```bash
uv run --extra dev pytest -q
uv run --extra dev ruff check src tools tests
uv run --extra dev ruff format src tools tests
docker compose watch          # hot reload of src/ into the containers
```

## Docs

- [Architecture, decisions & experiments](docs/architecture.md)
- [Data: card faces, synthetic scenes, real photos, labeling](docs/dataset.md)
- [Training on a laptop, the GPU hub or Kaggle](docs/training.md)
- [API reference](docs/api.md)
- [Project plan, 2 × 15 h](docs/project-plan.md)
