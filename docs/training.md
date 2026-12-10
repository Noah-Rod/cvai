# Card matching and scene training

The default one-card recognizer compares the input to the 36 reference faces in `data/cards/`.
It does not need training: it rectifies a card in the photo and ranks the reference crops by
image similarity. `make train` remains available for the optional whole-card CNN experiment.

The scene detector is a separate experiment. `make train-scenes` generates a fresh mixed dataset,
exports whole-card rotated boxes, trains YOLO, and evaluates on `data/real/test` when that labeled
set is present. It uses the single-card matcher for one-card API requests; the detector experiment
is intended for multiple cards in a scene.

Synthetic scene data is balanced across `single`, `table_spread`, and `hand_fan` separately in
train and validation. Single-card examples cycle evenly through all 36 labels. Table-spread cards
are placed in separated cells without overlap; fan scenes keep the existing hand/occlusion layout.
The scene type and exact card geometry are recorded in each `annotations.jsonl` row.

## Iterative training

Run `make train` for one round or `make train X=3` for three. Each round generates 50 synthetic
training images and 20 independent synthetic holdout images per card. The 36 original crops in
`data/cards/` are placed only in real validation, one per class. Synthetic training images vary
perspective, scale, rotation, lighting, and backgrounds. Weak classes with synthetic holdout F1
below 0.90 receive 25 additional synthetic training examples in the following round.

The trainer reports synthetic holdout top-1 accuracy, macro F1, lowest per-card F1, precision,
recall, F1 and confusion pairs. It separately reports exact-card correctness on the 36 real crops;
with one real crop per card, that set is too small to provide reliable per-card F1. A candidate is
promoted to `models/best.pt` only when its top-1 accuracy on the real crops exceeds the starting
model. A previous detection checkpoint is ignored; only a classification checkpoint can seed the
next round.

Every classifier run uses a unique dataset and score-report ID. `runs/iterative-scores/latest.json` identifies
the latest checkpoint, seed, image counts, real validation score and synthetic per-card metrics;
each run also has its own JSON file. Ultralytics training curves remain under `runs/`. Synthetic
holdout images are variations of the same source card crops, so synthetic F1 helps find weak classes
but does not guarantee performance on new cameras or capture sessions. Restart the API after
training to load promoted weights. The API uses `models/best.pt` by default; configure
`JASS_MODEL_PATH` in `.env` to use another classifier checkpoint.

## Hardware

The Docker trainer uses the NVIDIA GPU. On Windows it requires Docker Desktop's WSL 2 backend,
an NVIDIA driver with WSL support, and CUDA access in the container. `BATCH` and `WORKERS` can be
overridden, for example `make train BATCH=8 WORKERS=4`. For local CPU training, run
`uv run --extra inference python tools/iterative_train.py --device cpu` after installing the
inference extra.

## Prediction

The API accepts a tight crop or a wider photo containing one fully visible card. It returns one
best match with a `similarity` score; this score is useful for ranking but is not a calibrated
probability. The frontend shows that same score. Photos with no locatable card or multiple cards
receive an explicit error so they are not silently treated as a one-card prediction.
