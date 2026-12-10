"""Train a one-card classifier with synthetic holdout and real-crop evaluation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from jass_cv.card_synth import generate_dataset
from jass_cv.cards import CARDS

ROOT = Path(__file__).resolve().parents[1]
CARDS_DIR = ROOT / "data" / "cards"
DATASET_ROOT = ROOT / "data" / "card-classification-runs"
BEST = ROOT / "models" / "best.pt"
SCORES = ROOT / "runs" / "iterative-scores"
EPOCHS = 50
IMGSZ = 224
TRAIN_PER_CARD = 50
HOLDOUT_PER_CARD = 20
TARGET_F1 = 0.90
TARGETED_EXTRA = 25


def available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def prepare_dataset(run_id: str, seed: int, extra_by_card: dict[str, int]) -> Path:
    """Create distinct synthetic train/holdout splits and a real-crop validation split."""
    missing = [card.label for card in CARDS if not (CARDS_DIR / f"{card.label}.png").is_file()]
    if missing:
        raise SystemExit(f"Missing card crops in {CARDS_DIR}: {', '.join(missing)}")
    data = DATASET_ROOT / run_id
    generate_dataset(
        CARDS_DIR, data, per_card=TRAIN_PER_CARD, seed=seed,
        backgrounds_dir=ROOT / "data" / "backgrounds",
        holdout_per_card=HOLDOUT_PER_CARD, extra_per_card=extra_by_card,
    )
    for card in CARDS:
        dest = data / "val" / card.label
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CARDS_DIR / f"{card.label}.png", dest / f"{card.label}.png")
        train_count = len(list((data / "train" / card.label).glob("*.jpg")))
        holdout_count = len(list((data / "synthetic-holdout" / card.label).glob("*.jpg")))
        if train_count != TRAIN_PER_CARD + extra_by_card.get(card.label, 0):
            raise RuntimeError(f"Unexpected synthetic training count for {card.label}: {train_count}")
        if holdout_count != HOLDOUT_PER_CARD:
            raise RuntimeError(f"Unexpected synthetic holdout count for {card.label}: {holdout_count}")
    return data


def evaluate(model, data: Path, split: str, device: str, *, class_f1: bool) -> dict:
    """Evaluate a classifier and return top-1 and one-vs-rest metrics for each class."""
    paths = sorted((data / split).glob("*/*"))
    paths = [path for path in paths if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    if not paths:
        raise RuntimeError(f"No images found in {data / split}")
    results = model.predict(
        [str(path) for path in paths], imgsz=IMGSZ, device=device, batch=64, verbose=False
    )
    names = model.names
    pairs = [(path.parent.name, str(names[int(result.probs.top1)]))
             for path, result in zip(paths, results, strict=True)]
    per_card = {}
    if class_f1:
        for card in CARDS:
            tp = sum(actual == card.label and predicted == card.label for actual, predicted in pairs)
            fp = sum(actual != card.label and predicted == card.label for actual, predicted in pairs)
            fn = sum(actual == card.label and predicted != card.label for actual, predicted in pairs)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            per_card[card.label] = {
                "precision": round(precision, 4), "recall": round(recall, 4),
                "f1": round(f1, 4), "support": tp + fn,
            }
    else:
        per_card = {
            actual: {"predicted": predicted, "correct": actual == predicted}
            for actual, predicted in pairs
        }
    correct = sum(actual == predicted for actual, predicted in pairs)
    top1 = correct / len(pairs)
    mistakes: dict[str, int] = {}
    for actual, predicted in pairs:
        if actual != predicted:
            key = f"{actual} -> {predicted}"
            mistakes[key] = mistakes.get(key, 0) + 1
    report = {
        "top1_accuracy": round(top1, 4),
        "correct": correct,
        "total": len(pairs),
        "per_card": per_card,
        "confusions": dict(sorted(mistakes.items(), key=lambda item: (-item[1], item[0]))[:20]),
    }
    if class_f1:
        report["macro_f1"] = round(sum(row["f1"] for row in per_card.values()) / len(CARDS), 4)
        report["lowest_card_f1"] = min(row["f1"] for row in per_card.values())
    return report


def previous_hard_cards() -> dict[str, float]:
    latest = SCORES / "latest.json"
    if not latest.is_file():
        return {}
    try:
        report = json.loads(latest.read_text(encoding="utf-8"))
        return {
            label: float(metric["f1"])
            for label, metric in report["synthetic_holdout"]["per_card"].items()
        }
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--workers", default="auto")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    if args.rounds < 1:
        raise SystemExit("--rounds must be at least 1")
    workers = min(max(1, available_cpus() - 1), 4) if args.workers == "auto" else int(args.workers)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:6]
    from ultralytics import YOLO

    for round_no in range(1, args.rounds + 1):
        prior_f1 = previous_hard_cards()
        extra = {
            label: TARGETED_EXTRA for label, f1 in prior_f1.items() if f1 < TARGET_F1
        }
        seed = 42 + round_no + int(datetime.now(timezone.utc).timestamp()) % 1_000_000
        data = prepare_dataset(f"{run_id}-round-{round_no:02d}", seed, extra)
        pretrained = "yolo11n-cls.pt"
        current_best = None
        if BEST.is_file():
            existing = YOLO(str(BEST))
            if existing.task == "classify":
                current_best = BEST
            else:
                print("Existing models/best.pt is a detector; ignoring it", flush=True)
        comparison_weights: Path | str = current_best or pretrained
        baseline = YOLO(str(comparison_weights))
        baseline_synthetic = evaluate(baseline, data, "synthetic-holdout", args.device, class_f1=True)
        baseline_real = evaluate(baseline, data, "val", args.device, class_f1=False)
        # Every candidate starts from the generic pretrained classifier, never a prior project model.
        model = YOLO(pretrained)
        model.train(
            data=str(data), epochs=EPOCHS, imgsz=IMGSZ, batch=args.batch,
            device=args.device, workers=workers, project=str(ROOT / "runs"),
            name=f"card-classification-{run_id}-round-{round_no:02d}", exist_ok=False,
        )
        candidate = ROOT / "models" / f"candidate-{run_id}-round-{round_no:02d}.pt"
        shutil.copy2(model.trainer.best, candidate)
        candidate_model = YOLO(str(candidate))
        synthetic_report = evaluate(candidate_model, data, "synthetic-holdout", args.device, class_f1=True)
        real_report = evaluate(candidate_model, data, "val", args.device, class_f1=False)
        promoted = (
            current_best is None
            or real_report["top1_accuracy"] > baseline_real["top1_accuracy"]
        )
        if promoted:
            BEST.parent.mkdir(parents=True, exist_ok=True)
            temp = BEST.with_suffix(".tmp.pt")
            shutil.copy2(candidate, temp)
            temp.replace(BEST)

        report = {
            "run_id": run_id,
            "round": round_no,
            "seed": seed,
            "checkpoint": candidate.relative_to(ROOT).as_posix(),
            "initialization": pretrained,
            "comparison_checkpoint": (
                comparison_weights.relative_to(ROOT).as_posix()
                if isinstance(comparison_weights, Path) else str(comparison_weights)
            ),
            "dataset": data.relative_to(ROOT).as_posix(),
            "image_counts": {
                "synthetic_train_per_card": {
                    card.label: TRAIN_PER_CARD + extra.get(card.label, 0) for card in CARDS
                },
                "synthetic_holdout_per_card": HOLDOUT_PER_CARD,
                "real_validation_per_card": 1,
            },
            "targeted_examples_added": extra,
            "baseline": {"synthetic_holdout": baseline_synthetic, "real_validation": baseline_real},
            "synthetic_holdout": synthetic_report,
            "real_validation": real_report,
            "promoted": promoted,
            "promotion_metric": "real_validation.top1_accuracy",
        }
        SCORES.mkdir(parents=True, exist_ok=True)
        score_path = SCORES / f"{run_id}-round-{round_no:02d}.json"
        score_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        (SCORES / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"real crop top-1={real_report['top1_accuracy']:.3f}; "
            f"synthetic macro-F1={synthetic_report['macro_f1']:.3f}; "
            f"lowest synthetic card F1={synthetic_report['lowest_card_f1']:.3f}; "
            f"{'promoted' if promoted else 'kept baseline'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
