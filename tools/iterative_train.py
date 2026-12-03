"""Iteratively fine-tune YOLO11 OBB and promote synthetic-validation improvements."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jass_cv.cards import CARDS  # noqa: E402

TEST_IMAGES = ROOT / "data" / "cards"
TEST_HANDS = ROOT / "runs" / "training-test" / "hands.csv"
BEST = ROOT / "models" / "best.pt"
EPOCHS = 50
SYNTH_IMAGES = 3000
MIN_EXAMPLES_PER_CLASS = 4
IMGSZ = 640
DEFAULT_BATCH = -1
MAX_AUTO_WORKERS = 4


def run(*args: object) -> None:
    print("$", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def check_inputs(rounds: int) -> None:
    if rounds < 1:
        raise SystemExit("--rounds must be at least 1")
    missing = [TEST_IMAGES / f"{card.label}.png" for card in CARDS
               if not (TEST_IMAGES / f"{card.label}.png").is_file()]
    if missing:
        raise SystemExit(f"Missing real test card images, e.g. {missing[0]}")


def available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def check_cuda() -> None:
    import torch

    print(
        f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda or 'none'}",
        flush=True,
    )
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable to PyTorch inside the trainer. Confirm this reports a CUDA "
            "build (not `+cpu`), rebuild the image, and verify GPU passthrough with `nvidia-smi`. "
            "On Windows, Docker Desktop must use WSL 2 and the NVIDIA driver and WSL must be "
            "current (`wsl --update`). Check with `docker compose --profile train run --rm "
            "trainer python -c \"import torch; print(torch.__version__, torch.version.cuda, "
            "torch.cuda.is_available())\"`."
        )
    print(f"CUDA device: {torch.cuda.get_device_name(0)}", flush=True)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM: {vram:.1f} GiB", flush=True)


def cache_policy(requested: str) -> bool:
    use_cache = requested == "on"
    print(f"RAM cache: {'enabled' if use_cache else 'disabled'}", flush=True)
    return use_cache


def prepare_test() -> None:
    TEST_HANDS.parent.mkdir(parents=True, exist_ok=True)
    with TEST_HANDS.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "cards"])
        for card in CARDS:
            writer.writerow([f"{card.label}.png", card.label])


def annotation_counts(directory: Path) -> dict[int, Counter[int]]:
    counts = {split: Counter() for split in ("train", "val")}
    for split in counts:
        with (directory / split / "annotations.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                for card in json.loads(line)["cards"]:
                    counts[split][card["class_id"]] += 1
    return counts


def exported_counts(directory: Path, split: str) -> Counter[int]:
    counts: Counter[int] = Counter()
    for label_path in (directory / "labels" / split).glob("*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[int(line.split(maxsplit=1)[0])] += 1
    return counts


def require_class_coverage(counts: Counter[int], split: str) -> None:
    low = [(card.label, counts[card.class_id]) for card in CARDS
           if counts[card.class_id] < MIN_EXAMPLES_PER_CLASS]
    if low:
        raise SystemExit(
            f"Synthetic {split} split needs at least four labeled examples per card: {low}"
        )


def make_dataset(round_no: int, workers: int) -> Path:
    synth = ROOT / "data" / "synth" / f"iterative-{round_no:03d}"
    export = ROOT / "data" / "exports" / f"iterative-{round_no:03d}-corner_obb"
    run("-m", "jass_cv.synth", "--out", synth, "--n", SYNTH_IMAGES,
        "--val", 0.2, "--seed", round_no, "--aug", "full", "--workers", workers)
    counts = annotation_counts(synth)
    for split in ("train", "val"):
        require_class_coverage(counts[split], split)
    run("-m", "jass_cv.dataset", "export", "--variant", "corner_obb",
        "--train", synth / "train", "--val", synth / "val", "--out", export)
    for split in ("train", "val"):
        require_class_coverage(exported_counts(export, split), f"exported {split}")
    return export / "data.yaml"


def evaluate_test_crops(weights: Path, report_name: str) -> float:
    output = ROOT / "runs" / "eval-iterative"
    run("tools/evaluate.py", "--weights", weights, "--images", TEST_IMAGES,
        "--hands", TEST_HANDS, "--out", output, "--device", "0")
    result_path = output / f"{weights.stem}.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    score = float(result["card_f1"])
    if result_path.name != f"{report_name}.json":
        shutil.copy2(result_path, output / f"{report_name}.json")
    print(f"{report_name} isolated-card diagnostic F1: {score:.4f}", flush=True)
    return score


def validation_map50(weights: Path, data: Path, name: str, workers: int) -> float:
    from ultralytics import YOLO

    metrics = YOLO(str(weights)).val(
        data=str(data), imgsz=IMGSZ, batch=8, device=0, workers=workers,
        plots=False, project=str(ROOT / "runs" / "validation"), name=name,
        exist_ok=True,
    )
    score = float(metrics.box.map50)
    if not 0 <= score <= 1:
        raise RuntimeError(f"Invalid validation mAP50 for {weights}: {score}")
    print(f"{name} synthetic validation mAP50: {score:.4f}", flush=True)
    return score


def save_round_score(round_no: int, candidate_score: float, best_score: float,
                     crop_f1: float, promoted: bool) -> None:
    output = ROOT / "runs" / "iterative-scores"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"round-{round_no:03d}.json").write_text(
        json.dumps({
            "round": round_no,
            "synthetic_val_map50": candidate_score,
            "best_synthetic_val_map50": best_score,
            "isolated_card_diagnostic_f1": crop_f1,
            "promoted": promoted,
        }, indent=2), encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--workers", default="auto",
                    help=f"loader workers, or `auto` capped at {MAX_AUTO_WORKERS}")
    ap.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                    help="batch size; -1 lets Ultralytics size it from available VRAM")
    ap.add_argument("--cache-ram", choices=("auto", "on", "off"), default="off",
                    help="RAM image cache (default: off; use `on` to opt in)")
    args = ap.parse_args()
    check_inputs(args.rounds)
    check_cuda()
    workers = (max(1, min(available_cpus() - 1, MAX_AUTO_WORKERS))
               if args.workers == "auto" else int(args.workers))
    if workers < 0:
        raise SystemExit("--workers must be non-negative or `auto`")
    print(f"Training resources: device=0 batch={args.batch} workers={workers}", flush=True)
    prepare_test()
    for round_no in range(1, args.rounds + 1):
        data = make_dataset(round_no, workers)
        candidate = ROOT / "models" / f"candidate-{round_no:03d}.pt"
        initial = BEST if BEST.is_file() else "yolo11n-obb.pt"
        from ultralytics import YOLO

        best_score = validation_map50(initial, data, f"round-{round_no:03d}-baseline", workers)

        model = YOLO(str(initial))
        use_cache = cache_policy(args.cache_ram)
        model.train(data=str(data), epochs=EPOCHS, imgsz=IMGSZ, batch=args.batch,
                    device=0, workers=workers, cache="ram" if use_cache else False,
                    project=str(ROOT / "runs"),
                    name=f"iterative-{round_no:03d}", exist_ok=True,
                    fliplr=0.0, degrees=5.0)
        shutil.copy2(model.trainer.best, candidate)
        score = validation_map50(candidate, data, f"round-{round_no:03d}-candidate", workers)
        crop_f1 = evaluate_test_crops(candidate, f"candidate-{round_no:03d}")
        promoted = score > best_score
        if score > best_score:
            temp = BEST.with_suffix(".tmp.pt")
            shutil.copy2(candidate, temp)
            temp.replace(BEST)
            best_score = score
            print(f"Promoted round {round_no}; best validation mAP50={best_score:.4f}", flush=True)
        else:
            print(
                f"Kept previous best validation mAP50 ({best_score:.4f}); "
                f"candidate={score:.4f}",
                flush=True,
            )
        save_round_score(round_no, score, best_score, crop_f1, promoted)
    print(f"Training complete; best synthetic validation mAP50={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
