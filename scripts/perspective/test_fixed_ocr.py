"""Privacy-safe smoke test for the project's fixed OCR recognizer.

The script tests one baseline crop and its homography counterpart. It never
prints the predicted or ground-truth plate text.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np


MODEL_NAME = "cct-s-v2-global-model"


def normalize(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def read_rgb(path: Path) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def ground_truth_for_vehicle(path: Path, vehicle_id: str) -> str:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Ground-truth CSV is empty")
    columns = rows[0].keys()
    vehicle_column = "vehicle_id" if "vehicle_id" in columns else "vihicle_id"
    for row in rows:
        if (row.get(vehicle_column) or "").strip() == vehicle_id:
            result = normalize(row.get("plate_text") or "")
            if not result:
                raise ValueError(f"Ground truth is blank for {vehicle_id}")
            return result
    raise ValueError(f"No ground truth found for {vehicle_id}")


def main() -> int:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--image-id", default="V003_01")
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    baseline_path = root / "results" / "perspective_preliminary" / "baseline_crops" / f"{args.image_id}.jpg"
    homography_path = root / "results" / "perspective_preliminary" / "homography_crops" / f"{args.image_id}.jpg"
    gt_path = root / "private" / "plate_text.csv"
    vehicle_id = args.image_id.split("_", 1)[0]
    ground_truth = ground_truth_for_vehicle(gt_path, vehicle_id)

    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ImportError:  # older package layout
        from fast_plate_ocr.inference.plate_recognizer import LicensePlateRecognizer

    print(f"Loading fixed OCR: {MODEL_NAME} (CPU)")
    recognizer = LicensePlateRecognizer(MODEL_NAME, device="cpu")
    images = [read_rgb(baseline_path), read_rgb(homography_path)]
    predictions = recognizer.run(images, return_confidence=True)
    if len(predictions) != 2:
        raise RuntimeError(f"Expected two predictions, received {len(predictions)}")

    print(f"Sample: {args.image_id}; ground-truth characters: {len(ground_truth)}")
    for method, prediction in zip(("baseline", "homography"), predictions):
        text = normalize(prediction.plate if hasattr(prediction, "plate") else str(prediction))
        probabilities = np.asarray(
            prediction.char_probs if hasattr(prediction, "char_probs") else [],
            dtype=np.float32,
        )
        mean_confidence = float(probabilities.mean()) if probabilities.size else float("nan")
        exact = text == ground_truth
        distance = edit_distance(ground_truth, text)
        confidence_text = f"{mean_confidence:.4f}" if np.isfinite(mean_confidence) else "unavailable"
        print(
            f"{method:10s} nonempty={bool(text)!s:5s} chars={len(text):2d} "
            f"mean_confidence={confidence_text} exact_match={exact} edit_distance={distance}"
        )

    print("Smoke test complete. Plate text was intentionally not printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
