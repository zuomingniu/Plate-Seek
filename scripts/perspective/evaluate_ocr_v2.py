"""Evaluate fixed OCR on lossless baseline and Classical V2 homography crops.

Sensitive ground-truth strings and predictions are written only under private/.
The terminal prints aggregate metrics without plate text.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from review_ocr_visual import (
    MODEL_NAME,
    evaluate,
    load_ground_truth,
    read_csv,
    read_rgb,
    write_private_results,
)


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--limit", type=int, help="evaluate only the first N V2 manifest rows")
    parser.add_argument("--tag", default="pilot", help="privacy-safe output filename tag")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    root = args.dataset_root.resolve()
    manifest_path = root / "results" / "perspective_v2" / "perspective_manifest_v2.csv"
    gt_path = root / "private" / "plate_text.csv"
    output_path = root / "private" / "results" / f"ocr_v2_{args.tag}.csv"

    manifest = read_csv(manifest_path)
    manifest.sort(key=lambda row: row["image_id"])
    if args.limit is not None:
        manifest = manifest[: args.limit]
    if not manifest:
        raise SystemExit("V2 manifest contains no rows")
    ground_truth = load_ground_truth(gt_path)

    rgb_images: list[np.ndarray] = []
    for row in manifest:
        baseline_rgb, _ = read_rgb(root / Path(row["baseline_relpath"]))
        homography_rgb, _ = read_rgb(root / Path(row["homography_relpath"]))
        rgb_images.extend((baseline_rgb, homography_rgb))

    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ImportError:
        from fast_plate_ocr.inference.plate_recognizer import LicensePlateRecognizer

    print(f"Loading fixed OCR: {MODEL_NAME} (CPU)")
    print(f"V2 evaluation images: {len(manifest)}")
    recognizer = LicensePlateRecognizer(MODEL_NAME, device="cpu")
    predictions = recognizer.run(rgb_images, return_confidence=True)
    if len(predictions) != len(manifest) * 2:
        raise RuntimeError("OCR returned an unexpected number of predictions")

    detail_rows: list[dict[str, str]] = []
    for index, row in enumerate(manifest):
        vehicle_id = row["vehicle_id"]
        if vehicle_id not in ground_truth:
            raise ValueError(f"No non-empty ground truth for {vehicle_id}")
        gt = ground_truth[vehicle_id]
        detail_rows.append(evaluate("baseline_png", row, gt, predictions[index * 2]))
        detail_rows.append(evaluate("homography_v2", row, gt, predictions[index * 2 + 1]))
    write_private_results(output_path, detail_rows)

    for method in ("baseline_png", "homography_v2"):
        rows = [row for row in detail_rows if row["method"] == method]
        exact = sum(row["exact_match"] == "True" for row in rows)
        mean_cer = sum(float(row["cer"]) for row in rows) / len(rows)
        confidences = [float(row["mean_confidence"]) for row in rows if row["mean_confidence"]]
        mean_confidence = sum(confidences) / len(confidences) if confidences else float("nan")
        print(
            f"{method}: exact {exact}/{len(rows)}, CER {mean_cer:.6f}, "
            f"mean confidence {mean_confidence:.6f}"
        )

    deltas = []
    for index in range(len(manifest)):
        baseline_conf = float(detail_rows[index * 2]["mean_confidence"])
        homography_conf = float(detail_rows[index * 2 + 1]["mean_confidence"])
        deltas.append(homography_conf - baseline_conf)
    print(
        "Paired confidence delta (V2 - baseline): "
        f"mean {sum(deltas) / len(deltas):.6f}, "
        f"higher {sum(delta > 0 for delta in deltas)}, "
        f"lower {sum(delta < 0 for delta in deltas)}"
    )
    print(f"Private detailed results: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
