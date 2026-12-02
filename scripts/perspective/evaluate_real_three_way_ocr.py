"""Run the frozen OCR on equal-size baseline, GT, and learned rectifications."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from review_ocr_visual import MODEL_NAME, evaluate, load_ground_truth, read_csv, read_rgb, write_private_results


METHOD_PATHS = (
    ("baseline_crop", "baseline_relpath"),
    ("gt_homography", "gt_homography_relpath"),
    ("learned_homography", "learned_homography_relpath"),
)


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    return parser.parse_args()


def aggregate(rows: list[dict[str, str]], scope: str, severity: str = "all") -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for method, _ in METHOD_PATHS:
        selected = [row for row in rows if row["method"] == method]
        if severity != "all":
            selected = [row for row in selected if row["severity_level"] == severity]
        exact = sum(row["exact_match"] == "True" for row in selected)
        output.append(
            {
                "scope": scope,
                "severity": severity,
                "method": method,
                "n": str(len(selected)),
                "exact": str(exact),
                "exact_accuracy": f"{exact / max(len(selected), 1):.6f}",
                "mean_cer": f"{sum(float(row['cer']) for row in selected) / max(len(selected), 1):.6f}",
                "mean_confidence": f"{sum(float(row['mean_confidence']) for row in selected) / max(len(selected), 1):.6f}",
            }
        )
    return output


def main() -> None:
    args = parse_args()
    root = args.dataset_root.resolve()
    manifest_path = root / "private" / "ml_rectifier" / "real_three_way" / "real_three_way_manifest.csv"
    detail_path = root / "private" / "results" / "ocr_real_three_way.csv"
    summary_path = root / "private" / "results" / "ocr_real_three_way_summary.csv"
    manifest = read_csv(manifest_path)
    ground_truth = load_ground_truth(root / "private" / "plate_text.csv")

    rgb_images: list[np.ndarray] = []
    for row in manifest:
        for _, path_field in METHOD_PATHS:
            rgb, _ = read_rgb(root / Path(row[path_field]))
            if rgb.shape[:2] != (64, 128):
                raise ValueError(f"Unexpected OCR input size for {row['image_id']} {path_field}: {rgb.shape[:2]}")
            rgb_images.append(rgb)

    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ImportError:
        from fast_plate_ocr.inference.plate_recognizer import LicensePlateRecognizer
    print(f"Loading fixed OCR: {MODEL_NAME} (CPU)")
    print(f"Images: {len(manifest)}; OCR inputs: {len(rgb_images)}")
    recognizer = LicensePlateRecognizer(MODEL_NAME, device="cpu")
    predictions = recognizer.run(rgb_images, return_confidence=True)
    if len(predictions) != len(rgb_images):
        raise RuntimeError("OCR returned an unexpected number of predictions")

    details: list[dict[str, str]] = []
    prediction_index = 0
    for row in manifest:
        vehicle_id = row["vehicle_id"]
        gt = ground_truth[vehicle_id]
        evaluation_manifest = {
            "image_id": row["image_id"],
            "vehicle_id": vehicle_id,
            "severity_level": row["severity_level"],
            "severity_score": row["severity_score"],
            "output_width_px": "128",
            "output_height_px": "64",
        }
        for method, _ in METHOD_PATHS:
            details.append(evaluate(method, evaluation_manifest, gt, predictions[prediction_index]))
            prediction_index += 1
    write_private_results(detail_path, details)

    summary: list[dict[str, str]] = []
    summary.extend(aggregate(details, "all_vehicles"))
    for level in ("relative-low", "relative-mid", "relative-high"):
        summary.extend(aggregate(details, "all_vehicles", level))
    without_v011 = [row for row in details if row["vehicle_id"] != "V011"]
    summary.extend(aggregate(without_v011, "excluding_V011"))
    fields = ["scope", "severity", "method", "n", "exact", "exact_accuracy", "mean_cer", "mean_confidence"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    for row in summary:
        if row["severity"] == "all":
            print(
                f"{row['scope']} | {row['method']}: exact {row['exact']}/{row['n']}, "
                f"CER {row['mean_cer']}, confidence {row['mean_confidence']}"
            )
    print(f"Details: {detail_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
