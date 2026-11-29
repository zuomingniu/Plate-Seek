"""Generate fair 128x64 real-image inputs for three OCR conditions.

Conditions:
1. baseline_crop: tight axis-aligned crop around GT corners, resized only;
2. gt_homography: direct original-image warp using annotated corners;
3. learned_homography: predict corners from a loose crop, map predictions
   back to original coordinates, then directly warp the original image.

All OCR inputs are lossless PNG and exactly 128x64 pixels.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from rectify_plates import corners_from_row, read_annotations
from train_corner_regressor import TinyCornerRegressor


FIELDS = [
    "image_id", "vehicle_id", "canonical_relpath", "severity_level", "severity_score",
    "baseline_relpath", "gt_homography_relpath", "learned_homography_relpath",
    "corner_mae_px", "corner_nmae", "learned_quad_valid",
    "output_width_px", "output_height_px", "loose_padding_fraction",
]


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--loose-padding", type=float, default=0.20)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args()


def read_severity(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["image_id"]: dict(row) for row in csv.DictReader(handle)}


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise RuntimeError(f"Could not encode image: {path}")
    encoded.tofile(path)


def tight_crop_resize(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x0 = max(0, int(math.floor(float(points[:, 0].min()))))
    y0 = max(0, int(math.floor(float(points[:, 1].min()))))
    x1 = min(width - 1, int(math.ceil(float(points[:, 0].max()))))
    y1 = min(height - 1, int(math.ceil(float(points[:, 1].max()))))
    crop = image[y0:y1 + 1, x0:x1 + 1]
    if crop.size == 0:
        raise ValueError("empty baseline crop")
    return cv2.resize(crop, (128, 64), interpolation=cv2.INTER_LINEAR)


def warp_original(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    destination = np.asarray([[0, 0], [127, 0], [127, 63], [0, 63]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(points.astype(np.float32), destination)
    return cv2.warpPerspective(
        image,
        transform,
        (128, 64),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def loose_crop(image: np.ndarray, points: np.ndarray, padding: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    image_height, image_width = image.shape[:2]
    min_x, min_y = points.min(axis=0)
    max_x, max_y = points.max(axis=0)
    box_width = max(float(max_x - min_x), 2.0)
    box_height = max(float(max_y - min_y), 2.0)
    x0 = max(0, int(math.floor(float(min_x - padding * box_width))))
    y0 = max(0, int(math.floor(float(min_y - padding * box_height))))
    x1 = min(image_width - 1, int(math.ceil(float(max_x + padding * box_width))))
    y1 = min(image_height - 1, int(math.ceil(float(max_y + padding * box_height))))
    crop = image[y0:y1 + 1, x0:x1 + 1]
    if crop.size == 0:
        raise ValueError("empty loose crop")
    return crop, (x0, y0, x1, y1)


def predict_original_corners(
    model: TinyCornerRegressor,
    image: np.ndarray,
    points: np.ndarray,
    padding: float,
) -> tuple[np.ndarray, float, float]:
    crop, (x0, y0, x1, y1) = loose_crop(image, points, padding)
    model_input = cv2.resize(crop, (160, 96), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(model_input, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        normalized = model(tensor)[0].cpu().numpy().reshape(4, 2)
    input_points = normalized.astype(np.float32)
    input_points[:, 0] *= 159.0
    input_points[:, 1] *= 95.0

    crop_width = float(x1 - x0)
    crop_height = float(y1 - y0)
    predicted = input_points.copy()
    predicted[:, 0] = x0 + input_points[:, 0] * crop_width / 159.0
    predicted[:, 1] = y0 + input_points[:, 1] * crop_height / 95.0

    errors = np.linalg.norm(predicted - points, axis=1)
    corner_mae = float(errors.mean())
    bbox_diagonal = math.hypot(float(points[:, 0].max() - points[:, 0].min()), float(points[:, 1].max() - points[:, 1].min()))
    corner_nmae = corner_mae / max(bbox_diagonal, 1e-6)
    return predicted.astype(np.float32), corner_mae, corner_nmae


def quad_valid(points: np.ndarray) -> bool:
    if not np.all(np.isfinite(points)):
        return False
    contour = np.round(points).astype(np.int32).reshape((-1, 1, 2))
    return bool(cv2.isContourConvex(contour) and cv2.contourArea(contour) > 10.0)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.loose_padding <= 1.0:
        raise SystemExit("--loose-padding must be between 0 and 1")
    root = args.dataset_root.resolve()
    model_path = args.model if args.model.is_absolute() else root / args.model
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = TinyCornerRegressor()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    severity = read_severity(root / "results" / "perspective_v2" / "perspective_manifest_v2.csv")
    annotations = read_annotations(root / "annotations" / "corners.csv")
    output_root = root / "private" / "ml_rectifier" / "real_three_way"
    if output_root.exists():
        if not args.replace:
            raise SystemExit(f"Output exists; rerun with --replace: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    output_rows: list[dict[str, str]] = []
    for index, row in enumerate(annotations, start=1):
        image_id = row["image_id"]
        image_path = root / Path(row["canonical_relpath"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)
        truth = corners_from_row(row)
        baseline = tight_crop_resize(image, truth)
        gt_rectified = warp_original(image, truth)
        predicted, corner_mae, corner_nmae = predict_original_corners(model, image, truth, args.loose_padding)
        valid = quad_valid(predicted)
        learned_rectified = warp_original(image, predicted)

        baseline_path = output_root / "baseline_crop" / f"{image_id}.png"
        gt_path = output_root / "gt_homography" / f"{image_id}.png"
        learned_path = output_root / "learned_homography" / f"{image_id}.png"
        write_png(baseline_path, baseline)
        write_png(gt_path, gt_rectified)
        write_png(learned_path, learned_rectified)
        severity_row = severity[image_id]
        output_rows.append(
            {
                "image_id": image_id,
                "vehicle_id": image_id.split("_", 1)[0],
                "canonical_relpath": image_path.relative_to(root).as_posix(),
                "severity_level": severity_row["severity_level"],
                "severity_score": severity_row["severity_score"],
                "baseline_relpath": baseline_path.relative_to(root).as_posix(),
                "gt_homography_relpath": gt_path.relative_to(root).as_posix(),
                "learned_homography_relpath": learned_path.relative_to(root).as_posix(),
                "corner_mae_px": f"{corner_mae:.6f}",
                "corner_nmae": f"{corner_nmae:.6f}",
                "learned_quad_valid": str(valid),
                "output_width_px": "128",
                "output_height_px": "64",
                "loose_padding_fraction": f"{args.loose_padding:.4f}",
            }
        )
        print(f"[{index:02d}/{len(annotations):02d}] {image_id}: corner_MAE={corner_mae:.2f}px, valid={valid}")

    manifest_path = output_root / "real_three_way_manifest.csv"
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)
    mean_mae = float(np.mean([float(row["corner_mae_px"]) for row in output_rows]))
    mean_nmae = float(np.mean([float(row["corner_nmae"]) for row in output_rows]))
    print(f"Generated: {len(output_rows)}")
    print(f"Real-image corner MAE: {mean_mae:.3f}px; normalized MAE: {mean_nmae:.4f}")
    print(f"Invalid learned quads: {sum(row['learned_quad_valid'] != 'True' for row in output_rows)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
