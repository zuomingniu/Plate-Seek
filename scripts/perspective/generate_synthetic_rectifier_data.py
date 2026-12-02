"""Generate private synthetic perspective data for a learned corner regressor.

Manually rectified V2 plate crops are treated as canonical source images.
Splits are by vehicle identity before augmentation:
  train: V001-V010, validation: V011-V012, test: V013-V016.
Generated images and labels are written under private/ml_rectifier/.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


FIELDS = [
    "sample_id", "split", "vehicle_id", "source_relpath", "image_relpath",
    "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y",
    "canvas_width", "canvas_height",
]


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--train-per-source", type=int, default=8)
    parser.add_argument("--val-per-source", type=int, default=3)
    parser.add_argument("--test-per-source", type=int, default=3)
    parser.add_argument("--canvas-width", type=int, default=160)
    parser.add_argument("--canvas-height", type=int, default=96)
    parser.add_argument("--corner-jitter", type=float, default=14.0)
    parser.add_argument("--seed", type=int, default=253)
    parser.add_argument("--replace", action="store_true", help="replace an existing synthetic output directory")
    return parser.parse_args()


def split_for_vehicle(vehicle_id: str) -> str:
    number = int(vehicle_id[1:])
    if number <= 10:
        return "train"
    if number <= 12:
        return "val"
    return "test"


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def random_quad(
    rng: np.random.Generator,
    width: int,
    height: int,
    jitter: float,
) -> np.ndarray:
    margin_x = max(8.0, width * 0.10)
    margin_y = max(8.0, height * 0.16)
    base = np.asarray(
        [
            [margin_x, margin_y],
            [width - 1 - margin_x, margin_y],
            [width - 1 - margin_x, height - 1 - margin_y],
            [margin_x, height - 1 - margin_y],
        ],
        dtype=np.float32,
    )
    for _ in range(100):
        candidate = base + rng.uniform(-jitter, jitter, size=(4, 2)).astype(np.float32)
        candidate[:, 0] = np.clip(candidate[:, 0], 2, width - 3)
        candidate[:, 1] = np.clip(candidate[:, 1], 2, height - 3)
        contour = np.round(candidate).astype(np.int32).reshape((-1, 1, 2))
        if cv2.isContourConvex(contour) and cv2.contourArea(contour) > width * height * 0.25:
            return candidate
    raise RuntimeError("Could not sample a valid convex quadrilateral")


def synthesize(
    source: np.ndarray,
    quad: np.ndarray,
    rng: np.random.Generator,
    width: int,
    height: int,
) -> np.ndarray:
    source = cv2.resize(source, (128, 64), interpolation=cv2.INTER_AREA)
    source_corners = np.asarray([[0, 0], [127, 0], [127, 63], [0, 63]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source_corners, quad.astype(np.float32))
    warped = cv2.warpPerspective(source, transform, (width, height), flags=cv2.INTER_LINEAR)
    mask_source = np.full((64, 128), 255, dtype=np.uint8)
    mask = cv2.warpPerspective(mask_source, transform, (width, height), flags=cv2.INTER_LINEAR)

    base_color = rng.integers(55, 145, size=3, dtype=np.uint8)
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = base_color
    gradient = np.linspace(-18, 18, width, dtype=np.float32)[None, :, None]
    canvas = np.clip(canvas.astype(np.float32) + gradient, 0, 255).astype(np.uint8)
    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    canvas = np.clip(warped.astype(np.float32) * alpha + canvas.astype(np.float32) * (1.0 - alpha), 0, 255)

    brightness = float(rng.uniform(0.82, 1.18))
    canvas = np.clip(canvas * brightness, 0, 255)
    noise = rng.normal(0.0, rng.uniform(0.0, 3.0), size=canvas.shape)
    canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.20:
        canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.45)
    return canvas


def main() -> None:
    args = parse_args()
    if min(args.train_per_source, args.val_per_source, args.test_per_source) < 1:
        raise SystemExit("per-source counts must be positive")
    root = args.dataset_root.resolve()
    source_manifest = root / "results" / "perspective_v2" / "perspective_manifest_v2.csv"
    output_root = root / "private" / "ml_rectifier" / "synthetic"
    if output_root.exists():
        if not args.replace:
            raise SystemExit(f"Output already exists; rerun with --replace: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    rows = load_manifest(source_manifest)
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    counts = {"train": 0, "val": 0, "test": 0}
    output_rows: list[dict[str, str]] = []
    per_source = {
        "train": args.train_per_source,
        "val": args.val_per_source,
        "test": args.test_per_source,
    }

    for source_row in rows:
        vehicle_id = source_row["vehicle_id"]
        split = split_for_vehicle(vehicle_id)
        source_path = root / Path(source_row["homography_relpath"])
        source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if source is None:
            raise FileNotFoundError(source_path)
        split_dir = output_root / split / "images"
        split_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(per_source[split]):
            counts[split] += 1
            sample_id = f"{split}_{counts[split]:06d}"
            quad = random_quad(rng, args.canvas_width, args.canvas_height, args.corner_jitter)
            image = synthesize(source, quad, rng, args.canvas_width, args.canvas_height)
            image_path = split_dir / f"{sample_id}.png"
            if not cv2.imwrite(str(image_path), image):
                raise RuntimeError(f"Could not write {image_path}")
            values = quad.reshape(-1)
            output_rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "vehicle_id": vehicle_id,
                    "source_relpath": source_path.relative_to(root).as_posix(),
                    "image_relpath": image_path.relative_to(root).as_posix(),
                    "tl_x": f"{values[0]:.4f}", "tl_y": f"{values[1]:.4f}",
                    "tr_x": f"{values[2]:.4f}", "tr_y": f"{values[3]:.4f}",
                    "br_x": f"{values[4]:.4f}", "br_y": f"{values[5]:.4f}",
                    "bl_x": f"{values[6]:.4f}", "bl_y": f"{values[7]:.4f}",
                    "canvas_width": str(args.canvas_width),
                    "canvas_height": str(args.canvas_height),
                }
            )

    manifest_path = output_root / "synthetic_manifest.csv"
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Generated synthetic samples: {len(output_rows)}")
    print(f"Split counts: train={counts['train']}, val={counts['val']}, test={counts['test']}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
