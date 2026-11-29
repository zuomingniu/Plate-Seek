"""Create local side-by-side panels for the real three-way OCR inputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--image-ids", nargs="+", required=True)
    return parser.parse_args()


def panel(image: np.ndarray, title: str, width: int = 520, height: int = 300) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    resized = cv2.resize(image, (480, 240), interpolation=cv2.INTER_CUBIC)
    canvas[48:288, 20:500] = resized
    cv2.putText(canvas, title, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 35, 35), 2, cv2.LINE_AA)
    return canvas


def main() -> None:
    args = parse_args()
    root = args.dataset_root.resolve()
    input_root = root / "private" / "ml_rectifier" / "real_three_way"
    with (input_root / "real_three_way_manifest.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        rows = {row["image_id"]: dict(row) for row in csv.DictReader(handle)}
    output_root = input_root / "comparisons"
    output_root.mkdir(parents=True, exist_ok=True)
    for image_id in args.image_ids:
        row = rows[image_id]
        images = []
        for field in ("baseline_relpath", "gt_homography_relpath", "learned_homography_relpath"):
            image = cv2.imread(str(root / Path(row[field])), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(row[field])
            images.append(image)
        dashboard = np.hstack(
            [
                panel(images[0], "Resize-only baseline"),
                panel(images[1], "GT-corner homography"),
                panel(images[2], f"Learned homography | corner MAE {float(row['corner_mae_px']):.1f}px"),
            ]
        )
        output_path = output_root / f"{image_id}.jpg"
        cv2.imwrite(str(output_path), dashboard, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(output_path)


if __name__ == "__main__":
    main()
