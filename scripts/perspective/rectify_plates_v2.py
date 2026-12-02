"""Classical perspective-rectification V2 for the local ALPR dataset.

Differences from rectify_plates.py:
- writes to results/perspective_v2, preserving the original results;
- warps directly to the fixed OCR input geometry (128 x 64 by default);
- uses bilinear interpolation by default, matching the proposal;
- stores OCR input crops as lossless PNG files.

The original images and corner annotations remain read-only.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from rectify_plates import (
    MANIFEST_FIELDS,
    baseline_crop,
    comparison_image,
    corners_from_row,
    expand_and_clip,
    geometry_measures,
    quantile,
    read_annotations,
    relpath,
    severity_level,
    severity_score,
    write_jpeg,
)


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--margin", type=float, default=0.08)
    parser.add_argument("--output-width", type=int, default=128)
    parser.add_argument("--output-height", type=int, default=64)
    parser.add_argument("--interpolation", choices=("linear", "cubic"), default="linear")
    parser.add_argument("--start", help="first image or vehicle id, e.g. V003 or V003_01")
    parser.add_argument("--limit", type=int, help="process only the first N selected images")
    parser.add_argument("--preview-jpeg-quality", type=int, default=95)
    return parser.parse_args()


def homography_crop_v2(
    image: np.ndarray,
    expanded: np.ndarray,
    output_width: int,
    output_height: int,
    interpolation: str,
) -> np.ndarray:
    destination = np.asarray(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(expanded, destination)
    flag = cv2.INTER_LINEAR if interpolation == "linear" else cv2.INTER_CUBIC
    return cv2.warpPerspective(
        image,
        transform,
        (output_width, output_height),
        flags=flag,
        borderMode=cv2.BORDER_REPLICATE,
    )


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise RuntimeError(f"Could not encode image: {path}")
    encoded.tofile(path)


def main() -> int:
    args = parse_args()
    if not 0 <= args.margin <= 0.5:
        raise SystemExit("--margin must be between 0 and 0.5")
    if args.output_width < 2 or args.output_height < 2:
        raise SystemExit("output dimensions must be at least 2 pixels")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")

    root = args.dataset_root.resolve()
    annotation_path = root / "annotations" / "corners.csv"
    output_root = root / "results" / "perspective_v2"
    baseline_root = output_root / "baseline_crops"
    homography_root = output_root / "homography_crops"
    comparison_root = output_root / "comparisons"
    manifest_path = output_root / "perspective_manifest_v2.csv"

    all_rows = read_annotations(annotation_path)
    if not all_rows:
        raise SystemExit("No annotation rows found")
    all_points = [corners_from_row(row) for row in all_rows]
    aspect_values = [geometry_measures(points)[0] for points in all_points]
    reference_aspect = quantile(aspect_values, 0.85)
    all_scores = [severity_score(points, reference_aspect) for points in all_points]
    low_cut = quantile(all_scores, 1 / 3)
    high_cut = quantile(all_scores, 2 / 3)

    selected = list(all_rows)
    if args.start:
        start_index = next(
            (
                index
                for index, row in enumerate(selected)
                if row["image_id"] == args.start or row["image_id"].startswith(args.start + "_")
            ),
            None,
        )
        if start_index is None:
            raise SystemExit(f"--start not found: {args.start}")
        selected = selected[start_index:]
    if args.limit is not None:
        selected = selected[: args.limit]

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, str]] = []
    errors: list[str] = []
    print(f"Dataset: {root}")
    print(f"Selected: {len(selected)} of {len(all_rows)}")
    print(
        "V2 settings: "
        f"target={args.output_width}x{args.output_height}, "
        f"interpolation={args.interpolation}, margin={args.margin:.3f}, format=PNG"
    )

    for index, row in enumerate(selected, start=1):
        image_id = row["image_id"]
        try:
            canonical_path = root / Path(row["canonical_relpath"])
            image = cv2.imread(str(canonical_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"cannot read canonical image: {canonical_path}")
            height, width = image.shape[:2]
            points = corners_from_row(row)
            expanded = expand_and_clip(points, args.margin, width, height)
            baseline = baseline_crop(image, expanded)
            corrected = homography_crop_v2(
                image,
                expanded,
                args.output_width,
                args.output_height,
                args.interpolation,
            )
            score = severity_score(points, reference_aspect)
            level = severity_level(score, low_cut, high_cut)

            baseline_path = baseline_root / f"{image_id}.png"
            homography_path = homography_root / f"{image_id}.png"
            comparison_path = comparison_root / f"{image_id}.jpg"
            write_png(baseline_path, baseline)
            write_png(homography_path, corrected)
            write_jpeg(
                comparison_path,
                comparison_image(image, points, baseline, corrected, image_id, level),
                args.preview_jpeg_quality,
            )
            manifest_rows.append(
                {
                    "image_id": image_id,
                    "vehicle_id": image_id.split("_", 1)[0],
                    "canonical_relpath": relpath(canonical_path, root),
                    "baseline_relpath": relpath(baseline_path, root),
                    "homography_relpath": relpath(homography_path, root),
                    "comparison_relpath": relpath(comparison_path, root),
                    "output_width_px": str(args.output_width),
                    "output_height_px": str(args.output_height),
                    "severity_score": f"{score:.6f}",
                    "severity_level": level,
                    "margin_fraction": f"{args.margin:.4f}",
                }
            )
            print(f"[{index:02d}/{len(selected):02d}] {image_id}: {level}, {args.output_width}x{args.output_height}")
        except Exception as exc:
            errors.append(f"{image_id}: {exc}")
            print(f"ERROR {image_id}: {exc}")

    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Generated: {len(manifest_rows)}")
    print(f"Errors: {len(errors)}")
    print(f"Output: {output_root}")
    print(f"Manifest: {manifest_path}")
    if errors:
        for message in errors:
            print(f"  - {message}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
