"""Create baseline and homography-corrected plate crops from corner labels.

The source images and annotations are read-only. Derived files are written to
results/perspective_preliminary.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependencies. Run this script with the alpr-annotate Python environment.\n"
        f"Original error: {exc}"
    ) from exc


COORDINATE_FIELDS = [
    "tl_x", "tl_y", "tr_x", "tr_y",
    "br_x", "br_y", "bl_x", "bl_y",
]
MANIFEST_FIELDS = [
    "image_id",
    "vehicle_id",
    "canonical_relpath",
    "baseline_relpath",
    "homography_relpath",
    "comparison_relpath",
    "output_width_px",
    "output_height_px",
    "severity_score",
    "severity_level",
    "margin_fraction",
]


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--margin", type=float, default=0.08)
    parser.add_argument("--start", help="first image or vehicle id, e.g. V003 or V003_01")
    parser.add_argument("--limit", type=int, help="process only the first N selected images")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser.parse_args()


def read_annotations(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = [
            {key: (value or "").strip() for key, value in row.items() if key}
            for row in csv.DictReader(handle)
            if (row.get("image_id") or "").strip()
        ]
    rows.sort(key=lambda row: row["image_id"])
    return rows


def corners_from_row(row: dict[str, str]) -> np.ndarray:
    try:
        values = [float(row[field]) for field in COORDINATE_FIELDS]
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{row.get('image_id', '<unknown>')}: invalid corner coordinates") from exc
    points = np.asarray(values, dtype=np.float32).reshape(4, 2)
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{row['image_id']}: non-finite corner coordinate")
    return points


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def geometry_measures(points: np.ndarray) -> tuple[float, float]:
    top = max(distance(points[0], points[1]), 1e-6)
    right = max(distance(points[1], points[2]), 1e-6)
    bottom = max(distance(points[2], points[3]), 1e-6)
    left = max(distance(points[3], points[0]), 1e-6)
    horizontal_ratio = max(top, bottom) / min(top, bottom)
    vertical_ratio = max(left, right) / min(left, right)
    mean_width = (top + bottom) / 2
    mean_height = (left + right) / 2
    aspect_proxy = mean_width / max(mean_height, 1e-6)
    edge_ratio = max(horizontal_ratio, vertical_ratio)
    return aspect_proxy, edge_ratio


def severity_score(points: np.ndarray, reference_aspect: float) -> float:
    """Relative yaw-perspective score: convergence plus horizontal foreshortening."""
    aspect_proxy, edge_ratio = geometry_measures(points)
    foreshortening = reference_aspect / max(aspect_proxy, 1e-6)
    return max(edge_ratio, foreshortening)


def quantile(values: list[float], fraction: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def severity_level(score: float, low_cut: float, high_cut: float) -> str:
    if score <= low_cut:
        return "relative-low"
    if score <= high_cut:
        return "relative-mid"
    return "relative-high"


def expand_and_clip(points: np.ndarray, margin: float, width: int, height: int) -> np.ndarray:
    center = points.mean(axis=0)
    expanded = center + (1.0 + margin) * (points - center)
    expanded[:, 0] = np.clip(expanded[:, 0], 0, width - 1)
    expanded[:, 1] = np.clip(expanded[:, 1], 0, height - 1)
    return expanded.astype(np.float32)


def baseline_crop(image: np.ndarray, expanded: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x0 = max(0, int(math.floor(float(expanded[:, 0].min()))))
    y0 = max(0, int(math.floor(float(expanded[:, 1].min()))))
    x1 = min(width, int(math.ceil(float(expanded[:, 0].max()))) + 1)
    y1 = min(height, int(math.ceil(float(expanded[:, 1].max()))) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("baseline crop has zero area")
    return image[y0:y1, x0:x1].copy()


def homography_crop(image: np.ndarray, expanded: np.ndarray) -> tuple[np.ndarray, int, int]:
    tl, tr, br, bl = expanded
    output_width = max(2, int(round(max(distance(tl, tr), distance(bl, br)))))
    output_height = max(2, int(round(max(distance(tl, bl), distance(tr, br)))))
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
    corrected = cv2.warpPerspective(
        image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return corrected, output_width, output_height


def preview_panel(image: np.ndarray, title: str, panel_width: int = 520, panel_height: int = 380) -> np.ndarray:
    canvas = np.full((panel_height, panel_width, 3), 242, dtype=np.uint8)
    available_height = panel_height - 48
    height, width = image.shape[:2]
    scale = min(panel_width / width, available_height / height)
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    y0 = 42 + (available_height - resized.shape[0]) // 2
    x0 = (panel_width - resized.shape[1]) // 2
    canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
    cv2.putText(canvas, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 35, 35), 2, cv2.LINE_AA)
    return canvas


def comparison_image(
    canonical: np.ndarray,
    points: np.ndarray,
    baseline: np.ndarray,
    corrected: np.ndarray,
    image_id: str,
    level: str,
) -> np.ndarray:
    overlay = canonical.copy()
    cv2.polylines(overlay, [np.round(points).astype(np.int32)], True, (0, 210, 0), 5, cv2.LINE_AA)
    for name, point in zip(("TL", "TR", "BR", "BL"), np.round(points).astype(np.int32)):
        p = (int(point[0]), int(point[1]))
        cv2.circle(overlay, p, 8, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(overlay, name, (p[0] + 10, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 255), 2, cv2.LINE_AA)
    panels = [
        preview_panel(overlay, f"{image_id} | annotated source"),
        preview_panel(baseline, "Baseline bounding-box crop"),
        preview_panel(corrected, f"Homography | {level}"),
    ]
    return np.hstack(panels)


def write_jpeg(path: Path, image: np.ndarray, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise RuntimeError(f"Could not encode image: {path}")
    encoded.tofile(path)


def relpath(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def main() -> int:
    args = parse_args()
    if not 0 <= args.margin <= 0.5:
        raise SystemExit("--margin must be between 0 and 0.5")
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("--jpeg-quality must be between 1 and 100")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")

    root = args.dataset_root.resolve()
    csv_path = root / "annotations" / "corners.csv"
    output_root = root / "results" / "perspective_preliminary"
    baseline_root = output_root / "baseline_crops"
    homography_root = output_root / "homography_crops"
    comparison_root = output_root / "comparisons"
    manifest_path = output_root / "perspective_manifest.csv"
    if not csv_path.is_file():
        raise SystemExit(f"Corner CSV not found: {csv_path}")

    all_rows = read_annotations(csv_path)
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
    print(f"Annotations: {len(all_rows)}")
    print(f"Selected for this run: {len(selected)}")
    print(f"Reference plate aspect proxy (85th percentile): {reference_aspect:.4f}")
    print(f"Severity cutoffs: low <= {low_cut:.4f}, mid <= {high_cut:.4f}, high > {high_cut:.4f}")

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
            corrected, output_width, output_height = homography_crop(image, expanded)
            score = severity_score(points, reference_aspect)
            level = severity_level(score, low_cut, high_cut)

            baseline_path = baseline_root / f"{image_id}.jpg"
            homography_path = homography_root / f"{image_id}.jpg"
            comparison_path = comparison_root / f"{image_id}.jpg"
            write_jpeg(baseline_path, baseline, args.jpeg_quality)
            write_jpeg(homography_path, corrected, args.jpeg_quality)
            write_jpeg(
                comparison_path,
                comparison_image(image, points, baseline, corrected, image_id, level),
                args.jpeg_quality,
            )
            manifest_rows.append(
                {
                    "image_id": image_id,
                    "vehicle_id": image_id.split("_", 1)[0],
                    "canonical_relpath": relpath(canonical_path, root),
                    "baseline_relpath": relpath(baseline_path, root),
                    "homography_relpath": relpath(homography_path, root),
                    "comparison_relpath": relpath(comparison_path, root),
                    "output_width_px": str(output_width),
                    "output_height_px": str(output_height),
                    "severity_score": f"{score:.6f}",
                    "severity_level": level,
                    "margin_fraction": f"{args.margin:.4f}",
                }
            )
            print(f"[{index:02d}/{len(selected):02d}] {image_id}: {level}, {output_width}x{output_height}")
        except Exception as exc:
            errors.append(f"{image_id}: {exc}")
            print(f"ERROR {image_id}: {exc}")

    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\nGenerated: {len(manifest_rows)}")
    print(f"Errors: {len(errors)}")
    print(f"Output: {output_root}")
    print(f"Manifest: {manifest_path}")
    if errors:
        print("\nFailed rows:")
        for message in errors:
            print(f"  - {message}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
