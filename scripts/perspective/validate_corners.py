"""Validate ALPR four-corner annotations and generate visual overlays.

This script is read-only with respect to the dataset and annotation CSV. It
creates a report under ``results/corner_validation``.

VS Code terminal usage::

    python tools/validate_corners.py

The script location is used to infer the dataset root. Use ``--dataset-root``
only if the script is stored elsewhere.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependencies. In VS Code select the alpr-annotate interpreter, or run:\n"
        "  conda run -n alpr-annotate python tools/validate_corners.py\n"
        f"Original error: {exc}"
    ) from exc


REQUIRED_FIELDS = [
    "image_id",
    "canonical_relpath",
    "width_px",
    "height_px",
    "tl_x",
    "tl_y",
    "tr_x",
    "tr_y",
    "br_x",
    "br_y",
    "bl_x",
    "bl_y",
    "annotator",
]
COORDINATE_FIELDS = [
    "tl_x",
    "tl_y",
    "tr_x",
    "tr_y",
    "br_x",
    "br_y",
    "bl_x",
    "bl_y",
]
POINT_NAMES = ["TL", "TR", "BR", "BL"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
REPORT_FIELDS = [
    "image_id",
    "status",
    "errors",
    "warnings",
    "canonical_relpath",
    "width_px",
    "height_px",
    "quad_area_px",
    "image_area_ratio",
    "mean_plate_width_px",
    "mean_plate_height_px",
    "aspect_proxy",
    "annotator",
]


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument(
        "--overlays",
        choices=("all", "issues", "none"),
        default="all",
        help="which corner overlay images to save (default: all)",
    )
    parser.add_argument("--verbose", action="store_true", help="print PASS rows as well")
    return parser.parse_args()


def discover_images(originals: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(originals.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in result:
                raise SystemExit(f"Duplicate image_id from file stems: {path.stem}")
            result[path.stem] = path
    return result


def read_csv(csv_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        rows = [{key: (value or "").strip() for key, value in row.items() if key} for row in reader]
    return rows, header


def polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def is_convex(points: np.ndarray) -> bool:
    cross_values = []
    for index in range(4):
        a = points[index]
        b = points[(index + 1) % 4]
        c = points[(index + 2) % 4]
        first = b - a
        second = c - b
        cross_values.append(float(first[0] * second[1] - first[1] * second[0]))
    return all(value > 0 for value in cross_values) or all(value < 0 for value in cross_values)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def make_result(image_id: str, row: dict[str, str] | None = None) -> dict[str, str]:
    result = {field: "" for field in REPORT_FIELDS}
    result["image_id"] = image_id
    if row:
        for field in ("canonical_relpath", "width_px", "height_px", "annotator"):
            result[field] = row.get(field, "")
    return result


def load_upright_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_overlay(
    image_path: Path,
    output_path: Path,
    image_id: str,
    status: str,
    points: np.ndarray,
    messages: list[str],
) -> None:
    image = load_upright_bgr(image_path)
    height, width = image.shape[:2]
    scale = min(1400 / max(width, height), 1.0)
    if scale < 1.0:
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    shown_points = np.round(points * scale).astype(np.int32)
    color = {"PASS": (0, 200, 0), "WARN": (0, 165, 255), "ERROR": (0, 0, 255)}[status]
    cv2.polylines(image, [shown_points], True, color, 3, cv2.LINE_AA)
    for name, point in zip(POINT_NAMES, shown_points):
        p = (int(point[0]), int(point[1]))
        cv2.circle(image, p, 7, color, -1, cv2.LINE_AA)
        cv2.putText(image, name, (p[0] + 9, p[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    display_lines = [f"{image_id} | {status}"] + messages[:3]
    y = 30
    for line in display_lines:
        safe_line = line[:120]
        cv2.putText(image, safe_line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, safe_line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)
        y += 27

    output_path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise RuntimeError(f"Failed to encode overlay: {output_path}")
    encoded.tofile(output_path)


def validate_row(root: Path, image_id: str, row: dict[str, str]) -> tuple[dict[str, str], np.ndarray | None, Path | None]:
    errors: list[str] = []
    warnings: list[str] = []
    result = make_result(image_id, row)

    missing = [field for field in REQUIRED_FIELDS if not row.get(field, "")]
    if missing:
        errors.append("Missing fields: " + ", ".join(missing))

    points: np.ndarray | None = None
    try:
        values = [float(row[field]) for field in COORDINATE_FIELDS]
        points = np.asarray(values, dtype=np.float64).reshape(4, 2)
        if not np.all(np.isfinite(points)):
            raise ValueError("non-finite coordinate")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"Invalid coordinates: {exc}")

    declared_width = declared_height = 0
    try:
        declared_width = int(float(row.get("width_px", "")))
        declared_height = int(float(row.get("height_px", "")))
        if declared_width < 1 or declared_height < 1:
            raise ValueError("dimensions must be positive")
    except ValueError as exc:
        errors.append(f"Invalid width/height: {exc}")

    relative_text = row.get("canonical_relpath", "")
    canonical_path = root / Path(relative_text.replace("/", "\\")) if relative_text else None
    actual_width = actual_height = 0
    if canonical_path is None or not canonical_path.is_file():
        errors.append(f"Canonical image not found: {relative_text or '<empty>'}")
    else:
        try:
            with Image.open(canonical_path) as opened:
                actual_width, actual_height = ImageOps.exif_transpose(opened).size
            if declared_width and declared_height and (declared_width, declared_height) != (actual_width, actual_height):
                errors.append(
                    f"Dimension mismatch: CSV={declared_width}x{declared_height}, image={actual_width}x{actual_height}"
                )
        except OSError as exc:
            errors.append(f"Cannot read canonical image: {exc}")

    if points is not None:
        check_width = actual_width or declared_width
        check_height = actual_height or declared_height
        if check_width and check_height:
            outside = [
                POINT_NAMES[index]
                for index, (x, y) in enumerate(points)
                if not (0 <= x < check_width and 0 <= y < check_height)
            ]
            if outside:
                errors.append("Corners outside image: " + ", ".join(outside))

        if len({(round(float(x), 6), round(float(y), 6)) for x, y in points}) != 4:
            errors.append("Duplicate corner coordinates")

        signed_area = polygon_area(points)
        area = abs(signed_area)
        result["quad_area_px"] = f"{area:.2f}"
        if signed_area <= 0:
            errors.append("Corner order is not clockwise TL,TR,BR,BL")
        if not is_convex(points):
            errors.append("Quadrilateral is crossed or non-convex")
        if area < 25:
            errors.append("Quadrilateral area is too small")

        top = distance(points[0], points[1])
        right = distance(points[1], points[2])
        bottom = distance(points[2], points[3])
        left = distance(points[3], points[0])
        side_lengths = [top, right, bottom, left]
        if min(side_lengths) < 3:
            errors.append("At least one plate edge is shorter than 3 px")
        mean_width = (top + bottom) / 2
        mean_height = (left + right) / 2
        result["mean_plate_width_px"] = f"{mean_width:.2f}"
        result["mean_plate_height_px"] = f"{mean_height:.2f}"
        if mean_height > 0:
            aspect = mean_width / mean_height
            result["aspect_proxy"] = f"{aspect:.3f}"
            if aspect < 1.0 or aspect > 12.0:
                warnings.append(f"Unusual plate aspect proxy: {aspect:.2f}")

        image_area = (actual_width or declared_width) * (actual_height or declared_height)
        if image_area > 0:
            ratio = area / image_area
            result["image_area_ratio"] = f"{ratio:.8f}"
            if ratio < 0.00001:
                warnings.append(f"Very small plate polygon relative to image: {ratio:.2e}")
            elif ratio > 0.5:
                warnings.append(f"Very large plate polygon relative to image: {ratio:.2%}")

        top_mid_y = (points[0, 1] + points[1, 1]) / 2
        bottom_mid_y = (points[2, 1] + points[3, 1]) / 2
        left_mid_x = (points[0, 0] + points[3, 0]) / 2
        right_mid_x = (points[1, 0] + points[2, 0]) / 2
        if top_mid_y >= bottom_mid_y:
            warnings.append("Top edge is not above bottom edge; verify point labels")
        if left_mid_x >= right_mid_x:
            warnings.append("Left edge is not left of right edge; verify point labels")

    status = "ERROR" if errors else ("WARN" if warnings else "PASS")
    result["status"] = status
    result["errors"] = " | ".join(errors)
    result["warnings"] = " | ".join(warnings)
    return result, points, canonical_path


def write_report(path: Path, results: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(results)


def main() -> int:
    args = parse_args()
    root = args.dataset_root.resolve()
    originals = root / "data" / "originals"
    csv_path = root / "annotations" / "corners.csv"
    output_root = root / "results" / "corner_validation"
    overlay_root = output_root / "overlays"

    if not originals.is_dir():
        raise SystemExit(f"Original image folder not found: {originals}")
    if not csv_path.is_file():
        raise SystemExit(f"Annotation CSV not found: {csv_path}")

    source_images = discover_images(originals)
    rows, header = read_csv(csv_path)
    missing_columns = [field for field in REQUIRED_FIELDS if field not in header]
    if missing_columns:
        raise SystemExit("CSV header is missing required columns: " + ", ".join(missing_columns))

    output_root.mkdir(parents=True, exist_ok=True)
    if args.overlays != "none":
        overlay_root.mkdir(parents=True, exist_ok=True)

    id_counts = Counter(row.get("image_id", "") for row in rows if row.get("image_id", ""))
    row_map = {row.get("image_id", ""): row for row in rows if row.get("image_id", "")}
    results: list[dict[str, str]] = []

    for image_id in sorted(source_images):
        row = row_map.get(image_id)
        if row is None:
            result = make_result(image_id)
            result.update({"status": "ERROR", "errors": "No CSV annotation row"})
            results.append(result)
            print(f"ERROR {image_id}: no CSV annotation row")
            continue

        result, points, canonical_path = validate_row(root, image_id, row)
        if id_counts[image_id] > 1:
            result["status"] = "ERROR"
            duplicate_message = f"Duplicate CSV rows: {id_counts[image_id]}"
            result["errors"] = " | ".join(filter(None, [result["errors"], duplicate_message]))

        results.append(result)
        status = result["status"]
        messages = [message for message in (result["errors"], result["warnings"]) if message]
        if args.verbose or status != "PASS":
            print(f"{status:5} {image_id}: {'; '.join(messages) if messages else 'OK'}")

        should_overlay = args.overlays == "all" or (args.overlays == "issues" and status != "PASS")
        if should_overlay and points is not None and canonical_path is not None and canonical_path.is_file():
            try:
                save_overlay(
                    canonical_path,
                    overlay_root / f"{image_id}.jpg",
                    image_id,
                    status,
                    points,
                    messages,
                )
            except Exception as exc:  # keep the validation report even if one preview fails
                result["status"] = "ERROR"
                result["errors"] = " | ".join(filter(None, [result["errors"], f"Overlay failed: {exc}"]))
                print(f"ERROR {image_id}: overlay failed: {exc}")

    extra_ids = sorted(set(row_map) - set(source_images))
    for image_id in extra_ids:
        result = make_result(image_id, row_map[image_id])
        result.update({"status": "ERROR", "errors": "CSV row has no matching original image"})
        results.append(result)
        print(f"ERROR {image_id}: CSV row has no matching original image")

    results.sort(key=lambda item: item["image_id"])
    report_path = output_root / "validation_report.csv"
    write_report(report_path, results)
    counts = Counter(result["status"] for result in results)
    complete_rows = len(set(row_map) & set(source_images))
    summary_lines = [
        "ALPR corner annotation validation",
        f"Dataset root: {root}",
        f"Original images: {len(source_images)}",
        f"CSV rows with image_id: {len(row_map)}",
        f"Matched image/CSV rows: {complete_rows}",
        f"PASS: {counts['PASS']}",
        f"WARN: {counts['WARN']}",
        f"ERROR: {counts['ERROR']}",
        f"Report: {report_path}",
        f"Overlays: {overlay_root if args.overlays != 'none' else 'not generated'}",
    ]
    summary_path = output_root / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(summary_lines))
    if counts["ERROR"]:
        print("\nResult: FAILED - fix ERROR rows, then run the validator again.")
        return 1
    if counts["WARN"]:
        print("\nResult: PASSED WITH WARNINGS - inspect WARN overlays before using the labels.")
        return 0
    print("\nResult: PASSED - still review overlays for corner placement quality.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
