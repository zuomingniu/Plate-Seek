"""Local four-corner annotation tool for the ECE253 ALPR dataset.

The tool keeps ``data/originals`` untouched, creates upright canonical copies in
``data/canonical``, and stores full-resolution coordinates in
``annotations/corners.csv``.

Typical usage::

    python tools/annotate_corners.py --dataset-root "C:\\path\\to\\alpr_collection_kit" --annotator Lexie

Click order: top-left, top-right, bottom-right, bottom-left.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
except ImportError as exc:  # pragma: no cover - only used for a friendly startup error
    raise SystemExit(
        "Missing annotation dependencies. Activate the annotation environment and run:\n"
        "  python -m pip install opencv-python pillow numpy\n"
        f"Original error: {exc}"
    ) from exc


FIELDS = [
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
POINT_NAMES = ["TL", "TR", "BR", "BL"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
WINDOW = "ALPR four-corner annotation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--annotator", default="Lexie")
    parser.add_argument("--start", help="start at an image id, e.g. V003_02")
    parser.add_argument("--limit", type=int, help="annotate at most this many images")
    parser.add_argument(
        "--check",
        action="store_true",
        help="check paths, image count and EXIF orientation without opening the GUI or writing files",
    )
    return parser.parse_args()


def load_rows(csv_path: Path) -> dict[str, dict[str, str]]:
    if not csv_path.exists():
        return {}
    rows: dict[str, dict[str, str]] = {}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            image_id = (row.get("image_id") or "").strip()
            if image_id:
                rows[image_id] = {key: (value or "") for key, value in row.items() if key}
    return rows


def save_rows(csv_path: Path, rows: dict[str, dict[str, str]]) -> None:
    """Atomically rewrite the CSV so every confirmed image is immediately safe."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = FIELDS
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8-sig", dir=csv_path.parent, delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for image_id in sorted(rows):
            writer.writerow({key: rows[image_id].get(key, "") for key in fieldnames})
        temp_path = Path(handle.name)
    temp_path.replace(csv_path)


def discover_images(originals: Path) -> list[Path]:
    files = sorted(
        path
        for path in originals.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    ids = [path.stem for path in files]
    duplicates = sorted({image_id for image_id in ids if ids.count(image_id) > 1})
    if duplicates:
        raise SystemExit(
            "Duplicate image stems are not supported because image_id must be unique: "
            + ", ".join(duplicates[:5])
        )
    return files


def ensure_canonical(source: Path, originals: Path, canonical_root: Path) -> tuple[Path, np.ndarray]:
    relative = source.relative_to(originals)
    destination = canonical_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not destination.exists():
        with Image.open(source) as opened:
            orientation = int(opened.getexif().get(274, 1) or 1)
            if orientation == 1:
                # Exact copy: no resampling and no JPEG generation loss.
                shutil.copy2(source, destination)
            else:
                upright = ImageOps.exif_transpose(opened).convert("RGB")
                if destination.suffix.lower() in {".jpg", ".jpeg"}:
                    upright.save(destination, quality=95, optimize=True)
                else:
                    upright.save(destination)

    with Image.open(destination) as opened:
        upright_array = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
    return destination, cv2.cvtColor(upright_array, cv2.COLOR_RGB2BGR)


def fit_image(image: np.ndarray, max_width: int = 1050, max_height: int = 620) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return image.copy(), scale
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def draw_status(canvas: np.ndarray, lines: list[str]) -> None:
    y = 28
    for line in lines:
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 1, cv2.LINE_AA)
        y += 27


def select_plate_center(image: np.ndarray, label: str) -> tuple[str, tuple[float, float] | None]:
    shown, scale = fit_image(image)
    click: list[tuple[int, int]] = []

    def callback(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            click[:] = [(x, y)]

    cv2.setMouseCallback(WINDOW, callback)
    while True:
        canvas = shown.copy()
        if click:
            cv2.drawMarker(canvas, click[0], (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
        draw_status(
            canvas,
            [
                f"{label} | click plate center",
                "S skip | Q save and quit",
            ],
        )
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(25) & 0xFF
        if key == ord("q"):
            return "quit", None
        if key == ord("s"):
            return "skip", None
        if click:
            return "ok", (click[0][0] / scale, click[0][1] / scale)


def crop_around_center(image: np.ndarray, center: tuple[float, float]) -> tuple[np.ndarray, int, int]:
    height, width = image.shape[:2]
    crop_width = min(width, max(500, round(width * 0.45)))
    crop_height = min(height, max(350, round(height * 0.38)))
    cx, cy = center
    x0 = round(cx - crop_width / 2)
    y0 = round(cy - crop_height / 2)
    x0 = max(0, min(x0, width - crop_width))
    y0 = max(0, min(y0, height - crop_height))
    return image[y0 : y0 + crop_height, x0 : x0 + crop_width], x0, y0


def valid_quad(points: list[tuple[float, float]], width: int, height: int) -> tuple[bool, str]:
    if len(points) != 4:
        return False, "Need exactly four points"
    array = np.asarray(points, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        return False, "A coordinate is not finite"
    if np.any(array[:, 0] < 0) or np.any(array[:, 0] >= width) or np.any(array[:, 1] < 0) or np.any(array[:, 1] >= height):
        return False, "A point is outside the image"
    contour = np.round(array).astype(np.int32).reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour):
        return False, "Polygon crosses or is not convex; redo in TL, TR, BR, BL order"
    if abs(cv2.contourArea(array)) < 25:
        return False, "Polygon is too small"
    return True, ""


def select_corners(
    image: np.ndarray,
    center: tuple[float, float],
    label: str,
) -> tuple[str, list[tuple[float, float]]]:
    crop, x0, y0 = crop_around_center(image, center)
    shown, scale = fit_image(crop, max_width=1050, max_height=650)
    local_points: list[tuple[float, float]] = []
    message = ""

    def callback(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(local_points) < 4:
            local_points.append((x / scale, y / scale))

    cv2.setMouseCallback(WINDOW, callback)
    while True:
        canvas = shown.copy()
        display_points = [(round(x * scale), round(y * scale)) for x, y in local_points]
        for index, point in enumerate(display_points):
            cv2.circle(canvas, point, 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                POINT_NAMES[index],
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        if len(display_points) >= 2:
            cv2.polylines(canvas, [np.asarray(display_points, np.int32)], len(display_points) == 4, (0, 255, 0), 2)

        next_point = POINT_NAMES[len(local_points)] if len(local_points) < 4 else "done - inspect polygon"
        lines = [
            f"{label} | click {next_point}",
            "Enter confirm | Backspace undo | R redo | C recenter | S skip | Q quit",
        ]
        if message:
            lines.append(message)
        draw_status(canvas, lines)
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(25) & 0xFF

        if key == ord("q"):
            return "quit", []
        if key == ord("s"):
            return "skip", []
        if key == ord("c"):
            return "recenter", []
        if key == ord("r"):
            local_points.clear()
            message = ""
        elif key in {8, 127} and local_points:
            local_points.pop()
            message = ""
        elif key in {10, 13}:
            full_points = [(x + x0, y + y0) for x, y in local_points]
            ok, message = valid_quad(full_points, image.shape[1], image.shape[0])
            if ok:
                return "ok", full_points


def blank_row(image_id: str, canonical_relpath: str, width: int, height: int, annotator: str) -> dict[str, str]:
    row = {field: "" for field in FIELDS}
    row.update(
        {
            "image_id": image_id,
            "canonical_relpath": canonical_relpath,
            "width_px": str(width),
            "height_px": str(height),
            "annotator": annotator,
        }
    )
    return row


def row_has_complete_corners(row: dict[str, str]) -> bool:
    return all((row.get(name) or "").strip() for name in (
        "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"
    ))


def main() -> int:
    args = parse_args()
    root = args.dataset_root.resolve()
    originals = root / "data" / "originals"
    canonical_root = root / "data" / "canonical"
    csv_path = root / "annotations" / "corners.csv"
    if not originals.is_dir():
        raise SystemExit(f"Original image folder not found: {originals}")

    images = discover_images(originals)
    if not images:
        raise SystemExit(f"No JPG/JPEG/PNG images found under: {originals}")
    rows = load_rows(csv_path)

    remaining = [path for path in images if not row_has_complete_corners(rows.get(path.stem, {}))]
    print(f"Dataset: {root}")
    print(f"Found {len(images)} images; {len(images) - len(remaining)} complete; {len(remaining)} remaining")
    print(f"CSV: {csv_path}")

    if args.check:
        orientation_counts: dict[int, int] = {}
        for path in images:
            with Image.open(path) as opened:
                orientation = int(opened.getexif().get(274, 1) or 1)
                orientation_counts[orientation] = orientation_counts.get(orientation, 0) + 1
        print("EXIF orientations: " + ", ".join(f"{key}={value}" for key, value in sorted(orientation_counts.items())))
        print("Check complete. No image or CSV was changed.")
        return 0

    backup_path = csv_path.with_name("corners.before_annotation.csv")
    if csv_path.exists() and not backup_path.exists():
        shutil.copy2(csv_path, backup_path)
        print(f"Created CSV backup: {backup_path}")

    todo = list(remaining)
    if args.start:
        start_index = next(
            (index for index, path in enumerate(todo) if path.stem == args.start or path.stem.startswith(args.start + "_")),
            None,
        )
        if start_index is None:
            raise SystemExit(f"--start image/vehicle id is not in the remaining list: {args.start}")
        todo = todo[start_index:]
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be at least 1")
        todo = todo[: args.limit]

    print(f"Images selected for this run: {len(todo)}")
    if not todo:
        print("Nothing to annotate.")
        return 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1100, 720)
    try:
        for index, source in enumerate(todo, start=1):
            image_id = source.stem
            canonical_path, image = ensure_canonical(source, originals, canonical_root)
            height, width = image.shape[:2]
            canonical_relpath = canonical_path.relative_to(root).as_posix()
            label = f"{index}/{len(todo)} {image_id}"
            print(f"[{index}/{len(todo)}] {image_id}")

            while True:
                action, center = select_plate_center(image, label)
                if action == "quit":
                    print("Saved. Annotation stopped by user.")
                    return 0
                if action == "skip":
                    break

                assert center is not None
                action, points = select_corners(image, center, label)
                if action == "quit":
                    print("Saved. Annotation stopped by user.")
                    return 0
                if action == "recenter":
                    continue
                if action == "skip":
                    break

                row = blank_row(image_id, canonical_relpath, width, height, args.annotator)
                coordinate_names = ["tl", "tr", "br", "bl"]
                for name, (x, y) in zip(coordinate_names, points):
                    row[f"{name}_x"] = f"{x:.2f}"
                    row[f"{name}_y"] = f"{y:.2f}"
                rows[image_id] = row
                save_rows(csv_path, rows)
                print("  saved")
                break
    finally:
        cv2.destroyAllWindows()

    print(f"Finished. Labels saved to: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
