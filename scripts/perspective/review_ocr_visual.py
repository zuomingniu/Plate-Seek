"""Local visual review of fixed-OCR results for paired plate crops.

Predictions and ground truth are masked by default in the GUI. Press T to
reveal them locally. Sensitive detailed results are saved under private/.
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
WINDOW = "Fixed OCR visual review"
DETAIL_FIELDS = [
    "image_id",
    "vehicle_id",
    "severity_level",
    "severity_score",
    "output_width_px",
    "output_height_px",
    "method",
    "ground_truth",
    "prediction",
    "exact_match",
    "edit_distance",
    "cer",
    "mean_confidence",
]


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--selection", choices=("severe", "lowres", "all"), default="severe")
    parser.add_argument("--limit", type=int, default=6)
    return parser.parse_args()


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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [
            {key: (value or "").strip() for key, value in row.items() if key}
            for row in csv.DictReader(handle)
            if any((value or "").strip() for value in row.values())
        ]


def read_rgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    encoded = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bgr


def load_ground_truth(path: Path) -> dict[str, str]:
    rows = read_csv(path)
    if not rows:
        raise ValueError("Ground-truth CSV is empty")
    columns = rows[0].keys()
    vehicle_column = "vehicle_id" if "vehicle_id" in columns else "vihicle_id"
    result = {}
    for row in rows:
        vehicle = row.get(vehicle_column, "")
        plate = normalize(row.get("plate_text", ""))
        if vehicle and plate:
            result[vehicle] = plate
    return result


def prediction_values(prediction: object) -> tuple[str, float]:
    text = normalize(prediction.plate if hasattr(prediction, "plate") else str(prediction))
    probabilities = np.asarray(
        prediction.char_probs if hasattr(prediction, "char_probs") else [],
        dtype=np.float32,
    )
    confidence = float(probabilities.mean()) if probabilities.size else float("nan")
    return text, confidence


def evaluate(method: str, manifest: dict[str, str], gt: str, prediction: object) -> dict[str, str]:
    text, confidence = prediction_values(prediction)
    distance = edit_distance(gt, text)
    return {
        "image_id": manifest["image_id"],
        "vehicle_id": manifest["vehicle_id"],
        "severity_level": manifest["severity_level"],
        "severity_score": manifest["severity_score"],
        "output_width_px": manifest["output_width_px"],
        "output_height_px": manifest["output_height_px"],
        "method": method,
        "ground_truth": gt,
        "prediction": text,
        "exact_match": str(text == gt),
        "edit_distance": str(distance),
        "cer": f"{distance / max(len(gt), 1):.6f}",
        "mean_confidence": f"{confidence:.6f}" if np.isfinite(confidence) else "",
    }


def write_private_results(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def image_panel(image: np.ndarray, x: int, y: int, width: int, height: int) -> tuple[np.ndarray, tuple[int, int]]:
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized = cv2.resize(
        image,
        (max(1, round(source_width * scale)), max(1, round(source_height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    y0 = (height - resized.shape[0]) // 2
    x0 = (width - resized.shape[1]) // 2
    panel[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
    return panel, (x, y)


def put_text(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float = 0.68,
    color: tuple[int, int, int] = (35, 35, 35),
    thickness: int = 2,
) -> None:
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_confidence_bar(canvas: np.ndarray, x: int, y: int, width: int, confidence: float) -> None:
    confidence = 0.0 if not np.isfinite(confidence) else max(0.0, min(1.0, confidence))
    cv2.rectangle(canvas, (x, y), (x + width, y + 14), (218, 218, 218), -1)
    cv2.rectangle(canvas, (x, y), (x + round(width * confidence), y + 14), (70, 150, 70), -1)


def dashboard(
    sample: dict[str, object],
    index: int,
    total: int,
    reveal_text: bool,
    summary: str,
) -> np.ndarray:
    canvas = np.full((720, 1200, 3), 250, dtype=np.uint8)
    manifest = sample["manifest"]
    baseline_result = sample["baseline_result"]
    homography_result = sample["homography_result"]

    put_text(canvas, f"{index + 1}/{total}  {manifest['image_id']}  {manifest['severity_level']}  score={float(manifest['severity_score']):.3f}", (28, 38), 0.78)
    put_text(canvas, f"rectified size: {manifest['output_width_px']}x{manifest['output_height_px']} px", (28, 70), 0.58, (95, 95, 95), 1)
    put_text(canvas, "BASELINE", (52, 116), 0.74)
    put_text(canvas, "HOMOGRAPHY", (652, 116), 0.74)

    left_panel, _ = image_panel(sample["baseline_bgr"], 30, 135, 540, 300)
    right_panel, _ = image_panel(sample["homography_bgr"], 630, 135, 540, 300)
    canvas[135:435, 30:570] = left_panel
    canvas[135:435, 630:1170] = right_panel

    gt = baseline_result["ground_truth"]
    baseline_prediction = baseline_result["prediction"]
    homography_prediction = homography_result["prediction"]
    if not reveal_text:
        gt = "*" * len(gt)
        baseline_prediction = "*" * len(baseline_prediction)
        homography_prediction = "*" * len(homography_prediction)

    for x, result, prediction in (
        (40, baseline_result, baseline_prediction),
        (640, homography_result, homography_prediction),
    ):
        exact = result["exact_match"] == "True"
        status_color = (45, 145, 45) if exact else (0, 115, 230)
        confidence = float(result["mean_confidence"] or "nan")
        put_text(canvas, f"GT:   {gt}", (x, 478), 0.72)
        put_text(canvas, f"Pred: {prediction}", (x, 512), 0.72)
        put_text(
            canvas,
            f"Exact={exact}   edit={result['edit_distance']}   CER={float(result['cer']):.3f}",
            (x, 548),
            0.64,
            status_color,
        )
        put_text(canvas, f"Mean confidence: {confidence:.4f}", (x, 580), 0.58, (70, 70, 70), 1)
        draw_confidence_bar(canvas, x, 595, 430, confidence)

    put_text(canvas, summary, (28, 650), 0.58, (70, 70, 70), 1)
    put_text(canvas, "Right/Space: next   Left: previous   T: show/hide text locally   Q: quit", (28, 692), 0.58, (70, 70, 70), 1)
    return canvas


def aggregate_summary(samples: list[dict[str, object]]) -> str:
    total = len(samples)
    baseline_exact = sum(sample["baseline_result"]["exact_match"] == "True" for sample in samples)
    homography_exact = sum(sample["homography_result"]["exact_match"] == "True" for sample in samples)
    baseline_cer = sum(float(sample["baseline_result"]["cer"]) for sample in samples) / max(total, 1)
    homography_cer = sum(float(sample["homography_result"]["cer"]) for sample in samples) / max(total, 1)
    return (
        f"Pilot summary: baseline exact {baseline_exact}/{total}, CER {baseline_cer:.3f} | "
        f"homography exact {homography_exact}/{total}, CER {homography_cer:.3f}"
    )


def main() -> int:
    args = parse_args()
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    root = args.dataset_root.resolve()
    manifest_path = root / "results" / "perspective_preliminary" / "perspective_manifest.csv"
    gt_path = root / "private" / "plate_text.csv"
    private_result_path = root / "private" / "results" / f"ocr_visual_{args.selection}_{args.limit}.csv"
    manifest = read_csv(manifest_path)
    ground_truth = load_ground_truth(gt_path)

    if args.selection == "severe":
        manifest.sort(key=lambda row: float(row["severity_score"]), reverse=True)
    elif args.selection == "lowres":
        manifest.sort(key=lambda row: int(row["output_width_px"]))
    else:
        manifest.sort(key=lambda row: row["image_id"])
    selected = manifest[: args.limit]

    rgb_images: list[np.ndarray] = []
    bgr_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for row in selected:
        baseline_rgb, baseline_bgr = read_rgb(root / Path(row["baseline_relpath"]))
        homography_rgb, homography_bgr = read_rgb(root / Path(row["homography_relpath"]))
        rgb_images.extend((baseline_rgb, homography_rgb))
        bgr_pairs.append((baseline_bgr, homography_bgr))

    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ImportError:
        from fast_plate_ocr.inference.plate_recognizer import LicensePlateRecognizer

    print(f"Loading fixed OCR: {MODEL_NAME} (CPU)")
    print(f"Visual pilot: selection={args.selection}, images={len(selected)}")
    recognizer = LicensePlateRecognizer(MODEL_NAME, device="cpu")
    predictions = recognizer.run(rgb_images, return_confidence=True)
    if len(predictions) != len(selected) * 2:
        raise RuntimeError("OCR returned an unexpected number of predictions")

    samples: list[dict[str, object]] = []
    detail_rows: list[dict[str, str]] = []
    for index, (row, bgr_pair) in enumerate(zip(selected, bgr_pairs)):
        vehicle_id = row["vehicle_id"]
        if vehicle_id not in ground_truth:
            raise ValueError(f"No non-empty ground truth for {vehicle_id}")
        gt = ground_truth[vehicle_id]
        baseline_result = evaluate("baseline", row, gt, predictions[index * 2])
        homography_result = evaluate("homography", row, gt, predictions[index * 2 + 1])
        detail_rows.extend((baseline_result, homography_result))
        samples.append(
            {
                "manifest": row,
                "baseline_bgr": bgr_pair[0],
                "homography_bgr": bgr_pair[1],
                "baseline_result": baseline_result,
                "homography_result": homography_result,
            }
        )

    write_private_results(private_result_path, detail_rows)
    summary = aggregate_summary(samples)
    print(summary)
    print(f"Private detailed results: {private_result_path}")
    print("GUI text is masked by default; press T to reveal it locally.")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1200, 720)
    index = 0
    reveal_text = False
    try:
        while True:
            cv2.imshow(WINDOW, dashboard(samples[index], index, len(samples), reveal_text, summary))
            key = cv2.waitKeyEx(0)
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("t"), ord("T")):
                reveal_text = not reveal_text
            elif key in (32, ord("d"), ord("D"), 2555904, 65363):
                index = min(len(samples) - 1, index + 1)
            elif key in (ord("a"), ord("A"), 2424832, 65361):
                index = max(0, index - 1)
    finally:
        cv2.destroyAllWindows()
    print("Visual review closed. Results remain saved locally under private/results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
