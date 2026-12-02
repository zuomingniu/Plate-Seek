"""Create privacy-local visual checks for the learned corner regressor."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from train_corner_regressor import CORNER_FIELDS, TinyCornerRegressor


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--count", type=int, default=6)
    return parser.parse_args()


def panel(image: np.ndarray, title: str, width: int = 480, height: int = 300) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    available = height - 42
    scale = min(width / image.shape[1], available / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_NEAREST if scale > 2 else cv2.INTER_CUBIC,
    )
    x0 = (width - resized.shape[1]) // 2
    y0 = 38 + (available - resized.shape[0]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    cv2.putText(canvas, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 35, 35), 2, cv2.LINE_AA)
    return canvas


def predict(model: TinyCornerRegressor, image: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        normalized = model(tensor)[0].cpu().numpy().reshape(4, 2)
    normalized[:, 0] *= image.shape[1] - 1
    normalized[:, 1] *= image.shape[0] - 1
    return normalized.astype(np.float32)


def learned_rectification(image: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    destination = np.asarray([[0, 0], [127, 0], [127, 63], [0, 63]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(predicted.astype(np.float32), destination)
    return cv2.warpPerspective(image, matrix, (128, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main() -> None:
    args = parse_args()
    root = args.dataset_root.resolve()
    model_path = args.model if args.model.is_absolute() else root / args.model
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = TinyCornerRegressor()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    manifest_path = root / "private" / "ml_rectifier" / "synthetic" / "synthetic_manifest.csv"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle) if row["split"] == "test"]

    evaluated: list[tuple[float, dict[str, str], np.ndarray, np.ndarray, np.ndarray]] = []
    for row in rows:
        image = cv2.imread(str(root / Path(row["image_relpath"])), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(row["image_relpath"])
        truth = np.asarray([float(row[field]) for field in CORNER_FIELDS], dtype=np.float32).reshape(4, 2)
        prediction = predict(model, image)
        error = float(np.linalg.norm(prediction - truth, axis=1).mean())
        evaluated.append((error, row, image, truth, prediction))
    evaluated.sort(key=lambda item: item[0])

    count = min(args.count, len(evaluated))
    positions = np.linspace(0, len(evaluated) - 1, count, dtype=int)
    output_root = root / "private" / "ml_rectifier" / "visuals" / model_path.stem
    output_root.mkdir(parents=True, exist_ok=True)
    for rank, position in enumerate(positions, start=1):
        error, row, image, truth, prediction = evaluated[position]
        overlay = image.copy()
        cv2.polylines(overlay, [np.round(truth).astype(np.int32)], True, (0, 210, 0), 2, cv2.LINE_AA)
        cv2.polylines(overlay, [np.round(prediction).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
        for point in np.round(truth).astype(np.int32):
            cv2.circle(overlay, tuple(point), 3, (0, 210, 0), -1, cv2.LINE_AA)
        for point in np.round(prediction).astype(np.int32):
            cv2.circle(overlay, tuple(point), 3, (0, 0, 255), -1, cv2.LINE_AA)
        learned = learned_rectification(image, prediction)
        target = cv2.imread(str(root / Path(row["source_relpath"])), cv2.IMREAD_COLOR)
        if target is None:
            raise FileNotFoundError(row["source_relpath"])
        dashboard = np.hstack(
            [
                panel(overlay, f"Synthetic input | GT green, prediction red | MAE {error:.2f}px"),
                panel(learned, "Learned rectification"),
                panel(target, "Canonical target"),
            ]
        )
        output_path = output_root / f"rank_{rank:02d}_{row['sample_id']}.jpg"
        cv2.imwrite(str(output_path), dashboard, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"{output_path.name}: vehicle={row['vehicle_id']}, corner_MAE={error:.3f}px")
    print(f"Visuals: {output_root}")


if __name__ == "__main__":
    main()
