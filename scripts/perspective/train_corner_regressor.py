"""Train a small CPU-friendly CNN to regress four license-plate corners."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


CORNER_FIELDS = ["tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"]


def parse_args() -> argparse.Namespace:
    inferred_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=inferred_root)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=253)
    parser.add_argument("--model-name", default="tiny_corner_regressor.pt")
    return parser.parse_args()


class CornerDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict[str, str]]) -> None:
        self.root = root
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        image = cv2.imread(str(self.root / Path(row["image_relpath"])), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(row["image_relpath"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(np.transpose(image, (2, 0, 1))).contiguous()
        width = float(row["canvas_width"]) - 1.0
        height = float(row["canvas_height"]) - 1.0
        values = np.asarray([float(row[field]) for field in CORNER_FIELDS], dtype=np.float32)
        values[0::2] /= width
        values[1::2] /= height
        return image_tensor, torch.from_numpy(values)


class TinyCornerRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            # Preserve coarse spatial layout. A 1x1 global pool cannot encode
            # where the four corners moved and collapses toward a mean box.
            nn.AdaptiveAvgPool2d((3, 5)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 3 * 5, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.10),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 8),
            nn.Sigmoid(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(image))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, width: int = 160, height: int = 96) -> tuple[float, float]:
    model.eval()
    errors: list[float] = []
    scale = torch.tensor([width - 1, height - 1] * 4, dtype=torch.float32, device=device)
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        predictions = model(images)
        pixel_error = torch.linalg.vector_norm((predictions - targets).view(-1, 4, 2) * scale.view(1, 4, 2), dim=2)
        errors.extend(pixel_error.flatten().cpu().tolist())
    return float(np.mean(errors)), float(np.percentile(errors, 95))


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = args.dataset_root.resolve()
    manifest_path = root / "private" / "ml_rectifier" / "synthetic" / "synthetic_manifest.csv"
    rows = read_rows(manifest_path)
    grouped = {split: [row for row in rows if row["split"] == split] for split in ("train", "val", "test")}
    print({split: len(items) for split, items in grouped.items()})
    device = torch.device("cpu")
    loaders = {
        split: DataLoader(
            CornerDataset(root, items),
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=0,
        )
        for split, items in grouped.items()
    }

    model = TinyCornerRegressor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.02)
    model_dir = root / "private" / "ml_rectifier" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / args.model_name
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for images, targets in loaders["train"]:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(images)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        val_mean, val_p95 = evaluate(model, loaders["val"], device)
        train_loss = float(np.mean(losses))
        print(f"epoch {epoch:02d}: train_loss={train_loss:.6f}, val_corner_mae_px={val_mean:.3f}, val_p95_px={val_p95:.3f}")
        if val_mean < best_val:
            best_val = val_mean
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "canvas_width": 160,
                    "canvas_height": 96,
                    "seed": args.seed,
                    "best_val_corner_mae_px": best_val,
                },
                model_path,
            )

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test_mean, test_p95 = evaluate(model, loaders["test"], device)
    print(f"best validation corner MAE: {best_val:.3f} px")
    print(f"held-out test corner MAE: {test_mean:.3f} px; p95: {test_p95:.3f} px")
    print(f"Model: {model_path}")


if __name__ == "__main__":
    main()
