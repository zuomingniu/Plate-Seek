"""Dataset manifests and image I/O.

Every dataset (OpenALPR, UC3M-LP, our own photos) is converted ONCE into a
manifest CSV with the columns below. All experiments read manifests only, so
the three of us never write dataset-specific loading code twice.

Manifest columns
----------------
image_id    unique id (string)
path        image path, relative to the data root (or absolute)
plate_text  ground-truth plate string ('*' = masked character in UC3M-LP; private for own photos)
plate_id    identity used for leakage-free splits / bootstrap (default = plate_text)
split       train | val | test   (own photos: train = adaptation split)
source      openalpr_us | openalpr_eu | openalpr_br | uc3m | own
artifact    clean | day | night (public) ; own: clean | blur | perspective | lowlight | blur+perspective | lowlight+blur | lowlight+perspective
severity    free text, e.g. "yaw30" or "night"
corners     8 numbers "x1 y1 x2 y2 x3 y3 x4 y4", order TL TR BR BL, image coords
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["image_id", "path", "plate_text"]
OPTIONAL_COLUMNS = {
    "plate_id": "",
    "split": "test",
    "source": "unknown",
    "artifact": "clean",
    "severity": "",
    "corners": "",
}


@dataclass
class Sample:
    image_id: str
    image: np.ndarray  # RGB uint8, HxWx3
    plate_text: str
    plate_id: str
    split: str
    source: str
    artifact: str = "clean"
    severity: str = ""
    corners: np.ndarray | None = None  # (4, 2) float32, TL TR BR BL


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def data_root(cfg: dict | None = None) -> Path:
    """Data root: env ALPR_DATA_ROOT > cfg.data.root > <repo>/data."""
    env = os.environ.get("ALPR_DATA_ROOT")
    if env:
        return Path(env)
    root = Path(((cfg or {}).get("data") or {}).get("root", "data"))
    return root if root.is_absolute() else repo_root() / root


def rel_to_data(path: str | Path) -> str:
    """Path stored in label files: relative to the data root when inside it, so the
    same labels work on every teammate's computer."""
    path = Path(path).resolve()
    try:
        return path.relative_to(data_root().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_data(path: str | Path) -> Path:
    """Inverse of rel_to_data (also accepts older repo-relative paths like data/own/...)."""
    p = Path(path)
    if p.is_absolute():
        return p
    for base in (data_root(), repo_root()):
        if (base / p).exists():
            return base / p
    return data_root() / p


def imread_rgb(path: str | Path) -> np.ndarray:
    """Read an image as RGB uint8. Works with non-ASCII Windows paths."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite_rgb(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"Cannot encode image: {path}")
    buf.tofile(str(path))


def parse_corners(value) -> np.ndarray | None:
    if value is None:
        return None
    text = str(value).replace(",", " ").strip()
    if not text or text.lower() == "nan":
        return None
    nums = [float(v) for v in text.split()]
    if len(nums) != 8:
        raise ValueError(f"corners must have 8 numbers, got {len(nums)}: {value!r}")
    return np.asarray(nums, dtype=np.float32).reshape(4, 2)


def format_corners(corners: np.ndarray | None) -> str:
    if corners is None:
        return ""
    return " ".join(f"{v:.1f}" for v in np.asarray(corners).reshape(-1))


def load_manifest(
    path: str | Path,
    split: str | list[str] | None = None,
    sources: list[str] | None = None,
    limit: int | None = None,
    artifacts: list[str] | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for col, default in OPTIONAL_COLUMNS.items():
        if col not in df.columns:
            df[col] = default
    df.loc[df["plate_id"] == "", "plate_id"] = df["plate_text"]
    if split is not None:
        splits = [split] if isinstance(split, str) else list(split)
        df = df[df["split"].isin(splits)]
    if sources:
        df = df[df["source"].isin(sources)]
    if artifacts:
        df = df[df["artifact"].isin(artifacts)]
    if limit:
        df = df.head(int(limit))
    return df.reset_index(drop=True)


def iter_samples(df: pd.DataFrame, root: str | Path) -> Iterator[Sample]:
    root = Path(root)
    for row in df.itertuples(index=False):
        p = Path(row.path)
        yield Sample(
            image_id=str(row.image_id),
            image=imread_rgb(p if p.is_absolute() else root / p),
            plate_text=str(row.plate_text),
            plate_id=str(row.plate_id),
            split=str(row.split),
            source=str(row.source),
            artifact=str(row.artifact),
            severity=str(row.severity),
            corners=parse_corners(row.corners),
        )
