"""Our own photos -> plate crops + manifest (after labelling with annotate.py).

    python scripts/prepare_own.py --labels data/own/labels.csv

Reads the labels written by annotate.py (full photos + 4 corners + text),
crops each plate with a margin, keeps the corners relative to the crop, and
assigns train/val/test BY PLATE ID (default 60/20/20, fixed seed), so all
photos of one plate land in the same split. Writes
data/own_crops/<image_id>.png and data/manifests/own_crops.csv.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from alpr import data as D


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/own/labels.csv")
    ap.add_argument("--margin", type=float, default=0.25, help="crop margin as a fraction of plate size")
    ap.add_argument("--split", nargs=3, type=float, default=[0.6, 0.2, 0.2], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=253)
    args = ap.parse_args()

    root = D.repo_root()
    labels = pd.read_csv(root / args.labels if not Path(args.labels).is_absolute() else args.labels,
                         dtype=str, keep_default_na=False)
    ids = sorted(set(labels["plate_id"].replace("", np.nan).fillna(labels["plate_text"])))
    random.Random(args.seed).shuffle(ids)
    n_train = round(len(ids) * args.split[0])
    n_val = round(len(ids) * args.split[1])
    split_of = {pid: ("train" if i < n_train else "val" if i < n_train + n_val else "test") for i, pid in enumerate(ids)}

    data_root = D.data_root()
    out_dir = data_root / "own_crops"
    rows = []
    for r in labels.itertuples(index=False):
        src = Path(r.path)
        src = src if src.is_absolute() else root / src
        img = D.imread_rgb(src)
        corners = D.parse_corners(r.corners)
        if corners is None:
            continue
        H, W = img.shape[:2]
        (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
        mx, my = (x1 - x0) * args.margin, (y1 - y0) * args.margin
        cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
        cx1, cy1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
        D.imwrite_rgb(out_dir / f"{r.image_id}.png", img[cy0:cy1, cx0:cx1])
        pid = r.plate_id or r.plate_text
        rows.append(
            {
                "image_id": r.image_id,
                "path": f"own_crops/{r.image_id}.png",
                "plate_text": r.plate_text,
                "plate_id": pid,
                "split": split_of[pid],
                "source": "own",
                "artifact": r.artifact,
                "severity": r.severity,
                "corners": D.format_corners(corners - np.array([cx0, cy0], np.float32)),
            }
        )
    (data_root / "manifests").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(data_root / "manifests" / "own_crops.csv", index=False)
    print(f"{len(df)} crops, plates per split: {df.groupby('split')['plate_id'].nunique().to_dict()}")


if __name__ == "__main__":
    main()
