"""Our own photos -> plate crops + manifest (after labelling with annotate.py).

    python scripts/prepare_own.py

Reads every data/own/labels_*.csv (full photos + 4 corners + text), crops each
plate with a wide margin (default one plate size per side) at native resolution, keeps the corners relative to the crop,
adds exposure time / ISO from capture_info.csv, and assigns train/val/test PER
VEHICLE (default 60/20/20, fixed seed, drawn separately per person), so all photos of
one car land in the same split and one person's new data never moves another's.
Writes data/own_crops/<image_id>.png and data/manifests/own_crops.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alpr import data as D
from alpr.own import split_vehicles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="*", help="default: all data/own/labels_*.csv")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="crop margin as a fraction of plate size (wide; the pipeline crops to box + 25%% before the OCR)")
    ap.add_argument("--split", nargs=3, type=float, default=[0.6, 0.2, 0.2], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=253)
    ap.add_argument("--skip-missing", action="store_true",
                    help="skip (and list) label rows whose image file is missing instead of stopping; "
                         "they still count in the split, so nobody's vehicles move")
    args = ap.parse_args()

    paths = [Path(p) for p in args.labels] if args.labels else sorted((D.data_root() / "own").glob("labels*.csv"))
    if not paths:
        raise SystemExit("no labels found: run scripts/annotate.py first (or copy labels_*.csv from the Drive)")
    labels = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths], ignore_index=True)
    labels = labels.drop_duplicates("image_id", keep="last")
    labels = labels[labels["corners"] != ""]  # discarded in annotate.py (x)
    clash = labels.groupby("plate_id")["plate_text"].nunique()
    if (clash > 1).any():
        raise SystemExit(f"different plate text for the same vehicle: {list(clash[clash > 1].index)}")
    info = {}
    for ci in (D.data_root() / "own" / "raw").rglob("capture_info.csv"):
        for r in pd.read_csv(ci).to_dict("records"):
            info[Path(r.pop("file")).stem] = r
    ids = labels["plate_id"].replace("", np.nan).fillna(labels["plate_text"])
    split_of = split_vehicles(ids, args.split, args.seed)  # per person: adding K / L never moves A's vehicles

    data_root = D.data_root()
    out_dir = data_root / "own_crops"
    missing = [r.image_id for r in labels.itertuples(index=False) if not D.resolve_data(r.path).exists()]
    if missing and not args.skip_missing:
        raise SystemExit(f"{len(missing)} labelled images are missing (first: {missing[:5]}); copy them from the "
                         "Drive, or rerun with --skip-missing to leave them out (their split stays reserved)")
    if missing:
        print(f"skipping {len(missing)} rows with no image file: {' '.join(missing)}")
        labels = labels[~labels["image_id"].isin(missing)]  # after split_vehicles: their split stays reserved
    rows = []
    for r in labels.itertuples(index=False):
        src = D.resolve_data(r.path)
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
                **info.get(src.stem, {}),  # exposure_s, iso, f_number, camera
            }
        )
    (data_root / "manifests").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(data_root / "manifests" / "own_crops.csv", index=False)
    print(f"{len(df)} crops, vehicles per split: {df.groupby('split')['plate_id'].nunique().to_dict()}")
    print(df.groupby(["split", "artifact"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
