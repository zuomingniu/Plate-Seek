"""OpenALPR benchmark (end-to-end set) -> plate crops + manifest.

No licence request needed: the images and labels are on GitHub.
Normally just run `python scripts/setup.py openalpr` (download + this script).
Manual: python scripts/prepare_openalpr.py [--root <benchmarks>/endtoend]

Each image has one .txt line: "<file>\t<x>\t<y>\t<w>\t<h>\t<plate text>".
Regions: us (222 images), eu (108), br (114 labelled). Splits are assigned per
plate (region + text), so a plate photographed twice never lands in both val and
test (default 30% val / 70% test, fixed hash); OpenALPR has no official split.
Corners in the manifest are the axis-aligned box corners (no real quadrilateral).
"""

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from alpr import data as D


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="default: <data root>/raw/openalpr-benchmarks/endtoend")
    ap.add_argument("--regions", nargs="+", default=["us", "eu", "br"])
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--out", default=None, help="default: <data root>/openalpr_crops")
    args = ap.parse_args()

    root = Path(args.root) if args.root else D.data_root() / "raw" / "openalpr-benchmarks" / "endtoend"
    out = Path(args.out) if args.out else D.data_root() / "openalpr_crops"
    rows = []
    for region in args.regions:
        for txt in sorted((root / region).glob("*.txt")):
            line = txt.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
            if not line:
                continue
            parts = line[0].split("\t")
            if len(parts) < 6:
                continue
            fname, x, y, w, h, text = parts[0], *map(int, parts[1:5]), parts[5].strip()
            img_path = root / region / fname
            if not img_path.exists():
                continue
            img = D.imread_rgb(img_path)
            H, W = img.shape[:2]
            mx, my = int(w * args.margin), int(h * args.margin)
            cx0, cy0, cx1, cy1 = max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)
            image_id = f"openalpr_{region}_{Path(fname).stem}"
            D.imwrite_rgb(out / region / f"{image_id}.png", img[cy0:cy1, cx0:cx1])
            box = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32) - np.array([cx0, cy0], np.float32)
            plate_id = f"{region}_{text}"
            rows.append(
                {
                    "image_id": image_id,
                    "path": f"{out.name}/{region}/{image_id}.png",
                    "plate_text": text,
                    "plate_id": plate_id,
                    "split": "val" if zlib.crc32(plate_id.encode()) % 1000 < args.val_frac * 1000 else "test",
                    "source": f"openalpr_{region}",
                    "artifact": "clean",
                    "severity": "",
                    "corners": D.format_corners(box),
                }
            )
    if not rows:
        raise SystemExit(f"No labelled images found under {root}; manifest left unchanged. "
                         "Run python scripts/setup.py openalpr (downloads the benchmark first).")
    manifests = out.parent / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(manifests / "openalpr_crops.csv", index=False)
    print(df.groupby(["source", "split"]).size().to_string())
    print(f"-> {manifests / 'openalpr_crops.csv'}")


if __name__ == "__main__":
    main()
