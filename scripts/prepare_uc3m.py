"""UC3M-LP (CC BY 4.0, Spanish plates) -> plate crops + manifest.

Download in a browser (no request, but the site blocks scripts):
https://doi.org/10.21950/OS5W4Z (UC3M-LP.zip, ~4.5 GB). Extract so that
data/raw/UC3M-LP/train/*.jpg|json and data/raw/UC3M-LP/test/*.jpg|json exist, then
    python scripts/prepare_uc3m.py            (or: python scripts/setup.py uc3m)

Per plate the JSON gives lp_id (e.g. "AD-24*0JV*"), a 4-point polygon and
character boxes. lp_id = <type><light>-<plate>: type A..E, light D (day) or
N (night). For privacy two characters of every plate are masked in the image
and marked '*' in the label; scoring (alpr.metrics.visible_pair) ignores them.
Splits: official test -> test; official train -> train/val (val-frac, by plate).
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from alpr import data as D


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="default: <data root>/raw/UC3M-LP")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--types", default="A", help="plate types to keep (A = standard one-row white plate)")
    ap.add_argument("--seed", type=int, default=253)
    ap.add_argument("--out", default=None, help="default: <data root>/uc3m_crops")
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    root = Path(args.root) if args.root else D.data_root() / "raw" / "UC3M-LP"
    out = Path(args.out) if args.out else D.data_root() / "uc3m_crops"
    rows = []
    for official in ["train", "test"]:
        folder = root / official
        if not folder.exists():
            continue
        for js in sorted(folder.glob("*.json")):
            ann = json.loads(js.read_text(encoding="utf-8"))
            img_path = folder / ann.get("imagePath", js.with_suffix(".jpg").name)
            if not img_path.exists():
                img_path = js.with_suffix(".jpg")
            img = None
            for k, lp in enumerate(ann.get("lps", [])):
                code, _, text = lp["lp_id"].partition("-")
                if len(code) < 2 or code[0] not in args.types:
                    continue
                if img is None:
                    img = D.imread_rgb(img_path)
                H, W = img.shape[:2]
                poly = np.asarray(lp["poly_coord"], np.float32)
                # order corners TL, TR, BR, BL
                s, d = poly.sum(1), np.diff(poly, axis=1).ravel()
                corners = np.array([poly[s.argmin()], poly[d.argmin()], poly[s.argmax()], poly[d.argmax()]], np.float32)
                (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
                mx, my = (x1 - x0) * args.margin, (y1 - y0) * args.margin
                cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
                cx1, cy1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
                image_id = f"uc3m_{official}_{js.stem}_{k}"
                D.imwrite_rgb(out / official / f"{image_id}.png", img[cy0:cy1, cx0:cx1])
                split = "test" if official == "test" else ("val" if rnd.random() < args.val_frac else "train")
                rows.append(
                    {
                        "image_id": image_id,
                        "path": f"{out.name}/{official}/{image_id}.png",
                        "plate_text": text,  # keeps '*' for masked characters
                        "plate_id": f"uc3m_{official}_{js.stem}_{k}",
                        "split": split,
                        "source": "uc3m",
                        "artifact": "night" if code[1] == "N" else "day",
                        "severity": code,
                        "corners": D.format_corners(corners - np.array([cx0, cy0], np.float32)),
                    }
                )
    manifests = out.parent / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(manifests / "uc3m_crops.csv", index=False)
    print(df.groupby(["split", "artifact"]).size().to_string())
    print(f"-> {manifests / 'uc3m_crops.csv'}")


if __name__ == "__main__":
    main()
