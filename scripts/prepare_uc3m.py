"""UC3M-LP (ODbL, Spanish plates) -> plate crops + manifest.

Download once in a browser (the site blocks scripts): https://doi.org/10.21950/OS5W4Z
(~4.5 GB) and put the downloaded zip anywhere under data/. No need to unzip:
    python scripts/prepare_uc3m.py            (or: python scripts/setup.py uc3m)
finds, in this order: --root (folder or zip), data/raw/UC3M-LP/, data/raw/UC3M-LP.zip,
or the repository download (doi-10.21950-os5w4z.zip, which wraps UC3M-LP.zip; it is
unwrapped once to data/raw/UC3M-LP.zip).

Per plate the JSON gives lp_id (e.g. "AN-61*7*DX"), a 4-point polygon and
character boxes. lp_id = <type><light>-<plate>: type A..E, light D (day) or
N (night). Two characters of every plate are masked in the image and marked '*'
in the label; scoring (alpr.metrics.visible_pair) ignores them.
Splits: official test -> test; official train -> train/val (val-frac, per plate).
"""

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from alpr import data as D

INNER = "UC3M-LP.zip"


def find_source(root: str | None) -> Path:
    if root:
        return Path(root)
    raw = D.data_root() / "raw"
    for cand in [raw / "UC3M-LP", raw / INNER]:
        if (cand / "train").exists() or cand.is_file():
            return cand
    for outer in sorted(D.data_root().rglob("*.zip")):
        try:
            with zipfile.ZipFile(outer) as z:
                if INNER not in z.namelist():
                    continue
                print(f"Unwrapping {outer.name} -> {raw / INNER} (one time, ~4.5 GB) ...")
                raw.mkdir(parents=True, exist_ok=True)
                tmp = raw / (INNER + ".part")
                with z.open(INNER) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 24)
                tmp.replace(raw / INNER)
                return raw / INNER
        except zipfile.BadZipFile:
            continue
    raise SystemExit("UC3M-LP not found. Download it from https://doi.org/10.21950/OS5W4Z and put the zip under data/.")


def iter_items(src: Path):
    """Yield (official_split, stem, annotation dict, read_image()) from a folder or a zip."""
    if src.is_dir():
        for official in ["train", "test"]:
            for js in sorted((src / official).glob("*.json")):
                img = js.with_suffix(".jpg")
                yield official, js.stem, json.loads(js.read_text(encoding="utf-8")), lambda p=img: D.imread_rgb(p)
        return
    z = zipfile.ZipFile(src)
    names = set(z.namelist())
    for name in sorted(n for n in names if n.endswith(".json")):
        parts = name.split("/")
        if len(parts) < 2 or parts[-2] not in ("train", "test"):
            continue
        img = name[:-5] + ".jpg"  # same stem; the JSON's imagePath field is not reliable
        if img not in names:
            continue

        def read(n=img):
            buf = np.frombuffer(z.read(n), np.uint8)
            return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        yield parts[-2], Path(name).stem, json.loads(z.read(name)), read


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="UC3M-LP folder or UC3M-LP.zip (default: search data/)")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--types", default="A", help="plate types to keep (A = standard one-row white plate)")
    ap.add_argument("--seed", type=int, default=253)
    ap.add_argument("--max-plate-width", type=int, default=0,
                    help="0 = keep the native resolution (default). Downscaling averages away sensor noise "
                         "and blur, so restoration must see the native crop; the OCR resizes to 128x64 itself.")
    ap.add_argument("--out", default=None, help="default: <data root>/uc3m_crops")
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    src = find_source(args.root)
    out = Path(args.out) if args.out else D.data_root() / "uc3m_crops"
    print(f"Reading {src}")
    rows = []
    for n, (official, stem, ann, read_image) in enumerate(iter_items(src), 1):
        if n % 200 == 0:
            print(f"  {n} images, {len(rows)} plates", flush=True)
        img = None
        for k, lp in enumerate(ann.get("lps", [])):
            code, _, text = lp["lp_id"].partition("-")
            if len(code) < 2 or code[0] not in args.types:
                continue
            image_id = f"uc3m_{official}_{stem}_{k}"
            crop_path = out / official / f"{image_id}.png"
            if "imageHeight" in ann and "imageWidth" in ann:
                H, W = int(ann["imageHeight"]), int(ann["imageWidth"])
            else:
                img = read_image() if img is None else img
                H, W = img.shape[:2]
            poly = np.asarray(lp["poly_coord"], np.float32)
            s, d = poly.sum(1), np.diff(poly, axis=1).ravel()  # order TL, TR, BR, BL
            corners = np.array([poly[s.argmin()], poly[d.argmin()], poly[s.argmax()], poly[d.argmax()]], np.float32)
            # Sum/difference extrema may select the same vertex twice for
            # rotated plates. Preserve the source's cyclic TL/TR/BR/BL order
            # in those cases, after checking it is a valid oriented quad.
            repaired_order = not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 1
            if repaired_order:
                if not cv2.isContourConvex(poly) or cv2.contourArea(poly, oriented=True) <= 0:
                    raise ValueError(f'Invalid original polygon: {image_id}')
                corners = poly.copy()
            (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
            mx, my = (x1 - x0) * args.margin, (y1 - y0) * args.margin
            cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
            cx1, cy1 = int(min(W, x1 + mx)), int(min(H, y1 + my))
            plate_w = max(float(np.linalg.norm(corners[1] - corners[0])), 1.0)
            scale = min(1.0, args.max_plate_width / plate_w) if args.max_plate_width > 0 else 1.0
            if not crop_path.exists() or repaired_order:  # regenerate repaired crops too
                img = read_image() if img is None else img
                crop = img[cy0:cy1, cx0:cx1]
                if scale < 1.0:
                    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                tmp = crop_path.with_name(crop_path.stem + ".part.png")
                D.imwrite_rgb(tmp, crop)  # lossless, no second JPEG round
                tmp.replace(crop_path)
            split = "test" if official == "test" else ("val" if rnd.random() < args.val_frac else "train")
            rows.append({
                "image_id": image_id,
                "path": f"{out.name}/{official}/{image_id}.png",
                "plate_text": text,  # keeps '*' for masked characters
                "plate_id": image_id,  # every plate in UC3M-LP is a different vehicle
                "split": split,
                "source": "uc3m",
                "artifact": "night" if code[1] == "N" else "day",
                "severity": code,
                "corners": D.format_corners((corners - np.array([cx0, cy0], np.float32)) * scale),
            })
    manifests = out.parent / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(manifests / "uc3m_crops.csv", index=False)
    print(df.groupby(["split", "artifact"]).size().to_string())
    print(f"-> {manifests / 'uc3m_crops.csv'}")


if __name__ == "__main__":
    main()
