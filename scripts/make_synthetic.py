"""Export degraded images (+ clean references and side info) to disk.

Use it to (a) look at what a degradation level actually looks like, and
(b) build (degraded, clean) training pairs for a learned method.

    python scripts/make_synthetic.py --config configs/lowlight.yaml --split train --out data/synthetic/lowlight_train

Writes <out>/images/*.png, <out>/clean/*.png, array side info (e.g. a blur
kernel) as <out>/side/<key>/*.npy, and <out>/manifest.csv (same columns as
other manifests + clean_path, condition).
"""

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from alpr import data as D
from alpr.config import load_config
from alpr.pipeline import apply_degradations, expand_conditions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ds = cfg.get("dataset") or {}
    root = D.data_root(cfg)
    manifest = Path(ds["manifest"])
    manifest = manifest if manifest.is_absolute() else root / manifest
    df = D.load_manifest(manifest, args.split or ds.get("split"), ds.get("sources"), args.limit or ds.get("limit"))
    out = Path(args.out)
    seed = int(cfg.get("seed", 253))
    rows = []
    for s in D.iter_samples(df, root):
        D.imwrite_rgb(out / "clean" / f"{s.image_id}.png", s.image)
        for ci, (label, steps) in enumerate(expand_conditions(cfg.get("degradation"))):
            rng = np.random.default_rng([seed, zlib.crc32(s.image_id.encode()), ci])
            side = {"corners": None if s.corners is None else s.corners.copy()}
            img = apply_degradations(s.image, steps, rng, side)
            new_id = f"{s.image_id}__c{ci}"
            D.imwrite_rgb(out / "images" / f"{new_id}.png", img)
            for key, val in side.items():  # array side info except corners (in the manifest)
                if key != "corners" and isinstance(val, np.ndarray):
                    (out / "side" / key).mkdir(parents=True, exist_ok=True)
                    np.save(out / "side" / key / f"{new_id}.npy", val)
            rows.append(
                {
                    "image_id": new_id,
                    "path": f"images/{new_id}.png",
                    "plate_text": s.plate_text,
                    "plate_id": s.plate_id,
                    "split": s.split,
                    "source": s.source,
                    "artifact": "synthetic",
                    "severity": label,
                    "corners": D.format_corners(side.get("corners")),
                    "clean_path": f"clean/{s.image_id}.png",
                    "condition": label,
                }
            )
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    print(f"Wrote {len(rows)} images to {out}")


if __name__ == "__main__":
    main()
