"""Pick the Wiener settings (motion.wiener) on the TRAIN split: val stays clean for reporting, test is never read.

    python scripts/tune_wiener.py --config configs/motion.yaml        # synthetic blur: oracle PSF and blind
    python scripts/tune_wiener.py --config configs/real_motion.yaml   # own blurred photos: blind and global PSF

Grid (Proposal Sec. 5.2): K from 1e-4 to 1e-1 on a log scale.
  oracle  the true PSF (synthetic only; an upper bound for Wiener)
  blind   PSF length/angle estimated per image from the cepstrum; images whose cepstral peak is
          shallower than min_depth are left alone
  global  one PSF for every photo (real photos only): lengths 3-25 px, angles 0-150 deg
  blind_sel  blind, but the deconvolved image is kept only where the OCR is strictly more confident on
          it than on the original (as `select: {from: [none, <blind>], score: mean}` in a config does)
--scales 1 2 adds the half-resolution cepstrum search for long blur (motion.wiener `scales`).
Every variant is scored like the pipeline (the fixed OCR on the plate view): exact-match accuracy
averaged over the blur conditions, ties broken by mean CER. Writes
results/wiener_tuning/<experiment>_<split>_<time>/grid.csv, per_image.csv and best.json; copy the
best settings into configs/motion_compare.yaml / configs/real_motion_compare.yaml.

For speed, each image is deconvolved only around the OCR view (plus twice the largest PSF), transformed
once for all PSFs and K values, and the min_depth variants reuse one deconvolution per K. The blur estimate uses the whole crop, as
motion.wiener does.
"""

import argparse
import json
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from alpr import data as D
from alpr import metrics as M
from alpr.config import load_config
from alpr.degrade import motion_psf
from alpr.methods.motion import WienerInput, estimate_motion
from alpr.ocr import build_recognizer
from alpr.pipeline import apply_degradations, expand_conditions, load_dataset, ocr_view

KS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
DEPTHS = [0, 3, 4, 5, 6, 7, 8, 10, 12]
G_LENGTHS = [3, 5, 8, 12, 16, 20, 25]
G_ANGLES = [0, 30, 60, 90, 120, 150]
G_KS = [1e-3, 1e-2, 1e-1]


def view_box(corners, margin, shape):
    c = np.asarray(corners, np.float32)
    (x0, y0), (x1, y1) = c.min(0), c.max(0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(shape[1], np.ceil(x1 + mx))), int(min(shape[0], np.ceil(y1 + my)))


class ViewDeconvolver:
    """Wiener deconvolution of the OCR view only: a window around the view (plus `pad` pixels of the
    real image) is padded and transformed once; deconvolve(psf, k) returns the view of the result."""

    def __init__(self, img, corners, margin, pad):
        a, b, e, f = view_box(corners, margin, img.shape)
        a0, b0 = max(0, a - pad), max(0, b - pad)
        e0, f0 = min(img.shape[1], e + pad), min(img.shape[0], f + pad)
        self.w = WienerInput(img[b0:f0, a0:e0], pad)
        self.box = (b - b0, f - b0, a - a0, e - a0)

    def deconvolve(self, psf, k):
        y0, y1, x0, x1 = self.box
        return self.w.deconvolve(psf, k)[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=None, help="random fixed subset of plates (default: all)")
    ap.add_argument("--max-length", type=float, default=40.0, help="longest blur the estimate searches (px)")
    ap.add_argument("--scales", type=int, nargs="+", default=[1], help="cepstrum scales (1 2 = two-scale)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.setdefault("dataset", {})["split"] = args.split
    if args.limit:
        cfg["dataset"]["limit"] = args.limit
    seed = int(cfg.get("seed", 253))
    keep = (cfg.get("text") or {}).get("keep", r"[A-Z0-9]")
    margin = float(cfg.get("ocr_crop_margin", 0.25))
    conditions = expand_conditions(cfg.get("degradation"))
    synthetic = bool(cfg.get("degradation"))
    df = load_dataset(cfg)
    rec = build_recognizer(cfg.get("ocr") or {})
    pad = 2 * (int(np.ceil(max(args.max_length, max(G_LENGTHS), 25))) + 3)  # twice the largest PSF
    print(f"{cfg.get('experiment')}: {len(df)} plates ({args.split}) x {len(conditions)} conditions")

    rows = []
    for s in tqdm(D.iter_samples(df, D.data_root(cfg)), total=len(df)):
        for ci, (label, steps) in enumerate(conditions):
            rng = np.random.default_rng([seed, zlib.crc32(s.image_id.encode()), ci])
            side = {"corners": None if s.corners is None else s.corners.copy()}
            img = apply_degradations(s.image, steps, rng, side)
            cor = side["corners"]
            L, ang, depth = estimate_motion(img, max_length=args.max_length, scales=tuple(args.scales))
            variants = [("none", {}, ocr_view(img, cor, margin))]
            dv = ViewDeconvolver(img, cor, margin, pad)
            est_psf = motion_psf(L, ang)
            for k in KS:
                variants.append(("blind", {"k": k}, dv.deconvolve(est_psf, k)))
                if synthetic and side.get("psf") is not None:
                    variants.append(("oracle", {"k": k}, dv.deconvolve(side["psf"], k)))
            if not synthetic:
                for gl in G_LENGTHS:
                    for ga in G_ANGLES:
                        psf = motion_psf(gl, ga)
                        for k in G_KS:
                            variants.append(("global", {"length": gl, "angle": ga, "k": k}, dv.deconvolve(psf, k)))
            preds = rec.predict([v[2] for v in variants])
            for (fam, params, _), (raw, probs) in zip(variants, preds):
                pred, gt = M.visible_pair(raw, s.plate_text, keep)
                rows.append({"condition": label, "image_id": s.image_id, "family": fam, **params,
                             "exact": M.exact_match(pred, gt), "cer": M.cer(pred, gt), "conf": float(np.mean(probs)),
                             "est_length": L, "est_angle": ang, "est_depth": depth,
                             "true_length": side.get("blur_length", np.nan), "true_angle": side.get("blur_angle", np.nan)})
    res = pd.DataFrame(rows)

    # blind with a confidence threshold: below min_depth the image is left alone (= the none row)
    none = res[res.family == "none"][["condition", "image_id", "exact", "cer", "conf"]]
    blind = res[res.family == "blind"].merge(none, on=["condition", "image_id"], suffixes=("", "_none"))
    gated = []
    for md in DEPTHS:
        g = blind.copy()
        use = g.est_depth >= md
        g["exact"] = np.where(use, g.exact, g.exact_none)
        g["cer"] = np.where(use, g.cer, g.cer_none)
        g["min_depth"] = md
        g["deblurred"] = use
        gated.append(g.drop(columns=["exact_none", "cer_none", "conf_none"]))
    sel = blind.copy()  # confidence gate instead of the depth gate
    use = sel.conf > sel.conf_none
    sel["exact"] = np.where(use, sel.exact, sel.exact_none)
    sel["cer"] = np.where(use, sel.cer, sel.cer_none)
    sel["family"], sel["deblurred"] = "blind_sel", use
    gated.append(sel.drop(columns=["exact_none", "cer_none", "conf_none"]))
    scored = pd.concat([res[res.family != "blind"], *gated], ignore_index=True)

    keys = [c for c in ["k", "min_depth", "length", "angle"] if c in scored]
    per_cond = (scored.groupby(["family", *keys, "condition"], dropna=False)
                .agg(n=("exact", "size"), acc=("exact", "mean"), cer=("cer", "mean")).reset_index())
    grid = (per_cond.groupby(["family", *keys], dropna=False)
            .agg(acc=("acc", "mean"), cer=("cer", "mean"), n=("n", "sum")).reset_index()
            .sort_values(["family", "acc", "cer"], ascending=[True, False, True]))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out or D.repo_root() / "results" / "wiener_tuning" / f"{cfg.get('experiment')}_{args.split}_{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / "grid.csv", index=False)
    per_cond.to_csv(out / "grid_by_condition.csv", index=False)
    res.drop(columns=[]).to_csv(out / "per_image.csv", index=False)

    best = {"config": args.config, "split": args.split, "plates": int(len(df)), "conditions": [c[0] for c in conditions],
            "max_length": args.max_length, "scales": args.scales}
    for fam, g in grid.groupby("family", sort=False):
        top = g.iloc[0]
        best[fam] = {k: (None if pd.isna(top[k]) else float(top[k])) for k in keys if k in top}
        best[fam] = {k: v for k, v in best[fam].items() if v is not None}
        best[fam].update(acc=float(top.acc), cer=float(top.cer))
        print(f"\n{fam}: top settings ({args.split}, mean over conditions)")
        print(g.head(5).to_string(index=False))
    if synthetic:
        e = res[res.family == "none"]
        ok = ((e.est_length - e.true_length).abs() <= 2) & (((e.est_angle - e.true_angle + 90) % 180 - 90).abs() <= 10)
        best["estimate_within_2px_10deg"] = {c: float(ok[e.condition == c].mean()) for c in e.condition.unique()}
    (out / "best.json").write_text(json.dumps(best, indent=2))
    print(f"\nbest: {json.dumps(best, indent=2)}\nsaved to {out}")


if __name__ == "__main__":
    main()
