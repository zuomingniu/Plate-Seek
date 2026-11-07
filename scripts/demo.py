"""5-minute demo: no dataset needed.

Takes one plate image (a generated one, or your own crop), applies each
degradation, runs the matching preprocessing methods and the fixed OCR,
then saves a picture grid and prints what the OCR read.

    python scripts/demo.py                          # generated plate "7ABC123"
    python scripts/demo.py --image my_plate.jpg     # your own plate crop
    python scripts/demo.py --zero-dce               # also run Zero-DCE++ (torch + setup.py zerodce)
    python scripts/demo.py --no-ocr                 # images only, skip the OCR model

Output: results/demo/demo_grid.png and a table in the terminal.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from alpr.data import imread_rgb, imwrite_rgb, repo_root
from alpr.degrade import low_light, motion_blur, perspective
from alpr.metrics import cer, normalize_plate
from alpr.registry import get_method


def make_plate(text: str) -> np.ndarray:
    img = np.full((120, 360, 3), 240, np.uint8)
    cv2.rectangle(img, (5, 5), (354, 114), (25, 25, 25), 3)
    cv2.putText(img, text, (22, 88), cv2.FONT_HERSHEY_DUPLEX, 2.2, (20, 20, 20), 5, cv2.LINE_AA)
    return img


def tile(img: np.ndarray, label: str, w: int = 300, h: int = 130) -> np.ndarray:
    out = np.full((h + 26, w, 3), 255, np.uint8)
    scale = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))))
    out[: small.shape[0], : small.shape[1]] = small
    cv2.putText(out, label[:38], (4, h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="a plate crop (plate + small margin)")
    ap.add_argument("--text", default="7ABC123", help="ground-truth plate text")
    ap.add_argument("--zero-dce", action="store_true")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--out", default="results/demo")
    args = ap.parse_args()

    clean = imread_rgb(args.image) if args.image else make_plate(args.text)
    h, w = clean.shape[:2]
    frame = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    rng = np.random.default_rng(253)

    rows = []  # (condition, method, image)
    rows.append(("clean", "none", clean))

    side = {}
    blurred = motion_blur(clean, rng, side, length=15, angle=0, noise_sigma=0.003)
    rows += [("blur L=15", "none", blurred),
             ("blur L=15", "wiener (true PSF)", get_method("motion.wiener")(blurred, {"psf": side["psf"]}, K=0.005))]

    side = {"corners": frame.copy()}
    warped = perspective(clean, rng, side, yaw=40, pitch=10)
    rows += [("yaw 40", "none", warped),
             ("yaw 40", "homography (true corners)",
              get_method("geometry.oracle_homography")(warped, {"corners": side["corners"]}, out_h=h, aspect=w / h))]

    dark = low_light(clean, rng, {}, exposure=0.05)
    rows += [("exposure 0.05", "none", dark),
             ("exposure 0.05", "gamma 0.45", get_method("lowlight.gamma")(dark, {}, gamma=0.45)),
             ("exposure 0.05", "clahe", get_method("lowlight.clahe")(dark, {}, clip_limit=2.0, tile=8)),
             ("exposure 0.05", "noise-aware clahe", get_method("lowlight.noise_aware_clahe")(dark, {}))]
    if args.zero_dce:
        try:
            rows.append(("exposure 0.05", "zero-dce++", get_method("lowlight.zero_dce")(dark, {})))
        except ImportError:
            print("Zero-DCE++ skipped: PyTorch missing -> pip install -r requirements-ml.txt")
        except FileNotFoundError as err:
            print(f"Zero-DCE++ skipped: {err}")

    preds = [""] * len(rows)
    if not args.no_ocr:
        from alpr.ocr import FastPlateOCR

        print("Loading OCR model (first run downloads it)...")
        preds = FastPlateOCR()([img for _, _, img in rows])

    gt = normalize_plate(args.text)
    print(f"\nground truth: {gt}\n")
    print(f"{'condition':<15}{'method':<28}{'OCR read':<12}{'CER':>6}")
    tiles = []
    for (cond, meth, img), raw in zip(rows, preds):
        pred = normalize_plate(raw)
        score = f"{cer(pred, gt):.2f}" if not args.no_ocr else "-"
        print(f"{cond:<15}{meth:<28}{pred:<12}{score:>6}")
        tiles.append(tile(img, f"{cond} | {meth}" + (f" -> {pred}" if pred else "")))

    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)])
    out = Path(args.out)
    out = out if out.is_absolute() else repo_root() / out
    imwrite_rgb(out / "demo_grid.png", grid)
    print(f"\nSaved {out / 'demo_grid.png'}")
    if not args.image:
        print("Note: the generated plate uses an OpenCV font, so OCR errors here say little; try --image with a real plate.")


if __name__ == "__main__":
    main()
