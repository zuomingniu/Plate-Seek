"""Label our own photos: 4 plate corners + plate text (runs locally, no account needed).

    python scripts/annotate.py --folder data/own/raw/A

Photos must be named by scripts/name_photos.py (A012_c.jpg, A012_l1.jpg, ...), so
the vehicle id and the photo type come from the file name. Per photo:
  1. click the middle of the plate (a zoomed view opens)
  2. click the 4 corners in order: top-left, top-right, bottom-right, bottom-left
  3. type the plate text in the terminal, only for the vehicle's clean reference
     (_c photo, shown first); its other photos reuse it, press Enter
Keys in the image window: r = redo clicks, s = skip photo, q = quit (progress is saved;
re-running continues where you stopped).
Labels go to data/own/labels_<W>.csv (one file per person, so nobody overwrites anyone).
They contain real plate numbers: shared Drive only, never GitHub.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from alpr.data import format_corners, imread_rgb, rel_to_data
from alpr.own import parse_name, require_gui

FIELDS = ["image_id", "path", "plate_text", "plate_id", "split", "source", "artifact", "severity", "corners"]
CORNER_NAMES = ["top-left", "top-right", "bottom-right", "bottom-left"]


def click(window, image, n, hint):
    """Show `image` and collect n left clicks (image coordinates). None = skip, 'q' = quit."""
    pts = []
    cv2.setMouseCallback(window, lambda e, x, y, *_: pts.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN and len(pts) < n else None)
    while True:
        canvas = image.copy()
        for j, p in enumerate(pts):
            cv2.circle(canvas, p, 4, (0, 0, 255), -1)
        if n == 4 and len(pts) == 4:
            cv2.polylines(canvas, [np.array(pts)], True, (0, 255, 0), 2)
        label = hint if len(pts) >= n else (f"click {CORNER_NAMES[len(pts)]}" if n == 4 else hint)
        cv2.putText(canvas, label + "   (r redo, s skip, q quit)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(canvas, label + "   (r redo, s skip, q quit)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            return "q"
        if key == ord("s"):
            return None
        if key == ord("r"):
            pts.clear()
        if len(pts) == n:
            cv2.imshow(window, canvas)
            cv2.waitKey(250)
            return [tuple(map(float, p)) for p in pts]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="your photo folder, e.g. data/own/raw/A (already labelled photos are skipped)")
    ap.add_argument("--csv", help="default: data/own/labels_<W>.csv next to raw/")
    args = ap.parse_args()

    require_gui()
    folder = Path(args.folder)
    files = [f for f in folder.glob("*.jpg") if parse_name(f.stem)]
    others = [f.name for f in folder.glob("*.jpg") if not parse_name(f.stem)]
    if others:
        print(f"Skipping {len(others)} files not named by name_photos.py, e.g. {others[0]}")
    # vehicle by vehicle, clean reference first
    files.sort(key=lambda f: (parse_name(f.stem)["vehicle"], parse_name(f.stem)["code"] != "c", f.stem))
    if not files:
        raise SystemExit("no named photos in this folder")
    who = parse_name(files[0].stem)["vehicle"][0]
    csv_path = Path(args.csv) if args.csv else folder.parent.parent / f"labels_{who}.csv"

    done, text_of = set(), {}
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                done.add(r["path"])
                text_of.setdefault(r["plate_id"], r["plate_text"])
    todo = [f for f in files if rel_to_data(f) not in done]
    print(f"{len(files) - len(todo)} already labelled, {len(todo)} to go -> {csv_path}")

    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        cv2.namedWindow("annotate", cv2.WINDOW_NORMAL)
        for n, f in enumerate(todo, 1):
            info = parse_name(f.stem)
            img = cv2.cvtColor(imread_rgb(f), cv2.COLOR_RGB2BGR)
            H, W = img.shape[:2]
            s = 1400 / max(H, W)
            res = click("annotate", cv2.resize(img, None, fx=s, fy=s), 1,
                        f"{n}/{len(todo)} {f.stem} [{info['artifact']}]: click the plate")
            if res == "q":
                break
            if res is None:
                continue
            cx, cy = res[0][0] / s, res[0][1] / s
            half = max(W, H) / 5  # zoom window: 2/5 of the photo around the click (fits a plate up to 1/3 wide)
            x0, y0 = int(max(0, cx - half)), int(max(0, cy - half * 0.6))
            x1, y1 = int(min(W, cx + half)), int(min(H, cy + half * 0.6))
            z = 1200 / (x1 - x0)
            res = click("annotate", cv2.resize(img[y0:y1, x0:x1], None, fx=z, fy=z), 4, "corners done")
            if res == "q":
                break
            if res is None:
                continue
            corners = np.array([(x / z + x0, y / z + y0) for x, y in res], np.float32)
            vid = info["vehicle"]
            default = text_of.get(vid, "")
            text = input(f"{f.name} plate text [{default}]: ").strip().upper().replace(" ", "").replace("-", "") or default
            if not text:
                print("  no plate text: skipped (label the _c photo of this vehicle first)")
                continue
            text_of[vid] = text
            sev = input("  angle by eye, e.g. 30 (Enter = skip): ").strip() if "perspective" in info["artifact"] else ""
            writer.writerow({
                "image_id": f"own_{f.stem}",
                "path": rel_to_data(f),  # relative to data/, works on every computer
                "plate_text": text,
                "plate_id": vid,  # pseudonym, so the split never separates photos of one car
                "split": "",      # assigned by prepare_own.py, per vehicle
                "source": "own",
                "artifact": info["artifact"],
                "severity": sev,
                "corners": format_corners(corners),
            })
            fh.flush()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
