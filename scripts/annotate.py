"""Minimal annotation tool for our own photos (runs locally, no account needed).

For each image: click the 4 plate corners in order TL, TR, BR, BL, then type
the plate text, a pseudonymous plate id and the artifact code in the terminal.
Re-running skips images that are already in the CSV.

    python scripts/annotate.py --images data/own/raw/2026-11-08_alex --csv data/own/labels.csv

Keys in the image window: r = reset clicks, s = skip image, q = quit.
Artifact codes: c clean, b blur, p perspective, l lowlight, m mixed.
The CSV holds real plate text, so it lives on the shared Drive, NOT on GitHub.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from alpr.data import format_corners, imread_rgb

ARTIFACTS = {"c": "clean", "b": "blur", "p": "perspective", "l": "lowlight", "m": "combined"}
FIELDS = ["image_id", "path", "plate_text", "plate_id", "split", "source", "artifact", "severity", "corners"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--max-width", type=int, default=1400)
    args = ap.parse_args()

    csv_path = Path(args.csv)
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as fh:
            done = {r["path"] for r in csv.DictReader(fh)}
    files = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"})
    new_file = not csv_path.exists()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    last_id = ""
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for f in files:
            rel = f.as_posix()
            if rel in done:
                continue
            img = cv2.cvtColor(imread_rgb(f), cv2.COLOR_RGB2BGR)
            scale = min(1.0, args.max_width / img.shape[1])
            view = cv2.resize(img, None, fx=scale, fy=scale)
            clicks: list[tuple[float, float]] = []

            def on_mouse(event, x, y, *_):
                if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
                    clicks.append((x / scale, y / scale))

            cv2.namedWindow("annotate", cv2.WINDOW_NORMAL)
            cv2.setMouseCallback("annotate", on_mouse)
            action = None
            while action is None:
                canvas = view.copy()
                pts = [(int(x * scale), int(y * scale)) for x, y in clicks]
                for i, p in enumerate(pts):
                    cv2.circle(canvas, p, 4, (0, 0, 255), -1)
                    cv2.putText(canvas, "TL TR BR BL".split()[i], p, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                if len(pts) == 4:
                    cv2.polylines(canvas, [np.array(pts)], True, (0, 255, 0), 2)
                cv2.imshow("annotate", canvas)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    cv2.destroyAllWindows()
                    return
                if key == ord("s"):
                    action = "skip"
                elif key == ord("r"):
                    clicks.clear()
                elif len(clicks) == 4:
                    cv2.imshow("annotate", canvas)
                    cv2.waitKey(200)
                    action = "save"
            if action == "skip":
                continue
            text = input(f"{f.name} plate text: ").strip().upper()
            pid = input(f"  plate id [{last_id}]: ").strip() or last_id
            art = ARTIFACTS.get(input("  artifact c/b/p/l/m: ").strip().lower(), "clean")
            sev = input("  severity note (optional): ").strip()
            last_id = pid
            writer.writerow(
                {
                    "image_id": f"own_{f.stem}",
                    "path": rel,
                    "plate_text": text,
                    "plate_id": pid,
                    "split": "",  # assigned later BY PLATE ID (60/20/20), never per image
                    "source": "own",
                    "artifact": art,
                    "severity": sev,
                    "corners": format_corners(np.array(clicks, np.float32)),
                }
            )
            fh.flush()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
