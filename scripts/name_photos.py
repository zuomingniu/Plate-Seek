"""Name a shooting session's photos by the convention, and remove EXIF.

Copy the photos from your phone into any folder (e.g. data/own/incoming/today), then

    python scripts/name_photos.py --who A --folder data/own/incoming/today

Each photo is shown in shooting order. Press the key for what it is:
    c  clean reference -> starts the NEXT vehicle (shoot it FIRST for every car)
    b  blur      p  perspective      l  low light
    1  blur+perspective    2  low light+blur    3  low light+perspective
    x  discard (bad photo)    z  undo last    q  stop and save what is done
Output: data/own/raw/<W>/  (one folder per person for all sessions: A012_c.jpg, A012_l1.jpg, ...),
EXIF removed, plus a line per photo in capture_info.csv (exposure time, ISO, f-number, phone model; no time or place). Your originals
are not touched; delete them after checking the output. Vehicle numbers continue
from what already exists in data/own/raw (sync the shared Drive folder first).
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from alpr import data as D
from alpr.own import CODES, capture_info, require_gui, strip_exif

KEYS = {"c": "c", "b": "b", "p": "p", "l": "l", "1": "bp", "2": "lb", "3": "lp"}


def shooting_order(files: list[Path]) -> list[Path]:
    from PIL import Image

    def key(f):
        try:
            t = Image.open(f).getexif().get_ifd(0x8769).get(0x9003)  # DateTimeOriginal
        except Exception:  # noqa: BLE001
            t = None
        return (t or "", f.name)

    return sorted(files, key=key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--who", required=True, choices=["A", "K", "L"], help="A = Alex, K = Kyna, L = Yuxin Xie")
    ap.add_argument("--folder", required=True, help="folder with this session's photos")
    ap.add_argument("--start", type=int, help="first vehicle number (default: continue after the last one)")
    args = ap.parse_args()

    require_gui()
    files = [f for f in Path(args.folder).iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".heic", ".png"}]
    heic = [f.name for f in files if f.suffix.lower() == ".heic"]
    if heic:
        raise SystemExit(f"{len(heic)} HEIC files (e.g. {heic[0]}). Set the iPhone camera to 'Most Compatible' "
                         "(Settings > Camera > Formats) and shoot again, or export them as JPEG.")
    files = shooting_order([f for f in files if f.suffix.lower() in {".jpg", ".jpeg"}])
    if not files:
        raise SystemExit("no JPEG photos found")

    raw = D.data_root() / "own" / "raw"
    existing = [p.stem for p in raw.rglob(f"{args.who}[0-9][0-9][0-9]_*.jpg")]
    last = max([int(s[1:4]) for s in existing] or [0])
    vehicle = (args.start - 1) if args.start else last
    out_dir = raw / args.who  # one folder per person; vehicle numbers keep names unique

    decisions = []  # (file, vehicle number or None, code or None)
    i = 0
    cv2.namedWindow("name_photos", cv2.WINDOW_NORMAL)
    while i < len(files):
        img = cv2.cvtColor(D.imread_rgb(files[i]), cv2.COLOR_RGB2BGR)
        scale = 1200 / max(img.shape[:2])
        view = cv2.resize(img, None, fx=scale, fy=scale)
        started = any(c == "c" for _, _, c in decisions)
        cur = f"{args.who}{vehicle:03d}" if started else "(press c first)"
        msg = f"{i + 1}/{len(files)}  current vehicle {cur}   c b p l 1 2 3 | x discard  z undo  q quit"
        cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("name_photos", view)
        k = chr(cv2.waitKey(0) & 0xFF).lower()
        if k == "q":
            break
        if k == "z" and decisions:
            f, v, code = decisions.pop()
            vehicle = vehicle - 1 if code == "c" else vehicle
            i -= 1
            continue
        if k == "x":
            decisions.append((files[i], None, None))
            i += 1
        elif k in KEYS:
            code = KEYS[k]
            if code == "c":
                vehicle += 1
            elif not started:
                print("This photo has no vehicle yet: press c on the clean reference first.")
                continue
            decisions.append((files[i], vehicle, code))
            i += 1
    cv2.destroyAllWindows()

    kept = [(f, v, c) for f, v, c in decisions if c]
    if not kept:
        print("nothing saved")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[tuple[int, str], int] = {}
    info_rows = []
    for f, v, code in kept:
        n = counts[(v, code)] = counts.get((v, code), 0) + 1
        name = f"{args.who}{v:03d}_{code}" + ("" if code == "c" else str(n)) + ".jpg"
        while code != "c" and (out_dir / name).exists():  # --start reused a vehicle number
            n = counts[(v, code)] = n + 1
            name = f"{args.who}{v:03d}_{code}{n}.jpg"
        data = f.read_bytes()
        info_rows.append({"file": name, **capture_info(data)})
        (out_dir / name).write_bytes(strip_exif(data))
    info_csv = out_dir / "capture_info.csv"
    new = not info_csv.exists()
    with open(info_csv, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "exposure_s", "iso", "f_number", "camera"])
        if new:
            w.writeheader()
        w.writerows(info_rows)
    vehicles = sorted({v for _, v, _ in kept})
    no_ref = [v for v in vehicles if (v, "c") not in counts]
    print(f"{len(kept)} photos of {len(vehicles)} vehicles -> {out_dir}")
    for code, name in CODES.items():
        n = sum(c for (v, cc), c in counts.items() if cc == code)
        if n:
            print(f"  {name:<22}{n}")
    if no_ref:
        print(f"  WARNING: no clean reference for {[f'{args.who}{v:03d}' for v in no_ref]}")
    print("Check the folder, upload it to the shared Drive (own/raw/), then delete the originals.")


if __name__ == "__main__":
    main()
