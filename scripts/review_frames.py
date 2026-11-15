"""Check the frames picked by extract_frames.py and type each plate's text.

    python scripts/review_frames.py --who A

One window per plate shows its frames side by side (brightened for viewing only;
the saved files are untouched), labelled with their type. Keys:
    1 ... 6   drop / restore that frame (wrong type, not that plate, unusable)
    Enter     accept -> type the plate text in the terminal
              (empty text = this plate is unreadable and is dropped)
    s         drop the whole plate      q   stop (progress is kept)
Low light is offered up to 3 times (#1 = sharpest by the measure); the first two
you do not drop are kept (more training data); every other type keeps one. Accepted frames go to data/own/raw/<W>_v01/ as A151_l.png,
A151_lb.png, ... and into data/own/labels_<W>.csv; then run scripts/prepare_own.py.
The same plate text seen in another video/track gets the same vehicle id, and
each vehicle keeps at most one frame per type.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from alpr import data as D
from alpr.own import CODES, require_gui

FIELDS = ["image_id", "path", "plate_text", "plate_id", "split", "source", "artifact", "severity", "corners"]
ORDER = ["l", "lb", "lp", "lbp"]


def show(tiles: list[np.ndarray], labels: list[str], dropped: set[int], title: str) -> None:
    h = 260
    row = []
    for i, (img, lab) in enumerate(zip(tiles, labels)):
        view = cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h))
        view = cv2.LUT(view, np.round((np.arange(256) / 255.0) ** 0.5 * 255).astype(np.uint8))  # brighter, view only
        if i in dropped:
            view = (view * 0.25).astype(np.uint8)
            cv2.line(view, (0, 0), (view.shape[1], h), (0, 0, 255), 3)
        bar = np.zeros((34, view.shape[1], 3), np.uint8)
        cv2.putText(bar, f"{i + 1}: {lab}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        row.append(np.vstack([bar, view]))
        row.append(np.zeros((h + 34, 8, 3), np.uint8))
    canvas = np.hstack(row[:-1])
    cv2.setWindowTitle("review", title)
    cv2.imshow("review", canvas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--who", default="A", choices=["A", "K", "L"])
    ap.add_argument("--candidates", help="default: data/own/candidates")
    args = ap.parse_args()

    require_gui()
    own = D.data_root() / "own"
    cand_root = Path(args.candidates) if args.candidates else own / "candidates"
    labels_path = own / f"labels_{args.who}.csv"
    done_path = cand_root / "reviewed.txt"  # "<video>/<track>" already handled
    done = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()

    vehicle_of, have = {}, {}  # plate text -> vehicle id; (vehicle, code) -> frames stored
    limit = {"l": 2}  # up to 2 low-light frames per vehicle, 1 of every other type
    if labels_path.exists():
        lab = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
        vehicle_of = dict(zip(lab["plate_text"], lab["plate_id"]))
        for v, p in zip(lab["plate_id"], lab["path"]):
            key = (v, Path(p).stem.split("_", 1)[1].rstrip("0123456789"))
            have[key] = have.get(key, 0) + 1
    raw = own / "raw"
    numbers = [int(v[1:]) for v in vehicle_of.values() if v[:1] == args.who and v[1:].isdigit()]
    numbers += [int(p.stem[1:4]) for p in raw.rglob(f"{args.who}[0-9][0-9][0-9]_*") if p.stem[1:4].isdigit()]
    next_no = max(numbers or [0]) + 1
    sessions = [int(p.name.split("_v")[1]) for p in raw.glob(f"{args.who}_v*") if p.name.split("_v")[1].isdigit()]
    out_dir = raw / f"{args.who}_v{max(sessions or [0]) + 1:02d}"

    plates = []
    for csv_file in sorted(cand_root.glob("*/candidates.csv")):
        df = pd.read_csv(csv_file, dtype=str, keep_default_na=False)
        for track, g in df.groupby("track", sort=False):
            key = f"{csv_file.parent.name}/{track}"
            if key not in done:
                g = g.assign(_o=g["code"].map(ORDER.index), rank=pd.to_numeric(g.get("rank", 1)))
                g = g.sort_values(["_o", "rank"]).drop(columns="_o").reset_index(drop=True)
                plates.append((key, csv_file.parent, g))
    print(f"{len(plates)} plates to review -> {out_dir}")

    new_file = not labels_path.exists()
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.namedWindow("review", cv2.WINDOW_NORMAL)
    with open(labels_path, "a", newline="", encoding="utf-8") as fh, open(done_path, "a", encoding="utf-8") as dfh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for n, (key, folder, g) in enumerate(plates, 1):
            tiles = [D.imread_rgb(folder / f)[..., ::-1].copy() for f in g["file"]]
            labels = [CODES[c] + (f" #{r}" if c == "l" else "") for c, r in zip(g["code"], g["rank"])]
            dropped: set[int] = set()
            while True:
                show(tiles, labels, dropped, f"{n}/{len(plates)}  {key}   1-{len(tiles)} drop, Enter accept, s skip, q quit")
                k = cv2.waitKey(0) & 0xFF
                if chr(k) in "123456789" and int(chr(k)) <= len(tiles):
                    dropped ^= {int(chr(k)) - 1}
                elif k in (13, 10, ord("s"), ord("q")):
                    break
            if k == ord("q"):
                break
            dfh.write(key + "\n")
            dfh.flush()
            if k == ord("s"):
                continue
            text = input(f"[{n}/{len(plates)}] plate text (Enter = unreadable, drop): ").strip().upper()
            text = text.replace(" ", "").replace("-", "")
            if not text:
                continue
            if text not in vehicle_of:
                vehicle_of[text] = f"{args.who}{next_no:03d}"
                next_no += 1
            vid = vehicle_of[text]
            for i, r in g.iterrows():
                n_have = have.get((vid, r["code"]), 0)
                if i in dropped or n_have >= limit.get(r["code"], 1):
                    continue
                name = f"{vid}_{r['code']}{n_have + 1}.png"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / name).write_bytes((folder / r["file"]).read_bytes())
                have[(vid, r["code"])] = n_have + 1
                writer.writerow({
                    "image_id": f"own_{Path(name).stem}",
                    "path": D.rel_to_data(out_dir / name),
                    "plate_text": text,
                    "plate_id": vid,
                    "split": "",
                    "source": "own",
                    "artifact": CODES[r["code"]],
                    "severity": f"video;sharp_rel={r['sharp_rel']};aspect_rel={r['aspect_rel']}",
                    "corners": r["corners"],  # detection box (axis-aligned)
                })
            fh.flush()
            print(f"  -> {vid}: {', '.join(sorted({c for i, c in enumerate(g['code']) if i not in dropped}, key=ORDER.index))}")
    cv2.destroyAllWindows()
    print("Done. Upload data/own/raw/<W>_vNN and labels to the Drive; then python scripts/prepare_own.py")


if __name__ == "__main__":
    main()
