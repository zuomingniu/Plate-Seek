"""Label our own photos: 4 plate corners + plate text (runs locally, no account needed).

    python scripts/annotate-kyna.py --folder data/own/raw/A

Everything happens in the image window (click on it once so it has focus); the
terminal only shows progress. Photos must be named by scripts/name_photos.py
(A012_c.jpg, A012_l1.jpg, ...), so the vehicle id and the photo type come from the name.

Per new photo:
  1. click the middle of the plate (a zoomed view opens)
  2. click the 4 corners in order: top-left, top-right, bottom-right, bottom-left
  3. type the plate text in the window, Enter. Only needed on the vehicle's clean
     reference (_c photo, shown first); its other photos are prefilled, just press Enter
Photos that already have corners (saved earlier, or guessed by prelabel.py) open a
check view instead: Enter = correct, c = click the corners again, t = retype the text.

Keys:  b = back to the previous photo (to fix it)   r = redo clicks   s = skip
       x = discard (bad photo: saved without corners, never asked again, not used)
       p = wrong type: step through blur -> blur+perspective -> perspective (renames the file)
       q = quit (everything is saved; re-running continues where you stopped)
       while typing: Backspace deletes, Esc cancels (Esc does nothing else)
Labels go to data/own/labels_<W>.csv (one file per person, so nobody overwrites anyone).

Faster: let scripts/prelabel.py guess first, then only check its guesses:
    python scripts/annotate-kyna.py --folder data/own/raw/K --review data/own/labels_K_auto.csv
Photos the script was unsure about say why in orange.
They contain real plate numbers: shared Drive only, never GitHub.
"""

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from alpr.data import format_corners, rel_to_data
from alpr.own import CODES, parse_name, require_gui

FIELDS = ["image_id", "path", "plate_text", "plate_id", "split", "source", "artifact", "severity", "corners"]
CORNER_NAMES = ["top-left", "top-right", "bottom-right", "bottom-left"]
CORNER_COLORS = [(0, 0, 255), (0, 255, 255), (255, 0, 255), (255, 128, 0)]
WIN = "annotate"
VIEW_W = 1200   # width of the zoomed plate view
FULL_MAX = 1200  # longest side of the whole-photo view
ENTER, ESC, BACKSPACES = (13, 10), 27, (8, 127)
CLOSED = -2  # the window was closed: same as q


# ---------------------------------------------------------------- window helpers

def key_wait(ms=0):
    """waitKey that also treats closing the window as quit."""
    k = cv2.waitKey(ms)
    if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
        return CLOSED
    return k & 0xFF if k != -1 else -1


def put_lines(canvas, lines, y0=30):
    for i, line in enumerate(lines):
        col = (0, 165, 255) if line.startswith("check") else (0, 255, 255)
        y = y0 + 30 * i
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
    return canvas


def click(image, n, header):
    """Collect n left clicks on `image`. Returns points, or 's' / 'b' / 'x' / 'q'.
    Redraws only when something changed (redrawing every frame was the lag)."""
    pts, dirty = [], [True]

    def on_mouse(e, x, y, *_):
        if e == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x, y))
            dirty[0] = True

    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        if dirty[0]:
            dirty[0] = False
            canvas = image.copy()
            for j, p in enumerate(pts):
                cv2.circle(canvas, p, 6, CORNER_COLORS[j % 4], -1)
            if n == 4 and len(pts) == 4:
                cv2.polylines(canvas, [np.array(pts)], True, (0, 255, 0), 2)
            todo = f"click {CORNER_NAMES[len(pts)]}" if n == 4 and len(pts) < 4 else ""
            put_lines(canvas, header + [f"{todo}   r redo  b back  s skip  x discard  q quit".strip()])
            cv2.imshow(WIN, canvas)
            if len(pts) == n:
                cv2.waitKey(200)
                cv2.setMouseCallback(WIN, lambda *a: None)
                return [tuple(map(float, p)) for p in pts]
        key = key_wait(20)
        if key in (ord("q"), CLOSED):
            return "q"
        if key in (ord("s"), ord("b"), ord("x")):
            return chr(key)
        if key == ord("r"):
            pts.clear()
            dirty[0] = True


def type_text(canvas, prompt, initial="", allowed=str.isalnum):
    """Type a line in the image window. Enter = done (returns text), Esc = cancel (None)."""
    text = initial
    while True:
        c = canvas.copy()
        put_lines(c, [f"{prompt}: {text}_", "type, Backspace delete, Enter ok, Esc cancel"],
                  y0=c.shape[0] - 50)
        cv2.imshow(WIN, c)
        key = key_wait(0)
        if key in ENTER:
            return text
        if key in (ESC, CLOSED):
            return None
        if key in BACKSPACES:
            text = text[:-1]
        elif 32 < key < 127 and allowed(chr(key)):
            text += chr(key).upper()


# ---------------------------------------------------------------- images (loaded ahead in background)

def load(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise FileNotFoundError(path)
    s = FULL_MAX / max(img.shape[:2])
    return img, s, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


class Prefetch:
    """Decoding a 12 MP photo from Google Drive takes a while: do the next ones in the background."""

    def __init__(self, files, ahead=2):
        self.files, self.ahead, self.cache = files, ahead, {}
        self.pool = ThreadPoolExecutor(2)

    def get(self, i):
        for j in range(i - 1, i + self.ahead + 1):
            if 0 <= j < len(self.files) and j not in self.cache:
                self.cache[j] = self.pool.submit(load, self.files[j])
        for j in [j for j in self.cache if abs(j - i) > self.ahead + 1]:
            del self.cache[j]
        return self.cache[i].result()


def zoom_box(corners, W, H):
    """Region around the plate shown for checking: plate plus a generous margin."""
    x0, y0 = corners.min(0)
    x1, y1 = corners.max(0)
    w, h = x1 - x0, y1 - y0
    m = max(w, 2 * h) * 0.6
    return int(max(0, x0 - m)), int(max(0, y0 - m * 0.6)), int(min(W, x1 + m)), int(min(H, y1 + m * 0.6))


def crop_view(img, box):
    x0, y0, x1, y1 = box
    z = VIEW_W / (x1 - x0)
    return cv2.resize(img[y0:y1, x0:x1], None, fx=z, fy=z), z


# ---------------------------------------------------------------- labels file

class Labels:
    """All rows of the CSV in memory; the whole file is rewritten on each save, so going
    back and fixing a photo replaces its row instead of adding a duplicate."""

    def __init__(self, path):
        self.path, self.rows = path, {}
        if path.exists():
            with open(path, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.rows[r["path"]] = r

    def text_of(self, vid):
        return next((r["plate_text"] for r in self.rows.values() if r["plate_id"] == vid and r["plate_text"]), "")

    def save(self, row):
        self.rows[row["path"]] = row
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows.values())
        os.replace(tmp, self.path)


NEXT_TYPE = {"b": "bp", "bp": "p", "p": "b"}


def change_type(f, labels, guess, guess_path):
    """b -> bp -> p -> b. The type is part of the file name, so the photo is renamed and its rows
    in the labels, the prelabel guesses and capture_info.csv follow. Returns the new path."""
    info = parse_name(f.stem)
    code = NEXT_TYPE[info["code"]]
    k = 1
    while (new := f.with_name(f"{info['vehicle']}_{code}{k}.jpg")).exists():
        k += 1
    old_rel = rel_to_data(f)
    f.rename(new)
    for rows in (labels.rows, guess):
        if old_rel in rows:
            rows[rel_to_data(new)] = {**rows.pop(old_rel), "path": rel_to_data(new),
                                      "image_id": f"own_{new.stem}", "artifact": CODES[code]}
    if rel_to_data(new) in labels.rows:
        labels.save(labels.rows[rel_to_data(new)])
    if guess_path and guess:
        with open(guess_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(next(iter(guess.values()))))
            w.writeheader()
            w.writerows(guess.values())
    info_csv = f.parent / "capture_info.csv"
    if info_csv.exists():
        with open(info_csv, newline="", encoding="utf-8") as fh:
            lines = list(csv.reader(fh))
        with open(info_csv, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([new.name if c == f.name else c for c in line] for line in lines)
    return new


# ---------------------------------------------------------------- one photo

def label_one(f, rel, img_data, labels, guess, header):
    """Returns 'next', 'back', 'quit' or 'retype' (p pressed: main renames the photo and shows it again)."""
    img, s, small = img_data
    H, W = img.shape[:2]
    info = parse_name(f.stem)
    vid = info["vehicle"]
    saved = labels.rows.get(rel)
    discarded = bool(saved) and not saved["corners"]
    if discarded:  # coming back to it: treat as not labelled yet
        saved = None
    g = saved or guess.get(rel)
    text = (saved or {}).get("plate_text") or labels.text_of(vid) or (g or {}).get("plate_text", "")
    corners = np.array(g["corners"].split(), np.float32).reshape(4, 2) if g and g.get("corners") else None

    def pick_corners():
        """Click the plate on the whole photo, then its 4 corners on the zoomed view."""
        while True:
            res = click(small, 1, header + ["click the middle of the plate"])
            if not isinstance(res, list):
                return res
            cx, cy = res[0][0] / s, res[0][1] / s
            half = max(W, H) / 5  # 2/5 of the photo around the click (fits a plate up to 1/3 wide)
            box = (int(max(0, cx - half)), int(max(0, cy - half * 0.6)),
                   int(min(W, cx + half)), int(min(H, cy + half * 0.6)))
            view, z = crop_view(img, box)
            res = click(view, 4, header + [f"text: {text or '?'}"])
            if res == "b":  # back to the whole photo
                continue
            if not isinstance(res, list):
                return res
            return np.array([(x / z + box[0], y / z + box[1]) for x, y in res], np.float32)

    def save(corners, sev=""):
        labels.save({
            "image_id": f"own_{f.stem}",
            "path": rel,             # relative to data/, works on every computer
            "plate_text": text if corners is not None else "",
            "plate_id": vid,         # pseudonym, so the split never separates photos of one car
            "split": "",             # assigned by prepare_own.py, per vehicle
            "source": "own",
            "artifact": info["artifact"],
            "severity": sev,
            "corners": format_corners(corners),  # empty = discarded, prepare_own.py leaves it out
        })
        return "next"

    if corners is None:  # nothing to check: click from scratch
        res = pick_corners()
        if res == "x":
            return save(None)
        if isinstance(res, str):
            return {"s": "next", "b": "back", "q": "quit"}[res]
        corners = res

    cv2.setMouseCallback(WIN, lambda *a: None)
    while True:  # check view
        box = zoom_box(corners, W, H)
        view, z = crop_view(img, box)
        pts = ((corners - box[:2]) * z).astype(np.int32)
        cv2.polylines(view, [pts], True, (0, 255, 0), 2)
        for j, p in enumerate(pts):
            cv2.circle(view, (int(p[0]), int(p[1])), 6, CORNER_COLORS[j], -1)
        lines = header + [f"text: {text or '? (press t)'}" + (f"   (OCR: {g.get('ocr') or '-'})" if g and "ocr" in g else ""),
                          "Enter ok   c corners   t text   b back   s skip   x discard   q quit"]
        if info["code"] in NEXT_TYPE:
            lines.append("p  change type to " + CODES[NEXT_TYPE[info["code"]]])
        if discarded:
            lines.append("discarded - Enter keeps the photo after all")
        elif saved:
            lines.append("already saved - Enter keeps it")
        elif g and g.get("flags"):
            lines.append("check: " + g["flags"])
        canvas = put_lines(view.copy(), lines)
        cv2.imshow(WIN, canvas)
        key = key_wait(0)
        if key in (ord("q"), CLOSED):
            return "quit"
        if key == ord("s"):
            return "next"
        if key == ord("b"):
            return "back"
        if key == ord("x"):
            return save(None)
        if key == ord("p") and info["code"] in NEXT_TYPE:
            return "retype"
        if key == ord("c"):
            res = pick_corners()
            if isinstance(res, str):
                if res == "q":
                    return "quit"
                if res == "x":
                    return save(None)
            else:
                corners = res
            cv2.setMouseCallback(WIN, lambda *a: None)
            continue
        if key == ord("t") or (key in ENTER and not text):
            new = type_text(canvas, "plate text", text)
            if new:
                text = new
            continue
        if key in ENTER:
            sev = (saved or {}).get("severity", "")
            if "perspective" in info["artifact"]:
                sev = type_text(canvas, "angle by eye in degrees, e.g. 30 (Enter = none)", sev, str.isdigit)
                if sev is None:
                    continue
            return save(corners, sev)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="your photo folder, e.g. data/own/raw/A (already labelled photos are skipped)")
    ap.add_argument("--csv", help="default: data/own/labels_<W>.csv next to raw/")
    ap.add_argument("--review", help="check guesses from scripts/prelabel.py instead of clicking from scratch")
    ap.add_argument("--restart", action="store_true", help="start at photo 1 instead of the first unlabelled one")
    ap.add_argument("--start", type=int, metavar="N", help="start at photo N (the number shown in the window, e.g. 112)")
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

    guess = {}
    if args.review:
        with open(args.review, newline="", encoding="utf-8") as fh:
            guess = {r["path"]: r for r in csv.DictReader(fh)}
    labels = Labels(csv_path)
    rels = [rel_to_data(f) for f in files]  # once: resolving paths on Google Drive is slow
    if args.review:  # only photos prelabel.py looked at
        keep = [i for i, r in enumerate(rels) if r in guess]
        files, rels = [files[i] for i in keep], [rels[i] for i in keep]

    i = next((k for k, r in enumerate(rels) if r not in labels.rows), len(files))
    n_saved = sum(r in labels.rows for r in rels)
    print(f"{n_saved} already labelled, {len(files) - n_saved} to go -> {csv_path}")
    walk = args.restart or args.start is not None  # show every photo, saved ones too
    if walk:
        i = min(max((args.start or 1) - 1, 0), len(files) - 1)
        print(f"Starting from photo {i + 1} (Enter keeps a saved photo as it is).")
    print("Click on the image window once, then use only the window (b = back, q = quit).")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    pre = Prefetch(files)
    while 0 <= i < len(files):
        f = files[i]
        n_done = sum(r in labels.rows for r in rels)
        info = parse_name(f.stem)
        header = [f"{i + 1}/{len(files)} ({n_done} saved)  {f.stem} [{info['artifact']}]"]
        print(f"  {header[0]}", flush=True)
        res = label_one(f, rels[i], pre.get(i), labels, guess, header)
        if res == "quit":
            break
        if res == "retype":
            files[i] = change_type(f, labels, guess, args.review)
            rels[i] = rel_to_data(files[i])
            continue
        if res == "back":
            i = max(0, i - 1)
        elif walk:
            i += 1
        else:  # jump over photos that are already saved
            i = next((k for k in range(i + 1, len(files)) if rels[k] not in labels.rows), len(files))
    else:
        print("All photos done.")
    pre.pool.shutdown(wait=False, cancel_futures=True)
    cv2.destroyAllWindows()
    print(f"saved {len(labels.rows)} labels -> {csv_path}")


if __name__ == "__main__":
    main()
