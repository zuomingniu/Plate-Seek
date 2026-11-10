"""Night videos -> up to 4 candidate frames per plate (Alex's low-light data).

    python scripts/extract_frames.py --videos data/own/video

For every video: detect plates every few frames (YOLOv9 plate detector from
open-image-models, CPU), link the detections of one plate across frames into a
track, then pick per track

    l    low light                  sharp + frontal          (required, else the plate is dropped)
    lb   low light + blur           blurred + frontal        (if there is one)
    lp   low light + perspective    sharp + oblique          (if there is one)
    lbp  low light + blur + persp.  blurred + oblique        (if there is one)

"sharp/blurred" is measured relative to the sharpest frames of the same plate
(gradient energy in 4 directions, the most blurred direction counts); "frontal/oblique" from the
detection box width/height relative to the most frontal view of that plate.
Thresholds are options below; tune them on the first test videos.

Only plate crops are saved (box + 50% margin, PNG), no full frames:
data/own/candidates/<video>/t<track>_<code>.png + candidates.csv.
Next step: python scripts/review_frames.py --who A
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from alpr import data as D


def sharpness(gray: np.ndarray) -> np.ndarray:
    """Gradient energy in 4 directions (0, 90, 45, 135 deg), normalised by contrast.
    Motion blur removes detail along its direction only, so pick() compares each
    direction with the same plate's sharpest frame and keeps the worst one.
    A light blur first, so sensor noise counts less."""
    g = cv2.resize(gray, (int(64 * gray.shape[1] / max(gray.shape[0], 1)), 64), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    energy = [np.mean(gx**2), np.mean(gy**2), np.mean((gx + gy) ** 2) / 2, np.mean((gx - gy) ** 2) / 2]
    return np.array(energy) / (g.var() + 1e-3)  # energy, not RMS: falls ~1/blur length, so blur shows clearly


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def scan(video: Path, det, stride: int, min_conf: float, min_width: int, max_gap: int):
    """Detections linked into tracks: list of lists of dicts (frame, box, conf, sharp, aspect).
    No pixels are kept here, so long videos do not fill the memory."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video} (OpenCV/FFmpeg cannot decode it)")
    tracks, active, idx = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                for r in det.predict(frame):
                    b = r.bounding_box
                    box = (int(b.x1), int(b.y1), int(b.x2), int(b.y2))
                    w, h = box[2] - box[0], box[3] - box[1]
                    if r.confidence < min_conf or w < min_width or h < 4:
                        continue
                    gray = cv2.cvtColor(frame[box[1]:box[3], box[0]:box[2]], cv2.COLOR_BGR2GRAY)
                    d = {"frame": idx, "box": box, "conf": float(r.confidence), "sharp": sharpness(gray),
                         "aspect": w / h, "width": w}
                    best = max(active, key=lambda t: iou(t[-1]["box"], box), default=None)
                    if best is not None and iou(best[-1]["box"], box) > 0.2:
                        best.append(d)
                    else:
                        t = [d]
                        tracks.append(t)
                        active.append(t)
            active = [t for t in active if idx - t[-1]["frame"] <= max_gap * stride]
        idx += 1
    cap.release()
    return tracks


def save_crops(video: Path, wanted: dict, out: Path) -> dict:
    """wanted: {frame index: [(box, file name), ...]} -> writes box + 50% margin crops (PNG).
    Returns {file name: box in crop coordinates}."""
    cap = cv2.VideoCapture(str(video))
    boxes, idx, last = {}, 0, max(wanted, default=-1)
    while idx <= last and cap.grab():
        if idx in wanted:
            ok, frame = cap.retrieve()
            H, W = frame.shape[:2]
            for (x0, y0, x1, y1), name in wanted[idx]:
                mx, my = (x1 - x0) // 2, (y1 - y0) // 2
                cx0, cy0, cx1, cy1 = max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)
                D.imwrite_rgb(out / name, cv2.cvtColor(frame[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB))
                boxes[name] = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)
        idx += 1
    cap.release()
    return boxes


def pick(track, args):
    """Choose up to one frame per category; returns {code: detection}."""
    aspect_ref = np.quantile([d["aspect"] for d in track], 0.95)
    for d in track:
        d["aspect_rel"] = d["aspect"] / aspect_ref
        d["view"] = "frontal" if d["aspect_rel"] >= args.frontal else "oblique" if d["aspect_rel"] <= args.oblique else "mid"
    # sharpness is compared with the sharpest frames of the SAME view (an oblique view packs the
    # strokes closer, which raises the gradient energy by itself)
    every = np.quantile(np.stack([d["sharp"] for d in track]), 0.95, axis=0)
    for view in ("frontal", "oblique", "mid"):
        group = [d for d in track if d["view"] == view]
        ref = np.quantile(np.stack([d["sharp"] for d in group]), 0.95, axis=0) if len(group) >= 3 else every
        for d in group:
            d["sharp_rel"] = float(np.min(d["sharp"] / ref))  # the most blurred direction decides
    frontal = [d for d in track if d["view"] == "frontal"]
    oblique = [d for d in track if d["view"] == "oblique"]
    is_sharp = lambda d: d["sharp_rel"] >= args.sharp  # noqa: E731
    is_blur = lambda d: d["sharp_rel"] <= args.blur  # noqa: E731
    chosen = {}
    cands = [d for d in frontal if is_sharp(d)]
    if not cands:
        return chosen
    chosen["l"] = max(cands, key=lambda d: (d["sharp_rel"], d["width"]))
    for code, pool, rule in [("lb", frontal, is_blur), ("lp", oblique, is_sharp), ("lbp", oblique, is_blur)]:
        cands = [d for d in pool if rule(d) and all(d is not c for c in chosen.values())]
        if cands:
            if "b" in code:  # moderate blur: closest to the target, larger plate wins ties
                chosen[code] = min(cands, key=lambda d: (abs(d["sharp_rel"] - args.blur_target), -d["width"]))
            else:  # most oblique sharp view
                chosen[code] = min(cands, key=lambda d: (d["aspect_rel"], -d["sharp_rel"]))
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="a video file or a folder of videos")
    ap.add_argument("--out", help="default: data/own/candidates")
    ap.add_argument("--model", default="yolo-v9-s-608-license-plate-end2end",
                    help="the larger s-608 finds dark plates the tiny t-640 misses")
    ap.add_argument("--stride", type=int, default=3, help="look at every n-th frame")
    ap.add_argument("--min-conf", type=float, default=0.2, help="detector confidence; false hits are removed in review")
    ap.add_argument("--min-width", type=int, default=80, help="plates narrower than this (pixels) are ignored")
    ap.add_argument("--min-track", type=int, default=5, help="plates seen in fewer sampled frames are ignored")
    ap.add_argument("--max-gap", type=int, default=10, help="sampled frames a plate may be missed before its track ends")
    ap.add_argument("--sharp", type=float, default=0.75, help="sharp if >= this x the plate's sharpest frame")
    ap.add_argument("--blur", type=float, default=0.5, help="blurred if <= this x the plate's sharpest frame")
    ap.add_argument("--blur-target", type=float, default=0.35, help="preferred blur level for lb / lbp")
    ap.add_argument("--frontal", type=float, default=0.85, help="frontal if box aspect >= this x the most frontal view")
    ap.add_argument("--oblique", type=float, default=0.75, help="oblique if box aspect <= this x the most frontal view")
    args = ap.parse_args()

    from open_image_models import create_detector

    det = create_detector(args.model, conf_thresh=args.min_conf)
    src = Path(args.videos)
    videos = sorted(p for p in (src.iterdir() if src.is_dir() else [src])
                    if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"})
    out_root = Path(args.out) if args.out else D.data_root() / "own" / "candidates"
    for vi, video in enumerate(videos, 1):
        vid = video.stem
        out = out_root / vid
        if (out / "candidates.csv").exists():
            print(f"[skip] {video.name}: already extracted")
            continue
        tracks = [t for t in scan(video, det, args.stride, args.min_conf, args.min_width, args.max_gap)
                  if len(t) >= args.min_track]
        rows, wanted = [], {}
        for ti, track in enumerate(tracks, 1):
            for code, d in pick(track, args).items():
                name = f"t{ti:02d}_{code}.png"
                wanted.setdefault(d["frame"], []).append((d["box"], name))
                rows.append({"video": vid, "track": ti, "code": code, "file": name, "frame": d["frame"],
                             "sharp_rel": round(d["sharp_rel"], 3), "aspect_rel": round(d["aspect_rel"], 3),
                             "plate_width": d["width"]})
        boxes = save_crops(video, wanted, out)
        for r in rows:
            x0, y0, x1, y1 = boxes[r["file"]]
            r["corners"] = f"{x0} {y0} {x1} {y0} {x1} {y1} {x0} {y1}"
        out.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows, columns=["video", "track", "code", "file", "frame", "sharp_rel", "aspect_rel",
                                         "plate_width", "corners"])
        df.to_csv(out / "candidates.csv", index=False)
        per = df.groupby("code").size().to_dict() if len(df) else {}
        print(f"[{vi}/{len(videos)}] {video.name}: {len(tracks)} plates, "
              f"{df['track'].nunique() if len(df) else 0} with a sharp frontal frame; frames {per}")
    print("Next: python scripts/review_frames.py --who A")


if __name__ == "__main__":
    main()
