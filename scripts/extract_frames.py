"""Night videos -> candidate plate frames (Alex's low-light data).

    python scripts/extract_frames.py --videos data/own/video

Three passes per video, each saved to disk, so an interrupted run continues where
it stopped (also usable in chunks with --time-limit):

  1. detect   plate detector (YOLOv9, open-image-models, CPU) on every --stride-th frame
  2. score    link detections of one plate into a track, then score EVERY frame of
              the track (box interpolated between detections): sharpness in 4
              directions + box aspect ratio. Handheld night video is blurred most of
              the time, so looking at every frame finds the few sharp ones.
  3. pick     per plate
                l    low light                  the --keep-sharp sharpest frontal frames
                                                (#1 is used unless you drop it in review;
                                                 no sharp frontal frame -> plate dropped)
                lb   low light + blur           a clearly blurred frontal frame
                lp   low light + perspective    the most oblique sharp frame
                lbp  low light + blur + persp.  a clearly blurred oblique frame
              and save plate crops (box + one plate width/height on each side, PNG); no full frames are kept.

Sharp/blurred is relative to the sharpest frames of the SAME plate and view;
frontal/oblique compares the box width/height with the plate's most frontal view.
Output: data/own/candidates/<video>/ (detections.csv, scores.csv, candidates.csv, *.png).
Next step: python scripts/review_frames.py --who A
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from alpr import data as D

ORDER = ["l", "lb", "lp", "lbp"]


class OutOfTime(Exception):
    pass


def sharpness(gray: np.ndarray) -> np.ndarray:
    """Gradient energy in 4 directions (0, 90, 45, 135 deg), normalised by contrast.
    Motion blur removes detail along its direction only, so pick() compares each
    direction with the same plate's sharpest frames and keeps the worst one.
    A light blur first, so sensor noise counts less."""
    g = cv2.resize(gray, (max(8, int(64 * gray.shape[1] / max(gray.shape[0], 1))), 64), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    energy = [np.mean(gx**2), np.mean(gy**2), np.mean((gx + gy) ** 2) / 2, np.mean((gx - gy) ** 2) / 2]
    return np.array(energy) / (g.var() + 1e-3)  # energy, not RMS: falls ~1/blur length


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def frames(video: Path, start: int, wanted, deadline: float):
    """Yield (index, BGR frame) for indices in `wanted` (sorted) from `start` on."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video} (OpenCV/FFmpeg cannot decode it)")
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)  # frame-accurate for these MP4/HEVC files
    idx = start
    wanted = iter(wanted)
    nxt = next(wanted, None)
    while nxt is not None:
        if time.time() > deadline:
            cap.release()
            raise OutOfTime(idx)
        if not cap.grab():
            break
        if idx == nxt:
            ok, frame = cap.retrieve()
            if ok:
                yield idx, frame
            nxt = next(wanted, None)
            while nxt is not None and nxt < idx + 1:
                nxt = next(wanted, None)
        idx += 1
    cap.release()


def append_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


# ------------------------------------------------------------------ pass 1
def detect(video: Path, out: Path, det, args, deadline: float) -> None:
    done, prog = out / "detect.done", out / "detect.progress"
    if done.exists():
        return
    start = int(prog.read_text()) if prog.exists() else 0
    n = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT))
    rows, seen = [], 0
    try:
        for idx, frame in frames(video, start, range(start + (-start) % args.stride, n + 1, args.stride), deadline):
            seen += 1
            for r in det.predict(frame):
                b = r.bounding_box
                if r.confidence >= args.min_conf and b.x2 - b.x1 >= args.min_width:
                    rows.append({"frame": idx, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2, "conf": round(r.confidence, 3)})
            if seen % 100 == 0:  # checkpoint
                append_csv(out / "detections.csv", rows)
                rows = []
                prog.write_text(str(idx + 1))
    except OutOfTime as stop:
        append_csv(out / "detections.csv", rows)
        prog.write_text(str(stop.args[0]))
        raise
    append_csv(out / "detections.csv", rows)
    done.write_text("ok")


def tracks_from(dets: pd.DataFrame, args) -> list[pd.DataFrame]:
    tracks, active = [], []
    for f, g in dets.sort_values("frame").groupby("frame"):
        active = [t for t in active if f - t[-1]["frame"] <= args.max_gap * args.stride]
        for r in g.to_dict("records"):
            box = (r["x1"], r["y1"], r["x2"], r["y2"])
            best = max(active, key=lambda t: iou(t[-1]["box"], box), default=None)
            r["box"] = box
            if best is not None and iou(best[-1]["box"], box) > 0.1:
                best.append(r)
            else:
                t = [r]
                tracks.append(t)
                active.append(t)
    return [pd.DataFrame(t) for t in tracks if len(t) >= args.min_track]


# ------------------------------------------------------------------ pass 2
def score(video: Path, out: Path, tracks: list[pd.DataFrame], deadline: float) -> None:
    done, prog = out / "score.done", out / "score.progress"
    if done.exists():
        return
    need: dict[int, list] = {}
    for ti, t in enumerate(tracks, 1):
        fr = t["frame"].to_numpy()
        for f in range(int(fr.min()), int(fr.max()) + 1):
            box = [int(round(np.interp(f, fr, t[c].to_numpy()))) for c in ("x1", "y1", "x2", "y2")]
            need.setdefault(f, []).append((ti, box))
    start = int(prog.read_text()) if prog.exists() else 0
    rows = []
    try:
        for idx, frame in frames(video, start, sorted(f for f in need if f >= start), deadline):
            H, W = frame.shape[:2]
            for ti, (x1, y1, x2, y2) in need[idx]:
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                if x2 - x1 < 8 or y2 - y1 < 4:
                    continue
                s = sharpness(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY))
                rows.append({"track": ti, "frame": idx, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "s0": s[0], "s90": s[1], "s45": s[2], "s135": s[3]})
            if len(rows) > 2000:
                append_csv(out / "scores.csv", rows)
                rows = []
                prog.write_text(str(idx + 1))
    except OutOfTime as stop:
        append_csv(out / "scores.csv", rows)
        prog.write_text(str(stop.args[0]))
        raise
    append_csv(out / "scores.csv", rows)
    done.write_text("ok")


# ------------------------------------------------------------------ pass 3
def pick(t: pd.DataFrame, args) -> list[tuple[str, int, dict]]:
    """[(code, rank, row)] for one track."""
    t = t.copy()
    t["width"] = t["x2"] - t["x1"]
    t["aspect"] = t["width"] / (t["y2"] - t["y1"])
    t["aspect_rel"] = t["aspect"] / np.quantile(t["aspect"], 0.95)
    t["view"] = np.where(t["aspect_rel"] >= args.frontal, "frontal", np.where(t["aspect_rel"] <= args.oblique, "oblique", "mid"))
    S = t[["s0", "s90", "s45", "s135"]].to_numpy()
    every = np.quantile(S, 0.95, axis=0)
    t["sharp_rel"] = 0.0
    for view in ("frontal", "oblique", "mid"):
        m = (t["view"] == view).to_numpy()
        ref = np.quantile(S[m], 0.95, axis=0) if m.sum() >= 10 else every
        t.loc[m, "sharp_rel"] = (S[m] / ref).min(axis=1)  # the most blurred direction decides
    t = t[t["width"] >= args.min_width]
    chosen, used = [], []

    def far(f):  # avoid near-duplicate frames
        return all(abs(f - u) >= args.min_gap for u in used)

    sharp = t[(t["view"] == "frontal") & (t["sharp_rel"] >= args.sharp)].sort_values(["sharp_rel", "width"], ascending=False)
    for r in sharp.to_dict("records"):
        if len([c for c in chosen if c[0] == "l"]) >= args.keep_sharp:
            break
        if far(r["frame"]):
            chosen.append(("l", len(chosen) + 1, r))
            used.append(r["frame"])
    if not chosen:
        return []
    for code, view, blurred in [("lb", "frontal", True), ("lp", "oblique", False), ("lbp", "oblique", True)]:
        c = t[(t["view"] == view) & ((t["sharp_rel"] <= args.blur) if blurred else (t["sharp_rel"] >= args.sharp))]
        c = c[[far(f) for f in c["frame"]]]
        if len(c):
            if blurred:  # moderate blur: closest to the target, larger plate wins ties
                r = c.assign(d=(c["sharp_rel"] - args.blur_target).abs()).sort_values(["d", "width"], ascending=[True, False])
            else:  # most oblique sharp view
                r = c.sort_values(["aspect_rel", "sharp_rel"], ascending=[True, False])
            r = r.iloc[0].to_dict()
            chosen.append((code, 1, r))
            used.append(r["frame"])
    return chosen


def save(video: Path, out: Path, picks: list[dict], deadline: float, margin: float = 1.0) -> None:
    todo = [p for p in picks if not (out / p["file"]).exists()]
    by_frame: dict[int, list] = {}
    for p in todo:
        by_frame.setdefault(int(p["frame"]), []).append(p)
    if not by_frame:
        return
    for idx, frame in frames(video, min(by_frame), sorted(by_frame), deadline):
        H, W = frame.shape[:2]
        for p in by_frame[idx]:
            x1, y1, x2, y2 = int(p["x1"]), int(p["y1"]), int(p["x2"]), int(p["y2"])
            mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
            cx0, cy0, cx1, cy1 = max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my)
            tmp = out / ("_" + p["file"])
            D.imwrite_rgb(tmp, cv2.cvtColor(frame[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB))
            tmp.replace(out / p["file"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="a video file or a folder of videos")
    ap.add_argument("--out", help="default: data/own/candidates")
    ap.add_argument("--model", default="yolo-v9-t-640-license-plate-end2end",
                    help="yolo-v9-s-608-license-plate-end2end finds more dark plates but is ~2.5x slower")
    ap.add_argument("--stride", type=int, default=3, help="run the detector on every n-th frame")
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--min-width", type=int, default=80, help="plates narrower than this (pixels) are ignored")
    ap.add_argument("--min-track", type=int, default=5, help="plates detected in fewer frames are ignored")
    ap.add_argument("--max-gap", type=int, default=10, help="detector frames a plate may be missed inside one track")
    ap.add_argument("--keep-sharp", type=int, default=3, help="sharpest frontal frames offered for l (#1 is used)")
    ap.add_argument("--min-gap", type=int, default=10, help="frames between two picked frames of one plate")
    ap.add_argument("--sharp", type=float, default=0.7, help="sharp if >= this x the plate's sharpest frames")
    ap.add_argument("--blur", type=float, default=0.45, help="blurred if <= this x the plate's sharpest frames")
    ap.add_argument("--blur-target", type=float, default=0.3, help="preferred blur level for lb / lbp")
    ap.add_argument("--frontal", type=float, default=0.85, help="frontal if box aspect >= this x the most frontal view")
    ap.add_argument("--oblique", type=float, default=0.75, help="oblique if box aspect <= this x the most frontal view")
    ap.add_argument("--margin", type=float, default=1.0, help="saved crop = plate box + this x plate width/height on each side")
    ap.add_argument("--time-limit", type=float, default=0, help="stop after this many seconds (0 = no limit); rerun to continue")
    ap.add_argument("--repick", action="store_true", help="redo pass 3 only (e.g. after changing thresholds)")
    args = ap.parse_args()

    deadline = time.time() + args.time_limit if args.time_limit > 0 else float("inf")
    src = Path(args.videos)
    videos = sorted(p for p in (src.iterdir() if src.is_dir() else [src])
                    if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"})
    out_root = Path(args.out) if args.out else D.data_root() / "own" / "candidates"
    det = None
    for vi, video in enumerate(videos, 1):
        out = out_root / video.stem
        out.mkdir(parents=True, exist_ok=True)
        if (out / "candidates.csv").exists() and not args.repick:
            print(f"[{vi}/{len(videos)}] {video.name}: done")
            continue
        try:
            if not (out / "detect.done").exists():
                if det is None:
                    from open_image_models import create_detector

                    det = create_detector(args.model, conf_thresh=args.min_conf)
                print(f"[{vi}/{len(videos)}] {video.name}: detecting plates ...", flush=True)
                detect(video, out, det, args, deadline)
            dets = pd.read_csv(out / "detections.csv") if (out / "detections.csv").exists() else pd.DataFrame()
            tracks = tracks_from(dets, args) if len(dets) else []
            print(f"[{vi}/{len(videos)}] {video.name}: {len(tracks)} plates, scoring every frame ...", flush=True)
            score(video, out, tracks, deadline)
            scores = pd.read_csv(out / "scores.csv") if (out / "scores.csv").exists() else pd.DataFrame()
            picks = []
            for ti, t in scores.groupby("track") if len(scores) else []:
                for code, rank, r in pick(t, args):
                    name = f"t{int(ti):02d}_{code}{rank if code == 'l' else ''}.png"
                    picks.append({"video": video.stem, "track": int(ti), "code": code, "rank": rank, "file": name,
                                  "frame": int(r["frame"]), "x1": r["x1"], "y1": r["y1"], "x2": r["x2"], "y2": r["y2"],
                                  "sharp_rel": round(r["sharp_rel"], 3), "aspect_rel": round(r["aspect_rel"], 3),
                                  "plate_width": int(r["width"])})
            if args.repick:
                for old in out.glob("t*.png"):
                    old.unlink()
            save(video, out, picks, deadline, args.margin)
        except OutOfTime:
            print(f"time limit reached in {video.name}; run the same command again to continue")
            return
        cols = ["video", "track", "code", "rank", "file", "frame", "sharp_rel", "aspect_rel", "plate_width", "corners"]
        for p in picks:  # box inside the saved crop
            mx, my = int((p["x2"] - p["x1"]) * args.margin), int((p["y2"] - p["y1"]) * args.margin)
            x0, y0 = min(mx, p["x1"]), min(my, p["y1"])
            p["corners"] = f"{x0} {y0} {x0 + p['x2'] - p['x1']} {y0} {x0 + p['x2'] - p['x1']} {y0 + p['y2'] - p['y1']} {x0} {y0 + p['y2'] - p['y1']}"
        df = pd.DataFrame(picks, columns=cols + ["x1", "y1", "x2", "y2"])[cols]
        df.to_csv(out / "candidates.csv", index=False)
        per = df.groupby("code").size().reindex(ORDER).fillna(0).astype(int).to_dict()
        print(f"[{vi}/{len(videos)}] {video.name}: {len(tracks)} plates, {df['track'].nunique()} with a sharp "
              f"frontal frame; frames {per}")
    print("Next: python scripts/review_frames.py --who A")


if __name__ == "__main__":
    main()
