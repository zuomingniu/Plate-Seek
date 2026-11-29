"""Automatic first-pass labels (corners + plate text) for our own photos, to be CHECKED
by a person with  python scripts/annotate-kyna.py --folder ... --review <auto.csv>  before use
(scripts/annotate.py has no review mode).

    python scripts/prelabel.py --folder data/own/raw/K

Per photo: YOLOv9 plate detector (open-image-models) -> plate segmented inside the box
(GrabCut) and 4 corners fitted to it (falls back to the box) -> rectified crop -> fast-plate-ocr.
Plate text comes from the vehicle's clean _c photo (voted over its other photos if there is
none), so every photo of one car gets the same text; with several plates in view, the one
reading closest to that text is taken. Writes data/own/labels_<W>_auto.csv with two extra columns:
  ocr       what OCR read on this photo
  flags     reasons to look closely (box_corners, ocr_disagree, check_text, N_plates, ...)
Photos already in labels_<W>.csv are not touched.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from alpr.data import format_corners, imread_rgb, rel_to_data
from alpr.own import parse_name

FIELDS = ["image_id", "path", "plate_text", "plate_id", "split", "source", "artifact", "severity", "corners", "ocr", "ocr_conf", "flags"]


def order_corners(pts: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL: clockwise around the centre, starting at the corner nearest the top left
    of the upright bounding box (sorting by x+y / y-x twists strongly rolled plates)."""
    pts = pts.reshape(-1, 2).astype(np.float32)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    ref = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    k = min(range(4), key=lambda k: ((np.roll(pts, -k, 0) - ref) ** 2).sum())
    return np.roll(pts, -k, 0)


def _intersect(l1, l2):
    """Lines as (point, direction)."""
    (p1, d1), (p3, d2) = l1, l2
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def quad_from_mask(mask: np.ndarray) -> np.ndarray | None:
    """Quad around the largest blob: its hull is cut to 4 sides, then a robust line is fitted
    to the hull points of each side (middle part only: plate corners are rounded) and the
    four lines are intersected."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.01, 0.1, 19):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    outline = np.zeros(mask.shape, np.uint8)
    cv2.polylines(outline, [hull], True, 255, 1)
    pts = np.argwhere(outline > 0)[:, ::-1].astype(np.float32)
    lines = []
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        n = np.linalg.norm(b - a) + 1e-6
        d = (b - a) / n
        rel = pts - a
        along, across = rel @ d, np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        sel = pts[(along > 0.12 * n) & (along < 0.88 * n) & (across < 0.06 * n + 2)]
        if len(sel) < 8:
            lines.append((a, d))
            continue
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], np.float32), np.array([vx, vy], np.float32)))
    q = [_intersect(lines[k - 1], lines[k]) for k in range(4)]
    return order_corners(quad if any(c is None for c in q) else np.array(q, np.float32))


def fit_corners(img: np.ndarray, box) -> tuple[np.ndarray, bool]:
    """Fit the plate quad to a detector box. Returns (corners, fitted).

    The plate is segmented with GrabCut: the middle of the box is plate for sure, the rest of
    the box probably, a thin band around it probably not (a rolled plate sticks out a little),
    everything further out is background. The quad is fitted to that segment; falls back to
    the box when the segment is implausible. On the hand-checked K photos the largest corner
    error has a median of 5% of the plate width (line search along the box edges: 12%)."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    X0, Y0 = max(0, int(x1 - 0.35 * bw)), max(0, int(y1 - 0.45 * bh))
    X1, Y1 = min(W, int(x2 + 0.35 * bw)), min(H, int(y2 + 0.45 * bh))
    scale = 480 / (X1 - X0)
    small = cv2.resize(img[Y0:Y1, X0:X1], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    L, T, R, B = [(v - o) * scale for v, o in ((x1, X0), (y1, Y0), (x2, X0), (y2, Y0))]
    w, h = R - L, B - T
    cx, cy = (L + R) / 2, (T + B) / 2
    box_s = np.array([[L, T], [R, T], [R, B], [L, B]], np.float32)
    off = np.array([X0, Y0], np.float32)

    mask = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
    mask[max(0, int(T - 0.06 * h)):int(B + 0.06 * h), max(0, int(L - 0.06 * w)):int(R + 0.06 * w)] = cv2.GC_PR_BGD
    mask[int(T):int(B), int(L):int(R)] = cv2.GC_PR_FGD
    mask[int(cy - 0.15 * h):int(cy + 0.15 * h), int(cx - 0.25 * w):int(cx + 0.25 * w)] = cv2.GC_FGD
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, None, np.zeros((1, 65)), np.zeros((1, 65)),
                5, cv2.GC_INIT_WITH_MASK)
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    k = max(3, int(0.04 * w)) | 1  # close the characters, drop thin leaks
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return box_s / scale + off, False
    keep = lab[int(cy), int(cx)] or 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    q = quad_from_mask((lab == keep).astype(np.uint8) * 255)
    if q is None or cv2.contourArea(q) < 0.25 * w * h:
        return box_s / scale + off, False
    return q / scale + off, True


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def rectify(img: np.ndarray, corners: np.ndarray, w=256, h=128) -> np.ndarray:
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(corners.astype(np.float32), dst), (w, h))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--out", help="default: data/own/labels_<W>_auto.csv")
    ap.add_argument("--debug-dir", help="save overlay + rectified crop per photo here (stays local!)")
    args = ap.parse_args()

    from fast_plate_ocr import LicensePlateRecognizer
    from open_image_models import LicensePlateDetector

    det = LicensePlateDetector(detection_model="yolo-v9-s-608-license-plate-end2end", conf_thresh=0.2)
    ocr = LicensePlateRecognizer("cct-s-v2-global-model")

    folder = Path(args.folder)
    files = sorted((f for f in folder.glob("*.jpg") if parse_name(f.stem)), key=lambda f: f.stem)
    who = parse_name(files[0].stem)["vehicle"][0]
    out = Path(args.out) if args.out else folder.parent.parent / f"labels_{who}_auto.csv"
    dbg = Path(args.debug_dir) if args.debug_dir else None
    if dbg:
        dbg.mkdir(parents=True, exist_ok=True)

    def read_plate(img, b):
        corners, fitted = fit_corners(img, (b.x1, b.y1, b.x2, b.y2))
        box = order_corners(np.array([[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]]))
        reads = []
        for c in ([corners, box] if fitted else [corners]):
            p = ocr.run(rectify(img, c), return_confidence=True)[0]
            conf = float(np.mean(p.char_probs)) if getattr(p, "char_probs", None) is not None else 0.0
            reads.append((conf, p.plate.replace("_", "")))
        conf, text = max(reads)
        return corners, fitted, text, conf

    # clean photos first: they define each vehicle's plate text
    files.sort(key=lambda f: (parse_name(f.stem)["code"] != "c", f.stem))
    text_of, rows = {}, []
    for i, f in enumerate(files, 1):
        info = parse_name(f.stem)
        vid = info["vehicle"]
        img = imread_rgb(f)
        flags = []
        dets = det.predict(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if not dets:
            dets = det.predict(cv2.cvtColor(cv2.convertScaleAbs(img, alpha=2.0), cv2.COLOR_RGB2BGR))  # dark photos
        if not dets:
            rows.append({"info": info, "f": f, "corners": None, "ocr": "", "conf": 0.0, "flags": ["no_plate"]})
            print(f"{i}/{len(files)} {f.stem}: no plate")
            continue
        cands = [(d, *read_plate(img, d.bounding_box)) for d in dets]
        ref = text_of.get(vid)
        if len(cands) > 1:
            flags.append(f"{len(cands)}_plates")
            if ref:  # several cars in view: take the plate that reads most like this vehicle's
                key = lambda c: (edit_distance(c[3], ref), -c[0].confidence)
            else:  # the clean photo: the largest plate is the subject
                key = lambda c: -c[0].bounding_box.width * c[0].bounding_box.height
            cands.sort(key=key)
        d, corners, fitted, text, conf = cands[0]
        if d.confidence < 0.5:
            flags.append("low_det")
        if not fitted:
            flags.append("box_corners")
        if info["code"] == "c":
            text_of[vid] = text
        rows.append({"info": info, "f": f, "corners": corners, "ocr": text, "conf": conf, "flags": flags})
        print(f"{i}/{len(files)} {f.stem}: {text} ({conf:.2f}) {' '.join(flags)}")
        if dbg:
            vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 255, 0), 6)
            b = d.bounding_box
            cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), (255, 0, 0), 3)
            cv2.imwrite(str(dbg / f"{f.stem}.jpg"), cv2.resize(vis, None, fx=0.25, fy=0.25))
            cv2.imwrite(str(dbg / f"{f.stem}_crop.png"), cv2.cvtColor(rectify(img, corners), cv2.COLOR_RGB2BGR))
    rows.sort(key=lambda r: r["f"].stem)
    # vehicles whose clean photo is missing: confidence-weighted vote
    for vid in {r["info"]["vehicle"] for r in rows} - set(text_of):
        votes = Counter()
        for r in rows:
            if r["info"]["vehicle"] == vid and r["ocr"]:
                votes[r["ocr"]] += r["conf"]
        if votes:
            text_of[vid] = votes.most_common(1)[0][0]

    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            vid = r["info"]["vehicle"]
            text = text_of.get(vid, "")
            if r["ocr"] and r["ocr"] != text:
                r["flags"].append("ocr_disagree")
            if r["corners"] is not None and r["conf"] < 0.8:
                r["flags"].append("low_conf")
            if r["info"]["code"] == "c" and r["conf"] < 0.97:
                r["flags"].append("check_text")
            w.writerow({
                "image_id": f"own_{r['f'].stem}", "path": rel_to_data(r["f"]), "plate_text": text,
                "plate_id": vid, "split": "", "source": "own", "artifact": r["info"]["artifact"], "severity": "",
                "corners": format_corners(r["corners"]), "ocr": r["ocr"], "ocr_conf": f"{r['conf']:.2f}",
                "flags": " ".join(r["flags"]),
            })
    n_flag = sum(bool(r["flags"]) for r in rows)
    print(f"\n{len(rows)} photos, {len(text_of)} vehicles, {n_flag} flagged -> {out}")


if __name__ == "__main__":
    main()
