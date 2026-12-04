"""Validation-only sampling diagnostic. Does not change source data or tune on test."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from rectify_plates import corners_from_row, read_annotations
from review_ocr_visual import MODEL_NAME, load_ground_truth, prediction_values, edit_distance


def rectify(image, points, margin=0.0, supersample=1, interpolation=cv2.INTER_LINEAR):
    """Margin is defined in rectified coordinates; never clip individual corners.

    Supersampling followed by AREA is an antialiasing candidate, not recovery
    of missing image information. OCR input remains exactly 128x64.
    """
    points = np.asarray(points, np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('Expected finite TL, TR, BR, BL corners')
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < 1:
        raise ValueError('Degenerate or crossed quadrilateral')
    if supersample not in (1, 2, 4) or not 0 <= margin <= .5:
        raise ValueError('Unsupported sampling configuration')
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    transform = cv2.getPerspectiveTransform(points, unit)
    # Pixel-center mapping: downsampling the high-resolution canvas lands
    # at the same low-resolution coordinates as the direct warp.
    s = supersample
    placement = np.array([[s*127/(1+2*margin), 0, s*127*margin/(1+2*margin)+(s-1)/2],
                          [0, s*63/(1+2*margin), s*63*margin/(1+2*margin)+(s-1)/2],
                          [0, 0, 1]], dtype=np.float64)
    crop = cv2.warpPerspective(image, placement @ transform, (128*s, 64*s),
                               flags=interpolation, borderMode=cv2.BORDER_REPLICATE)
    if s != 1:
        crop = cv2.resize(crop, (128, 64), interpolation=cv2.INTER_AREA)
    return crop


def baseline(image, points, area=False):
    h, w = image.shape[:2]
    lo = np.maximum(np.floor(points.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(points.max(0)).astype(int), [w-1, h-1])
    crop = image[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    return cv2.resize(crop, (128, 64), interpolation=cv2.INTER_AREA if area else cv2.INTER_LINEAR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predicted-corners', type=Path, help='Existing model predictions keyed by image_id; baseline still uses annotated box')
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output already exists; choose a new directory')
    root = args.dataset_root
    # Original vehicle-separated validation identities. Test is never read.
    rows = [r for r in read_annotations(root/'annotations/corners.csv')
            if r['image_id'].split('_')[0] in ('V011', 'V012')]
    if not rows:
        raise SystemExit('No validation images')
    truth = load_ground_truth(root/'private/plate_text.csv')
    predicted = json.loads(args.predicted_corners.read_text()) if args.predicted_corners else None
    from fast_plate_ocr import LicensePlateRecognizer
    ocr = LicensePlateRecognizer(MODEL_NAME, device='cpu')
    methods = [('baseline_linear', None), ('baseline_area', None)]
    methods += [(f'warp_s{s}_m{m:g}', (m, s)) for m in (0., .04, .08) for s in (1, 2, 4)]
    details = []
    for row in rows:
        vehicle = row['image_id'].split('_')[0]
        image = cv2.imread(str(root/row['canonical_relpath']))
        if image is None:
            raise FileNotFoundError(row['canonical_relpath'])
        points = corners_from_row(row)
        warp_points = np.asarray(predicted[row['image_id']], np.float32) if predicted is not None else points
        images = [baseline(image, points, name.endswith('area')) if config is None
                  else rectify(image, warp_points, *config) for name, config in methods]
        predictions = ocr.run([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images], return_confidence=True)
        if len(predictions) != len(methods):
            raise RuntimeError('Unexpected OCR result count')
        for (name, _), prediction in zip(methods, predictions):
            text, confidence = prediction_values(prediction)
            gt = truth[vehicle]
            details.append(dict(image_id=row['image_id'], vehicle_id=vehicle, method=name,
                                exact=int(text == gt), cer=edit_distance(gt, text)/max(len(gt), 1),
                                confidence=float(confidence)))
    summary = []
    for name, _ in methods:
        selected = [r for r in details if r['method'] == name]
        base = [r for r in details if r['method'] == 'baseline_linear']
        summary.append(dict(method=name, n=len(selected), exact=sum(r['exact'] for r in selected),
                            cer=float(np.mean([r['cer'] for r in selected])),
                            confidence=float(np.mean([r['confidence'] for r in selected])),
                            corrected=sum(a['exact'] > b['exact'] for a,b in zip(selected,base)),
                            harmed=sum(a['exact'] < b['exact'] for a,b in zip(selected,base))))
    args.output.mkdir(parents=True)
    with (args.output/'validation_details.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0])); writer.writeheader(); writer.writerows(details)
    (args.output/'summary.json').write_text(json.dumps(dict(model=MODEL_NAME, split='V011,V012 validation only',
        corner_source=str(args.predicted_corners) if predicted is not None else 'annotated',
        exploratory=True, methods=summary), indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
