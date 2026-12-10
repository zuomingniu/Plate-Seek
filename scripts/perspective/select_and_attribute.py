"""Post-OCR confidence selection and error attribution for UC3M native views.

Reuses cached frozen-OCR scores; runs no OCR and loads no model.

1. Selection (rule locked on val, applied once to test):
   per image keep the learned-homography reading only if its mean per-slot
   OCR confidence beats the baseline reading by more than delta; otherwise keep
   the baseline. delta is chosen on val (max exact, then min CER, then the
   larger delta). The rule never sees the true text.

2. Attribution (method-neutral): an image is
   - ocr_intrinsic : NO input is read correctly, neither baseline, annotated
                     nor learned on the native view, nor any input of the
                     0-degree frontal reference when the yaw sweep has one.
                     Occlusion, unusual fonts, masked/damaged characters, OCR
                     limits. Such images add zero to every paired difference,
                     so leaving them out changes no comparison, only the
                     denominator. Listed for manual tagging, reported apart.
   - evaluable     : at least one input is read correctly somewhere, so the
                     outcome depends on the input the OCR receives. Main scope.
   A frontal reference is NOT used alone: the 0-degree view is itself a warp
   and shares failure modes with homography, so "reference fails" by itself
   would excuse warp-induced errors.
   --reference CSV (image_id,reference_ok with 1/0) adds another reference,
   e.g. the `_c` clean photo of self-collected vehicles.

Paired differences versus baseline get a scene-cluster bootstrap CI (same
convention as report_public.py) and an exact McNemar p-value.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

DELTAS = [0.0, 0.005, 0.01, 0.02, 0.05, 1.0]  # 1.0 = never switch (baseline)
TAGS = ["occluded", "special_font", "masked_or_damaged", "blur", "glare", "other"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def by_image(rows: list[dict[str, str]], learned_margin: float) -> dict[str, dict[str, dict]]:
    """image_id -> {baseline, annotated_homography, learned_homography} at the locked margins."""
    table: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        method = row["method"]
        if method == "learned_homography" and abs(float(row["margin"]) - learned_margin) > 1e-9:
            continue
        if method == "annotated_homography" and method in table[row["image_id"]]:
            continue  # val sweeps margins; keep the first, it is only reported, never selected
        table[row["image_id"]][method] = {
            "exact": int(row["exact"]),
            "cer": float(row["cer"]),
            "confidence": float(row["confidence"]),
            "failed": int(row.get("failed", 0) or 0),
            "artifact": row.get("artifact", ""),
            "path": row.get("path", ""),
            "plate_text": row.get("plate_text", ""),
        }
    missing = [i for i, m in table.items() if not {"baseline", "learned_homography"} <= set(m)]
    if missing:
        raise ValueError(f"{len(missing)} images lack baseline or learned rows at margin {learned_margin}, e.g. {missing[:3]}")
    return table


def choose(items: dict[str, dict], delta: float) -> dict:
    base, learned = items["baseline"], items["learned_homography"]
    if not learned["failed"] and learned["confidence"] - base["confidence"] > delta:
        return {**learned, "chosen": "learned_homography"}
    return {**base, "chosen": "baseline"}


def lock_delta(val: dict[str, dict[str, dict]]) -> tuple[float, list[dict]]:
    scores = []
    for delta in DELTAS:
        picked = [choose(items, delta) for items in val.values()]
        scores.append({
            "delta": delta,
            "exact": sum(p["exact"] for p in picked),
            "n": len(picked),
            "mean_cer": float(np.mean([p["cer"] for p in picked])),
            "switched": sum(p["chosen"] != "baseline" for p in picked),
        })
    best = sorted(scores, key=lambda s: (-s["exact"], s["mean_cer"], -s["delta"]))[0]
    return best["delta"], scores


def reference_from_yaw(rows: list[dict[str, str]]) -> dict[str, int]:
    """1 if any input of the 0-degree canonical view is read correctly, else 0."""
    status: dict[str, int] = {}
    for row in rows:
        if int(row["angle"]) != 0:
            continue
        status[row["image_id"]] = max(status.get(row["image_id"], 0), int(row["exact"]))
    return status


def exact_mcnemar(gained: int, lost: int) -> float:
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(image_ids: list[str], method_exact: dict[str, int], base_exact: dict[str, int]) -> dict:
    clusters: dict[str, list[int]] = defaultdict(list)
    for image_id in image_ids:
        clusters[image_id.rsplit("_", 1)[0]].append(method_exact[image_id] - base_exact[image_id])
    totals = np.array([sum(v) for v in clusters.values()])
    counts = np.array([len(v) for v in clusters.values()])
    rng = np.random.default_rng(253)
    index = rng.integers(0, len(totals), (5000, len(totals)))
    boot = totals[index].sum(1) / counts[index].sum(1)
    gained = sum(method_exact[i] > base_exact[i] for i in image_ids)
    lost = sum(method_exact[i] < base_exact[i] for i in image_ids)
    return {
        "delta_pp": 100 * float(totals.sum() / counts.sum()),
        "ci95_pp": [100 * float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "gained": int(gained),
        "lost": int(lost),
        "mcnemar_p": exact_mcnemar(int(gained), int(lost)),
        "scenes": int(len(totals)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val-scores", type=Path, required=True, help="compare_public.py val run: scores.csv")
    parser.add_argument("--test-scores", type=Path, required=True, help="compare_public.py locked test run: scores.csv")
    parser.add_argument("--yaw-test-scores", type=Path, help="yaw_gate.py test run: scores.csv (0-degree frontal reference)")
    parser.add_argument("--reference", type=Path, help="CSV image_id,reference_ok overriding the yaw reference")
    parser.add_argument("--learned-margin", type=float, default=0.08, help="locked learned margin (uc3m_native_rectification.json)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a new output directory")

    val = by_image(read_csv(args.val_scores), args.learned_margin)
    test = by_image(read_csv(args.test_scores), args.learned_margin)
    if set(val) & set(test):
        raise SystemExit("val and test share image ids")
    delta, val_scores = lock_delta(val)

    reference: dict[str, int] = {}
    if args.yaw_test_scores:
        reference.update(reference_from_yaw(read_csv(args.yaw_test_scores)))
    if args.reference:
        reference.update({r["image_id"]: int(r["reference_ok"]) for r in read_csv(args.reference)})

    per_image = []
    for image_id, items in sorted(test.items()):
        picked = choose(items, delta)
        any_correct = max(items["baseline"]["exact"], items["learned_homography"]["exact"])
        native_any = max(items[m]["exact"] for m in items)
        category = "evaluable" if native_any or reference.get(image_id, 0) else "ocr_intrinsic"
        per_image.append({
            "image_id": image_id,
            "artifact": items["baseline"]["artifact"],
            "category": category,
            "baseline": items["baseline"]["exact"],
            "annotated_always": items.get("annotated_homography", {}).get("exact", ""),
            "learned_always": items["learned_homography"]["exact"],
            "selected": picked["exact"],
            "selected_from": picked["chosen"],
            "baseline_or_learned_correct": any_correct,
            "baseline_confidence": f'{items["baseline"]["confidence"]:.5f}',
            "learned_confidence": f'{items["learned_homography"]["confidence"]:.5f}',
            "baseline_path": items["baseline"]["path"],
            "learned_path": items["learned_homography"]["path"],
        })

    methods = ["annotated_always", "learned_always", "selected"]
    scopes = {
        "all": per_image,
        "evaluable": [r for r in per_image if r["category"] == "evaluable"],
        "evaluable_day": [r for r in per_image if r["category"] == "evaluable" and r["artifact"] == "day"],
        "evaluable_night": [r for r in per_image if r["category"] == "evaluable" and r["artifact"] == "night"],
        "ocr_intrinsic": [r for r in per_image if r["category"] == "ocr_intrinsic"],
    }
    summary, uncertainty = [], {}
    for scope, rows in scopes.items():
        if not rows:
            continue
        ids = [r["image_id"] for r in rows]
        base = {r["image_id"]: r["baseline"] for r in rows}
        summary.append({"scope": scope, "method": "baseline", "correct": sum(base.values()), "n": len(rows),
                        "oracle_baseline_or_learned": sum(r["baseline_or_learned_correct"] for r in rows)})
        for method in methods:
            if any(r[method] == "" for r in rows):
                continue
            exact = {r["image_id"]: int(r[method]) for r in rows}
            summary.append({"scope": scope, "method": method, "correct": sum(exact.values()), "n": len(rows),
                            "oracle_baseline_or_learned": ""})
            uncertainty[f"{scope}/{method}"] = paired(ids, exact, base)

    review = [
        {"image_id": r["image_id"], "category": r["category"], "baseline_path": r["baseline_path"],
         "learned_path": r["learned_path"], **{tag: "" for tag in TAGS}, "note": ""}
        for r in per_image
        if r["category"] == "ocr_intrinsic"
    ]

    args.output.mkdir(parents=True)
    lock = {"selection_split": "val", "rule": "learned if conf_learned - conf_baseline > delta else baseline",
            "delta": delta, "learned_margin": args.learned_margin, "val_sweep": val_scores,
            "confidence": "mean per-slot OCR probability", "uses_true_text": False}
    (args.output / "locked_select.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    write_csv(args.output / "per_image.csv", per_image)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "review_unrecoverable.csv", review)
    (args.output / "paired_uncertainty.json").write_text(json.dumps(uncertainty, indent=2), encoding="utf-8")

    print(f"Locked delta on val: {delta}")
    for row in summary:
        key = f'{row["scope"]}/{row["method"]}'
        extra = uncertainty.get(key)
        tail = ""
        if extra:
            low, high = extra["ci95_pp"]
            tail = (f'  {extra["delta_pp"]:+.2f} pp [{low:+.2f}, {high:+.2f}]  '
                    f'+{extra["gained"]}/-{extra["lost"]}  McNemar p={extra["mcnemar_p"]:.3g}')
        print(f'{key:38s} {row["correct"]}/{row["n"]}{tail}')
    print(f"Manual review list: {len(review)} images -> {args.output / 'review_unrecoverable.csv'}")


if __name__ == "__main__":
    main()
