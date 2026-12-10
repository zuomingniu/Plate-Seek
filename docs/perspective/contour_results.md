# Conventional corners: contour detector in the shared pipeline

Proposal Sec. 5.3: no rectification, a conventional contour-based quadrilateral detector (`geometry.contour`), and annotated corners as an upper bound (homography and affine). Every rectifying branch uses the same warp (`geometry.finish`, margin .25, standard plate aspect), so differences come from the corners. Frozen OCR `cct-s-v2-global-model`. UC3M-LP only: the own-photo manifest (`own_crops.csv`) was not prepared in the team layout for this run.

## Tuning (validation only)

Grid on the 398 UC3M-LP validation crops (real views) and 150 validation day plates at synthetic yaw 30° and 60°: closing kernel {5, 9} × boundary support {0.4, …, 0.9} (`configs/tune_geometry.yaml`). Rule fixed before the runs: highest exact accuracy averaged over both runs, then CER, then failure rate (`scripts/perspective/pick_contour_params.py`).

| Setting | Real val | Synthetic val | Mean | Failure rate |
|---|---:|---:|---:|---:|
| No rectification | 81.7% | 83.3% | 82.5% | – |
| close 5, support 0.4 | 70.9% | 69.3% | 70.1% | 7% |
| close 5, support 0.5 | 71.6% | 70.7% | 71.1% | 9% |
| close 5, support 0.6 | 72.6% | 71.7% | 72.1% | 16% |
| close 5, support 0.9 (**locked**) | 79.4% | 82.7% | 81.0% | 83% |

Accuracy rises monotonically as the detector becomes stricter, i.e. as fewer plates are rectified, and stays below no rectification at every setting. The pick is therefore the strictest grid value; stricter settings would only approach no rectification. A second, high-recall setting (support 0.5, a quadrilateral for 91% of the validation plates) was fixed before the test as `contour_recall`, to show what rectifying with automatic corners does when it is actually applied.

## Test: real views (480 UC3M-LP test crops, run once)

| Branch | Correct | Exact | CER | Corner error | Failure rate | Gained / lost vs. none | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| No rectification | 377 | 78.5% | .049 | – | – | | |
| Contour (locked, support 0.9) | 361 | 75.2% | .067 | .110 | 86% | 5 / 21 | .002 |
| Contour, high recall (support 0.5) | 357 | 74.4% | .086 | .069 | 13% | 35 / 55 | .045 |
| Annotated corners, homography (upper bound) | 371 | 77.3% | .050 | 0 | 0 | 34 / 40 | .56 |
| Annotated corners, affine (upper bound) | 375 | 78.1% | .047 | 0 | 0 | 39 / 41 | .91 |

By lighting: day (424) 79.0% none, 76.4% contour, 74.8% high recall, 78.1% homography, 79.5% affine; night (56) 75.0%, 66.1%, 71.4%, 71.4%, 67.9%. Corner error = mean corner distance / plate diagonal, over the plates where a quadrilateral was found. McNemar p: exact, unadjusted.

## Test: synthetic yaw (200 UC3M-LP day test plates per angle, run once)

| Yaw | None | Contour (locked) | Contour, high recall | Homography (upper bound) | Affine (upper bound) |
|---|---:|---:|---:|---:|---:|
| 0° | 78.0% | 75.0% (fail 87%) | 69.5% (fail 11%) | 75.5% | 79.0% |
| 30° | 79.5% | 77.5% (fail 84%) | 67.5% (fail 10%) | 77.0% | 77.0% |
| 45° | 76.5% | 76.5% (fail 78%) | 63.5% (fail 9%) | 77.0% | 78.5% |
| 60° | 76.0% | 76.5% (fail 64%) | 63.0% (fail 12%) | 75.5% | 75.0% |

High recall vs. none: −8.5 to −13 points at every angle (McNemar p ≤ .009). The locked setting is within ±3 points of none (p ≥ .07).

## Findings

1. **Automatic contour corners hurt recognition.** Applied to most plates, the detector loses 4 points on real views and 8.5–13 points under synthetic yaw. Its corners are about 5–12% of the plate diagonal off (CNN corners on the same validation data: 1.4%), and a wrong quadrilateral crops or shears the characters.
2. **The validation pick turns the detector into a near no-op**, and even then it loses on the real test (5 gained, 21 lost on the 67 plates it rectified).
3. **Even perfect corners do not help here.** Homography and affine from the annotated corners stay within 1.3 points of no rectification on real views and within 2.5 points at every synthetic yaw up to 60°: the frozen recognizer already tolerates these views, so resampling costs about as much as rectification gains (consistent with `docs/combined_results.md`).
4. The detector needs a closed plate border; when the border is weak, no candidate passes the area, aspect and support checks, and the crop is passed on unrectified (the limitation anticipated in Proposal Sec. 3.2).

## Reproduction

See the run table in [README.md](README.md#shared-pipeline-runs). Run directories: `results/tune_contour_real`, `results/tune_contour_synth`, `results/contour_choice.json`, `results/real_geometry_test`, `results/geometry_synth_test` (not in Git).
