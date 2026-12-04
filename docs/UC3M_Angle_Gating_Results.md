# Angle-gated rectification results

Existing UC3M-finetuned CNN (30 epochs, best epoch 25) and frozen OCR were reused. No additional model training was performed.
The new component estimates a yaw proxy from predicted corners and corrects only when that estimate is strictly greater than the threshold.
Threshold candidates were 0, 30, 45, 60, 70, 90; 90 means never correct. Each branch selects a threshold using validation visible exact match, then CER. Fixed 60 is also reported.

## What the angle means

Let r be the mean horizontal-edge length divided by mean vertical-edge length of the CNN quadrilateral. The estimate is acos(clamp(r/4.5, 0, 1)) in degrees.
This assumes a rectangular 4.5:1 plate and yaw-dominated weak perspective. It is a geometric compression proxy, not calibrated physical pose in a real photo. Pitch, plate proportions, and corner errors can bias it.
The automatic policies never use the known synthetic angle. Policies named known_gt60 are oracle-angle diagnostics. gt in policy names means greater than, not ground truth.

## Native images: exploratory follow-up

Native test has 480 crops from the previously evaluated test set. The new strategy was developed after native baseline results were seen, so these are exploratory results requiring new independent confirmation.
Val-selected thresholds: {"annotated_homography": 30, "learned_homography": 30}

| Policy | Correct / N | Visible exact | Mean CER | Confidence | Triggered | Corrected / harmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 378/480 | 78.75% | 0.0487 | 0.94790 | 0 | 0/0 |
| annotated_homography_always | 370/480 | 77.08% | 0.0508 | 0.94630 | 480 | 35/43 |
| annotated_homography_gt30 | 382/480 | 79.58% | 0.0458 | 0.94977 | 59 | 8/4 |
| annotated_homography_gt60 | 379/480 | 78.96% | 0.0478 | 0.94861 | 6 | 1/0 |
| learned_homography_always | 368/480 | 76.67% | 0.0512 | 0.95004 | 480 | 47/57 |
| learned_homography_gt30 | 381/480 | 79.38% | 0.0462 | 0.95006 | 59 | 10/7 |
| learned_homography_gt60 | 379/480 | 78.96% | 0.0483 | 0.94885 | 6 | 1/0 |

## Controlled synthetic yaw

Daytime only: 341 validation sources and 424 test sources. Angles: 0, 15, 30, 45, 60, 70, 75 degrees; signs are deterministically balanced by source hash.
Source annotations define a canonical 4.5:1 planar reference; width is clamped to 64–640 pixels and focal length is 2*width. Canonicalization and yaw are composed before one rasterization. 0 degrees is the synthetic canonical reference, not the native photo.
Every method receives the same synthesized image. Predicted corners come from an annotated loose crop (25% padding), so this is not end-to-end detection.
Averages below weight all seven angles equally: 2,968 views from 424 sources. They are not 2,968 independent plates and should not be compared directly with native test accuracy.
The underlying source test photos were already used in the native experiment. The synthetic conditions are new, but not an independent new dataset.
Val-selected thresholds: {"annotated_homography": 0, "learned_homography": 0}

| Policy | Correct / N | Visible exact | Mean CER | Confidence | Triggered | Corrected / harmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 2171/2968 | 73.15% | 0.0644 | 0.93860 | 0.0% | 0/0 |
| annotated_homography_always | 2313/2968 | 77.93% | 0.0490 | 0.94870 | 100.0% | 390/248 |
| annotated_homography_estimated_gt0 | 2313/2968 | 77.93% | 0.0490 | 0.94870 | 95.0% | 390/248 |
| annotated_homography_estimated_gt60 | 2296/2968 | 77.36% | 0.0515 | 0.94762 | 42.9% | 248/123 |
| annotated_homography_known_gt60 | 2268/2968 | 76.42% | 0.0544 | 0.94532 | 28.6% | 174/77 |
| learned_homography_always | 2286/2968 | 77.02% | 0.0520 | 0.94835 | 100.0% | 400/285 |
| learned_homography_estimated_gt0 | 2286/2968 | 77.02% | 0.0520 | 0.94826 | 95.0% | 382/267 |
| learned_homography_estimated_gt60 | 2262/2968 | 76.21% | 0.0551 | 0.94614 | 42.9% | 216/125 |
| learned_homography_known_gt60 | 2242/2968 | 75.54% | 0.0569 | 0.94399 | 28.6% | 147/76 |

## CNN accuracy by synthetic angle

| Angle | baseline | learned_homography_always | learned_homography_estimated_gt60 | learned_homography_estimated_gt0 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 77.12% | 79.95% | 77.12% | 79.95% |
| 15 | 79.95% | 77.83% | 79.95% | 77.83% |
| 30 | 77.12% | 78.77% | 77.12% | 78.77% |
| 45 | 73.58% | 76.89% | 73.58% | 76.89% |
| 60 | 71.23% | 75.94% | 75.94% | 75.94% |
| 70 | 68.16% | 75.47% | 75.47% | 75.47% |
| 75 | 64.86% | 74.29% | 74.29% | 74.29% |

## Angle-estimator check on synthetic test

| True absolute yaw | Mean estimate | Mean absolute error | Invalid quads |
| ---: | ---: | ---: | ---: |
| 0 | 5.88 | 5.88 | 0 |
| 15 | 22.99 | 8.06 | 0 |
| 30 | 37.39 | 7.39 | 0 |
| 45 | 50.88 | 5.88 | 0 |
| 60 | 63.71 | 3.71 | 0 |
| 70 | 72.23 | 2.23 | 0 |
| 75 | 76.60 | 1.60 | 0 |

## Uncertainty

95% percentile bootstrap accuracy differences versus baseline, 5,000 resamples of original scene IDs. All derived angles stay together within a cluster. Intervals are exploratory, not multiplicity-adjusted.
- Native annotated_homography_always: -1.67 pp; 95% CI [-5.21, +1.74].
- Native annotated_homography_gt30: +0.83 pp; 95% CI [-0.42, +2.15].
- Native annotated_homography_gt60: +0.21 pp; 95% CI [+0.00, +0.65].
- Native learned_homography_always: -2.08 pp; 95% CI [-5.97, +1.80].
- Native learned_homography_gt30: +0.62 pp; 95% CI [-0.83, +2.21].
- Native learned_homography_gt60: +0.21 pp; 95% CI [+0.00, +0.65].
- Synthetic annotated_homography_estimated_gt0: +4.78 pp; 95% CI [+1.72, +7.68].
- Synthetic annotated_homography_estimated_gt60: +4.21 pp; 95% CI [+2.37, +5.98].
- Synthetic annotated_homography_known_gt60: +3.27 pp; 95% CI [+1.93, +4.55].
- Synthetic learned_homography_estimated_gt0: +3.87 pp; 95% CI [+1.47, +6.19].
- Synthetic learned_homography_estimated_gt60: +3.07 pp; 95% CI [+1.50, +4.58].
- Synthetic learned_homography_known_gt60: +2.39 pp; 95% CI [+1.22, +3.56].

## Limitations

- Scores concern visible characters only; masked UC3M characters are ignored using the existing project scorer.
- Annotated-corner correction is an oracle-localization reference; only CNN-based correction avoids using true corners for the correction step.
- Confidence is a mean output-slot score, not a calibrated correctness probability.
- The angle proxy, known-angle gate, and physical camera pose must not be conflated.
- Contour-corner detection is still not implemented in this experiment.
- Full train/val scene grouping and new independent test data would strengthen confirmation.
