# UC3M-LP: confidence selection and error attribution

Second locked analysis of the native-view test set in [uc3m_results.md](uc3m_results.md). It reuses the cached frozen-OCR scores of that run (`scores.csv` of the validation and test runs); no OCR or CNN was re-run and no model was trained. The test set had been evaluated before, so this is a second locked version, not a fresh held-out result.

## Rule

Per image, keep the CNN-homography reading (margin .08) only if its mean per-slot OCR confidence exceeds the baseline reading (margin .25) by more than delta; otherwise keep the baseline. The rule never sees the true text. Delta was chosen on the 398 validation crops from 0, .005, .01, .02, .05 and "never switch" (max exact, then min CER, then the larger delta).

| Delta | Validation correct / 398 | Switched to CNN |
|---|---:|---:|
| 0 | 343 | 188 |
| **.005 (locked)** | **346** | 140 |
| .01 | 340 | 126 |
| .02 | 341 | 97 |
| .05 | 333 | 55 |
| never (baseline) | 327 | 0 |

## Error attribution

An image counts as **OCR-intrinsic** when no input is read correctly: neither baseline, annotated homography nor CNN homography on the native view, nor any input of the 0-degree frontal view of the synthetic yaw sweep (daytime only). These are plates the frozen OCR cannot read in any form (occlusion, unusual fonts, masked or damaged characters). They add zero to every paired difference, so excluding them changes no comparison, only the denominator. The 0-degree view is not used alone as a reference because it is itself a warp and shares failure modes with homography.

Test: 35 OCR-intrinsic images, 445 evaluable.

## Test results

Paired difference versus baseline, 95% bootstrap CI over scene clusters (5,000 replicates, seed 253), exact McNemar test, no multiple-comparison correction.

| Scope | Method | Correct / N | Difference | 95% CI | Gained / lost | McNemar p |
|---|---|---:|---:|---:|---:|---:|
| All | Baseline | 378/480 (78.75%) | | | | |
| All | Annotated homography, always | 370/480 | −1.67 pp | [−5.21, +1.74] | 35 / 43 | .43 |
| All | CNN homography, always | 368/480 | −2.08 pp | [−5.97, +1.80] | 47 / 57 | .38 |
| All | **Confidence selection** | **392/480 (81.67%)** | **+2.92 pp** | **[+0.21, +5.76]** | **29 / 15** | **.049** |
| Evaluable | Baseline | 378/445 (84.94%) | | | | |
| Evaluable | Confidence selection | 392/445 (88.09%) | +3.15 pp | [+0.00, +6.21] | 29 / 15 | .049 |
| Evaluable, day | Baseline / selection | 337 / 348 of 397 | +2.77 pp | [−0.52, +6.16] | 26 / 15 | .12 |
| Evaluable, night | Baseline / selection | 41 / 44 of 48 | +6.25 pp | [+0.00, +14.00] | 3 / 0 | .25 |

If each image could pick whichever of baseline and CNN homography reads it correctly, 425/480 would be correct; selection reaches 392.

## Limitations

- p = .049 is uncorrected; with a Holm correction across the other perspective policies it may not hold. The evidence is marginal.
- Selection runs the OCR twice per plate.
- Confidence is the mean OCR output-slot score, not a calibrated probability.
- All paths start from annotated loose crops; this is not end-to-end detection.

## Reproduction

```powershell
python scripts/perspective/select_and_attribute.py `
  --val-scores  results/uc3m_native_val/scores.csv `
  --test-scores results/uc3m_native_test/scores.csv `
  --yaw-test-scores results/uc3m_yaw_gate_test/scores.csv `
  --output results/uc3m_select_test
```

Outputs: `summary.csv`, `paired_uncertainty.json`, `per_image.csv`, `locked_select.json`, and `review_unrecoverable.csv` (OCR-intrinsic images, with empty columns for manual tags).
