# All three artifacts

Owner: Zuoming (Alex) Niu. Settings locked at commit `342d752` (`configs/final_three.yaml`); the test split was run once, on 2026-12-02. For low light + motion blur alone, see `docs/mix_results.md`.

Deblurring, rectifying and enhancing in this order raises plate accuracy from 39.8% to 59.5% on average over four conditions, significantly in each; no single module exceeds 49.8%. Rectification uses the annotated corners, so these results are an **upper bound** for automatic corner estimation.

## Setup

UC3M-LP day plates receive the three artifacts in the physical order of image formation: perspective (yaw 30° or 60°, pinhole camera at ten plate widths) → motion blur (15 px, random angle) → low light (exposure 0.1 or 0.03, Poisson–Gaussian noise). Each module keeps its locked single-artifact settings; nothing is trained or tuned here.

| Module | Method | Source |
|---|---|---|
| Deblur (D) | NAFNet fine-tuned 3–60 px; comparison: two-scale Wiener (estimated PSF) | `configs/final_motion.yaml` |
| Rectify (R) | Homography from the annotated corners to the standard aspect ratio (upper bound) | `geometry.homography_oracle` |
| Enhance (E) | Noise-aware CLAHE | `configs/final_lowlight.yaml` |

## Test results

100 UC3M-LP day test plates per condition, plate accuracy (%):

| Method | 30°, 0.1 | 30°, 0.03 | 60°, 0.1 | 60°, 0.03 | Mean |
|---|---|---|---|---|---|
| No processing | 52 | 34 | 41 | 32 | 39.8 |
| E only | 57 | 56 *** | 47 | 39 | 49.8 |
| D only | 64 | 40 | 46 | 34 | 46.0 |
| R only | 54 | 34 | 36 | 24 | 37.0 |
| D → R (no E) | 64 | 43 | 47 | 31 | 46.3 |
| R → E (no D) | 59 | 60 *** | 48 | 44 | 52.8 |
| D → E (no R) | **72** ** | 58 *** | **58** ** | 41 | 57.3 |
| **D → R → E** | 69 * | **60** *** | **58** ** | **51** ** | **59.5** |
| Wiener → R → E | 63 | 42 | 46 | 25 | 44.0 |

\*, \*\*, \*\*\* = exact McNemar test against no processing, Holm-corrected over the 8 comparisons in each condition, p < 0.05, 0.01, 0.001. 95% confidence intervals (plate bootstrap) are about ±10 points.

Removing one module from the full chain (points; uncorrected McNemar p, secondary comparison):

| Removed | 30°, 0.1 | 30°, 0.03 | 60°, 0.1 | 60°, 0.03 |
|---|---|---|---|---|
| Enhance (D → R) | −5 (0.38) | **−17** (0.002) | **−11** (0.019) | **−20** (< 0.001) |
| Deblur (R → E) | **−10** (0.031) | 0 | **−10** (0.013) | −7 (0.14) |
| Rectify (D → E) | +3 (0.66) | −2 | 0 | **−10** (0.031) |

## Findings

1. **The full chain is significantly better than no processing in every condition** and has the best mean. It is the best configuration in three conditions; at 30°, 0.1 the chain without rectification is 3 points higher (72 vs 69). In the hardest condition (60°, 0.03) it raises accuracy from 32% to 51% (23 gained, 4 lost).
2. **Each module matters where its artifact dominates.** Enhancement matters most in the dark (−17 to −20 points without it at 0.03); deblurring matters more at exposure 0.1 (−10); rectification matters only at 60° and 0.03 (−10).
3. **Rectification alone is slightly worse than no processing** (37.0 vs 39.8). Resampling a blurred, noisy plate stretches the noise and blur of the far side, and the recognizer already tolerates moderate yaw.
4. **The Wiener chain fails in the dark** (44.0% on average, 25% in the hardest condition): cepstral PSF estimation is unreliable under heavy noise. Wiener K was not retuned for dark inputs.
5. **Validation and test agree**: full chain 62.5% vs 59.5%, no processing 42.0% vs 39.8%.

## Choosing the order (validation)

Rule committed before the validation run (`configs/three.yaml`): with deblurring before enhancement already fixed (`docs/mix_results.md`), place rectification where the mean accuracy over the four conditions is highest; ties go to D → R → E. 100 UC3M-LP day validation plates:

| Order | 30°, 0.1 | 30°, 0.03 | 60°, 0.1 | 60°, 0.03 | Mean |
|---|---|---|---|---|---|
| **D → R → E** | 75 | 67 | 60 | 48 | **62.5** |
| D → E → R | 76 | 61 | 63 | 45 | 61.2 |
| R → D → E | 70 | 64 | 50 | 40 | 56.0 |

Rectifying before deblurring is worst: after a projective warp the blur kernel varies across the image, while NAFNet was trained on uniform blur.

## Limitations

- Synthetic data only: our photos contain one test image with all three artifacts.
- Rectification uses annotated corners; automatic corner estimators can replace `geometry.homography_oracle` through the same interface.
- 100 plates per condition (NAFNet takes about 2 s per crop on a CPU), one blur length (15 px).

## Reproduce

```
python scripts/run_experiment.py --config configs/three.yaml --limit 100 --run-dir results/val_three
python scripts/run_experiment.py --config configs/final_three.yaml --split test --limit 100 --run-dir results/final_three_test
python scripts/report_lowlight.py results/final_three_test --ref d_r_e --out results/final_three_report
```
