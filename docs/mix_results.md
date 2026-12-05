# Low light + motion blur

Owner: Hoi-Lam (Kyna) Hui. Settings locked at commit `c8cd83f` (`configs/final_mix.yaml`, `configs/final_mix_real.yaml`); the test split was run once, on 2026-12-01. The order of each chain was chosen on validation data by a rule committed beforehand (`configs/mix_real.yaml`, commit `476ba89`): deblur first, then enhance, for both deblurring methods.

- On synthetic data, **NAFNet → NAC** (noise-aware CLAHE) is best in all four darkest conditions (exposure ×0.03) and at ×0.1, 40 px. At ×0.03 and 40 px it raises accuracy from 11.1% to 40.1%; low-light enhancement alone reaches 18.4% and deblurring alone 24.5%.
- On our 21 blurred night frames (one per vehicle) all methods lie between 9.5% and 38.1%, with no significant difference; reported descriptively.

![Low light + motion blur test results](figures/mix_test.png)

## Test results

Synthetic: 424 UC3M-LP day test plates, motion blur (5/15/25/40 px, angle uniform over 0–180°) followed by low light (exposure ×1 / ×0.1 / ×0.03, full well 1000, read noise 0.002), 12 conditions. Plate accuracy (%):

| Method | ×1, 5 | 15 | 25 | 40 | ×0.1, 5 | 15 | 25 | 40 | ×0.03, 5 | 15 | 25 | 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| No processing | 80.2 | 67.7 | 48.3 | 22.9 | 69.3 | 57.3 | 38.7 | 14.4 | 49.8 | 41.5 | 26.2 | 11.1 |
| Low light only (`ll_v2`) | **83.0** | 70.0 | 54.5 *** | 25.7 | **77.1** *** | 66.7 *** | 47.6 *** | 23.1 *** | 74.8 *** | 59.7 *** | 40.6 *** | 18.4 *** |
| Deblur only (`motion_v2_ft60`) | 79.7 | 78.3 *** | 74.3 *** | 67.9 *** | 71.0 | 65.6 *** | 59.9 *** | 50.7 *** | 54.0 * | 45.8 * | 36.8 *** | 24.5 *** |
| Wiener → NAC | 65.8 ↓*** | 74.5 ** | 68.6 *** | 61.3 *** | 59.4 ↓*** | 60.4 | 57.8 *** | 45.5 *** | 52.6 | 49.3 ** | 42.7 *** | 27.4 *** |
| **NAFNet → NAC** | 79.5 | 78.8 *** | 75.9 *** | **71.5** *** | 76.7 ** | 68.6 *** | 65.3 *** | **58.0** *** | **75.9** *** | **64.2** *** | **54.0** *** | **40.1** *** |
| `mix_v1` (confidence selection) | 80.4 | **80.4** *** | **77.4** *** | 71.0 *** | 74.8 * | **69.6** *** | **66.7** *** | 56.1 *** | 71.0 *** | 60.8 *** | 52.4 *** | 36.6 *** |
| Reverse: NAC → Wiener | 55.2 | 71.5 | 64.6 | 49.3 | 61.8 | 59.4 | 50.9 | 31.8 | 57.3 | 54.7 | 39.4 | 18.9 |
| Reverse: NAC → NAFNet | 80.0 | 69.6 | 55.9 | 27.1 | 74.8 | 63.2 | 46.7 | 25.5 | 69.8 | 58.0 | 43.6 | 22.2 |
| Single: NAC | 79.7 | 68.9 | 52.6 | 22.9 | 73.6 | 63.9 | 46.9 | 21.2 | 70.8 | 57.8 | 42.2 | 20.0 |
| Single: NAFNet 3–60 px | 80.2 | 76.2 | 75.7 | 71.0 | 69.8 | 63.7 | 59.7 | 52.4 | 57.3 | 45.5 | 37.0 | 25.5 |
| Single: Wiener two-scale | 62.7 | 72.9 | 67.7 | 58.3 | 48.1 | 54.0 | 46.0 | 35.4 | 21.7 | 19.6 | 13.7 | 8.7 |
| Bound: Wiener true PSF → NAC | 78.8 | 74.8 | 69.6 | 64.9 | 61.8 | 63.7 | 63.2 | 55.7 | 54.7 | 54.5 | 52.4 | 46.2 |
| Bound: Wiener true PSF | 79.5 | 74.1 | 68.2 | 61.6 | 50.9 | 47.6 | 49.8 | 44.6 | 17.9 | 16.7 | 16.5 | 14.4 |

Our blurred night frames (`lowlight+blur`, test: 21 frames, 21 vehicles):

| Method | Accuracy [95% CI] | Gained / lost | McNemar p (Holm) |
|---|---|---|---|
| No processing | 28.6 [9.5, 47.6] | — | — |
| Low light only (`ll_v2`) | 38.1 [19.0, 57.3] | 2 / 0 | 1 |
| Deblur only (`motion_v2_ft60`) | 38.1 [19.0, 57.3] | 2 / 0 | 1 |
| Wiener → NAC | 9.5 | 0 / 4 | 0.63 |
| NAFNet → NAC | 38.1 [19.0, 57.3] | 2 / 0 | 1 |
| `mix_v1` | 33.3 [14.3, 57.1] | 1 / 0 | 1 |

Main comparisons (declared before the test run): `ll_v2`, `motion_v2_ft60`, Wiener → NAC, NAFNet → NAC and `mix_v1`, each against no processing with the exact McNemar test, Holm-corrected within each synthetic condition and within our frames. \*, \*\*, \*\*\* = p < 0.05, 0.01, 0.001; ↓ = significantly worse. Reverse orders, single steps and bounds are not tested.

## Findings

1. **Chaining helps, in the right order.** In dark images (×0.1, ×0.03) with blur of 15 px or more, NAFNet → NAC beats both single modules (secondary comparisons, uncorrected McNemar): at ×0.03 and 40 px it gains 100 plates and loses 8 against `ll_v2` (p = 2e-21), and gains 80 and loses 14 against `motion_v2_ft60` (p = 2e-12). Enhancing before NAFNet is barely better than low light alone at long blur (22.2 vs 40.1), confirming the validation choice (62.2 vs 49.5).
2. **Short blur (5 px) does not need the chain.** `ll_v2` is slightly above NAFNet → NAC at ×1 and ×0.1 (83.0 vs 79.5, 77.1 vs 76.7, not significant). Wiener → NAC is significantly worse at 5 px (×1: 65.8 vs 80.2) because two-scale Wiener without its gate deconvolves almost sharp images.
3. **`mix_v1` is best in intermediate conditions** but 1–5 points below NAFNet → NAC in the darkest ones, where OCR confidence is a weaker guide. It runs all six paths.
4. **Wiener chains are limited by noise.** Even with the true PSF, Wiener alone reaches only 14–18% at ×0.03; adding NAC brings it to 46–55% (bound). Estimated PSFs are worse still in the dark (8.7–21.7%).
5. **Our blurred night frames are inconclusive**: at most 2 frames gained, nothing significant after correction, and the 95% CI spans about 40 points. Wiener → NAC loses 4 frames, as with 5 px synthetic blur: short hand-held blur plus real sensor noise makes deconvolution amplify noise.

## Methods and rules

| Role | Name | Definition |
|---|---|---|
| Low light, single | `nac` | Noise-aware CLAHE: `lowlight.noise_aware_clahe {c0: 2.0, k: 0.1}` (denoise, then CLAHE) |
| Low light, best | `ll_v2` | Low-light v2 selector (none, gamma, CLAHE, NAC, Zero-DCE++, fine-tuned Zero-DCE++) |
| Deblur, single | `wiener_2s`, `nafnet_ft60` | As in `configs/final_motion.yaml` |
| Deblur, best | `motion_v2_ft60` | Motion selector |
| Chains | `wiener_nac`, `nafnet_nac` | Deblur, then NAC (order chosen on val) |
| Reverse (ablation) | `nac_wiener`, `nac_nafnet` | NAC, then deblur |
| Selector | `mix_v1` | Most confident of none, NAC, the two deblurring methods and the two chains |
| Bounds (synthetic) | `wiener_oracle`, `wiener_oracle_nac` | True PSF |

Rules fixed before validation: (1) for each deblurring method, the order with the higher mean accuracy over the eight dark synthetic validation conditions wins, ties going to deblur-first (150 plates: Wiener 46.0 vs 44.8, NAFNet 62.2 vs 49.5); (2) our frames use the same order, and their validation split (20 frames) is reported only; (3) the six `mix_v1` candidates are fixed.

No parameter was retuned for dark images (Wiener K and NAFNet weights come from normally exposed data). NAC is one unit (denoise + CLAHE), so a denoise → deblur → enhance order was not tested.

Runtime (median per crop, synthetic): NAFNet → NAC about 180 ms, `ll_v2` 270 ms, `motion_v2_ft60` 58 ms, `mix_v1` 580 ms. Denoising results are cached within a run, so chains that start with NAC look faster.

## Reproduce

```
python scripts/run_experiment.py --config configs/final_mix.yaml --split test --run-dir results/final_mix_synth_test
python scripts/run_experiment.py --config configs/final_mix_real.yaml --split test --run-dir results/final_mix_real_test
python scripts/report_motion.py results/final_mix_synth_test results/final_mix_real_test \
    --main ll_v2 motion_v2_ft60 wiener_nac nafnet_nac mix_v1 --bound wiener_oracle wiener_oracle_nac \
    --vs ll_v2 motion_v2_ft60 --out results/final_mix_report
python scripts/make_mix_figure.py results/final_mix_report.csv docs/figures/mix_test.png
```
