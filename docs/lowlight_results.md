# Low light

Owner: Zuoming (Alex) Niu. Settings locked on 2026-11-15 (`configs/final_lowlight.yaml` = v1, `configs/lowlight_v2.yaml` = v2); the test split was run once for each. A validation-only sensitivity analysis of three parameters was added later and did not change the locked settings.

- **v2 (keep the most confident of six methods) is best**: UC3M-LP night 73.5% → 81.9%, day 79.0% → 83.7%, darkest synthetic level 49% → 77%, all significant.
- **Method 1 (noise-aware CLAHE) is the best single method in the dark**: 71% at exposure 0.03, against 58% for CLAHE.
- **Method 2 (fine-tuned Zero-DCE++) does not beat the pretrained weights.**
- On our 92 night frames, v2 gains 5 and loses none, which is not significant. Motion blur is the bottleneck there; see `docs/mix_results.md`.

Only aggregate numbers are reported here; per-image results stay in `results/` (not tracked).

![Low-light test results](figures/lowlight_test.png)

## Test results

Plate accuracy (%):

| Method | UC3M-LP night (343) | UC3M-LP day (424) | Own, low light (67) | Own, + blur/oblique (25) | Synthetic, exposure 0.03 (100) |
|---|---|---|---|---|---|
| No processing | 73.5 | 79.0 | 79.1 | 28.0 | 49.0 |
| Gamma | 75.2 | 76.9 | 80.6 | 28.0 | 62.0 * |
| CLAHE | 77.6 | 81.4 | 82.1 | 28.0 | 58.0 |
| **Method 1**: noise-aware CLAHE | 78.1 | 80.4 | 82.1 | 32.0 | **71.0** *** |
| Zero-DCE++, pretrained | 75.8 | 76.4 | 82.1 | 28.0 | 66.0 * |
| **Method 2**: Zero-DCE++, fine-tuned | 72.3 | 76.2 | 85.1 | 24.0 | 63.0 * |
| **v2**: confidence selection | **81.9** *** | **83.7** * | 83.6 | **36.0** | **77.0** *** |
| Ablation: denoise after CLAHE | 79.0 | 82.3 | 82.1 | 32.0 | 68.0 ** |
| Extension: auto | 78.1 | 80.0 | 83.6 | 36.0 | 65.0 * |
| Extension: method 2 + OCR loss | 72.3 | 75.2 | 83.6 | 24.0 | 61.0 |

\*, \*\*, \*\*\* = exact McNemar test against no processing, Holm-corrected over the 9 comparisons of each group, p < 0.05, 0.01, 0.001. Other synthetic exposures (1.0 / 0.3 / 0.1): no processing 74 / 73 / 69%, v2 81 / 80 / 75%, method 1 77 / 70 / 74%.

v2 against no processing (CER compared with the Wilcoxon signed-rank test, same correction):

| Data | Accuracy | 95% CI (plate bootstrap) | Gained / lost | McNemar p (Holm) | CER | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| UC3M-LP night (343) | 73.5 → 81.9 | [77.8, 86.0] | 36 / 7 | < 0.001 | 0.072 → 0.052 | 0.007 |
| UC3M-LP day (424) | 79.0 → 83.7 | [80.4, 87.3] | 28 / 8 | 0.011 | 0.047 → 0.036 | 0.38 |
| Own night, all (92) | 65.2 → 70.7 | [60.9, 80.2] | 5 / 0 | 0.56 | 0.110 → 0.095 | 1 |
| Synthetic 0.03 (100) | 49 → 77 | [68, 85] | 31 / 3 | < 0.001 | 0.192 → 0.096 | < 0.001 |

Runtime per crop (CPU, median on UC3M-LP night): gamma < 1 ms, CLAHE 3 ms, Zero-DCE++ 50–90 ms, method 1 about 280 ms; v2 runs all six (about 0.4 s) plus six OCR passes.

## Findings

1. **v2 is best or tied on every set**, except our 67 frames without blur, where it reads one fewer than method 2 (83.6 vs 85.1). Each method helps on a different subset: on the 859 real test images v2 keeps the original 20% of the time and each other method 14–18%.
2. **OCR confidence predicts correctness.** Over all six versions of the real test images, readings with confidence ≥ 0.98 are correct 94% of the time, 0.8–0.9 50%, below 0.8 only 8%. All 19 v2 readings below 0.8 are wrong, so low confidence could be used to reject a plate instead of returning a wrong number.
3. **The selector is not at its ceiling.** Picking a correct candidate whenever one exists (an oracle that needs the label) gives 89.8% at night, 91.3% by day and 85% at exposure 0.03; v2 is about 8 points below.
4. **Method 1 wins in the dark because it denoises first.** It estimates the noise, denoises in a variance-stabilized domain, then limits CLAHE by the noise level. Denoising after enhancement drops it from 71% to 68%. On brighter images (exposure 0.3, UC3M-LP day) it has no advantage, as denoising removes some detail.
5. **Method 2 does not beat the pretrained weights.** Zero-DCE++ learns a tone curve and cannot remove noise; adding an OCR loss does not change this.
6. **Motion blur limits our night frames**: blurred frames are read only 24–36% of the time, which enhancement alone cannot fix.

## Methods

| Role | Method (config name) | Description | Parameters |
|---|---|---|---|
| Baseline | No processing (`none`) | — | — |
| Common | Gamma (`gamma`) | Global curve | γ = 0.6 (train) |
| Common, classical | CLAHE (`clahe`) | Tile-wise equalization of the CIELAB L channel | clip 1.5 (train), 8×8 tiles |
| **Method 1**, classical | Noise-aware CLAHE (`noise_aware_clahe`) | Noise σ̂ from the wavelet MAD; Poisson–Gaussian fit → generalized Anscombe transform → non-local means (strength from the noise) → inverse transform; gamma first on very dark inputs; CLAHE clip = c0 / (1 + k·σ̂) | c0 = 2, k = 0.1 (train) |
| Common, learned | Zero-DCE++, pretrained (`zero_dce`) | Official weights; curve estimated on a 64-row thumbnail, applied at full resolution | — |
| **Method 2**, learned | Zero-DCE++, fine-tuned (`zero_dce_zeroref`) | Official zero-reference losses (no labels, no clean reference), fine-tuned on our 270 train night frames and darkened UC3M-LP day train plates | 1 epoch (val), target exposure 0.6 |
| **v2** | Confidence selection (`select`) | Runs the six methods above and keeps the version with the highest mean per-character OCR probability; never sees the label | Rules fixed on val |
| Ablation | Denoise after CLAHE (`nac_denoise_after`) | Method 1 with the order swapped | As method 1 |
| Extension | Auto (`auto`) | Measures noise, brightness and contrast, applies only the steps needed | Train |
| Extension | Method 2 + OCR loss (`zero_dce_ocr`) | Adds −log P(true plate) during fine-tuning; uses train labels | 4 epochs (val) |

Tried on validation and dropped for v2 (see the header of `configs/lowlight_v2.yaml`): the minimum instead of the mean slot probability; more candidates (12: more candidates bring more confident mistakes, at most +1 point); keeping the original unless another version is clearly better.

## Data use

- **Train**: Zero-DCE++ fine-tuning; parameter search for the classical methods (`configs/tune_lowlight.yaml`).
- **Validation**: Zero-DCE++ epochs, v2 rules, and the sensitivity analysis below.
- **Test**: v1 run once after locking, then v2 run once after locking. Reducing the candidate pool from 12 methods to the six in the proposal was decided by method structure and recomputed from the stored test outputs, without a new run.
- **All 343 UC3M-LP night plates are test data**: the final Zero-DCE++ weights never train on UC3M-LP night images (`--no-uc3m-night`), and no tuning uses them. This replaces the planned 5-fold cross-validation (the official night test split has only 56 plates).
- Our photos are split by vehicle; the 92 test frames (46 vehicles) do not overlap with train or validation.

## Validation sensitivity

The proposal planned to tune the CLAHE tile size, the Zero-DCE++ curve-estimation scale and the target exposure on validation data. This was done after the test run, so it only shows how far the locked values are from the validation optimum; the settings were not changed.

Real validation: 341 UC3M-LP day plates + 97 of our night frames. Synthetic validation: 100 UC3M-LP day validation plates darkened to the four test exposures. Plate accuracy (%):

| Method | Setting | UC3M-LP day | Own night | Synthetic, dark (0.1, 0.03) | Synthetic, all four |
|---|---|---|---|---|---|
| No processing | — | 82.4 | 77.3 | 60.0 | 70.5 |
| CLAHE | tiles 4×4 | 83.0 | 79.4 | **70.5** | **77.2** |
| CLAHE | **tiles 8×8 (locked)** | **83.9** | 79.4 | 67.5 | 74.8 |
| CLAHE | tiles 16×16 | 78.9 | 79.4 | 65.5 | 73.0 |
| Method 1 | tiles 4×4 | **81.5** | 78.4 | 79.0 | **81.0** |
| Method 1 | **tiles 8×8 (locked)** | 80.9 | 79.4 | **79.5** | 80.0 |
| Method 1 | tiles 16×16 | 80.4 | **80.4** | 76.5 | 79.5 |
| Zero-DCE++, pretrained | 32 rows | **80.6** | 79.4 | 76.5 | 80.2 |
| Zero-DCE++, pretrained | **64 rows (locked)** | 78.0 | 80.4 | **77.0** | **80.8** |
| Zero-DCE++, pretrained | 128 rows | 77.4 | 80.4 | 74.5 | 77.2 |
| Zero-DCE++, pretrained | 256 rows | 72.7 | **81.4** | 69.0 | 70.5 |
| Method 2 | 32 rows | **79.2** | 80.4 | **75.0** | **78.8** |
| Method 2 | **64 rows (locked)** | 76.8 | 79.4 | 74.0 | 77.5 |
| Method 2 | 128 rows | 72.1 | 80.4 | 68.5 | 69.2 |
| Method 2 | 256 rows | 68.0 | **82.5** | 54.5 | 58.8 |

Method 2 target exposure E (1 epoch, no UC3M-LP night; scored with the training script's validation set: 97 own night frames + 80 synthetic plates × 3 exposures):

| E | Own night | Synthetic | Mean |
|---|---|---|---|
| Official weights (no fine-tuning) | 78.4 | 74.6 | 76.5 |
| 0.4 | 76.3 | 72.5 | 74.4 |
| 0.5 | 78.4 | 73.8 | 76.1 |
| **0.6 (locked, official value)** | **78.4** | **75.0** | **76.7** |
| 0.7 | 74.2 | 71.7 | 72.9 |

Retraining with E = 0.6 reproduces `weights/zero_dce_zeroref.pth` to within 2×10⁻⁶ (floating-point differences between machines).

- The locked values are at or near the validation optimum: E = 0.6 is best, and 8×8 tiles are best for method 1 on dark images. 4×4 tiles would give CLAHE +3 points on dark synthetic images but −0.9 on UC3M-LP day.
- Method 2 with 32 rows would gain 1–2.4 points but still not beat the pretrained weights or method 1.
- Estimating the curve at higher resolution is worse on dark images (method 2: 74.0 → 54.5), because the curve follows noise and local texture.

## Differences from the proposal

| Proposal | Done | Reason |
|---|---|---|
| CLAHE tiles 4/8/16, clip 1–4 | Clip searched on train (1.5), tiles locked at 8; 4 and 16 checked on validation afterwards | Tile comparison came after the test run, reported only |
| Noise-aware CLAHE: σ̂ from wavelet MAD, NLM and clip set by σ̂, gamma when very dark | All done; noise additionally fitted as Poisson–Gaussian and removed in the variance-stabilized domain | Low-light noise depends on brightness, one σ̂ is not enough |
| Zero-DCE++ fine-tuned on UC3M-LP night train + own data; exposure and scale tuned on val | Fine-tuned on our night frames + darkened UC3M-LP day plates; epochs chosen on val; exposure and scale checked on val afterwards | Keeps all 343 UC3M-LP night plates for testing |
| Compare six methods; denoise-before/after ablation | Done | Denoising first is better (71 vs 68 at exposure 0.03) |
| Metrics: accuracy, CER, McNemar, bootstrap CI, Wilcoxon on CER | Done, with Holm correction | — |
| Not in the proposal | v2 selection, auto, OCR loss | Reported as extensions |

## Limitations

1. Our night test set is small (92 frames, 46 vehicles); methods often differ by 1–4 frames, and v2's gain is not significant.
2. Synthetic low light models exposure and Poisson–Gaussian noise only (no headlight glare, compression or color noise). Rankings differ between synthetic and real night data.
3. v2 costs about six single methods and is about 8 points below the oracle selection.
4. Results are tied to one recognizer (fast-plate-ocr `cct-s-v2-global-model`).
5. Zero-DCE++ is a tone curve only; fine-tuning used 270 real night frames.

## Reproduce

```
# Method 2 and extension weights (also on the shared Drive under weights/)
python scripts/train_zero_dce.py --variant zeroref --epochs 1 --no-uc3m-night --run-dir runs/zdce_zeroref
python scripts/train_zero_dce.py --variant ocr --lambda-ocr 1 --epochs 4 --no-uc3m-night --run-dir runs/zdce_ocr
# Classical parameters (train): commands in the header of configs/tune_lowlight.yaml, then scripts/pick_lowlight_params.py
# Test: commands in the header of configs/final_lowlight.yaml with configs/lowlight_v2.yaml
#   (run dirs results/v2_test_real, results/v2_uc3m_night_trainval, results/v2_test_synth), then
python scripts/report_lowlight.py results/v2_test_real results/v2_uc3m_night_trainval results/v2_test_synth \
    --ref noise_aware_clahe --out results/final_lowlight_report
# Validation sensitivity: commands in the header of configs/lowlight_sensitivity.yaml; target exposure:
python scripts/train_zero_dce.py --variant zeroref --epochs 1 --no-uc3m-night --exposure 0.5 --run-dir runs/zdce_E0.5
```
