# Motion blur

Owner: Hoi-Lam (Kyna) Hui. Settings locked at commit `8100478` (`configs/final_motion.yaml`, `configs/final_motion_real.yaml`); the test split was run once, on 2026-11-29.

- **Synthetic blur**: at 40 px, plate accuracy rises from 25.0% (no processing) to 71.5% with the fine-tuned NAFNet (method 2) and to 58.7% with two-scale Wiener + confidence gate (method 1). At 60 px: 7.5% → 65.1% and 43.2%. All significant.
- **Our blurred photos** (60 photos, 15 vehicles): method 1 raises accuracy from 65.0% to 78.3% (9 gained, 1 lost), Holm-corrected p = 0.086, not significant. Method 2 changes one photo (66.7%).

Only aggregate numbers are reported here; per-image results stay in `results/` (not tracked).

![Motion blur test results](figures/motion_test.png)

## Test results

Synthetic motion blur on UC3M-LP day test plates (424 plates per length). Plate accuracy (%):

| Method | 5 px | 15 px | 25 px | 40 px | 60 px |
|---|---|---|---|---|---|
| No processing | 80.2 | 65.6 | 49.5 | 25.0 | 7.5 |
| Wiener, true PSF (upper bound) | 79.5 | 76.2 | 73.8 | 61.1 | 51.7 |
| **Method 1**: Wiener, two-scale + gate | 78.8 | 75.9 *** | 70.3 *** | 58.7 *** | 43.2 *** |
| NAFNet, pretrained (GoPro) | 67.9 ↓*** | 54.7 ↓*** | 42.0 ↓** | 21.9 | 5.4 |
| **Method 2**: NAFNet, fine-tuned 3–60 px | 80.2 | 77.4 *** | **74.3** *** | **71.5** *** | **65.1** *** |
| `motion_v2` (confidence selection) | 79.7 | **79.7** *** | 73.6 *** | 69.1 *** | 61.3 *** |
| Ablation: Wiener two-scale, no gate | 62.7 ↓ | 74.5 | 71.0 | 59.2 | 43.9 |
| Ablation: Wiener single-scale (mid-term) | 74.5 ↓ | 73.6 | 65.6 | 35.1 | 7.5 |
| Ablation: NAFNet fine-tuned 3–25 px | 78.8 | 77.4 | 70.5 | 27.6 | 9.7 |

Our blurred photos (test: 60 photos, 15 vehicles):

| Method | All (60) [95% CI] | Gained / lost | McNemar p (Holm) | `blur` (17) | `blur+perspective` (43) | CER |
|---|---|---|---|---|---|---|
| No processing | 65.0 [51.7, 76.7] | — | — | 82.4 | 58.1 | 0.164 |
| **Method 1** | **78.3** [69.0, 88.0] | 9 / 1 | 0.086 | 88.2 | 74.4 | 0.102 |
| NAFNet, pretrained | 50.0 [38.0, 60.9] | 4 / 13 | 0.098 | 64.7 | 44.2 | 0.336 |
| **Method 2** | 66.7 [55.1, 77.1] | 1 / 0 | 1 | 82.4 | 60.5 | 0.155 |
| `motion_v2` | **78.3** [69.0, 88.0] | 9 / 1 | 0.086 | 88.2 | 74.4 | 0.102 |
| Ablation: no gate | 55.0 [39.2, 71.2] | 10 / 16 | 0.33 (raw) | 70.6 | 48.8 | 0.226 |
| Ablation: single-scale | 70.0 [59.0, 80.0] | 8 / 5 | 0.58 (raw) | 76.5 | 67.4 | 0.124 |
| Ablation: one global PSF | 65.0 [51.7, 76.7] | 1 / 1 | 1 (raw) | 82.4 | 58.1 | 0.186 |
| Ablation: NAFNet 3–25 px | 65.0 [51.7, 76.7] | 0 / 0 | 1 (raw) | 82.4 | 58.1 | 0.174 |

Main comparisons (declared in the config header before the test run): method 1, pretrained NAFNet, method 2 and `motion_v2`, each against no processing with the exact McNemar test, Holm-corrected within each blur length and within the photo set. \*, \*\*, \*\*\* = p < 0.05, 0.01, 0.001; ↓ = worse than no processing. Bounds and ablations are not tested. CI = bootstrap over plates.

## Findings

1. Both methods are significantly better than no processing at 15–60 px and do not hurt at 5 px. Without the confidence gate, two-scale Wiener drops to 62.7% at 5 px.
2. The fine-tuned NAFNet beats Wiener with the true PSF at 40 and 60 px (71.5 vs 61.1, 65.1 vs 51.7). Selecting the epoch on validation data biased it little: test is 1.7–4.7 points below validation at 5–40 px and 4.7 above at 60 px.
3. On our photos, method 1 gains 9 and loses 1 (uncorrected p = 0.021, Holm p = 0.086): a likely but not significant improvement. Validation showed the same direction (6 / 1).
4. NAFNet's synthetic gains do not transfer to our photos. Hand-held blur is neither straight nor uniform, and real noise and compression differ from the synthetic ones. The GoPro weights are worse than no processing on our photos (50.0 vs 65.0).
5. `motion_v2` is best at 15 px but 2–4 points below method 2 at 40–60 px, where confidence sometimes picks the Wiener output. It equals method 1 on our photos and costs both methods.

## Methods

| Role | Method (config name) | Description | Parameters (chosen on train) |
|---|---|---|---|
| Baseline | No processing (`none`) | — | — |
| Upper bound | Wiener, true PSF (`wiener_oracle`) | Per channel in linear light, `oracle: [psf]`; synthetic only | K = 0.01 |
| **Method 1** | Wiener, two-scale + gate (`wiener_sel`) | Blur length and angle from the negative peak of the luminance cepstrum (Welch-averaged); short blur at full resolution, long blur (up to 70 px) at 0.5×, deeper peak wins. The deblurred image is kept only if OCR reads it with higher confidence than the input | K = 0.01, `scales: [1, 2]`, `max_length: 70` |
| Ablation | Wiener, two-scale, no gate (`wiener_2s`) | Same, always deblurred | Same |
| Ablation | Wiener, single-scale (`wiener_blind`) | Single-scale cepstrum (up to 40 px); skip if the peak is shallow | Synthetic K 0.01, `min_depth` 4; real K 0.03, `min_depth` 5 |
| Ablation | Wiener, one global PSF (`wiener_global`, own photos) | One PSF for every photo, grid search | Length 5, angle 90°, K 0.1 |
| Common learned | NAFNet, pretrained (`nafnet_gopro`) | Official GoPro width-32 weights | — |
| **Method 2** | NAFNet, fine-tuned 3–60 px (`nafnet_ft60`) | From the GoPro weights; input conv and first two encoder stages frozen. Synthetic blurred/sharp pairs from UC3M-LP day train plates and the clean references of our train vehicles (25% of each batch). PSF length U(3, 25) px for half of the samples and U(25, 60) px for the rest, angle U(0°, 180°), Poisson–Gaussian noise. PSNR loss, 60 epochs, validation every 2 | Epoch 18, chosen on synthetic val |
| Ablation | NAFNet, fine-tuned 3–25 px (`nafnet_ft`) | Same with length U(3, 25), 30 epochs | Epoch 10 |
| Selector | `motion_v2_ft60` | Keeps the most confident of {none, `wiener_2s`, `nafnet_ft60`} (ties go to none) | — |

Two rules were committed before the validation run (`configs/motion_long_compare.yaml`): `nafnet_ft60` replaces `nafnet_ft` only if it is no more than 1 point worse on average at 5/15/25 px and better at both 40 and 60 px (result: 79.8 vs 77.8 on average, 76.2 vs 24.9 at 40 px, 60.4 vs 7.0 at 60 px); `wiener_sel` is the main Wiener method. Freezing four encoder stages instead of two gave 67.8% vs 77.8% on synthetic validation and was dropped.

Weights `weights/nafnet_ft.pth` and `weights/nafnet_ft60.pth`; see `weights/README.md`.

## Data use

- **Train**: NAFNet fine-tuning; Wiener K, gates and the global PSF with `scripts/tune_wiener.py` (synthetic: 300 UC3M-LP day train plates, 5–60 px; real: 146 blurred train photos). The confidence gate beat the depth gate on train: synthetic 64.1% vs 60.5% (none 44.3%), real 72.6% vs 65.1% (none 62.3%).
- **Validation**: NAFNet epoch and the two rules above. Epoch selection and validation results use the same synthetic set, so validation numbers for NAFNet are slightly optimistic.
- **Test**: run once after locking.
- Our photos are split by vehicle, per photographer, with a fixed seed. Validation: 35 photos of 14 vehicles.

## Validation results (round 2)

Synthetic blur on UC3M-LP day validation plates (341 per length), plate accuracy (%):

| Method | 5 px | 15 px | 25 px | 40 px | 60 px |
|---|---|---|---|---|---|
| No processing | 83.3 | 66.0 | 49.0 | 25.2 | 6.2 |
| Wiener, true PSF (bound) | 81.5 | 77.1 | 71.0 | 62.2 | 51.9 |
| Method 1 | 81.2 | 77.4 | 71.6 | 58.9 | 44.3 |
| NAFNet, pretrained | 68.3 | 56.3 | 43.4 | 21.4 | 3.2 |
| Method 2 | **83.9** | 79.5 | 76.0 | **76.2** | **60.4** |
| `motion_v2` | 81.5 | **79.8** | **76.8** | 71.8 | 56.9 |

Our blurred validation photos (35): no processing 45.7%, method 1 60.0% (6 gained, 1 lost; Holm p = 0.875), method 2 45.7%, `motion_v2` 60.0%.

![Motion blur validation results](figures/motion_val.png)

## Runtime

Median per crop on an RTX 3090: two-scale Wiener + gate 38–41 ms (UC3M-LP crops) and 81 ms (our photos); fine-tuned NAFNet 25 ms and 68 ms; `motion_v2` 63–66 ms and 148 ms.

## Reproduce

```
# Method 2 weights (best.pth -> weights/nafnet_ft60.pth)
python scripts/train_nafnet.py --run-dir runs/nafnet_ft60 --blur-length 3 60 --blur-short 25 0.5 \
    --val-config configs/motion_long.yaml --epochs 60 --val-every 2
# Wiener parameters (train split)
python scripts/tune_wiener.py --config configs/motion_long.yaml --limit 300 --scales 1 2 --max-length 70
python scripts/tune_wiener.py --config configs/real_motion.yaml --scales 1 2 --max-length 70
# Validation
python scripts/run_experiment.py --config configs/motion_long_compare.yaml --run-dir results/val_motion_synth
python scripts/run_experiment.py --config configs/real_motion_long_compare.yaml --run-dir results/val_motion_real
# Test (run once)
python scripts/run_experiment.py --config configs/final_motion.yaml --split test --run-dir results/final_motion_synth_test
python scripts/run_experiment.py --config configs/final_motion_real.yaml --split test --run-dir results/final_motion_real_test
python scripts/report_motion.py results/final_motion_synth_test results/final_motion_real_test \
    --main wiener_sel nafnet_gopro nafnet_ft60 motion_v2_ft60 --bound wiener_oracle --out results/final_motion_report
python scripts/make_motion_figure.py results/final_motion_synth_test results/final_motion_real_test docs/figures/motion_test.png
```
