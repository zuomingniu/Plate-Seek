# Self-collected data: CNN fine-tuning and angle gating

This is a separate own-data experiment. The frozen UC3M configuration is not replaced. No photos or plate strings are included in this report.

## Protocol

- Real annotated images: 44 train / 11 validation / 18 test, from 10 / 2 / 4 disjoint vehicles. Original vehicle assignment is retained.
- Start from the UC3M-fine-tuned CNN; fine-tune for 30 epochs with AdamW, learning rate 0.0001, batch size 16, seed 253. Frozen cct-s-v2-global-model OCR.
- Input: the newly organized, EXIF-upright, lossless native-resolution crops with a one-plate-size contextual margin. This differs from older standalone image framing; old all-73 results are not directly comparable.
- Best epoch: 28; validation corner error on the 160x96 input: 25.1746 -> 1.7049 pixels.
- Reference aspect ratio: 2.285457, estimated using only training vehicles' frontal-reference corner annotations. Do not reuse UC3M's 4.5 ratio on this dataset.
- Angle is an aspect-based yaw proxy, not calibrated physical pose. Gates use predicted corners only. ROI localization still uses annotations.
- Keep CNN correction margin 0.08, annotated correction margin 0.25, baseline margin 0.25; OCR canvas 128x64. Invalid corrections fall back to baseline.
- Fixed 30-degree gate was specified before this evaluation. Separately, validation chooses among 0,15,30,45,60,75,90 by maximum exact accuracy, minimum mean CER, then highest threshold.
- Validation-selected threshold: 90 degrees; strictly greater than 90 never triggers. No tuning after test.
- Before = UC3M checkpoint applied directly to this own-data framing; after = same architecture after this own-data fine-tuning. Before is not the historical self-data-only pilot model.

## val results

| Policy | Correct | Exact accuracy | Mean CER | Mean confidence | Triggered | Fixed / harmed vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10/11 | 90.91% | 0.01818 | 0.98017 | 0 | 0 / 0 |
| annotated_always | 11/11 | 100.00% | 0.00000 | 0.98761 | 11 | 1 / 0 |
| before_always | 9/11 | 81.82% | 0.05455 | 0.93375 | 11 | 0 / 1 |
| before_gt30 | 10/11 | 90.91% | 0.01818 | 0.98027 | 1 | 0 / 0 |
| after_always | 7/11 | 63.64% | 0.18182 | 0.95723 | 11 | 0 / 3 |
| after_gt0 | 8/11 | 72.73% | 0.14545 | 0.96734 | 7 | 0 / 2 |
| after_gt15 | 8/11 | 72.73% | 0.14545 | 0.96734 | 7 | 0 / 2 |
| after_gt30 | 8/11 | 72.73% | 0.09091 | 0.96489 | 6 | 0 / 2 |
| after_gt45 | 10/11 | 90.91% | 0.01818 | 0.98102 | 2 | 0 / 0 |
| after_gt60 | 10/11 | 90.91% | 0.01818 | 0.98017 | 0 | 0 / 0 |
| after_gt75 | 10/11 | 90.91% | 0.01818 | 0.98017 | 0 | 0 / 0 |
| after_gt90 | 10/11 | 90.91% | 0.01818 | 0.98017 | 0 | 0 / 0 |

## test results

| Policy | Correct | Exact accuracy | Mean CER | Mean confidence | Triggered | Fixed / harmed vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 17/18 | 94.44% | 0.00926 | 0.99158 | 0 | 0 / 0 |
| annotated_always | 18/18 | 100.00% | 0.00000 | 0.99969 | 18 | 1 / 0 |
| before_always | 10/18 | 55.56% | 0.10847 | 0.93593 | 18 | 0 / 7 |
| before_gt30 | 14/18 | 77.78% | 0.06217 | 0.96158 | 5 | 0 / 3 |
| after_always | 18/18 | 100.00% | 0.00000 | 0.99963 | 18 | 1 / 0 |
| after_gt30 | 18/18 | 100.00% | 0.00000 | 0.99948 | 8 | 1 / 0 |
| after_gt90 | 17/18 | 94.44% | 0.00926 | 0.99158 | 0 | 0 / 0 |

## Interpretation and limitations

- Fine-tuning improves transfer from the public-data model under the new own-data input framing.
- Fixed 30 degrees achieves 18/18 on the test subset versus 17/18 baseline, triggering on 8 images. However, it decreases validation accuracy from 10/11 to 8/11; the validation-selected gate disables correction and returns 17/18 on test.
- This is conflicting small-sample evidence, not proof of a general gain or a reason to select 30 using the test result. Only 2 validation and 4 test vehicles are present.
- These test vehicles have appeared in earlier experiments; this is exploratory reuse, not a new untouched test set. All 73 images must not be combined and presented as held-out accuracy.
- Annotated homography uses true corners and is a reference rather than an automatic method. Homography itself is not trained. Corner-error optimization does not directly optimize OCR, and different margins mix framing and geometric effects.
- Confidence is the mean OCR output-slot score, not a calibrated probability. Accuracy/CER use the existing project scorer; these own-data labels have complete text.
- The trained weights and per-image records remain local under private/own_gate_finetune30. No upload was performed.

## Reproduction

Run from repository root; use a PyTorch environment for train/generate and the frozen OCR environment for score. Each output directory must be fresh.

```powershell
python scripts/perspective/own_gate_experiment.py train --labels "private/drive_ready_L/Yuxin Xie/labels_L.csv" --init results/uc3m_corners_finetune30/best.pt --output private/own_gate_finetune30
python scripts/perspective/own_gate_experiment.py generate --output private/own_gate_finetune30 --split val
python scripts/perspective/own_gate_experiment.py score --output private/own_gate_finetune30 --split val
python scripts/perspective/own_gate_experiment.py generate --output private/own_gate_finetune30 --split test
python scripts/perspective/own_gate_experiment.py score --output private/own_gate_finetune30 --split test
python scripts/perspective/own_gate_experiment.py report --output private/own_gate_finetune30
```

Model SHA256: `575b831140ea504abe9e9bfa5a002e5b09e81cdd0f7dee2fb331bfbc2596f912`
Manifest SHA256: `94843fa50a1da1586410c3cc3abe10f126d9dd63eaaceb24187da92a3c51b0cf`
