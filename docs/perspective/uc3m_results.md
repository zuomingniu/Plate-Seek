# UC3M-LP native-view perspective comparison

Frozen OCR: cct-s-v2-global-model. 30-epoch public-data fine-tuning of the existing self-collected spatial corner CNN.
The preparer retains type A standard single-row plates: 2,498 crops (train 1,620; validation 398; test 480).
Checkpoint chosen by validation corner error; margins chosen by validation visible exact match, then mean CER.
Test uses only locked choices. All paths use annotated loose plate crops; this is not end-to-end plate detection.
Scores ignore masked characters using the existing project scorer; exact means all visible characters match, not a complete registration.

| Scope | Method | Margin | Correct / N | Visible exact | Mean CER | Confidence | Corrected / harmed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | annotated_homography | 0.25 | 370/480 | 77.08% | 0.0508 | 0.94630 | 35/43 |
| all | baseline | 0.25 | 378/480 | 78.75% | 0.0487 | 0.94790 | 0/0 |
| all | learned_homography | 0.08 | 368/480 | 76.67% | 0.0512 | 0.95004 | 47/57 |
| day | annotated_homography | 0.25 | 332/424 | 78.30% | 0.0481 | 0.94833 | 31/36 |
| day | baseline | 0.25 | 337/424 | 79.48% | 0.0467 | 0.95005 | 0/0 |
| day | learned_homography | 0.08 | 326/424 | 76.89% | 0.0514 | 0.95009 | 41/52 |
| night | annotated_homography | 0.25 | 38/56 | 67.86% | 0.0708 | 0.93094 | 4/7 |
| night | baseline | 0.25 | 41/56 | 73.21% | 0.0637 | 0.93161 | 0/0 |
| night | learned_homography | 0.08 | 42/56 | 75.00% | 0.0494 | 0.94967 | 6/5 |

## Training and validation

Training: 1,620 public crops, initialized from spatial_corner_regressor_pilot30.pt; AdamW, learning rate .0003, batch size 32, seed 253, 30 CPU epochs.
Best checkpoint: epoch 25, validation mean corner error 2.016666 px on a 160x96 coordinate canvas.
On 398 validation crops, original CNN with .08 margin: 312/398 (78.39%). Public-finetuned CNN with the same .08 margin: 326/398 (81.91%).
Validation normalized corner error (mean distance / plate-box diagonal) changed from .117732 to .013725.
Fine-tuned CNN without margin: 294/398 (73.87%); with .08 margin: 326/398 (81.91%). This supports investigating framing independently of corner precision.
Validation confidence for the .08 candidate changed from .947858 to .953547. These are validation diagnostics, not an additional held-out comparison.

## Paired uncertainty

95% percentile bootstrap intervals for accuracy difference versus baseline; resampling original scene IDs, 5,000 replicates, seed 253.
- annotated_homography: -1.67 percentage points; 95% CI [-5.21, +1.74], 386 scene clusters.
- learned_homography: -2.08 percentage points; 95% CI [-5.97, +1.80], 386 scene clusters.

## Scope limits

- Native-view evaluation only: no calibrated 0–60 degree sweep or contour baseline is included here.
- Baseline margin is fixed at .25; corrected methods use val-selected margins. Their scores combine geometry and framing changes.
- The manifest uses the existing preparer plate-level train/val split. Different plates from the same training scene may cross that development split; official test remains separate.
- Annotated corners are oracle localization information, not a guaranteed OCR upper bound.
- Confidence is the mean OCR output-slot score, not a calibrated probability of a correct plate.
- Five duplicate-vertex ordering cases were repaired from valid source polygons before training; no samples were removed.

Model SHA256: `714140d324bb7e8d68a5793d7a55177aefea6ffda5769add41281454736cfe14`
Manifest SHA256: `2d2e3f0d1123d586c69873f6ca239c2627959c004009d8e2f4b64ef3d2e3df52`
