# Perspective distortion — preliminary experiment

Contributor: Yuxin (Lexie) Xie · Branch: `feat/lexie-perspective`

This is a standalone experimental snapshot of the perspective-distortion contribution to ECE 253 Plate-Seek. It documents the local annotation, classical rectification, learned corner-regression and frozen-OCR evaluation workflow. It does not replace the team's shared pipeline; integration and the proposal's affine comparison remain future work.

## Current results

The self-collected study contains 73 images from 16 vehicle identities; all 73 manual four-corner annotations passed the automated checks. The relative severity groups contain 25 low, 24 medium and 24 high samples. These groups are dataset-relative rather than calibrated viewing angles.

The most recent three-way experiment uses the same fixed `cct-s-v2-global-model` OCR, identical 128×64 lossless inputs, and bilinear sampling. The learned path predicts corners on a loose GT-derived box and maps them back to the original image before warping.

| Method | Exact | Mean per-image CER | Mean OCR confidence |
|---|---:|---:|---:|
| Resize-only baseline | 71/73 | 0.010959 | 0.992954 |
| Annotated-corner homography | 68/73 | 0.030137 | 0.991973 |
| Learned-corner homography | 71/73 | 0.008219 | 0.993551 |

All OCR errors occurred on one unusual personalized-plate identity. Outside that identity, all methods achieved 68/68. The learned model's synthetic held-out corner MAE was 6.09 px on a 160×96 canvas; its real held-out vehicle set (18 images) obtained 18/18 OCR exact matches across all three methods. The real-image corner error remains substantial (mean normalized error approximately 10% of the annotated bounding-box diagonal). Raw pixel errors across different image sizes are not directly comparable.

These are exploratory results, not evidence of significant improvement or a finished detector-to-OCR model. The full 73-image learned comparison includes training and validation identities; the held-out subgroup is the cleaner generalization check. OCR confidence is a secondary diagnostic, not accuracy. Precise geometric correction can still hurt OCR, potentially due to sampling, cropping and distribution mismatch.

See the [work log](perspective_work_log_2026-11-18.md) for experiment history, failure analysis and limitations, and [aggregate metrics](ocr_real_three_way_summary.csv) for the same-size experiment. The [earlier collection design](collection_design_notes.md) is historical planning documentation, not current completion status.

## Local data and privacy

Keep the consent-based dataset outside the Git checkout. The team's shared Drive workflow is the intended location for authorized data sharing. No raw photographs, readable plate crops, filled spreadsheets, real plate strings, per-image OCR predictions, or trained checkpoints are included in this commit.

The scripts reproduce the original local `alpr_collection_kit` layout:

```text
alpr_collection_kit/
  data/originals/V001/V001_01.jpg
  data/canonical/                      # EXIF-normalized, created by annotator
  annotations/corners.csv              # full-resolution TL, TR, BR, BL
  collection_template_v2.xlsx          # filled metadata, kept local
  private/plate_text.csv                # vehicle_id,plate_text (local only)
  private/ml_rectifier/                 # synthetic data, weights, visuals
  private/results/                      # sensitive OCR details
  results/perspective_preliminary/      # V1 crops and manifest
  results/perspective_v2/               # V2 crops and manifest
```

All views of a vehicle stay together. The pilot split is V001–V010 (train), V011–V012 (validation) and V013–V016 (test). The blank templates are collection aids; the current OCR scripts expect `vehicle_id,plate_text` (and also support the historical typo `vihicle_id`).

## Reproduction

Run from the repository root. Supply `--dataset-root` explicitly; the dataset is not part of Git. Python 3.10+ is required. Existing team requirements cover NumPy, OpenCV, Pillow and fast-plate-ocr; trained-model scripts additionally require PyTorch. The prototype was tested in separate CPU OCR and PyTorch environments. Use the GUI-enabled `opencv-python` variant for interactive tools.

```powershell
$dataRoot = 'C:\path\to\alpr_collection_kit'

# Annotation and validation (run in the OCR/annotation environment)
python scripts/perspective/annotate_corners.py --dataset-root $dataRoot --check
python scripts/perspective/annotate_corners.py --dataset-root $dataRoot --annotator Lexie
python scripts/perspective/validate_corners.py --dataset-root $dataRoot

# Original and revised classical experiments
python scripts/perspective/rectify_plates.py --dataset-root $dataRoot --margin 0.08
python scripts/perspective/review_ocr_visual.py --dataset-root $dataRoot --selection all --limit 24
python scripts/perspective/rectify_plates_v2.py --dataset-root $dataRoot --margin 0.08 --output-width 128 --output-height 64 --interpolation linear
python scripts/perspective/evaluate_ocr_v2.py --dataset-root $dataRoot --tag all73

# Synthetic learning pilot (train in a PyTorch CPU environment)
python scripts/perspective/generate_synthetic_rectifier_data.py --dataset-root $dataRoot --train-per-source 4 --val-per-source 2 --test-per-source 2 --seed 253
python scripts/perspective/train_corner_regressor.py --dataset-root $dataRoot --epochs 30 --batch-size 32 --model-name spatial_corner_regressor_pilot30.pt
python scripts/perspective/visualize_corner_regressor.py --dataset-root $dataRoot --model private/ml_rectifier/models/spatial_corner_regressor_pilot30.pt --count 6
python scripts/perspective/generate_real_three_way_rectification.py --dataset-root $dataRoot --model private/ml_rectifier/models/spatial_corner_regressor_pilot30.pt --loose-padding 0.20

# Same-size OCR evaluation (return to annotation/OCR environment)
python scripts/perspective/evaluate_real_three_way_ocr.py --dataset-root $dataRoot
```

The two generators refuse to replace existing output directories unless explicitly passed `--replace`. Keep existing results when comparing configurations. The ground-truth audit reads the filled workbook and local plate-text CSV; it writes a separate report, not an edited label file.

## Next steps

- Complete the affine comparison specified in the proposal.
- Fine-tune on real annotations with the vehicle split locked, then rerun held-out evaluations.
- Study interpolation, target dimensions and margins independently; report uncertainty by vehicle identity.
- Integrate the verified methods into the shared Plate-Seek pipeline once the team aligns data formats.
