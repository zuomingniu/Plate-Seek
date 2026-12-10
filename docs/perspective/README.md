# Perspective distortion

Owner: Yuxin (Lexie) Xie.

Perspective work is a set of standalone scripts in `scripts/perspective/`. All of them use a frozen OCR (`cct-s-v2-global-model`); nothing here trains the OCR. The shared pipeline also has the perspective degradation and annotated-corner rectification (`src/alpr/degrade.py`, `src/alpr/methods/geometry.py`).

## Methods

| Type | Method | Code |
|---|---|---|
| Conventional | Contour-based quadrilateral detector, then homography (Proposal Sec. 5.3) | `geometry.contour` in `src/alpr/methods/geometry.py` (shared pipeline) |
| Upper bound | Homography from the four annotated corners | `geometry.homography_oracle`; standalone `scripts/perspective/rectify_plates.py`, `rectify_plates_v2.py` |
| Upper bound | Affine from three annotated corners (TL, TR, BL) | `geometry.affine_oracle` |
| Learned | CNN corner regressor, then homography from the predicted corners | `scripts/perspective/train_corner_regressor.py` (network), `train_public_corners.py` (UC3M-LP fine-tuning), `own_gate_experiment.py` (own-data fine-tuning) |
| Decision | Angle gate: rectify only when the yaw proxy from predicted corners exceeds a threshold | `scripts/perspective/yaw_gate.py`, `native_gate.py` |
| Decision | Confidence selection: keep the rectified reading only if its OCR confidence beats the baseline by a validation-chosen margin | `scripts/perspective/select_and_attribute.py` |

The rectifier is not trained end to end with the OCR: the CNN only predicts corners, and the homography itself has no parameters. Every rectifying branch ends in the same homography and warp (`geometry.finish`), so differences between branches come from the corners.

The contour detector resizes the crop to a fixed working width (480 px), converts it to grayscale and smooths it, then extracts contours from four binary maps: Canny edges with thresholds from the median intensity, Canny edges with low thresholds (weak plate borders), Otsu thresholding (the plate is a bright region) and local adaptive thresholding, each morphologically closed or opened. The convex hull of each contour is approximated by a polygon, loosening the tolerance until exactly four vertices remain. Candidates must cover 5–95% of the crop, have a width/height ratio within 0.35–1.6 times the standard plate aspect (yaw shortens the width, pitch the height) and lie on edges along at least `min_support` of their sides; the largest area × support wins. If none qualifies, the failure is recorded and the unrectified crop goes to the recognizer. It never reads the annotated corners. Test results: [contour_results.md](contour_results.md). On the 398 UC3M-LP validation crops it finds a quadrilateral for 91% of the plates (min_support 0.5) with a median normalized corner error of 0.045; the first version (Canny only, no resizing) found 4–24%.

## Shared pipeline runs

| Step | Command |
|---|---|
| 1. Tune `geometry.contour` on val (real views) | `python scripts/run_experiment.py --config configs/tune_geometry.yaml --run-dir results/tune_contour_real` |
| 2. Tune on val (synthetic yaw 30°/60°) | `python scripts/run_experiment.py --config configs/tune_geometry.yaml --run-dir results/tune_contour_synth --limit 150 --set "dataset.manifest=[manifests/uc3m_crops.csv]" "dataset.artifacts=[day]" "degradation=[{name: perspective, params: {yaw: [30, 60], pitch: 0, distance: 10}}]"` |
| 3. Pick and lock | `python scripts/perspective/pick_contour_params.py results/tune_contour_real results/tune_contour_synth --write` |
| 4. Test once, real views | `python scripts/run_experiment.py --config configs/real_geometry.yaml --split test --run-dir results/real_geometry_test` |
| 5. Test once, synthetic yaw 0–60° | `python scripts/run_experiment.py --config configs/geometry.yaml --split test --limit 200 --run-dir results/geometry_synth_test` |

The pick rule (mean exact accuracy over both validation runs, then mean CER, then failure rate) is fixed in `pick_contour_params.py`, which refuses test runs. Each run writes `summary.csv` with exact accuracy, CER, normalized corner error and failure rate per branch, plus per-source and per-artifact tables and paired tests against `none`.

## Results

| Data | Document |
|---|---|
| UC3M-LP, conventional contour corners vs. annotated corners (shared pipeline, real and synthetic yaw) | [contour_results.md](contour_results.md) |
| UC3M-LP, native views (baseline, annotated homography, CNN homography) | [uc3m_results.md](uc3m_results.md) |
| UC3M-LP, synthetic yaw sweep and angle gating | [uc3m_angle_gating.md](uc3m_angle_gating.md), figure [perspective_gating.png](../figures/perspective_gating.png) |
| UC3M-LP, confidence selection and error attribution | [uc3m_confidence_selection.md](uc3m_confidence_selection.md) |
| Own photographs, CNN fine-tuning and angle gating | [own_gating.md](own_gating.md) |
| Own photographs, first three-way comparison | below, and [ocr_real_three_way_summary.csv](ocr_real_three_way_summary.csv) |

## Scripts by stage

| Stage | Scripts |
|---|---|
| Data preparation | `scripts/prepare_uc3m.py` (UC3M-LP crops), `annotate_corners.py`, `validate_corners.py`, `audit_plate_zero_o.py`, `organize_own_data.py` (own photos to the team layout) |
| Conventional rectification | `rectify_plates.py`, `rectify_plates_v2.py`, `sampling_ablation.py` (margin and sampling) |
| Learned corners | `generate_synthetic_rectifier_data.py`, `train_corner_regressor.py`, `visualize_corner_regressor.py`, `train_public_corners.py`, `own_gate_experiment.py` |
| OCR evaluation, own photos | `review_ocr_visual.py`, `test_fixed_ocr.py`, `evaluate_ocr_v2.py`, `generate_real_three_way_rectification.py`, `evaluate_real_three_way_ocr.py`, `visualize_real_three_way.py` |
| OCR evaluation, UC3M-LP | `compare_public.py`, `report_public.py`, `native_gate.py`, `yaw_gate.py`, `report_gate.py`, `select_and_attribute.py` |

Locked UC3M-LP settings are in `configs/perspective/`.

## Own photographs

The self-collected study contains 73 images from 16 vehicle identities; all 73 manual four-corner annotations passed the automated checks. The relative severity groups contain 25 low, 24 medium and 24 high samples. These groups are dataset-relative rather than calibrated viewing angles.

The most recent three-way experiment uses the same fixed `cct-s-v2-global-model` OCR, identical 128×64 lossless inputs, and bilinear sampling. The learned path predicts corners on a loose GT-derived box and maps them back to the original image before warping.

| Method | Exact | Mean per-image CER | Mean OCR confidence |
|---|---:|---:|---:|
| Resize-only baseline | 71/73 | 0.010959 | 0.992954 |
| Annotated-corner homography | 68/73 | 0.030137 | 0.991973 |
| Learned-corner homography | 71/73 | 0.008219 | 0.993551 |

All OCR errors occurred on one unusual personalized-plate identity. Outside that identity, all methods achieved 68/68. On the real held-out vehicle set (18 images) all three methods obtained 18/18 OCR exact matches. The real-image corner error remains substantial (mean normalized error approximately 10% of the annotated bounding-box diagonal). Raw pixel errors across different image sizes are not directly comparable.

These are exploratory results, not evidence of significant improvement or a finished detector-to-OCR model. The full 73-image learned comparison includes training and validation identities; the held-out subgroup is the cleaner generalization check. OCR confidence is a secondary diagnostic, not accuracy. Precise geometric correction can still hurt OCR, potentially due to sampling, cropping and distribution mismatch.

Aggregate metrics for the same-size experiment: [ocr_real_three_way_summary.csv](ocr_real_three_way_summary.csv). The [collection design](collection_design_notes.md) records the original plan.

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

### Local folders and names

The scripts were developed in two local working folders before they were moved into this repository. Their names differ from the repository and the team Drive:

| Local | Repository or team Drive |
|---|---|
| `alpr_collection_kit/tools/*.py` | `scripts/perspective/*.py` (same file names) |
| Image IDs `V001_01` … `V016_xx` | `L001_c` (frontal reference), `L001_p1`, `L001_p2`, … in `labels_L.csv`; `organize_own_data.py` converts and writes a `local_mapping.csv` |
| Split V001–V010 / V011–V012 / V013–V016 | the same vehicles as L001–L010 / L011–L012 / L013–L016 |
| `results/uc3m_*`, `private/own_gate_finetune30/` (experiment outputs) | not in Git; per-image outputs and trained weights stay local or on the team Drive (`weights/README.md`) |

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

- Run the contour detector on the own oblique photos once they are prepared in the team layout (`own_crops.csv`).
- The CNN corner model is evaluated with the standalone scripts only; it is not registered in the shared pipeline.
