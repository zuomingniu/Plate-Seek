# Perspective Distortion — ECE 253 ALPR Project

**Contributor:** Yuxin (Lexie) Xie
**Working branch:** `feat/lexie-perspective`

This document describes my contribution to the Plate-Seek group project: collecting real license plate images with different viewing angles and evaluating geometric rectification before a fixed license plate recognizer.

## Scope

The main question is whether perspective correction improves recognition of obliquely viewed license plates, and under which conditions it provides little benefit or introduces additional errors.

The planned comparison uses the same images and the same frozen OCR model for three methods:

1. **Baseline:** no geometric rectification.
2. **Affine rectification:** a restricted geometric model that handles rotation, scale, translation, and shear.
3. **Projective rectification (homography):** a model that also handles perspective convergence.

The initial experiment will use manually annotated plate corners to isolate the effect of geometric correction. It will be reported as an annotated-corner experiment, not as a fully automatic plate detection and rectification system.

## Current Status

- Initial photographs have been collected and organized by vehicle.
- Collection templates and a metadata structure have been prepared.
- Four-corner annotations and compatibility with the shared repository are still in progress.
- The affine and homography implementations, OCR comparisons, and preliminary results are not yet complete.

This README is documentation only. The dataset is intended to be uploaded separately to GitHub. Its availability and upload location should be confirmed from the actual dataset files; this document does not imply that an upload has already been completed.

## Dataset Collection

All photographs are captured at **1× camera zoom**. Each vehicle may contribute a different number of images; twelve images per vehicle are not required. Repeated photographs from the same viewing direction are allowed and receive separate image IDs.

The intended coverage includes frontal reference views, left and right oblique views, elevated views, and combined horizontal and vertical viewing angles. A frontal reference is useful for checking the plate text and the recognizer's performance under favorable conditions.

The first controlled experiment will prioritize images without substantial motion blur or low-light degradation. Images with additional artifacts will be retained and identified separately for failure analysis or later combined-artifact experiments.

Estimated angles are approximate capture metadata, not calibrated camera poses. Unknown angles should remain blank rather than being recorded as zero.

## Dataset Layout

The following is the proposed layout for the separately uploaded dataset. `perspective_dataset` is a suggested folder name, not a claim that this directory already exists in the repository.

```text
perspective_dataset/
├── README.md                   # Dataset-specific access and content notes
├── originals/
│   ├── V001/
│   │   ├── V001_01.jpg
│   │   └── V001_02.jpg
│   └── V002/
├── metadata/
│   ├── vehicles.csv
│   ├── plates.csv
│   ├── images.csv
│   ├── plate_text.csv          # Recognition ground truth, if included
│   ├── corners.csv            # Added as annotation progresses
│   └── splits.csv             # Assigned before tuning and final evaluation
└── derived/                   # Generated later; not additional captured samples
    ├── crops_native/
    ├── affine/
    └── homography/
```

Only files actually present should be treated as available. Missing annotations must not be interpreted as completed or inferred from the intended directory structure.

Existing filenames such as `V001_01.jpg` will be preserved. The longer session-aware format `V001_S01_001.jpg` is also supported by the metadata design when multiple collection sessions need to be distinguished. A filename's sequence number does **not** encode its viewing angle.

## IDs and Metadata

The dataset distinguishes three entities:

| Entity | Example | Meaning |
|---|---|---|
| Vehicle | `V001` | One vehicle; reused across all collection sessions |
| Physical plate | `V001_F` or `V001_R` | Front or rear plate belonging to that vehicle |
| Image | `V001_01` | One photograph; viewing conditions are recorded separately |

`F` and `R` describe where the plate is mounted on the vehicle. They do not describe the camera's viewing direction. For example, a rear plate can be photographed from a frontal viewpoint.

### Collection records

- **Vehicle metadata:** vehicle ID and optional vehicle-level notes.
- **Plate metadata:** physical plate ID, vehicle ID, mounting position, issuing region, and optional frame or persistent damage information.
- **Image metadata:** image ID, physical plate ID, file path, viewing direction, approximate angles where known, capture device, zoom, lighting, and observed blur, glare, or occlusion.
- **Ground-truth text:** the plate characters associated with each physical plate ID, stored as text to preserve leading zeros.

Plate region means the issuing jurisdiction, such as `US-CA`; it is not an image region or the capture location. Frame information describes the physical frame surrounding the plate, not a video frame.

### Annotation records

Each image will have its own four-corner annotation in this order:

```text
top-left → top-right → bottom-right → bottom-left
```

Corners refer to the outer boundary of the plate itself, rather than the text boundary or surrounding frame. Coordinates use a consistently oriented, full-resolution annotation image: the top-left pixel center is `(0, 0)`, x increases to the right, and y increases downward. The annotation image path and dimensions must be recorded. When an image is cropped, corner coordinates must be translated into the crop's coordinate system.

Collection metadata and ground-truth annotations are inputs to the experiment. OCR predictions and recognition scores are generated afterward and are stored separately.

## Image Preparation

Original captured files will be preserved separately from generated processing versions. Images will not be resized merely to make all source files the same dimensions.

The planned preparation steps are:

1. Apply image orientation consistently before annotating.
2. Annotate the four plate corners.
3. Generate a native-resolution rectangular plate crop with a documented margin.
4. Produce the baseline, affine, and homography versions from the same source image.
5. Apply the fixed OCR model's required input preparation consistently.

Cropping removes surrounding scene content; it does not itself rectify perspective. The OCR input size and normalization will follow the shared recognizer implementation. Padding, interpolation, and output geometry will be documented so that recognition differences are not unintentionally caused by inconsistent crop preparation.

## Integration with Plate-Seek

| Component | Repository location | Planned use |
|---|---|---|
| Geometric methods | `src/alpr/methods/geometry.py` | Implement affine and homography rectification |
| Real-image experiment | `configs/real_geometry.yaml` | Configure the initial real-image comparison |
| Synthetic experiment | `configs/geometry.yaml` | Add controlled synthetic experiments later |
| Shared OCR | `src/alpr/ocr.py` | Reuse the fixed recognizer |
| Shared runner | `src/alpr/pipeline.py` | Reuse evaluation after checking crop-coordinate handling |
| Annotation interface | `scripts/annotate.py` | Reuse corner selection with an adapted input loader |
| Documentation | `docs/perspective/` | Store workflow notes and experimental findings |

The current annotation tool expects the repository's `A/K/L` filename convention. The collected `V001_01` filenames therefore require an input adapter; they should not be assumed to work with the unmodified annotation script.

The adapter will also convert collection records into the shared experiment manifest. It must preserve physical plate IDs while supplying a consistent vehicle-level grouping for splits and statistical analysis. The collection template's `dev` designation maps to the repository's `train`/adaptation designation where appropriate; this does not imply that the geometric methods require model training.

## Preliminary Evaluation

The minimum midterm experiment will provide:

- Side-by-side baseline, affine, and homography images with OCR predictions.
- Exact plate recognition accuracy and character error rate (CER).
- Image counts, independent vehicle counts, and available viewing-angle coverage.
- Representative successes, unchanged cases, and failures.

Since vehicles contribute unequal numbers of photographs, an additional vehicle-balanced accuracy will be useful alongside image-level accuracy. CER aggregation will be stated explicitly: the current shared summary averages per-image CER, which is different from total edit distance divided by total ground-truth character count when plate lengths vary.

All photographs of the same vehicle, including front and rear plates, repeated sessions, and generated variants, must remain in the same data split. Initial development results will not be presented as an independent final test. If new vehicles are added, the split assignment should be reviewed and saved rather than silently regenerated for an already defined test set.

Real frontal reference photographs are not automatically pixel-aligned ground truth for other views. PSNR and SSIM will therefore not be used as primary metrics for these real-image comparisons.

## Limitations and Next Steps

Geometric rectification cannot recover character detail that was lost through severe foreshortening, insufficient resolution, blur, or saturation. Inaccurate corner annotations and interpolation can also reduce recognition performance.

The immediate next steps are to complete corner annotations, adapt the existing data loader, implement both geometric methods, and run the three-way comparison with the same OCR model. Automatic corner estimation and combined-artifact experiments are later extensions.

## Dataset Sharing

The contributor intends to share the dataset through GitHub separately from this documentation. Repository visibility and collaborator access determine who can retrieve those files. Anonymous vehicle IDs do not anonymize the visible plate characters or embedded image metadata.

The existing team README currently directs real images and labels to the shared Drive rather than GitHub. A GitHub dataset upload would change that documented arrangement; the team documentation and agreed sharing scope should be reconciled before uploading. No photos, labels, or completed collection records are embedded in this README.
