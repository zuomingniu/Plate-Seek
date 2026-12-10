# Plate & Seek

License plate recognition under motion blur, oblique views and low light. Course project for ECE 253 Digital Image Processing, UC San Diego, Fall 2026.

We place one preprocessing module per artifact in front of a fixed recognizer and measure how much accuracy each module recovers, alone and in a chain:

```
plate crop (clean + synthetic degradation, or a real degraded photo) -> preprocessing -> frozen OCR -> plate accuracy, CER, paired tests
```

| Artifact | Conventional method | Learned method | Results |
|---|---|---|---|
| Motion blur | Wiener deconvolution, two-scale cepstral PSF estimate + confidence gate | NAFNet fine-tuned on 3–60 px plate blur | [docs/motion_results.md](docs/motion_results.md) |
| Perspective | Contour-based quadrilateral detector + homography (annotated corners as oracle reference) | CNN corner regressor + homography | [docs/perspective/](docs/perspective/README.md) |
| Low light | Noise-aware CLAHE (variance-stabilized denoising, then CLAHE) | Zero-DCE++ fine-tuned with zero-reference losses | [docs/lowlight_results.md](docs/lowlight_results.md) |
| Low light + blur | Chains of the methods above | | [docs/mix_results.md](docs/mix_results.md) |
| All three | Deblur → rectify → enhance | | [docs/combined_results.md](docs/combined_results.md) |

## Main results

Test split, run once after all settings were locked. Plate accuracy (%), all visible characters correct.

| Condition | Data | No processing | Best method |
|---|---|---|---|
| Motion blur, 40 px | UC3M-LP, 424 plates | 25.0 | 71.5 (fine-tuned NAFNet) |
| Motion blur, real | Our photos, 60 | 65.0 | 78.3 (Wiener + gate; not significant) |
| Yaw 0–75°, mean | UC3M-LP, 424 × 7 | 73.2 | 77.0 (CNN corners) |
| Low light, real night | UC3M-LP, 343 plates | 73.5 | 81.9 (confidence selection) |
| Low light, exposure 0.03 | UC3M-LP, 100 plates | 49 | 77 (confidence selection) |
| Low light + 40 px blur, exposure 0.03 | UC3M-LP, 424 plates | 11.1 | 40.1 (NAFNet → noise-aware CLAHE) |
| All three, mean of 4 conditions | UC3M-LP, 100 plates | 39.8 | 59.5 (deblur → rectify → enhance, annotated corners) |

Conventional rectification with contour corners lowers accuracy on native UC3M-LP views (78.5 → 75.2); see [docs/perspective/contour_results.md](docs/perspective/contour_results.md).

## Setup

Python 3.10 or later.

```
git clone https://github.com/zuomingniu/Plate-Seek.git
cd Plate-Seek
conda create -n alpr python=3.11 -y
conda activate alpr
pip install -r requirements.txt
pip install -e .
pytest -q                          # no data needed
python scripts/demo.py             # synthetic plate -> darken -> enhance -> OCR, writes results/demo/
```

Learned methods need PyTorch (CPU is enough except for NAFNet training):

```
pip install -r requirements-ml.txt
python scripts/setup.py zerodce    # official Zero-DCE++ code and weights into third_party/
```

Other weights: [weights/README.md](weights/README.md).

## Data

Datasets are not tracked; everything goes under `data/` (or `ALPR_DATA_ROOT`).

| Dataset | Role | How to get it |
|---|---|---|
| [UC3M-LP](https://doi.org/10.21950/OS5W4Z) | Main dataset: Spanish plates with four corners; 2,498 standard single-row plates (train 1,620 / val 398 / test 480), 343 at night. Two characters per plate are masked and skipped in scoring | Download the zip in a browser (4.5 GB), put it in `data/`, run `python scripts/setup.py uc3m` |
| [OpenALPR benchmark](https://github.com/openalpr/benchmarks) | Optional extension, not used in the reported results (444 plates) | `python scripts/setup.py openalpr` |
| Our photos | Real blurred, oblique and night plates | Not released (real plate numbers); see [docs/data_collection.md](docs/data_collection.md) |

`python scripts/setup.py check` shows what is ready. Experiments read only the manifests in `data/manifests/` (`image_id, path, plate_text, plate_id, split, source, artifact, severity, corners`; corners clockwise from top-left).

## Running experiments

```
python scripts/run_experiment.py --config configs/lowlight.yaml --limit 30      # quick check on 30 plates
python scripts/run_experiment.py --config configs/lowlight.yaml                 # validation split
python scripts/run_experiment.py --config configs/lowlight.yaml --set methods.clahe.0.params.clip_limit=3
python scripts/run_experiment.py --config configs/final_lowlight.yaml --split test
```

Each run writes `results/<experiment>_<time>_<commit>/` with per-image results, accuracy with plate-bootstrap confidence intervals, CER, runtime, breakdowns by source and artifact, and paired tests against no processing (McNemar on accuracy, Wilcoxon on CER). Long runs can be split with `--run-dir <dir> --time-limit 600` and resumed with the same command. `scripts/summarize.py` merges runs.

The exact commands behind every reported number are in the header of each `configs/final_*.yaml` (perspective: `configs/real_geometry.yaml`, `configs/geometry.yaml` and [docs/perspective/README.md](docs/perspective/README.md)) and at the end of each results document.

| Configs | Purpose |
|---|---|
| `final_motion.yaml`, `final_motion_real.yaml` | Locked motion-blur comparison (synthetic, own photos) |
| `final_lowlight.yaml`, `lowlight_v2.yaml` | Locked low-light comparison and confidence selection |
| `final_mix.yaml`, `final_mix_real.yaml` | Locked low light + blur chains |
| `final_three.yaml` | Locked three-artifact chain |
| `real_geometry.yaml`, `geometry.yaml` | Locked perspective comparison in the shared pipeline (native views, synthetic yaw) |
| `perspective/` | UC3M-LP perspective settings (used by `scripts/perspective/`) |
| `*_compare.yaml`, `motion_long.yaml`, `mix*.yaml`, `three.yaml`, `lowlight_sensitivity.yaml` | Validation runs |
| `tune_lowlight.yaml`, `tune_geometry.yaml` | Parameter search (low light on train, contour corners on validation) |
| `sanity.yaml`, `lowlight.yaml`, `motion.yaml`, `real_lowlight.yaml`, `real_motion*.yaml` | Base experiments |

Configs inherit from `common.yaml` through `extends:`.

## Evaluation protocol

- The recognizer is frozen: fast-plate-ocr `cct-s-v2-global-model` on CPU, the same for every method.
- Parameters are tuned on train, model epochs and orders on validation; each configuration is committed before its single test run.
- Methods never see the plate text. Ground-truth PSFs or corners are passed only through `oracle:` and reported separately from the automatic methods.
- Main comparisons use the exact McNemar test against no processing with Holm correction over the comparisons declared in the config header.

## Adding a method

A method is a registered function from an RGB uint8 crop to an RGB uint8 crop:

```python
from alpr.registry import register

@register("lowlight.my_method")
def my_method(image, aux, strength=1.0, **_):
    return out
```

Then list it in a config: `methods: {my_method: [{name: lowlight.my_method, params: {strength: 0.8}}]}`. A list of several steps forms a chain. Synthetic degradations live in `src/alpr/degrade.py`.

## Repository layout

```
src/alpr/          pipeline, data loading, degradations, OCR, metrics, statistics, methods/
configs/           experiment configurations
scripts/           setup, experiments, training, reports, data collection, perspective/
docs/              results (aggregates only), figures, data collection
tests/             unit tests on generated data
notebooks/         NAFNet training and validation plots
```

## Team

| Member | Work |
|---|---|
| Zuoming Niu | Low light; shared pipeline, recognizer, evaluation and statistics; three-artifact experiment; night video |
| Hoi-Lam Hui | Motion blur; low light + blur experiment; daytime photographs |
| Yuxin Xie | Perspective (contour and corner-CNN rectification); public-data preparation; oblique photographs |
