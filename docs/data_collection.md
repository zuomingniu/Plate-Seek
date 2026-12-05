# Collecting our own data

Public datasets do not contain the same plate under clean, blurred, oblique and low-light conditions, so we photographed vehicles ourselves. These photos serve as real test data and, through the train split, for small-scale tuning. Every vehicle has one clean frontal reference that gives the plate text for all of its degraded views.

The photos contain real plate numbers and are **not** in this repository.

| Set | Images | Vehicles | Train / val / test |
|---|---|---|---|
| Night frames (low light, ± blur, ± oblique) | 459 | 232 | 270 / 97 / 92 frames |
| Day photos (blur, blur + oblique) | 241 | — | 146 / 35 / 60 photos |
| Day photos (oblique) | 73 | 16 | 10 / 2 / 4 vehicles |

Splits are drawn by vehicle and per photographer with a fixed seed (60/20/20), so adding one person's data never changes another person's split.

## Privacy rules

- Photograph only vehicles parked in public places; no people, no following, no sensitive locations; delete on request.
- Keep camera location off. `name_photos.py` strips EXIF and keeps only exposure time, ISO, aperture and camera model. Video frames are saved as plate crops, never full frames; videos are deleted after extraction.
- Plate text lives only in `labels_<W>.csv`. Vehicles have pseudonymous IDs (`A012`); folder names carry no date or place.
- Photos and labels are stored on the team's shared drive, never in git (`data/` is ignored). Full-size originals are deleted once crops are checked; everything is deleted after the course.
- Plates shown in figures have at least three characters masked.

## Day photos

Phone settings: JPEG (not HEIC), location off, main camera at 1×, no portrait mode or filters. Keep the plate whole and roughly centered, about 1/10 to 1/3 of the frame width. The first photo of each vehicle must be the clean reference.

| Code | Type | How |
|---|---|---|
| `c` | Clean reference | Frontal, steady, all characters readable |
| `p` | Oblique | 15°–60° from the plate normal, steady |
| `b` | Motion blur | Auto exposure, move the phone sideways while pressing the shutter |
| `bp` | Blur + oblique | Both |

## Night video

Recorded with an action camera (normal video mode, no night mode; dewarped standard field of view; manual exposure around 1/30 s and ISO 1600; noise reduction and sharpness at minimum; normal color; 4K, 30 fps). Per vehicle, about 15 s at 1–3 m: 3 s steady and frontal, 2 s shaking, 3 s steady at 30°–45°, 2 s shaking at that angle.

`extract_frames.py` detects plates every third frame, tracks them, scores every frame for sharpness (four-direction edge strength relative to the sharpest view of the same plate) and viewing angle (box aspect ratio relative to the most frontal view), and picks per plate: three sharp frontal `l` frames, one blurred frontal `lb`, one sharp oblique `lp`, one blurred oblique `lbp`. Thresholds: `--sharp`, `--blur`, `--frontal`, `--oblique`; `--repick` redoes only the selection. Runs are resumable (`--time-limit`).

## Workflow

Person letters: `A` (Zuoming Niu), `K` (Hoi-Lam Hui), `L` (Yuxin Xie). File names: `<letter><vehicle>_<type><index>.jpg`, e.g. `A012_c.jpg`, `A012_lb1.png`.

```
# Day photos: name by key press (c, b, p, l, 1 = blur+oblique, 2 = low light+blur, 3 = low light+oblique,
# x = discard, z = undo, q = save and quit); strips EXIF, writes data/own/raw/<W>/ and capture_info.csv
python scripts/name_photos.py --who A --folder data/own/incoming/today

# Night video: extract candidate frames, then confirm frames and type the plate text
python scripts/extract_frames.py --videos data/own/video
python scripts/review_frames.py --who A

# Corners (top-left, top-right, bottom-right, bottom-left on the plate's outer edge) and plate text
python scripts/annotate.py --folder data/own/raw/A
# Optional: automatic first guesses, then check them
python scripts/prelabel.py --folder data/own/raw/K
python scripts/annotate.py --folder data/own/raw/K --review data/own/labels_K_auto.csv

# Merge all labels, crop plates, split by vehicle, write data/manifests/own_crops.csv
python scripts/prepare_own.py
```

`prepare_own.py` checks that all photos of a vehicle share one plate text, crops each plate with about one plate width/height of context (`data/own_crops/`), and records the artifact type, corners and capture settings in the manifest.

## Where the photos are used

| Config | Artifact types |
|---|---|
| `configs/real_lowlight.yaml`, `configs/final_lowlight.yaml` | All night frames and day photos, plus UC3M-LP |
| `configs/real_motion.yaml`, `configs/final_motion_real.yaml` | `blur`, `blur+perspective` |
| `configs/mix_real.yaml`, `configs/final_mix_real.yaml` | `lowlight+blur` |
| `configs/real_geometry.yaml` | All, plus UC3M-LP |
| `scripts/perspective/` | The 73 oblique photos (see `docs/perspective/README.md`) |
