# weights/ (not tracked)

Downloaded or trained weights. Fine-tuned weights are also on the team's shared drive under `weights/`.

| File | Method | Source |
|---|---|---|
| (none needed) | `lowlight.zero_dce` | Official `Epoch99.pth`, installed by `python scripts/setup.py zerodce` |
| `zero_dce_zeroref.pth` | `lowlight.zero_dce` with `weights:` (low-light method 2) | `python scripts/train_zero_dce.py --variant zeroref --epochs 1 --no-uc3m-night` |
| `zero_dce_ocr.pth` | Same (extension with OCR loss) | `python scripts/train_zero_dce.py --variant ocr --lambda-ocr 1 --epochs 4 --no-uc3m-night` |
| `nafnet_gopro_width32.pth` | `motion.nafnet` (default) | Official NAFNet GoPro width-32 weights (MIT, 68.7 MB): `gdown 1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj -O weights/nafnet_gopro_width32.pth` (link from github.com/megvii-research/NAFNet) |
| `nafnet_ft.pth` | `motion.nafnet` with `weights:` (ablation) | `python scripts/train_nafnet.py` (blur 3–25 px; `best.pth` by synthetic validation accuracy) |
| `nafnet_ft60.pth` | `motion.nafnet` with `weights:` (motion method 2) | `python scripts/train_nafnet.py --blur-length 3 60 --blur-short 25 0.5 --val-config configs/motion_long.yaml --epochs 60 --val-every 2` (`best.pth` by mean synthetic validation accuracy over five lengths) |

Zero-DCE++ epochs (1 and 4) were chosen on validation; the final weights were retrained with the same epochs without UC3M-LP night images, so all 343 UC3M-LP night plates can serve as test data.
