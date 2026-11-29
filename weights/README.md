# weights/ (git 忽略)

放下载或训练得到的权重。新增一个就在这里登记文件名和来源。微调好的权重同时传到共享 Drive 的 `weights/`，其他人从那里下载。

| 文件 | 方法 | 来源 |
|---|---|---|
| (不需要放这里) | lowlight.zero_dce | `python scripts/setup.py zerodce` 自带官方权重 `Epoch99.pth` |
| `zero_dce_zeroref.pth`（我的方法 2） | lowlight.zero_dce, `weights:` | `scripts/train_zero_dce.py --variant zeroref --epochs 1 --no-uc3m-night` |
| `zero_dce_ocr.pth`（方法 2 + OCR 损失，扩展） | 同上 | `--variant ocr --lambda-ocr 1 --epochs 4 --no-uc3m-night` |

轮数（1 / 4）先用全部 train（含 UC3M 夜间）训练、在 val 上选出；最终权重用同样轮数、不含 UC3M 夜间重训，
所以 UC3M 全部 343 块夜间车牌都能当测试集。每个 52 KB，训练日志在 `results/zero_dce_training/`。

| 文件 | 方法 | 来源 |
|---|---|---|
| `nafnet_gopro_width32.pth` | motion.nafnet（默认） | NAFNet 官方 GoPro width-32 权重（MIT），68.7 MB：`gdown 1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj -O weights/nafnet_gopro_width32.pth`（链接在 github.com/megvii-research/NAFNet 的 readme） |
| `nafnet_ft.pth` | motion.nafnet, `weights:` | `scripts/train_nafnet.py`（合成运动模糊微调，`best.pth`，按合成 val 准确率选轮） |
| `nafnet_ft60.pth` | motion.nafnet, `weights:` | `scripts/train_nafnet.py --blur-length 3 60 --blur-short 25 0.5 --val-config configs/motion_long.yaml --epochs 60 --val-every 2`（模糊 3–60 px，`best.pth`，按合成 val 5 个长度的平均准确率选轮） |
