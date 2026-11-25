# weights/ (git 忽略)

放下载或训练得到的权重。新增一个就在这里登记文件名和来源。微调好的权重同时传到共享 Drive 的 `weights/`，其他人从那里下载。

| 文件 | 方法 | 来源 |
|---|---|---|
| (不需要放这里) | lowlight.zero_dce | `python scripts/setup.py zerodce` 自带官方权重 `Epoch99.pth` |
| `zero_dce_zeroref.pth`（我的方法 2） | lowlight.zero_dce, `weights:` | `scripts/train_zero_dce.py --variant zeroref --epochs 1 --no-uc3m-night` |
| `zero_dce_ocr.pth`（方法 2 + OCR 损失，扩展） | 同上 | `--variant ocr --lambda-ocr 1 --epochs 4 --no-uc3m-night` |

轮数（1 / 4）先用全部 train（含 UC3M 夜间）训练、在 val 上选出；最终权重用同样轮数、不含 UC3M 夜间重训，
所以 UC3M 全部 343 块夜间车牌都能当测试集。每个 52 KB，训练日志在 `results/zero_dce_training/`。
