# weights/ (git 忽略)

放下载或训练得到的权重。新增一个就在这里登记文件名和来源。

| 文件 | 方法 | 来源 |
|---|---|---|
| (不需要放这里) | lowlight.zero_dce | `python scripts/setup.py zerodce` 自带官方权重 `Epoch99.pth` |
| `zero_dce_zeroref.pth` | lowlight.zero_dce, `weights:` | `scripts/train_zero_dce.py --variant zeroref`（零参考损失，10 轮里 val 最好的微调轮 = 第 1 轮） |
| `zero_dce_ocr.pth` | 同上 | `--variant ocr --lambda-ocr 1`（第 4 轮） |
| `zero_dce_ocr10.pth` | 同上 | `--variant ocr --lambda-ocr 10 --epochs 6`（第 6 轮） |

| `final_zero_dce_{zeroref,ocr,ocr10}.pth` | 同上（`configs/final_lowlight.yaml`） | 同样的轮数，但加 `--no-uc3m-night` 重新训练（只用自采 train + 合成），这样 UC3M-LP 全部 343 块夜间车牌都可以当测试集 |

微调权重各 52 KB，在 Drive 的 `weights/` 里；训练日志在 `results/zero_dce_training/`。
