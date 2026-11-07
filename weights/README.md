# weights/ (git 忽略)

放下载或训练得到的权重。新增一个就在这里登记文件名和来源。

| 文件 | 方法 | 来源 |
|---|---|---|
| `NAFNet-GoPro-width32.pth` | motion.nafnet | 官方 NAFNet README 中的链接 (megvii-research/NAFNet) |
| (不需要放这里) | lowlight.zero_dce | `python scripts/setup.py zerodce` 自带官方权重 `Epoch99.pth` |
| `zero_dce_finetuned.pth` | lowlight.zero_dce, `weights:` 参数 | 我们自己微调 (Alex) |
| `corners_cnn.pt` | geometry.cnn_corners | 我们自己训练 (Lexie) |
