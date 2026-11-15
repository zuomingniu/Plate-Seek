# 低光部分（Alex）：模型训练与最终结果

这里只有汇总数字（不含任何车牌号）。逐图结果在各自电脑的 `results/` 里（git 忽略）。

![results](lowlight_results.png)

## 1. 比较了哪些方法

| 名字 | 做法 | 参数从哪来 |
|---|---|---|
| `none` | 不处理 | — |
| `gamma` | 全局 gamma 曲线 | γ = 0.6（train 上搜索） |
| `clahe` | CIELAB L 通道 CLAHE | clip = 1.5（train） |
| `noise_aware_clahe` | **proposal 的改进方法**：Poisson-Gaussian 噪声估计 → GAT → NLM 去噪 → 反变换 → clip = c0/(1+kσ̂) 的 CLAHE | c0 = 2, k = 0.1（train） |
| `nac_denoise_after` | 消融：先增强再去噪 | 同上 |
| `auto` | **盲处理**：自己测噪声、亮度、对比度，决定要不要去噪 / 提亮 / CLAHE；正常的图原样通过 | target 0.35, contrast_on 0.12（train） |
| `zero_dce` | Zero-DCE++ 官方权重 | 曲线在 64 行的缩略图上估计，全分辨率应用 |
| `zero_dce_zeroref` | Zero-DCE++ 用官方零参考损失在车牌上微调（proposal 主线） | 轮数由 val 选（第 1 轮） |
| `zero_dce_ocr` / `_ocr10` | 扩展：零参考损失 + λ×OCR 损失（λ = 1 / 10），冻结的 OCR 转成 PyTorch 反传 | val 选（第 4 / 6 轮） |
| `auto_dce` / `auto_dce_ocr10` | `auto` 的判断 + 用 Zero-DCE++ 代替 gamma 提亮 | target 0.25（train） |

## 2. 数据怎么用（防泄漏）

- **train**：训练 Zero-DCE++、搜索传统方法参数（`configs/tune_lowlight.yaml`，自采 train 270 张 + UC3M 白天 train 150 张 + UC3M 白天 train 60 张 × 4 档合成曝光）。
- **val**：选 Zero-DCE++ 的轮数，和开发期的对比（`configs/lowlight_compare.yaml`、`real_lowlight_compare.yaml`）。
- **test**：参数锁定后只跑一次（`configs/final_lowlight.yaml`）。
- **UC3M-LP 夜间 343 块全部当测试**：最终的 Zero-DCE++ 用 `--no-uc3m-night` 重训（只用自采 train + 合成），传统方法调参也没用 UC3M 夜间，所以 343 块都没被训练或调参用过。这代替了原计划的 5 折交叉验证（交叉验证要为每个学习方法训练 5 次，在 CPU 上约 6 小时，结论不会变）。其中 57 块在开发期的 val 对比里看过。
- 自采数据按车辆划分，test 的 92 张（46 辆车）和 train/val 没有同一辆车；OpenALPR 改成按车牌划分后 val/test 也没有重叠。

## 3. Zero-DCE++ 训练过程

- 起点：官方 `Epoch99.pth`。Adam，lr 1e-4，weight decay 1e-4，梯度裁剪 0.1（都是官方值），batch 16。
- 每轮：全部真实夜间裁剪图 + 同样数量的合成图（UC3M 白天车牌，曝光在 [0.02, 1] 上对数均匀，满阱 500–2000 光子的 Poisson-Gaussian 噪声；一部分保持明亮，防止学成"永远提亮"）。
- 零参考损失（官方权重）：1600·TV(A) + 空间一致性 + 5·颜色恒常 + 10·曝光(E = 0.6)。
- OCR 损失：OCR 读"车牌框 + 25%"的区域（和评测时一样），损失 = −log P(真实车牌号)。UC3M 打码字符 `*` 对"读成一个字符 / 不读"两种对齐求和。
- CPU（i7-12700H 上的 2 核虚拟机）每轮约 2–3 分钟。oneDNN 的深度可分离卷积在这台机器上比 PyTorch 自带的慢 3 倍，所以默认关掉（`ALPR_MKLDNN=1` 打开）。

val 上的 OCR 整牌准确率（真实 = 自采 val + UC3M 夜间 val，154 张；合成 = 80 块 × 3 档曝光）：

| | 真实 | 合成 |
|---|---|---|
| 不处理 | 73.4 | 69.6 |
| 官方权重（第 0 轮） | 79.9 | 76.7 |
| 零参考微调，最好一轮 | 77.9 | 77.9 |
| OCR 引导 λ=1，最好一轮 | 79.9 | 77.1 |
| OCR 引导 λ=10，最好一轮 | 79.2 | 77.1 |

微调后的变化都在 ±2% 以内（154 张里 1 张 = 0.65%），没有一个明显好过官方权重。λ=10 时训练集 OCR 损失继续下降而 val 不升，是在过拟合 OCR。

## 4. 最终 test 结果（整牌准确率 %，[95% 置信区间]）

| 方法 | UC3M 夜间 (343) | UC3M 白天 (424) | 自采 低光 (67) | 自采 +模糊/斜视 (25) | 合成 曝光 0.03 (100) |
|---|---|---|---|---|---|
| none | 73.5 [68.5, 77.8] | 79.0 | 79.1 | 28.0 | 49.0 |
| gamma | 75.2 | 76.9 | 80.6 | 28.0 | 62.0 * |
| clahe | 77.6 | 81.4 | 82.1 | 28.0 | 58.0 |
| noise_aware_clahe | 78.1 | 80.4 | 82.1 | 32.0 | **71.0** ** |
| nac_denoise_after | **79.0** [74.6, 83.1] | **82.3** | 82.1 | 32.0 | 68.0 ** |
| auto | 78.1 [74.0, 82.5] | 80.0 | 83.6 | **36.0** | 65.0 * |
| zero_dce | 75.8 | 76.4 | 82.1 | 28.0 | 66.0 * |
| zero_dce_zeroref | 72.3 | 76.2 | 85.1 | 24.0 | 63.0 * |
| zero_dce_ocr | 72.3 | 75.2 | 83.6 | 24.0 | 61.0 |
| zero_dce_ocr10 | 74.3 | 74.3 (↓) | 85.1 | 24.0 | 61.0 |
| auto_dce | 77.0 | 80.9 | 85.1 | 28.0 | 69.0 ** |
| auto_dce_ocr10 | 77.3 | 80.9 | **86.6** | 28.0 | 69.0 ** |

\* / \*\* = 相对 `none` 的精确 McNemar 检验在同组 11 个比较做 Holm 校正后 p < 0.05 / 0.01（噪声感知 CLAHE 0.001）。(↓) = 显著差于 `auto`（Holm p = 0.035）。完整表（含 CER、所有曝光档、对 `auto` 的检验）：`python scripts/report_lowlight.py ...` 生成的 `results/final_lowlight_report.md`。

耗时（val，同一台机器，每张车牌裁剪图）：gamma < 1 ms，CLAHE 4 ms，auto 7 ms（真实图很少需要去噪），Zero-DCE++ 52 ms，噪声感知 CLAHE 约 345 ms（NLM 去噪占大头）。

## 5. 结论

1. **只有很暗的时候增强才明显有用。** 合成曝光 0.03 时所有增强方法都显著好于不处理（49% → 最多 71%）；曝光 0.3–1.0 时没有方法显著好于不处理。真实夜间（UC3M 343 块）最好的方法比不处理高约 5 个百分点，但校正后不显著（nac_denoise_after p = 0.009，Holm 后 0.10）。
2. **最暗档上噪声感知 CLAHE（proposal 的改进方法）最好**（71%，比普通 CLAHE 高 13 个点）：说明先估计噪声、在方差稳定域去噪，再按噪声大小限制对比度放大，确实是关键。
3. **盲处理 `auto` 最稳**：在所有组里都排在前列，从没显著差于不处理，白天图大多原样通过——这就是"让系统自己判断要不要处理"的价值。
4. **Zero-DCE++ 官方权重和传统方法差不多，但总是提亮**，所以在白天图和轻度变暗时会变差；**在车牌上微调（零参考或 OCR 引导）没有带来可测的提升**，OCR 引导 λ=10 甚至在白天显著变差。原因：它是逐像素的亮度曲线，不能去噪也不能去模糊；而这个 OCR 本身对亮度不太敏感，失败主要来自噪声和模糊。把 Zero-DCE++ 放进 `auto` 的判断里（`auto_dce`）就消除了白天的损失。
5. **自采夜间数据的主要问题是运动模糊**：低光但清楚的帧 79–87%，带模糊的只有 24–36%，任何低光方法都救不回来——这部分要和 Kyna 的去模糊方法串联（`configs/combined.yaml`）。

## 6. 复现

```
# 训练（每条命令可以反复运行，自动续跑；--time-limit 让每次只跑一段时间）
python scripts/train_zero_dce.py --variant zeroref --run-dir runs/zdce_zeroref
python scripts/train_zero_dce.py --variant ocr --lambda-ocr 1 --run-dir runs/zdce_ocr
python scripts/train_zero_dce.py --variant ocr --lambda-ocr 10 --epochs 6 --run-dir runs/zdce_ocr10
# 最终权重：同样的轮数（1 / 4 / 6），加 --no-uc3m-night，把 best.pth 复制成 weights/final_zero_dce_*.pth
# 调参（train）
python scripts/run_experiment.py --config configs/tune_lowlight.yaml ...   # 三条命令见配置文件开头
python scripts/pick_lowlight_params.py results/tune_night results/tune_day results/tune_synth
# 最终测试（只跑一次），三条命令见 configs/final_lowlight.yaml 开头，然后：
python scripts/report_lowlight.py results/final_real_test results/final_uc3m_night_trainval results/final_synth_test --out results/final_lowlight_report
```
