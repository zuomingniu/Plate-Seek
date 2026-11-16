# 低光部分（Alex）：方法、训练与 test 结果

当前版本是 **v2（11/15）**：在 v1 的 12 种方法上加"按 OCR 置信度挑版本"。UC3M 夜间 73.5% → 82.8%，白天 79.0% → 84.0%，合成最暗档 49% → 76%（相对不处理都显著）。
这里只有汇总数字（不含车牌号），逐图结果在各自电脑的 `results/` 里（git 忽略）。

![results](lowlight_results.png)

## 1. 方法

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
| **`select`（v2）** | 每张图跑上面 12 种，各交给冻结的 OCR 读一遍，留下 OCR 最有把握的那个（10 个字符位概率的平均值）。不看真值 | 规则在 val 上定 |

## 2. 数据怎么用（防泄漏）

- **train**：训练 Zero-DCE++、搜索传统方法参数（`configs/tune_lowlight.yaml`：自采 train 270 张、UC3M 白天 train 150 张、UC3M 白天 train 60 张 × 4 档合成曝光）。
- **val**：选 Zero-DCE++ 的轮数、定 v2 的选择规则（`results/v2_val_real`、`v2_val_synth`）。
- **test**：v1 锁定后跑过一次；v2 只在 val 上迭代，锁定后又跑了一次（第二次锁定，两版数字都保留）。v2 的 test 运行里 12 种单一方法的结果和 v1 逐位一致。
- **UC3M 夜间 343 块全部当测试**：最终的 Zero-DCE++ 用 `--no-uc3m-night` 重训（只用自采 train + 合成），调参也没用 UC3M 夜间。这代替了原计划的 5 折交叉验证（在 CPU 上约 6 小时，结论不会变）。其中 57 块在 val 里看过。
- 自采数据按车辆划分，test 的 92 张（46 辆车）和 train/val 没有同一辆车。

## 3. Zero-DCE++ 训练

- 起点：官方 `Epoch99.pth`。Adam，lr 1e-4，weight decay 1e-4，梯度裁剪 0.1（都是官方值），batch 16；CPU 每轮 2–3 分钟。
- 每轮：全部真实夜间裁剪图 + 同样数量的合成图（UC3M 白天车牌，曝光在 [0.02, 1] 上对数均匀，满阱 500–2000 光子的 Poisson-Gaussian 噪声）。
- 零参考损失（官方权重）：1600·TV(A) + 空间一致性 + 5·颜色恒常 + 10·曝光(E = 0.6)。OCR 损失：−log P(真实车牌号)，UC3M 打码字符 `*` 对"读成一个 / 不读"两种对齐求和。
- val 上（真实 154 张 / 合成 240 张）：不处理 73.4 / 69.6，官方权重 79.9 / 76.7，零参考微调最好一轮 77.9 / 77.9，OCR 引导 λ=1 79.9 / 77.1，λ=10 79.2 / 77.1。微调没有明显好过官方权重；λ=10 时训练集 OCR 损失继续下降而 val 不升（过拟合 OCR）。

## 4. test 结果（整牌准确率 %，[95% 置信区间]）

| 方法 | UC3M 夜间 (343) | UC3M 白天 (424) | 自采 低光 (67) | 自采 +模糊/斜视 (25) | 合成 曝光 0.03 (100) |
|---|---|---|---|---|---|
| none | 73.5 [68.5, 77.8] | 79.0 [75.0, 82.8] | 79.1 | 28.0 | 49.0 |
| gamma | 75.2 | 76.9 | 80.6 | 28.0 | 62.0 * |
| clahe | 77.6 | 81.4 | 82.1 | 28.0 | 58.0 |
| noise_aware_clahe | 78.1 | 80.4 | 82.1 | 32.0 | 71.0 ** |
| nac_denoise_after | 79.0 | 82.3 | 82.1 | 32.0 | 68.0 ** |
| auto | 78.1 [74.0, 82.5] | 80.0 | 83.6 | **36.0** | 65.0 * |
| zero_dce | 75.8 | 76.4 | 82.1 | 28.0 | 66.0 * |
| zero_dce_zeroref | 72.3 | 76.2 | 85.1 | 24.0 | 63.0 * |
| zero_dce_ocr | 72.3 | 75.2 | 83.6 | 24.0 | 61.0 |
| zero_dce_ocr10 | 74.3 | 74.3 | 85.1 | 24.0 | 61.0 |
| auto_dce | 77.0 | 80.9 | 85.1 | 28.0 | 69.0 ** |
| auto_dce_ocr10 | 77.3 | 80.9 | **86.6** | 28.0 | 69.0 ** |
| **select（v2）** | **82.8** [78.7, 86.9] *** | **84.0** [80.7, 87.3] ** | 85.1 | 32.0 | **76.0** *** |

\* / \*\* / \*\*\* = 相对 `none` 的精确 McNemar 检验，同组 12 个比较 Holm 校正后 p < 0.05 / 0.01 / 0.001。select 相对 auto：夜间 p = 0.007、白天 p = 0.008（Holm 后约 0.08）。合成其他三档 select 为 81 / 80 / 79%（曝光 1.0 / 0.3 / 0.1），不处理 74 / 73 / 69%。完整表：`results/v2_test_report.md`。

耗时（同一台机器，每张车牌裁剪图）：gamma < 1 ms，CLAHE 4 ms，auto 7 ms，Zero-DCE++ 52 ms，噪声感知 CLAHE 约 345 ms；select 要把 12 种都跑一遍，约 1 s。

## 5. 结论

1. **按 OCR 置信度挑版本（v2）是目前最好的**：真实夜间 +9.3、白天 +5.0、合成最暗档 +27 个百分点，都显著；而且不会像"永远提亮"的方法那样在白天变差。每种增强只在一部分图上有用，OCR 的置信度能相当可靠地挑出那一部分。
2. **单一方法里，只有很暗时增强才明显有用**：合成最暗档上噪声感知 CLAHE 最好（71%，比普通 CLAHE 高 13 个点），说明先估噪声、在方差稳定域去噪、再按噪声大小限制增强是关键；曝光 0.3–1.0 时没有单一方法显著好于不处理。
3. **盲处理 `auto` 是最稳的单一方法**：所有组都排在前列，从没显著差于不处理。
4. **Zero-DCE++ 在车牌上微调没有带来可测的提升**，而且总是提亮，白天会变差。它是逐像素的亮度曲线，不能去噪也不能去模糊；这个 OCR 本身对亮度不太敏感。
5. **在 val 上试过但没用的**：候选再加 6 个便宜的（只去噪、低通、更强的 gamma / CLAHE）反而降到 84.4%（候选越多，"很自信但读错"的机会越多）；用最小值代替平均值、只用部分候选、"除非明显更好否则保留不处理"的门槛，都不比现在好。
6. **自采夜间数据的瓶颈是运动模糊**：低光但清楚的帧 79–87%，带模糊的 24–36%，低光方法救不回来，要和 Kyna 的去模糊串联。

## 6. 复现

```
# 训练（可以反复运行，自动续跑；--time-limit 让每次只跑一段时间）
python scripts/train_zero_dce.py --variant zeroref --run-dir runs/zdce_zeroref
python scripts/train_zero_dce.py --variant ocr --lambda-ocr 1 --run-dir runs/zdce_ocr
python scripts/train_zero_dce.py --variant ocr --lambda-ocr 10 --epochs 6 --run-dir runs/zdce_ocr10
# 最终权重：同样的轮数（1 / 4 / 6），加 --no-uc3m-night，best.pth 复制成 weights/zero_dce_*.pth
# 调参（train）：三条命令见 configs/tune_lowlight.yaml 开头，然后
python scripts/pick_lowlight_params.py results/tune_night results/tune_day results/tune_synth
# test：三条命令见 configs/final_lowlight.yaml 开头（把配置换成 configs/lowlight_v2.yaml，目录换成 v2_*），然后
python scripts/report_lowlight.py results/v2_test_real results/v2_uc3m_night_trainval results/v2_test_synth --out results/v2_test_report
```
