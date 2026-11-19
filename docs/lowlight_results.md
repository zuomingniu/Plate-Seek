# 低光部分（Alex）：方法与 test 结果

当前版本 v2：在 proposal 的 6 种方法上加"按 OCR 置信度挑版本"。test 上 UC3M 夜间 73.5% → 81.9%，白天 79.0% → 83.7%，合成最暗档 49% → 77%（相对不处理都显著）。
只有汇总数字（不含车牌号），逐图结果在各自电脑的 `results/`（git 忽略）。

![results](lowlight_results.png)

## 1. 方法

| 角色 | 方法 | 做法 | 参数 |
|---|---|---|---|
| 基线 | 不处理 | — | — |
| 常用 | gamma | 全局曲线 | γ = 0.6（train） |
| 常用 · 传统 | CLAHE | CIELAB 亮度通道分块均衡 | clip 1.5（train） |
| **方法 1** · 传统改进 | 噪声感知 CLAHE | 拟合 Poisson-Gaussian 噪声 → GAT 方差稳定 → NLM 去噪 → 反变换 → CLAHE，clip = c0/(1+kσ̂) | c0 2, k 0.1（train） |
| 常用 · 学习 | Zero-DCE++ | 官方预训练权重，曲线在 64 行缩略图上估计 | — |
| **方法 2** · 学习改进 | 微调 Zero-DCE++ | 在夜间车牌上用官方零参考损失微调 | 轮数由 val 选 |
| **v2** | 置信度选择 | 每张图跑上面 6 种，留 OCR 最有把握（10 个字符位概率平均最高）的版本；不看真值 | 规则由 val 定 |
| 消融 | 先增强后去噪 | 方法 1 调换顺序 | 同方法 1 |
| 扩展 | auto | 测噪声、亮度、对比度，只做需要的步骤 | train |
| 扩展 | 方法 2 + OCR 损失 | 微调时加 −log P(真实车牌号) | 轮数由 val 选 |

## 2. 数据怎么用

- **train**：微调 Zero-DCE++、搜索传统方法参数（`configs/tune_lowlight.yaml`）。
- **val**：选轮数、定 v2 规则（候选池、平均还是最小值）。
- **test**：v1（单一方法）锁定后跑一次；v2 锁定后又跑一次。候选池从 12 种缩减到 proposal 的 6 种是按方法结构定的，用已存的 test 结果重算，没有重跑。三次都如实报告。
- **UC3M 夜间 343 块全当测试**：最终 Zero-DCE++ 不用任何 UC3M 夜间图训练（`--no-uc3m-night`），调参也不用。这代替了原计划的 5 折交叉验证。
- 自采数据按车辆划分，test 92 张（46 辆车）和 train/val 无重叠。

## 3. test 结果（整牌准确率 %）

| 方法 | UC3M 夜间 (343) | UC3M 白天 (424) | 自采 低光 (67) | 自采 +模糊/斜视 (25) | 合成 曝光 0.03 (100) |
|---|---|---|---|---|---|
| 不处理 | 73.5 | 79.0 | 79.1 | 28.0 | 49.0 |
| gamma | 75.2 | 76.9 | 80.6 | 28.0 | 62.0 * |
| CLAHE | 77.6 | 81.4 | 82.1 | 28.0 | 58.0 |
| **方法 1** 噪声感知 CLAHE | 78.1 | 80.4 | 82.1 | 32.0 | **71.0** *** |
| Zero-DCE++ 预训练 | 75.8 | 76.4 | 82.1 | 28.0 | 66.0 * |
| **方法 2** 微调 Zero-DCE++ | 72.3 | 76.2 | 85.1 | 24.0 | 63.0 * |
| **v2** 置信度选择 | **81.9** *** | **83.7** * | 83.6 | **36.0** | **77.0** *** |
| 消融：先增强后去噪 | 79.0 | 82.3 | 82.1 | 32.0 | 68.0 ** |
| 扩展：auto | 78.1 | 80.0 | 83.6 | 36.0 | 65.0 * |
| 扩展：方法 2 + OCR 损失 | 72.3 | 75.2 | 83.6 | 24.0 | 61.0 |

\* / \*\* / \*\*\* = 相对不处理的精确 McNemar 检验，同组 9 个比较 Holm 校正后 p < 0.05 / 0.01 / 0.001。95% 置信区间（按车牌 bootstrap）：v2 夜间 [77.8, 86.0]，白天 [80.4, 87.3]。合成其他三档 v2 为 81 / 80 / 75%（曝光 1.0 / 0.3 / 0.1），不处理 74 / 73 / 69%。完整表：`results/v2_test_report.md`。

耗时（每张车牌裁剪图）：gamma < 1 ms，CLAHE 4 ms，Zero-DCE++ 52 ms，方法 1 约 345 ms，v2 约 1 s（6 个版本 + 6 次 OCR）。

## 4. 结论

1. **v2 是最好的**：UC3M 夜间、白天、自采全部 92 张夜间帧、合成四档都是最好或并列最好（只在自采不带模糊的 67 张上略低于方法 2：83.6 vs 85.1）；夜间 +8.4、白天 +4.7、最暗档 +28 个百分点，都显著。每种方法只在一部分图上有用，而 OCR 置信度很能说明读得对不对（置信度 ≥ 0.98 的读数 94% 正确，< 0.8 的只有 8%）。
2. **方法 1 是最暗时最好的单一方法**：曝光 0.03 时 71%，普通 CLAHE 只有 58%。先估噪声、在方差稳定域去噪、再按噪声限制增强是关键；先增强后去噪降到 68%。
3. **方法 2 没有超过预训练**：Zero-DCE++ 只是亮度曲线，不能去噪或去模糊；加 OCR 损失也一样。
4. **自采夜间数据的瓶颈是运动模糊**：带模糊的帧只有 24–36%，要和 Kyna 的去模糊串联。

## 5. 期末前要做（proposal 里写了、还没做）

- Zero-DCE++ 的目标曝光值和估计曲线用的缩放比例，在 val 上调。
- CLAHE 的分块大小（4×4 / 8×8 / 16×16）。
- 和去模糊、透视校正串联的组合实验。

## 6. 复现

```
python scripts/train_zero_dce.py --variant zeroref --epochs 1 --no-uc3m-night --run-dir runs/zdce_zeroref   # 方法 2
python scripts/train_zero_dce.py --variant ocr --lambda-ocr 1 --epochs 4 --no-uc3m-night --run-dir runs/zdce_ocr
# 调参（train）：命令见 configs/tune_lowlight.yaml 开头；python scripts/pick_lowlight_params.py ...
# test：命令见 configs/final_lowlight.yaml 开头，配置换成 configs/lowlight_v2.yaml，然后
python scripts/report_lowlight.py results/v2_test_real results/v2_uc3m_night_trainval results/v2_test_synth --ref noise_aware_clahe --out results/v2_test_report
```
