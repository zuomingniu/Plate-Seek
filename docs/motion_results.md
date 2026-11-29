# 运动模糊部分（Kyna）：方法、val 和 test 结果

设置在 `ac843c6` 锁定（`configs/final_motion.yaml`、`configs/final_motion_real.yaml`），**test 已跑一次**（11/29），之后不再改。
两项改进：NAFNet 用 3–60 px 的模糊重训（方法 2），Wiener 用两个尺度的倒谱估计 PSF 并按 OCR 置信度决定是否采用（方法 1）。
test 上，合成模糊 40 px 时整牌准确率从不处理的 25.0% 提到 71.5%（方法 2）和 58.7%（方法 1），60 px 从 7.5% 提到 65.1% 和 43.2%，都显著。自采模糊照片（60 张，15 辆车）上方法 1 从 65.0% 提到 78.3%（多 9 少 1），但按事先定好的 Holm 校正 p = 0.086，**不显著**；方法 2 在自采照片上几乎没有变化（66.7%）。
只有汇总数字（不含车牌号），逐图结果在 `results/`（git 忽略）。

![test results](motion_results_test.png)

## 0. test 结果（锁定后跑一次）

合成运动模糊（UC3M-LP 白天 **test**，每个长度 424 块，`configs/final_motion.yaml`）：

| 方法 | 5 px | 15 px | 25 px | 40 px | 60 px |
|---|---|---|---|---|---|
| 不处理 | 80.2 | 65.6 | 49.5 | 25.0 | 7.5 |
| Wiener，真实 PSF（上界） | 79.5 | 76.2 | 73.8 | 61.1 | 51.7 |
| **方法 1** Wiener，两尺度 + 置信门 | 78.8 | 75.9 *** | 70.3 *** | 58.7 *** | 43.2 *** |
| NAFNet 预训练 | 67.9 ↓*** | 54.7 ↓*** | 42.0 ↓** | 21.9 | 5.4 |
| **方法 2** NAFNet 微调 3–60 px | 80.2 | 77.4 *** | **74.3** *** | **71.5** *** | **65.1** *** |
| **motion_v2** | 79.7 | **79.7** *** | 73.6 *** | 69.1 *** | 61.3 *** |
| 消融：Wiener 两尺度，不加门 | 62.7 ↓ | 74.5 | 71.0 | 59.2 | 43.9 |
| 消融：Wiener 11/19 版 | 74.5 ↓ | 73.6 | 65.6 | 35.1 | 7.5 |
| 消融：NAFNet 微调 3–25 px（11/19） | 78.8 | 77.4 | 70.5 | 27.6 | 9.7 |

自采模糊照片（**test** 60 张，15 辆车，`configs/final_motion_real.yaml`）：

| 方法 | 全部 (60) | 多 / 少 | McNemar p（Holm） | `blur` (17) | `blur+perspective` (43) | CER |
|---|---|---|---|---|---|---|
| 不处理 | 65.0 [51.7, 76.7] | — | — | 82.4 | 58.1 | 0.164 |
| **方法 1** Wiener，两尺度 + 置信门 | **78.3** [69.0, 88.0] | 9 / 1 | 0.086 | 88.2 | 74.4 | 0.102 |
| NAFNet 预训练 | 50.0 [38.0, 60.9] | 4 / 13 | 0.098 | 64.7 | 44.2 | 0.336 |
| **方法 2** NAFNet 微调 3–60 px | 66.7 [55.1, 77.1] | 1 / 0 | 1 | 82.4 | 60.5 | 0.155 |
| **motion_v2** | **78.3** [69.0, 88.0] | 9 / 1 | 0.086 | 88.2 | 74.4 | 0.102 |
| 消融：Wiener 两尺度，不加门 | 55.0 [39.2, 71.2] | 10 / 16 | 0.33（原始） | 70.6 | 48.8 | 0.226 |
| 消融：Wiener 11/19 版 | 70.0 [59.0, 80.0] | 8 / 5 | 0.58（原始） | 76.5 | 67.4 | 0.124 |
| 消融：Wiener 全局 PSF | 65.0 [51.7, 76.7] | 1 / 1 | 1（原始） | 82.4 | 58.1 | 0.186 |
| 消融：NAFNet 微调 3–25 px | 65.0 [51.7, 76.7] | 0 / 0 | 1（原始） | 82.4 | 58.1 | 0.174 |

主对比（Holm 组，test 前写进配置头）：方法 1、NAFNet 预训练、方法 2、`motion_v2`，各自和不处理比，精确 McNemar，每个模糊长度、自采"全部"分别校正。\* / \*\* / \*\*\* = Holm 后 p < 0.05 / 0.01 / 0.001；上界和消融不打星。↓ = 比不处理差。完整表（含 CER 的 Wilcoxon 检验和耗时）：`results/final_motion_report.md`。

test 上的结论：
1. **合成模糊：两种方法在 15–60 px 都显著好于不处理**，5 px 时都不伤害（置信门起作用：不加门的两尺度 Wiener 5 px 掉到 62.7%）。val 上的结论在 test 上都成立；只有 25 px 时方法 2 和 `motion_v2` 的先后换了（相差不到 1 个百分点）。
2. **NAFNet 3–60 px 在 40 和 60 px 超过真实 PSF 的 Wiener 上界**（71.5 vs 61.1，65.1 vs 51.7）。val 选轮数带来的偏乐观不大：5–40 px 时 test 比 val 低 1.7–4.7 个百分点，60 px 反而高 4.7；不处理本身从 val 到 test 变了 −3.1 到 +1.3。
3. **自采照片：方法 1 多读对 9 张、少 1 张**（未校正 p = 0.021），但按事先定的 4 个比较做 Holm 校正后 p = 0.086，所以只能说"有提升的迹象"，不能说显著。val 上方向相同（多 6 少 1）。
4. **合成上的提升没有转移到自采照片上的 NAFNet**：微调的 NAFNet 在自采照片上只多读对 1 张。可能的原因：手持模糊不是匀速直线运动（PSF 弯曲或不均匀），也和合成的噪声、压缩不同。GoPro 预训练权重在自采照片上也比不处理差（50.0 vs 65.0）。
5. **`motion_v2`**：合成 15 px 最好，40、60 px 比单独的方法 2 低 2–4 个百分点（置信度有时选了 Wiener 的结果）；在自采照片上等于方法 1。代价是两种方法都要跑，耗时约 2 倍。

![val results](motion_results.png)

## 1. 方法

| 角色 | 方法（配置里的名字） | 做法 | 参数（都在 train 上选） |
|---|---|---|---|
| 基线 | 不处理（`none`） | — | — |
| 上界 | Wiener，真实 PSF（`wiener_oracle`） | Proposal 式 (3)，线性光域逐通道，`oracle: [psf]`，只用于合成模糊 | K = 0.01 |
| **方法 1** · 传统 | Wiener，两尺度估计 + 置信门（`wiener_sel`） | 亮度倒谱（Welch 平均）找负峰 → 长度、角度；原图找短模糊，再在 0.5 倍缩小图上找长模糊（到 70 px），取更深的峰。去模糊后，只有 OCR 置信度高于原图时才用去模糊结果，否则保留原图 | K = 0.01，`scales: [1, 2]`，`max_length: 70` |
| 消融 | Wiener，两尺度估计，不加门（`wiener_2s`） | 同上，总是用去模糊结果 | 同上 |
| 消融 | Wiener，11/19 版（`wiener_blind`） | 单尺度倒谱（到 40 px），峰不够深（`min_depth`）就不处理 | 合成 K 0.01、min_depth 4；真实 K 0.03、min_depth 5 |
| 对照 · 传统 | Wiener，全局 PSF（`wiener_global`，只在自采照片上） | 所有图同一个 PSF，网格搜索 | 长度 5、角度 90°、K 0.1 |
| 常用 · 学习 | NAFNet 预训练（`nafnet_gopro`） | 官方 GoPro width-32 权重 | — |
| **方法 2** · 学习改进 | NAFNet 微调 3–60 px（`nafnet_ft60`） | 从 GoPro 权重开始，冻结输入卷积和前 2 个编码阶段；合成"模糊–清晰"对：UC3M-LP 白天 train + 自采干净参考 train（每批占 25%）；PSF 长度一半取 U(3, 25)、一半取 U(25, 60) px，角度 U(0°, 180°)，加 Poisson-Gaussian 噪声；PSNR 损失，60 轮，每 2 轮验证 | 轮数由合成 val 选（第 18 轮） |
| 消融 | NAFNet 微调 3–25 px，11/19 版（`nafnet_ft`） | 同上，PSF 长度 U(3, 25)，30 轮 | 第 10 轮 |
| **组合** | `motion_v2_ft60` | 每张图在 {不处理, `wiener_2s`, `nafnet_ft60`} 里挑 OCR 置信度最高的（并列取不处理），和 Alex 的 `lowlight_v2` 同一做法 | — |

两条规则在 val 跑之前写进了 `configs/motion_long_compare.yaml`：
- `nafnet_ft60` 只有在 5/15/25 px 平均不比 `nafnet_ft` 低 1 个百分点以上、并且 40 和 60 px 都更好时，才换成主行。结果：平均 79.8 vs 77.8，40 px 76.2 vs 24.9，60 px 60.4 vs 7.0，所以换。
- `wiener_sel` 是 Wiener 的主行；`wiener_blind` 和 `wiener_2s` 是消融。

另有一个消融（11/19）：NAFNet 微调时冻结 4 个编码阶段，合成 val 67.8%（冻结 2 个：77.8%），不进主对比。

权重：`weights/nafnet_ft.pth`、`weights/nafnet_ft60.pth`（共享 Drive `weights/` 里都有），来源见 `weights/README.md`。

## 2. 数据怎么用

- **train**：微调 NAFNet；用 `scripts/tune_wiener.py` 选 Wiener 的 K、深度门 / 置信门、全局 PSF（合成：UC3M-LP 白天 train，长度 5–60 px 300 块；真实：自采模糊照片 train 146 张）。train 上置信门都比深度门好：合成 64.1%（深度门最好 60.5%，不处理 44.3%）；真实 72.6%（深度门最好 65.1%，不处理 62.3%）。
- **val**：选 NAFNet 的轮数，并报告下面的结果。轮数和结果用的是同一个合成 val，所以 NAFNet 微调的合成数字略偏乐观。`nafnet_ft60` 第 18 轮 5/15/25/40/60 px = 83.9/79.5/76.0/76.2/60.4，最后一轮（第 60 轮）83.0/78.0/72.7/71.8/59.2。
- **test**：设置锁定（`ac843c6`）后跑了一次：合成 test（UC3M-LP 白天 test 424 块）和自采 test（60 张模糊照片，15 辆车）。结果在第 0 节。
- 自采数据按车辆划分（每人分别抽，固定种子），同一辆车的照片不跨集合。val 是 14 辆车的 35 张（`blur` 8、`blur+perspective` 27）。Alex 的夜间 `lowlight+blur` 帧还没加入。

## 3. val 结果（整牌准确率 %，第二轮，11/28）

合成运动模糊（UC3M-LP 白天 val，每个长度 341 块；模糊后加正常曝光的传感器噪声，`configs/motion_long_compare.yaml`）：

| 方法 | 5 px | 15 px | 25 px | 40 px | 60 px |
|---|---|---|---|---|---|
| 不处理 | 83.3 | 66.0 | 49.0 | 25.2 | 6.2 |
| Wiener，真实 PSF（上界） | 81.5 | 77.1 | 71.0 | 62.2 | 51.9 |
| **方法 1** Wiener，两尺度 + 置信门 | 81.2 | 77.4 *** | 71.6 *** | 58.9 *** | 44.3 *** |
| 消融：Wiener 两尺度，不加门 | 68.9 ↓ | 76.5 | 70.1 | 59.8 | 44.6 |
| 消融：Wiener 11/19 版 | 77.7 ↓ | 73.6 | 61.9 | 34.3 | 6.2 |
| NAFNet 预训练 | 68.3 ↓*** | 56.3 ↓*** | 43.4 ↓* | 21.4 | 3.2 ↓* |
| **方法 2** NAFNet 微调 3–60 px | **83.9** | 79.5 *** | 76.0 *** | **76.2** *** | **60.4** *** |
| 消融：NAFNet 微调 3–25 px（11/19） | 83.6 | 79.5 *** | 70.4 *** | 24.9 | 7.0 |
| **motion_v2** | 81.5 | **79.8** *** | **76.8** *** | 71.8 *** | 56.9 *** |

自采模糊照片（val 35 张，`configs/real_motion_long_compare.yaml`）：

| 方法 | 全部 (35) | 多 / 少 | `blur` (8) | `blur+perspective` (27) | CER |
|---|---|---|---|---|---|
| 不处理 | 45.7 [30.0, 62.5] | — | 25.0 | 51.9 | 0.282 |
| **方法 1** Wiener，两尺度 + 置信门 | **60.0** [47.2, 75.0] | 6 / 1 | 50.0 | 63.0 | 0.135 |
| 消融：Wiener 两尺度，不加门 | 42.9 [32.3, 51.7] | 7 / 8 | 37.5 | 44.4 | 0.193 |
| 消融：Wiener 11/19 版 | 42.9 [25.7, 61.3] | 4 / 5 | 37.5 | 44.4 | 0.199 |
| Wiener，全局 PSF | 45.7 [32.5, 60.0] | 1 / 1 | 37.5 | 48.1 | 0.269 |
| NAFNet 预训练 | 40.0 [21.9, 60.7] | 1 / 3 | 25.0 | 44.4 | 0.404 |
| **方法 2** NAFNet 微调 3–60 px | 45.7 [30.0, 62.5] | 0 / 0 | 25.0 | 51.9 | 0.273 |
| 消融：NAFNet 微调 3–25 px | 48.6 [35.1, 63.3] | 1 / 0 | 25.0 | 55.6 | 0.265 |
| **motion_v2** | **60.0** [47.2, 75.0] | 6 / 1 | 50.0 | 63.0 | 0.135 |

\* / \*\* / \*\*\* = 相对不处理的精确 McNemar 检验，Holm 校正后 p < 0.05 / 0.01 / 0.001。val 上的 Holm 组是 7 个方法（每个长度、每组照片分别校正）：两个 Wiener 主行、全局 PSF、3 个 NAFNet、两个 `motion_v2`；上界和消融行没有星号（原始 p 值在 `results/val2_report_d16db38.md`）。↓ = 比不处理差。方括号 = 95% 置信区间（按车牌 bootstrap）。多 / 少 = 只有该方法读对 / 只有不处理读对的照片数。

- 自采照片上没有一个比较在校正后显著：方法 1 多 6 少 1，原始 McNemar p = 0.125，Holm 后 0.875。35 张只有 14 辆车，一张照片就是 2.9 个百分点。
- 自采照片上 `motion_v2` 和方法 1 读对的照片完全一样：`motion_v2` 有 29% 的照片选了 NAFNet 的输出，但 NAFNet 3–60 px 在自采照片上每张的对错都和不处理相同（多 0 少 0），所以选它不改变结果。方法 1 有 51% 的照片用了去模糊结果。

耗时（中位数，RTX 3090）：

| | 合成（UC3M-LP 裁剪图） | 自采照片裁剪图 |
|---|---|---|
| Wiener，两尺度 + 置信门 | 38–41 ms | 81 ms |
| NAFNet 微调 | 25 ms | 68 ms |
| motion_v2（两种都跑 + 两次 OCR） | 63–66 ms | 148 ms |
| Wiener，全局 PSF | — | 32 ms |

## 4. val 上的结论（test 之前写的，test 结论见第 0 节）

1. **合成模糊上，长模糊问题解决了**：NAFNet 用 3–60 px 训练后，40 px 从 25% 到 76%，60 px 从 6% 到 60%，比真实 PSF 的 Wiener 还高（62% / 52%），短模糊上也没有变差（5 px 83.9 vs 83.6）。
2. **两尺度估计让 Wiener 也能处理长模糊**：40 px 59% vs 11/19 版 34%，60 px 44% vs 6%，接近真实 PSF 的上界（62% / 52%）。
3. **置信门解决了短模糊被伤害的问题**：不加门时 5 px 掉到 68.9%，加门后 81.2%（不处理 83.3%）；在自采照片上，不加门 42.9%（多 7 少 8），加门 60.0%（多 6 少 1）。门几乎只保留"让 OCR 更有把握"的去模糊结果。
4. **微调必要**：GoPro 预训练权重在每个长度都比不处理差。
5. **合成上的提升还没有转移到自采照片**：NAFNet 3–60 px 在自采照片上一张都没改变。自采照片里能看到的提升来自 Wiener + 置信门，35 张太少，还不能下结论；test 有 60 张（15 辆车）。
6. **`motion_v2` 在合成上取了两者之长**（15、25 px 最好；40、60 px 低于单独的 NAFNet，因为置信度有时选了 Wiener 的结果），在自采照片上等于方法 1。

## 5. 还要做

- 标注：被标出的 12 张照片（4 张干净参考上 OCR 和标注不一致，8 张角点形状异常）都不在 test 里，不影响 test 结果；之后修正会改变 train / val 的数字。
- 和低光（Alex 的 `lowlight+blur` 夜间帧）串联的组合实验。
- 期末展示和报告（自采照片遮住后 3 位）。

## 6. 复现

```
# 方法 2：best.pth -> weights/nafnet_ft60.pth；11/19 版去掉 --blur-length 等参数（runs/nafnet_ft）
python scripts/train_nafnet.py --run-dir runs/nafnet_ft60 --blur-length 3 60 --blur-short 25 0.5 \
    --val-config configs/motion_long.yaml --epochs 60 --val-every 2
python scripts/train_nafnet.py --run-dir runs/nafnet_ft_enc4 --freeze-enc 4          # 消融（11/19）
# Wiener（train 上选，结果手动写进 *_long_compare.yaml）
python scripts/tune_wiener.py --config configs/motion_long.yaml --limit 300 --scales 1 2 --max-length 70
python scripts/tune_wiener.py --config configs/real_motion.yaml --scales 1 2 --max-length 70
# val
python scripts/run_experiment.py --config configs/motion_long_compare.yaml --run-dir results/val2_motion_synth_<commit>
python scripts/run_experiment.py --config configs/real_motion_long_compare.yaml --run-dir results/val2_motion_real_<commit>
python scripts/report_motion.py results/val2_motion_synth_<commit> results/val2_motion_real_<commit> \
    --main wiener_sel wiener_global nafnet_gopro nafnet_ft nafnet_ft60 motion_v2_ft motion_v2_ft60 \
    --bound wiener_oracle --out results/val2_report_<commit>
python docs/make_motion_figure.py results/val2_motion_synth_<commit> results/val2_motion_real_<commit> docs/motion_results.png
# test（只跑了一次，ac843c6）
python scripts/run_experiment.py --config configs/final_motion.yaml --split test --run-dir results/final_motion_synth_test
python scripts/run_experiment.py --config configs/final_motion_real.yaml --split test --run-dir results/final_motion_real_test
python scripts/report_motion.py results/final_motion_synth_test results/final_motion_real_test \
    --main wiener_sel nafnet_gopro nafnet_ft60 motion_v2_ft60 --bound wiener_oracle --out results/final_motion_report
python docs/make_motion_figure.py results/final_motion_synth_test results/final_motion_real_test docs/motion_results_test.png
```

11/19 的第一轮（`configs/motion_compare.yaml`、`configs/real_motion_compare.yaml`，长度 5/15/25 px）数字和上表的消融行完全一样（`results/val_motion_*_5a4cc3e`）。
