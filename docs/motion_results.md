# 运动模糊部分（Kyna）：方法与 val 结果

当前只有 **val** 结果，test 还没跑（设置锁定后跑一次）。合成模糊 25 px 时，微调 NAFNet 把整牌准确率从 49% 提到 70%，用倒谱估计 PSF 的 Wiener 提到 62%（都显著）；自采模糊照片（35 张）上各方法和不处理没有显著差别。
只有汇总数字（不含车牌号），逐图结果在 `results/`（git 忽略）。

![results](motion_results.png)

## 1. 方法

| 角色 | 方法 | 做法 | 参数 |
|---|---|---|---|
| 基线 | 不处理 | — | — |
| 上界 | Wiener，真实 PSF | Proposal 式 (3)，线性光域逐通道，`oracle: [psf]`，只用于合成模糊 | K = 0.01（train） |
| **方法 1** · 传统 | Wiener，估计 PSF（盲） | 亮度倒谱（Welch 平均）找负峰 → 长度、角度；峰不够深（`min_depth`）就不处理 | 合成 K 0.01、min_depth 4；真实 K 0.03、min_depth 5（train） |
| 对照 · 传统 | Wiener，全局 PSF | 所有图用同一个 PSF，网格搜索 | 长度 5、角度 90°、K 0.1（真实照片 train） |
| 常用 · 学习 | NAFNet 预训练 | 官方 GoPro width-32 权重 | — |
| **方法 2** · 学习改进 | NAFNet 微调 | 从 GoPro 权重开始，冻结输入卷积和前 2 个编码阶段；合成"模糊–清晰"对：UC3M-LP 白天 train + 自采干净参考 train（每轮占 25%），PSF 长度 U(3, 25) px、角度 U(0°, 180°)，加 Poisson-Gaussian 噪声；PSNR 损失，30 轮 | 轮数由合成 val 准确率选（第 10 轮） |
| 消融 | NAFNet 微调，冻结 4 个编码阶段 | 同上，只训练后面的层 | val：合成 67.8%（冻结 2 个：77.8%），不进主对比 |

权重：`weights/nafnet_ft.pth`（共享 Drive `weights/` 里有），来源见 `weights/README.md`。

## 2. 数据怎么用

- **train**：微调 NAFNet；用 `scripts/tune_wiener.py` 搜索 Wiener 的 K、`min_depth`、全局 PSF（合成：UC3M-LP 白天 train 400 张；真实：自采模糊照片 train 146 张）。
- **val**：选 NAFNet 的轮数，并报告下面的结果。轮数和结果用的是同一个合成 val，所以 NAFNet 微调的合成数字略偏乐观（第 10 轮 77.8%，最后一轮 77.1%）。
- **test**：没碰过。合成 test（UC3M-LP 白天 test 424 块）和自采 test（60 张模糊照片，15 辆车）在设置锁定后各跑一次。
- 自采数据按车辆划分（每人分别抽，固定种子），同一辆车的照片不跨集合。val 是 14 辆车的 35 张（`blur` 8、`blur+perspective` 27）。Alex 的夜间 `lowlight+blur` 帧还没加入。

## 3. val 结果（整牌准确率 %）

合成运动模糊（UC3M-LP 白天 val，每个长度 341 块；模糊后加正常曝光的传感器噪声，`configs/motion_compare.yaml`）：

| 方法 | 5 px | 15 px | 25 px |
|---|---|---|---|
| 不处理 | 83.3 | 66.0 | 49.0 |
| Wiener，真实 PSF（上界） | 81.5 | 77.1 *** | 71.0 *** |
| **方法 1** Wiener，估计 PSF | 77.7 ↓*** | 73.6 *** | 61.9 *** |
| NAFNet 预训练 | 68.3 ↓*** | 56.3 ↓*** | 43.4 ↓* |
| **方法 2** NAFNet 微调 | 83.6 | **79.5** *** | **70.4** *** |

自采模糊照片（val 35 张，`configs/real_motion_compare.yaml`）：

| 方法 | 全部 (35) | `blur` (8) | `blur+perspective` (27) | CER |
|---|---|---|---|---|
| 不处理 | 45.7 [30.0, 62.5] | 25.0 | 51.9 | 0.282 |
| **方法 1** Wiener，估计 PSF | 42.9 [25.7, 61.3] | 37.5 | 44.4 | 0.199 |
| Wiener，全局 PSF | 45.7 [32.5, 60.0] | 37.5 | 48.1 | 0.269 |
| NAFNet 预训练 | 40.0 [21.9, 60.7] | 25.0 | 44.4 | 0.404 |
| **方法 2** NAFNet 微调 | **48.6** [35.1, 63.3] | 25.0 | **55.6** | 0.265 |

\* / \*\* / \*\*\* = 相对不处理的精确 McNemar 检验 p < 0.05 / 0.01 / 0.001，**未做多重比较校正**（锁定后的 test 报告会做 Holm 校正）；↓ = 比不处理差。方括号 = 95% 置信区间（按车牌 bootstrap）。自采照片上没有一个比较显著（McNemar p ≥ 0.6）。

耗时（中位数，RTX 3090）：自采照片的车牌裁剪图上，全局 PSF Wiener 30 ms，估计 PSF Wiener 62 ms，NAFNet 68 ms；较小的 UC3M-LP 裁剪图上分别约 18 ms（估计 PSF）和 25 ms（NAFNet）。

## 4. 结论（暂定，只基于 val）

1. **合成模糊上两种方法都有效**：15 和 25 px 时微调 NAFNet 和估计 PSF 的 Wiener 都显著好于不处理；微调 NAFNet 在 25 px 时接近真实 PSF 的上界（70.4 vs 71.0）。
2. **微调是必要的**：GoPro 预训练权重在每个长度都比不处理差（5 px 时 −15 个百分点）；微调后 5 px 不再变差。
3. **估计 PSF 在短模糊上会伤害识别**：5 px 时 77.7 vs 83.3。倒谱在 5 px 时只有约 20% 的图估对 PSF（train，误差 2 px / 10° 内），15–25 px 时 80–90%。
4. **超出训练范围就失效**：在 120 块 val 车牌上扫描长度，40 px 时微调 NAFNet 只有 23%（不处理 22%），真实 PSF 的 Wiener 还有 64%；估计 PSF 的搜索范围到 40 px 为止。
5. **自采照片上还看不出差别**：35 张只有 14 辆车，一张照片就是 2.9 个百分点。事后看，按 OCR 置信度在"不处理"和"估计 PSF 的 Wiener"之间逐张挑选，35 张里读对 20 张（不处理 16 张，多 4 少 0，p = 0.125）；这个规则是看过 val 之后才想到的，下一轮会事先写进配置再检验。

## 5. 期末前要做

- NAFNet 用更长的模糊（到 60 px）重训，长度 40 / 60 px 一起评估。
- 估计 PSF 支持长模糊（两个尺度的倒谱），并加上按 OCR 置信度决定要不要用去模糊结果。
- 锁定设置，写 `configs/final_motion*.yaml`，test 跑一次，Holm 校正。
- 和低光（Alex 的 `lowlight+blur` 夜间帧）串联的组合实验。

## 6. 复现

```
python scripts/train_nafnet.py --run-dir runs/nafnet_ft                    # 方法 2，best.pth -> weights/nafnet_ft.pth
python scripts/train_nafnet.py --run-dir runs/nafnet_ft_enc4 --freeze-enc 4   # 消融
python scripts/tune_wiener.py --config configs/motion.yaml        # train，结果手动写进 *_compare.yaml
python scripts/tune_wiener.py --config configs/real_motion.yaml
python scripts/run_experiment.py --config configs/motion_compare.yaml --run-dir results/val_motion_synth_<commit>
python scripts/run_experiment.py --config configs/real_motion_compare.yaml --run-dir results/val_motion_real_<commit>
python docs/make_motion_figure.py results/val_motion_synth_<commit> results/val_motion_real_<commit> docs/motion_results.png
```

长度扫描（40 / 60 px）来自 `notebooks/motion_nafnet_results.ipynb` 第 4 节。
