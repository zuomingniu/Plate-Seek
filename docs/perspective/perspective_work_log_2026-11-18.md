# ECE 253 ALPR 项目工作日志：Perspective Distortion

**更新日期：2026-11-18**
**负责模块：Perspective distortion / geometric rectification**
**当前阶段：中期答辩前 preliminary results**

## 1. 工作目标与实验原则

本模块研究车牌在斜视角拍摄下产生的 projective distortion，以及几何预处理是否能够改善固定 OCR 的识别表现。Proposal 中的主要经典方法是 affine rectification 和 full projective homography；人工四角作为受控主实验，自动角点估计作为后续 end-to-end extension。

实验中始终遵循以下原则：

- OCR 模型保持冻结，避免把识别器训练变化误认为预处理效果。
- 同一车辆的图像不能跨 train/validation/test，避免 identity leakage。
- 原图、人工标注和真实 plate text 分开保存；完整车牌文本保存在 `private/`，不进入公开仓库。
- Exact plate accuracy 和 CER 是主要指标，mean confidence 只作为辅助诊断。
- 保存 baseline、几何校正、learned 校正和逐图结果，保证失败案例可以回溯。
- 不仅报告总体平均值，还检查 severity、vehicle identity 和特殊字体造成的影响。

## 2. 数据采集与数据库组织

### 2.1 数据采集设计

- 通过已同意参与的实验对象采集真实车牌照片，解决了伦理和授权问题。
- 使用手机 `1x` 拍摄，保留原始分辨率；不在采集阶段直接裁掉车牌周围环境。
- 同一辆车允许拍摄数量不同，不强制每辆车固定12张；重点覆盖正视、中等倾斜和高倾斜视角。
- 按车辆编号组织数据：`V001`、`V002`……；同一车辆的图像编号为 `V003_01`、`V003_02` 等。
- 需要依据 EXIF orientation 生成方向正确的 canonical image，原始图仍保留不变。

### 2.2 当前数据规模

- 车辆身份：`V001–V016`，共16辆。
- 已完成四角标注的真实图像：73张。
- Perspective severity 分组：25张 relative-low、24张 relative-mid、24张 relative-high。
- 每辆车拍摄数量不同，但所有图像通过 `vehicle_id` 与车辆、州信息和 ground truth 关联。

### 2.3 表格职责划分

- `Vehicles`：车辆级信息，只记录车辆编号和车辆层面的备注。
- `Plates`：车牌级信息，包括 `plate_id`、`vehicle_id`、州/地区、车牌样式、是否有框等。
- `Images`：图像级信息，包括 `image_id`、文件路径和拍摄条件。
- `corners.csv`：图像级四角标注。
- `private/plate_text.csv`：车辆级真实车牌文本，即 OCR ground truth。

这一结构避免把车辆信息、车牌信息、图像信息和后续模型输出混在同一张表中。

## 3. 四角标注与质量控制

### 3.1 标注定义

- 四角顺序固定为 `TL → TR → BR → BL`。
- 当车牌存在外框时，标注可见的实体车牌外边界，而不是字符区域，也不是装饰框最外沿。
- 标注基于方向已规范化的 canonical image，坐标不对应未旋转的手机原图。

### 3.2 本地标注工具

建立了 OpenCV 本地交互式四角标注流程，并处理了以下现实问题：

- 大图超出屏幕时自动缩放显示，但保存坐标仍映射回原图尺寸。
- 支持从指定车辆编号重新开始，例如从 `V003` 开始。
- 支持车辆图像数量不一致。
- 可逐张保存、撤销和退出，不需要一次完成全部数据。
- CSV 中只保留必要的角点和 annotator 字段，删除与当前任务无关的训练后字段。

### 3.3 标注验证

使用独立验证脚本检查：

- 原图数量与 CSV 行数一致。
- 每个 `image_id` 唯一且可找到对应文件。
- 四角坐标均为有限值并处于图像范围内。
- 四边形顺序、凸性和面积有效。
- 自动生成 overlay 供人工复核。

最终验证结果：

- Original images：73
- Matched image/CSV rows：73
- PASS：73
- WARN：0
- ERROR：0

## 4. Ground truth 与 `0/O` 审计

将 `private/plate_text.csv` 与 `collection_template_v2.xlsx` 的 `02Plates` 州信息通过 `vehicle_id` 连接，进行州规则辅助的 `0/O` 检查。

主要发现：

- `V002` 的 California 普通牌字符结构原为 `NANANNN`，第3位被写成数字 `0`；结合图像和 California `NAAANNN` 格式，确认应为字母 `O`，随后已修正。
- `V001`、`V009`、`V010`、`V013` 的 `0` 位于合法数字位置。
- `V011` 为 Kansas 特殊字体/个性化组合，仅根据格式无法把 `O` 自动改为 `0`，因此保留人工判断。
- 审计报告刷新后，不再存在高概率 transcription error。

这一过程说明 OCR ground truth 也需要验证；错误标签会把正确 OCR 输出计为模型错误。

## 5. 经典 Homography 方法

### 5.1 第一版实现

第一版流程为：人工四角 → axis-aligned bounding-box baseline / projective homography → 固定 OCR。

最初的24张可视化测试结果：

- Baseline：24/24 exact，CER 0。
- Homography：24/24 exact，CER 0。
- Mean confidence：baseline 0.999233，homography 0.998989，平均下降约0.000244。

这不是准确率失败，而是 ceiling effect：固定 OCR 对这批样本已经足够稳健，无法从 Exact/CER 观察改善。

### 5.2 对第一版的代码审查

发现下降可能受到实现细节影响：

1. 输出宽高由倾斜图像上的边长决定，严重透视时可能生成接近方形的结果，而美国车牌物理比例约为2:1。
2. Homography 中位像素面积约为 baseline 的71.3%，图像高度明显降低。
3. 代码固定使用 bicubic，但 proposal 规定 bilinear 为默认、bicubic 为 ablation。
4. 图像经历 warp、JPEG编码、JPEG解码和 OCR 内部 resize，多次插值会损失字符边缘。
5. 固定 OCR 的实际输入是 `128×64`，且 `keep_aspect_ratio=False`。

### 5.3 Classical V2

建立独立 V2，不覆盖第一版结果：

- 固定输出 `128×64`，目标比例2:1。
- 默认 bilinear interpolation。
- OCR crop 保存为 lossless PNG。
- 原图直接 warp 到目标尺寸，避免中间低分辨率结果再次缩放。
- 原始结果保留在 `perspective_preliminary`，V2 单独保存在 `perspective_v2`。

3张 low/mid/high pilot 中，V2 三张 confidence 均上升。随后运行全部73张：

| 条件 | Exact | CER | Mean confidence |
|---|---:|---:|---:|
| PNG baseline（V2 protocol） | 72/73 | 0.002740 | 0.993956 |
| Homography V2 | 70/73 | 0.019178 | 0.991713 |

所有额外错误都集中在 `V011`。排除 `V011` 后，两组均为68/68 exact；V2 confidence 为0.999234，高于 baseline 的0.999023，平均提高约0.000211。

因此，V2 并非整体失效；汇总指标的负向变化主要由单一特殊字体 plate identity 驱动。

## 6. Learning-based 方法

### 6.1 环境与方法选择

现有 `torch-env` 中已有 PyTorch 2.14 CPU 和 torchvision，补充安装了 Kornia 0.8.2 与 OpenCV 5.1。

选择的 preliminary learned method 是：

`loose plate crop → lightweight CNN → 4 corners / 8 coordinates → homography → 128×64 → frozen OCR`

没有直接使用 IHN，因为 IHN/HomographyNet 原始设置主要估计图像对之间的相对 homography；当前任务是单张车牌到 canonical rectangle，更适合角点回归加可微/确定性 warp。

### 6.2 Synthetic 数据

以人工 homography 得到的正视车牌为 canonical source，随机生成带已知四角的透视输入。所有生成数据均保存在 `private/ml_rectifier/`。

车辆级划分：

- Train：V001–V010
- Validation：V011–V012
- Test：V013–V016

小规模 pilot 数据：

- Train：176
- Validation：22
- Test：36
- 总计：234

### 6.3 网络结构调试

首版 Tiny CNN 使用 `AdaptiveAvgPool(1×1)`。虽然训练 loss 下降，但可视化发现预测红框几乎总是固定平均矩形。原因是1×1 global pooling 删除了角点位置所需的空间信息。

随后将模型改为保留 `3×5` 空间特征，再通过全连接层回归8个归一化坐标。

| 模型 | Validation corner MAE | Held-out synthetic test MAE | Test p95 |
|---|---:|---:|---:|
| 首版 global-pooling model | 10.96 px | 11.38 px | 19.05 px |
| Spatial model | **5.86 px** | **6.09 px** | **11.01 px** |

可视化确认修正后的预测框能够随透视变化，而不是只输出平均框。这是一次有价值的 architecture debugging 结果。

## 7. 真实图三路公平 OCR 对比

### 7.1 实验协议

三种方法均从同一张原图产生严格相同的 `128×64` RGB、bilinear、lossless PNG 输入，并送入同一固定 OCR：

1. **Resize-only baseline**：人工四角的轴对齐外接矩形，仅裁剪并 resize。
2. **GT-corner homography**：人工四角直接从原图 warp。
3. **Learned homography**：网络在20% padding 的 loose crop 上预测角点，将预测坐标映射回原图，再从原图直接 warp。

当前 learned 实验属于 **GT-box-conditioned learned rectification**，因为 loose crop 仍由人工 plate box 构造；它还不是完整自动检测管线。

### 7.2 真实角点结果

- 全部73张平均 corner MAE：21.85 px。
- 全部73张 normalized MAE：0.0988（约为 plate bbox 对角线的9.9%）。
- 无效预测四边形：0。
- 严格 held-out vehicles `V013–V016`（18张）corner MAE：12.50 px，normalized MAE：0.1008。

Synthetic test 的6.09 px与真实 held-out 的12.50 px之间存在明显 synthetic-to-real domain gap。

### 7.3 固定 OCR 总体结果

| 方法 | Exact | CER | Mean confidence |
|---|---:|---:|---:|
| Resize-only baseline | 71/73 | 0.010959 | 0.992954 |
| GT-corner homography | 68/73 | 0.030137 | 0.991973 |
| Learned homography | **71/73** | **0.008219** | **0.993551** |

Learned homography 与 baseline 的 Exact 持平，但 CER 更低、mean confidence 更高。GT homography 的 OCR 结果反而最差，说明几何上更“正确”的图像不一定最符合固定 OCR 的训练分布。

### 7.4 排除特殊字体 V011

| 方法 | Exact | CER | Mean confidence |
|---|---:|---:|---:|
| Resize-only baseline | 68/68 | 0 | 0.999147 |
| GT-corner homography | 68/68 | 0 | 0.998755 |
| Learned homography | 68/68 | 0 | **0.999461** |

所有识别错误都来自 `V011`。因此报告总体结果时必须同时提供包含和排除 V011 的 sensitivity analysis，避免把单一特殊字体问题误判为透视方法的普遍表现。

### 7.5 按失真程度

| Severity | Baseline Exact | GT Homography Exact | Learned Exact |
|---|---:|---:|---:|
| Relative-low | 24/25 | 23/25 | 24/25 |
| Relative-mid | 23/24 | 23/24 | **24/24** |
| Relative-high | **24/24** | 22/24 | 23/24 |

Learned 方法在 mid 组最有优势，但 high 组没有超过 resize-only baseline。固定 OCR 对严重斜视但字符仍清晰的 baseline 具有很强鲁棒性。

### 7.6 严格 held-out vehicles 的 OCR

在未用于 synthetic training 的 `V013–V016` 共18张真实图上：

| 方法 | Exact | CER | Mean confidence |
|---|---:|---:|---:|
| Resize-only baseline | 18/18 | 0 | 0.999576 |
| GT-corner homography | 18/18 | 0 | 0.999460 |
| Learned homography | 18/18 | 0 | **0.999630** |

该子集仍存在 OCR ceiling effect，但 learned 方法没有降低准确率，并取得最高平均 confidence。

## 8. 值得在报告或答辩中 Highlight 的发现

### 8.1 预处理不保证改善识别

Homography 可以让车牌在视觉上更正，但插值、输出尺寸、字符比例变化和 OCR 训练分布不匹配，可能抵消几何校正的收益。这与项目“何时 preprocessing 有效、无效或有害”的核心问题直接一致。

### 8.2 几何指标与任务指标必须同时报告

Learned 方法在真实图上的 corner MAE 仍较高，却能达到与 baseline 相同的 Exact，并获得更低 CER。相反，使用人工四角的 GT homography 在 V011 上表现更差。这表明：

- OCR 正确不等于角点预测准确。
- 角点更准确也不保证固定 OCR 更喜欢该图像。
- 仅使用 OCR accuracy 可能掩盖 learned model 的几何缺陷。

### 8.3 单一 plate identity 可以主导总体结论

所有 OCR 错误都集中在 Kansas 特殊字体 `V011`，主要涉及 `O/0` 类字符混淆。如果不做 per-vehicle 分析，容易错误地认为某种透视方法整体较差。

### 8.4 可视化验证发现了纯数值训练未暴露的模型缺陷

首版网络 loss 正常下降，但 global pooling 使模型只能输出平均框。通过红/绿四角 overlay 才发现该问题。保留空间特征后，synthetic held-out MAE 从11.38 px降至6.09 px。

### 8.5 公平比较要求控制完整预处理链

固定输出尺寸、相同插值、无损格式和相同 OCR 是必要条件。第一版 confidence 下降的一部分来自不一致输出比例、多次 resize 和 JPEG 编码，而不完全是 homography 本身。

## 9. 当前成果定位

目前已经建立了可重复运行的完整 preliminary pipeline：

`真实数据 → EXIF规范化 → 四角标注 → 标注验证 → classical rectification → frozen OCR → synthetic learned training → real learned inference → 三路公平对比`

当前可以合理声称：

- 73张真实图的人工角点数据已通过完整性与几何验证。
- Classical homography 已完成实现、诊断和 V2 修正。
- Learning-based 角点回归已完成 synthetic proof of concept。
- 在严格同尺寸 OCR 对比中，learned 方法与 baseline Exact 持平，并取得更低 CER。
- 真实角点误差说明 learned 方法尚未解决 domain gap，因此结果应标记为 preliminary，而不是最终模型。

## 10. 局限与未完成工作

- 数据只有16个 plate identities、73张图，统计能力有限。
- 同一车牌的多张图不是独立身份样本，不能把73张完全当作73个独立对象。
- Learned 方法目前主要用 synthetic perspective 数据训练，尚未用真实四角进行正式 fine-tuning。
- 输入仍是 GT-box-conditioned loose crop，尚未接入真实 detector 输出。
- Proposal 中的 affine baseline 尚未形成与 homography 同规格的完整实验。
- Margin、bilinear/bicubic、target size仍可做系统 ablation。
- V011 的字符格式/特殊字体问题需要作为 separate failure case，而不是通过隐式 post-processing 掩盖。
- 目前没有按 vehicle identity 计算 bootstrap confidence interval 或显著性检验。

## 11. 下一步计划

1. 使用真实四角数据 fine-tune spatial corner regressor：train V001–V010、validation V011–V012、test V013–V016；使用较小学习率并保持 vehicle split。
2. 增强 synthetic domain randomization：真实停车场背景、颜色变化、边框、阴影、反光、模糊和更广的透视范围。
3. 重新运行真实三路对比，目标是降低 held-out real corner nMAE，而不仅是保持 OCR exact。
4. 添加 affine rectification，形成 proposal 原定的 baseline / affine / full homography 比较。
5. 对 margin、插值方法和输出尺寸做受控 ablation。
6. 以 vehicle identity 为统计单元生成 bootstrap confidence intervals。
7. 最后再接入检测器，形成 detector-conditioned end-to-end pipeline。

## 12. 可直接用于英文报告的结果表述

> We constructed and validated a consent-based real-world perspective dataset containing 73 images from 16 plate identities. All four-corner annotations passed automated geometric checks. Under an equal-size evaluation protocol, each method produced a lossless 128×64 input for the same frozen OCR model. The resize-only baseline and learned homography both achieved 71/73 exact recognition, while the learned method reduced CER from 0.01096 to 0.00822 and increased mean OCR confidence from 0.99295 to 0.99355. The ground-truth-corner homography achieved 68/73, with all additional failures concentrated in one Kansas personalized plate with an unusual font. Excluding this identity, all methods achieved 68/68 exact recognition. These findings show that geometric correctness alone does not guarantee improved OCR performance and that plate-specific typography can dominate aggregate results.

> A lightweight CNN corner regressor was trained on vehicle-separated synthetic perspective data. Preserving a 3×5 spatial feature map, rather than applying global 1×1 pooling, reduced held-out synthetic corner MAE from 11.38 px to 6.09 px. On held-out real vehicles, the model achieved 12.50 px corner MAE and 18/18 exact OCR recognition after learned rectification, indicating promising task-level robustness but a remaining synthetic-to-real geometric domain gap.

## 13. 主要产物

### 标注与验证

- `annotations/corners.csv`
- `tools/validate_corners.py`
- `results/corner_validation/`

### 经典方法

- `tools/rectify_plates.py`
- `tools/rectify_plates_v2.py`
- `tools/evaluate_ocr_v2.py`
- `results/perspective_preliminary/`
- `results/perspective_v2/`

### Ground truth 审计

- `tools/audit_plate_zero_o.py`
- `private/results/plate_text_zero_o_audit.csv`

### Learning-based 方法

- `tools/generate_synthetic_rectifier_data.py`
- `tools/train_corner_regressor.py`
- `tools/visualize_corner_regressor.py`
- `tools/generate_real_three_way_rectification.py`
- `tools/evaluate_real_three_way_ocr.py`
- `tools/visualize_real_three_way.py`
- `private/ml_rectifier/`

### 最终三路对比

- `private/results/ocr_real_three_way.csv`
- `private/results/ocr_real_three_way_summary.csv`
- `private/ml_rectifier/real_three_way/comparisons/`
