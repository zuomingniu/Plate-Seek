# Plate & Seek · 运动模糊、透视畸变与低光下的车牌识别

UCSD ECE253 (Fall 2026) 小组项目的共享代码。一条流水线，三类退化，一个固定的 OCR：

```
干净/真实车牌裁剪图 → (合成退化) → 预处理方法链 → 固定 OCR → 整牌准确率 / CER / 配对检验
```

| 退化 | 负责人 | 传统方法 (+ 我们的改进) | 学习方法 | 代码 |
|---|---|---|---|---|
| 运动模糊 | Kyna (Hoi-Lam Hui) | Wiener：真 PSF 上界 / 全局 PSF / **逐图 PSF 估计** | NAFNet (GoPro → 车牌微调) | `src/alpr/methods/motion.py` |
| 透视畸变 | Lexie (Yuxin Xie) | 标注角点上界 / **轮廓四边形角点** | **CNN 角点回归** | `src/alpr/methods/geometry.py` |
| 低光噪声 | Alex (Zuoming Niu) | gamma / CLAHE / **噪声感知 CLAHE** (GAT + NLM) | Zero-DCE++ | `src/alpr/methods/lowlight.py` |

粗体是 proposal 里的改进方法。所有方法都和 `none`（不预处理）在同一批图上配对比较。

---

## 1. 快速开始（Windows，约 10 分钟）

需要 **Python 3.10–3.12**（`python --version` 检查）。以下命令在 PowerShell 里执行；macOS/Linux 把 `.venv\Scripts\activate` 换成 `source .venv/bin/activate`。

```powershell
git clone https://github.com/zuomingniu/Plate-Seek.git
cd Plate-Seek
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                       # 让 `import alpr` 在任何目录可用

pytest -q                              # 约 5 秒，全部通过 (Zero-DCE 测试会 skip)
python scripts/demo.py                 # 无需数据集：生成车牌 → 三种退化 → 方法 → OCR
                                       # 结果图: results/demo/demo_grid.png
python scripts/setup.py openalpr       # 下载 OpenALPR (约 220 MB，只解压 endtoend/) 并生成裁剪图 + manifest
python scripts/run_experiment.py --config configs/sanity.yaml   # OCR 在干净图上的准确率
python scripts/setup.py check          # 看装了什么、准备了哪些数据
```

PowerShell 提示"禁止运行脚本"时先执行一次：`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。
第一次跑 OCR 会自动下载模型（几 MB）。

学习方法需要 PyTorch（CPU 版即可推理）：

```powershell
pip install -r requirements-ml.txt
python scripts/setup.py zerodce        # 官方 Zero-DCE++ 代码 + 权重 → third_party/
python scripts/demo.py --zero-dce
python scripts/setup.py nafnet         # 官方 NAFNet 代码 → third_party/ (权重见 weights/README.md)
```

---

## 2. 数据

**数据不进 git**（许可证 + 车牌号是隐私）。全部放在仓库里的 `data/`（已被 `.gitignore` 忽略）：

```
data/
  raw/openalpr-benchmarks/   setup.py openalpr 自动下载
  doi-10.21950-os5w4z.zip    UC3M-LP 浏览器下载的原始 zip (见下)
  openalpr_crops/  uc3m_crops/  own_crops/      裁剪后的车牌图
  manifests/       openalpr_crops.csv  uc3m_crops.csv  own_crops.csv   ← 实验只读这些
  own/raw/<日期>_<姓名>/     我们自己拍的原图 (只在 Drive)
  own/labels.csv             annotate.py 生成 (只在 Drive)
```

| 数据集 | 内容 | 怎么拿 |
|---|---|---|
| OpenALPR benchmark | 444 张真实车牌 + 文本：US 222 / EU 108 / BR 114；val 135 / test 309 | `python scripts/setup.py openalpr`（全自动，约 220 MB） |
| UC3M-LP (ODbL) | 1,975 张西班牙街景照片，保留标准单行牌后 2,498 块：train 1,620 / val 398 / test 480，其中夜间 343 块；每块车牌打码 2 个字符（`*`），评分时自动对齐跳过 | 网站拦脚本，需在浏览器打开 https://doi.org/10.21950/OS5W4Z 填表下载一次（4.5 GB zip），放进 `data/` 任意位置，运行 `python scripts/setup.py uc3m`（直接读 zip，不用解压，约 3 分钟）。组员也可以直接从 Drive 复制 `data/uc3m_crops/` 和 `data/manifests/uc3m_crops.csv`（约 40 MB） |
| 自采数据 | 加州车牌，真实模糊/斜视/低光 | 原图传 Drive → `python scripts/annotate.py --images data/own/raw/<文件夹> --csv data/own/labels.csv` → `python scripts/prepare_own.py` |

数据想放在别的盘：`setx ALPR_DATA_ROOT D:\datasets\alpr`（重开终端生效），所有脚本都会用它。

Manifest 列：`image_id, path, plate_text, plate_id, split, source, artifact, severity, corners`
（corners = `x1 y1 ... x4 y4`，顺序 左上 右上 右下 左下；`source` ∈ openalpr_us/eu/br, uc3m, own）。
自采数据按 **plate_id** 划分 train/val/test，同一辆车不会跨集合。

合成实验默认用 OpenALPR 全部 + UC3M-LP 白天车牌作为干净原图（val 共 476 块）；UC3M-LP 夜间车牌只用于真实低光实验。OCR 在干净 val 上的基线：OpenALPR 90.4%，UC3M-LP 白天 81.5% / 夜间 78.9%。

**去标识化规则（必须遵守）**：原图、`labels.csv`、自采裁剪图只放 Drive；报告和幻灯片里的车牌图要打码；GitHub 上只有代码和汇总表格。

---

## 3. 跑实验

| 配置 | 内容 | 负责人 |
|---|---|---|
| `configs/sanity.yaml` | 干净图上的 OCR 准确率（冻结识别器前先跑） | 共同 |
| `configs/motion.yaml` / `real_motion.yaml` | 模糊长度 3–25 px × 随机角度；真实模糊图 | Kyna |
| `configs/geometry.yaml` / `real_geometry.yaml` | yaw 0–60°；UC3M-LP + 自采斜视 | Lexie |
| `configs/lowlight.yaml` / `real_lowlight.yaml` | 曝光 1.0–0.03 + Poisson-Gaussian 噪声；UC3M 夜间 + 自采低光 | Alex |
| `configs/combined.yaml` | 三种退化叠加，比较 6 种恢复顺序 | 共同 |

```powershell
python scripts/run_experiment.py --config configs/lowlight.yaml --limit 30      # 快速试跑
python scripts/run_experiment.py --config configs/lowlight.yaml                 # 完整 val
python scripts/run_experiment.py --config configs/lowlight.yaml --set methods.clahe.0.params.clip_limit=3
python scripts/run_experiment.py --config configs/sanity.yaml --manifest manifests/uc3m_crops.csv
python scripts/summarize.py results/lowlight_synthetic/<run>/results.csv --tests
python scripts/run_experiment.py --config configs/lowlight.yaml --split test    # 只在参数锁定后跑一次
```

每次运行输出到 `results/<experiment>/<时间>_<commit>/`：

- `results.csv`：每张图 × 条件 × 方法一行，含 pred、exact、cer、runtime_ms、psnr/ssim、corner_err、failed
- `summary.csv`：准确率（按 plate_id 的 cluster bootstrap 95% CI）、CER、运行时间、角点误差、失败率
- `tests_vs_none.csv`：相对 `none` 的精确 McNemar（准确率）和 Wilcoxon（CER）p 值
- `config_resolved.yaml`、`env.json`：复现所需的配置和环境

配置用 `extends:` 继承 `common.yaml`；子配置里的 `methods` 会**合并**到父配置（想去掉父配置的方法就直接继承 `common.yaml`）。

---

## 4. 加自己的方法（只改自己的文件）

方法就是一个注册过的函数：RGB uint8 进，RGB uint8 出。

```python
# src/alpr/methods/lowlight.py
@register("lowlight.my_method")
def my_method(image, aux, strength=1.0, **_):
    # image: RGB uint8 车牌裁剪图
    # aux:   aux["source"] 永远有；aux["psf"] / aux["corners"] 只有配置写了 oracle 才有
    #        可写回: aux["pred_corners"], aux["failed"], 任何调试量
    return out
```

然后在配置的 `methods:` 下加一行：`my_method: [{name: lowlight.my_method, params: {strength: 0.8}}]`。
方法可以串联：`[{name: motion.wiener, ...}, {name: lowlight.clahe}]`。

各自的 TODO（函数里写了 proposal 对应的做法）：

| 谁 | 函数 | 完成后 |
|---|---|---|
| Kyna | `motion.estimate_motion_psf` → `motion.wiener_blind`；`motion.nafnet` | 打开 `motion.yaml` 里被注释的两行；删掉 `tests/test_degrade_methods.py::test_registry_and_stubs` 里对应的 stub 检查 |
| Lexie | `geometry.find_quad_contours` → `geometry.contour_corners`；`geometry.predict_corners_cnn` → `geometry.cnn_corners`（训练脚本另加 `scripts/train_corners.py`） | 同上，`geometry.yaml` |
| Alex | `lowlight.noise_aware_clahe` 已实现；剩 Zero-DCE++ 零参考微调 | 在 val 上调 `strength, c0, k, dark_thresh` |

生成训练对（NAFNet 微调、角点 CNN）：`python scripts/make_synthetic.py --config configs/motion.yaml --out data/synthetic/motion --split train`。

---

## 5. 公平比较的规则

- OCR 冻结：`fast-plate-ocr` 的 `cct-s-v2-global-model`，CPU。不针对任何方法换模型。
- 只在 `val` 上调参；`test` 只在配置锁定后跑一次。
- 方法不能读真值文本。真 PSF / 真角点只能通过配置里的 `oracle:` 给，结果标为上界。
- 同一张表里：同一 seed、同一 manifest、同一 OCR。运行时间只在同一台机器上比较。
- 报告里引用的每个数字都要有对应的已提交配置。

## 6. 协作

- `main` 永远能跑。分支 `feat/<名字>-<主题>`，PR 合并，至少一人看过。提交前跑 `pytest -q`。
- 任务用 GitHub Issues（也作为个人贡献记录）。
- 第一次所有人都装好后，固定一次版本：`pip freeze > requirements.lock.txt` 并提交。

## 7. 目录

```
configs/     common.yaml + 每个退化一个 (+ real_*) + combined.yaml + sanity.yaml
src/alpr/    config, data, degrade, registry, ocr, metrics, pipeline, summary, stats, methods/
scripts/     setup (下载/检查), run_experiment, summarize, demo, prepare_openalpr/uc3m/own, annotate, make_synthetic
tests/       pytest，全部用生成的车牌，不需要数据集
data/ results/ weights/ third_party/    git 忽略
```
