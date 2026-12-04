# Plate & Seek · 运动模糊、透视畸变与低光下的车牌识别

UCSD ECE253 (Fall 2026) 小组项目的共享代码。一条流水线，三类退化，一个固定的 OCR：

```
车牌裁剪图（干净图 + 合成退化，或真实退化照片）→ 预处理方法 → 固定 OCR → 整牌准确率 / CER / 配对检验
```

| 退化 | 负责人 | 代码 | 状态（12/1） |
|---|---|---|---|
| 运动模糊 | Kyna (Hoi-Lam Hui) | `src/alpr/methods/motion.py`，合成退化加在 `src/alpr/degrade.py` | 完成，test 已锁定：[`docs/motion_results.md`](docs/motion_results.md)（Wiener 两尺度估计 + 置信门、NAFNet 3–60 px 微调） |
| 透视畸变 | Yuxin Xie | 独立脚本 `scripts/perspective/`，说明 [`docs/perspective/`](docs/perspective/README.md)；共享流水线里的透视退化和角点校正在 `src/alpr/degrade.py`、`src/alpr/methods/geometry.py` | 自采 73 张已有结果；UC3M-LP 合成偏航角扫描和传统方法进行中 |
| 低光噪声 | Alex (Zuoming Niu) | `src/alpr/methods/lowlight.py` | 完成，test 已锁定：[`docs/lowlight_results.md`](docs/lowlight_results.md)（含 12/1 的 val 敏感性） |
| 组合 | 全组 | `configs/final_mix*.yaml`（低光 + 模糊，Kyna），`configs/final_three.yaml`（三种退化，合成，Alex） | 三种退化 test 已跑：[`docs/combined_results.md`](docs/combined_results.md)；低光 + 模糊 test 待跑 |

共用部分（流水线、OCR、评分、统计检验、数据准备、自采数据工具）由 Alex 维护，改动走 PR。

**现在是期末阶段**：12/5 汇报，12/11 交报告。任务和截止日期见[协作文档](https://claude.ai/artifact/39RTbnCqSSqoHWajia4xZE)；自采数据怎么下载、怎么用，见 Drive 里的「0 数据说明」。

---

## 1. 安装（Windows，约 10 分钟）

推荐用 Anaconda。打开 **Anaconda Prompt**：

```
git clone https://github.com/zuomingniu/Plate-Seek.git
cd Plate-Seek
conda create -n alpr python=3.11 -y
conda activate alpr
pip install -r requirements.txt
pip install -e .                       # 让 `import alpr` 在任何目录可用，改代码后不用重装

pytest -q                              # 全部通过（没装 torch / Zero-DCE++ 时那两项会 skip）
python scripts/demo.py                 # 不需要数据：生成一张车牌 → 变暗 → 低光方法 → OCR
                                       # 结果图: results/demo/demo_grid.png
python scripts/setup.py check          # 看装了什么、准备了哪些数据
```

以后每次打开终端先运行 `conda activate alpr` 并 `cd` 到仓库目录。
不用 Anaconda 也可以：`python -m venv .venv`，然后 `.venv\Scripts\activate`，其余相同。

Zero-DCE++（需要 PyTorch，CPU 版即可）：

```
pip install -r requirements-ml.txt
python scripts/setup.py zerodce        # 官方代码 + 权重 → third_party/
python scripts/demo.py --zero-dce
```

---

## 2. 自采数据（先做这一步）

### 2.1 为什么要拍、用在哪

公开数据集里没有"同一辆美国车在清晰、模糊、斜视、低光下各拍一次"的照片。我们自己拍的数据有两个用途：

1. **真实测试**：合成退化只是模拟，最终要在真实模糊、真实斜视、真实夜间照片上验证方法。
2. **少量适配**：按车辆划出的 train 部分，可用于调参或微调学习方法。

每辆车先拍一张**干净参考图**。它给出这辆车的车牌号（标准答案），其余退化照片沿用这个车牌号，所以退化照片本身看不清也没关系。

### 2.2 拍多少

白天按 11/2 定的计划拍照片；Alex 的夜间部分（11/9 改）用运动相机录视频、再由工具自动截帧，见 2.10。按车辆 60/20/20 划分 train/val/test（同一辆车的所有图在同一个集合里）。

| 谁 | 场次 | 车辆 | 每辆车拍什么 | 合计 |
|---|---|---|---|---|
| Kyna | 白天 | 约 100 | 干净参考 1 + 斜视、模糊、模糊+斜视 | 约 375 张：参考 100、斜视 125、模糊 125、模糊+斜视 25 |
| Yuxin Xie | 白天 | 约 100 | 同上 | 约 375 张：参考 100、斜视 125、模糊 125、模糊+斜视 25 |
| Alex | 夜间（录视频） | 约 150 | 每块车牌最多 4 帧：低光（必须有）+ 低光+模糊、低光+斜视、低光+模糊+斜视（有合适的才取） | 约 300–450 帧 |

时间：11/4–11/16 拍完，11/12 前每人至少完成一半。

白天的大致配比：每辆车拍 1 张参考、1–2 张斜视、1–2 张模糊，每 4 辆车里有 1 辆再加 1 张模糊+斜视。

### 2.3 拍之前：手机设置（白天拍照片的人）

| 设置 | iPhone | 安卓 | 原因 |
|---|---|---|---|
| 照片格式 JPEG | 设置 → 相机 → 格式 → **兼容性最佳** | 默认就是 JPEG | 工具不读 HEIC |
| 关闭相机定位 | 设置 → 隐私与安全性 → 定位服务 → 相机 → **永不** | 相机设置里关闭"位置标签" | 去标识化；EXIF 之后也会被工具删掉 |
| 主摄 1×，不用数码变焦 | 不点 2×/5× | 同左 | 变焦会改变噪声和清晰度，不同照片不可比 |
| 不用人像、滤镜、美颜 | | | 这些会额外处理图像 |

### 2.4 每辆车怎么拍

**通用要求**
- 只拍停在公共场所（街边、公共停车场）的车，见 2.5。
- 车牌完整在画面里，没有遮挡；车牌大致在画面中部，宽度约占画面宽度的 1/10 到 1/3（大约 2–5 米）。
- 每张照片只针对一辆车的车牌。旁边入镜的其他车牌没关系，标注时只标目标车牌。
- **每辆车第一张必须是干净参考图**，命名工具靠它分辨"下一辆车开始了"。

**各类型**

| 代号 | 类型 | 怎么拍 | 谁 |
|---|---|---|---|
| `c` | 干净参考 | 正对车牌、拿稳、对焦清楚，全部字符肉眼能读 | Kyna、Yuxin Xie |
| `p` | 斜视 | 站到车的左前方或右前方，使视线与车牌法线大约成 15°、30°、45°、60°，几个角度轮流拍；也可以举高手机俯拍。拿稳，不要模糊 | Kyna、Yuxin Xie |
| `b` | 运动模糊 | 手机自动曝光（实际快门多为 1/120 秒，少数 1/40 秒），按快门的同时手机横向移动；车牌字符要糊但还能看出大致形状 | Kyna、Yuxin Xie |
| `bp` | 模糊+斜视 | 斜视的位置加上模糊的拍法 | Kyna、Yuxin Xie |

夜间的低光类型（`l`、`lb`、`lp`、`lbp`）来自视频截帧，拍法见 2.10。

### 2.5 去标识化和安全规则（必须遵守）

- **拍什么**
  - 只拍公共场所停放的车辆。
  - 不拍人，不跟拍，避开学校、医院、宗教场所、住宅车道等敏感地点。
  - 有人反对，当场删除。
- **元数据**：相机定位保持关闭。命名工具会删掉照片里的 EXIF（时间、地点、设备序列号等），只另存曝光时间、ISO、光圈和手机型号。视频截帧只保存车牌附近的裁剪图，不保存整帧。
- **视频**：整段视频拍到的范围大，不上传 Drive、不进 GitHub，只放在拍摄者自己电脑上；截帧和确认完成后删除。
- **存放**
  - 车牌号只存在 `labels_*.csv` 里。车辆用化名编号（如 `A012`），文件夹名不含日期和地点。
  - 原图、`labels_*.csv`、裁剪图只放共享 Google Drive（仅三人可见），**永远不进 GitHub**。仓库的 `.gitignore` 已经排除了 `data/`。
  - Drive 文件夹是 Kyna 建的 `ucsd-ece253`（链接在 WhatsApp 群，**不要外传**，先读里面的「0 数据说明」）。每人一个文件夹：`<名字>/raw/<字母>/` + `<名字>/labels_<字母>.csv`（如 `Alex/raw/A/`、`Alex/labels_A.csv`），下载后放进本地 `data/own/`（得到 `data/own/raw/A/`、`data/own/labels_A.csv`）。只传处理过的车牌图和标注，不传手机原图和视频。微调好的权重放 Drive 顶层的 `weights/`，下载到本地 `weights/`。
- **原图何时删**：标注完成、裁剪图检查无误后，删除完整原图（本地和 Drive），只保留车牌裁剪图和标注。课程结束后全部删除。
- **对外展示**：报告和幻灯片里展示的车牌至少遮住 3 位字符。实验用的数据不打码。
- **开拍前**：确认这份规范已经发给 TA 并得到同意。

### 2.6 拍完当天：命名、删 EXIF、上传

1. **拷照片**：把当天的照片从手机拷到电脑任意文件夹，例如 `data\own\incoming\today\`。
2. **先同步 Drive**：把 Drive 上自己文件夹里的 `raw\` 和 `labels_<字母>.csv` 放到本地 `data\own\`，这样车辆编号能接着往下编。
3. **运行命名工具**（`A` 换成自己的字母：Alex `A`、Kyna `K`、Yuxin Xie `L`）：

   ```
   python scripts/name_photos.py --who A --folder data\own\incoming\today
   ```

   照片会按拍摄时间逐张显示，每张按一个键：

   | 键 | 含义 |
   |---|---|
   | `c` | 干净参考，同时开始下一辆车 |
   | `b` / `p` / `l` | 模糊 / 斜视 / 低光 |
   | `1` / `2` / `3` | 模糊+斜视 / 低光+模糊 / 低光+斜视 |
   | `x` | 丢弃这张（拍坏了） |
   | `z` | 撤销上一张 |
   | `q` | 结束并保存 |

   输出到 `data\own\raw\A\`（每人一个文件夹，每次拍摄都放进去，车辆编号保证不重名）：
   - 照片按规则命名，例如 `A012_c.jpg`、`A012_l1.jpg`、`A012_l2.jpg`、`A012_lb1.jpg`，EXIF 已删除；
   - `capture_info.csv`：每张的曝光时间、ISO、光圈、手机型号。

   结束时会打印每类张数，并提醒哪辆车缺参考图。
4. **检查**：打开输出文件夹看一眼，没问题就把新照片上传到 Drive 自己文件夹的 `raw/A/`，然后删除 `incoming` 里的原始照片。

**文件名规则**：`<人><车号三位>_<类型><序号>.jpg`。人：`A` Alex、`K` Kyna、`L` Yuxin Xie；类型代号见 2.4；干净参考没有序号。工具会自动命名，不需要手改。

### 2.7 标注（每张约 10 秒）

```
python scripts/annotate.py --folder data\own\raw\A
```

每张照片三步：
1. 在大图上点一下车牌中间，会打开放大视图；
2. 在放大视图里按顺序点车牌 4 个角：**左上、右上、右下、左下**（点错按 `r` 重来）；
3. 在终端输入车牌号。只有每辆车的参考图 `_c` 需要输入，它总是排在这辆车的第一张；同一辆车的其他照片直接回车沿用。斜视照片会多问一句目测角度，可以直接回车跳过。

| 键 | 含义 |
|---|---|
| `s` | 跳过这张 |
| `q` | 退出，进度已保存，下次运行从断点继续 |

- 结果写进 `data\own\labels_A.csv`，每人一个文件，互不覆盖。标完上传到 Drive 自己的文件夹。
- 车牌号输入大写字母和数字，空格和横线会被自动去掉。如果参考图上有字符确实看不清，这辆车的全部照片按 `s` 跳过。
- 角点要点在车牌板的外边缘，不是字符的外框。Yuxin Xie 的角点误差就是拿这些点当真值。

### 2.8 整理成实验数据

任何人在需要时运行：先从 Drive 同步 `own/raw/` 和全部 `own/labels_*.csv` 到本地 `data/own/`，然后

```
python scripts/prepare_own.py
```

它会：
- 合并三个人的标注，检查同一辆车的车牌号是否一致；
- 按标注的角点裁出车牌（原分辨率，四周各留约一个车牌宽/高的背景），保存到 `data/own_crops/`；跑实验时流水线先在整张裁剪图上做增强，再按标注框外扩 25% 裁给识别器（`common.yaml` 的 `ocr_crop_margin`），所以留白多少不影响识别率；
- 按车辆随机分 train/val/test（60/20/20，固定种子，每人的车分别抽，所以加入别人的数据不会改变你已有的划分），生成 `data/manifests/own_crops.csv`，其中包含 `artifact`（类型）、`corners`、`exposure_s`、`iso`、`camera` 等列；
- 打印每个集合、每种类型的张数。

生成后打开 `data/own_crops/` 抽查几张，确认裁剪正确，再按 2.5 删除原图。

### 2.9 自采数据用在哪些实验

| 配置 | 用到的自采类型 | 负责人 |
|---|---|---|
| `configs/real_lowlight.yaml` | 全部（白天照片和夜间视频帧混在一起，方法自己判断要不要处理），加 UC3M-LP 白天和夜间 | Alex |
| `configs/real_motion.yaml` | `blur`、`blur+perspective` | Kyna |
| `configs/mix_real.yaml` | `lowlight+blur`（低光 + 模糊串联） | Kyna |
| `configs/real_geometry.yaml` | 全部，加 UC3M-LP | Yuxin Xie |

配置里的 `dataset.artifacts` 决定用哪些类型，各人可以自己改。

### 2.10 夜间视频（Alex）：录制、自动截帧、确认

**为什么用视频**：同一段视频里同一块车牌、同一种光照下，能同时得到清楚、模糊、斜视几种帧，彼此是干净的对照。车牌号从清楚的那一帧读（调亮后人眼能读才保留，读不出来整块丢弃），不需要另拍参考图。

**相机设置（DJI Osmo Action 5 Pro，录之前调好）**

| 设置 | 建议 | 原因 |
|---|---|---|
| 拍摄模式 | 普通录像，**不用 SuperNight 超级夜景** | 超级夜景会额外多帧降噪，测不出我们方法的效果 |
| 画面视角 | **Standard（Dewarp 去畸变）** | 默认超广角有鱼眼畸变，会把车牌拉弯，和"斜视"混在一起 |
| 曝光 | PRO 模式 → M 手动；快门先试 1/30 s，ISO 从 1600 起，先试录一段再调 | 固定曝光，各段视频的噪声水平可比；1/30 s 下一晃动就会出现模糊帧 |
| 降噪、锐度 | 都调到最低（-2） | 尽量少让相机处理 |
| 色彩 | 普通色彩，不用 D-Log M | Log 画面是灰的，识别器读得很差 |
| 分辨率 / 帧率 / 码率 | 4K、30fps、码率高 | 压缩越少，噪声越真实 |

**每辆车怎么录（约 15 秒）**：离车牌 1–3 米。
1. 正对车牌，拿稳 3 秒，得到清楚的低光帧；
2. 快速左右晃动 2 秒，得到模糊帧；
3. 走到车的左前方或右前方（约 30°–45°），拿稳 3 秒，得到斜视帧；
4. 在斜的位置再晃动 2 秒，得到模糊+斜视帧。

可以一辆车一段视频，也可以一段视频里连续拍好几辆车，工具会自动分开。

**截帧**：视频放进 `data\own\video\`，然后

```
python scripts/extract_frames.py --videos data\own\video
```

工具分三遍处理，每一遍的结果都存在硬盘上，中断后再运行同一条命令会接着做：

1. **检测**：每 3 帧跑一次车牌检测模型（第一次运行会自动下载），把同一块车牌在相邻帧里串起来；
2. **逐帧打分**：对每块车牌出现的**每一帧**算清晰度和视角。手持夜拍大部分帧都带点模糊，逐帧找能挑出最清楚的那几帧；
3. **挑帧**，每块车牌：

| 代号 | 类型 | 怎么挑 |
|---|---|---|
| `l` | 低光 | 正对、最清楚的 **3 帧**（彼此至少隔 10 帧），确认时默认用 #1；一帧都没有的车牌不要 |
| `lb` | 低光+模糊 | 正对、明显模糊的一帧 |
| `lp` | 低光+斜视 | 斜着、清楚的一帧 |
| `lbp` | 低光+模糊+斜视 | 斜着、明显模糊的一帧 |

- **判断依据**：清楚还是模糊，按"和同一块车牌、同一视角下最清楚的帧相比，四个方向的边缘锐度最差剩多少"判断；正对还是斜着，按检测框宽高比和最正对时相比判断。
- **阈值可调**：`--sharp`、`--blur`、`--frontal`、`--oblique` 可以改；改完加 `--repick` 只重做第 3 遍，几秒钟。
- **耗时**：1080p 视频在测试环境里大约是视频时长的 4 倍（6 分钟视频约 22 分钟），一般电脑会快一些；可以加 `--time-limit 600` 分段跑。
- **已知局限**：非常模糊的帧，检测模型可能找不到车牌，所以 `lbp` 不一定每块都有。
- **只存裁剪图**：只保存车牌加四周各一个车牌宽/高的裁剪图（PNG，`--margin` 可改），不保存整帧，在 `data\own\candidates\<视频名>\`。

**确认和输入车牌号**：

```
python scripts/review_frames.py --who A
```

每块车牌的几帧并排显示（显示时调亮了，保存的文件不变）：

| 键 | 含义 |
|---|---|
| `1`–`6` | 去掉或恢复这一帧（类型不对、不是这块车牌、不能用）。低光的 3 帧里保留第一张没被去掉的 |
| 回车 | 确认，然后在终端输入车牌号；直接回车表示读不出来，整块丢弃 |
| `s` | 丢弃整块车牌 |
| `q` | 退出，进度保留 |

- **保存位置**：确认后的帧存到 `data\own\raw\A\`（如 `A151_l1.png`、`A151_lb1.png`），标注写进 `data\own\labels_A.csv`，角点是检测框。
- **重复的车牌**：同一车牌号在不同视频里出现时，会归到同一个车辆编号；低光最多保留 2 帧（两帧都清楚时，用来扩大数据集），其他类型各保留 1 帧。
- **之后**：把 `data\own\raw\A\` 和 `labels_A.csv` 同步到 Drive，运行 `prepare_own.py`（2.8），然后删除视频和 `candidates` 文件夹。

---

## 3. 公开数据集

**数据不进 git**（许可证和隐私）。全部放在仓库的 `data/` 下：

```
data/
  doi-10.21950-os5w4z.zip    UC3M-LP 浏览器下载的原始 zip
  raw/                       解出来的数据集原文件
  uc3m_crops/  openalpr_crops/  own_crops/    车牌裁剪图
  manifests/   uc3m_crops.csv  openalpr_crops.csv  own_crops.csv   ← 实验只读这些表
  own/raw/<W>/               自采车牌图，每人一个文件夹 A / K / L（来自 Drive）
  own/labels_<W>.csv         自采标注（来自 Drive）
```

| 数据集 | 角色 | 内容 | 怎么拿 |
|---|---|---|---|
| UC3M-LP (ODbL) | **主数据集** | 西班牙街景照片，保留标准单行牌后 2,498 块：train 1,620 / val 398 / test 480，其中夜间 343 块。原分辨率裁剪，带四个角点。每块车牌有 2 个字符被打码（`*`），评分时自动对齐跳过 | 网站会拦截脚本，需在浏览器打开 https://doi.org/10.21950/OS5W4Z 填表下载一次（4.5 GB zip），放进 `data/`，运行 `python scripts/setup.py uc3m`（直接读 zip，不用手动解压） |
| OpenALPR benchmark | 拓展 | 444 块美国/欧洲/巴西车牌，分辨率低（车牌宽中位约 110 像素） | `python scripts/setup.py openalpr`（全自动，约 220 MB）。任何实验命令后加 `--manifest manifests/openalpr_crops.csv --set dataset.artifacts=null` 即可在它上面跑 |

- 合成实验默认用 UC3M-LP 白天车牌作为干净原图（`configs/common.yaml`），夜间车牌留给真实低光实验。
- 数据想放在别的盘：`setx ALPR_DATA_ROOT D:\datasets\alpr`（重开终端生效）。
- Manifest 列：`image_id, path, plate_text, plate_id, split, source, artifact, severity, corners`。corners 是 `x1 y1 ... x4 y4`，顺序为左上、右上、右下、左下。

---

## 4. 跑实验

| 配置 | 内容 | 负责人 |
|---|---|---|
| `configs/sanity.yaml` | 干净图上 OCR 的准确率（基线） | 共同 |
| `configs/lowlight.yaml` | 合成变暗：曝光 1.0 / 0.3 / 0.1 / 0.03 + Poisson-Gaussian 噪声 | Alex |
| `configs/lowlight_blind.yaml` | 盲测：每张图随机分到一种曝光，方法不知道是哪种 | Alex |
| `configs/real_lowlight.yaml` | 真实照片，白天夜间混合 | Alex |
| `configs/tune_lowlight.yaml` | 传统方法参数搜索（只用 train） | Alex |
| `configs/final_lowlight.yaml` | v1：全部低光方法（含 Zero-DCE++）锁定后的对比，test 已跑一次。结果：[`docs/lowlight_results.md`](docs/lowlight_results.md) | Alex |
| `configs/lowlight_v2.yaml` | v2：在 v1 上加"按 OCR 置信度挑版本"，只在 val 上迭代 | Alex |
| `configs/motion.yaml` / `real_motion.yaml` | 合成运动模糊（5 / 15 / 25 px + 噪声）/ 自采模糊照片，只有 `none` | Kyna |
| `configs/motion_compare.yaml` / `real_motion_compare.yaml` | 上面两个 + Wiener、NAFNet（Wiener 参数用 `scripts/tune_wiener.py` 在 train 上选），第一轮（11/19） | Kyna |
| `configs/motion_long.yaml` / `motion_long_compare.yaml` / `real_motion_long_compare.yaml` | 第二轮（11/28）：长度加到 40 / 60 px，加两尺度 Wiener + 置信门、NAFNet 3–60 px、`motion_v2`，只在 val 上 | Kyna |
| `configs/final_motion.yaml` / `final_motion_real.yaml` | 锁定后的对比，test 已跑一次。结果：[`docs/motion_results.md`](docs/motion_results.md) | Kyna |
| `configs/geometry.yaml` / `real_geometry.yaml` | 模板，只有 `none` | Yuxin Xie |

```
python scripts/run_experiment.py --config configs/lowlight.yaml --limit 30      # 随机 30 张快速试跑
python scripts/run_experiment.py --config configs/lowlight.yaml                 # 完整 val
python scripts/run_experiment.py --config configs/lowlight.yaml --set methods.clahe.0.params.clip_limit=3
python scripts/run_experiment.py --config configs/lowlight.yaml --split test    # 只在参数锁定后跑一次
```

每次运行输出到 `results/<experiment>_<时间>_<commit>/`（一层，不再嵌套）：

| 文件 | 内容 |
|---|---|
| `results.csv` | 每张图 × 条件 × 方法一行：OCR 读出、对错、CER、耗时、PSNR/SSIM、随机抽到的退化参数，以及自适应方法的决定（`aux_*` 列） |
| `summary.csv` | 整牌准确率（按车牌的 bootstrap 95% 置信区间）、CER、耗时等 |
| `summary_by_<列>.csv` | 按数据来源、图片类型、退化档位拆开的准确率 |
| `decisions.csv` | 自适应方法在多大比例的图上做了去噪、提亮、增强 |
| `tests_vs_none.csv` | 相对 `none` 的配对检验：McNemar 检验准确率，Wilcoxon 检验 CER |
| `config_resolved.yaml`、`env.json` | 复现所需的配置和环境 |

合并几次运行的结果再汇总：`python scripts/summarize.py results/<实验>/*/results.csv --tests`。

**很慢的实验分段跑**（例如噪声感知 CLAHE 在原分辨率 UC3M 图上每张约 0.5 s）：加 `--run-dir results/<名字> --time-limit 600`，到时间就停，再运行同一条命令接着跑，已经跑过的图会跳过；最后一段跑完自动写汇总表。

**训练 Zero-DCE++**（CPU 即可，每轮 2–3 分钟）：`python scripts/train_zero_dce.py --variant zeroref --run-dir runs/zdce`（`--variant ocr` 加 OCR 损失）。同样可以反复运行续跑。说明在脚本开头，训练记录和结果在 `docs/lowlight_results.md`。

配置用 `extends:` 继承 `common.yaml`。子配置里的 `methods` 会**合并**到父配置；想去掉父配置的方法，就直接继承 `common.yaml`。

---

## 5. 写自己的方法（只改自己的文件）

方法就是一个注册过的函数，输入 RGB uint8，输出 RGB uint8：

```python
from alpr.registry import register

@register("lowlight.my_method")          # Kyna 用 motion.xxx，Yuxin Xie 用 geometry.xxx
def my_method(image, aux, strength=1.0, **_):
    # image: 车牌裁剪图 (H, W, 3)
    # aux:   aux["source"] 总是有；配置写了 oracle: [corners] 才有 aux["corners"]
    #        写进 aux 的数值（如 aux["gamma_used"]）会出现在 results.csv 的 aux_gamma_used 列
    return out
```

然后在配置的 `methods:` 下加一行：`my_method: [{name: lowlight.my_method, params: {strength: 0.8}}]`。几个方法可以串联：`[{name: a, ...}, {name: b, ...}]`。

- **合成退化**：在 `src/alpr/degrade.py` 里写函数，签名是 `fn(image, rng, side, **params)`，再登记到 `DEGRADATIONS`。文件开头有说明。
- **透视（Yuxin Xie）**：方法写 `aux["pred_corners"]` 和 `aux["failed"]`，流水线会自动算角点误差和失败率。
- **训练数据**：`python scripts/make_synthetic.py --config <配置> --split train --out data/synthetic/<名字>` 生成"退化图 + 干净图"对。

---

## 6. 公平比较的规则

- OCR 冻结：`fast-plate-ocr` 的 `cct-s-v2-global-model`，CPU 运行，不针对任何方法换模型。
- 在 train/val 上调参；test 只在配置锁定后跑一次。
- 方法不能读真值文本。真值角点等信息只能通过配置里的 `oracle:` 给，结果要标为上界。
- 同一张表里：同一 seed、同一 manifest、同一 OCR。运行时间只在同一台机器上比较。
- 报告里引用的每个数字都要有对应的已提交配置。

## 7. 协作

- `main` 保持随时能跑。新工作开分支 `feat/<名字>-<主题>`，开 PR 合并，提交前跑 `pytest -q`。
- 每人只改自己的方法文件和配置。共用文件（`common.yaml`、流水线、评分）的改动三人都同意再合并。

## 8. 目录

```
configs/     common.yaml、sanity.yaml、各人的合成/真实实验配置
src/alpr/    config, data, degrade, registry, ocr, metrics, pipeline, summary, stats, own, methods/
scripts/     setup, run_experiment, summarize, demo, make_synthetic,
             prepare_uc3m, prepare_openalpr, name_photos, annotate,
             extract_frames, review_frames, prepare_own,
             train_zero_dce, pick_lowlight_params, report_lowlight
docs/        实验结果汇总（只有汇总数字）
tests/       pytest，全部用生成的数据，不需要数据集
data/ results/ weights/ third_party/    git 忽略
```
