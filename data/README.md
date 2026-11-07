# data/ (git 忽略)

布局和获取方式见仓库根目录 README 第 2 节。本文件夹里除了这个 README，什么都不提交。

- `python scripts/setup.py openalpr`：OpenALPR，全自动
- `data/uc3m_crops/` + `data/manifests/uc3m_crops.csv`：从 Drive 复制（Lexie 准备）
- `data/own/`：从 Drive 同步。原图和 `labels.csv` 含真实车牌号，只能放 Drive
- `python scripts/setup.py check`：查看哪些已经准备好
