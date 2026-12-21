# 音乐与数学 · 流行旋律的离散扩散生成与重建

课程研究项目（2026 秋「音乐与数学」期中题，选题 3「旋律的扰动与重建」）。在 BiMMuDa 人工标注的欧美流行歌曲主旋律上，训练小型**吸收态离散扩散模型**（mask/absorbing D3PM），研究三个互不替代的问题：

1. **拟合**：模型能否学到训练数据的序列规律；
2. **重建**：对未见歌曲，在不同遮盖比例（10/25/50/75/90%）下恢复原旋律；
3. **生成**：从全遮盖终态出发，生成节奏、音程与结构合理的原创单声部旋律。

分两条主线：短窗口 **64 token**（16 拍）与长窗口 **1024 token**（约 2 分钟，渐进式 512→1024 训练）。

## 先看什么

| 入口 | 内容 |
| --- | --- |
| **`docs/report/main.pdf`** | **课程报告成品**（含目录、模型图、重建/生成/统计/scaling 与听感留白） |
| `docs/report/README.md` | 报告源码结构、配图脚本与编译方法（Typst + Scholia） |
| `docs/report/assets/README.md` | **报告试听音频 / MIDI / 谱例索引**（全部集中在 `docs/report/assets/`） |
| `demos/long_1024/index.html` | 长序列演示：约 2 分钟生成旋律、长旋律重建、小节自相似矩阵 |
| `demos/long_1024/RESULTS.md` | 长序列结果、窗口长度对照与限制 |
| `demos/short_64/index.html` | 短序列演示：64 token 生成与重建案例 |
| `demos/short_64/metrics/RESULTS.md` | 短序列主结果（pooled/micro，3 seeds） |

> 权重（`*.pt`）、训练数据与运行目录（`research/data/`、`research/runs/`、`research/artifacts/`）只保留在本地、不随仓库分发（见 `.gitignore`）。报告实际引用的试听音频（FLAC）、MIDI 与谱例是例外，已统一收入 `docs/report/assets/` 并随仓库提交。

## 仓库结构

```
Music&Math/
├─ README.md                    本文件：总览与入口
├─ docs/
│  ├─ 音乐与数学_期中研究题_2026秋.pdf   课程题目原文
│  ├─ report/                   报告成品及其全部源文件
│  │  ├─ main.pdf / main.typ    编译成品与 Typst 主文件
│  │  ├─ macros.typ, sections/  一章一个子文件；共享宏
│  │  ├─ figures/               17 张论文风格配图（fig00–fig16）
│  │  ├─ scripts/               配图生成脚本（读取仓库产物与 research/scaling/*.csv）
│  │  ├─ refs/, data/           参考文献 / 图表源数据
│  │  └─ assets/                报告试听音频 FLAC、MIDI 与谱例（统一集中）
│  └─ studies/                  协作研究材料
│     ├─ melody-structure/      结构统计与听析（报告第 6 章）
│     └─ noise-perturbation/    生成扰动实验（报告 5.3 节）
├─ demos/
│  ├─ long_1024/                1024 token 长序列最终演示（生成/重建/自相似矩阵）
│  └─ short_64/                 64 token 短序列演示
├─ research/                    数据管线、模型、采样、评估、渲染与实验脚本
│  ├─ src/                      核心模块与 scaling/评估/导出脚本
│  ├─ scripts/                  数据准备与 Linux 全流程脚本
│  ├─ scaling/                  scaling 实验汇总 CSV（报告 fig14–fig16 数据源）
│  ├─ pyproject.toml, uv.lock   依赖与环境锁定
│  └─ data/ runs/ artifacts/    本地数据与训练产物（不提交）
└─ archive/
   └─ legacy_artifacts/long_recon/   报告附录引用的 Counting Stars 直接重建源包
```

## 数据

主数据集为 **BiMMuDa**（Hamilton et al., 2024）：

- 仓库：<https://github.com/madelinehamilton/BiMMuDa>
- 论文：<https://doi.org/10.5334/tismir.168>（文章 CC BY 4.0）
- 使用 commit：`d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`（2026-03-31）
- 单位：section 级人工主旋律 MIDI，本仓库仅用 4/4 单声部；短窗排除 `_full.mid`，长窗使用 `_full.mid` 连续切片；
- 划分：artist-disjoint（SHA-256 分桶）；OneRepublic 全部 holdout，不参与训练与选模。

**数据集不随本仓库分发**（BiMMuDa 仓库无 LICENSE 文件，仅用于私人课程研究）。获取后放入 `research/data/`，再运行 `research/src/cli.py prepare` 生成冻结清单；Linux 下可直接运行 `research/scripts/fetch_data_linux.sh` 一键拉取固定 commit 并生成短窗与长窗数据集。

## 环境与复现

本机正式环境为 `research/.venv`（uv 管理，Python 3.11，torch 2.14.1+cu126，CUDA GPU）：

```sh
cd research
uv sync                      # 依赖见 pyproject.toml / uv.lock（torch cu126）
.venv/Scripts/python.exe src/selftest.py
.venv/Scripts/python.exe src/cli.py prepare --root data/bimmuda --out data/bimmuda_4_4
.venv/Scripts/python.exe src/cli.py train   --data data/bimmuda_4_4 --out runs/<id> ...
.venv/Scripts/python.exe src/cli.py evaluate --data ... --model runs/<id> ...
```

### Linux 全流程脚本

| 路径 | 作用 |
| --- | --- |
| `research/scripts/fetch_data_linux.sh` | 拉取 BiMMuDa 固定 commit（`d9b2222f…`），生成 `bimmuda_4_4` 与 `bimmuda_long_{64,128,256,512,1024}` 并校验冻结窗口数 |
| `research/scripts/run_all_linux.sh` | 全流程分阶段入口：`all / data / train / eval / scaling / export / figures`，已有产物自动跳过 |
| `research/scripts/scaling_linux.sh` | scaling 实验（数据效率 + 模型宽度 + 训练曲线）：子集构造 → 多卡并行训练/评估 → 汇总 CSV → 重画 fig14–fig16 |
| `research/src/scaling_{data,eval,collect,curves}.py` | scaling 子集构造、统一口径评估、汇总 CSV 与训练曲线提取 |

```sh
cd research
# 已有带 CUDA 的 Python 时可复用 system-site-packages 建 .venv（避免重装 torch）
python -m venv --system-site-packages .venv
bash scripts/fetch_data_linux.sh
bash scripts/run_all_linux.sh all        # 或 data / train / eval / scaling / export / figures
GPUS="0 1 2 3 4 5 6 7" bash scripts/scaling_linux.sh
```

`run_all_linux.sh` 的默认训练配方为 Hybrid（d_model 192、4 层、4 头、T=128）：窗口长度重建 `long_rec_{64,128,256,512}`（150 ep）、直接 1024 `long_rec_1024`（300 ep）、渐进式主重建 `long_prog_1024`（从 512 热启动 150 ep）；生成模型 `long_gen_{64,128,256,512}`（mix/pw0，200 ep）与 `long_gen_1024`（从 `long_rec_1024` 热启动 250 ep）。可选环境变量：`PY=` 指定 Python、`FORCE=1` 重跑评估汇总、`SKIP_SCALING=1` 跳过 scaling、`GPUS`/`EPOCHS` 透传给 scaling 脚本。

### 报告配图

报告全部 17 张图由 `docs/report/scripts/plot_report_figures.py` 生成（只依赖 numpy + matplotlib，不加载模型不占 GPU），输出到 `docs/report/figures/`：

```sh
python docs/report/scripts/plot_report_figures.py            # 全部图
python docs/report/scripts/plot_report_figures.py fig14 fig15 fig16  # 指定图
cd docs/report && typst compile main.typ main.pdf
```

图与数据源对应：fig00–fig01 数据管线与编码（`research/data/bimmuda_long_1024/`）；fig02–fig03 模型架构与扩散过程；fig04 重建主结果（`research/runs/long_prog_1024_full/summary.csv` 与 `long_eval_final/summary.csv`）；fig05–fig06 重建示例（`docs/report/assets/reconstruction_*`）；fig07 生成样本分布（`docs/report/data/generated_tokens.npz` 与 `assets/generated_1024/metrics.csv`）；fig08–fig11 统计与扰动（`docs/studies/` 与 `demos/long_1024/metrics/`）；fig12 窗口长度对照（`demos/long_1024/metrics/window_length_compare.json`）；fig13 训练/选模曲线（`research/runs/*/history.json`、`selection_*.json`）；fig14–fig16 scaling（`research/scaling/*.csv`）。其中 fig01、03–06、12–13 依赖本地 `research/data/` 与 `research/runs/`，缺失时仅跳过对应图。

## 主要结果（摘要）

- 长序列 test，one-shot，3 repeats，pitch 准确率 @10/25/50/75/90% 遮盖：**0.750 / 0.681 / 0.542 / 0.386 / 0.270**；note F1 **0.692 / 0.621 / 0.489 / 0.348 / 0.241**（渐进式 512→1024）。
- 短序列 test，Hybrid 模型：10% pitch 0.422±0.001，50% pitch 0.342±0.007，显著优于 Markov / unigram / identity 基线。
- 生成：严格有效序列 100%，无训练窗口精确复制；长序列的自然动机重复仍是主要边界。
- 层次化「节奏→音高」、Loop/稀疏/MoE 等架构尝试均未超过 4 层 Hybrid；负结果说明见报告第 4.4 节与 `demos/long_1024/RESULTS.md`。

## 限制

- 只报告符号指标与自动统计，**未做主观听感评判**；统计接近不代表好听。
- OneRepublic 曲目仅用于私人课程内的参照重建，不再分发。
- 数据规模有限（长窗口仅 484 个训练窗口），模型保持在 ≤5M 参数。

## 许可

代码为课程作业，仓库未附开源许可证；复用请先联系作者。数据集与论文的许可以上游声明为准。
