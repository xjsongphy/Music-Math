# 音乐与数学 · 流行旋律的离散扩散生成与重建

课程研究项目（2026 秋「音乐与数学」期中题，选题 3「旋律的扰动与重建」）。在 BiMMuDa 人工标注的欧美流行歌曲主旋律上，训练小型**吸收态离散扩散模型**（mask/absorbing D3PM），研究三个互不替代的问题：

1. **拟合**：模型能否学到训练数据的序列规律；
2. **重建**：对未见歌曲，在不同遮盖比例（10/25/50/75/90%）下恢复原旋律；
3. **生成**：从全遮盖终态出发，生成节奏、音程与结构合理的原创单声部旋律。

分两条主线：短窗口 **64 token**（16 拍）与长窗口 **1024 token**（约 2 分钟，渐进式 512→1024 训练）。

## 先看什么

| 入口 | 内容 |
| --- | --- |
| **`docs/report/main.pdf`** | **课程报告成品**（26+ 页，含目录、模型图、重建/生成/统计/scaling 与听感留白） |
| `docs/report/README.md` | 报告源码结构、配图脚本与编译方法（Typst + Scholia） |
| `docs/report/assets/README.md` | **报告试听音频 / MIDI / 谱例索引**（全部集中在 `docs/report/assets/`） |
| `demos/long_1024/index.html` | 长序列演示：约 2 分钟生成旋律、长旋律重建、小节自相似矩阵 |
| `demos/long_1024/RESULTS.md` | 长序列结果、窗口长度对照与限制 |
| `demos/short_64/index.html` | 短序列演示：64 token 生成与重建案例 |
| `demos/short_64/metrics/RESULTS.md` | 短序列主结果（pooled/micro，3 seeds） |
| `demos/diffusion_tutorial/` | 扩散模型教学演示（独立小项目） |
| `AGENTS.md` | 项目研究记录总入口：数据、表示、协议、假设、实验台账索引 |

> 权重（`*.pt`）、训练数据与运行目录（`research/data/`、`research/runs/`、`research/artifacts/`）只保留在本地、不随仓库分发（见 `.gitignore`）。报告实际引用的试听音频（FLAC）、MIDI 与谱例是例外，已统一收入 `docs/report/assets/` 并随仓库提交。

## 仓库结构

```
Music&Math/
├─ README.md                    本文件：总览与入口
├─ AGENTS.md                    研究过程档案（数据/协议/假设/实验记录）
├─ docs/
│  ├─ 音乐与数学_期中研究题_2026秋.pdf   课程题目原文
│  ├─ report/                   报告成品及其全部源文件
│  │  ├─ main.pdf / main.typ    编译成品与 Typst 主文件
│  │  ├─ macros.typ, sections/  一章一个子文件；共享宏
│  │  ├─ figures/               17 张论文风格配图（fig00–fig16）
│  │  ├─ scripts/               配图生成脚本 plot_report_figures.py
│  │  ├─ refs/, data/           参考文献 / 图表源数据
│  │  └─ assets/                报告试听音频 FLAC、MIDI 与谱例（统一集中）
│  └─ studies/                  协作研究材料（原样保留）
│     ├─ melody-structure/      E061–E068 结构统计与听析
│     └─ noise-perturbation/    E069–E070 生成扰动实验
├─ demos/                       可交互/可浏览演示
│  ├─ long_1024/                1024 token 长序列最终演示（生成/重建/自相似矩阵）
│  ├─ short_64/                 64 token 短序列最终演示
│  └─ diffusion_tutorial/       扩散模型教学演示
├─ research/                    数据管线、模型、采样、评估、渲染与实验脚本
│  ├─ src/  scripts/  prototypes/
│  ├─ PROGRAM.md PROTOCOL.md HYPOTHESES.md PROGRESS.md ...
│  └─ data/ runs/ artifacts/    本地数据与训练产物（不提交）
└─ archive/                     历史归档：旧课程项目、旧配图工具/产物、legacy_artifacts
```

## 数据

主数据集为 **BiMMuDa**（Hamilton et al., 2024）：

- 仓库：<https://github.com/madelinehamilton/BiMMuDa>
- 论文：<https://doi.org/10.5334/tismir.168>（文章 CC BY 4.0）
- 使用 commit：`d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`（2026-03-31）
- 单位：section 级人工主旋律 MIDI，本仓库仅用 4/4 单声部；`_full.mid` 排除；
- 划分：artist-disjoint（SHA-256 分桶）；OneRepublic 全部 holdout，不参与训练与选模。

**数据集不随本仓库分发**（BiMMuDa 仓库无 LICENSE 文件，仅用于私人课程研究）。获取后放入 `research/data/`，再运行 `research/src/cli.py prepare` 生成冻结清单。旧课程项目使用的《中国民间歌曲集成》数据源见 `archive/第3题_旋律的扰动与重建/README.md`，与本项目结果无关。

## 环境与复现

```sh
cd research
uv sync                      # 依赖见 pyproject.toml / uv.lock（torch cu126）
.venv/Scripts/python.exe src/selftest.py
.venv/Scripts/python.exe src/cli.py prepare --root data/bimmuda --out data/bimmuda_4_4
.venv/Scripts/python.exe src/cli.py train   --data data/bimmuda_4_4 --out runs/<id> ...
.venv/Scripts/python.exe src/cli.py evaluate --data ... --model runs/<id> ...
```

完整命令、种子与预算约束见 `AGENTS.md` 与 `research/ENVIRONMENT.md`。

## 主要结果（摘要）

- 长序列 test，one-shot，3 repeats，pitch 准确率 @10/25/50/75/90% 遮盖：**0.750 / 0.681 / 0.542 / 0.386 / 0.270**；note F1 **0.692 / 0.621 / 0.489 / 0.348 / 0.241**（渐进式 512→1024）。
- 短序列 test，Hybrid 模型：10% pitch 0.422±0.001，50% pitch 0.342±0.007，显著优于 Markov / unigram / identity 基线。
- 生成：严格有效序列 100%，无训练窗口精确复制；长序列的自然动机重复仍是主要边界。
- 层次化「节奏→音高」、Loop/稀疏/MoE 等架构尝试均未超过 4 层 Hybrid（负结果记录在 `demos/long_1024/` 与 `research/HYPOTHESES.md`）。

## 限制

- 只报告符号指标与自动统计，**未做主观听感评判**；统计接近不代表好听。
- OneRepublic 曲目仅用于私人课程内的参照重建，不再分发。
- 数据规模有限（长窗口仅 484 个训练窗口），模型保持在 ≤5M 参数。

## 许可

代码为课程作业，仓库未附开源许可证；复用请先联系作者。数据集与论文的许可以上游声明为准。

## 附：Linux 服务器复现与报告配图流程（2026-12-17 增补）

以上「环境与复现」是 Windows 本机的最初记录。为在 Linux GPU 服务器上从零补齐原始数据、训练、评估、scaling 实验并一键生成全部报告配图，新增了以下脚本与工具（本地不再需要逐步手敲命令）。

### 新增文件

| 路径 | 作用 |
| --- | --- |
| `research/scripts/fetch_data_linux.sh` | 拉取 BiMMuDa 固定 commit（`d9b2222f…`）、`cli.py prepare` 生成短窗清单、`long_data.py` 生成 64–1024 长窗数据集，并校验冻结窗口数 |
| `research/scripts/run_all_linux.sh` | Linux 全流程分阶段入口：`all / data / train / eval / scaling / export / figures`，已存在产物自动跳过（断点续跑） |
| `research/scripts/scaling_linux.sh` | 图8/图9/图9b 的 scaling 实验（数据效率 + 模型宽度）流程：子集构造 → 多卡并行训练/评估 → 汇总 CSV 与训练曲线 → 画 fig08、fig09、fig09b |
| `research/src/scaling_data.py` | 按「整首歌」抽训练子集（固定 seed、子集嵌套；val/test/onerepublic 不变），写 `data/scaling/bimmuda_long_1024_fracXXXX/` |
| `research/src/scaling_eval.py` | 单 run 统一口径评估，写 `runs/<id>/scaling_eval.json`（固定掩码 val token CE、val/test 10%/50% 音高准确率、参数量） |
| `research/src/scaling_collect.py` | 扫描 `runs/scale_data_*` / `runs/scale_width_*`，生成与 `archive/legacy_report_figure_kit/templates/` 表头一致的 `research/scaling/data_efficiency.csv`、`model_width.csv` |
| `research/src/scaling_curves.py` | 从每个 `scale_*` run 的 `history.json` 生成训练曲线簇 `research/scaling/train_curves.csv` 与 `train_curves_summary.csv`（逐 epoch 固定 mask 的 val pitch/token CE，横轴含 `tokens_seen` / `steps` / `flops_est`），供 fig09 / fig09b |
| `archive/legacy_report_figure_kit/` | 旧版报告配图脚本包（原 `report-figure-kit/`，numpy + matplotlib，只读仓库产物，输出 fig01、fig02a/b、fig03–fig09b 共 12 张 PNG 到 `archive/legacy_report_figures_out/`）；当前期中报告正式配图由 `docs/report/scripts/plot_report_figures.py` 生成到 `docs/report/figures/`（fig00–fig16，见 `docs/report/README.md`） |

`research/data/`、`research/runs/`、`research/artifacts/` 仍按 `.gitignore` 不入库；`archive/legacy_report_figures_out/` 为配图输出目录。

### 环境：复用 conda `pubpy` 的 torch/numpy

服务器上已有带 CUDA PyTorch 的 conda 环境 `pubpy` 时，不必重新 `uv sync` 下载一套 torch：

```sh
cd ~/music/Music-Math/research
# 方式 A：基于 pubpy 建继承其 site-packages 的 .venv（脚本默认就会用它）
python -m venv --system-site-packages .venv
.venv/bin/python -c "import torch, numpy, mido; print(torch.__version__, torch.cuda.is_available())"

# 方式 B：不建 .venv，直接用 pubpy 的 Python（三个脚本都支持 PY= 覆盖）
export PY=$(command -v python)

# 注意：需要给脚本加执行权限（从 Windows 拷贝可能丢失），或统一用 bash 调用
chmod +x scripts/*.sh
```

如果 `.venv` 缺 `mido` / `soundfile` 等小包，只补装它们：`.venv/bin/python -m pip install mido soundfile`；不要再用 `uv sync`（会重装 torch cu126）。若用 `python -m venv` 忘了加 `--system-site-packages`，删掉 `.venv` 重建即可。

### 数据：补全原始数据

```sh
bash scripts/fetch_data_linux.sh
```

脚本会把 BiMMuDa 浅拉取到 `research/data/bimmuda/`、生成 `data/bimmuda_4_4/` 与 `data/bimmuda_long_{64,128,256,512,1024}/`，最后打印各 split 窗口数并与冻结值（如 1024：train 484 / val 59 / test 49 / onerepublic 5）核对。已有一份原始数据时用 `BIMMUDA_ROOT=/path/to/bimmuda` 复用。若服务器直连 GitHub 很慢，可用 `curl -C -` 下载 `https://codeload.github.com/madelinehamilton/BiMMuDa/tar.gz/d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`，`--strip-components=1` 解压到 `data/bimmuda/` 后重跑脚本（会自动复用）。

### 全流程：`run_all_linux.sh`

```sh
cd ~/music/Music-Math/research
bash scripts/run_all_linux.sh all         # 全流程（已有产物自动跳过）
bash scripts/run_all_linux.sh data        # 只做数据
bash scripts/run_all_linux.sh train       # 只训练缺失的 run
bash scripts/run_all_linux.sh eval        # 只做评估 / 生成 / 汇总导出
bash scripts/run_all_linux.sh scaling     # 只做 scaling 实验（图8/图9/图9b）
bash scripts/run_all_linux.sh export      # 只重拼 demos/long_1024（旧目录自动备份为 demos/long_1024.bak.<时间>）
bash scripts/run_all_linux.sh figures     # 只跑 archive/legacy_report_figure_kit（可追加 --only fig03 等参数）
```

各阶段内容与默认训练配方（`hybrid` 架构，d_model 192、4 层、4 头，T=128）：

- **train**：窗口长度重建 `long_rec_{64,128,256,512}`（150 epoch）、直接 1024 `long_rec_1024`（300 epoch）、渐进式 `long_prog_1024`（从 `long_rec_512/best_pitch.pt` 热启动 150 epoch，最终重建主模型）；生成模型 `long_gen_{64,128,256,512}`（mix/pw0，200 epoch）与 `long_gen_1024`（从 `long_rec_1024` 热启动 250 epoch，最终生成模型）。
- **eval**：各长度评估、`runs/long_eval_final`（直接 1024 对照）、`runs/long_prog_1024_full`（渐进式主模型，fig03 主数据源）、10 首 1024 无条件生成、各长度生成、生成 vs 真实对比（`runs/long_compare{,_real2}`）、窗口长度汇总、重建三联图导出。
- **export**：调用 `src/make_long_demo.py` 把 `runs/` / `artifacts/` 产物落到 `demos/long_1024/` 对应位置。
- **figures**：调用 `archive/legacy_report_figure_kit/plot_report_figures.py --repo <仓库根>`，输出全部配图到 `<仓库根>/archive/legacy_report_figures_out/`（缺数据的图单张 `[跳过]` 不影响其他图）。

可选环境变量：`PY=` 指定 Python；`FORCE=1` 无视已存在的评估/汇总产物重跑（不重训）；`SKIP_SCALING=1` 让 `all` 跳过 scaling 阶段；`GPUS` / `EPOCHS` 透传给 `scaling_linux.sh`。长任务建议后台跑：

```sh
nohup bash scripts/run_all_linux.sh all > run_all.log 2>&1 < /dev/null &
tail -f run_all.log
```

### scaling 实验（图8 / 图9 / 图9b，多卡并行版）

`scaling_linux.sh` 不修改任何训练/评估核心代码，共四步（第 3 步汇总并做收敛自检，第 4 步出图）：

1. `scaling_data.py`：从 `data/bimmuda_long_1024` 按整首歌抽训练子集（固定 seed 2026 洗牌，子集嵌套；val/test/onerepublic 原样保留）→ `data/scaling/bimmuda_long_1024_frac0125/0250/0500/1000/`。
2. `cli.py train`：数据效率点 `scale_data_{0125,0250,0500,1000}`（width 固定 192）+ 模型宽度点 `scale_width_{96,128,192,256}`（全量数据），统一重建配方 `--batch 32 --lr 2e-4 --pitch-weight 4 --transpose --arch hybrid --reweight m02 --max-len 1024 --seed 2026`。
3. `scaling_eval.py`：每个 run 写 `scaling_eval.json`——`val_token_ce`（前 128 个 val 窗口固定掩码，10%/50% 遮盖 token CE 均值，与训练日志 `_fixed_losses` 同口径）、`val_pitch_10/50`、`test_pitch_10`（one-shot、3 次重复、micro 汇总）、`width/layers/width_ffn/n_params`。
4. `scaling_collect.py` + `scaling_curves.py`：`scaling_collect.py` 汇总为 `research/scaling/data_efficiency.csv` 与 `model_width.csv`（fig08 读取其中 `data_fraction`、`n_params`、`val_token_ce`、`val_pitch_10` 四列）；`scaling_curves.py` 从每个 run 的 `history.json` 生成**训练曲线簇** `research/scaling/train_curves.csv` 与 `train_curves_summary.csv`。随后由 `archive/legacy_report_figure_kit/plot_report_figures.py --only fig08,fig09,fig09b` 画出 `fig08_scaling.png`、`fig09_scaling_training_curves.png` 与 `fig09b_scaling_width_flops.png`（输出到 `archive/legacy_report_figures_out/`；缺数据的图单张 `[跳过]`）。

**图9 / 图9b 训练曲线簇的口径**（每条曲线 = 一个规模配置的一次完整训练，簇内不同曲线只差一个规模变量）：

- **横轴**训练进行到的位置：`tokens_seen = epoch × train_windows × window_len`（累计看到的 token 数），同时给出 `steps = epoch × ceil(train_windows / batch)`（更新步数）与 `flops_est = 6 × n_params × tokens_seen`（算力估计，标准 6ND）；图9 画 `tokens_seen`（百万，对数轴）；**图9b 只取宽度簇、改画每个 epoch 的 6ND 算力（PFLOPs，对数轴）**。
- **纵轴**固定验证口径的 loss：`history.json` 里逐 epoch 记录的 `val_low/val_mid`（固定 mask 的 val **token CE**，10%/50% 遮盖）与 `val_pitch_low/_mid/_high`（固定 mask 的 val **pitch CE**，10%/50%/90% 遮盖），均为前 128 个 val 窗口、`corrupt(seed=4242+t)` 的同一组固定掩码；图9/9b 用 10%/50% 均值（与 `selection_pitch.json` 的选模分数 `score_pitch` 完全一致，★ 标出选模 epoch）。
- **两簇**：模型规模簇 `scale_width_{96,128,192,256}`（数据 100%、400 epoch 相同，仅 width / 参数量 N 不同；因数据与 token 预算同为 198.2M，图9 上行四条线横轴范围相同，图9b 按 6ND 算力横向拉开为约 0.85 / 1.44 / 3.08 / 5.34 PFLOPs，比值 = 参数量之比 0.72M : 1.21M : 2.59M : 4.49M）；数据规模簇 `scale_data_{0125,0250,0500,1000}`（width 192、同一配方，仅训练数据比例 D 不同；默认 `EQUAL_TOKENS=1` 使 epochs 按 1/比例 放大，终点累计 token 接近相同，整首歌子集窗口数取整带来约 9% 的小差异）。
- **严谨性**：`scaling_curves.py` 会校验簇内 `config.json` 除规模变量（width 簇忽略 width；data 簇忽略 data/epochs）外完全一致并打印 `[校验]`；`history.json` 不足 `epochs` 的 run 视为训练未完成而跳过（曲线必须是完整训练）。`train_curves_summary.csv` 给出每个 run 的终点 / 最好 loss / 选模 epoch。

已有 `runs/scale_*` 训练结果时不需要重训：直接跑

```sh
cd ~/music/Music-Math/research
.venv/bin/python src/scaling_collect.py --runs runs --out scaling
.venv/bin/python src/scaling_curves.py --runs runs --out scaling
.venv/bin/python ../archive/legacy_report_figure_kit/plot_report_figures.py --repo .. --only fig08,fig09,fig09b
```

训练预算（已从初版 150 epoch 加大到收敛预算）：

- `EPOCHS=400`（默认）为全量数据、宽度扫描的训练轮数（原 1024 直接模型完整协议 300 epoch 之上留余量）。
- 数据效率扫描默认 `EQUAL_TOKENS=1`：各比例按 `1/比例` 放大 epochs（0.5→800、0.25→1600、0.125→3200），使四个点的训练 token 曝光 `train_windows × 1024 × epochs` 相同，差异只反映数据量；`EQUAL_TOKENS=0` 可固定 epochs。
- 训练后用各 run 的 `selection_pitch.json` 做收敛自检：若选模 epoch 落在最后一轮附近（≥90%）会提示增大 `EPOCHS` 重训。
- 旧轮数的 `runs/scale_*` 会自动归档到 `runs/_archive/<id>_ep<旧轮数>`（不会被 collector 扫到），再按新轮数重训；中断未产出的目录（无 `history.json`）只提示不删除。

多卡并行：默认用 `nvidia-smi` 自动挑选空闲显存 ≥ `GPU_MIN_FREE_MB`（默认 4000 MB）的 GPU，也可显式指定 `GPUS="0 1 2 3 4 5 6 7"`；每个 run 一个进程通过 `CUDA_VISIBLE_DEVICES` 绑卡（训练 + 评估同卡依次完成），按估算计算量从大到小派发，GPU 数少于 run 数时分波次执行。日志在 `runs/_logs_scaling/<run>.log`。

```sh
cd ~/music/Music-Math/research
GPUS="0 1 2 3 4 5 6 7" bash scripts/scaling_linux.sh         # 并行跑 8 个 run（默认 EPOCHS=400）
nohup bash scripts/scaling_linux.sh > scaling.log 2>&1 < /dev/null &
```

### 报告配图（archive/legacy_report_figure_kit）

`archive/legacy_report_figure_kit/plot_report_figures.py` 只依赖 `numpy + matplotlib`，只读仓库产物、不加载模型不占 GPU；可单独运行：

```sh
research/.venv/bin/python archive/legacy_report_figure_kit/plot_report_figures.py --repo .                    # 全部图（输出到 archive/legacy_report_figures_out/）
research/.venv/bin/python archive/legacy_report_figure_kit/plot_report_figures.py --only fig03,fig08,fig09,fig09b  # 指定图
```

> 当前期中报告的正式配图（`docs/report/figures/fig00–fig16`，论文风格英文标注）由 `docs/report/scripts/plot_report_figures.py` 生成，其中 fig14–fig16（scaling）直接读取 `research/scaling/` 下的 CSV，方法见 `docs/report/README.md`；`archive/legacy_report_figure_kit/` 保留为早期长序列 / 训练曲线 / scaling 诊断图（中文标注，fig01–fig09b）。

图与数据源对应：fig01 数据编码（`research/data/bimmuda_long_1024/`）；fig02 重建三联图（`demos/long_1024/reconstruction/` 或 `artifacts/long_pack_prog`）；fig03 重建主结果（`runs/long_prog_1024_full/summary.csv`，缺省回退 `demos/long_1024/metrics/summary.csv`）；fig04 结构差异（`demos/long_1024/metrics/compare.json`）；fig05 10 首生成样本分布（`demos/long_1024/metrics/long_per_sample.json`）；fig06 窗口长度对照（`demos/long_1024/metrics/window_length_compare.json`）；fig07 训练/选模曲线（`research/runs/*/history.json`、`selection_*.json`）；fig08 scaling 曲线（`research/scaling/data_efficiency.csv`、`model_width.csv`，未产出时自动跳过）；fig09 scaling 训练曲线簇（`research/scaling/train_curves.csv`，只取完整 run，纵轴固定 mask 的 val pitch CE / val token CE，横轴累计 token）；fig09b 宽度簇 x=估算算力 6ND（PFLOPs，由同表 `n_params`、`tokens_seen` 计算，缺 `n_params` 时按 `flops_est` 比例外推）。中文乱码时自动寻找中文字体，找不到则整图改用英文标签。