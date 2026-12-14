# 音乐与数学 · 流行旋律的离散扩散生成与重建

课程研究项目（2026 秋「音乐与数学」期中题）。在 BiMMuDa 人工标注的欧美流行歌曲主旋律上，训练小型**吸收态离散扩散模型**（mask/absorbing D3PM），研究三个互不替代的问题：

1. **拟合**：模型能否学到训练数据的序列规律；
2. **重建**：对未见歌曲，在不同遮盖比例（10/25/50/75/90%）下恢复原旋律；
3. **生成**：从全遮盖终态出发，生成节奏、音程与结构合理的原创单声部旋律。

分两条主线：短窗口 **64 token**（16 拍）与长窗口 **1024 token**（约 2 分钟，渐进式 512→1024 训练）。

## 先看什么

| 入口 | 内容 |
| --- | --- |
| `LONG_DEMO/index.html` | 长序列演示：约 2 分钟生成旋律、长旋律重建、小节自相似矩阵 |
| `LONG_DEMO/RESULTS.md` | 长序列结果、窗口长度对照与限制 |
| `FINAL_DEMO/index.html` | 短序列演示：64 token 生成与重建案例 |
| `FINAL_DEMO/metrics/RESULTS.md` | 短序列主结果（pooled/micro，3 seeds） |
| `AGENTS.md` | 项目唯一入口文档：数据、表示、协议、假设、实验台账索引 |

> WAV/MIDI 与 `*.pt` 权重只保留在本地、不随仓库分发（见 `.gitignore`）；仓库内提供 PNG 预览、模型配置与全部指标。

## 仓库结构

```
AGENTS.md                      项目总入口（中文）
docs/                          课程题目原文
research/
  src/                         数据管线、表示、扩散、采样、评估、渲染、CLI
  scripts/                     训练/导出脚本
  prototypes/event/            事件级表示原型（负结果对照）
  PROGRAM.md PROTOCOL.md       任务书原文 / 冻结评估协议
  ENVIRONMENT.md PROGRESS.md   环境与进展
  EXPERIMENTS.tsv HYPOTHESES.md 实验台账 / 假设与决策
  data/ runs/ artifacts/       本地数据、训练产物（不提交）
FINAL_DEMO/                    64 token 最终演示
LONG_DEMO/                     1024 token 最终演示
artifacts/                     2026-12-09 阶段试听与索引
archive/                       旧课程项目与仓库历史备份（bundle 不入库）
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
- 层次化「节奏→音高」、Loop/稀疏/MoE 等架构尝试均未超过 4 层 Hybrid（负结果记录在 `LONG_DEMO/` 与 `research/HYPOTHESES.md`）。

## 限制

- 只报告符号指标与自动统计，**未做主观听感评判**；统计接近不代表好听。
- OneRepublic 曲目仅用于私人课程内的参照重建，不再分发。
- 数据规模有限（长窗口仅 484 个训练窗口），模型保持在 ≤5M 参数。

## 许可

代码为课程作业，仓库未附开源许可证；复用请先联系作者。数据集与论文的许可以上游声明为准。
