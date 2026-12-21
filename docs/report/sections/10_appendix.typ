#import "@preview/scholia:0.1.0": *
#import "../macros.typ": *

#heading(numbering: none, level: 1)[附录：数据、代码与试听文件索引]
#set par(first-line-indent: (amount: 2em, all: true), justify: false)
本报告全部数值与配图均来自仓库现有产物，主要数据、脚本与试听文件索引如下。

*数据与产物*：本地训练数据与运行记录位于 `research/​data/​`、`research/​runs/​`、`research/​artifacts/​`（大文件不入库）；报告使用的试听音频、MIDI 与谱例统一位于 `docs/​report/​assets/​`；生成样本 token 与图表源数据位于 `docs/​report/​data/​`；全部 10 首约 2 分钟生成样本演示位于 `demos/​long_​1024/​generated/​00`–`09`；计数与结构对比指标位于 `demos/​long_​1024/​metrics/​`；协作研究材料位于 `docs/​studies/​melody-structure/​` 与 `docs/​studies/​noise-perturbation/​`；Counting Stars 直接重建源包位于 `archive/​legacy_​artifacts/​long_​recon/​`；模型规模与数据效率实验结果（`data_​efficiency.csv`、`model_​width.csv`、`train_​curves.csv`、`train_​curves_​summary.csv`）位于 `research/​scaling/​`。

*脚本与配图*：数据准备与复现入口位于 `research/​scripts/​`（`fetch_​data_​linux.sh`、`run_​all_​linux.sh`、`scaling_​linux.sh`），模型与 scaling 实现位于 `research/​src/​`（含 `scaling_​data.py`、`scaling_​eval.py`、`scaling_​collect.py`、`scaling_​curves.py`）；报告全部 17 张图（fig00–fig16）由 `docs/​report/​scripts/​plot_​report_​figures.py` 生成，其中 fig14–fig16 读取 `research/​scaling/​` 下的 CSV，输出位于 `docs/​report/​figures/​`。报告源文件为 `docs/​report/​main.typ`，使用 Typst `scholia:0.1.0` 模板编译。

*试听文件*：全部试听材料集中在 `docs/​report/​assets/​`（索引见该目录 `README.md`）：生成样本 `generated_​1024/​sample{​00,​03,​05,​07}​.{​flac,​mid}​`；test 重建 `reconstruction_​test/​level{​25,​50,​75,​90}​/​{​reference,​noisy,​prediction}​.{​flac,​mid}​`；Counting Stars 重建 `reconstruction_​counting_​stars/​level{​25,​50,​75,​90}​/​{​reference,​noisy,​prediction}​.{​flac,​mid}​`；扰动示例 `perturbation/​{​A3,​B1,​D}​.flac`（谱例 `perturbation/​scores/​`）；结构对照音频与谱例 `structure_​listening/​clips/​`、`structure_​listening/​scores/​`。

第 6 节的四组对照可从 #link("https://github.com/xjsongphy/Music-Math/tree/report/docs/report/assets/structure_listening/clips")[#text(fill: heading-blue)[GitHub 试听目录]] 下载。按谱例编号选择同组的两个文件，例如谱例 1 对应 Q1\_A.flac 与 Q1\_B.flac。第 5.3 节的三组音频见 #link("https://github.com/xjsongphy/Music-Math/tree/report/docs/report/assets/perturbation")[#text(fill: heading-blue)[随机扰动试听目录]]。

*软件环境*：Python 3.11、PyTorch 2.14.1（cu126）、NumPy、Matplotlib、soundfile、mido；Typst 0.14.2 与 `@preview/scholia:0.1.0`。
