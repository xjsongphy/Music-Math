#import "@preview/scholia:0.1.0": *
#import "../macros.typ": *

#heading(numbering: none, level: 1)[附录：数据、代码与试听文件索引]
#set par(first-line-indent: (amount: 2em, all: true))
本报告全部数值与配图均来自仓库现有产物，绘图脚本与数据索引如下。

*数据与产物*：本地训练数据与运行记录位于 `research/data/`、`research/runs/`、`research/artifacts/`（大文件不入库）；报告使用的试听音频、MIDI 与谱例统一位于 `docs/report/assets/`；全部 10 首 2 分钟生成样本演示位于 `demos/long_1024/generated/00`–`09`；计数与结构对比指标位于 `demos/long_1024/metrics/`；协作研究材料位于 `docs/studies/melody-structure/` 与 `docs/studies/noise-perturbation/`；Counting Stars 直接重建源包位于 `archive/legacy_artifacts/long_recon/`；scaling 原始输出图位于 `docs/report/data/source_fig08_scaling.png`。

*绘图脚本*：本报告的全部 14 张图由 `docs/report/scripts/plot_report_figures.py` 生成，scaling 数值读取脚本为 `docs/report/scripts/digitize_scaling.py`，输出图位于 `docs/report/figures/`。报告源文件为 `docs/report/main.typ`，使用 Typst `scholia:0.1.0` 模板编译。

*试听文件*：全部试听材料集中在 `docs/report/assets/`（索引见 `docs/report/assets/README.md`）：生成样本 `generated_1024/sample{00,03,05,07}.{flac,mid}`；test 重建 `reconstruction_test/level{25,50,75,90}/{reference,noisy,prediction}.{flac,mid}`；Counting Stars 重建 `reconstruction_counting_stars/level{25,50,75,90}/{reference,noisy,prediction}.{flac,mid}`；扰动示例 `perturbation/{A3,B1,D}.flac`（谱例 `perturbation/scores/`）；结构对照音频与谱例 `structure_listening/clips/`、`structure_listening/scores/`。

第 6 节的四组对照可从 #link("https://github.com/xjsongphy/Music-Math/tree/report/docs/report/assets/structure_listening/clips")[#text(fill: heading-blue)[GitHub 试听目录]] 下载。按谱例编号选择同组的两个文件，例如谱例 1 对应 Q1\_A.flac 与 Q1\_B.flac。第 5.3 节的三组音频见 #link("https://github.com/xjsongphy/Music-Math/tree/report/docs/report/assets/perturbation")[#text(fill: heading-blue)[随机扰动试听目录]]。

*软件环境*：Python 3.11、PyTorch 2.14.1（cu126）、NumPy、Matplotlib、soundfile、mido；Typst 0.14.2 与 `@preview/scholia:0.1.0`。
