#import "@preview/scholia:0.1.0": *
#import "../macros.typ": *

#heading(numbering: none, level: 1)[附录：数据、代码与试听文件索引]
#set par(first-line-indent: (amount: 2em, all: true))
本报告全部数值与配图均来自仓库现有产物，绘图脚本与数据索引如下。

*数据与产物*：本地训练数据与运行记录位于 `research/data/`、`research/runs/`、`research/artifacts/`（大文件不入库）；报告使用的试听音频、MIDI 与谱例统一位于 `docs/report/assets/`；全部 10 首 2 分钟生成样本演示位于 `demos/long_1024/generated/00`–`09`；计数与结构对比指标位于 `demos/long_1024/metrics/`；协作研究材料位于 `docs/studies/melody-structure/` 与 `docs/studies/noise-perturbation/`；Counting Stars 直接重建源包位于 `archive/legacy_artifacts/long_recon/`；scaling 实验结果（`data_efficiency.csv`、`model_width.csv`、`train_curves.csv`、`train_curves_summary.csv`）位于 `research/scaling/`。

*绘图脚本*：本报告的全部 17 张图（fig00–fig16）由 `docs/report/scripts/plot_report_figures.py` 生成，其中 scaling 三张图（fig14–fig16）直接读取 `research/scaling/` 下的 CSV，输出图位于 `docs/report/figures/`。报告源文件为 `docs/report/main.typ`，使用 Typst `scholia:0.1.0` 模板编译。

*试听文件*：全部试听材料集中在 `docs/report/assets/`（索引见 `docs/report/assets/README.md`）：生成样本 `generated_1024/sample{00,03,05,07}.{flac,mid}`；test 重建 `reconstruction_test/level{25,50,75,90}/{reference,noisy,prediction}.{flac,mid}`；Counting Stars 重建 `reconstruction_counting_stars/level{25,50,75,90}/{reference,noisy,prediction}.{flac,mid}`；扰动示例 `perturbation/{A3,B1,D}.flac`（谱例 `perturbation/scores/`）；结构对照音频与谱例 `structure_listening/clips/`、`structure_listening/scores/`。

*软件环境*：Python 3.11、PyTorch 2.14.1（cu126）、NumPy、Matplotlib、soundfile、mido；Typst 0.14.2 与 `@preview/scholia:0.1.0`。
