#import "@preview/scholia:0.1.0": *
#import "../macros.typ": *

#heading(numbering: none, level: 1)[附录：数据、代码与试听文件索引]
#set par(first-line-indent: (amount: 2em, all: true))
本报告全部数值与配图均来自仓库现有产物，绘图脚本与数据索引如下。

*数据与产物*：窗口数据位于 `research/data/bimmuda_long_{64,128,256,512,1024}/`；长序列训练记录位于 `research/runs/long_{rec_512,rec_1024,prog_1024,gen_1024}/`；重建评估汇总位于 `research/runs/long_prog_1024_full/summary.csv` 与 `research/runs/long_eval_final/summary.csv`；重建示例与音频位于 `research/artifacts/long_pack_prog/`（渐进式模型）与 `artifacts/long_recon/`（Counting Stars 片段）；生成样本位于 `LONG_DEMO/generated/00`–`09` 与 `research/artifacts/long_gen_final/generated.npz`；结构对比位于 `LONG_DEMO/metrics/compare.json` 与 `LONG_DEMO/metrics/window_length_compare.json`；结构统计与扰动实验来自分支 `study/melody-structure` 的 `Melody-Structure-E061-E068-Upload/` 与分支 `study/noise-perturbation-e069-e070` 的 `Melody-Noise-E069-E070-Upload/`；scaling 原始输出图位于 `report_figures_out/fig08_scaling.png`。

*绘图脚本*：本报告的全部 14 张图由 `docs/report/scripts/plot_report_figures.py` 生成，scaling 数值读取脚本为 `docs/report/scripts/digitize_scaling.py`，输出图位于 `docs/report/figures/`。报告源文件为 `docs/report/main.typ`，使用 Typst `scholia:0.1.0` 模板编译。

*试听文件*：生成样本 `LONG_DEMO/generated/00`–`09/*.wav` 与 `*.mid`；test 重建 `research/artifacts/long_pack_prog/test/level{25,50,75,90}/01/{reference,noisy,prediction}/`；Counting Stars 重建 `artifacts/long_recon/onerepublic/level{25,50,75,90}/00/{reference,noisy,prediction}/`；扰动示例 `Melody-Noise-E069-E070-Upload/listening/{A3,B1,D}.flac`；结构对照谱例与音频 `Melody-Structure-E061-E068-Upload/05-listening/`。

*软件环境*：Python 3.11、PyTorch 2.14.1（cu126）、NumPy、Matplotlib、soundfile、mido；Typst 0.14.2 与 `@preview/scholia:0.1.0`。
