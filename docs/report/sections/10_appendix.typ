#import "@preview/scholia:0.1.0": *
#import "../macros.typ": *

#heading(numbering: none, level: 1)[附录：数据、代码与试听文件索引]
#set par(first-line-indent: (amount: 2em, all: true), justify: false)

#let gh-root = "https://github.com/xjsongphy/Music-Math"
#let zws = "\u{200B}"
#let gh-link(verb, path, label: none) = {
  let shown = if label == none { path } else { label }
  let shown = shown.replace("/", "/" + zws)
  link(gh-root + "/" + verb + "/report/" + path)[
    #text(fill: heading-blue, font: "Consolas")[#shown]
  ]
}
#let gh-dir(path, label: none) = gh-link("tree", path, label: label)
#let gh-file(path, label: none) = gh-link("blob", path, label: label)

本报告全部数值与配图均来自仓库现有产物，主要数据、脚本与试听文件索引如下（路径均链接至 GitHub 仓库 `report` 分支；标注为“本地”的目录因大文件不入库，不提供 GitHub 链接）。

*数据与产物*：本地训练数据与运行记录位于本地 `research/data/`、`research/runs/`、`research/artifacts/`（大文件不入库，无 GitHub 索引）；报告使用的试听音频、MIDI 与谱例统一位于 #gh-dir("docs/report/assets/")；生成样本 token 与图表源数据位于 #gh-dir("docs/report/data/")；全部 10 首约 2 分钟生成样本演示位于 #gh-dir("demos/long_1024/generated/") 下的 `00`–`09`；计数与结构对比指标位于 #gh-dir("demos/long_1024/metrics/")；协作研究材料位于 #gh-dir("docs/studies/melody-structure/") 与 #gh-dir("docs/studies/noise-perturbation/")；Counting Stars 直接重建源包位于 #gh-dir("archive/legacy_artifacts/long_recon/")；模型规模与数据效率实验结果位于 #gh-dir("research/scaling/")（#gh-file("research/scaling/data_efficiency.csv", label: "data_efficiency.csv")、#gh-file("research/scaling/model_width.csv", label: "model_width.csv")、#gh-file("research/scaling/train_curves.csv", label: "train_curves.csv")、#gh-file("research/scaling/train_curves_summary.csv", label: "train_curves_summary.csv")）。

*脚本与配图*：数据准备与复现入口位于 #gh-dir("research/scripts/")（#gh-file("research/scripts/fetch_data_linux.sh", label: "fetch_data_linux.sh")、#gh-file("research/scripts/run_all_linux.sh", label: "run_all_linux.sh")、#gh-file("research/scripts/scaling_linux.sh", label: "scaling_linux.sh")），模型与 scaling 实现位于 #gh-dir("research/src/")（含 #gh-file("research/src/scaling_data.py", label: "scaling_data.py")、#gh-file("research/src/scaling_eval.py", label: "scaling_eval.py")、#gh-file("research/src/scaling_collect.py", label: "scaling_collect.py")、#gh-file("research/src/scaling_curves.py", label: "scaling_curves.py")）；报告全部 17 张图（fig00–fig16）由 #gh-file("docs/report/scripts/plot_report_figures.py") 生成，其中 fig14–fig16 读取 #gh-dir("research/scaling/") 下的 CSV，输出位于 #gh-dir("docs/report/figures/")。报告源文件为 #gh-file("docs/report/main.typ")，使用 Typst `scholia:0.1.0` 模板编译。

*试听文件*：全部试听材料集中在 #gh-dir("docs/report/assets/")（索引见 #gh-file("docs/report/assets/README.md", label: "assets/README.md")）：生成样本位于 #gh-dir("docs/report/assets/generated_1024/")（`sample{00,03,05,07}.{flac,mid}`）；test 重建位于 #gh-dir("docs/report/assets/reconstruction_test/")（`level{25,50,75,90}/{reference,noisy,prediction}.{flac,mid}`）；Counting Stars 重建位于 #gh-dir("docs/report/assets/reconstruction_counting_stars/")（目录结构同 test 重建）；扰动示例位于 #gh-dir("docs/report/assets/perturbation/")（`{A3,B1,D}.flac`）及谱例 #gh-dir("docs/report/assets/perturbation/scores/")；结构对照音频与谱例位于 #gh-dir("docs/report/assets/structure_listening/clips/") 与 #gh-dir("docs/report/assets/structure_listening/scores/")。

第 6 节的四组对照可按谱例编号在结构对照音频目录中选择同组的两个文件，例如谱例 1 对应 `Q1_A.flac` 与 `Q1_B.flac`；第 5.3 节的三组扰动音频对应扰动示例目录中的 `A3`、`B1`、`D`。

*软件环境*：Python 3.11、PyTorch 2.14.1（cu126）、NumPy、Matplotlib、soundfile、mido；Typst 0.14.2 与 `@preview/scholia:0.1.0`。
