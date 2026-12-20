# 期中报告草稿（Typst + Scholia）

《音乐与数学》期中研究题（选题 3「旋律的扰动与重建」）报告源文件。

## 结构

- `main.typ`：模板版式、封面、目录与各章引入（Typst，`@preview/scholia:0.1.0`，按 `/writer` skill 的 Scholia 规范）
- `macros.typ`：跨章共享的 `listen-line` 等轻量宏
- `sections/`：一章一个子文件（摘要、引言、数据、模型、重建、生成、统计、scaling、结论、参考文献、附录）
- `refs/refs.bib`：参考文献
- `figures/`：全部 17 张配图（fig00–fig16，由脚本生成，论文风格英文标注）
- `scripts/plot_report_figures.py`：配图生成脚本（读取仓库已有数据/产物；fig14–fig16 直接读取 `research/scaling/` 下的 CSV）
- `main.pdf`：编译生成的报告（与 `main.typ` 同名同目录）
- `data/`：生成 token 数据 `generated_tokens.npz`
- `assets/`：报告引用的全部试听音频（FLAC）、MIDI 与谱例，索引见 `assets/README.md`

## 重新生成

在仓库根目录运行（scaling 三张图需要本地存在 `research/scaling/*.csv`，由 `research/scripts/scaling_linux.sh` 在服务器生成并同步）：

```sh
python docs/report/scripts/plot_report_figures.py fig14 fig15 fig16
python docs/report/scripts/plot_report_figures.py
cd docs/report
typst compile main.typ main.pdf
```

听感描述在 `sections/` 正文中以「（待补）」留白，试听后可替换对应的 `listen-line` 文本后重新编译。
