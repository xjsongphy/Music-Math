# 期中报告草稿（Typst + Scholia）

《音乐与数学》期中研究题（选题 3「旋律的扰动与重建」）报告源文件。

## 结构

- `main.typ`：模板版式、封面与各章引入（Typst，`@preview/scholia:0.1.0`，按 `/writer` skill 的 Scholia 规范）
- `macros.typ`：跨章共享的 `listen-line` 等轻量宏
- `sections/`：一章一个子文件（摘要、引言、数据、模型、重建、生成、统计、scaling、结论、参考文献、附录）
- `refs/refs.bib`：参考文献
- `figures/`：全部 14 张配图（由脚本生成，论文风格英文标注）
- `scripts/plot_report_figures.py`：配图生成脚本（读取仓库已有数据/产物）
- `scripts/digitize_scaling.py`：从 `report_figures_out/fig08_scaling.png` 读取 scaling 点并保存到 `data/scaling_digitized.json`
- `main.pdf`：编译生成的报告（与 `main.typ` 同名同目录）
- `data/scaling_digitized.json`：scaling 数值（服务器原始 CSV 不在本地快照中）

## 重新生成

在仓库根目录运行：

```sh
python docs/report/scripts/digitize_scaling.py
python docs/report/scripts/plot_report_figures.py
cd docs/report
typst compile main.typ main.pdf
```

听感描述在 `sections/` 正文中以「（待补）」留白，试听后可替换对应的 `listen-line` 文本后重新编译。
