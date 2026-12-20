# 期中报告草稿（Typst + Scholia）

《音乐与数学》期中研究题（选题 3「旋律的扰动与重建」）报告源文件。

## 结构

- `main.typ`：报告正文（Typst，`@preview/scholia:0.1.0`）
- `refs/refs.bib`：参考文献
- `figures/`：全部 14 张配图（由脚本生成）
- `scripts/plot_report_figures.py`：配图生成脚本（读取仓库已有数据/产物）
- `scripts/digitize_scaling.py`：从 `report_figures_out/fig08_scaling.png` 读取 scaling 点并保存到 `data/scaling_digitized.json`
- `data/scaling_digitized.json`：scaling 数值（服务器原始 CSV 不在本地快照中）

## 重新生成

在仓库根目录运行：

```sh
python docs/midterm_report/scripts/digitize_scaling.py
python docs/midterm_report/scripts/plot_report_figures.py
cd docs/midterm_report
typst compile main.typ "../音乐与数学_期中研究题_2026秋_报告.pdf"
```

听感描述在正文中以「（待补）」留白，试听后可替换 `main.typ` 中对应的 `listen-line` 文本后重新编译。
