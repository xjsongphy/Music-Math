# 报告配图生成包（report-figure-kit）

《音乐与数学》选题 3「旋律的扰动与重建」课程报告用的配图脚本。一个脚本、一个文件、只依赖 `numpy + matplotlib`，**不需要 GPU、不加载 torch 模型、不修改仓库任何文件**（只读）。

## 怎么跑

把整个 `report-figure-kit/` 文件夹放到服务器上的 `Music-Math` 仓库里（放哪都行，脚本会自动向上找仓库根目录），然后在仓库根目录运行：

```bat
:: Windows（用仓库自带的 research 环境）
research\.venv\Scripts\python.exe report-figure-kit\plot_report_figures.py
```

```sh
# Linux / macOS（任意装了 numpy 和 matplotlib 的 Python 3.10+ 都行）
research/.venv/bin/python report-figure-kit/plot_report_figures.py
```

| 参数 | 作用 |
| --- | --- |
| `--repo PATH` | 显式指定仓库根目录（默认从当前目录 / 脚本位置向上找，也认环境变量 `MUSIC_MATH_ROOT`） |
| `--out DIR` | 输出目录（默认 `<repo>/report_figures_out/`） |
| `--only fig03,fig04` | 只画指定图 |
| `--list` | 列出图清单 |
| `--runs a,b,c` | fig07 手动指定 `research/runs/` 下的 run 目录名（名字含 `gen` 的当生成模型） |
| `--scaling-dir DIR` | fig08 的 CSV 目录（默认 `<repo>/research/scaling/`） |

运行结束会打印「完成 / 跳过 / 失败」汇总。**每张图独立 try/except：缺数据的图只打印 `[跳过]` 和原因，不影响其他图**。在本机克隆仓库（没有 `research/data`、`research/runs`）上跑的结果：fig02–fig06 成功，fig01/07/08 跳过——对应成品见 `preview/`。

## 图清单

| 编号 | 输出文件 | 内容 | 数据来源 | 本地克隆能否出图 |
| --- | --- | --- | --- | --- |
| fig01 | `fig01_data_encoding.png` | 旋律 ↔ 整数 token 示意：上为 token 解码出的钢琴卷帘（首 4 小节），下为逐格 token 整数及颜色（起音 / HOLD / REST），带词表注记 | `research/data/bimmuda_long_1024/`（或 `bimmuda_long_64`、`bimmuda_4_4`）的 `windows.npz` + `windows.jsonl` | 否（数据只在服务器） |
| fig02 | `fig02a_recon_grid_test.png`<br>`fig02b_recon_grid_onerepublic.png` | 重建示例总览：25/50/75/90% 遮盖 × 「原旋律 / 加遮盖输入 / 模型重建」三联图，test 集样本 00 与留出艺人 OneRepublic 样本 00 | 拼接仓库已有 `LONG_DEMO/reconstruction/<case>/level*/00/*.png` | 是（`preview/` 已有成品） |
| fig03 | `fig03_reconstruction_metrics.png` | 长序列重建主结果 2×2：(a) test 各指标 vs 遮盖比例；(b) val/test/OneRepublic 音高与 note F1；(c) 结构相关与调性匹配；(d) 精确重复小节比例 预测 vs 真实目标 | 优先 `research/runs/long_prog_1024_full/summary.csv`（最终渐进式主模型，并把仓库自带的直接 1024 画成灰色虚线对照）；不存在时退回 `LONG_DEMO/metrics/summary.csv` | 是（用退回源，标题会注明） |
| fig04 | `fig04_structure_gap.png` | 生成 vs 真实 1×3：(a) 局部统计（密度/休止/级进/调性稳定度）；(b) 长程重复（精确重复小节、4 小节动机、高相似对、远距高相似）；(c) 自相似度随 lag(4/8/16/32) 变化 | `LONG_DEMO/metrics/compare.json` 的 `real["1024"]` 与 `generated["1024"]` | 是 |
| fig05 | `fig05_generation_vs_real.png` | 10 首 1024 无条件生成样本的 5 个局部统计散点 + 均值线 + 真实参照线（密度/休止占比/级进比例/平均相邻音程/音域） | `LONG_DEMO/metrics/long_per_sample.json` + `compare.json`（平均相邻音程真实参照 2.22 取自 `LONG_DEMO/RESULTS.md`） | 是 |
| fig06 | `fig06_window_length.png` | 窗口长度对照 64→1024 的 2×2：(a) test 音高@10/50/90%；(b) test 10% 下 token/F1/结构；(c) 生成 vs 真实 节奏动机重复率；(d) 训练/测试窗口数（8271→484，说明混杂因素） | `LONG_DEMO/metrics/window_length_compare.json` | 是 |
| fig07 | `fig07_training_curves.png` | 训练/选模曲线：(a) 各 run 的 train/val loss（实线/虚线）；(b) 主重建 run 的 val 音高 CE（10/50/90% 遮盖）+ ★ 选中 epoch；(c) 生成 run 的同上 | `research/runs/*/history.json`、`selection_pitch.json`、`selection_token.json`（只在服务器）。默认按 `long_prog_1024_full` → `long_prog_1024` → `long_rec_1024` 取、`long_gen_1024` 作生成模型 | 否（日志只在服务器） |
| fig08 | `fig08_scaling.png` | scaling law 曲线：数据效率（数据比例）与模型规模（参数量，对数轴）对验证 token CE / 验证 10% 音高准确率 | `<repo>/research/scaling/data_efficiency.csv`、`model_width.csv`（模板在 `templates/`，实验产出后按表头填好放进去即可；未填时自动跳过） | 否（尚无实验结果） |

`templates/` 下两份 CSV 只给了表头和占位/示例行：**必须用真实实验结果替换**（删掉示例数值再填），脚本只读 `data_fraction`、`n_params`、`val_token_ce`、`val_pitch_10` 四列；`val_pitch_10` 若没有可留空（该子图自动缺省）。

## 给学长的备注

1. **必须跑的两张**：`fig01`（需 `research/data/bimmuda_long_1024`）和 `fig07`（需 `research/runs/`）。直接运行整条命令即可，其余能出的会自动出。
2. **fig03 用的是哪个模型**：脚本优先找 `research/runs/long_prog_1024_full/summary.csv`（最终渐进式主模型 0.750/0.542/0.270）。如果服务器的最终评估目录名不是这个，请用 `--only fig03` 前先把该 `summary.csv` 拷贝/改名到 `research/runs/long_prog_1024_full/summary.csv`，或在脚本 `fig03()` 开头改路径。若不存在，会退回 `LONG_DEMO/metrics/summary.csv`（直接 1024 模型 0.715/0.519/0.266），标题里会写明，别混用两个模型的数字。
3. **fig02 的示例图**来自仓库 `LONG_DEMO/reconstruction/`（直接 1024 模型）。若想换成最终渐进式模型的样本，需先用现有导出脚本生成同样的 reference/noisy/prediction PNG 并放到相同目录结构，脚本会自动重拼。
4. **fig07 的 run 名**：默认 `long_prog_1024_full`、`long_prog_1024`、`long_rec_1024`（最多取前 2 个做重建面板）+ `long_gen_1024`（生成面板）。对不上时看脚本 `[跳过]` 提示里列出的可用 `history.json`，用 `--runs` 指定，例如：
   `python report-figure-kit\plot_report_figures.py --only fig07 --runs <主重建run>,<生成run>`（名字含 `gen` 的自动当生成模型；`selection_token.json` 不存在时只是不画星，不报错）。
5. 中文乱码/字体：脚本自动找中文字体（Windows 微软雅黑 / Linux Noto / 文泉驿等），找不到会整图改用英文标签，不会因方框乱码。Windows 控制台打印已做 GBK 容错。
6. 所有图 200 dpi 白底，已用 `bbox_inches="tight"` 裁边，可直接插入 Word。
7. 实际数据出来后（比如 `bimmuda_long_1024` 的窗口数/曲名、`history.json` 的 epoch 数）与 `preview/` 里的示意页面不同属正常；`preview/` 仅是本地真实数据（fig02–06）和假数据（`preview_fixture/` 的 fig01/07/08，仅用于验证代码路径，**不要直接用作报告插图**）。

## 建议图注（可直接改写进报告）

- **图1**　旋律的整数编码示意。以 4/4 拍、每拍 4 格的十六分网格切分时间：起音位置的 token 为 `4 + MIDI 音高 − 24`，延音记 `HOLD=0`，休止记 `REST=1`；一个 1024 格的窗口对应 64 小节（约 128 秒）。上图为由下方 token 序列直接解码回的钢琴卷帘。
- **图2**　长序列（1024 格）重建示例。每一行是一种遮盖比例（25/50/75/90%），三列依次为原旋律、加遮盖后的模型输入、模型重建结果。遮盖越强，重建越脱离原曲轮廓；即使 90% 遮盖，模型仍能保持乐句的大致走向与休止位置。图 2b 为训练时完全未见过的留出艺人 OneRepublic。
- **图3**　长序列重建的定量结果。随遮盖比例升高，音高准确率、token 准确率、note F1 与结构相关单调下降；test 集调性匹配率（key_match）在 50% 遮盖下仍为 0.905、90% 遮盖下仍有 0.823。面板 (d) 中模型预测的「精确重复小节比例」低于真实目标（点线），说明模型重建偏保守，少生成了原曲中的重复乐句。
- **图4**　生成旋律与真实旋律的对比。面板 (a) 音符密度、休止占比、级进比例、调性稳定度等局部统计与真实曲接近；面板 (b) 精确重复小节、4 小节动机重复率、高相似小节对等长程重复指标远低于真实曲；面板 (c) 真实曲的自相似度随小节间隔呈「远距离回声」（lag 32 处回升），而模型生成的自相似度随 lag 衰减且不回升——说明模型掌握了局部风格，却还没有学会跨段落的动机回归。
- **图5**　10 首 1024 格无条件生成样本（每首约 2 分钟）的局部统计与真实曲参照。散点为单首样本，横线为 10 首均值，橙虚线为真实曲参照；除音符密度略低、休止占比略高外，各项局部统计落在真实曲附近，但样本间波动较大。
- **图6**　窗口长度 64→1024 的对照研究。窗口越长，重建与生成指标整体越好（test 音高准确率 @10% 从 0.403 升至 0.715）；但面板 (d) 显示训练窗口数同时从 8271 降到 484，数据量、曝光步数与上下文长度一起变化，因此这属于「窗口长度研究」，不能当作干净的 scaling law 证据。
- **图7**　长序列模型的训练与选模曲线。(a) 训练/验证损失；(b)(c) 验证集在不同遮盖比例下的音高交叉熵，五角星标出按验证指标选中的 epoch（`selection_pitch.json` / `selection_token.json`）。三条噪声曲线同步下降，高遮盖（90%）曲线始终最高，表明难度随遮盖比例单调增加。
- **图8**　scaling 曲线。左列为数据效率（只用 12.5/25/50/100% 训练曲目），右列为模型规模（参数量）。验证损失随数据量与参数量增加单调下降；点数较少，仅作趋势描述，不外推。

## 文件结构

```
report-figure-kit/
  plot_report_figures.py        唯一入口脚本
  README.md                     本文件
  templates/
    data_efficiency.csv         fig08 数据效率表头
    model_width.csv             fig08 模型规模表头
  preview/                      本地克隆仓库上真实跑出的 fig02–fig06 成品
  preview_fixture/              假数据验证代码路径的 fig01/07/08（仅供参考排版，勿用作插图）
```

## 补充（2026-12-17）：scaling 数据已可由服务器脚本自动生成

仓库 `research/scripts/scaling_linux.sh`（由 `run_all_linux.sh scaling` 或 `all` 阶段调用）现在会自动完成图8所需的一切，**不再需要手工按 `templates/` 填表**：

1. `research/src/scaling_data.py` 从 `data/bimmuda_long_1024` 按整首歌抽训练子集（seed 2026、子集嵌套，val/test/onerepublic 不变）→ `research/data/scaling/bimmuda_long_1024_fracXXXX/`；
2. `research/src/cli.py train` 训练 `runs/scale_data_{0125,0250,0500,1000}`（数据效率，width 固定 192，默认 `EPOCHS=400` 且 `EQUAL_TOKENS=1` 使各比例训练 token 曝光相同）与 `runs/scale_width_{96,128,192,256}`（模型宽度，全量数据 400 epoch），默认按 `nvidia-smi` 空闲显存自动选卡、每 run 一卡并行（`GPUS="0 1 2 ..."` 可手动指定）；
3. `research/src/scaling_eval.py` 统一口径评估（`scaling_eval.json`：固定掩码 10%/50% 遮盖 val token CE 均值、val/test 10%/50% 音高准确率、参数量）；
4. `research/src/scaling_collect.py` 生成 `research/scaling/data_efficiency.csv` 与 `research/scaling/model_width.csv`，表头与 `templates/` 完全一致（脚本只读 `data_fraction`、`n_params`、`val_token_ce`、`val_pitch_10` 四列，其余列供报告制表）；随后自动执行本包 `--only fig08`。

因此 `templates/` 仅作表头参考保留；旧轮数（如 150 epoch）的 `runs/scale_*` 会被脚本自动归档到 `runs/_archive/`（不匹配 collector 的 `scale_*` 通配，不会被误读）。
