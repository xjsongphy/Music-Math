# 用户附加要求（逐条登记，2026-12-09）

来源：本轮对话中用户补充的消息。优先级高于 PROGRAM.md 中的默认做法。状态随时更新。

| # | 用户原话/要求 | 落实方式 | 状态 |
|---|---|---|---|
| U1 | “使用 cuda torch 运行” | 训练/评估/生成统一走 CUDA；`research/.venv` 内 torch 2.14.1+cu126，RTX 4070 Ti SUPER 17GB。 | 已落实 |
| U2 | “使用 uv 管理环境” | `research/pyproject.toml` + `research/.venv`（uv 0.12.17 创建）；torch 源 `download.pytorch.org/whl/cu126`。所有正式命令用 `.venv/Scripts/python.exe`。不再用 conda ml 环境跑正式实验。 | 已落实 |
| U3 | “不用向选定的数据集中添加曲子” / “就是只使用现成的数据集就行” | 只用 BiMMuDa（固定 commit `d9b2222`）；不引入 Pop-K/Lakh/Hooktheory 训练数据，不补歌。移调仅是训练期增强，不新增曲目。 | 已落实 |
| U4 | “做好代码的模块化” | `src/{representation,data,diffusion,baselines,evaluate,metrics,render,cli}.py` 分离；事件原型独立 `prototypes/event/`。 | 已落实 |
| U5 | “你发现的信息、做的决定及时记录（机器信息、进展、todo、环境）” | `ENVIRONMENT.md`、`PROGRESS.md`、`TODO.md`、`EXPERIMENTS.tsv`、`HYPOTHESES.md`、`PROTOCOL.md`、`REFERENCES.md`；本轮新增本文件。 | 已落实 |
| U6 | “合理使用 subagent 并行开发/探索，分配好分支/worktree” | 已派出：①文献核对 ②事件级表示原型（独立目录）③深度论文/代码调研（mineru）。已统一为根目录唯一仓库 `Music&Math/.git`；代码/文档入库，数据/权重/音频不入库。 | 已落实 |
| U7 | “及时参考现成的工作，派 subagent 调研论文，下载有用论文，使用 /mineru 读取，对比拟合程度/网络结构/损失函数” | 子代理已下载 6 篇 PDF 并用 mineru 提取（flash 模式，mermaid 401 已记录），产出 `REVIEWS/paper_deep_dive_2026-12-09.md`、`paper_index_2026-12-09.json`，并对照 D3PM/SCHmUBERT 源码。 | 已落实 |
| U8 | “可以派 kimi k3.1 pro 的 subagent 给高级模型/研究方向建议” → 后续澄清“subagent 也是 qodercn 的 subagent”“和 pi 没关系，你是 qodercn” | 不使用 pi/Kimi；只使用 QoderCN 内置 subagent 机制。已用 3 个 QoderCN subagent 完成文献核对、事件级原型、深度论文/代码调研。 | 已按澄清执行 |
| U9 | “第3题_旋律的扰动与重建 这个没用了吗？要不删了？” | 当前 pop 研究未复用它（旧项目是中国民歌域）。属用户既有成果，未擅自删除；等待用户确认“保留/归档/删除”。 | 待确认 |
| U10 | 不写课程报告；优先拟合/重建/生成质量，持续导出 MIDI/WAV/可视化 | 已建立 `pack`/`generate` 导出；最终试听包与索引持续更新。 | 已落实 |
| U11 | “选择你认可的模型输出，放到一个文件夹，最终选一个运行展示” | 已生成根目录 `FINAL_DEMO/`：`index.html` 可直接播放；12 条纯生成 + 6 个重建案例；含最优 checkpoint、指标与说明。 | 已落实 |

## 备注
- 正式实验设备记录：GPU RTX 4070 Ti SUPER 17.17GB；CPU 20 逻辑核；RAM 34GB。
- 正式 Python：`research/.venv/Scripts/python.exe`（uv）。任何仍使用 `C:/Users/xjsongphy/miniconda3/envs/ml/python.exe` 的记录均为 uv 环境建立前的诊断，不作为交付依据。
