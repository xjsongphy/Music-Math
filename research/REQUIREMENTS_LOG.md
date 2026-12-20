# 用户消息要点台账（按时间，先记录后执行）

> 规则：用户每发一条新要求，先在此登记“要点 / 任务 / 注意事项”，再开始执行，避免遗漏。
> 只记要点与决策，不复制大段原文；详细实现见链接文档。

## 2026-12-11 — 长序列阶段目标
- 硬目标：连续生成约 **2 分钟**单声部欧美流行旋律；不以“必须 2 分钟窗口直接训练”为限制。
- 参考窗口 **1024 token**（具体时长随 BPM/量化变）；优先尝试 **直接长序列训练** 与 **渐进式训练**；分段条件/层次化作为候选。
- 长序列数据：只用**完整歌曲中的连续旋律**，禁止随机拼接不同歌曲；保持歌曲级 train/val/test 隔离；统计 64/128/256/512/1024 窗口样本量。
- 分析：局部质量随位置变化、乐句连续性、重复动机及其变化、调性/节奏稳定性、过度重复/循环/长休止、段落关联、变化与连贯的平衡。
- 必须做 **音乐自相似矩阵**（bar-level），区分真实结构 vs 机械重复；不得用同一短旋律重复凑 2 分钟。
- 交付：最佳长模型权重；≥10 首不同种子约 2 分钟原创 MIDI+WAV；不同窗口长度比较；Piano Roll/自相似矩阵/统计；未见过长旋律的多噪声重建；实验记录/失败案例/复现命令。
- 继续 AutoResearch 循环，不只满足时长；不写课程报告。

## 2026-12-11 — 日志与记录规范
- 记录训练 loss/验证曲线等训练数据。
- 注意日志占用存储；**不要重复记录信息**（stdout 日志与 history.json 二选一为主，文档只引用不粘贴大表）。
- 以后每条用户消息，先总结要点记录到本文件，再执行。

## 2026-12-11 — 此前已确认的关键约束（摘要）
- 唯一 git 仓库在 `Music&Math/` 根；`research/` 是子目录。
- 正式环境 uv `research/.venv` + CUDA；只使用 BiMMuDa，不添加歌曲/数据源。
- 题目 PDF 明确要求“若干**单声部旋律片段**”；不要求和弦/伴奏/多声部。
- 短序列阶段已完成：64-token 模型、修正后的 pooled 评估、试听包；旧项目已归档。
- 当前 10 秒文件是 4 小节窗口，不是完整歌曲；本阶段改为 1024-token 连续生成。

## 2026-12-11 — 用户提醒“之前 64 token”
- 澄清：之前的短序列模型是 **64-token 窗口 = 4 小节（16 拍）**，不是 64 个扩散步；扩散时间步是 T=128。
- 新阶段：**1024-token 窗口 = 64 小节 ≈ 2 分钟 @120 BPM**。
- 行动：保留 64-token 模型作为 short baseline；为公平比较，用**同一批完整歌曲**构建的 `bimmuda_long_64` 复训一个 64-token 模型；不同长度模型统一架构/训练预算，比较重建与生成。
- 文档/FINAL_DEMO 中必须写明窗口 token 数与 time steps 的区别。

## 2026-12-11 — 用户提醒“之前 64 token 拟合效果不是很好”
- 旧 64-token 模型不是强 baseline：短窗口 pooled exact pitch 约 0.42@10%，token 与 pitch 存在 Pareto 权衡；生成密度曾达 3.25（后修到 1.2）。
- 因此：不能用“比 64 好”直接证明长模型成功；必须单独报告 1024 模型的拟合、重建、生成和长程结构，包括失败模式。
- 64-token 仍保留作低预算对照，但不是目标性能上限。

## 2026-12-11 — 架构探索要求
- 尝试大模型常见架构对长序列旋律是否有帮助：**MoE、稀疏注意力、Loop Transformer** 等。
- 数据量只有约 484 个 1024-token 训练窗口，**参数必须小**，避免盲目放大；优先参数高效/有文献依据的结构。
- **不要盲目调参**：依据已有训练轨迹（train/val loss、pitch CE 平台、过拟合迹象）决定下一步；每次只改一个主要机制。
- 训练结果（包括失败/无收益）及时记录，供之后写报告；保留失败配置与证据。
- 当前优先完成 2 分钟生成闭环，再做架构对照；不因架构实验牺牲已可交付结果。

## 2026-12-11 — 显存与模型容量
- 当前训练显存约 <8GB；允许在训练数据支持时使用 **12–14GB**，可增大模型/batch。
- 仍要防止小数据过拟合：先看 train/val gap 与 pitch CE 轨迹；扩容需与数据增强/正则一起评估。
- 可考虑：更大 Hybrid（width 256/6–8 层）、更大 batch、更密集重叠窗口训练（不新增歌曲）。
- 扩容实验必须与 2.6M baseline 同评价、记录失败。

## 2026-12-11 — “我们不是训练 1024 token 的模型吗？”
- 确认：当前 `runs/long_gen_1024` 使用 `data/bimmuda_long_1024`，**窗口 1024 token（64 小节）**，`max_len=1024`，T=128 扩散步；batch 32，250 epochs。
- 64 token 仅是旧短序列 baseline/对照（窗口长度），不是当前训练对象；不要把它和 T=128 步数混淆。
- 1024 token @120 BPM = 128 秒（约 2:08），满足 2 分钟目标。

## 2026-12-11 — 架构/论文调研要求
- 派 subagent 调研当前主流大模型架构，以及用户点名的 **MoE、稀疏注意力、Loop Transformer** 相关论文；结合我们 1024-token、484 窗口、17GB 显存的实际条件总结可用方案与参数规模。
- 同时检查此前是否调研过音乐生成模型论文；若覆盖不足，一并补充（符号音乐扩散、长序列生成、结构/重复、评估）。
- 产出综述与论文索引；不修改代码；记录来源，不虚构。
- 既有调研：D01 BiMMuDa、D02 SheetSage/Hooktheory、M01 D3PM、M02 Plasser 2023、Mittal 2021 等；需要补充 2024–2026 架构与长音乐生成。

## 2026-12-11 — 训练监控方式
- 不需要一直盯训练日志/逐 epoch 查询；训练期间优先做独立工作（代码、分析、文档）。
- 若没有可并行的独立工作，使用等待/后台通知，等训练结束再继续；避免无效轮询。
- 训练结果仍以 `history.json`/日志为事实源，结束后统一分析。

## 2026-12-13 — 下一轮研究规划
- 只查现有结果并调研同类工作，给出听感、拟合、鲁棒性、架构与超参曲线及 scaling law 建议，将 prompt 写入 Markdown。本轮不跑实验。

## 2026-12-20 — 期中报告草稿（Typst + Scholia）
- 用 `/writer` skill 与 Typst `scholia:0.1.0` 模板，基于仓库内容完成 `docs/` 下《音乐与数学》期中研究题（选题 3「旋律的扰动与重建」）报告；按 数据 → 模型（预处理/训练/推理）→ 生成旋律 → 统计规律（重复率、旋律轮廓等）→ scaling → 结论 组织，论文叙述风格，禁止防御性叙述。
- 配图全部用代码生成并保存绘图脚本；缺失原始数据的图（如 scaling CSV）先引用既有服务器输出图/数值。
- 在 master 基础上新建 `report/midterm-2026` 分支，已合并 `study/melody-structure` 与 `study/noise-perturbation-e069-e070`。
- 生成旋律章节：随机采样若干固定种子样本，观察不同噪声/遮盖程度下变化；听感描述先留白待用户补填；包含 Counting Stars 经典旋律片段重建。
- 先检查已有数据/产物，缺的才调用显卡；当前已有 1024 生成样本、重建 pack、Counting Stars 重建包与 scaling 图，无需重新推理。

## 2026-12-20 — 报告配图与前 3 章按顶会标准重做
- 配图只改 00–03 章对应的四张图（`fig00_data_pipeline`、`fig01_encoding`、`fig02_architecture`、`fig03_diffusion`），其余图不动。
- 要求参照顶会论文的模型架构图与数据处理管线图：细线、6pt 级字号、STIX 数学衬线、张量维度标注、克制配色；渲染后逐张目视检查溢出与错位。
- 摘要与第 1–3 章按顶会叙述风格重写：动机 → 差距（用自有对照实验数据支撑）→ 方法 → 贡献列表 → 全文组织；第 3 章重组为 3.1 形式化 / 3.2 去噪网络 / 3.3 训练配方与消融 / 3.4 长序列训练与选模 / 3.5 推理与评估协议。
- 新增数据管线图并接入第 2 章；图注与正文逐图对齐。

## 2026-12-20 — 按顶会架构图规范重画 00–03 配图
- 用户提供 OpenReview 论文 `https://openreview.net/pdf?id=HG9OHffO1h` 作为样式参考；该站点被浏览器验证拦截（403/Turnstile），改为在 arXiv 拉取 10 篇高引顶会论文的架构图/管线图作为对照：Transformer (1706.03762)、ResNet (1512.03385)、ViT (2010.11929)、BERT (1810.04805)、DDPM (2006.11239)、MaskGIT (2202.04200)、Mamba (2312.00752)、LLaMA (2302.13971)、Latent Diffusion (2112.10752)、DiT (2212.09748)。
- 归纳出的规范：细黑描边 + 粉彩填充（按模块语义分色）、张量形状写在框内、⊕ 运算符圆圈、弧形/旁路残差、×N 重复标记、虚线放大引线、底部图例定义线型语义、变体并排对照。
- 四张图（`fig00_data_pipeline`、`fig01_encoding`、`fig02_architecture`、`fig03_diffusion`）按该规范重画；图注同步更新；仍只改 00–03 章的图。

## 2026-12-20 — fig09 / fig09b 训练曲线簇与目录对齐
- 依据“训练曲线簇”要求（每条曲线 = 一次完整训练，簇内只差 width 或数据比例；x = 累计 token / steps / FLOPs；y = 固定 mask 的 val pitch CE / token CE），新增 `research/src/scaling_curves.py` 产出 `research/scaling/train_curves*.csv`，配图新增 fig09（2×2 两簇）与 fig09b（宽度簇 x = 6ND FLOPs）。
- 仓库切换到远程 `report` 分支（`docs/report/` Typst 报告 + `demos/` + `archive/` 新布局）后，把旧版配图包与 fig09/fig09b 迁入 `archive/legacy_report_figure_kit/`，路径改为 `demos/long_1024/` 与 `archive/legacy_report_figures_out/`；`research/scripts/{scaling_linux.run_all_linux}.sh`、根 README 与 `research/src/scaling_*.py` 文档同步更新；旧 LaTeX 草稿移入 `archive/legacy_report_tex_draft/`，diffusion_tutorial 本地数据移回 `demos/diffusion_tutorial/data/`。


## 2026-12-20 — 用 research/scaling 真实 CSV 重画 scaling 图并改写第 7 章
- 用 `research/scaling/{data_efficiency,model_width,train_curves}.csv` 重画 `fig14_scaling.png`（数据效率/模型宽度末端曲线），新增 `fig15_scaling_curves.png`（宽度簇与数据簇训练曲线）与 `fig16_scaling_flops.png`（宽度簇 x=6ND 估算算力）；绘图风格与当前 report 其他图一致（Arial、Okabe-Ito 配色、无内嵌标题、4 位小数标注）。
- 删除旧像素数字化脚本 `docs/report/scripts/digitize_scaling.py` 及产物 `docs/report/data/scaling_digitized.json`、`source_fig08_scaling.png`（git 可恢复）。
- 重写 `docs/report/sections/07_scaling.typ`（2 图 3 表，数值取 4 位小数并与 CSV 逐项核对），同步更新摘要、结论、附录、`docs/report/README.md` 与根 `README.md`（17 张图 fig00–fig16）；本地无 typst，未重编译 `main.pdf`。
