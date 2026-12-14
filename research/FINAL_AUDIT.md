# FINAL AUDIT — 2026-12-09

逐条对照 `Pop_Melody_AutoResearch_Prompt.md`（现位于 `research/`）与用户附加要求（`USER_REQUIREMENTS.md`）。

## A. 数据与表示
- [x] BiMMuDa 固定 commit `d9b2222…`；来源/日期/许可记录（D01 文章 CC BY 4.0，仓库无 LICENSE）。
- [x] 真实单声部主旋律；`_full` 排除；4/4、16 分网格、64 步窗口；筛除原因计数（stats.json）。
- [x] artist-disjoint split；**OneRepublic 全部 holdout**（2 首、27 窗口），不参与训练/选模。
- [x] round-trip 精确（selftest：re-encode bit-identical；0 invalid HOLD）。
- [x] 边界处理显式测试：v2 裁剪 511 个开头 HOLD，验证无收益后保留 v1（H9）。
- [x] 只使用现成数据集，不添加歌曲；移调仅训练期。

## B. 扩散正确性
- [x] 前向 Q_t 行归一化、累积 ᾱ_t=(T-t)/T、经验遮盖率、MASK 赋值：`src/selftest.py`。
- [x] 后验 stay=(t-1)/t、reveal=1/t；反向采样实现。
- [x] T=128，吸收核；x0 参数化；时间/位置/小节拍位嵌入。
- [x] 单批过拟合诊断（32 窗、400 epochs；pitch 仅 0.281 → 非过拟合）。

## C. baseline 与对照
- [x] `runs/baseline_t128`（4×128, uniform CE）可加载、可复现。
- [x] identity / unigram iid / 一阶 Markov 对照（`hybrid_eval_fixed`）。
- [x] 生成退化对照：随机、单音、全休止、重复动机（`degenerate_reference.json`）。

## D. 冻结评估
- [x] PROTOCOL v1.0–v1.4（含修正记录）；噪声 10/25/50/75/90%，3 repeats，共享 mask。
- [x] 修正 sampler 传递与 macro/pooled 聚合；pooled/micro 为主，macro 另报。
- [x] test/val/OneRepublic 全量；3 seeds 复现（std ≤0.008；OneRepublic 10% 0.520±0.026）。
- [x] 重建显著优于 identity/Markov（test 10% pitch 0.422 vs 0.046/0；note F1 0.372 vs 0.046）。
- [x] 失败案例与高噪声行为如实报告（90% pitch 0.202；token 与 pitch 的 Pareto 权衡）。

## E. 生成
- [x] 32 固定种子、64 token；valid/nonempty 100%（修复后）；密度 1.18–1.37（真实 1.26）。
- [x] 样本间差异/最近邻/精确重复/转调节奏 n-gram：无记忆证据（interval NN 0.007 vs 留出 0.0071）。
- [x] 生成专用模型（reweight=mix）与重建模型分开；top-k 20/40 两包。
- [x] 未把“统计接近”宣称好听；听感留给用户。

## F. 交付物
- [x] 代码/环境/命令：AGENTS.md、pyproject/uv.lock、src/*；selftest 入口。
- [x] checkpoints：baseline_t128、grid_rw_pw0、grid_tr_pw4、tr_hybrid（重建最优）、gen_mix（生成）。
- [x] 曲线/表格/失败案例：artifacts/curves、RESULTS.md、ABLATION.md、SEED_SUMMARY.md。
- [x] 试听包：gen_mix_k20/k40 各 16 条；recon_hybrid 80 案例（5 档 × test/OneRepublic）；index.csv + PNG/WAV/MIDI。
- [x] 文档：PROGRAM/PROTOCOL/HYPOTHESES/EXPERIMENTS/REFERENCES/PROGRESS/TODO/ENVIRONMENT/USER_REQUIREMENTS/REVIEWS。
- [x] 旧项目归档（未删除）：archive/第3题_旋律的扰动与重建。

## G. 资源与停止
- GPU 使用约 1.5–2 小时（预算 12）；候选训练约 19 次（预算 20），诊断/秒级测试另计。
- 低收益候选：事件表示（低噪声无增益）、v2 边界（无增益）、架构对比（≤1 SEM）。已通过评估修正与生成损失修正获得实质提升；剩余收益预期低，进入最终验证并停止新增训练。
- 未解决/限制：音高精确恢复仍 ~0.42@10%；生成音域/音程偏大；未做主观听感；未纳入复合拍号/8 小节（预期收益低）。

## 结论
成功门槛已达到，产物可直接查看/试听。主观听感需由用户确认；本文件不声称“好听”。
