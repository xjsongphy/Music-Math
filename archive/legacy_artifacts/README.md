# 试听与研究产物索引（2026-12-09）

所有 WAV 使用同一程序化钢琴音色（BPM 110，MIDI program 0，峰值归一化 0.85）。
重建包中的 `reference` 是真实原旋律，`noisy` 是“缺失位置静音”的对照（不是扩散输入），`prediction` 是模型重建。
**未做主观听感判断**；下面只是索引与可核对的符号指标。

> 注：本目录为 2026-12-09 阶段产物；音频/MIDI 只保留在本地，不随仓库分发，仓库内只含索引、指标与 PNG 预览。

## 1. 纯生成（原创，建议先听）

| 目录 | 内容 | 说明 |
| --- | --- | --- |
| `gen_mix_k20/audio/00..15/` | 16 条，64 token（4 小节），seed 2026 | 生成专用模型（no-reweight=mix），top-k 20；分布最接近真实：密度 1.18、音域 9.5、级进 0.65 |
| `gen_mix_k40/audio/00..15/` | 16 条，同模型/top-k 40 | 音域更宽（11.6）、音程更大；作为多样性对照 |
| `*/index.csv` | 每条的文件、seed、note 数 | 可直接定位 MIDI/WAV/PNG |
| `*/generation.json` | 32 条统计 | valid/nonempty、密度、音域、级进、重复、最近邻 |
| `*/degenerate_reference.json` | 退化序列指标 | 用来判断指标是否能区分音乐 |

推荐试听顺序：`gen_mix_k20/audio/` 的 00、03、05、07、11、14；再听 `gen_mix_k40` 同编号对比。

## 2. 重建对比

`recon_hybrid/<split>/levelNN/<k>/{reference,noisy,prediction}`，`split ∈ {test, onerepublic}`，`level ∈ {10%,25%,50%,75%,90%}`，每档 8 个片段（共 80 个案例）。
模型：Hybrid（3×Conv + 4L Transformer, d=192），T=128，移调增强，pitch-CE checkpoint；采样：one-shot x0 argmax。

- 普通 test 例子：`test/level50/00..05`
- OneRepublic（Apologize / Counting Stars，私人课程用途）：`onerepublic/level50/00..05`
- 低噪声 `level10` 隐藏 token 很少（有时只有 4–7 个，pitch 指标波动大），主要用于看“是否原样保留可见音”。
- 高噪声 `level90` 不要求精确恢复；重点听节奏/轮廓是否合理。

`recon_hybrid/index.csv` 列出每个案例的 window_id、歌手、歌名、段落、隐藏数、单例 pitch/token/note F1/contour。**单例指标不是 pooled 主结果**；主结果见 `RESULTS.md`、`SEED_SUMMARY.md`、`ABLATION.md`。

## 3. 汇总数字

见 `RESULTS.md`、`SEED_SUMMARY.md`、`ABLATION.md`（由冻结 CSV/JSON 生成）。

关键事实（test，one-shot，pooled/micro，3 repeats）：
- 10% 噪声：diffusion pitch 0.421 / token 0.699 / note F1 0.369；Markov pitch 0.046 / token 0.466 / note F1 0.046；identity pitch 0。
- 50% 噪声：diffusion pitch 0.351 / token 0.630 / note F1 0.322；Markov pitch 0.037。
- 90% 噪声：diffusion pitch 0.195 / token 0.481 / note F1 0.202；Markov pitch 0.021。
- OneRepublic 27 窗口：pitch 0.485/0.414/0.396/0.229（10/25/50/90%）；token 0.682/0.655/0.623/0.457。
- 生成：valid（修复后）100%、nonempty 100%、无精确训练重复；最近邻 Jaccard ≈ 0.15–0.16。

> 2026-12-09 评估修正：早期报告的 10% pitch 0.239 是“每窗平均 + 随机揭盖被误当作 one-shot”的结果。修正 sampler 传递并改为 pooled/micro 后为 0.421。旧数字保留在 `runs/hybrid_eval_oneshot/`，不再作为主结果。

## 4. 重要限制

- 音高精确恢复仍是瓶颈；pitch class/±2 半音准确率明显高于精确值（test 25%：0.319 / 0.532）。
- 生成旋律音域偏宽、音程偏大（top-k 20 已缓解，但仍高于真实）。
- 统计接近不代表好听；请以试听为准。
- 训练时移调增强只用于 train；test/OneRepublic 保持原调。

## 5. 记忆/退化检查（自动指标，非听感）
- 32 条生成中 **0 条与训练窗口完全相同**；token 6-gram 最近邻 Jaccard 均值 0.15–0.16。
- 转调/节奏不变的 interval 6-gram 最近邻 Jaccard：生成 0.007（k20）/0.005（k40）；**留出真实 val→train 的自然水平是 0.0071**（max 0.2）。因此没有发现转调复制证据。
- 退化对照：随机 token（stepwise 0.29、音域 21、strict valid 0%）、单音（音域 0、repeat 0.98）、全休止（nonempty 0）、重复动机（最近邻 0.48）均被指标区分。
- 生成密度已从 3.25 修到 1.17–1.18（真实 1.26）；但音域/音程仍偏大（top-k 20 已明显缓解）。
