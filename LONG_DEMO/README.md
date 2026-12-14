# LONG_DEMO

打开 `index.html` 试听约 2 分钟（1024 token @120 BPM）的生成旋律、长旋律重建和自相似矩阵。

> 注：WAV/MIDI 与 `models/*.pt` 只保留在本地，不随仓库分发；仓库内保留 PNG 预览、模型配置与指标。

- `generated/`：10 条固定 seed 的 WAV/MIDI/Piano Roll。
- `hierarchical/`：层次化节奏→音高负结果（不作为最终交付，仅对照）。
- `structure/`：生成样本与真实参考的 bar-level 自相似矩阵。
- `reconstruction/`：未见 test/OneRepublic 长旋律在 25/50/75/90% 遮盖下的 reference/noisy/prediction。
- `models/`：长序列重建（渐进式）与生成 checkpoint。
- `metrics/`：长序列评估、窗口长度对照、结构指标与生成统计；`RESULTS.md` 为结果与限制说明。

生成模型与重建模型分开（reweight=mix/pw0 vs m02/pw4）。OneRepublic 仅私人课程研究。
