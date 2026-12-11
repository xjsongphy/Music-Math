# LONG_DEMO

打开 `index.html` 试听约 2 分钟（1024 token @120 BPM）的生成旋律、长旋律重建和自相似矩阵。

- `generated/`：10 条固定 seed 的 WAV/MIDI/Piano Roll。
- `structure/`：生成样本与真实参考的 bar-level 自相似矩阵。
- `reconstruction/`：未见 test/OneRepublic 长旋律在 25/50/75% 遮盖下的 reference/noisy/prediction。
- `models/`：长序列重建与生成 checkpoint。
- `metrics/`：长序列评估、结构指标与生成统计。

生成模型与重建模型分开（reweight=mix/pw0 vs m02/pw4）。OneRepublic 仅私人课程研究。
