# 训练记录与存储规范（2026-12-11）

## 唯一事实源（每 run）
- `history.json`：逐 epoch 的 train/val loss、按噪声的 pitch CE、lr、耗时。**训练曲线以此为准。**
- `model_config.json`、`selection_pitch.json`、`selection_token.json`：模型结构与选模依据。
- `config.json`：训练参数。
- 汇总指标写入 `EXPERIMENTS.tsv` 与 `runs/*_eval/summary.csv/json`；文档只放摘要表，不复制整段日志。

## 日志去重与清理
- `*.log` 只是 stdout 的临时副本，与 `history.json` 重复；训练结束确认 `history.json` 完整后，保留最近一个阶段需要排查的日志，其余删除或压缩。
- 不把逐 epoch 日志粘进 Markdown；用链接/路径引用。
- 每类指标只有一个主文件；避免同时维护两份 CSV/JSON。若修正指标，旧文件改名保留为历史，不覆盖。
- 大型权重/音频（`.pt/.wav/.mid/.npz`）不入 git，见根 `.gitignore`。

## 当前长序列 run
- `runs/long_rec_1024/history.json`（训练中，结束后自动写入）。
- 终端日志：`runs/long_rec_1024.log`（临时，训练后按上述规则清理）。
