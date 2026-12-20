# FINAL_DEMO — 直接从这里开始

打开 `index.html`（浏览器）即可按顺序试听，不需要进入 `research/runs/`。

> 注：`generated/`、`reconstruction/` 下的 WAV/MIDI 与 `models/*.pt` 只保留在本地，不随仓库分发；仓库内保留 PNG 预览、模型配置与指标。获取方式见 `models/README.md`。

## 推荐
- 纯生成先听：`generated/01_k20_00`、`03_k20_02`、`05_k20_04`、`07_k20_06`
- 重建先听：`reconstruction/01_test_mid`（普通 test，50%）、`04_onerepublic_mid`（Apologize，50%）
- 高噪声/失败案例：`reconstruction/03_test_high_noise`、`05_onerepublic_hard`

## 内容
- `generated/`：12 条固定代表（运行 seed 2026；10 条 top-k20 + 2 条 top-k40），WAV/MIDI/PNG。
- `reconstruction/`：6 个案例，每个含 reference / noisy / prediction 的 WAV/MIDI/PNG。
- `models/`：重建最优 `tr_hybrid_best_pitch.pt`、生成最优 `gen_mix_best_token.pt`、兼容 baseline `baseline_t128_best.pt` 及 config。
- `metrics/`：RESULTS、SEED_SUMMARY、ABLATION、generation JSON。

## 说明
- 选择规则预先固定（固定 seed / 固定案例），不是按指标或听感挑选“最好”。
- OneRepublic 两个案例仅用于私人课程研究，不再分发。
- 我未做主观听感判断；这里只提供可试听文件与符号指标。
