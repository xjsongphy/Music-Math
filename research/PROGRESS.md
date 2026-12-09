# PROGRESS

## 当前状态（2026-12-09 第 1 轮）
- [x] 阅读 PROGRAM.md，确认任务：欧美流行单声部旋律的离散扩散重建 + 无条件生成；OneRepublic 全部 holdout。
- [x] 环境盘点：CUDA 环境选 `ml`（torch 2.6.0+cu126, RTX 4070 Ti SUPER 17GB）。详见 `ENVIRONMENT.md`。
- [x] 发现已有课程旧代码 `第3题_旋律的扰动与重建/`（中国民歌、12 格/拍、96 事件窗、absorption diffusion、iid/markov 对照）。仅作参考，**不直接复用其数据域**；其扩散/评估思路可借鉴。
- [ ] 数据：BiMMuDa clone 中；Hooktheory 下载校验中。
- [ ] 数据 schema 调查（MIDI 轨、拍号、旋律轨、OneRepublic 条目）。
- [ ] 表示与数据管线（16 分音符网格，4/8 小节窗口，onset/HOLD/REST）。
- [ ] round-trip 测试。
- [ ] baseline 离散扩散训练。
- [ ] 冻结评估协议 + 重建/生成导出（MIDI/WAV/PNG）。
- [ ] 迭代改进。

## 恢复命令
```sh
cd "D:/大学/大四上/音乐与数学/Music&Math/research"
C:/Users/xjsongphy/miniconda3/envs/ml/python.exe -m src.prepare ...
C:/Users/xjsongphy/miniconda3/envs/ml/python.exe -m src.train --config configs/baseline.yaml
```
（具体入口随代码落地更新。）

## 未完成问题
- 数据可用规模、Hooktheory schema、BiMMuDa 旋律轨与拍对齐。
- 评估的 note-level 对齐方案（网格 token + 音符聚合）。
- CPU/GPU 预算：12 GPU 小时，≤20 次候选训练。

## 第 1 轮中期记录（2026-12-09 22:30 UTC+8）
### 已完成
- BiMMuDa 固定 commit `d9b2222`；4/4 单声部、16 分网格、64 步窗口；train/val/test/OneRepublic = 2996/458/338/27。
- 可逆 round-trip 通过（reencode_equal=1.0）。
- 吸收态离散扩散（T=128，线性 schedule，(T-t-1)/T 重加权）+ 三种网络（Transformer/TCN/Hybrid）。
- 对照：identity、iid、Markov；事件级原型（subagent，独立目录）。
### 关键数值（验证集，单步 argmax，非采样）
| 模型 | 10% pitch | 10% token | 50% pitch | 90% pitch |
| --- | --- | --- | --- | --- |
| 初始 baseline (T64, 4x128) | 0.199 | 0.724 | 0.167 | 0.103 |
| +T128+重加权 (pw0) | 0.287 | 0.743 | 0.223 | 0.103 |
| +pw4 | 0.375 | 0.685 | 0.323 | 0.223 |
| +pw4+移调增强 | **0.436** | 0.710 | 0.366 | 0.233 |
- 单批过拟合仅 0.281 pitch → 不是过拟合，是优化/表示瓶颈。
- 事件级表示低噪声无收益（0.273 vs 0.263 greedy @10%），重噪声略好（0.235 vs 0.175 @90%）。
### 正在做
- 三种架构对比（tr_big/tr_conv/tr_hybrid），结果写入 `runs/arch_compare.json`。
- 深度论文/代码调研 subagent（/mineru）与开源实现对照。
### 下一步
- 选架构 → 冻结新 baseline；跑完整 test + OneRepublic 重建 3 repeats。
- 无条件生成 32 条，导出试听包；检查记忆/最近邻。
- 若预算允许：8 小节窗口、复合拍号、置信度采样。

## 第 1 轮后半段（2026-12-09 23:00 UTC+8）
- 架构对比完成：Hybrid（3×Conv + 4L Transformer, d=192）最优；1-shot 验证 10% pitch 0.426/token 0.693（子集），全量 test 10% pitch 0.239/token 0.590。
- 完整 test/val/OneRepublic 评估已跑（one-shot 与 confidence 两种），CSV 列错位已修复。
- 发现生成密度 3.25 vs 真实 1.26 → 归因于 M02 重加权牺牲高噪声；已启动 `reweight=none` 与 `mix` 两个生成专用模型（Hybrid, pw0, transpose）。
- 新增：pitch-CE checkpoint、MaskGIT 置信度采样、top-k、HOLD 修复、生成分布报告脚本。
- 旧项目归档到 `archive/`。
- 下一步：生成专用模型对比 → 调温度/top-k → 导出试听包 → 3 seeds 复现。

### 生成质量修复（2026-12-09 23:01）
- 生成专用模型 `gen_mix`（hybrid, reweight=mix, pw0, transpose, best_token）把密度从 3.25 降到 1.17–1.18（真实 1.26），休止 0.31（真实 0.255），时值 0.65（真实 0.68）。
- top-k 扫描：k20 更级进/窄音域（span 9.5, stepwise 0.649），k40 更接近密度但音域 11.6；两包都导出供试听。
- 记忆检查：无精确重复；interval/rhythm 6-gram NN=0.007，与留出真实 val→train 0.0071 同量级。
- 试听包：`artifacts/gen_mix_k20`、`gen_mix_k40`、`recon_hybrid`。

### 评估修正与真实水平（2026-12-09 23:05）
- 修复两个评估缺陷：`--sampler` 未传入（one-shot 实际跑了随机采样）、每窗平均把缺失类别记 0。
- 改为 pooled/micro + macro；hybrid test 10% 真实为 **pitch 0.421 / token 0.699 / note F1 0.369**（此前误报 0.239/0.591/0.201）。
- test 50%: 0.351/0.630/F1 0.322；90%: 0.195/0.481/0.202。Val 10% 0.488。OneRepublic 10% 0.485、25% 0.414。
- 对照 Markov 10% pitch 0.046/token 0.466/F1 0.046；identity pitch 0。
- 战略审阅结论：生成过密是 pw 损失的 `q∝w·p` 固定点，不是采样器；已用 gen_mix 修复。后续优先：one-shot 解码、增强（bar-phase/inversion）、8 小节；不追架构/表示。
- v2 数据（窗口开头 HOLD→REST）已建，正在复训 hybrid；3 seeds 中 2026/2027 已复评，2028 训练中。

### 3-seed 复现（2026-12-09 23:08）
test pooled/micro，one-shot，mean±std（3 seeds）：
- 10%: pitch 0.422±0.001, token 0.699±0.001, note F1 0.372±0.003
- 50%: pitch 0.342±0.007, token 0.625±0.004, note F1 0.312±0.008
- 90%: pitch 0.202±0.006, token 0.483±0.005, note F1 0.204±0.003
- val 10%: pitch 0.491±0.002；OneRepublic 10%: 0.485（仅 seed 2026 跑该 split）
结论：重建性能跨种子高度稳定（std ≤0.008）。

### v2 边界实验（2026-12-09 23:10）
- v2（窗口开头 HOLD→REST，511 个窗口）训练 hybrid，与 v1 模型在 v2 test 上差异 <0.005（pitch .420 vs .423，token .696 vs .700，F1 .367 vs .372）。判定无收益，最终保留 v1。
- OneRepublic 3 seeds：10% pitch .520±.026、25% .441、50% .414、90% .227。
