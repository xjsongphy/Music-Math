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

## 长序列阶段（2026-12-11 开始）
- 需求台账：`REQUIREMENTS_LOG.md`。硬目标约 2 分钟；参考 1024 token；直接/渐进训练优先。
- 完整歌曲数据：286 首（train 227 / val 31 / test 26 / OneRepublic 2）；1024 窗口 train 484 / val 59 / test 49 / OneRepublic 5。
- 已建 `data/bimmuda_long_{64,128,256,512,1024}`（连续完整歌曲窗口，非拼接；song-level split 不变）。
- 1024 直接训练已启动：`runs/long_rec_1024`（Hybrid 4×192, batch 32, 300 epochs, m02, pw4, transpose）。
- 新增：`src/long_data.py`、`src/long_analysis.py`、`src/long_gen.py`、`src/long_eval.py`。

### 1024 训练中断与恢复（2026-12-11 21:25）
- `runs/long_rec_1024` 在约 227/300 epoch 被后台终止；`best_pitch.pt`/`best_token.pt` 完整，`history.json` 已从终端日志重建（227 条）。
- 校验：`load_model(best_pitch.pt)` 成功，max_len=1024，2.59M 参数。
- 使用该 checkpoint 继续评估/生成；不再重复训练到 300（val pitch 已平台）。

### 1024 重建结果（2026-12-11）
test（one-shot，3 repeats）：pitch .715/.640/.519/.363/.266（10/25/50/75/90%），token .870/.838/.771/.674/.539，note F1 .653/.583/.464/.331/.235。
结构：自相似矩阵相关 .974/.923/.822/.629/.377；调性匹配 .993→.823；但精确重复小节比例预测 .37→.12，明显低于目标 .465。
OneRepublic：pitch .846@10%、.617@50%，结构相关 .987/.805。结论：局部音符与相似性结构可恢复，精确长程重复未恢复。

### 1024 生成结果（2026-12-11）
- 直接无条件生成 10 首（temp1.0, top-k20, 120 BPM, 1024 token = 128.5s；健康过滤 11 次尝试/1 拒绝）：
  density .783 (real .939), rest .457 (.388), span 19.4 (17.7), stepwise .582 (.628), interval 2.83 (2.22), offdiag .316 (.283), lag16 .315 (.308), high-sim .012 (.034), exact-dup .066 (.465), motif4 0 (.275), key share .98 (.893)。
  非空/合法 100%，NN 0.133，interval NN .004，无精确训练重复。
- 结论：局部音高/节奏与相似性几何接近真实；**精确重复动机和段落复现未学会**。
- 动机条件 ABAB 生成失败：nonempty 70%，offdiag .054，motif4 .04；不作为最终交付，仅作失败对照。

### 2 分钟生成与演示包（2026-12-11）
- 直接无条件生成 10 首健康样本：`artifacts/long_gen_final`（temp1.0, top-k20, 1024 token, 120 BPM = 128.5s；11 次尝试/1 拒绝）。
- 结构对比：生成 offdiag .316 / lag16 .315 / high .012 / 精确重复 .066；真实 .283/.308/.034/.465 → 相似性几何接近，精确重复不足。
- 动机条件 ABAB 注入失败（nonempty 70%，offdiag .054），已记录为负结果。
- 演示包：`LONG_DEMO/index.html`（10 生成 + 8 重建 + 自相似矩阵 + 指标/权重，216MB）。
- 架构候选实验中；窗口长度对照待跑。

### 架构调研结论（2026-12-11）
- 1024 数据约 0.5M unique tokens；当前 2.6M 参数已是 0.19 token/param，远低于数据充足比例；扩容到 12–14GB 无证据支持。
- 调研建议：Loop 优先（参数匹配 L2 对照）、稀疏需 per-bar 64 摘要（非 8 个块摘要）、MoE 只作负对照；不盲目放大。
- 实测 Loop（core2×4, 80ep）val pitch CE 2.59，明显失败，已拒绝。
- 已改为：Transformer L2 参数匹配对照 + 逐小节摘要稀疏 L3；MoE 待负对照。
- 大模型（d256/L6）仅保留脚本，暂不消耗预算；除非对照显示容量不足。

### 架构负结果收尾（2026-12-11）
- 参数匹配 Transformer L2（d192，80ep）：val pitch CE 2.82；test 10% pitch .136/token .401/F1 .112，50% .156/.377，90% .152/.350。显著失败。
- 逐小节摘要稀疏注意力（local128 + 64 per-bar，d192 L3，80ep）：val pitch CE 2.34；test 10% pitch .231/token .593/F1 .197，50% .205/.575/.189，90% .209/.496/.172；结构相关 .937/.665/.391。
- 两者都远低于 4L Hybrid（.715/.870/.653 @10%）。结论：在 484 个窗口上，**全局 4 层深度** 比 loop/稀疏局部更有效；不再扩架构，转入窗口长度对照。
- 已启动 `scripts/train_lengths.sh`：64/128/256/512 同配置（Hybrid 4×192, m02, pw4, transpose）训练+test 评估。

### 窗口长度对照（2026-12-11 完成）
- test one-shot，10% / 50% / 90% pitch：
  - 64: .403/.336/.187，token .708，F1 .359，结构相关 .875
  - 128: .459/.371/.227，token .758，F1 .412，结构相关 .915
  - 256: .510/.398/.218，token .794，F1 .464，结构相关 .936
  - 512: .595/.436/.230，token .823，F1 .535，结构相关 .953
  - 1024: .715/.519/.266，token .870，F1 .653，结构相关 .974
- 严格单调：上下文越长，局部音高恢复与长程结构同时提升。1024 不是单纯“窗口更长所以更好”，
  还多训练了 77 epochs；`runs/long_rec_512_more`（512→300ep）控制中。
- 生成对照待跑：各长度 mix/pw0 生成模型 + 10 样本/长度；直接 1024 的节奏动机重复为 0（真实 .358）。

### 渐进式训练（2026-12-11）
- `runs/long_prog_1024`：从 512 best_pitch 初始化，1024 窗口 150 ep，lr1.5e-4，m02/pw4/transpose。
- val 10% pitch .701 vs direct .676；test 10% .755/token .887/F1 .696/struct .978（direct .715/.870/.653/.974）。
- 50% pitch .531 vs .519，90% .272 vs .266。渐进式在验证与测试同时更好，且训练更省（150 vs 227 ep）。
- 结论：采用渐进式 checkpoint 作为长序列重建主模型；直接训练保留为对照。完整 5 级/3 repeats/OneRepublic 评估进行中。

### 层次化生成负结果（2026-12-11）
- 节奏模型（1024，d192，200ep）val token CE .233；无条件采样 onset 36–46%（真实 24.8%），无节奏动机重复。
- 直接 mask onset 填音塌缩（density≈0）；约束 onset 只输出音高后：
  - confidence 填音 → density 1.25、offdiag .638、17.3 exact-dup bars（机械重复）。
  - sample 填音 → offdiag .387、exact-dup 1.6 bars，但 density 1.25、span 34.8、interval 4.64。
  - 真实节奏 + sample 填音：节奏重复 .462，但 span 28.9、interval 5.37，说明填音阶段本身过跳。
  - onset 20–30% 拒绝采样：density 1.005、rest .337、offdiag .326，但 span 32.6、interval 4.11。
- 决策：保留代码与结果作为负结果；最终生成仍用直接 1024 模型。
- 生成窗口对照模型（64/128/256/512，mix/pw0，200ep）训练中；完成后跑 10 样本/长度与汇总。
