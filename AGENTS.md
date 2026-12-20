# AGENTS.md — 本项目的唯一入口文档

> 本文件合并了 `research/Pop_Melody_AutoResearch_Prompt.md`（任务书）、用户的历次补充要求、环境、数据、协议、当前结果与命令。
> **以后只需先读本文件。** 细节与原始证据在 `research/` 下的分文档中，冲突时以本文件为准。
> 最后更新：2026-12-11。
>
> **当前阶段（2026-12-11）：长序列生成，硬目标约 2 分钟 / 参考 1024 token。**
> 需求台账：`research/REQUIREMENTS_LOG.md`（每条用户消息先记录后执行）。
> **当前长序列演示入口：`demos/long_1024/index.html`（1024 token ≈2 分钟，含纯生成、重建与自相似矩阵）。**
> 短序列阶段演示：`demos/short_64/index.html`。

---

## 1. 研究目标（不可替换）
欧美流行音乐（现代流行/流行摇滚，OneRepublic 为重点参照）**单声部旋律**的：
1. **拟合**：模型能否学会训练数据的序列规律（学习曲线、小样本过拟合诊断）。
2. **重建**：对未见歌曲，在不同破坏程度下恢复原旋律（音符级 pitch/onset/duration、轮廓）。
3. **生成**：从合法终态噪声出发，生成自然、连贯、有节奏/音程/重复结构的原创旋律。

三者不可互相替代。训练 loss 低 ≠ 生成好；重建好 ≠ 纯噪声生成好；统计好 ≠ 好听。
**当前不写课程报告/PPT。** 优先提高拟合、重建、生成质量，持续导出可试听的 MIDI/WAV/PNG 与索引。

## 2. 用户硬约束（优先级最高）
1. **CUDA**：训练/评估必须用 GPU（RTX 4070 Ti SUPER 17GB）。
2. **uv 环境**：唯一正式环境 `research/.venv`（uv 0.12.17 创建，torch 2.14.1+cu126）。正式命令一律 `research/.venv/Scripts/python.exe`。不再用 conda `ml` 环境跑正式实验。
3. **只用现成数据集**：BiMMuDa，不添加曲子/数据源（不引入 Pop-K/Lakh/Hooktheory 训练数据，不“补歌”）。训练期移调增强允许，但不是新增曲目。
4. **代码模块化**：数据/表示/模型/采样/评估/渲染/CLI 分离。
5. **及时记录**：机器、进展、TODO、环境、实验、假设、决策都要落盘。
6. **并行**：合理使用 subagent 做独立调研/原型；独立目录或 worktree，主 Agent 整合验证。
7. **参考现成工作**：下载论文并用 `/mineru` 读取，对照开源代码（网络结构、损失、拟合标准、指标）。
8. **不使用 pi/Kimi**；我是 QoderCN，subagent 也是 QoderCN 的 subagent。高级建议通过 QoderCN subagent 机制获取，不冒充特定模型输出。
9. **不擅自删除用户既有成果**（如 `第3题_旋律的扰动与重建/`）；需用户明确确认。
10. 不写课程报告；交付研究产物与试听文件。

## 3. 环境与设备
- OS Windows 10.0.26300；CPU 20 逻辑核；RAM 34GB；D 盘 118GB 空闲。
- GPU NVIDIA RTX 4070 Ti SUPER，17.17GB；驱动 CUDA UMD 13.5。
- Python：`research/.venv`（uv；Python 3.11.13；torch 2.14.1+cu126）。
- 依赖：numpy/scipy/matplotlib/pandas/mido/music21/pretty_midi/soundfile/pyyaml/tqdm/psutil/torch。
- **唯一仓库在项目根 `Music&Math/`**；`research/` 只是子目录。代码/文档/最终演示页入 git；`research/data`、`research/runs`、`.venv`、权重、WAV/MIDI 不入 git（保留在磁盘，见 `.gitignore`）。
- 预算：累计 12 GPU 小时、≤20 次有明确假设的候选训练（当前用量 <1 GPU 小时，训练极快：64 token、~1M 参数、300 epochs ≈ 3–4 分钟）。

## 4. 数据（BiMMuDa）
- 来源：`https://github.com/madelinehamilton/BiMMuDa`，commit `d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`（2026-03-31）。文章 CC BY 4.0；仓库无 LICENSE 文件；仅私人课程研究，不再分发。
- 单位：section 级人工主旋律 `<year>_<pos>_<k>.mid`；排除 `_full.mid`（重复拼接）。
- 仅 4/4：1,004/1,153 melody IDs；其他拍号（12/8、6/8、3/4、9/8）当前排除并计数。
- 单声部；<1/16 的释放缝隙合并到下一个 onset；无和弦。
- 网格：每四分音符 4 格（16 分），窗口 16 拍 = 64 步，步长 8 拍。
- 冻结划分（artist-disjoint，SHA-256 分桶）：train 2,996 / val 458 / test 338 / **onerepublic 27** 窗口；230/31/27/2 首歌。
- **OneRepublic 全部 holdout**（Apologize 2008_05、Counting Stars 2014_05）；不参与训练/选模。
- 清单：`research/data/bimmuda_4_4/{windows.npz,windows.jsonl,songs.csv,stats.json}`。
- 审计：113 个 section <4 音符、149 个非 4/4、19 个缺元数据、44 个过稀疏窗口。

### 长序列数据（2026-12-11）
- 完整 `_full.mid` 连续窗口；禁止跨歌拼接；song-level split 不变。
- 1024 token：train 484 / val 59 / test 49 / OneRepublic 5 窗口（187/24/21/2 首）。
- 64/128/256/512/1024 统计见 `research/data/bimmuda_long_*/stats.json`。
- 1024 token @120 BPM ≈ 128 秒（约 2:08）。注意：64 token 是窗口长度，T=128 是扩散步数，两者不同。

## 5. 表示
uint8 token：0 HOLD，1 REST，2 PAD，3 MASK，4..88 = MIDI 24..108 onset。
Round-trip 精确（`reencode_equal=1.0`，无非法 HOLD）。
事件级表示另有原型（`research/prototypes/event/`），低噪声无优势，保留作对照。

## 6. 扩散模型
- 吸收态（MASK）离散扩散，线性 schedule：累计遮盖概率 t/T，T=128。
- 反向：仍遮盖位置以 (t-1)/t 保持遮盖，否则从模型 x0 softmax 采样（吸收核的精确祖先后验）。
- 损失：遮盖位置 CE，按 (T-t-1)/T（M02）重加权，可再加音高权重 (1+pw)。
- 网络：双向 Transformer / 膨胀 TCN（FiLM）/ Conv+Transformer 混合；位置+小节拍位+时间嵌入。
- checkpoints：按验证集固定 t=0.1T 与 0.5T 的 **pitch CE** 选 `best_pitch.pt`；按 token CE 选 `best_token.pt`；`best.pt` 默认指向 pitch 最佳。
- 采样：精确祖先随机、greedy、one-shot argmax、MaskGIT 置信度揭盖（`confidence`，重建用逐点 argmax；`confidence_sample` 生成用采样）。

## 7. 评估协议（冻结 v1，改动需新版本并复跑 baseline）
- 噪声：10/25/50/75/90% token 遮盖，3 repeats，各方法共享 mask。
- 方法：identity（填 REST）、unigram iid、一阶 Markov、diffusion。
- 指标：遮盖位置 token/pitch-onset/REST/HOLD 准确率；pitch class、±2 半音、八度；**masked-only** note precision/recall/F1（onset 容差 1 格、音高精确）、duration MAE、contour；非法 HOLD；实际遮盖比例。
- 生成：32 固定种子、64 token；valid/nonempty、密度、音域、级进比、平均音程、n-gram 自重复、最近训练窗口 Jaccard、精确重复、调性估计；退化对照（随机/单音/全休止/重复动机）。
- 不利用 test/OneRepublic 选模；不以 oracle 挑选最好样本当主分数。

## 8. 当前结果（2026-12-09 修正后，test pooled/micro，one-shot x0 argmax）
| 模型 | 10% pitch | 10% token | 50% pitch | 90% pitch | 10% note F1 |
|---|---|---|---|---|---|
| T128 baseline（4×128, no reweight） | 0.245 | 0.729 | 0.199 | 0.084 | 0.294 |
| T128+重加权（pw0, 6×192） | 0.272 | 0.746 | 0.207 | 0.078 | 0.325 |
| +pw4+移调（6×192） | 0.410 | 0.686 | 0.326 | 0.205 | 0.359 |
| **Hybrid（最终重建）** | **0.422±0.001** | 0.699±0.001 | **0.342±0.007** | 0.202±0.006 | **0.372±0.003** |
- 对照：Markov 10% pitch 0.046 / token 0.466 / note F1 0.046；identity pitch 0。token 上 baseline/重加权模型更高（.729/.746），但 pitch 与 note F1 明显低于最终模型（Pareto 权衡，如实报告）。Val 10% hybrid pitch 0.491±0.002；OneRepublic 3 seeds：10% 0.520±0.026、25% 0.441、50% 0.414、90% 0.227（token 0.697/0.663/0.630/0.457，note F1 0.426/0.387/0.360/0.224）。
- **评估修正**：早期 0.239 是“每窗平均 + 错用随机采样”的偏差；已修 sampler 传递、pooled/micro 聚合与缺失类别的 0 填充。旧 CSV 保留在 `runs/hybrid_eval_oneshot/`，不作主结果。
- **v2 数据（窗口开头 HOLD→REST）无收益**：v2 模型 vs v1 模型在 v2 test 上 pitch 0.420 vs 0.423、token 0.696 vs 0.700、F1 0.367 vs 0.372（<0.005）。最终保留 v1；v2 作为边界处理审计。
- 单批过拟合仅 0.281 pitch → 不是过拟合，是优化/表示瓶颈。
- 事件级表示低噪声无收益（greedy 0.273 vs 网格 0.263 @10%）。
- 架构：Hybrid 最优，Transformer 8×256（test 10% .420）与 6×192（.431 val）在 1 SEM 内；TCN 略弱（.375）。
- 生成专用模型（reweight=mix, pw0, hybrid, top-k 20/40）密度 1.17–1.18（真实 1.26）；试听包 `archive/legacy_artifacts/gen_mix_k20`、`gen_mix_k40`。
- 记忆检查：0 精确重复；interval/rhythm 6-gram NN=0.007，与留出真实 val→train 0.0071 同量级。

### 长序列阶段结果（2026-12-11）
- 1024 token（64 小节，120 BPM ≈128 s）重建，**最终模型为渐进式 512→1024**（150 ep，从 512 best_pitch 初始化；val 10% pitch .709 > 直接 .676），test one-shot 3 repeats：
  - pitch 0.750/0.681/0.542/0.386/0.270（10/25/50/75/90%），token 0.886/0.851/0.782/0.679/0.550，note F1 0.692/0.621/0.489/0.348/0.241。
  - 自相似矩阵相关 0.977/0.932/0.830/0.656/0.386；精确重复小节比例预测 0.386/0.274/0.126/0.057/0.093（目标 0.465）。
  - OneRepublic：pitch 0.864@10%、0.648@50%；F1 .803/.581；结构相关 .988/.822；key match 1.0。
  - 直接 1024（227 ep）对照：pitch .715/.519/.266，F1 .653/.464/.235；渐进式在 val/test 同时更好。
- 窗口对照（test 10% pitch/F1）：64 .403/.359，128 .459/.412，256 .510/.464，512 .595/.535，512-300ep .630/.580，1024 .715/.653，渐进 1024 .750/.692；上下文收益与训练预算已拆分（512-300ep 见 180M tokens 仍低于 1024 112M）。
- **生成**：最终仍采用直接 1024 生成模型（reweight=mix, pw0, 250ep, temp1.0, top-k20）10 首 128.5s 样本；density .783（真实 .939）、rest .457（.388）、span 19.4、stepwise .582、offdiag .316（.283）、high-sim .012（.034）；精确重复小节 .066（真实 .465），4 小节节奏动机重复 0（真实 .358）。
- **层次化负结果**：节奏扩散模型 val token CE .233，但无条件生成 onset 36–46%（真实 24.8%）、无节奏动机重复；固定节奏后填音需要“onset 只允许音高”约束，否则塌缩到 HOLD/REST。约束后 confidence 填音机械重复（offdiag .638、17.3 精确重复小节/首）；sample 填音结构自然（offdiag .387、dup 1.6 小节）但 density 1.25、span 34.8、音程 4.64；按真实 onset 20–30% 拒绝采样后 density 1.005、rest .337、offdiag .326，但 span 32.6、音程 4.11。未作为最终结果。
- 架构最终结论：Loop/L2/稀疏均失败（E040–E042）；全局 4L Hybrid 仍是唯一可用主干；继续架构扩容无数据支持。
- 生成专用 1024 模型（reweight=mix, pw0, 250 ep）已完成；重建/生成 checkpoint 分开，见 `runs/long_gen_1024`。
- 架构候选已实测：Loop、TF-L2、per-bar sparse 均失败；MoE 因数据规模未作为主线，仅保留代码。
- 显存允许 12–14GB，但数据只有 484 个 1024 窗口；扩容需看 train/val gap，不盲目放大。
- 失败：rec 模型 m02/pw4 直接无条件生成密度 3.68、offdiag 0.78；已改用 pw0/mix 生成模型。
- 架构调研（`REVIEWS/architecture_survey_2026-12-11.md`）：0.5M unique token / 2.6M 参数 → 不建议 12–14GB 扩容；Loop 优先、稀疏需 64 个 per-bar 摘要、MoE 只作负对照。
- 实测 Loop core2×4 在 80ep val pitch CE 2.59，失败；已改参数匹配 Transformer L2 + per-bar 稀疏 L3。

## 9. 常用命令（在 `research/` 下）
```sh
PY=.venv/Scripts/python.exe
$PY src/selftest.py
$PY src/cli.py prepare --root data/bimmuda --out data/bimmuda_4_4_v2
$PY src/cli.py roundtrip --data data/bimmuda_4_4 --out runs/roundtrip
$PY src/cli.py train --data data/bimmuda_4_4 --out runs/<id> --epochs 300 --batch 64 \
    --width 192 --layers 6 --lr 2e-4 --pitch-weight 4 --transpose --arch transformer --device cuda
$PY src/cli.py evaluate --data data/bimmuda_4_4 --model runs/<id> --out runs/<id>_eval \
    --levels 0.1 0.25 0.5 0.75 0.9 --repeats 3 --methods diffusion identity iid markov \
    --splits test val onerepublic --sampler confidence
$PY src/cli.py pack --data data/bimmuda_4_4 --model runs/<id> --out artifacts/<id>_pack \
    --splits test onerepublic --levels 0.1 0.5 0.9 --n 12
$PY src/cli.py generate --data data/bimmuda_4_4 --model runs/<id> --out artifacts/<id>_gen \
    --n 32 --length 64 --export 16 --sampler confidence_sample
```
恢复训练：同一 `--out` 会新建目录；不要覆盖旧结果。checkpoint 在 `runs/<id>/best_pitch.pt`、`best_token.pt`。

## 10. 仓库与文档地图
- 训练记录规范：`research/LOGGING.md`（history.json 为唯一曲线来源；.log 去重清理）。
- 用户消息要点：`research/REQUIREMENTS_LOG.md`（先记录再执行）。
- **仓库根**：`Music&Math/`（唯一 `.git`）；`research/data`、`research/runs`、`demos/short_64/generated|reconstruction|models` 为本地大文件，不入库。
- 旧嵌套仓库历史已打包到 `archive/research_history_2026-12-10.bundle`（备份，不参与日常 git）。
- `AGENTS.md`（本文件，唯一入口）
- `research/PROGRAM.md`（任务书原文）、`PROTOCOL.md`（冻结协议）、`HYPOTHESES.md`（假设树/决策）
- `research/EXPERIMENTS.tsv`（实验台账）、`PROGRESS.md`（进展/恢复命令）、`TODO.md`
- `research/ENVIRONMENT.md`、`USER_REQUIREMENTS.md`（附加要求逐条状态）
- `research/REFERENCES.md`、`research/REVIEWS/`（文献/代码证据、独立审阅）
- `research/data/`（BiMMuDa、论文 PDF/提取、不提交）、`research/runs/`（每 run 的 config/log/ckpt/指标）、`research/artifacts/`（本地中间试听包）
- `docs/report/`（报告 `main.typ`/`main.pdf`、按章 `sections/`、配图 `figures/`、脚本 `scripts/` 与统一试听材料 `assets/`）
- `docs/studies/`（`melody-structure/` 与 `noise-perturbation/` 协作研究材料）
- `demos/`（`long_1024/`、`short_64/`、`diffusion_tutorial/`）
- `archive/`（旧课程项目、`legacy_artifacts/`、旧 `legacy_report_figure_kit/`、`legacy_report_figures_out/` 与旧 LaTeX 草稿 `legacy_report_tex_draft/`）

## 11. 已确认的失败/边界
- Hooktheory 快照下载不完整（20MB 预期，gzip 损坏）；仅 BiMMuDa，不依赖 Hooktheory。
- 旧课程项目已归档到 `archive/第3题_旋律的扰动与重建/`（未删除；其 MusicXML/ABC 读取器可复用）。新框架更系统，但不含这些读取器。
- 未做主观听感判断；只报告符号统计与可供试听文件。
- 长序列精确动机重复仍是主要边界；重建已较强（渐进 1024 test 10% pitch .750、F1 .692）。
- 层次化节奏→音高未改善结构且局部更差；直接生成保留为最终生成交付。

## 12. 下一步（滚动）
1. 完成 64/128/256/512 生成专用模型与 10 样本/长度的生成质量对照（进行中）。
2. 把生成对照表/图并入 `demos/long_1024` 与 `WINDOW_STUDY.md`，重建 demo 并做链接检查。
3. 若仍有预算：给高密度生成做更系统的采样校准；否则冻结当前交付并提交。
4. 每次实验更新 `EXPERIMENTS.tsv`、`PROGRESS.md`、`HYPOTHESES.md`；最终审计见 `FINAL_AUDIT_LONG.md`。
