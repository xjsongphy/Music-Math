# 音乐结构实验 · 本机操作手册

> 随附的脚本仅供查阅，完整复现需要原项目、环境和数据。阅读材料与试听无需安装环境。

以下命令在新克隆的 `Music-Math` 根目录用 PowerShell 运行。分支为 `study/melody-structure`，基线为 `d4758e1`。本页记录已落实的实验口径，优先于设计稿中的环境和文件现状。

[组内听析](LISTENING_GUIDE.md) ｜ [实验记录](MELODY_RESULTS.md)

## 本机训练与复现

第一轮本机训练目录为 `research/runs/personal_01`。两阶段都以固定验证掩码下 10% 和 50% 的起音音高交叉熵均值最小为准。512 格阶段使用前 128 个验证窗口，1024 格阶段使用全部 59 个。后者从前者的 `best_pitch.pt` 继承参数和前 512 个绝对位置嵌入，新增位置保持随机初始化，重新建立优化器。每阶段 150 轮，batch 32，seed 2026。加权训练损失与验证音高交叉熵的分母和权重不同，不宜直接作差。

要重新训练时，在仓库根目录运行下列 PowerShell 命令。用新编号保存，训练入口拒绝覆盖已有目录。直接复用已有模型时，跳过含 `--train` 的命令并改用现有目录。若只缺常规评估，去掉 `--train` 即可。完整训练记录由 `history.json` 提供，目录中的权重、逐窗数据与试听文件仅保存在本机。

```powershell
Set-Location research
$py = '.\.venv\Scripts\python.exe'
$run = 'runs/personal_02'
$out = 'artifacts/melody_structure/personal_02'
$env:TEMP = $env:TMP = (New-Item -Force -ItemType Directory runs/local/temp).FullName
$env:MPLCONFIGDIR = (New-Item -Force -ItemType Directory runs/local/mpl).FullName
if (!(Test-Path data/bimmuda_long_512/windows.npz)) {
    & $py src/long_data.py --out data/bimmuda_long_512 --length 512 --stride 256
}
& $py src/melody_fit.py --run $run --train
if ($LASTEXITCODE) { throw 'Training or evaluation failed' }
& .\scripts\run_melody_study.ps1 -Mode reconstruct -Model "$run/rec_1024" -Batch 16 -Trajectory -Out $out
& $py src/melody_fit.py --run $run --study $out
if ($LASTEXITCODE) { throw 'Cross-check failed' }
& $py src/verify_melody.py $out
Set-Location ..
```

[复现入口](src/melody_fit.py) 调用原项目 `cli.py train`、`long_eval.py`。完成独立实验后，`--study` 检查权重摘要、输入数据和每档按窗口合计的音高与 token 准确率，并把训练和评估图加入试听页。全局准确率按遮盖位置汇总，三个音乐问题的统计先在曲内计算，再给各曲等权。两者不能直接相减。

## 独立生成与三组对比

[三组统计](04-generation/summary.csv) ｜ [研究报告材料](MELODY_RESULTS.md)

本机已训练的生成权重为 `runs/personal_01/gen_1024/best_token.pt`。这一步用上一节自训的渐进重建模型初始化，权重保存到独立目录。原模型的 `best_pitch.pt` 保留。普通的 `best.pt` 是按音高选出的副本，不用于本次生成。

下面命令从仓库根目录运行。复用权重可以直接生成另一套独立文件，固定种子和原有掩码不变，新目录不可与已有结果重名。首次从头复现前需完成上一节的重建训练、原始评估和实验缓存。

```powershell
Set-Location research
$py = '.\.venv\Scripts\python.exe'
$env:TEMP = $env:TMP = (New-Item -Force -ItemType Directory runs/local/temp).FullName
$env:MPLCONFIGDIR = (New-Item -Force -ItemType Directory runs/local/mpl).FullName
$env:PYTHONUTF8='1'
$run = 'runs/personal_01'
$study = 'artifacts/melody_structure/personal_01'
$out = 'artifacts/melody_structure/generation_02'
if (!(Test-Path "$run/gen_1024")) {
    & $py src/cli.py train --data data/bimmuda_long_1024 --out "$run/gen_1024" --epochs 250 --batch 32 --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 0 --transpose --arch hybrid --reweight mix --max-len 1024 --seed 2026 --device cuda --init-from "$run/rec_1024/best_pitch.pt"
    if ($LASTEXITCODE) { throw 'Generation training failed' }
}
& $py src/melody_generate.py --run $run --study $study --out $out
if ($LASTEXITCODE) { throw 'Generation study failed' }
Set-Location ..
```

- [采样](src/melody_generate.py) 调用项目的 `generate_batch`。32 个 seed 依次为 2026000–2026031。没有密度过滤、人工剔除或补抽。分别保存生成与旧重建网络同条件采样的 `generated.npz` 和 `control.npz`，各自含 `raw`、`tokens`、`seeds`。先记录非法特殊符和孤立延音，再按静音渲染。原始数据始终保留。
- [三组统计](src/melody_groups.py) 对齐每曲初始窗口和真实拍号，裁取 60 小节。生成曲从模型网格 0 开始。整段重建含可见和恢复部分。真实和重建按歌曲、生成按种子汇总。缺失观测不填零。曲内若部分重复无可用事件，仅对有效重复求均值，计数保存在 `units.csv`。
- [谱例与完整音轨](src/melody_gallery.py) 和 [统计图](src/melody_generation_plots.py) 均读取缓存。真实与 50% 重建提供 60 小节试听，取第 1 次遮盖。生成保留 64 小节。比较表中 `control` 指旧重建网络单独从全遮盖采样，与 `rec50` 的原曲条件重建不同。
- `--stage sample` 只在新目录生成。已有采样时，可依次用同名 `--out` 及 `--stage compare`、`--stage export`、`--stage verify` 重算图表、导出乐谱音频和验收。后几个步骤会更新该目录中相应派生文件，保留原始采样。

## 浏览和检查

- [前向遮盖统计](01-data/test/mask_expectation.csv) 为本机私有成果。先看测试集，再切到 OneRepublic 留出示例。各窗口的确认信息保存在 `windows.json`。所有 MIDI、WAV、谱例、数据和逐事件表仅存本机，GitHub 上的链接不会附带这些文件。
- 示例取预定顺序中前两首有合格事件的歌，每题四小节，120 BPM，同音色。内容来自人工主旋律 MIDI，无伴奏。橙色是遮盖的静音示意。段首无法延续的音及失去前序起音的延音按静音处理，另记入 `media.json`。原曲与遮盖版的声音差异不代表模型恢复效果。
- `study_01/onerepublic/motif2/` 是 Counting Stars 第 58–61 小节。参照为第 18–21 小节，可看 `context/score.svg`。同曲 `turn2/` 在第 19 小节第 8 格有下降两半音再上升两半音的波谷。`beat2/` 第 2 小节第 8 格起音延至第 9 格。小节和格子在谱例说明中从 1 起算，CSV 相位从 0 起算。这些案例未用于选模。
- 运行 `& .\research\scripts\run_melody_study.ps1 -Mode check` 检查环境、数据、自检及单元测试。直接运行文件存在性检查可用 `& .\research\scripts\check_melody_inputs.ps1`。
- 本地 uv、托管 Python 及缓存位于 `research/runs/local/`，不要将其随普通缓存移走。正式解释器为 `research/.venv/Scripts/python.exe`。环境由 `uv.lock` 冻结，新增 Verovio 6.4.1。重建环境用 `& .\research\scripts\run_melody_study.ps1 -Mode setup`，不用切换系统 Python。换机需先安装 uv。此脚本将临时目录和缓存指向项目 F 盘，结束后恢复环境变量。

## 各入口互相独立

```powershell
# 查看原曲、检查重复动机和抽取掩码，无需任何权重
& .\research\scripts\run_melody_study.ps1 -Mode originals

# 局部参照，单独输出
& .\research\scripts\run_melody_study.ps1 -Mode markov -Batch 4

# 默认优先读取已完成的 personal_01，亦可显式传 -Model runs/long_prog_1024
& .\research\scripts\run_melody_study.ps1 -Mode reconstruct -Split val -Batch 1
& .\research\scripts\run_melody_study.ps1 -Mode reconstruct -Batch 1

# 可选，独立示范一条反向轨迹，同时读取原生成批次做节拍分析
& .\research\scripts\run_melody_study.ps1 -Mode reconstruct -Trajectory -Generated artifacts/long_gen_final/generated.npz
```

所有相对输入和输出路径在脚本内均以 `research/` 为基准。默认创建带时间戳的新目录，也可用 `-Out` 指定未使用的路径。不要指向旧实验。默认覆盖 val、test 和 onerepublic 三个集合。`-Trajectory` 只为首个集合生成一条重建网络的祖先采样轨迹。它独立于前向遮盖示意和 one-shot 重建，不作为专业生成模型的结果。若只有新生成样本，可对 originals 模式传入 `-Generated`。


## 数据与指标

固定 BiMMuDa 版本 `d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`。Windows 上已有 `research/data/bimmuda`。如换机，以下命令适用于尚未创建这些目录的新环境。

```powershell
Set-Location research
git clone --no-checkout https://github.com/madelinehamilton/BiMMuDa.git data/bimmuda
git -C data/bimmuda checkout --detach d9b2222f723432ab1b6474cf059d9c9c1e1f73fe
& .\.venv\Scripts\python.exe src/cli.py prepare --root data/bimmuda --out data/bimmuda_4_4
& .\.venv\Scripts\python.exe src/long_data.py --root data/bimmuda --out data/bimmuda_long_1024 --length 1024 --stride 512
```

- 检查原始拍号事件，弱起曲从首个完整 4/4 小节开始编号。中途变拍或原点不明的曲目只参加不依赖拍位的转折分析与全窗复核。模型输入顺序和原始位置编码保持不动。统计区分模型网格位置与音乐拍位。各曲判断可查 `meter_all.csv` 与分集的 `meter.csv`。生成网格沿用模型原点。
- 标准掩码与队友 long_eval 一致，按 split 各自初始化 2026，五档遮盖按顺序各三次。保留原始全窗口计数供复核。新分析使用绝对位置去重，优先选距边界更远的完整事件，先在每首内合并三次计数，再逐曲等权。95% 区间按歌曲重采样 2,000 次，低于 5 首只看逐曲值。每个不同条件只评被遮位置。主档 50%，其他档观察趋势。
- 动机主分析为四小节，另有独立的两小节探索组。A 与 A′ 逐格相同，窗口内恰出现两次，B 为匹配的不同片段。每个目标在同一档三个条件的遮盖预算相等，目标掩码完全相同，只交换 A 和 B 对应起音。盲听只播放 A′。主指标为保留组减破坏组的准确率差，另报真值 log 概率差。随机对照可能恰好与某组一致。普通遮盖实验与配对实验分开存储。
- 转折按相邻三个原始起音分类，中心被遮且邻音可见为主分析。最多相隔八格且中间不跨至少四格的连续休止。按较大的相邻音程分层。原峰值减预测、预测减原谷值为向内偏移，单位半音。漏起音计入未保持，不填充为假音高。分母为 0 时平滑系数留空。辅助采样从同一 logits 独立抽取，每个重复一个随机种子。它不等于完整反向采样。
- 节拍主分析按每小节 16 格计算原始起音率、二元熵、隐藏位置的起音 F1、原始起音音高准确率和起音被识别后的条件音高准确率。拍间起音连续延到下一拍头记一次跨拍延音，事件中任意位置被遮才评估。这个操作定义未涵盖所有音乐学切分。训练集各拍位起音率低于 50% 时，多数类预测只输出非起音，不能单看其准确率。
- [局部对照](src/melody_markov.py) 使用训练集 484 个原始窗口在 CUDA 上统计一阶转移频率，排除跨窗跳转并对合法 token 做加一平滑。对缺失位置，若最近两侧可见值为 a 与 b，距离为 u 与 v，则按 `P^u[a,k] × P^v[k,b]` 对候选 token k 归一化并取最大值。单侧缺失用初始分布或无约束。它不使用重复标注，也不认识相隔很远的 A。此处计算逐位置条件众数，与队友短序列 Markov 随机采样的结果不能直接比较。

## 结果路径与听辨

- `original_grid.csv`、`original_events.csv`、`mask_expectation.csv` 配有 PNG 与 SVG。每个原始峰谷有 r(1−r)² 的概率满足主分析入组条件。一个跨拍事件横跨 d 格，被扰动概率为 1−(1−r)^d。重叠事件无需独立即可相加求期望，不能当作独立歌曲计算区间。
- `ordinary_masks.npz` 的第 0 轴依次为五档 × 三次。`pair_masks.npz` 按 keep、hide、random 顺序打包，用 numpy.unpackbits 沿末轴展开，和 `pair_masks.csv`、`pairs.csv` 对应。
- 有模型或对照时，`predictions/` 内保留每格原曲、掩码、预测、真值 log 概率、起音概率和前三候选。动机预测按 `cache_index` 查找，使用相同配对掩码。完整窗口求和可查 `pooled_window_counts.csv`。主结果查 `recon_contrasts.csv`、`recon_songs.csv`、`recon_grid.csv`、`recon_motif.csv`、`recon_turns.csv` 和 `recon_sync.csv`。单次抽样的转折分析放在 `single_draw/`。
- 本次组内听析使用[四组听感指南](LISTENING_GUIDE.md)，不收集问卷。

## 补充采样复现
按上文先在新目录生成主样本和媒体。然后在 research/ 下运行下列命令。若已有 random_reveal 目录，程序会拒绝再次采样。
```powershell
& .\.venv\Scripts\python.exe src/melody_sampler_check.py --out artifacts/melody_structure/generation_02
& .\.venv\Scripts\python.exe src/melody_generate.py --out artifacts/melody_structure/generation_02 --stage verify
```
[生成采样对照](04-generation/random_reveal/comparison.csv) 使用 32 个与主条件相同的种子，变动揭盖规则，保存另一份独立的原始输出及修复后序列。
