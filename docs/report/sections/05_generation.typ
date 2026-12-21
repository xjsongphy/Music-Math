#import "@preview/scholia:0.1.0": *
#import "../macros.typ": *

= 生成旋律与听感

== 无条件生成样本

生成模型从全 MASK 的 1024 token 序列出发，经 128 步反向采样得到 10 首约 128.5 秒的旋律，对应仓库 `demos/long_1024/generated/00`–`09`（包含 WAV、MIDI 与钢琴卷帘 PNG）；报告使用的 4 首试听音频与 MIDI 已集中在 `docs/report/assets/generated_1024/`。从 10 首固定种子样本中选取 4 首（样本 00、03、05、07；表中种子为生成脚本记录值，因 1 次拒绝，实际尝试种子不一定紧凑连续）展示于@fig:gen-samples，其统计量列于@tab:gen。4 首样本展示了生成分布的不同形态：样本 00 稀疏而音域宽（密度 0.418、音域 28 半音），样本 03 密集且级进比例高（密度 1.188、每拍起音数超过 1），样本 05 密度与休止比例居中（0.812、0.602），样本 07 稀疏且重复性较强（密度 0.438、相邻音程均值较小、自相似 offdiag 0.516）。10 首样本总体平均密度 0.783、休止占比 0.457、音域 19.4 半音、级进比例 0.582、平均相邻音程 2.83 半音；真实 1024 token test 对应为密度 0.939、休止 0.388、音域 17.7、级进 0.628。生成样本全部为非空合法序列，无残留 MASK/PAD，与训练窗口无精确相同序列；音程/节奏 6-gram 最近邻 Jaccard 为 0.004，与留出真实 val→train 的 0.007 同量级。

#figure(
  align(center, table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    table.hline(stroke: 0.8pt),
    table.header([样本], [记录种子], [音符数], [密度], [休止占比], [音域（半音）], [级进比例], [自相似 offdiag]),
    table.hline(stroke: 0.45pt),
    [00], [2026000], [107], [0.418], [0.570], [28], [0.443], [0.199],
    [03], [2026003], [304], [1.188], [0.262], [23], [0.554], [0.365],
    [05], [2026005], [208], [0.812], [0.602], [16], [0.667], [0.318],
    [07], [2026007], [112], [0.438], [0.525], [11], [0.784], [0.516],
    table.hline(stroke: 0.8pt),
  )),
  caption: [四首 1024 token 生成样本的统计量（完整 64 小节，约 128.5 秒）。自相似 offdiag 为小节自相似矩阵非对角均值。],
) <tab:gen>

#figure(
  image("../figures/fig07_generated_samples.png", width: 100%),
  caption: [从 10 首 1024 token 生成样本中选取的 4 首完整钢琴卷帘（样本 00、03、05、07）。横轴为十六分音符网格，1024 格对应 64 小节。],
) <fig:gen-samples>

以下为试听留白（对应音频：`docs/report/assets/generated_1024/sample00.flac`、`docs/report/assets/generated_1024/sample03.flac`、`docs/report/assets/generated_1024/sample05.flac`、`docs/report/assets/generated_1024/sample07.flac`；也可打开 `demos/long_1024/index.html` 试听并查看自相似矩阵）。

#listen-line[样本 00 听感描述（待补）]
#listen-line[样本 03 听感描述（待补）]
#listen-line[样本 05 听感描述（待补）]
#listen-line[样本 07 听感描述（待补）]

== 不同噪声程度下旋律的变化与 Counting Stars 片段重建

第 4.1 节@fig:recon-examples 已给出 test 集窗口 `2024_4#336` 前 16 小节在 25/50/75/90% 遮盖下的原旋律、遮盖输入与重建对比。结合钢琴卷帘可以观察到：25%–50% 遮盖时重建保留原曲的乐句轮廓、休止布局与重复音型；75% 时起音位置大体保持而音高开始向邻近音偏移；90% 时输入可见音符极少，重建趋向密集重复的邻近音进行，长音与休止减少，该样本音高准确率由 0.64 降至 0.25、音符 F1 由 0.59 降至 0.21。对应试听文件位于 `docs/report/assets/reconstruction_test/level{25,50,75,90}/{reference,noisy,prediction}.{flac,mid}`，各档听感留白如下：

#listen-line[test 示例 25% 遮盖听感（待补）]
#listen-line[test 示例 50% 遮盖听感（待补）]
#listen-line[test 示例 75% / 90% 遮盖听感（待补）]

作为留出艺人的经典旋律片段，@fig:counting-stars 展示 Counting Stars 开头副歌（窗口 `2014_5#0`，前 12 小节，对应「Lately I've been...」乐句）在 25/50/75/90% 遮盖下的重建，逐档指标列于@tab:counting。25% 遮盖时重建保留原曲的起音位置与大部分音高，片段音高准确率 0.770、token 准确率 0.857、音符 F1 0.722；50% 遮盖时乐句轮廓与重复音仍清楚，音高准确率 0.597、音符 F1 0.494；75% 与 90% 遮盖下输入仅剩零星起音，重建退化为相邻音的密集重复，音高准确率降至 0.304 与 0.156、音符 F1 降至 0.317 与 0.147。该片段音频与 MIDI 位于 `docs/report/assets/reconstruction_counting_stars/level{25,50,75,90}/`；渐进式主模型在 OneRepublic 留出集 5 个窗口上的汇总结果见@tab:recon（10%/50% 音高 0.864/0.648）。

#figure(
  image("../figures/fig06_counting_stars.png", width: 100%),
  caption: [Counting Stars 经典副歌片段（窗口 2014_5#0，前 12 小节）在 25/50/75/90% 遮盖下的重建。每行依次为原旋律、遮盖输入与重建，行首给出该片段音高准确率与音符 F1。该示例取自仓库保存的直接 1024 重建包（`docs/report/assets/reconstruction_counting_stars/level*`）。],
) <fig:counting-stars>

#figure(
  align(center, table(
    columns: (auto, auto, auto, auto, auto),
    table.hline(stroke: 0.8pt),
    table.header([遮盖比例], [遮盖格数], [音高准确率], [token 准确率], [音符 F1]),
    table.hline(stroke: 0.45pt),
    [25%], [244], [0.770], [0.857], [0.722],
    [50%], [492], [0.597], [0.715], [0.494],
    [75%], [780], [0.304], [0.642], [0.317],
    [90%], [921], [0.156], [0.448], [0.147],
    table.hline(stroke: 0.8pt),
  )),
  caption: [Counting Stars 片段所在窗口（2014_5#0）在整窗遮盖评估下的重建指标（覆盖完整 1024 token 窗口）；@fig:counting-stars 展示其中前 12 小节，120 BPM 下约 24 秒。],
) <tab:counting>

#listen-line[Counting Stars 片段 25% 遮盖听感（待补）]
#listen-line[Counting Stars 片段 50% 遮盖听感（待补）]
#listen-line[Counting Stars 片段 75% / 90% 遮盖听感（待补）]

== 生成中的随机扰动：扰动规模与阶段

为观察生成过程对不同随机扰动的敏感性，实验固定上述 128 步、top-k 20、温度 1.0 的生成模型与 32 个随机种子（2026000–2026031），对反向采样中“揭盖时间”和“符号选择”两类随机数施加干预，并将干预结果与同种子未干预旋律配对比较。实验 E069 在 1/10/51/102 格上分别重抽符号或时间随机数及两者（约占全曲 0.1%/1%/5%/10%）；实验 E070 按反向步数等分为 Q1（步 128–97）、Q2（96–65）、Q3（64–33）、Q4（32–1）四个阶段，每阶段重抽 10 格符号随机数，并设置单格自然重抽与强制改变对照。 

*评价指标。* 与重建 F1 不同，此处比较两首生成旋律的全部起音，且起音位置必须完全一致。仅要求位置一致为起音 F1，同时要求音高一致为严格 F1；两者均使用 $2N_"TP"/(N_"pred"+N_"true")$。变化小节数指至少有一个 token 改变的小节数，未选位置变化数指未直接干预但最终发生改变的网格数。统计 32 个配对种子上的均值及 95% bootstrap 置信区间。@fig:perturb 给出结果。

#figure(
  image("../figures/fig08_perturbation.png", width: 100%),
  caption: [生成随机扰动实验。(a) 重抽 1/10/51/102 格时仅符号、仅揭盖时间与联合重抽的严格 F1；(b) Q1–Q4 四个生成阶段重抽 10 格与强制改变 1 格的严格 F1；(c) 各阶段重抽 10 格导致的变化小节数。误差线为 32 个种子的 95% 置信区间。],
) <fig:perturb>

从@fig:perturb(a) 可见，联合重抽 1/10/51/102 格时严格 F1 分别为 0.895/0.702/0.466/0.357，起音 F1 为 0.940/0.826/0.661/0.599；完全独立重抽所有位置时严格 F1 降至 0.014。同等规模下仅重抽符号的严格 F1 略高于仅重抽揭盖时间（10 格时 0.781 对 0.707）。@fig:perturb(b)(c) 表明生成阶段的影响更强：每阶段重抽 10 格符号随机数时，Q1 的严格 F1 为 0.610、起音 F1 0.767、变化小节 46.7 个；Q4 的严格 F1 为 0.988、起音 F1 0.995、变化小节仅 3.2 个。强制改变单个位置时同样呈现早期传播更远的规律：Q1 强制改变一格后未选位置平均变化 81.0 格、严格 F1 0.817；Q4 强制改变后仅 1.0 格、严格 F1 0.995。早期揭开的符号参与后续更多轮预测，能够改变其他位置的候选分布；晚期扰动只影响局部。对应试听材料为 `docs/report/assets/perturbation/A3.flac`、`docs/report/assets/perturbation/B1.flac`、`docs/report/assets/perturbation/D.flac`（谱例见 `docs/report/assets/perturbation/scores/`），留白如下：

#listen-line[扰动示例一（单格微扰 · 旋律走向）听感（待补）]
#listen-line[扰动示例二（十格微扰 · 同音再奏与停顿）听感（待补）]
#listen-line[扰动示例三（早期 vs 晚期扰动）听感（待补）]
