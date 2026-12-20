#import "@preview/scholia:0.1.0": *
#import "../macros.typ": *

= 数据与整数编码

== 数据来源与筛选

实验数据来自 BiMMuDa（Billboard Melodic Music Dataset）固定版本（commit `d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`）中的人工标注主旋律 MIDI @hamilton2024bimmuda：每个 section 一个文件，只含单声部主旋律，不含和弦与伴奏。原始数据共 1,153 个 melody ID，其中 4/4 拍 1,004 个。数据处理依次执行四步（@fig:pipeline）：排除重复拼接的 `_full.mid`（长序列数据改用完整歌曲的连续窗口）；只保留 4/4 拍且不少于 4 个音符的片段，并剔除过稀疏窗口；把短于 1/16 的释放缝隙并入下一个起音，再量化到每拍 4 格的十六分音符网格；最后按长度 $L in {64, 128, 256, 512, 1024}$ 以 $L/2$ 的步长切分连续窗口，窗口不跨歌。短窗数据集（64 token）保留 3,819 个窗口，长序列数据集在各长度下的规模见 @tab:splits。

#figure(
  image("../figures/fig00_data_pipeline.png", width: 100%),
  caption: [数据处理管线。四个阶段依次为：原始主旋律 MIDI；筛选 4/4 拍、合并短于 1/16 的释放缝隙并量化到十六分音符网格；编码为 89 类整数 token；以 $L/2$ 的步长切分连续窗口并按艺人划分。每个阶段下方的色块给出该阶段的输出规模，1024 token 窗口的划分规模为 train 484 / val 59 / test 49 / OneRepublic 5。],
) <fig:pipeline>

== 整数序列表示

时间以每拍 4 格的十六分音符网格量化，4/4 拍每小节 16 格。词表共 89 个符号：0 为延音 HOLD（延续上一个起音），1 为休止 REST，2 为窗口填充 PAD，3 为扩散吸收态 MASK，4 至 88 分别对应 MIDI 音高 24 至 108 的起音，即音高 $p$ 的起音编码为 $4+p-24$。一个 64 token 窗口为 16 拍（4 小节），1024 token 窗口为 64 小节（120 BPM 下约 128 秒）。窗口开头的孤立延音裁为休止，编码与解码往返精确（`reencode_equal=1.0`），无非法 HOLD。@fig:encoding 以 test 集窗口 `2024_4#336`（I Had Some Help）的前 2 小节为例，给出解码后的钢琴卷帘、逐格 token 数值与 89 类词表的结构。

#figure(
  image("../figures/fig01_encoding.png", width: 100%),
  caption: [旋律与整数 token 的对应关系（test 窗口 `2024_4#336`，前 2 小节）。(a) 由 token 解码得到的钢琴卷帘，纵轴同时给出 MIDI 编号与音名，虚线为小节分界；(b) 同一段旋律的逐格 token 数值，深蓝为起音、浅蓝为延音、白色为休止，箭头标注起音、HOLD 与 REST 的编码；(c) 89 类词表：0–3 为 HOLD/REST/PAD/MASK，4–88 由 $"token" = 4 + "MIDI pitch" - 24$ 映射到 MIDI 24–108。],
) <fig:encoding>

== 划分、增强与统计

所有划分均为 artist-disjoint：按艺人名称的 SHA-256 分桶划分 train/val/test，OneRepublic 的所有歌曲整体作为 `onerepublic` 留出集（Apologize 与 Counting Stars），不参与训练和选模。长窗口数从 64 token 的 8,271 降至 1024 token 的 484，主要来自窗口重叠与歌曲长度限制：1024 token 窗口仅由 187 首完整歌曲产生，短窗口由 227 首产生。训练时对音高 token 随机施加移调增强，移调量为 −12、−7、−5、−2、+2、+5、+7、+12 半音，超出音高范围时保持原序列。

#figure(
  align(center, table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    table.hline(stroke: 0.8pt),
    table.header([窗口长度], [时长 120 BPM], [train 窗口], [val 窗口], [test 窗口], [OneRepublic 窗口], [train 歌曲数]),
    table.hline(stroke: 0.45pt),
    [64], [8 s], [8,271], [1,056], [861], [92], [227],
    [128], [16 s], [4,514], [594], [486], [49], [227],
    [256], [32 s], [2,364], [312], [252], [25], [227],
    [512], [64 s], [1,169], [153], [125], [12], [227],
    [1024], [128 s], [484], [59], [49], [5], [187],
    table.hline(stroke: 0.8pt),
  )),
  caption: [长序列数据集在各窗口长度下的窗口数与歌曲数。窗口重叠步长为长度的一半；1024 token 窗口覆盖 64 小节，120 BPM 约 128 秒。],
) <tab:splits>

真实旋律的符号统计构成后文生成与重建分析的比较基准。原始 4/4 短窗中起音占 31.8%、HOLD 占 43.6%、REST 占 24.6%，音高范围 MIDI 42–97；1024 token 的 test 真实旋律平均每拍 0.939 个起音、休止格占 38.8%、平均音域 17.7 半音、相邻音程不超过 2 半音的级进比例为 0.628。
