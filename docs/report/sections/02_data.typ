#import "@preview/scholia:0.1.0": *
#import "../macros.typ": *

= 数据与整数编码

== 数据来源与筛选

实验数据来自 BiMMuDa（Billboard Melodic Music Dataset）固定版本#footnote[commit `d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`]中的人工标注主旋律 MIDI @hamilton2024bimmuda。原始数据共 1,153 个 melody ID，其中 4/4 拍 1,004 个。实验使用完整主旋律的 `_full.mid` 文件；歌曲筛选沿用元数据中 4/4 拍片段对应的歌曲列表，未重新检查完整 MIDI 的拍号。预处理将短于 1/16 的释放缝隙并入下一个起音，再量化到每拍 4 格的网格；连续窗口不跨歌，且起音数不少于 8（@fig:pipeline）。

#figure(
  image("../figures/fig00_data_pipeline.png", width: 100%),
  caption: [数据处理管线：从 MIDI 主旋律到 token 窗口。],
) <fig:pipeline>

== 整数序列表示

时间以每拍 4 格的十六分音符网格量化，4/4 拍每小节 16 格。词表共 89 个符号（@tab:vocab）。一个 64 token 窗口为 16 拍（4 小节），1024 token 窗口为 64 小节（120 BPM 下约 128 秒）。窗口开头的孤立延音裁为休止。@fig:encoding 给出测试窗口 `2024_4#336`（I Had Some Help）前 2 小节的音符与 token。后文小节和拍位统计均按 4/4 网格计算；完整曲若存在其他拍号，相关统计可能受影响。

#figure(
  align(center, table(
    columns: (auto, auto, auto),
    table.hline(stroke: 0.8pt),
    table.header([token], [符号], [含义]),
    table.hline(stroke: 0.45pt),
    [0], [HOLD], [延续上一个起音],
    [1], [REST], [休止],
    [2], [PAD], [窗口填充],
    [3], [MASK], [扩散吸收态],
    [4–88], [起音], [依次对应 MIDI 音高 24–108],
    table.hline(stroke: 0.8pt),
  )),
  caption: [89 类 token 词表。],
) <tab:vocab>

#figure(
  image("../figures/fig01_encoding.png", width: 100%),
  caption: [旋律与整数 token 的对应关系（test 窗口 `2024_4#336`，前 2 小节）：(a) 钢琴卷帘与逐格 token；(b) 89 类词表。],
) <fig:encoding>

== 划分、增强与统计

量化后的整数序列按长度 $L in {64, 128, 256, 512, 1024}$ 切分为连续窗口，默认步长为 $L/2$，即相邻窗口重叠 50% #footnote[由于最后一个窗口会贴齐序列末端，重叠比例不严格等于 50%]。训练集、验证集与测试集按艺人划分（artist-disjoint）：按艺人名称的 SHA-256 分桶，保证同一艺人的所有歌曲及其重叠窗口全部归入同一集合，避免相邻窗口重叠造成的数据泄漏；OneRepublic 的所有歌曲整体作为 `onerepublic` 留出集（Apologize 与 Counting Stars），不参与训练和选模。训练时将整段旋律随机移调 ±2、±5、±7 或 ±12 个半音，保持音程和节奏；若超出词表音高范围，则保留原序列。

#figure(
  align(center, {
    set par(justify: false, leading: 0.75em)
    table(
      columns: (1.25fr, 1.2fr, 1fr, 1fr, 1fr, 1.45fr, 1fr),
      table.hline(stroke: 0.8pt),
      table.header(
        [窗口长度#linebreak()（token）],
        [时长#linebreak()（120 BPM）],
        [训练#linebreak()窗口数],
        [验证#linebreak()窗口数],
        [测试#linebreak()窗口数],
        [OneRepublic#linebreak()窗口数],
        [训练#linebreak()歌曲数],
      ),
      table.hline(stroke: 0.45pt),
      [64], [8 s], [8,271], [1,056], [861], [92], [227],
      [128], [16 s], [4,514], [594], [486], [49], [227],
      [256], [32 s], [2,364], [312], [252], [25], [227],
      [512], [64 s], [1,169], [153], [125], [12], [227],
      [1024], [128 s], [484], [59], [49], [5], [187],
      table.hline(stroke: 0.8pt),
    )
  }),
  caption: [不同窗口长度下各数据集的样本数量及训练歌曲数。],
) <tab:splits>

在 1024 token 测试窗口中，真实旋律平均每拍包含 0.939 个起音，休止时间占比为 38.8%，平均音域为 17.7 个半音，相邻音符的音程不超过 2 个半音的比例为 62.8%。
