# 第 3 题 · 旋律的扰动与重建

[极简研究报告](极简研究报告.md)介绍研究问题、三篇相关论文和实验判据。[题目原文](../音乐与数学_期中研究题_2026秋.pdf)见第 3 页。项目默认从真实的符号乐谱读取单声部旋律，以旋律轮廓为观察对象。交付时仅作静态核对，以下命令均供后续实验使用。

## 从数据到可试听的结果

在本 README 所在目录使用 Python 3.11 环境。将第一条项目命令中的目录换成自己的乐谱目录即可。各阶段使用新的输出目录，重复实验可更换目录名。

```sh
python -m pip install -r requirements.txt
python project.py prepare --input "/path/to/民歌数据" --out work/data
python project.py train --data work/data --out work/models
python project.py evaluate --data work/data --model work/models --out work/experiment
python project.py generate --model work/models --method diffusion --length 48 --out work/generated
python project.py reconstruct --model work/models --input "/path/to/一首歌.mid" --level 0.5 --out work/rebuilt
```

默认训练三种方法，使用 CPU。只做统计基线可在训练时指定 `--methods iid markov`，评估会读取本次训练的方法清单，单独推理时指定 `--method markov` 或 `iid`。神经网络支持 `--epochs`、`--batch`、`--device`，后者可取 cpu、cuda 或 mps，取决于本机 PyTorch 环境。默认随机种子为 2026。

## 数据入口与清洗

输入可以是单文件、任意层级目录，或含多个乐谱成员的 ZIP。省份 ZIP 可直接并列放在输入目录内，也可先解压。读取每个成员时检查大小，单谱及 MXL 展开内容上限为 32 MiB。扫描普通 ZIP 的一层成员。同一目录下同名、不同扩展名的文件视为同一份谱的不同导出，优先读 MusicXML，有可用曲目后停止回退。独立同名曲请分目录存放。题目推荐的数据集应取 Release 附带的省份乐谱 ZIP，单独的元数据包只含索引和描述。[官方数据说明](https://github.com/m-july/Anthology-of-Chinese-Folk-Songs/tree/v261104)

| 输入 | 数据约定 |
| --- | --- |
| MusicXML、XML、MXL、ABC | 读取音符、休止及拍位置，合并连音线。多曲 ABC 逐曲读取。 |
| MIDI、MID | 按文件 PPQ 换算拍长，按轨道与通道区分声部，跳过通道 10 的打击乐和无结束消息的音。读取有效音符起止之间的间隔；曲末 MIDI 消息自带的空白不纳入节奏。 |
| CSV、TSV | 表头含 `pitch,duration`，可加 `onset,song,part`。时值与起点均以四分音符为一拍，缺起点时按同曲同声部顺排。音高用 MIDI 整数，休止可写 `rest`。读取 UTF-8 或 GB18030。坏行会标出曲目及行号，同表其他曲目仍可使用。 |
| JSON、JSONL | 每曲可写为 `{"song":"示例","events":[[60,12],[128,6],[62,6]]}`，或直接写事件数组。JSONL 每行一曲。这里时值单位是 1/12 拍，128 表示休止。 |

默认从各声部中选取不重叠且发音数最多的声部，若并列则偏向较高音区。严格模式找不到单声部时会记入审核日志。对于带演奏重叠或和弦的素材，可在预处理和独立重建时加 `--polyphony project`。此时仍优先选择单声部，必要时取同时起音中的最高音，在下一个起音处截断重叠音。这种近似可能选中伴奏，可据 `audit.jsonl` 中的声部和重叠数抽查。

音符起止四舍五入至每拍 12 格，正时值至少为一格。间隙编码为休止，连音的长度保存在时值字段中。单事件超过 192 格时截至 16 拍，并记录截断次数。不同速度的同一节奏按拍比较。默认每 96 个事件切一段，保留短曲和末段，训练时按批补齐，填充值不参与注意力和损失。长曲推理按相同窗口顺序拼接，模型上下文止于窗口边界。

**划分与核查。** 先按整曲编码的 SHA-256 去除精确重复，再按曲目组随机划分约 80%/10%/10%，最后切片。至少三个独立组时各留出一组以上用于验证和测试。仅一两组时保留训练入口，需补充独立曲目才能评估。不同编配、转调或改名的近重复可通过 `prepare --groups groups.tsv` 指定到同一组。表头为 `piece` 和 `group`，曲目标识可从审核日志取得，如 `beijing/小调#1`。同一组内的不同版本可保留，但只进入一个集合。

预处理结果包括 `dataset.json` 的曲目与窗口数、`windows.jsonl` 的逐段整数事件及出处，以及 `audit.jsonl` 的选谱、回退、重复和坏文件记录。输入仅含元数据或所有曲目均被跳过时，程序保留诊断并报错。单声部假设、量化和识谱误差都会影响实验结论。

## 三种方法如何比较

- **独立频率基线**（iid）估计音高或休止的边缘频率，再按该音高的经验分布采样时值。不同事件相互独立。
- **一阶马尔可夫链**（markov）从训练片段估计起始音高和转移矩阵，以全局音高频率作平滑。用前向滤波、后向采样在可见音符约束下补全缺口。时值采样规则与独立基线相同。
- **吸收态离散扩散**（diffusion）取 32 步。每个事件正向首次被遮盖后保持遮盖，第 $t$ 步的累计遮盖概率为 $m_t=t/32$，等价的单步遮盖概率为 $1/(33-t)$。训练随机抽取时间步，三层双向 Transformer 根据上下文和时间步预测原音高、原时值，损失为遮盖处两个分类头的交叉熵之和。反向从 $t$ 到 $t-1$ 时，每个仍遮盖的位置以 $1/t$ 的概率揭开并采样。所有方法均固定可见事件。神经模型默认保留验证损失最低的权重，若没有有效验证目标则保留最近有训练信号的权重。

## 实验与结果文件

`evaluate` 默认对每个测试片段做三次随机扰动。一次重复中，每个位置抽取一个随机阈值，各噪声等级复用这些阈值，因而噪声越强，遮盖集合越大。三种模型收到完全相同的损坏输入。可通过 `--levels 0 .25 .5 .75 1 --repeats 5 --examples 2` 调整设置。噪声概率取最近的 1/32，实际遮盖比例随片段波动。评估会核对训练时的数据指纹。

| 文件 | 怎样解读 |
| --- | --- |
| `summary.csv` | 每行是一种方法和一个噪声等级。检查 `hidden`、`affected_edges` 两个分母，再看 `pitch_accuracy_masked`、`duration_accuracy_masked`、`contour_accuracy_affected`。比例越高表示越接近原谱。零分母留空。 |
| `per_piece.jsonl`、`per_window.jsonl` | 汇总表按事件或音程计权，长曲权重较大。逐曲结果可用于等权曲目比较，逐窗口记录可追到具体错误。计数不包含跨窗口的音程。 |
| `examples/片段号/stepXX/方法/` | 对照 `original`、`noisy_preview`、`prediction` 的 MusicXML、MIDI、WAV 和事件 JSON。`observation.json` 才是实际模型输入，缺失处为 null。缺音试听用原时值的静音标记缺口，方便定位。 |
| `settings.json`、模型目录下的 `config.json` 与 `learning.jsonl` | 记录语料指纹、随机种子、样本数等相应设置，训练日志记录扩散模型逐轮训练与验证损失。 |

轮廓恢复率以原曲中相邻且至少一端被遮盖的两个有声事件为单位，音程方向相同才计对。时值重建会移动绝对起音时间，因此比较按事件顺序对齐。0% 噪声用于检查可见事件是否原样保留。100% 噪声相当于给定长度的无条件生成，可比较 `true_up_share` 与 `pred_up_share` 等三种方向的占比，再结合乐谱和试听判断乐句是否连贯。导出的谱统一以 4/4 排版，音频为固定速度的正弦音色，适用于音高和节奏的对照。

**补全自己指定的缺口。** 将 `[[60,12],null,null,[67,12]]` 存为 `fragment.json`，传给 `reconstruct --input fragment.json` 并省略 `--level`。模型会填入两个事件，保留两端原音。全遮盖生成的 `--length` 以事件数计，上限等于训练窗口。运行参数及项目入口见 [project.py](project.py)，数据处理、模型和导出分别见 [corpus.py](corpus.py)、[models.py](models.py) 和 [outputs.py](outputs.py)。
