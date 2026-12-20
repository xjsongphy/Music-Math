# 扩散模型教学示例（形态 A）

用一组职责单一的短模块（共约 600 行，其中约 240 行是绘图和字体适配）、只依赖 `numpy + matplotlib + PyTorch` 的 Python 脚本，亲手训练并采样两个扩散模型，感受扩散模型到底在做什么：

- **实验 1（连续扩散）**：二维“双月”点云，前向逐步加高斯噪声，反向从纯噪声一步步采样回双月。
- **实验 2（离散吸收态扩散，与 Music-Math 同款思路）**：真实 BiMMuDa 流行旋律的 2 小节窗口（32 个十六分格），前向把 token 随机替换成 `MASK`，训练一个小 MLP 还原被遮住的 token，再从全 `MASK` 一步步采样出旋律。

模型、损失、优化器、加噪和采样都用 PyTorch 写，省掉了手写反向传播的样板代码。代码按惯例拆成 `config / data / model / diffusion / train / metrics / plot` 几个模块，入口仍然是 `diffusion_toy.py`，每个文件都只有几十到一百多行，可以按需跳读。

## 快速开始

环境：Python 3.10+，`numpy`、`matplotlib`、`torch`（PyTorch 1.10+ 即可，只用常规 API；默认 CPU，有 GPU 时可把 `config.py` 里的 `DEVICE` 改成 `"cuda"`）。

```bash
pip install numpy matplotlib torch
cd diffusion_tutorial
python diffusion_toy.py
```

在 CPU 上通常不到一分钟（视机器而定）。终端会打印训练日志和“真实 vs 生成”的统计对比，并生成两张图：

- `figures/continuous_2d.png`
- `figures/discrete_bimmuda.png`

图中的文字会优先使用系统中文字体（Microsoft YaHei / SimHei / PingFang SC / Noto Sans CJK / WenQuanYi 等）；如果服务器上完全没有中文字体（比如精简的 Linux 环境），`plot.py` 会自动改用英文标签，不会出现缺字形警告或方块。想在服务器上显示中文图，可自行安装 `fonts-noto-cjk` 等中文字体后再运行。

**数据已经预处理好在 `data/` 里，直接运行即可。**如果想从原始 MIDI 重新生成数据：

```bash
python tools/prepare_bimmuda.py
```

`prepare_bimmuda.py` 只用 Python 标准库 + numpy（内置了一个极简 MIDI 解析器，不依赖 mido/music21）。

## 文件夹里有什么

```
diffusion_tutorial/
├── README.md                 # 本文件
├── diffusion_toy.py          # 入口：把两个实验串起来
├── config.py                 # 可调参数、路径、设备、token 常量
├── data.py                   # 双月数据 + BiMMuDa 窗口加载与划分
├── model.py                  # 去噪网络（两层 tanh MLP）
├── diffusion.py              # 前向加噪与反向采样（连续 + 离散）
├── train.py                  # 训练循环（MSE / masked 交叉熵）
├── metrics.py                # 真实 vs 生成的旋律局部统计
├── plot.py                   # 两张图的绘制（自动选择可用中文字体，找不到则用英文标签）
├── tools/
│   └── prepare_bimmuda.py    # BiMMuDa MIDI -> 32 格 token 窗口的预处理
├── data/
│   ├── raw/                  # 该文件夹仅出现在本地，不会上传至Github，但重新生成数据时需要该文件夹
│   │   ├── metadata/         # BiMMuDa 官方 metadata CSV（2 个文件）
│   │   └── bimmuda/<年>/<位置>/  # 152 个分段级旋律 MIDI（全部 4/4）
│   ├── bimmuda_demo.npz      # 预处理结果：tokens (1433, 32)、anchors 等
│   └── bimmuda_demo_meta.json  # 每个窗口来自哪首歌/哪一段 + 汇总统计
└── figures/
    ├── continuous_2d.png     # 实验 1 输出
    └── discrete_bimmuda.png  # 实验 2 输出
```

模块依赖关系很简单：`config.py` 谁都不依赖；`model.py`、`data.py`、`metrics.py` 只依赖 `config.py`；`diffusion.py` 依赖 `config.py`；`train.py` 依赖 `config.py`、`model.py`、`diffusion.py`；`plot.py` 依赖 `config.py`、`diffusion.py`；`diffusion_toy.py` 把以上全部串起来。

## 数据：BiMMuDa 子集

### 来源与许可

| 项目 | 内容 |
| --- | --- |
| 数据集 | BiMMuDa（Billboard Melodic Music Dataset，Billboard 榜单歌曲的主旋律人工转谱） |
| 仓库 | <https://github.com/madelinehamilton/BiMMuDa> |
| 固定版本 | commit `d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`（2026-03-31） |
| 本地内容 | 2 个 metadata CSV + 152 个分段级 MIDI（`<年>/<位置>/<年>_<位置>_<段号>.mid`，不含 `_full` 拼接文件） |
| 规模 | 11 个年份、45 首歌、43 位艺人、1433 个 2 小节窗口，原始数据约 300 KB |
| 许可 | 数据集文章为 CC BY 4.0，仓库本身没有 LICENSE 文件；**仅限私人课程研究使用，请勿再分发**，数据保留在本地即可 |

为了把下载量控制在很小，按大约每 7 年取一个年份，并只保留旋律 metadata 中拍号为 `4/4` 的分段（3/4 等拍号需要另改网格假设，未纳入）：

| 年份 | 1955 | 1962 | 1970 | 1978 | 1985 | 1992 | 2000 | 2007 | 2012 | 2017 | 2022 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MIDI 文件数 | 10 | 12 | 6 | 15 | 13 | 7 | 16 | 16 | 17 | 21 | 19 |

选取的年份不含 2008 / 2014，因此数据里没有 Music-Math 固定留出的 OneRepublic 歌曲（Apologize、Counting Stars）。没有新增 BiMMuDa 以外的任何歌曲或数据源。

### 预处理（`tools/prepare_bimmuda.py`）

1. 用内置解析器读取 MIDI 的 note on / note off，时间换算成拍（四分音符）。
2. 按 Music-Math 的约定，先把小于一个十六分格的释放缝隙接到下一个起音（BiMMuDa 的转谱提前约 5% 放键，不补会把每个音都切碎）。
3. 量化到十六分网格（每拍 4 格），铺成 token：起音为音高、持续为 `HOLD`、空为 `REST`，重叠音截断到下一个起音。
4. 按 2 小节（32 格）切窗，步长 1 小节（16 格）；窗口开头若落在长音中间，把开头的 `HOLD` 改成 `REST`（共修正 236 次）。
5. 转成“相对本窗最低音”的紧凑编码：窗口内至少 2 个起音、音域不超过 24 个半音才保留（丢弃 68 个窗口）。

### 教学用 token 表示

| token | 含义 |
| --- | --- |
| 0 | `HOLD`：延续前一个音 |
| 1 | `REST`：休止 |
| 2 | `MASK`：扩散过程的“被遮住”状态，只出现在加噪输入中，干净数据里没有 |
| 3..27 | 起音：相对本窗口最低音的半音数（0..24） |

每个窗口 32 格，词表大小 28，这些常量定义在 `config.py` 里。`anchors[i]`（保存在 `bimmuda_demo.npz` 中）记录该窗口最低音的实际 MIDI 音高（实测范围 46..87），需要绝对音高时再加上即可。

相比 Music-Math 正式项目的表示（4 小节 = 64 格、绝对 MIDI 音高 24..108、词表 89），这里做了两点简化，好让一个纯全连接网络在 CPU 上半分钟内训完：窗口减半、词表缩小（音高改为相对值）。数据统计：`HOLD` 占 0.431、`REST` 占 0.233、起音占 0.335。

> 注意：教学脚本里用的是“随机 90/10 窗口划分”（在 `data.py` 的 `load_bimmuda` 中），同一首歌的不同窗口可能同时出现在训练和验证里，验证集只用于快速看统计，不能当作泛化性能的估计。Music-Math 正式项目用的是按艺人不相交的 `artist_split` + OneRepublic 整体留出。

## 实验 1：连续扩散（双月）

按文件看代码：`data.py` 的 `make_two_moons` → `train.py` 的 `train_continuous` → `diffusion.py` 的 `abar_cont` / `sample_continuous` → `plot.py` 的 `make_cont_figure` → 入口 `diffusion_toy.py` 的 `run_continuous_demo`。

- 数据：4000 个标准化的二维双月点。
- 模型：PyTorch `nn.Sequential` 搭的 MLP `[3, 64, 64, 2]`（输入 = 带噪点 x_t 的 2 个坐标 + 标量 t/T），共 4546 个参数。
- 前向加噪（无需学习）：线性调度 `abar_t = 1 - t/T`，`T = 100`

```text
x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * eps,   eps ~ N(0, I)
```

- 训练：随机采一批 `(x0, t, eps)`，让网络看 `(x_t, t/T)` 猜 `x0`，损失是均方误差（`F.mse_loss`），Adam，4000 步，batch 256。参考运行中 MSE 稳定在 0.43–0.52 附近（最后一步 0.481；这是单个 batch 的噪声估计，不是全局验证值）。
- 反向采样：从 `x_T ~ N(0, I)` 出发，对 `t = T..1`：

```text
x0_hat = f(x_t, t/T)                      # 网络猜“干净数据长什么样”
alpha  = abar_t / abar_{t-1},  beta = 1 - alpha
mu     = sqrt(abar_{t-1}) * beta / (1 - abar_t) * x0_hat
       + sqrt(alpha) * (1 - abar_{t-1}) / (1 - abar_t) * x_t
var    = (1 - abar_{t-1}) / (1 - abar_t) * beta
x_{t-1} ~ N(mu, var)
```

也就是说：网络并不直接“生成图像”，它只是在每一步回答“现在这个带噪样本，原来的干净数据大概是什么”，再用贝叶斯公式（高斯后验）往回挪一小步。看图时：第一行是真实数据与 25%/50%/80% 的加噪结果；右下叠加图中红色生成点恢复出两个半月；左下是 8 条从纯噪声（×）走到最终样本（●）的轨迹。

## 实验 2：离散吸收态扩散（BiMMuDa 真实旋律）

按文件看代码：`diffusion.py` 的 `corrupt_discrete` / `sample_discrete` → `train.py` 的 `train_discrete` → `metrics.py` 的 `melody_stats` → `plot.py` 的 `draw_melody` / `make_discrete_figure` → 入口 `diffusion_toy.py` 的 `run_discrete_demo`。这正是 Music-Math 的 masked diffusion（吸收态 D3PM）的最小版本。

- 输入：32 格 token 用 `F.one_hot` 展开并拼成 32 × 28 = 896 维，加上标量 `t/T`，共 897 维。
- 模型：MLP `[897, 128, 128, 896]`，输出每格在 28 个 token 上的 logits，共约 24.7 万参数。
- 训练：`T_DISC = 32`，1200 步，batch 64，Adam 学习率 2e-3。

前向加噪（无需学习）：

```text
每个位置独立地以概率 t/T 被替换成 MASK（t = 1..T）
```

训练（只算被遮住的位置）：

```text
输入：feat = cat([one_hot(x_t).flatten(1), t/T])
前向：logits = model(feat).view(batch, steps, vocab)
损失：loss = F.cross_entropy(logits[mask], x0[mask])
更新：opt.zero_grad(); loss.backward(); opt.step()
```

`logits[mask]` 把所有被遮位置的行取出来，`F.cross_entropy` 对它们做逐位置交叉熵并取平均；梯度由 PyTorch 自动求导，不需要手写梯度。

反向采样（从全 MASK 出发，`t = T..1`）：

```text
每一步把当前序列（F.one_hot 展开）和 step/T 喂给网络，得到每个位置的 softmax 分布
对仍然为 MASK 的位置，各自以 1/step 的概率揭开：
    用 torch.multinomial 从该位置的 softmax 分布采样一个 token 并写入
其余位置保持 MASK，进入下一步
```

为什么是 `1/step`：一个位置从 T 一路留到 step 都没被揭开的概率是 `step/T`，正好等于训练时 `t = step` 的遮挡概率，训练和采样看到的输入分布是一致的。

参考结果（下面是同配置的 numpy 手写版在本机的一次实测；PyTorch 版算法与超参数完全相同，但随机数序列不同，日志数值和统计会有小幅波动）：

```text
[离散扩散] step    1  CE = 3.342  masked acc = 0.022
[离散扩散] step 1200  CE = 1.298  masked acc = 0.569

指标                        真实验证集(143 窗)   模型采样(128 窗)
休止(REST)比例                   0.250              0.236
延续(HOLD)比例                   0.420              0.440
起音比例                         0.329              0.324
相邻起音级进(≤2 半音)比例         0.754              0.557
平均相邻音程(半音)                1.845              2.785
```

`figures/discrete_bimmuda.png` 共 3 行：第一行是同一个真实验证窗口在 0%/25%/50%/75% 遮挡下的样子（灰色斜线格 = MASK）；第二行是模型从全 MASK 出发，反向采样到 t=20、t=8、完成的中间快照；第三行是 4 条无条件生成的旋律。纵轴是相对最低音的半音数，浅色块表示 `HOLD`（音在延续），中间竖线分开两个小节。

怎么解读：模型学会了“节奏骨架”（休止/延续/起音比例几乎一致），所以生成的卷帘看上去像模像样的旋律；但相邻起音以级进为主的比例（0.754 → 0.557）和平均音程（1.845 → 2.785 半音）明显变差。原因是这个网络把 32 个位置展平后当独立分类器用，没有显式的时序结构或位置归纳偏置，1200 步也只学了数据密度的大致轮廓。这正好说明为什么正式项目要用 Transformer 和在音符层面做更细致的评估。

## 和 Music-Math 正式项目的对照

| 方面 | 本教学示例（形态 A） | Music-Math 研究项目 |
| --- | --- | --- |
| 数据 | 同一 BiMMuDa 的小子集：45 首、152 个分段 MIDI、1433 个窗口 | BiMMuDa 全量 4/4 旋律，分段级文件 |
| 划分 | 随机 90/10 窗口（仅供教学看趋势） | 按艺人不相交的 train/val/test，OneRepublic 永远留出 |
| 表示 | 2 小节 = 32 格；相对音高；词表 28（HOLD/REST/MASK + 25 个相对音高） | 4 小节 = 64 格；绝对 MIDI 24..108；词表 89（HOLD/REST/PAD/MASK + 音高） |
| 模型 | 2 层 tanh MLP（PyTorch `nn.Sequential`），约 24.7 万参数，自动求导 | Transformer 序列模型，PyTorch，CUDA 训练 |
| 训练/采样 | PyTorch 自动求导 + `F.cross_entropy`；`corrupt_discrete` / `sample_discrete` | 对应项目里 `corrupt()` / `sample()` 的流程（遮罩前向、masked CE、逐步揭开采样） |
| 目的 | 逐行看懂扩散的前向、训练目标、反向采样 | 正式实验与评测 |

## 代码阅读顺序

建议按“配置 → 模型 → 扩散过程 → 训练 → 数据 → 统计/绘图 → 入口”读，每个模块都不长：

1. `config.py`（40 行）：`SEED`、`DEVICE`（默认 `"cpu"`，可改 `"cuda"`）、所有可调超参数（“可以改的地方”），以及 token 常量 `HOLD/REST/MASK/PITCH_BASE`。
2. `model.py`（14 行）：`make_mlp`，用 `nn.Sequential` 拼两层 tanh 隐藏层 + 线性输出。
3. `diffusion.py`（75 行）：连续侧的 `abar_cont`、`sample_continuous`；离散侧的 `corrupt_discrete`、`sample_discrete`。
4. `train.py`（62 行）：`train_continuous`（`F.mse_loss` 猜 x0）和 `train_discrete`（只对被遮位置 `F.cross_entropy`）。
5. `data.py`（45 行）：`make_two_moons`、`load_bimmuda`（读取 npz 并做 90/10 划分）、`pick_demo_window`。
6. `metrics.py`（30 行）：`melody_stats`，真实 vs 生成的局部统计。
7. `plot.py`（239 行）：字体探测与回退、`make_cont_figure`、`draw_melody`、`make_discrete_figure`。
8. `diffusion_toy.py`（98 行）：入口，`run_continuous_demo`、`run_discrete_demo`、`main`，按顺序跑两个实验。

如果想看某个中间量，最方便的做法是直接在对应函数里加 `print` 或把数组存成 `npz`；所有中间变量都是普通 numpy / torch 数组。

## 动手改一改

改完重新运行 `python diffusion_toy.py`，对照终端统计和图片观察变化（CPU 上通常不到一分钟；改动越大越耗时，成比例变化）。

| 改动 | 位置 | 预期观察 |
| --- | --- | --- |
| `DEVICE = "cuda"` | `config.py` | 有 GPU 时可试；这个模型很小，GPU 上未必比 CPU 快，但能顺便体会设备切换（数据、模型、生成的张量需要位于同一设备） |
| `T_CONT = 10` / `200` | `config.py` | 10 步很快但步长太粗，双月边缘变糊、轨迹折线明显；200 步更平滑但训练/采样变慢（训练步数不变时 t 采样更稀疏，可能需要增大 `CONT_STEPS`） |
| `T_DISC = 8` / `64` | `config.py` | 8 步采样只需 8 次前向，速度快，但露出顺序更随机、样本更差；64 步更接近“一步一个 token”，质量略好但采样慢一倍 |
| `DISC_STEPS = 300` / `3000` | `config.py` | 300 步明显欠拟合，CE 更高、统计差距更大；3000 步 CE 和 masked acc 改善，级进比例向真实靠拢，耗时约 ×2.5 |
| `DISC_HIDDEN = 32` / `256` | `config.py` | 32 参数少很多、训练快但拟合更差；256 容量更大但单步明显变慢（CPU 上尤其明显），注意观察是否过拟合验证集 |
| 采样时把 `1.0 / step` 改成 `1.0` | `diffusion.py` 的 `sample_discrete` | 退化成“一次前向直接填满 32 格”，质量明显下降、容易重复同一个 token；可直观感受逐步采样为什么重要 |
| 改 `SEED`（如 1、2027） | `config.py` | 每次运行有一点点波动，但连续扩散的形状和离散扩散的统计趋势应大体一致；可用来判断“某次好/坏”是不是随机性 |
| `WINDOW_STEPS = 64`、`STRIDE_STEPS = 32` | `tools/prepare_bimmuda.py` | 数据变成 4 小节窗口，条目减半，拉平输入维翻倍；对小 MLP 更难，级进比例等统计通常更差。改完先跑 `python tools/prepare_bimmuda.py` 再跑主脚本 |
| `MAX_OFFSET = 12` | `tools/prepare_bimmuda.py` | 词表缩小到 16，但音域大的窗口被丢弃更多；观察剩余窗口数与生成统计的变化 |
| 只看真实/生成对比：把 `melody_stats` 的统计改一改（如音高分布熵、最长连续级进） | `metrics.py` | 自己定义“像不像旋律”的指标，看看这套几何统计能骗过哪些、骗不过哪些 |

## 已知局限（如实说明）

- **数据规模小**：只取了 11 个年份的 4/4 分段，共 45 首歌；结论只代表这个小子集。
- **随机窗口划分不防泄漏**：仅作教学演示；严格评估请参考 Music-Math 的艺人级划分与 OneRepublic 留出。
- **没有绝对音高与调性**：模型学的是相对窗口最低音的音程；生成结果要变回 MIDI 播放，需要自行选一个 `anchor` 并加回去。
- **模型非常简单**：展平 one-hot + 2 层 MLP，没有位置编码之外的任何时序结构、没有条件输入；统计表已显示它在相邻音程上学得不够好。
- **日志里是单 batch 数值**：CE / masked acc / MSE 波动属正常，不是完整验证集指标。
- **默认 CPU、float32**：`DEVICE` 默认 `"cpu"`，有 GPU 时可改成 `"cuda"`；没有做混合精度、多卡或性能调优，代码只用于教学，不能直接用于正式实验或论文结果。
