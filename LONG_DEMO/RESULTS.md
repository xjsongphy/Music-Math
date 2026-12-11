# 长序列结果说明（2026-12-11，不是课程报告）

## 数据与模型
- BiMMuDa 完整歌曲连续窗口；1024 token = 64 小节；@120 BPM = 128.5 s。
- 1024 窗口：train 484 / val 59 / test 49 / OneRepublic 5（187/24/21/2 首歌）。
- 重建模型：Hybrid Conv+Transformer, d192, 2.59M, T=128, m02 reweight, pitch weight 4, transpose。
- 生成模型：同架构，reweight=mix、pitch weight 0，从重建模型热启动 250 epochs。

## 1024 重建（test，one-shot，3 repeats）
| mask | pitch | token | note F1 | struct corr | key match | exact-dup ratio |
|---|---|---|---|---|---|---|
| 10% | 0.715 | 0.870 | 0.653 | 0.974 | 0.993 | 0.366 (target .465) |
| 25% | 0.640 | 0.838 | 0.583 | 0.923 | 0.966 | 0.250 |
| 50% | 0.519 | 0.771 | 0.464 | 0.822 | 0.905 | 0.114 |
| 75% | 0.363 | 0.674 | 0.331 | 0.629 | 0.878 | 0.061 |
| 90% | 0.266 | 0.539 | 0.235 | 0.377 | 0.823 | 0.119 |
- 按位置四分位：50% 噪声下 q1–q4 pitch 0.523/0.499/0.515/0.541，无明显后段退化。
- OneRepublic：10% pitch 0.846；50% 0.617；struct corr 0.987/0.805；key match 1.0。

## 1024 无条件生成（10 healthy seeds）
- temp 1.0，top-k 20，120 BPM，每首 128.5 s；11 次尝试/1 次健康过滤。
- density .783（真实 .939），rest .457（.388），span 19.4（17.7），stepwise .582（.628），interval 2.83（2.22）。
- self-sim：offdiag .316（.283），lag16 .315（.308），high-sim .012（.034）；**exact-dup .066（.465），motif4 0（.275）**。
- 非空/合法 100%；NN token Jaccard .133；interval/rhythm NN .004；无精确训练重复。
- 结论：局部音高/节奏与相似性几何接近真实；**没有学会精确的长程动机重复**。

## 失败/负结果
- 用重建模型（m02/pw4）直接无条件生成：密度 3.68、offdiag .78，过密且结构塌缩。
- 动机条件 ABAB 注入（固定 4/16 个 4 小节块、扩散补全其余）：nonempty 70%，offdiag .054，motif4 .04；补全塌缩/静音，未作为最终结果。
- 1024 训练进程曾在 ~227/300 epoch 被后台终止；best checkpoint 完整，history 从日志重建。

## 听什么
- 生成：`generated/00`、`03`、`05`、`07`；自相似矩阵看 `structure/*.png`。
- 重建：`reconstruction/test/level50/00`、`reconstruction/onerepublic/level50/00`；高噪声 `level90`。
- OneRepublic 仅私人课程研究。
