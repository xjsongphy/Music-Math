# 长序列阶段最终审计（滚动）

目标：连续生成约 2 分钟单声部流行旋律（参考 1024 token），并比较窗口长度、重建、生成、结构与失败案例。
不写课程报告；以下每项给出实际文件/数值证据。

## 交付清单

- [x] 2 分钟生成模型权重：`runs/long_gen_1024/best_token.pt`（直接 1024；reweight=mix, pw0, 250 ep）。
- [x] 最优长序列重建权重：`runs/long_prog_1024/best_pitch.pt`（渐进式 512→1024，150 ep）。
- [x] ≥10 首 2 分钟 WAV/MIDI：`LONG_DEMO/generated/00..09`（每首 128.5 s @120 BPM；10 个不同 seed）。
- [x] 未见长旋律多噪声重建：`LONG_DEMO/reconstruction/`（progressive model；test/OneRepublic ×25/50/75/90%，16 例）。
- [x] 自相似矩阵与 Piano Roll：`LONG_DEMO/structure/`、`LONG_DEMO/generated/*/*.png`。
- [x] 窗口长度重建对照：`research/WINDOW_STUDY.md`、`runs/window_length_compare.json`、`runs/window_length_compare.png`。
- [x] 窗口长度生成对照：`artifacts/gen_win_{64,128,256,512}` + `runs/window_length_compare.md`（生成模型 200 ep）。
- [x] 渐进式生成 512→1024：E060，负结果（density .596、offdiag .232）；直接 1024 生成保留为最终。
- [x] 渐进式重建 vs 直接：E050；val/test 均渐进式更好。
- [x] 架构负结果：Loop E040、TF-L2 E042、per-bar sparse E041。
- [x] 层次化负结果：rhythm model E051；两个填音模式 E052/E053；真实节奏对照 E054；稀疏拒绝采样 E055。
- [x] 失败与限制：`LONG_DEMO/RESULTS.md`、`research/HYPOTHESES.md` H18/H19/H20。
- [x] 最终 demo 重建（加入生成窗口图、渐进式 checkpoint）、链接检查（121 links, 0 missing）与 git 提交 `68f742e`。

## 关键数值

- 重建 test 10/25/50/75/90% pitch：.750/.681/.542/.386/.270；F1 .692/.621/.489/.348/.241。
- OneRepublic 10/50% pitch .864/.648；F1 .803/.581；结构相关 .988/.822。
- 窗口 test 10% pitch：64 .403 → 128 .459 → 256 .510 → 512 .595 → 512-300ep .630 → 1024 .715 → 渐进 .750。
- 直接生成：density .783 / rest .457 / span 19.4 / stepwise .582 / offdiag .316 / exact-dup .066 / 节奏动机 0。
- 真实 1024 test：density .939 / rest .388 / span 17.7 / stepwise .628 / offdiag .283 / exact-dup .465 / 节奏动机 .358。

## 复现

```sh
cd research
PY=.venv/Scripts/python.exe
# 数据（已存在）
$PY src/long_data.py --root data/bimmuda --out data/bimmuda_long_1024 --length 1024 --stride 512
# 渐进式重建
bash scripts/train_progressive.sh
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/long_prog_1024 \
  --out runs/long_prog_1024_full --splits test val onerepublic --levels 0.1 0.25 0.5 0.75 0.9 \
  --repeats 3 --sampler oneshot --device cuda
# 2 分钟生成
$PY src/long_gen.py --data data/bimmuda_long_1024 --model runs/long_gen_1024 \
  --checkpoint best_token.pt --out artifacts/long_gen_final --n 10 --length 1024 \
  --temperature 1.0 --top-k 20 --sampler confidence_sample --export 10 --device cuda
# demo
$PY src/make_long_demo.py --gen artifacts/long_gen_final --hier artifacts/hier_gen_sparse \
  --pack artifacts/long_pack_prog --data data/bimmuda_long_1024 --out ../LONG_DEMO --n-gen 10 --n-real 3
```

## 未完成/边界

- 精确长程动机重复未学会；层次化尝试未改善，且局部更差。
- 生成窗口长度对照待补；生成模型为 64/128/256/512 各 200 ep。
- 未做主观听感判断；统计与试听文件为准。
- OneRepublic 仅私人课程研究，不再分发。
