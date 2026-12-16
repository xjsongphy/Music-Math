# BiMMuDa 原始数据（本地教学子集）

- 来源：<https://github.com/madelinehamilton/BiMMuDa>
- 固定版本：commit `d9b2222f723432ab1b6474cf059d9c9c1e1f73fe`（2026-03-31）
- 内容：
  - `metadata/bimmuda_per_song_metadata.csv`、`metadata/bimmuda_per_melody_metadata.csv`：官方 metadata 原文件
  - `bimmuda/<年>/<位置>/*.mid`：11 个年份（1955, 1962, 1970, 1978, 1985, 1992, 2000, 2007, 2012, 2017, 2022）的分段级旋律 MIDI，共 152 个，全部为 4/4；不包含 `_full.mid` 拼接文件
- 规模：45 首歌、43 位艺人；仅含旋律单声部转谱
- 许可说明：数据集文章为 CC BY 4.0，仓库无 LICENSE 文件；仅限私人课程研究使用，请勿再分发

重新生成教学用窗口：

```bash
python tools/prepare_bimmuda.py
```
