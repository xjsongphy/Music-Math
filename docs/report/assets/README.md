# 报告试听材料（docs/report/assets）

本目录集中存放报告中引用的全部试听音频、MIDI 与谱例，避免分散在 `demos/`、`research/` 与协作研究材料中。音频统一转成 FLAC（无损压缩，体积约 0.4–1.4 MB/首），MIDI 保留原始事件。

| 目录 | 内容 | 对应报告位置 |
| --- | --- | --- |
| `generated_1024/` | 4 首 1024 token 无条件生成样本（00、03、05、07）的 `sampleXX.flac` / `.mid` 与 `metrics.csv` | 第 5.1 节、图 8 |
| `reconstruction_test/` | test 示例 I Had Some Help（窗口 `2024_4#336`）在 25/50/75/90% 遮盖下的 `reference` / `noisy` / `prediction` 音频与 MIDI，及 `metrics.csv` | 第 4.1 节、图 6、第 5.2 节 |
| `reconstruction_counting_stars/` | Counting Stars 经典副歌片段（窗口 `2014_5#0`）在 25/50/75/90% 遮盖下的 `reference` / `noisy` / `prediction` 音频与 MIDI，及 `metrics.csv` | 第 5.2 节、图 9、表 7 |
| `perturbation/` | 生成随机扰动示例 `A3.flac`、`B1.flac`、`D.flac` 与对应谱例 `scores/A.png`、`B.png`、`D.png` | 第 5.3 节、图 10 |
| `structure_listening/` | 重复动机、旋律轮廓、跨小节延音与采样方式对照的 `clips/Q*.flac`、`scores/Q*_AB.svg` 与 `manifest.csv` | 第 6 节、附录 |

## 来源

- `generated_1024/` 由 `demos/long_1024/generated/` 的 WAV/MIDI 转为 FLAC；全部 10 首生成样本与钢琴卷帘见 `demos/long_1024/generated/00`–`09`。
- `reconstruction_test/` 来自渐进式重建包 `research/artifacts/long_pack_prog/test/level*/01/`。
- `reconstruction_counting_stars/` 来自直接 1024 重建包 `archive/legacy_artifacts/long_recon/onerepublic/level*/00/`。
- `perturbation/` 与 `structure_listening/` 来自 `docs/studies/noise-perturbation/` 与 `docs/studies/melody-structure/05-listening/` 的副本。

OneRepublic 片段仅用于课程研究，不再分发。
