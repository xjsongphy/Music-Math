# 资料来源和统计口径

本文件夹对应个人分支 study/melody-structure 的 E061–E068 和相关四组听析。报告中计数与检查结果沿用原始实验口径，本文说明整理后的引用方式。

## 数据出处

原数据为 Madeline Hamilton 的 BiMMuDa 单声部旋律，仓库标识为 github.com/madelinehamilton/BiMMuDa，固定版本为 d9b2222f723432ab1b6474cf059d9c9c1e1f73fe。未打包原始数据集。仅供组内课程研究，未经确认请勿公开分发歌曲旋律、谱例和音频。

## 证据表

- [音频校验](evidence/audio.csv) 相对材料根目录记录采样率、帧数、时长和解码后的 PCM16 校验值。FLAC 与来源 WAV 逐样本一致。跟谱页和报告共用 8 段 FLAC 和 4 张 SVG，请保留文件夹结构。
- [四组剪辑表](05-listening/manifest.csv) 的路径相对于该表。时间单位为秒。第 1 组在第 8 秒换句，第 3 组有 2 秒预备拍。original_wav_sha256 记录来源短音频的校验值，source_track_id 为本地完整音轨的标识。
- [前三组逐格预测](evidence/score_predictions.csv) 取 50% 遮盖第 1 次预测。clip_seconds 是剪辑内秒数，window_grid_zero_based 为原始 1024 格窗口内从 0 起算的位置。masked 和 changed 为 0 或 1。后三列依次为所有起音的概率之和、原符号概率和选中符号概率，仅遮盖格有值。数字表示 MIDI 音高，HOLD 为延音，REST 为休止。
- [第四组生成序列](evidence/score_generation.csv) 取种子 2026001 的第 58–61 小节，保留原始预测和处理孤立延音后的实际播放符号。
- [训练与实验步骤](MELODY_STUDY.md) 针对完整研究仓库。选模和验收记录里的路径、哈希及原始文件数用于追溯原实验。训练权重、原始 MIDI、缓存和运行环境保留在原项目中。

[返回材料说明](README.md)
