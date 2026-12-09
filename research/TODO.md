# TODO（滚动更新）

## P0 数据
- [ ] 校验 BiMMuDa 实际可用歌曲数/段落数、MIDI 结构、拍号、OneRepublic 曲目（Counting Stars 2014_05, Apologize 2008_05）。
- [ ] 解析 Hooktheory JSON schema（melody/chords/artist/split），统计 OneRepublic 覆盖。
- [ ] 记录源 URL、commit、下载时间、sha256、许可。
- [ ] 数据清洗：单声部主旋律、去除重叠、量化、异常过滤；记录筛除原因与数量。
- [ ] 冻结 split manifest：按歌曲/版本族；OneRepublic 全 holdout；另有 val/test。

## P1 表示与管线
- [ ] 16 分网格表示（4/4，4/8 小节窗口），token: 音高 onset (MIDI 36–96)、HOLD、REST、PAD、MASK。
- [ ] 可逆解码；导出原始/解码 MIDI + piano roll + WAV。
- [ ] 单元测试：REST/HOLD、连续同音、跨窗、边界、拍号、三连音。
- [ ] round-trip 统计误差。

## P2 Baseline
- [ ] 吸收态离散扩散（D3PM absorbing）+ 双向 Transformer（time/position/bar-beat embedding）。
- [ ] iid、Markov、identity 对照。
- [ ] 单批过拟合 sanity check；t=0/T、种子可复现、概率归一化检查。
- [ ] 训练 baseline（≤5M 参数），记录曲线。

## P3 评估与产物
- [ ] 冻结协议 PROTOCOL.md（噪声 10/25/50/75/90%，note-level pitch/onset/duration、轮廓、编辑距离）。
- [ ] 无条件生成 ≥32 种子，valid/nonempty/density/range/interval/key/motif/重复/最近邻。
- [ ] 导出每轮固定种子试听包（MIDI/WAV/PNG）+ 索引。
- [ ] baseline 与最佳模型 3 seeds 复现。

## P4 迭代
- [ ] 依据失败诊断做假设实验（表示/噪声/容量/采样/结构）。

## 2026-12-09 更新
- [x] 评估修正：sampler 传递 + pooled/micro；hybrid test 10% pitch 0.421。
- [x] 3 seeds：2026 完成；2027 完成并复评；2028 训练/评估中。
- [ ] v2 数据（窗口开头 HOLD→REST）复训 hybrid，与 v1 对比。
- [ ] 若 v2 更优：用 v2 重训生成专用模型并重导出试听包。
- [ ] 8 小节窗口 / bar-phase+inversion 增强（战略审阅建议，时间允许再做）。
- [ ] 最终固定种子试听包 + 索引 + 结果说明（不用课程报告）。
