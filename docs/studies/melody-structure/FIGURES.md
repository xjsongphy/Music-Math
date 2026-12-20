# 统计图索引

[研究报告材料](MELODY_RESULTS.md)　｜　[听感指南](LISTENING_GUIDE.md)　｜　[首页](README.md)

相同图表只保存一份。每行列出使用该图的阶段与数据划分，保留所有不重复的统计图。

| 指标 | 实验与分组 | 统计图 |
|---|---|---|
| 遮盖数量与理论期望 | 数据 · OneRepublic / Markov · OneRepublic / 重建 · OneRepublic | [PNG](01-data/onerepublic/mask_expectation.png) |
| 遮盖数量与理论期望 | 数据 · 测试集 / Markov · 测试集 / 重建 · 测试集 | [PNG](01-data/test/mask_expectation.png) |
| 原曲事件 | 数据 · 测试集 / Markov · 测试集 / 重建 · 测试集 | [PNG](01-data/test/original_events.png) |
| 原曲拍内分布 | 数据 · 测试集 / Markov · 测试集 / 重建 · 测试集 | [PNG](01-data/test/original_grid.png) |
| 遮盖数量与理论期望 | 数据 · 验证集 / Markov · 验证集 / 重建 · 验证集 | [PNG](01-data/val/mask_expectation.png) |
| 原曲事件 | 数据 · 验证集 / Markov · 验证集 / 重建 · 验证集 | [PNG](01-data/val/original_events.png) |
| 原曲拍内分布 | 数据 · 验证集 / Markov · 验证集 / 重建 · 验证集 | [PNG](01-data/val/original_grid.png) |
| 拍位起音 | Markov · OneRepublic / 重建 · OneRepublic | [PNG](02-markov/onerepublic/recon_grid.png) |
| 重复线索干预 | Markov · OneRepublic / 重建 · OneRepublic | [PNG](02-markov/onerepublic/recon_motif.png) |
| 旋律转折 | Markov · OneRepublic / Markov · OneRepublic · 单次抽样 / 重建 · OneRepublic / 重建 · OneRepublic · 单次抽样 | [PNG](02-markov/onerepublic/recon_turns.png) |
| 拍位起音 | Markov · 测试集 | [PNG](02-markov/test/recon_grid.png) |
| 重复线索干预 | Markov · 测试集 | [PNG](02-markov/test/recon_motif.png) |
| 旋律转折 | Markov · 测试集 | [PNG](02-markov/test/recon_turns.png) |
| 旋律转折 | Markov · 测试集 · 单次抽样 | [PNG](02-markov/test/single_draw/recon_turns.png) |
| 拍位起音 | Markov · 验证集 | [PNG](02-markov/val/recon_grid.png) |
| 重复线索干预 | Markov · 验证集 | [PNG](02-markov/val/recon_motif.png) |
| 旋律转折 | Markov · 验证集 | [PNG](02-markov/val/recon_turns.png) |
| 旋律转折 | Markov · 验证集 · 单次抽样 | [PNG](02-markov/val/single_draw/recon_turns.png) |
| 五档遮盖评估 | 重建 | [PNG](03-reconstruction/benchmark.png) |
| 重建训练曲线 | 重建 | [PNG](03-reconstruction/learning.png) |
| 拍位起音 | 重建 · 测试集 | [PNG](03-reconstruction/test/recon_grid.png) |
| 重复线索干预 | 重建 · 测试集 | [PNG](03-reconstruction/test/recon_motif.png) |
| 旋律转折 | 重建 · 测试集 | [PNG](03-reconstruction/test/recon_turns.png) |
| 旋律转折 | 重建 · 测试集 · 单次抽样 | [PNG](03-reconstruction/test/single_draw/recon_turns.png) |
| 拍位起音 | 重建 · 验证集 | [PNG](03-reconstruction/val/recon_grid.png) |
| 重复线索干预 | 重建 · 验证集 | [PNG](03-reconstruction/val/recon_motif.png) |
| 旋律转折 | 重建 · 验证集 | [PNG](03-reconstruction/val/recon_turns.png) |
| 旋律转折 | 重建 · 验证集 · 单次抽样 | [PNG](03-reconstruction/val/single_draw/recon_turns.png) |
| 旋律轮廓 | 生成 | [PNG](04-generation/contour.png) |
| 生成模型学习曲线 | 生成 | [PNG](04-generation/fit.png) |
| 重复动机 | 生成 | [PNG](04-generation/motif.png) |
| 采样方式比较 | 生成 · 采样对照 | [PNG](04-generation/random_reveal/samplers.png) |
| 节拍与延音 | 生成 | [PNG](04-generation/rhythm.png) |
