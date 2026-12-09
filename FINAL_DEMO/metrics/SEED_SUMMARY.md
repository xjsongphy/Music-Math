# 3-seed reconstruction summary (one-shot x0, pooled/micro)

Model: Hybrid (3×Conv + 4L Transformer, d=192), T=128, transpose augmentation, pw4, pitch-CE checkpoint.
Seeds: 2026, 2027, 2028. Test = 338 held-out windows from 27 artist-disjoint songs.

| split | noise | pitch | token | note F1 |
|---|---|---|---|---|
| test | 10% | 0.422 ± 0.001 | 0.699 ± 0.001 | 0.372 ± 0.003 |
| test | 25% | 0.386 ± 0.002 | 0.670 ± 0.002 | 0.347 ± 0.004 |
| test | 50% | 0.342 ± 0.007 | 0.625 ± 0.004 | 0.312 ± 0.008 |
| test | 75% | 0.274 ± 0.007 | 0.547 ± 0.006 | 0.263 ± 0.006 |
| test | 90% | 0.202 ± 0.006 | 0.483 ± 0.005 | 0.204 ± 0.003 |
| val | 10% | 0.491 ± 0.002 | 0.686 ± 0.003 | 0.439 ± 0.002 |
| OneRepublic | 10% | 0.520 ± 0.026 | 0.697 | 0.426 |
| OneRepublic | 25% | 0.441 | 0.663 | 0.387 |
| OneRepublic | 50% | 0.414 | 0.630 | 0.360 |
| OneRepublic | 90% | 0.227 | 0.457 | 0.224 |

Controls (seed 2026, test 10%): Markov pitch 0.046 / token 0.466 / note F1 0.046; unigram 0.019/0.269/0.044; identity 0.000.

Source: `research/runs/seed_summary.json`, `research/runs/hybrid_eval_fixed/summary.csv`, `runs/tr_hybrid_s2027_eval_fixed`, `runs/tr_hybrid_s2028_eval_fixed`, `runs/tr_hybrid_s202*_or`.
