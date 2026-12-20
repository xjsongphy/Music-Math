# Ablation (test, pooled/micro, one-shot, 3 repeats, seed 2026)

| model | 10% pitch | 10% token | 10% note F1 | 50% pitch | 90% pitch |
|---|---|---|---|---|---|
| T128 baseline (Transformer 4×128, uniform CE) | 0.245 | 0.729 | 0.294 | 0.199 | 0.084 |
| + M02 reweight (pw0, 6×192) | 0.272 | 0.746 | 0.325 | 0.207 | 0.078 |
| + pitch weight 4 + transpose (6×192) | 0.410 | 0.686 | 0.359 | 0.326 | 0.205 |
| + Hybrid Conv+Transformer (final) | **0.422** | 0.699 | **0.372** | **0.342** | 0.202 |
| Markov baseline | 0.046 | 0.466 | 0.046 | 0.037 | 0.021 |
| identity (fill REST) | 0.000 | 0.221 | — | 0.000 | 0.000 |

Notes: token accuracy is highest for the baseline at low noise because it copies HOLD/REST; exact pitch and note F1 improve substantially with reweighting + pitch weighting + augmentation. At 90% the reweighted pw0 model is worse on pitch (0.078) because high-noise steps were downweighted; the final model (pw4 + hybrid) restores 0.202. No single model dominates all metrics; both reconstruction-oriented and token-oriented checkpoints are kept.
