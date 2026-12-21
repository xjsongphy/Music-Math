# Checkpoints in this demo

- `tr_hybrid_best_pitch.pt` — **recommended reconstruction model** (Hybrid 3×Conv + 4L Transformer, d=192, T=128, transpose augmentation, pitch-weight 4, M02 reweight; selected by validation pitch CE at t=0.1T/0.5T).
- `gen_mix_best_token.pt` — **recommended generation model** (same architecture, reweight=mix, pitch-weight 0, selected by token CE); used with sampling temperature 1.0 and top-k 20/40.
- `baseline_t128_best.pt` — compatible Transformer 4×128 baseline (uniform CE, no reweight) for comparison.
- `*_model_config.json` — architecture config needed by `src.diffusion.load_model`.
- `*_selection_*.json` — epoch and validation metrics at selection.

Load with `research/.venv/Scripts/python.exe` and `research/src/diffusion.py:load_model`. Do not use `torch.load(weights_only=False)` on untrusted files.
