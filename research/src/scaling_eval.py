"""Standardised validation/test metrics for scaling-law runs (fig08).

For one trained run, writes ``<run_dir>/scaling_eval.json`` with:
  - val_token_ce  : mean fixed-mask validation token CE at 10% / 50% noise
                    (same fixed masks as training: corrupt(seed=4242+t) on the
                    first 128 val windows, t = round(level*STEPS))
  - val_pitch_10  : pooled pitch-onset accuracy on val at 10% mask, one-shot,
                    3 repeats, seed 2026 (same protocol as long_eval.py)
  - val_pitch_50  : same at 50% mask
  - test_pitch_10 : same on test at 10% mask
  - n_params, width, layers, width_ffn (ffn dim = width * 4 for hybrid/transformer)

Usage (from research/):
    python src/scaling_eval.py --data data/bimmuda_long_1024 \
        --model runs/scale_width_192 --out runs/scale_width_192/scaling_eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import load_windows
from diffusion import STEPS, corrupt, load_model
from evaluate import masked_level, reconstruct_batch
from metrics import token_scores


def fixed_token_ce(model, val_tokens, level, device):
    t_value = round(level * STEPS)
    x = torch.as_tensor(np.stack([np.asarray(v, dtype=np.int64) for v in val_tokens[:128]]))
    t = torch.full((len(x),), t_value, dtype=torch.long)
    noisy, hide = corrupt(x.cpu(), t, torch.Generator().manual_seed(4242 + t_value))
    if not hide.any():
        return None
    logits = model(noisy.to(device), t.to(device))
    target = x.to(device)
    return float(F.cross_entropy(logits[hide.to(device)], target[hide.to(device)]).item())


def pooled_pitch_acc(model, windows, level, repeats, seed, device):
    clean = np.stack([np.asarray(w) for w in windows]).astype(np.int64)
    rng = np.random.default_rng(seed)
    correct = total = 0
    for rep in range(repeats):
        hidden = masked_level(clean, level, rng)
        observed = clean.copy()
        observed[hidden] = 0
        pred = reconstruct_batch(model, observed, hidden, round(level * STEPS),
                                 generator=torch.Generator().manual_seed(seed + rep),
                                 device=device, mode="oneshot")
        for i in range(len(clean)):
            sc = token_scores(clean[i], pred[i], hidden[i])
            correct += int(sc.get("pitch_correct", 0))
            total += int(sc.get("pitch_total", 0))
    return float(correct / total) if total else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/bimmuda_long_1024"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best_pitch.pt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    model, cfg = load_model(a.model / a.checkpoint, a.device)
    model.eval()
    val_tokens, _ = load_windows(a.data, "val")
    test_tokens, _ = load_windows(a.data, "test")
    if not val_tokens or not test_tokens:
        raise SystemExit(f"{a.data} 缺少 val/test split")

    ce_low = fixed_token_ce(model, val_tokens, 0.1, a.device)
    ce_mid = fixed_token_ce(model, val_tokens, 0.5, a.device)
    ces = [v for v in (ce_low, ce_mid) if v is not None]
    run_cfg = {}
    if (a.model / "config.json").is_file():
        run_cfg = json.loads((a.model / "config.json").read_text(encoding="utf8"))

    result = dict(
        model=str(a.model), checkpoint=a.checkpoint, data=str(a.data),
        arch=cfg.get("arch"), width=cfg.get("width"), layers=cfg.get("layers"),
        width_ffn=4 * int(cfg.get("width", 0)),
        n_params=int(sum(p.numel() for p in model.parameters())),
        epochs=run_cfg.get("epochs"), selected_epoch=None,
        val_token_ce=float(np.mean(ces)) if ces else None,
        val_token_ce_10=ce_low, val_token_ce_50=ce_mid,
        val_pitch_10=pooled_pitch_acc(model, val_tokens, 0.1, a.repeats, a.seed, a.device),
        val_pitch_50=pooled_pitch_acc(model, val_tokens, 0.5, a.repeats, a.seed, a.device),
        test_pitch_10=pooled_pitch_acc(model, test_tokens, 0.1, a.repeats, a.seed, a.device),
    )
    sel_p = a.model / "selection_pitch.json"
    if sel_p.is_file():
        try:
            result["selected_epoch"] = json.loads(sel_p.read_text(encoding="utf8")).get("epoch")
        except Exception:
            pass

    out = a.out or (a.model / "scaling_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
