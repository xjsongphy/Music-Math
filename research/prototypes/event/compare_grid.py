"""Supplementary level-matched reference for the grid baseline (read-only).

The task quotes the grid model's test numbers at 10% masking (pitch_onset_acc
~0.20, token_acc 0.69) and its token accuracy by noise level, but not its pitch
accuracy at the higher levels.  This script re-evaluates the *existing* grid
checkpoint (``research/runs/grid_pw4``) on ``research/data/bimmuda_4_4`` with
the same 3-repeat protocol used for the event model, so both representations
can be compared level by level.  Nothing under ``research/src|runs|data`` is
modified; their modules are imported as-is.

    python compare_grid.py [--run runs/grid_pw4] [--out grid_reference.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from data import load_windows                      # noqa: E402
import diffusion as grid_diffusion                 # noqa: E402
from evaluate import reconstruct_batch             # noqa: E402
from metrics import note_scores, token_scores      # noqa: E402
from representation import PAD, PITCH_BASE, REST   # noqa: E402


def load_grid_model(run_dir, device="cuda"):
    """Load a grid checkpoint, honouring its own diffusion-step count.

    ``src/diffusion.py`` currently declares STEPS=128 (newer schedule) while the
    checkpoints in ``runs/`` were trained with STEPS=64, which only affects the
    size of the time embedding.
    """
    import torch
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "model_config.json").read_text(encoding="utf8"))
    grid_diffusion.STEPS = int(cfg.get("steps", 64))
    model = grid_diffusion.Denoiser(width=cfg["width"], layers=cfg["layers"],
                                    max_len=cfg["max_len"]).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device,
                                     weights_only=True))
    model.eval()
    return model, cfg


def copy_last_pitch(tokens, hidden):
    """Grid-space analogue of the event copy-last baseline.

    For a masked slot predict the pitch token of the nearest visible onset
    (left first, then right); if there is none predict REST.  HOLD is never
    predicted, so the mask is resolved to a note or a rest.
    """
    tokens = np.asarray(tokens)
    out = tokens.copy()
    width = len(tokens)
    visible = np.flatnonzero(~hidden & (tokens >= PITCH_BASE))
    for i in np.flatnonzero(hidden):
        left = visible[visible < i]
        right = visible[visible > i]
        if len(left):
            out[i] = tokens[left[-1]]
        elif len(right):
            out[i] = tokens[right[0]]
        else:
            out[i] = REST
    return out


def reconstruct_greedy(model, observed, hidden, start_time, generator, device="cuda",
                       batch_size=256):
    """Same absorbing ancestral loop as src/evaluate.reconstruct_batch but the
    reveal value is the argmax of the model's x_0 distribution (deterministic
    given the reveal schedule)."""
    import torch
    from representation import MASK
    out = []
    for begin in range(0, len(observed), batch_size):
        obs = torch.as_tensor(observed[begin:begin + batch_size], dtype=torch.long,
                              device=device)
        hid = torch.as_tensor(hidden[begin:begin + batch_size], dtype=torch.bool,
                              device=device)
        tokens = obs.masked_fill(hid, MASK)
        missing = hid.clone()
        for step in range(start_time, 0, -1):
            if not missing.any():
                break
            logits = model(tokens, torch.full((len(tokens),), step, dtype=torch.long,
                                              device=device))
            draw = torch.rand(missing.shape, generator=generator, device="cpu").to(device)
            reveal = missing & (draw < 1.0 / step)
            if reveal.any():
                picks = logits.argmax(-1)
                tokens[reveal] = picks[reveal]
                missing[reveal] = False
        out.append(tokens.cpu().numpy())
    return np.concatenate(out)


def evaluate(run_dir, data_dir, levels, repeats=3, seed=2026, device="cuda"):
    import torch
    torch.manual_seed(seed)   # src/evaluate samples with the global RNG
    tokens, meta = load_windows(data_dir, "test")
    clean = np.stack([np.asarray(t) for t in tokens]).astype(np.int64)
    model, cfg = load_grid_model(run_dir, device=device)
    steps = int(cfg.get("steps", 64))
    rng = np.random.default_rng(seed)
    collected = {"diffusion": {}, "diffusion_greedy": {}, "copy_last_pitch": {}}
    result = {"diffusion": {}, "diffusion_greedy": {}, "copy_last_pitch": {}}
    for level in levels:
        masks = [rng.random(clean.shape) < level for _ in range(repeats)]
        for rep, hidden in enumerate(masks):
            observed = clean.copy()
            observed[hidden] = 0
            pred = reconstruct_batch(model, observed, hidden,
                                     max(1, int(round(level * steps))),
                                     generator=__import__("torch").Generator()
                                     .manual_seed(seed + rep), device=device)
            greedy = reconstruct_greedy(model, observed, hidden,
                                        max(1, int(round(level * steps))),
                                        __import__("torch").Generator().manual_seed(seed + rep),
                                        device=device)
            base = np.stack([copy_last_pitch(clean[i], hidden[i]) for i in range(len(clean))])
            for name, pr in (("diffusion", pred), ("diffusion_greedy", greedy),
                             ("copy_last_pitch", base)):
                for i in range(len(clean)):
                    row = dict(token_scores(clean[i], pr[i], hidden[i]),
                               **{k: v for k, v in note_scores(clean[i], pr[i], hidden[i]).items()
                                  if k in ("note_f1", "note_precision", "note_recall")})
                    collected[name].setdefault(str(level), {}).setdefault(i, []).append(row)
    for name, by_level in collected.items():
        for level, by_window in by_level.items():
            keys = sorted({k for rows in by_window.values() for r in rows for k in r})
            agg = {}
            for k in keys:
                per_window = [float(np.mean([r[k] for r in rows if isinstance(r.get(k), (int, float))]))
                              for rows in by_window.values()
                              if any(isinstance(r.get(k), (int, float)) for r in rows)]
                if per_window:
                    agg[k] = float(np.mean(per_window))
                    if len(per_window) > 1:
                        agg[f"{k}_sem"] = float(np.std(per_window, ddof=1)
                                                / np.sqrt(len(per_window)))
            result[name][level] = agg
    result["config"] = dict(run=str(run_dir), data=str(data_dir), seed=seed,
                            repeats=repeats, levels=levels,
                            windows=int(len(clean)), model=cfg)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs" / "grid_pw4"))
    ap.add_argument("--data", default=str(ROOT / "data" / "bimmuda_4_4"))
    ap.add_argument("--out", default=str(HERE / "grid_reference.json"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    res = evaluate(a.run, a.data, [0.1, 0.25, 0.5, 0.75, 0.9], device=a.device)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf8")
    for name in ("diffusion", "diffusion_greedy", "copy_last_pitch"):
        print(name)
        for lv, m in res[name].items():
            print(" ", lv, {k: round(m[k], 3) for k in
                            ("token_acc", "pitch_onset_acc", "rest_acc", "hold_acc", "note_f1")
                            if k in m})
        print("    pitch_onset_acc_sem", {lv: round(m.get("pitch_onset_acc_sem", -1), 3)
                                          for lv, m in res[name].items()})


if __name__ == "__main__":
    main()
