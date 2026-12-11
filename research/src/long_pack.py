"""Export a small long-window reconstruction listening pack."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import load_windows
from diffusion import STEPS, load_model
from evaluate import masked_level, reconstruct_batch
from metrics import note_scores, token_scores
from render import export_case
from representation import REST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best_pitch.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "onerepublic"])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--levels", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    model, cfg = load_model(a.model / a.checkpoint, a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    index = []
    for split in a.splits:
        windows, meta = load_windows(a.data, split)
        if not windows:
            continue
        pick = ([len(windows) // 2] if a.n == 1 else
                [int(round(k * (len(windows) - 1) / max(1, a.n - 1))) for k in range(a.n)])
        clean = np.stack([np.asarray(windows[i]) for i in pick]).astype(np.int64)
        for level in a.levels:
            rng = np.random.default_rng(a.seed + int(level * 1000))
            hidden = masked_level(clean, level, rng)
            observed = clean.copy()
            observed[hidden] = REST
            pred = reconstruct_batch(model, observed, hidden, round(level * STEPS),
                                     device=a.device, mode="oneshot")
            for j, i in enumerate(pick):
                d = a.out / split / f"level{int(level*100):02d}" / f"{j:02d}"
                title = f"{meta[i]['artist']} - {meta[i]['title']} [{meta[i]['window_id']}]"
                export_case(d / "reference", "reference", clean[j], title="reference " + title,
                            total_beats=len(clean[j]) / 4, bpm=a.bpm)
                noisy = clean[j].copy()
                noisy[hidden[j]] = REST
                export_case(d / "noisy", "noisy", noisy, title=f"noisy {int(level*100)}% " + title,
                            total_beats=len(clean[j]) / 4, bpm=a.bpm)
                export_case(d / "prediction", "prediction", pred[j],
                            title=f"recon {int(level*100)}% " + title,
                            total_beats=len(clean[j]) / 4, bpm=a.bpm)
                ts = token_scores(clean[j], pred[j], hidden[j])
                ns = note_scores(clean[j], pred[j], hidden[j])
                index.append(dict(split=split, level=level, j=j, window_id=meta[i]["window_id"],
                                  title=meta[i]["title"], artist=meta[i]["artist"],
                                  folder=str(d.relative_to(a.out)).replace("\\", "/"),
                                  hidden=ts["hidden"], pitch_acc=ts.get("pitch_onset_acc"),
                                  token_acc=ts.get("token_acc"), note_f1=ns["note_f1"]))
    with (a.out / "index.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    (a.out / "settings.json").write_text(json.dumps(dict(model=str(a.model), seed=a.seed,
                                                        levels=a.levels, n=a.n, bpm=a.bpm)),
                                        encoding="utf8")
    print("wrote", a.out, "cases", len(index))


if __name__ == "__main__":
    main()
