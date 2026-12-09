"""Sweep generation hyperparameters against real-data distribution moments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load_windows
from diffusion import STEPS, generate_batch, load_model
from metrics import melody_stats, nearest_neighbor, ngram_repetition
from representation import repair_holds

REAL = dict(density=1.26, rest=0.255, span=9.2, stepwise=0.715, interval=2.07, repeat=0.305)


def summarize(tokens, train_grams):
    rows = [melody_stats(t) for t in tokens]
    rep = [ngram_repetition(t, 4) for t in tokens]
    nn = [nearest_neighbor(t, train_grams, 6) for t in tokens]
    out = dict(density=float(np.mean([r["density"] for r in rows])),
               rest=float(np.mean([r["rest_fraction"] for r in rows])),
               span=float(np.mean([r["pitch_span"] for r in rows if r["pitch_span"] is not None])),
               stepwise=float(np.mean([r["stepwise_ratio"] for r in rows if r["stepwise_ratio"] is not None])),
               interval=float(np.mean([r["mean_abs_interval"] for r in rows if r["mean_abs_interval"] is not None])),
               repeat=float(np.mean([r["repeat_ratio"] for r in rows if r["repeat_ratio"] is not None])),
               ngram_rep=float(np.mean(rep)), nn=float(np.mean(nn)),
               invalid=int(sum(repair_holds(t)[1] for t in tokens)),
               nonempty=float(np.mean([r["nonempty"] for r in rows])))
    d = (abs(out["density"] - REAL["density"]) / REAL["density"]
         + abs(out["rest"] - REAL["rest"])
         + abs(out["span"] - REAL["span"]) / REAL["span"]
         + abs(out["stepwise"] - REAL["stepwise"])
         + abs(out["interval"] - REAL["interval"]) / REAL["interval"]
         + abs(out["repeat"] - REAL["repeat"]))
    d += max(0.0, out["nn"] - 0.10) * 5 + max(0.0, out["repeat"] - 0.45) * 5
    out["distance"] = float(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/bimmuda_4_4"))
    ap.add_argument("--model", type=Path, default=Path("runs/gen_none"))
    ap.add_argument("--out", type=Path, default=Path("runs/gen_sweep.json"))
    a = ap.parse_args()
    model, _ = load_model(a.model / "best_token.pt")
    train, _ = load_windows(a.data, "train")
    train_grams = [[tuple(np.asarray(w)[i:i + 6]) for i in range(len(w) - 5)] for w in train]
    rows = []
    for sampler in ("sample", "confidence_sample"):
        for temp in (0.7, 0.85, 1.0):
            for k in (0, 10, 20):
                gen = torch.Generator().manual_seed(2026)
                tokens = generate_batch(model, 32, 64, STEPS, generator=gen, temperature=temp,
                                        mode=sampler, device="cuda", top_k=k)
                m = summarize([t.astype(np.uint8) for t in tokens], train_grams)
                m.update(sampler=sampler, temp=temp, top_k=k)
                rows.append(m)
                print(json.dumps(m), flush=True)
    rows.sort(key=lambda r: r["distance"])
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf8")
    print("BEST", json.dumps(rows[0], indent=1))


if __name__ == "__main__":
    main()
