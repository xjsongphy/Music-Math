"""Sweep long-generation sampling settings against real 1024-token moments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load_windows
from diffusion import STEPS, generate_batch, load_model
from long_analysis import report
from metrics import melody_stats
from representation import repair_holds

REAL = dict(density=0.939, rest=0.388, span=17.7, stepwise=0.628,
            interval=2.22, repeat=0.254, offdiag=0.273, lag16=0.330,
            high=0.032, dup=0.465, motif=0.267)


def summarize(tokens):
    ms = [melody_stats(t) for t in tokens]
    ls = [report(t) for t in tokens]
    out = dict(
        density=float(np.mean([m["density"] for m in ms])),
        rest=float(np.mean([m["rest_fraction"] for m in ms])),
        span=float(np.mean([m["pitch_span"] for m in ms if m["pitch_span"] is not None])),
        stepwise=float(np.mean([m["stepwise_ratio"] for m in ms if m["stepwise_ratio"] is not None])),
        interval=float(np.mean([m["mean_abs_interval"] for m in ms if m["mean_abs_interval"] is not None])),
        repeat=float(np.mean([m["repeat_ratio"] for m in ms if m["repeat_ratio"] is not None])),
        offdiag=float(np.mean([x["offdiag_mean"] for x in ls])),
        lag16=float(np.mean([x["lag16"] for x in ls if x.get("lag16") is not None])),
        high=float(np.mean([x["high_sim_ratio"] for x in ls])),
        dup=float(np.mean([x["duplicate_ratio"] for x in ls])),
        motif=float(np.mean([x["motif4_repetition"] for x in ls])),
        nonempty=float(np.mean([m["nonempty"] for m in ms])),
        density_std=float(np.std([m["density"] for m in ms])),
        rest_std=float(np.std([m["rest_fraction"] for m in ms])),
        silent_rate=float(np.mean([m["density"] < 0.15 for m in ms])),
    )
    d = 0.0
    for k, w in (("density", 1.5), ("rest", 1.0), ("stepwise", 1.0),
                 ("interval", 1.0), ("repeat", 0.5), ("offdiag", 1.5),
                 ("lag16", 1.0), ("high", 1.0), ("dup", 0.5), ("motif", 0.5)):
        target = REAL[k]
        d += w * abs(out[k] - target) / max(1e-6, abs(target))
    if out["span"] is not None:
        d += abs(out["span"] - REAL["span"]) / REAL["span"]
    d += 2.0 * out["density_std"] + 2.0 * out["silent_rate"]
    out["distance"] = float(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/bimmuda_long_1024"))
    ap.add_argument("--model", type=Path, default=Path("runs/long_gen_1024"))
    ap.add_argument("--out", type=Path, default=Path("runs/long_sweep.json"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--length", type=int, default=1024)
    a = ap.parse_args()
    model, _ = load_model(a.model / "best_token.pt")
    rows = []
    for temp in (0.9, 1.0, 1.1):
        for k in (0, 20, 40):
            gen = torch.Generator().manual_seed(2026)
            toks = generate_batch(model, a.n, a.length, STEPS, generator=gen,
                                  temperature=temp, mode="sample", device="cuda", top_k=k)
            toks = [repair_holds(t.astype(np.uint8))[0] for t in toks]
            m = summarize(toks)
            m.update(temp=temp, top_k=k)
            rows.append(m)
            print(json.dumps(m), flush=True)
    rows.sort(key=lambda r: r["distance"])
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf8")
    print("BEST", json.dumps(rows[0], indent=1))


if __name__ == "__main__":
    main()
