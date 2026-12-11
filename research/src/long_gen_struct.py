"""Motif-conditioned long generation: fix a few A/B motifs and diffuse the rest.

This is a structure-conditioned variant, not evidence that the unconditional
model learned repetition.  Report it separately.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import load_windows
from diffusion import STEPS, generate_batch, load_model
from evaluate import generation_metrics, reconstruct_batch
from long_analysis import plot_similarity, report
from metrics import melody_stats
from render import export_case
from representation import MASK, repair_holds

BAR = 16
MOTIF_BARS = 4
BLOCKS = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best_token.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    model, cfg = load_model(a.model / a.checkpoint, a.device)
    length = 1024
    motif_len = MOTIF_BARS * BAR
    plan = {0: "A", 4: "B", 8: "A", 12: "B"}
    train, _ = load_windows(a.data, "train")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "audio").mkdir(exist_ok=True)
    (a.out / "similarity").mkdir(exist_ok=True)
    tokens, rows, met = [], [], []
    for i in range(a.n):
        g = torch.Generator().manual_seed(a.seed * 1000 + i)
        A = repair_holds(generate_batch(model, 1, motif_len, STEPS, generator=g,
                                        temperature=1.0, mode="sample", device=a.device,
                                        top_k=a.top_k)[0].astype(np.uint8))[0]
        gB = torch.Generator().manual_seed(a.seed * 2000 + i)
        B = repair_holds(generate_batch(model, 1, motif_len, STEPS, generator=gB,
                                        temperature=1.0, mode="sample", device=a.device,
                                        top_k=a.top_k)[0].astype(np.uint8))[0]
        observed = np.full(length, MASK, dtype=np.uint8)
        hidden = np.ones(length, dtype=bool)
        for block, tag in plan.items():
            s = block * MOTIF_BARS * BAR
            observed[s:s + motif_len] = A if tag == "A" else B
            hidden[s:s + motif_len] = False
        pred = reconstruct_batch(model, observed[None], hidden[None],
                                 round(0.75 * STEPS), device=a.device, mode="oneshot")[0]
        pred = repair_holds(pred.astype(np.uint8))[0]
        tokens.append(pred)
        rows.append(report(pred))
        met.append(melody_stats(pred))
        d = a.out / "audio" / f"{i:02d}"
        export_case(d, "generated", pred, title=f"motif-conditioned seed {a.seed*1000+i}",
                    total_beats=length / 4, bpm=a.bpm)
        plot_similarity(pred, a.out / "similarity" / f"{i:02d}.png",
                        title=f"motif-conditioned {i}")
    np.savez_compressed(a.out / "generated.npz", tokens=np.stack(tokens))
    metrics, per = generation_metrics(tokens, train)
    metrics["interval_nn"] = 0.0
    long_agg = {}
    for k in ("offdiag_mean", "lag8", "lag16", "lag32", "high_sim_ratio",
              "duplicate_ratio", "motif4_repetition", "key_mode_share"):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        long_agg[k] = float(np.mean(vals)) if vals else None
    summary = dict(config=cfg, seed=a.seed, n=a.n, length=length, bpm=a.bpm,
                   mode="motif-conditioned ABAB plan", plan=plan, metrics=metrics,
                   long=long_agg)
    (a.out / "generation.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    (a.out / "per_sample.json").write_text(json.dumps(per, indent=1), encoding="utf8")
    (a.out / "long_per_sample.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    with (a.out / "index.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "seed", "duration_s", "n_notes", "density", "rest_fraction",
                    "pitch_span", "stepwise_ratio", "offdiag_mean", "lag16",
                    "duplicate_ratio", "motif4_repetition"])
        for i, (m, r) in enumerate(zip(per, rows)):
            w.writerow([i, a.seed * 1000 + i, length / 4 * 60 / a.bpm, m["n_notes"],
                        m["density"], m["rest_fraction"], m["pitch_span"],
                        m["stepwise_ratio"], r["offdiag_mean"], r.get("lag16"),
                        r["duplicate_ratio"], r["motif4_repetition"]])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
