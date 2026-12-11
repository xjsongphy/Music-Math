"""Generate and export long (default 1024-token) melodies + structure metrics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import load_windows
from diffusion import STEPS, generate_batch, load_model
from evaluate import generation_metrics
from metrics import interval_grams, melody_stats, nearest_interval_match
from long_analysis import plot_similarity, report
from render import export_case
from representation import repair_holds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best_pitch.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--sampler", choices=["sample", "greedy", "confidence_sample"], default="sample")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--export", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-density", type=float, default=0.25)
    ap.add_argument("--max-rest", type=float, default=0.80)
    ap.add_argument("--max-attempts", type=int, default=40)
    a = ap.parse_args()
    model, cfg = load_model(a.model / a.checkpoint, a.device)
    train, _ = load_windows(a.data, "train")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "audio").mkdir(exist_ok=True)
    (a.out / "similarity").mkdir(exist_ok=True)
    tokens, long_rows, raw_invalid = [], [], 0
    attempts = rejected = 0
    while len(tokens) < a.n and attempts < a.max_attempts:
        gen = torch.Generator().manual_seed(a.seed * 1000 + attempts)
        tok = generate_batch(model, 1, a.length, STEPS, generator=gen,
                             temperature=a.temperature, mode=a.sampler,
                             device=a.device, top_k=a.top_k)[0].astype(np.uint8)
        fixed, bad = repair_holds(tok)
        attempts += 1
        stats = melody_stats(fixed)
        if stats["density"] < a.min_density or stats["rest_fraction"] > a.max_rest:
            rejected += 1
            continue
        i = len(tokens)
        raw_invalid += bad
        tokens.append(fixed)
        long_rows.append(report(fixed))
        if i < a.export:
            d = a.out / "audio" / f"{i:02d}"
            export_case(d, "generated", fixed, title=f"long generated seed {a.seed*1000+attempts-1}",
                        total_beats=a.length / 4, bpm=a.bpm)
            plot_similarity(fixed, a.out / "similarity" / f"{i:02d}.png",
                            title=f"generated sample {i} (seed {a.seed*1000+attempts-1})")
    if len(tokens) < a.n:
        print(f"warning: only {len(tokens)} healthy samples after {attempts} attempts")
    np.savez_compressed(a.out / "generated.npz", tokens=np.stack(tokens))
    metrics, per = generation_metrics(tokens, train)
    train_interval = [set(interval_grams(t)) for t in train]
    interval_nn = [nearest_interval_match(t, train_interval) for t in tokens]
    metrics["interval_nn"] = float(np.mean(interval_nn))
    long_agg = {}
    for key in ("offdiag_mean", "lag8", "lag16", "lag32", "high_sim_ratio",
                "exact_duplicate_bars", "longest_exact_run", "key_mode_share",
                "motif4_repetition", "motif4_contour_repetition",
                "motif4_fuzzy_repetition", "duplicate_ratio"):
        vals = [r[key] for r in long_rows if isinstance(r.get(key), (int, float))]
        long_agg[key] = float(np.mean(vals)) if vals else None
    summary = dict(config=cfg, seed=a.seed, n=a.n, length=a.length, bpm=a.bpm,
                   top_k=a.top_k, sampler=a.sampler, temperature=a.temperature,
                   raw_invalid_holds=raw_invalid, attempts=attempts, rejected=rejected,
                   metrics=metrics, long=long_agg)
    (a.out / "generation.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    (a.out / "per_sample.json").write_text(json.dumps(per, indent=1), encoding="utf8")
    (a.out / "long_per_sample.json").write_text(json.dumps(long_rows, indent=1), encoding="utf8")
    with (a.out / "index.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "seed", "duration_s", "n_notes", "density", "rest_fraction",
                    "pitch_span", "stepwise_ratio", "offdiag_mean", "lag8", "lag16",
                    "lag32", "high_sim_ratio", "longest_exact_run"])
        for i, (m, r) in enumerate(zip(per, long_rows)):
            w.writerow([i, a.seed * 1000 + i, a.length / 4 * 60 / a.bpm,
                        m.get("n_notes"), m.get("density"), m.get("rest_fraction"),
                        m.get("pitch_span"), m.get("stepwise_ratio"),
                        r.get("offdiag_mean"), r.get("lag8"), r.get("lag16"),
                        r.get("lag32"), r.get("high_sim_ratio"), r.get("longest_exact_run")])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
