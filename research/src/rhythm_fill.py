"""Hierarchical generation: diffusion over rhythm skeletons, then pitch infill."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load_windows
from diffusion import STEPS, generate_batch, load_model
from evaluate import generation_metrics, reconstruct_batch
from long_analysis import motif_repetition, plot_similarity, report
from long_gen import export_case
from metrics import melody_stats
from representation import MASK, PITCH_BASE, REST, repair_holds, token_for_pitch

ONSET = PITCH_BASE


def rhythm_of(tokens):
    return np.where(np.asarray(tokens) >= PITCH_BASE, ONSET, tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/bimmuda_long_1024"))
    ap.add_argument("--rhythm-data", type=Path, default=Path("data/bimmuda_long_1024_rhythm"))
    ap.add_argument("--rhythm-model", type=Path, required=True)
    ap.add_argument("--pitch-model", type=Path, default=Path("runs/long_prog_1024"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--sampler", default="confidence_sample")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--export", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-onset", type=float, default=0.10)
    ap.add_argument("--max-onset", type=float, default=0.45)
    ap.add_argument("--rhythm-source", choices=["diffusion", "real"], default="diffusion")
    ap.add_argument("--onset-bias", type=float, default=0.0)
    ap.add_argument("--pitch-mode", choices=["confidence", "sample", "oneshot"], default="confidence")
    ap.add_argument("--pitch-temperature", type=float, default=1.0)
    ap.add_argument("--max-attempts", type=int, default=40)
    a = ap.parse_args()

    rh_model, _ = load_model(a.rhythm_model / "best_token.pt", a.device)
    p_model, _ = load_model(a.pitch_model / "best_pitch.pt", a.device)
    bias = None
    if a.onset_bias:
        bias = np.zeros(89, dtype=np.float32)
        bias[ONSET] = a.onset_bias
    train_full, _ = load_windows(a.data, "train")
    real_rhythms = []
    if a.rhythm_source == "real":
        test_windows, _ = load_windows(a.data, "test")
        real_rhythms = [rhythm_of(t) for t in test_windows[:a.n]]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "audio").mkdir(exist_ok=True)
    (a.out / "similarity").mkdir(exist_ok=True)

    rows, per, filled, rhythm_rows = [], [], [], []
    attempts = 0
    while len(filled) < min(a.n, len(real_rhythms) if real_rhythms else a.n) and attempts < a.max_attempts:
        attempts += 1
        if real_rhythms:
            if attempts - 1 >= len(real_rhythms):
                break
            rh = real_rhythms[attempts - 1]
        else:
            gen = torch.Generator().manual_seed(a.seed * 1000 + attempts - 1)
            rh = generate_batch(rh_model, 1, a.length, STEPS, generator=gen,
                                mode=a.sampler, device=a.device, top_k=a.top_k,
                                logit_bias=bias)[0]
        rh = np.where((rh == 0) | (rh == 1) | (rh == ONSET), rh, REST).astype(np.uint8)
        onset = rh == ONSET
        rate = float(onset.mean())
        if not (a.min_onset <= rate <= a.max_onset):
            continue
        skeleton = np.where(onset, token_for_pitch(60), rh).astype(np.uint8)
        out = reconstruct_batch(p_model, skeleton[None], onset[None], STEPS,
                                device=a.device, mode=a.pitch_mode,
                                temperature=a.pitch_temperature,
                                pitch_only=onset[None])[0]
        fixed, _ = repair_holds(out.astype(np.uint8))
        st = melody_stats(fixed)
        if st["density"] < 0.2 or st["rest_fraction"] > 0.8:
            continue
        i = len(filled)
        fz, ct, ry, nch = motif_repetition(fixed)
        rhythm_rows.append(dict(i=i, onset_rate=rate,
                                rhythm_repeat=float(ry), rhythm_chunks=int(nch)))
        rows.append(report(fixed))
        per.append(st)
        filled.append(fixed)
        if i < a.export:
            export_case(a.out / "audio" / f"{i:02d}", "hierarchical", fixed,
                        title=f"hierarchical rhythm->pitch sample {i}",
                        total_beats=a.length / 4, bpm=a.bpm)
            plot_similarity(fixed, a.out / "similarity" / f"{i:02d}.png",
                            title=f"hierarchical sample {i}")
    if len(filled) < a.n:
        print(f"warning: only {len(filled)} healthy samples after {attempts} attempts")

    tokens = np.stack(filled)
    np.savez_compressed(a.out / "generated.npz", tokens=tokens)
    metrics, per_m = generation_metrics(filled, train_full)
    long_agg = {}
    for k in ("offdiag_mean", "lag8", "lag16", "lag32", "high_sim_ratio",
              "exact_duplicate_bars", "longest_exact_run", "key_mode_share",
              "motif4_repetition", "motif4_contour_repetition",
              "motif4_fuzzy_repetition", "motif4_rhythm_repetition", "duplicate_ratio"):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        long_agg[k] = float(np.mean(vals)) if vals else None
    summary = dict(config=dict(length=a.length, bpm=a.bpm, top_k=a.top_k,
                               sampler=a.sampler, seed=a.seed,
                               rhythm_source=a.rhythm_source, onset_bias=a.onset_bias),
                   n=len(filled), attempts=attempts,
                   metrics=metrics, long=long_agg,
                   rhythm=dict(onset_rate=float(np.mean([r["onset_rate"] for r in rhythm_rows])),
                               rhythm_repeat=float(np.mean([r["rhythm_repeat"] for r in rhythm_rows]))))
    (a.out / "generation.json").write_text(json.dumps(summary, indent=2))
    (a.out / "long_per_sample.json").write_text(json.dumps(rows, indent=1))
    (a.out / "rhythm_per_sample.json").write_text(json.dumps(rhythm_rows, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
