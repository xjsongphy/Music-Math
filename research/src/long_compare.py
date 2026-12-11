"""Compare long-range structure of real windows and generated melodies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import load_windows
from long_analysis import plot_similarity, report, similarity

KEYS = ["offdiag_mean", "lag4", "lag8", "lag16", "lag32", "high_sim_ratio",
        "exact_duplicate_bars", "duplicate_ratio", "unique_bar_ratio", "motif4_repetition",
        "motif4_contour_repetition", "motif4_fuzzy_repetition", "motif4_rhythm_repetition",
        "long_high_sim_ratio", "silent_bar_ratio", "key_mode_share",
        "density", "rest_fraction", "stepwise_ratio", "pitch_span"]


def mean_report(tokens_list):
    rows = [report(t) for t in tokens_list]
    out = {}
    for k in KEYS:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        out[k] = float(np.mean(vals)) if vals else None
    out["n"] = len(rows)
    return out


def plot_mean(tokens_list, path, title):
    mats = [similarity(t) for t in tokens_list]
    n = min(m.shape[0] for m in mats)
    mean = np.mean([m[:n, :n] for m in mats], axis=0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=130)
    im = ax.imshow(mean, cmap="magma", vmin=0, vmax=1, origin="lower", interpolation="nearest")
    ax.set(xlabel="bar", ylabel="bar", title=title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="mean similarity")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-root", type=Path, default=Path("data"))
    ap.add_argument("--lengths", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    ap.add_argument("--gen", type=Path, help="generated.npz from long_gen")
    ap.add_argument("--out", type=Path, default=Path("runs/long_compare"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = {"real": {}, "generated": {}}
    for L in a.lengths:
        windows, meta = load_windows(a.long_root / f"bimmuda_long_{L}", "test")
        if not windows:
            continue
        pick = windows[:64]
        result["real"][L] = mean_report(pick)
        plot_mean(pick, a.out / f"similarity_real_{L}.png",
                  f"real test, {L} tokens ({L//64} bars), n={len(pick)}")
    if a.gen and a.gen.exists():
        tokens = np.load(a.gen)["tokens"]
        result["generated"]["1024"] = mean_report(tokens)
        plot_mean(tokens, a.out / "similarity_generated_1024.png",
                  f"generated, 1024 tokens (64 bars), n={len(tokens)}")
    (a.out / "compare.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    lines = ["# Long-range structure comparison", "",
             "| corpus | bars | offdiag | lag8 | lag16 | lag32 | high-sim | long-high | dup ratio | motif4 rep | key share | density | rest | stepwise | span |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for group in ("real", "generated"):
        for L, m in result[group].items():
            bars = int(L) // 16 if group == "real" else 64
            def f(k):
                v = m.get(k)
                return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
            lines.append(f"| {group} {L} | {bars} | {f('offdiag_mean')} | {f('lag8')} | "
                         f"{f('lag16')} | {f('lag32')} | {f('high_sim_ratio')} | "
                         f"{f('long_high_sim_ratio')} | {f('duplicate_ratio')} | "
                         f"{f('motif4_repetition')} | {f('key_mode_share')} | "
                         f"{f('density')} | {f('rest_fraction')} | {f('stepwise_ratio')} | {f('pitch_span')} |")
    (a.out / "COMPARE.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
