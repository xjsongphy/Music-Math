"""Bar-level self-similarity and long-range structure metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from metrics import melody_stats
from representation import GRID, PITCH_BASE, REST, key_estimate, tokens_to_notes

BAR_STEPS = 16  # 4/4 bar in 16th grid


def bar_features(tokens, bar_steps=BAR_STEPS):
    tokens = np.asarray(tokens)
    n_bars = len(tokens) // bar_steps
    feats = np.zeros((n_bars, 12 + bar_steps + 25), dtype=float)
    for b in range(n_bars):
        sub = tokens[b * bar_steps:(b + 1) * bar_steps]
        notes, _ = tokens_to_notes(sub, grid=4)
        chroma = np.zeros(12)
        for n in notes:
            chroma[int(n.pitch) % 12] += n.duration
        rhythm = np.zeros(bar_steps)
        for i, t in enumerate(sub):
            if int(t) >= PITCH_BASE:
                rhythm[i] = 1.0
        intervals = np.zeros(25)
        for a, c in zip(notes, notes[1:]):
            d = int(np.clip(c.pitch - a.pitch, -12, 12)) + 12
            intervals[d] += 1.0
        for block, w in ((chroma, 1.0), (rhythm, 0.6), (intervals, 0.5)):
            norm = np.linalg.norm(block)
            if norm:
                block /= norm
        feats[b, :12] = chroma * 1.0
        feats[b, 12:12 + bar_steps] = rhythm * 0.6
        feats[b, 12 + bar_steps:] = intervals * 0.5
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = np.divide(feats, norms, out=np.zeros_like(feats), where=norms > 0)
    return feats


def similarity(tokens):
    f = bar_features(tokens)
    s = f @ f.T
    np.fill_diagonal(s, 1.0)
    return s


def lag_values(s, lags=(1, 2, 4, 8, 16, 32)):
    n = len(s)
    out = {}
    for k in lags:
        if k < n:
            out[f"lag{k}"] = float(np.mean(np.diag(s, k)))
    return out


def exact_bar_runs(tokens, bar_steps=BAR_STEPS):
    n = len(tokens) // bar_steps
    bars = [tuple(np.asarray(tokens)[i * bar_steps:(i + 1) * bar_steps]) for i in range(n)]
    musical = [b for b in bars if any(int(t) >= PITCH_BASE for t in b)]
    longest = run = 0
    prev = None
    for bar in bars:
        if not any(int(t) >= PITCH_BASE for t in bar):
            prev, run = None, 0
            continue
        if prev is not None and bar == prev:
            run += 1
        else:
            run = 1
        prev = bar
        longest = max(longest, run)
    unique = len(set(musical))
    return dict(unique_bars=unique, n_musical_bars=len(musical),
                exact_duplicate_bars=len(musical) - unique,
                longest_exact_run=longest, n_bars=n,
                silent_bar_ratio=1.0 - len(musical) / max(1, n))


def key_stability(tokens, chunk_bars=8):
    from representation import key_estimate
    step = chunk_bars * BAR_STEPS
    keys = []
    for start in range(0, max(1, len(tokens) - step + 1), step):
        tonic, conf = key_estimate(tokens[start:start + step])
        if conf > 0.1:
            keys.append(tonic)
    if not keys:
        return dict(key_mode=None, key_mode_share=0.0, n_chunks=0)
    vals, counts = np.unique(keys, return_counts=True)
    return dict(key_mode=int(vals[np.argmax(counts)]),
                key_mode_share=float(counts.max() / counts.sum()), n_chunks=len(keys))


def quarter_stats(tokens):
    q = len(tokens) // 4
    out = []
    for i in range(4):
        seg = tokens[i * q:(i + 1) * q]
        st = melody_stats(seg)
        out.append({k: st[k] for k in ("density", "rest_fraction", "stepwise_ratio",
                                       "pitch_span", "mean_abs_interval")})
    return out


def _chunk_signatures(tokens, n_bars=4):
    """Four-bar note signatures: (rhythm, interval sequence) in grid units."""
    t = np.asarray(tokens)
    sigs = []
    for i in range(max(0, len(t) // BAR_STEPS - n_bars + 1)):
        sub = t[i * BAR_STEPS:(i + n_bars) * BAR_STEPS]
        notes, _ = tokens_to_notes(sub, grid=4)
        if len(notes) < 4:
            continue
        rhythm = tuple((int(round(n.start * 4)), max(1, int(round(n.duration * 4))))
                       for n in notes)
        intervals = tuple(int(b.pitch) - int(a.pitch) for a, b in zip(notes, notes[1:]))
        sigs.append((rhythm, intervals))
    return sigs


def motif_repetition(tokens, tolerance=2):
    """Fraction of 4-bar chunks with an earlier rhythm+contour match.

    Exact tokens are stricter than a transposition-invariant contour match;
    tolerance allows small melodic variation while keeping rhythm identical.
    """
    sigs = _chunk_signatures(tokens)
    fuzzy = 0
    contour = 0
    rhythm = 0
    on = [tuple(s[0][i][0] for i in range(len(s[0]))) for s in sigs]
    for j, (r_j, iv_j) in enumerate(sigs):
        f = c = False
        for i in range(j):
            r_i, iv_i = sigs[i]
            if r_i != r_j or len(iv_i) != len(iv_j):
                continue
            if iv_i == iv_j:
                c = True
            if all(abs(a - b) <= tolerance for a, b in zip(iv_i, iv_j)):
                f = True
            if f and c:
                break
        fuzzy += f
        contour += c
        rhythm += any(on[i] == on[j] and len(sigs[i][1]) == len(iv_j) for i in range(j))
    n = max(1, len(sigs))
    return fuzzy / n, contour / n, rhythm / n, len(sigs)


def report(tokens):
    s = similarity(tokens)
    n = len(s)
    ii, jj = np.triu_indices(n, 1)
    upper = s[ii, jj]
    far = s[ii, jj][np.abs(ii - jj) >= 8]
    stats = melody_stats(tokens)
    rep = exact_bar_runs(tokens)
    chunks = []
    for i in range(max(0, n - 3)):
        bars = [np.asarray(tokens)[j * BAR_STEPS:(j + 1) * BAR_STEPS] for j in range(i, i + 4)]
        if all(any(int(t) >= PITCH_BASE for t in b) for b in bars):
            chunks.append(tuple(np.concatenate(bars)))
    motif_rep = 1.0 - len(set(chunks)) / max(1, len(chunks)) if chunks else 0.0
    fuzzy_rep, contour_rep, rhythm_rep, n_chunks = motif_repetition(tokens)
    out = dict(
        offdiag_mean=float(upper.mean()), offdiag_std=float(upper.std()),
        high_sim_ratio=float((upper >= 0.90).mean()),
        long_high_sim_ratio=float((far >= 0.90).mean()) if len(far) else None,
        motif4_repetition=float(motif_rep),
        motif4_contour_repetition=float(contour_rep),
        motif4_fuzzy_repetition=float(fuzzy_rep),
        motif4_rhythm_repetition=float(rhythm_rep),
        motif4_chunks=int(n_chunks),
        duplicate_ratio=float(rep["exact_duplicate_bars"] / max(1, rep["n_musical_bars"])),
        unique_bar_ratio=float(rep["unique_bars"] / max(1, rep["n_musical_bars"])),
        **lag_values(s), **rep, **key_stability(tokens),
        density=stats["density"], rest_fraction=stats["rest_fraction"],
        stepwise_ratio=stats["stepwise_ratio"], pitch_span=stats["pitch_span"],
        mean_abs_interval=stats["mean_abs_interval"],
        quarter=quarter_stats(tokens),
    )
    return out


def plot_similarity(tokens, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = similarity(tokens)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=130)
    im = ax.imshow(s, cmap="magma", vmin=0, vmax=1, origin="lower", interpolation="nearest")
    ax.set(xlabel="bar", ylabel="bar", title=title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="bar similarity")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return s


def structure_compare(target, pred):
    """Compare self-similarity structure of a reconstruction with its reference."""
    t = np.asarray(target)
    p = np.asarray(pred)
    st, sp = similarity(t), similarity(p)
    iu = np.triu_indices(len(st), 1)
    a, b = st[iu], sp[iu]
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    lags = {}
    for k in (4, 8, 16, 32):
        if k < len(st):
            lags[k] = abs(float(np.mean(np.diag(st, k)) - np.mean(np.diag(sp, k))))
    kt, _ = key_estimate(t)
    kp, _ = key_estimate(p)
    rt, rp = exact_bar_runs(t), exact_bar_runs(p)
    return dict(struct_corr=corr,
                struct_lag_mae=float(np.mean(list(lags.values()))) if lags else None,
                key_match=int(kt == kp),
                dup_ratio_pred=float(rp["exact_duplicate_bars"] / max(1, rp["n_musical_bars"])),
                dup_ratio_target=float(rt["exact_duplicate_bars"] / max(1, rt["n_musical_bars"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--outdir", type=Path, default=Path("runs/long_analysis"))
    a = ap.parse_args()
    tokens = np.load(a.npz)["tokens"]
    tokens = tokens if tokens.ndim == 1 else tokens[a.index]
    a.outdir.mkdir(parents=True, exist_ok=True)
    stats = report(tokens)
    plot_similarity(tokens, a.outdir / "similarity.png", title=f"{a.npz.name} #{a.index}")
    (a.outdir / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
