"""Baselines, reconstruction metrics, unconditional generation and export.

Metrics are computed on masked *events* (never on PAD slots):
    pitch_exact_acc   exact pitch token on masked note events
    pitch_within2_acc |pred - target| <= 2 semitones (note events)
    rest_exact_acc    exact REST prediction on masked rest events
    token_acc         exact pitch-token match over all masked events
    duration_acc      exact duration (16th ticks) on masked note events
    joint_acc         pitch AND duration exact on masked note events
    note_f1           note-level F1 after decoding the full window
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from event_data import (GRID, MASK, MAX_DUR, N_OUT, PAD, REST, is_note, notes_from_events,
                        to_grid_tokens)
from event_diffusion import STEPS, sample_events


# --------------------------------------------------------------------- metrics
def match_notes(target, pred, tol_ticks=1):
    used = set()
    tp = 0
    dur_err = []
    for start, dur, pitch in target:
        best = None
        for j, (ps, pd, pp) in enumerate(pred):
            if j in used or abs(ps - start) > tol_ticks:
                continue
            score = abs(pp - pitch)
            if best is None or score < best[0]:
                best = (score, j)
        if best is not None and best[0] == 0:
            used.add(best[1])
            tp += 1
            dur_err.append(abs(pred[best[1]][1] - dur))
    precision = tp / max(1, len(pred))
    recall = tp / max(1, len(target))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return dict(note_tp=tp, note_pred=len(pred), note_target=len(target),
                note_precision=precision, note_recall=recall, note_f1=f1,
                note_duration_mae=float(np.mean(dur_err)) if dur_err else None)


def event_scores(target_p, target_d, pred_p, pred_d, hidden):
    target_p, target_d = np.asarray(target_p), np.asarray(target_d)
    pred_p, pred_d = np.asarray(pred_p), np.asarray(pred_d)
    hidden = np.asarray(hidden, dtype=bool) & (target_p != PAD)
    n = int(hidden.sum())
    out = dict(hidden=n)
    if not n:
        return out
    notes = hidden & np.array([is_note(p) for p in target_p])
    rests = hidden & (target_p == REST)
    out["token_acc"] = float((pred_p[hidden] == target_p[hidden]).mean())
    if notes.any():
        ok = pred_p[notes] == target_p[notes]
        out["pitch_exact_acc"] = float(ok.mean())
        out["pitch_within2_acc"] = float(
            np.mean([is_note(p) and abs(int(p) - int(t)) <= 2
                     for p, t in zip(pred_p[notes], target_p[notes])]))
        out["duration_acc"] = float((pred_d[notes] == target_d[notes]).mean())
        out["duration_within1_acc"] = float((np.abs(
            pred_d[notes].astype(int) - target_d[notes].astype(int)) <= 1).mean())
        out["joint_acc"] = float((ok & (pred_d[notes] == target_d[notes])).mean())
        out["n_note_events"] = int(notes.sum())
    if rests.any():
        out["rest_exact_acc"] = float((pred_p[rests] == REST).mean())
        out["n_rest_events"] = int(rests.sum())
    tgt_notes, _ = notes_from_events(target_p, target_d)
    prd_notes, _ = notes_from_events(pred_p, pred_d)
    out.update(match_notes(tgt_notes, prd_notes))
    return out


def aggregate(rows):
    """Mean over windows (repeats averaged per window) plus standard error."""
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float))})
    by_window = {}
    for r in rows:
        by_window.setdefault(r.get("index"), []).append(r)
    out = {}
    for k in keys:
        per_window = [float(np.mean([r[k] for r in group if isinstance(r.get(k), (int, float))]))
                      for group in by_window.values()
                      if any(isinstance(r.get(k), (int, float)) for r in group)]
        if per_window:
            out[k] = float(np.mean(per_window))
            if len(per_window) > 1:
                out[f"{k}_sem"] = float(np.std(per_window, ddof=1) / np.sqrt(len(per_window)))
    return out


# ------------------------------------------------------------------- baselines
def copy_last_pitch(pitch, dur, hidden):
    """Copy the pitch token + duration of the last visible event (right if none)."""
    pitch = np.asarray(pitch)
    dur = np.asarray(dur)
    pred_p = pitch.copy()
    pred_d = dur.copy()
    width = pitch.shape[0]
    last = None
    for i in range(width):
        if pitch[i] == PAD:
            pred_p[i], pred_d[i] = PAD, 0
            continue
        if not hidden[i]:
            last = (int(pitch[i]), int(dur[i]))
        else:
            if last is None:
                nxt = next((j for j in range(i + 1, width) if not hidden[j] and pitch[j] != PAD), None)
                src = (int(pitch[nxt]), int(dur[nxt])) if nxt is not None else (REST, 1)
            else:
                src = last
            pred_p[i], pred_d[i] = src
    return pred_p, pred_d


class UnigramBaseline:
    """Independent draws from the corpus pitch / duration marginals."""

    def __init__(self, train_pitch, train_dur):
        flat_p = np.asarray(train_pitch).ravel()
        flat_p = flat_p[flat_p != PAD]
        self.pitch_prob = np.bincount(flat_p, minlength=N_OUT)[:N_OUT].astype(np.float64)
        self.pitch_prob /= self.pitch_prob.sum()
        flat_d = np.asarray(train_dur).ravel()
        flat_d = flat_d[(flat_d >= 1) & (flat_d <= MAX_DUR)]
        self.dur_prob = np.bincount(flat_d, minlength=MAX_DUR + 1)[1:].astype(np.float64)
        self.dur_prob /= self.dur_prob.sum()

    def __call__(self, pitch, dur, hidden, rng):
        pred_p = np.asarray(pitch).copy()
        pred_d = np.asarray(dur).copy()
        idx = np.flatnonzero(np.asarray(hidden) & (pitch != PAD))
        pred_p[idx] = rng.choice(N_OUT, size=len(idx), p=self.pitch_prob).astype(np.uint8)
        pred_d[idx] = (rng.choice(MAX_DUR, size=len(idx), p=self.dur_prob) + 1).astype(np.uint8)
        return pred_p, pred_d


class DiffusionPredictor:
    """Ancestral reverse sampling of a trained model (temperature 0 = greedy)."""

    def __init__(self, model, device="cuda", temperature=1.0):
        self.model = model
        self.device = device
        self.temperature = temperature

    def batch(self, clean_p, clean_d, hidden, level, rep, seed):
        return sample_events(
            self.model, clean_p, clean_d, hidden,
            start_time=max(1, int(round(level * STEPS))),
            temperature=self.temperature,
            generator=torch.Generator(device=self.device).manual_seed(seed + rep),
            device=self.device)


def masked_level(pitch, level, rng):
    hidden = rng.random(pitch.shape) < level
    return hidden & (pitch != PAD)


def run_reconstruction(clean_p, clean_d, splits, levels, predictors, repeats=3,
                       seed=2026, device="cuda"):
    """Returns {split: {method: {level: aggregate}}} and per-window detail."""
    rng = np.random.default_rng(seed)
    split_of = list(splits)
    results = {}
    detail = []
    for level in levels:
        masks = [masked_level(clean_p, level, rng) for _ in range(repeats)]
        for method, fn in predictors.items():
            for rep, hidden in enumerate(masks):
                pred_p = np.empty_like(clean_p)
                pred_d = np.empty_like(clean_d)
                if isinstance(fn, DiffusionPredictor):
                    pred_p, pred_d = fn.batch(clean_p, clean_d, hidden, level, rep, seed)
                else:
                    for i in range(len(clean_p)):
                        pred_p[i], pred_d[i] = fn(clean_p[i], clean_d[i], hidden[i],
                                                  np.random.default_rng(seed + 1000 * rep + i))
                for i in range(len(clean_p)):
                    row = dict(method=method, level=level, repeat=rep, split=split_of[i],
                               index=i)
                    row.update(event_scores(clean_p[i], clean_d[i], pred_p[i], pred_d[i],
                                            hidden[i]))
                    detail.append(row)
                    results.setdefault(split_of[i], {}).setdefault(method, {}) \
                        .setdefault(level, []).append(row)
    summary = {sp: {m: {str(lv): aggregate(rows) for lv, rows in by_level.items()}
                    for m, by_level in methods.items()}
               for sp, methods in results.items()}
    return summary, detail


# ------------------------------------------------------------------ generation
def _ngram_rep(tokens, n=4):
    tokens = list(tokens)
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def generation_stats(pitch, dur, train_pitch, n_gram=6):
    from event_data import decode_events
    raw, audit = decode_events(pitch, dur)          # ticks
    notes = raw
    total_ticks = int(np.sum(dur))
    pitches = np.array([n[2] for n in notes], dtype=int)
    durs = np.array([n[1] for n in notes], dtype=int)   # 16th-note ticks
    intervals = np.diff(pitches) if len(pitches) > 1 else np.array([])
    grams = [tuple(int(p) for p in pitch[i:i + n_gram]) for i in range(len(pitch) - n_gram + 1)]
    best = 0.0
    for other in train_pitch:
        other = tuple(int(x) for x in other if x != PAD)
        best = max(best, _jaccard(grams, [tuple(other[i:i + n_gram])
                                          for i in range(len(other) - n_gram + 1)]))
    return dict(
        n_notes=len(notes), nonempty=int(len(notes) > 0),
        valid=int(len(notes) > 0 and total_ticks >= 8),
        density=len(notes) / max(1, total_ticks),     # notes per 16th-note step
        total_ticks=total_ticks,
        beats=total_ticks / GRID,
        rest_token_fraction=float(np.mean(np.asarray(pitch) == REST)),
        mean_duration_ticks=float(durs.mean()) if len(durs) else 0.0,
        median_duration_ticks=float(np.median(durs)) if len(durs) else 0.0,
        pitch_min=int(pitches.min()) if len(pitches) else None,
        pitch_max=int(pitches.max()) if len(pitches) else None,
        pitch_span=int(pitches.max() - pitches.min()) if len(pitches) else 0,
        pitch_mean=float(pitches.mean()) if len(pitches) else None,
        mean_abs_interval=float(np.abs(intervals).mean()) if len(intervals) else None,
        stepwise_ratio=float((np.abs(intervals) <= 2).mean()) if len(intervals) else None,
        repeat_ratio=float((intervals == 0).mean()) if len(intervals) else None,
        ngram_repetition_4=_ngram_rep(pitch, 4),
        nearest_train_jaccard_6=best,
    )


def generate_unconditional(model, n=32, seed=2026, device="cuda"):
    from event_data import WINDOW
    pitch0 = np.full((n, WINDOW), MASK, dtype=np.uint8)
    dur0 = np.zeros((n, WINDOW), dtype=np.uint8)
    hidden = np.ones((n, WINDOW), dtype=bool)
    pred_p, pred_d = sample_events(model, pitch0, dur0, hidden, start_time=STEPS,
                                   generator=torch.Generator(device=device).manual_seed(seed),
                                   device=device)
    return pred_p, pred_d


def aggregate_generation(rows):
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and v is not None]
    agg = {k: float(np.mean([r[k] for r in rows if isinstance(r.get(k), (int, float))]))
           for k in keys}
    agg["valid_rate"] = float(np.mean([r["valid"] for r in rows]))
    agg["nonempty_rate"] = float(np.mean([r["nonempty"] for r in rows]))
    agg["n"] = len(rows)
    return agg


def corpus_reference(pitch, dur):
    """Per-window reference statistics of a real split (PAD excluded)."""
    rows = []
    for i in range(len(pitch)):
        keep = pitch[i] != PAD
        rows.append(generation_stats(pitch[i][keep], dur[i][keep],
                                     [np.array([], dtype=np.uint8)], n_gram=6))
    out = {}
    for key in ("density", "total_ticks", "beats", "rest_token_fraction",
                "mean_duration_ticks", "median_duration_ticks", "pitch_span",
                "mean_abs_interval", "stepwise_ratio", "repeat_ratio", "n_notes"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        out[key] = float(np.mean(vals)) if vals else None
    return out


def export_examples(out_dir, samples, n=8, split_tag="gen"):
    """Write MIDI + WAV + piano-roll PNG via research/src/render.py."""
    import sys
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[2]
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    import render
    from representation import Note

    out = Path(out_dir) / "examples" / split_tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (p, d) in enumerate(samples[:n]):
        notes_q, _ = notes_from_events(p, d)
        notes = [Note(s, du, pp) for s, du, pp in notes_q]
        total_beats = max((x.start + x.duration for x in notes), default=1.0)
        name = f"{split_tag}_{k:02d}"
        render.write_midi(out / f"{name}.mid", notes)
        render.write_wav(out / f"{name}.wav", notes, total_beats=total_beats)
        tokens = to_grid_tokens(p, d)
        render.write_pianoroll(out / f"{name}.png", tokens,
                               title=f"event diffusion sample {k} "
                                     f"({len(notes)} notes, {total_beats:.1f} beats)")
        rows.append(dict(name=name, notes=len(notes), total_beats=total_beats,
                         midi=str(out / f"{name}.mid"), wav=str(out / f"{name}.wav"),
                         png=str(out / f"{name}.png")))
    (out / "index.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    return rows
