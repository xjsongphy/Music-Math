"""Token-, note- and corpus-level metrics used by the frozen evaluation protocol."""
from __future__ import annotations

from collections import Counter

import numpy as np

from representation import (GRID, HOLD, MASK, PAD, PITCH_BASE, REST, is_pitch,
                            pitch_for_token, tokens_to_notes)


def token_scores(target, pred, hidden):
    """Counts and per-window ratios on masked, non-PAD positions.

    Counts are summed by the evaluator to obtain micro (pooled) accuracy; ratios
    are kept for macro averages and per-window inspection.
    """
    target, pred, hidden = map(np.asarray, (target, pred, hidden))
    hidden = hidden & (target != PAD)
    n = int(hidden.sum())
    out = dict(tokens=int(len(target)), hidden=n)
    if not n:
        return out
    t, p = target[hidden], pred[hidden]
    out["token_correct"] = int((t == p).sum())
    pm = t >= PITCH_BASE
    rm = t == REST
    hm = t == HOLD
    out.update(pitch_total=int(pm.sum()), rest_total=int(rm.sum()), hold_total=int(hm.sum()),
               pitch_correct=int(((t == p) & pm).sum()),
               rest_correct=int(((t == p) & rm).sum()),
               hold_correct=int(((t == p) & hm).sum()))
    if pm.sum():
        tp = np.where(p >= PITCH_BASE, p - PITCH_BASE + 24, -99)
        tt = t - PITCH_BASE + 24
        ok = p >= PITCH_BASE
        out["pitch_pc_correct"] = int(((tp % 12 == tt % 12) & ok).sum())
        out["pitch_within2_correct"] = int(((np.abs(tp - tt) <= 2) & ok).sum())
        out["pitch_octave_correct"] = int(((tp // 12 == tt // 12) & ok).sum())
    for name, mask, correct in (("token", np.ones_like(t, dtype=bool), "token_correct"),
                                ("pitch_onset", pm, "pitch_correct"),
                                ("rest", rm, "rest_correct"), ("hold", hm, "hold_correct")):
        out[f"{name}_acc"] = float(out[correct] / mask.sum()) if mask.sum() else None
    if pm.sum():
        out["pitch_pc_acc"] = float(out["pitch_pc_correct"] / pm.sum())
        out["pitch_within2"] = float(out["pitch_within2_correct"] / pm.sum())
        out["pitch_octave_acc"] = float(out["pitch_octave_correct"] / pm.sum())
    return out


def _note_direction(n):
    return 0 if n is None else int(np.sign(n.pitch))


def note_scores(target_tokens, pred_tokens, hidden):
    """Masked-only note comparison after decoding. Onset tolerance is one grid step.

    Only target notes whose onset token is hidden, and predicted notes starting at
    a hidden slot, are scored. This prevents visible copied notes from inflating
    the identity baseline.
    """
    hidden = np.asarray(hidden, dtype=bool)
    target_all, _ = tokens_to_notes(target_tokens)
    pred_all, invalid = tokens_to_notes(pred_tokens)
    hidden_slots = set(np.flatnonzero(hidden).tolist())
    target = [n for n in target_all if round(n.start * GRID) in hidden_slots]
    pred = [n for n in pred_all if round(n.start * GRID) in hidden_slots]
    used = set()
    tp = 0
    pitch_ok = 0
    dur_err = []
    onset_err = []
    for t in target:
        best = None
        for j, p in enumerate(pred):
            if j in used:
                continue
            if abs(p.start - t.start) <= 1.0 / GRID + 1e-9:
                score = abs(p.pitch - t.pitch)
                if best is None or score < best[0]:
                    best = (score, j)
        if best is not None and best[0] == 0:
            used.add(best[1])
            tp += 1
            pitch_ok += 1
            p = pred[best[1]]
            dur_err.append(abs(p.duration - t.duration))
            onset_err.append(abs(p.start - t.start))
    precision = tp / max(1, len(pred))
    recall = tp / max(1, len(target))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    # contour over target notes: compare predicted direction at the same onset slot
    tgt_dir = [int(np.sign(target[i + 1].pitch - target[i].pitch)) for i in range(len(target) - 1)]
    pred_by_start = {round(p.start * GRID): p for p in pred}
    ok = total = 0
    for i in range(len(target) - 1):
        a = round(target[i].start * GRID)
        b = round(target[i + 1].start * GRID)
        if a in pred_by_start and b in pred_by_start:
            total += 1
            ok += int(np.sign(pred_by_start[b].pitch - pred_by_start[a].pitch) == tgt_dir[i])
    return dict(
        note_tp=tp, note_pred=len(pred), note_target=len(target), invalid_holds=invalid,
        note_precision=precision if pred else None, note_recall=recall if target else None,
        note_f1=f1 if pred and target else None,
        note_hit_pitch_ratio=pitch_ok / max(1, tp),
        note_duration_mae=float(np.mean(dur_err)) if dur_err else None,
        note_onset_mae=float(np.mean(onset_err)) if onset_err else None,
        contour_acc=ok / total if total else None,
    )


def melody_stats(tokens):
    notes, invalid = tokens_to_notes(tokens)
    pitches = np.array([n.pitch for n in notes])
    durs = np.array([n.duration for n in notes])
    intervals = np.diff(pitches) if len(pitches) > 1 else np.array([])
    steps = int(max(1, len(tokens) // GRID))
    return dict(
        n_notes=len(notes), invalid_holds=invalid,
        nonempty=int(len(notes) > 0),
        density=len(notes) / steps if steps else 0.0,
        rest_fraction=float((np.asarray(tokens) == REST).mean()) if len(tokens) else 1.0,
        pitch_min=int(pitches.min()) if len(pitches) else None,
        pitch_max=int(pitches.max()) if len(pitches) else None,
        pitch_span=int(pitches.max() - pitches.min()) if len(pitches) else None,
        mean_duration=float(durs.mean()) if len(durs) else None,
        stepwise_ratio=float((np.abs(intervals) <= 2).mean()) if len(intervals) else None,
        repeat_ratio=float((intervals == 0).mean()) if len(intervals) else None,
        mean_abs_interval=float(np.abs(intervals).mean()) if len(intervals) else None,
    )


def ngram_repetition(tokens, n=4):
    tokens = np.asarray(tokens)
    grams = [tuple(tokens[i:i + n]) for i in range(0, len(tokens) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def nearest_neighbor(tokens, train_grams, n=6):
    """Max Jaccard overlap of n-grams against any training window (memory check)."""
    grams = [tuple(tokens[i:i + n]) for i in range(0, len(tokens) - n + 1)]
    best = 0.0
    for other in train_grams:
        best = max(best, jaccard(grams, other))
    return best


def random_tokens(width, vocab, rng):
    return rng.integers(0, vocab, width, dtype=np.uint8)


def interval_grams(tokens, n=6, grid=GRID):
    notes, _ = tokens_to_notes(tokens)
    seq = []
    for a, b in zip(notes, notes[1:]):
        seq.append((int(b.pitch - a.pitch), int(round(b.duration * grid))))
    return [tuple(seq[i:i + n]) for i in range(max(0, len(seq) - n + 1))]


def nearest_interval_match(tokens, train_sets, n=6):
    """Max Jaccard of transposition/rhythm n-grams against training windows."""
    grams = interval_grams(tokens, n)
    if not grams:
        return 0.0
    best = 0.0
    for other in train_sets:
        other = set(other)
        best = max(best, len(set(grams) & other) / max(1, len(set(grams) | other)))
    return best
