"""Batched reconstruction evaluation and generation statistics."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from metrics import (melody_stats, nearest_neighbor, ngram_repetition, note_scores,
                     token_scores)
from representation import MASK, PAD, PITCH_BASE, REST, VOCAB
from diffusion import STEPS, corrupt


@torch.inference_mode()
def reconstruct_batch(model, observed, hidden, start_time, generator=None,
                      temperature=1.0, device="cuda", batch_size=None, mode="sample",
                      pitch_only=None):
    """Ancestral reverse sampling for a batch of equal-length windows."""
    if batch_size is None:
        batch_size = max(1, min(256, 16384 // max(1, observed.shape[1])))
    out = []
    pitch_token = torch.arange(VOCAB, device=device) >= PITCH_BASE
    for begin in range(0, len(observed), batch_size):
        obs = torch.as_tensor(observed[begin:begin + batch_size], dtype=torch.long, device=device)
        hid = torch.as_tensor(hidden[begin:begin + batch_size], dtype=torch.bool, device=device)
        po = None
        if pitch_only is not None:
            po = torch.as_tensor(pitch_only[begin:begin + batch_size], dtype=torch.bool,
                                 device=device)
        tokens = obs.masked_fill(hid, MASK)
        missing = hid.clone()
        for step in range(start_time, 0, -1):
            if not missing.any():
                break
            logits = model(tokens, torch.full((len(tokens),), step, dtype=torch.long,
                                              device=device))
            if po is not None:
                logits = logits.masked_fill(po[..., None] & ~pitch_token, -1e9)
            if mode == "oneshot":
                picks = logits.argmax(-1)
                tokens[missing] = picks[missing]
                missing[:] = False
                break
            probs = torch.softmax(logits / temperature, dim=-1)
            if mode in ("greedy", "confidence"):
                picks = logits.argmax(-1)
            else:
                picks = torch.multinomial(probs.reshape(-1, VOCAB), 1).reshape(logits.shape[:2])
            if mode in ("confidence", "confidence_sample"):
                # MaskGIT-style: reveal the most confident masked sites first.
                conf = probs.max(-1).values.masked_fill(~missing, -1e9)
                k = torch.ceil(missing.sum(1).float() / step).long().clamp(min=1)
                kmax = int(k.max())
                _, order = torch.topk(conf, kmax, dim=1)
                reveal = torch.zeros_like(missing)
                for row in range(len(reveal)):
                    reveal[row, order[row, :int(k[row])]] = True
            else:
                draw = torch.rand(missing.shape, generator=generator, device="cpu").to(device)
                reveal = missing & (draw < 1.0 / step)
            if reveal.any():
                tokens[reveal] = picks[reveal]
                missing[reveal] = False
        out.append(tokens.cpu().numpy())
    return np.concatenate(out)


def masked_level(clean, level, rng):
    thresholds = rng.random(clean.shape)
    return thresholds < level


def _ratio(a, b):
    return float(a) / b if b else None


def aggregate(rows):
    """Micro (pooled counts) + macro (per-window) metrics."""
    sums = defaultdict(int)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, np.integer)) and k not in ("index", "repeat", "level"):
                sums[k] += int(v)
    out = dict(sums)
    h = sums.get("hidden", 0)
    out["token_acc"] = _ratio(sums.get("token_correct", 0), h)
    out["pitch_onset_acc"] = _ratio(sums.get("pitch_correct", 0), sums.get("pitch_total", 0))
    out["rest_acc"] = _ratio(sums.get("rest_correct", 0), sums.get("rest_total", 0))
    out["hold_acc"] = _ratio(sums.get("hold_correct", 0), sums.get("hold_total", 0))
    out["pitch_pc_acc"] = _ratio(sums.get("pitch_pc_correct", 0), sums.get("pitch_total", 0))
    out["pitch_within2"] = _ratio(sums.get("pitch_within2_correct", 0), sums.get("pitch_total", 0))
    out["pitch_octave_acc"] = _ratio(sums.get("pitch_octave_correct", 0), sums.get("pitch_total", 0))
    out["note_precision"] = _ratio(sums.get("note_tp", 0), sums.get("note_pred", 0))
    out["note_recall"] = _ratio(sums.get("note_tp", 0), sums.get("note_target", 0))
    p, r = out["note_precision"], out["note_recall"]
    out["note_f1"] = (2 * p * r / (p + r)) if p and r else None
    out["invalid_hold_rate"] = _ratio(sums.get("invalid_holds", 0), h)
    out["hidden_fraction"] = _ratio(h, sums.get("tokens", 0))
    macro_keys = ["token_acc", "pitch_onset_acc", "rest_acc", "hold_acc", "pitch_pc_acc",
                  "pitch_within2", "pitch_octave_acc", "note_f1", "contour_acc",
                  "note_duration_mae"]
    for key in macro_keys:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and r[key] is not None]
        out[f"macro_{key}"] = float(np.mean(vals)) if vals else None
    return out


def run_reconstruction(models, windows, levels, seed=2026, repeats=3, device="cuda",
                       splits=None, sampler="sample"):
    """Returns {split: {method: {level: aggregated metrics}}} and per-window rows."""
    rng = np.random.default_rng(seed)
    split_of = splits or ["all"] * len(windows)
    clean = np.stack([np.asarray(w) for w in windows]).astype(np.int64)
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    detail = []
    for level in levels:
        hidden_rep = [masked_level(clean, level, rng) for _ in range(repeats)]
        for method, model in models.items():
            for rep, hidden in enumerate(hidden_rep):
                observed = clean.copy()
                observed[hidden] = 0
                if hasattr(model, "restore"):
                    pred = np.stack([model.restore(observed[i].copy(), hidden[i], rng)
                                     for i in range(len(clean))])
                else:
                    pred = reconstruct_batch(model, observed, hidden, round(level * STEPS),
                                             generator=torch.Generator().manual_seed(seed + rep),
                                             device=device, mode=sampler)
                for i in range(len(clean)):
                    tok = token_scores(clean[i], pred[i], hidden[i])
                    note = note_scores(clean[i], pred[i], hidden[i])
                    row = dict(method=method, level=level, repeat=rep, split=split_of[i],
                               index=i, **tok, **note)
                    detail.append(row)
                    results[split_of[i]][method][level].append(row)
    summary = {sp: {m: {lv: aggregate(rows) for lv, rows in by_level.items()}
                    for m, by_level in methods_.items()}
               for sp, methods_ in results.items()}
    return summary, detail


def generation_metrics(tokens_list, train_windows, rng_seed=0):
    rows = []
    train_grams = [ [tuple(np.asarray(w)[i:i + 6]) for i in range(0, len(w) - 5)]
                    for w in train_windows ]
    for i, tokens in enumerate(tokens_list):
        stats = melody_stats(tokens)
        stats["ngram_repetition"] = ngram_repetition(tokens, 4)
        stats["nearest_train_jaccard"] = nearest_neighbor(tokens, train_grams, 6)
        stats["exact_train_match"] = int(any(np.array_equal(tokens, w) for w in train_windows))
        rows.append(stats)
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    agg = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        agg[k] = float(np.mean(vals)) if vals else None
    agg["nonempty_rate"] = float(np.mean([r["nonempty"] for r in rows]))
    agg["valid_rate"] = float(np.mean([r["invalid_holds"] == 0 for r in rows]))
    agg["n"] = len(rows)
    return agg, rows


def degenerate_baselines(width, train_windows, n=32, seed=7):
    rng = np.random.default_rng(seed)
    unigram = np.ones(VOCAB)
    for w in train_windows:
        unigram += np.bincount(w, minlength=VOCAB)
    unigram /= unigram.sum()
    out = {}
    out["random_unigram"] = [rng.choice(VOCAB, width, p=unigram).astype(np.uint8) for _ in range(n)]
    out["constant_midi60"] = [np.full(width, 4 + 60 - 24, dtype=np.uint8) for _ in range(n)]
    out["all_rest"] = [np.full(width, REST, dtype=np.uint8) for _ in range(n)]
    motif = train_windows[0][:32]
    out["repeat_motif"] = [np.tile(motif, 2)[:width].astype(np.uint8) for _ in range(n)]
    return out
