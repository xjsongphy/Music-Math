"""Reconstruction evaluation for long windows, including position buckets."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from data import load_windows
from diffusion import STEPS, load_model
from evaluate import masked_level, reconstruct_batch
from metrics import note_scores, token_scores
from long_analysis import structure_compare
from representation import repair_holds


def quarter_scores(target, pred, hidden, n_quarters=4):
    width = len(target) // n_quarters
    out = []
    for q in range(n_quarters):
        sl = slice(q * width, (q + 1) * width if q < n_quarters - 1 else len(target))
        sc = token_scores(target[sl], pred[sl], hidden[sl])
        out.append(sc)
    return out


def aggregate(rows):
    sums = defaultdict(int)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, np.integer)) and k not in ("index", "repeat"):
                sums[k] += int(v)
    def ratio(a, b):
        return float(sums.get(a, 0)) / sums[b] if sums.get(b) else None
    return dict(hidden=sums.get("hidden", 0), tokens=sums.get("tokens", 0),
                hidden_fraction=ratio("hidden", "tokens"),
                token_acc=ratio("token_correct", "hidden"),
                pitch_onset_acc=ratio("pitch_correct", "pitch_total"),
                rest_acc=ratio("rest_correct", "rest_total"),
                hold_acc=ratio("hold_correct", "hold_total"),
                pitch_pc_acc=ratio("pitch_pc_correct", "pitch_total"),
                pitch_within2=ratio("pitch_within2_correct", "pitch_total"),
                note_tp=sums.get("note_tp", 0), note_pred=sums.get("note_pred", 0),
                note_target=sums.get("note_target", 0),
                note_f1=(2 * sums.get("note_tp", 0) / max(1, sums.get("note_pred", 0)
                          + sums.get("note_target", 0))) if sums.get("note_pred") else None,
                invalid_holds=sums.get("invalid_holds", 0),
                struct_corr=float(np.mean([r["struct_corr"] for r in rows
                                           if r.get("struct_corr") is not None]))
                            if any(r.get("struct_corr") is not None for r in rows) else None,
                struct_lag_mae=float(np.mean([r["struct_lag_mae"] for r in rows
                                              if r.get("struct_lag_mae") is not None]))
                               if any(r.get("struct_lag_mae") is not None for r in rows) else None,
                key_match_rate=float(np.mean([r["key_match"] for r in rows if "key_match" in r]))
                               if any("key_match" in r for r in rows) else None,
                dup_ratio_pred=float(np.mean([r["dup_ratio_pred"] for r in rows if "dup_ratio_pred" in r]))
                               if any("dup_ratio_pred" in r for r in rows) else None,
                dup_ratio_target=float(np.mean([r["dup_ratio_target"] for r in rows if "dup_ratio_target" in r]))
                                 if any("dup_ratio_target" in r for r in rows) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best_pitch.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test", "onerepublic"])
    ap.add_argument("--levels", nargs="+", type=float, default=[0.1, 0.25, 0.5, 0.75, 0.9])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--sampler", choices=["oneshot", "sample", "confidence"], default="oneshot")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    model, cfg = load_model(a.model / a.checkpoint, a.device)
    all_rows, summary = [], {}
    for split in a.splits:
        windows, meta = load_windows(a.data, split)
        if not windows:
            continue
        clean = np.stack([np.asarray(w) for w in windows]).astype(np.int64)
        rng = np.random.default_rng(a.seed)
        rows = []
        for level in a.levels:
            for rep in range(a.repeats):
                hidden = masked_level(clean, level, rng)
                observed = clean.copy()
                observed[hidden] = 0
                pred = reconstruct_batch(model, observed, hidden, round(level * STEPS),
                                         generator=torch.Generator().manual_seed(a.seed + rep),
                                         device=a.device, mode=a.sampler)
                for i in range(len(clean)):
                    row = dict(split=split, level=level, repeat=rep, index=i,
                               **token_scores(clean[i], pred[i], hidden[i]),
                               **note_scores(clean[i], pred[i], hidden[i]),
                               **structure_compare(clean[i], repair_holds(pred[i])[0]))
                    row["quarter"] = quarter_scores(clean[i], pred[i], hidden[i])
                    rows.append(row)
        all_rows.extend(rows)
        summary[split] = {}
        for level in a.levels:
            subset = [r for r in rows if r["level"] == level]
            summary[split][str(level)] = aggregate(subset)
            qs = []
            for q in range(4):
                qrows = [{**r["quarter"][q], "tokens": len(clean[0]) // 4,
                          "hidden": r["quarter"][q].get("hidden", 0)} for r in subset]
                qs.append(aggregate(qrows))
            summary[split][str(level)]["quarters"] = qs
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    with (a.out / "summary.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "level", "token_acc", "pitch_onset_acc", "pitch_pc_acc",
                    "pitch_within2", "note_f1", "hidden_fraction",
                    "q1_pitch", "q2_pitch", "q3_pitch", "q4_pitch",
                    "struct_corr", "struct_lag_mae", "key_match", "dup_pred", "dup_target"])
        for split, levels in summary.items():
            for level, m in levels.items():
                w.writerow([split, level, m["token_acc"], m["pitch_onset_acc"],
                            m["pitch_pc_acc"], m["pitch_within2"], m["note_f1"],
                            m["hidden_fraction"]] + [q["pitch_onset_acc"] for q in m["quarters"]]
                           + [m["struct_corr"], m["struct_lag_mae"], m["key_match_rate"],
                              m["dup_ratio_pred"], m["dup_ratio_target"]])
    with (a.out / "detail.jsonl").open("w", encoding="utf8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({s: {l: {k: v for k, v in m.items() if k != "quarters"}
                         for l, m in lv.items()} for s, lv in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
