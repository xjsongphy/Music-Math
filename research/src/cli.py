"""End-to-end commands: prepare, roundtrip, train, evaluate, generate."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import fit_all                      # noqa: E402
from data import build, load_windows               # noqa: E402
from diffusion import STEPS, generate_batch, load_model, sample, train_model  # noqa: E402
from evaluate import (degenerate_baselines, generation_metrics, run_reconstruction)  # noqa: E402
from metrics import melody_stats, token_scores, note_scores  # noqa: E402
from representation import (MASK, PAD, REST, VOCAB, repair_holds, token_stats, tokens_to_notes)  # noqa: E402
from render import export_case                     # noqa: E402


def cmd_prepare(a):
    stats, records, arrays = build(a.root, a.out, window=a.window_beats, stride=a.stride_beats,
                                   include_meters=tuple(a.meters), seed=a.seed)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def cmd_roundtrip(a):
    tokens, meta = load_windows(a.data)
    rng = np.random.default_rng(a.seed)
    picks = rng.choice(len(tokens), size=min(a.n, len(tokens)), replace=False)
    out = Path(a.out)
    rows = []
    for k, idx in enumerate(picks):
        tok = tokens[idx]
        notes, invalid = tokens_to_notes(tok)
        stats = token_stats(tok)
        stats.update(notes_after_decode=len(notes), invalid_holds=invalid,
                     window_id=meta[idx]["window_id"], split=meta[idx]["split"])
        export_case(out / f"{k:02d}_{meta[idx]['split']}", "decoded", tok,
                    title=f"{meta[idx]['artist']} - {meta[idx]['title']} "
                          f"[{meta[idx]['section']}] {meta[idx]['window_id']}")
        # Re-encode decoded notes for a true round-trip check.
        from representation import notes_to_tokens
        re = notes_to_tokens(notes, len(tok) / 4)
        stats["reencode_equal"] = int(np.array_equal(re[:len(tok)], tok))
        rows.append(stats)
    (out / "roundtrip.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    numeric = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    print(json.dumps({k: float(np.mean([r[k] for r in rows])) for k in numeric}, indent=2))


def cmd_train(a):
    torch.set_float32_matmul_precision("high")
    train_tokens, _ = load_windows(a.data, "train")
    val_tokens, _ = load_windows(a.data, "val")
    if not train_tokens:
        raise ValueError("empty train split")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(data=str(a.data), seed=a.seed, epochs=a.epochs, batch=a.batch,
               lr=a.lr, width=a.width, layers=a.layers, steps=STEPS, pitch_weight=a.pitch_weight,
               transpose=a.transpose, arch=a.arch, heads=a.heads, dropout=a.dropout, reweight=a.reweight,
               max_len=a.max_len, init_from=str(a.init_from) if a.init_from else None,
               loops=a.loops, experts=a.experts, sparse_window=a.sparse_window,
               window_steps=int(train_tokens[0].shape[0]), device=a.device)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    print(json.dumps(cfg), flush=True)
    model, history = train_model(train_tokens, val_tokens, out, epochs=a.epochs,
                                 batch=a.batch, lr=a.lr, seed=a.seed, width=a.width,
                                 layers=a.layers, device=a.device, max_minutes=a.max_minutes,
                                 pitch_weight=a.pitch_weight, transpose=a.transpose,
                                 arch=a.arch, heads=a.heads, dropout=a.dropout, reweight=a.reweight,
                                 max_len=a.max_len, init_from=a.init_from,
                                 loops=a.loops, experts=a.experts, sparse_window=a.sparse_window)
    print("best checkpoint:", out / "best.pt", flush=True)


def cmd_evaluate(a):
    levels = list(a.levels)
    tokens, meta = load_windows(a.data)
    by_split = defaultdict(list)
    for i, m in enumerate(meta):
        by_split[m["split"]].append(i)
    splits = [s for s in a.splits if s in by_split]
    models = {}
    if "diffusion" in a.methods:
        model, ckpt = load_model(a.model / getattr(a, "checkpoint", "best.pt"), a.device)
        models["diffusion"] = model
    train_tokens, _ = load_windows(a.data, "train")
    if {"identity", "iid", "markov"} & set(a.methods):
        for m in fit_all(train_tokens):
            if m.name in a.methods:
                models[m.name] = m
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary_all = {}
    detail_all = []
    for sp in splits:
        idx = by_split[sp]
        if a.limit and len(idx) > a.limit:
            idx = idx[:a.limit]
        windows = [tokens[i] for i in idx]
        split_tags = [sp] * len(windows)
        summary, detail = run_reconstruction(models, windows, levels, seed=a.seed,
                                             repeats=a.repeats, device=a.device,
                                             splits=split_tags, sampler=a.sampler)
        for row in detail:
            row["window_id"] = meta[idx[row["index"]]]["window_id"]
            detail_all.append(row)
        summary_all.update(summary)
        # Listening examples at the middle noise level.
        if a.examples:
            lev = 0.5
            rng = np.random.default_rng(a.seed + 17)
            hidden = rng.random(windows[0].shape[0]) < lev
            clean = windows[0]
            observed = clean.copy()
            observed[hidden] = 0
            pred = None
            if "diffusion" in models:
                from evaluate import reconstruct_batch
                pred = reconstruct_batch(models["diffusion"], np.stack([observed]), np.stack([hidden]),
                                         round(lev * STEPS), device=a.device, mode=a.sampler)[0]
            elif "markov" in models:
                pred = models["markov"].restore(observed, hidden, rng)
            d = out / "examples" / sp
            export_case(d / "original", "original", clean, title=f"{sp} clean")
            noisy = clean.copy()
            noisy[hidden] = REST
            export_case(d / "noisy", "noisy", noisy, title=f"{sp} 50% masked")
            if pred is not None:
                export_case(d / "prediction", "prediction", pred, title=f"{sp} reconstruction")
    (out / "summary.json").write_text(json.dumps(summary_all, indent=1), encoding="utf8")
    with (out / "detail.jsonl").open("w", encoding="utf8") as f:
        for row in detail_all:
            f.write(json.dumps(row) + "\n")
    with (out / "summary.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        keys = ["split", "method", "level", "hidden", "hidden_fraction", "token_acc",
                "pitch_onset_acc", "pitch_pc_acc", "pitch_within2", "pitch_octave_acc",
                "rest_acc", "hold_acc", "note_precision", "note_recall", "note_f1",
                "macro_note_f1", "contour_acc", "note_duration_mae", "invalid_hold_rate",
                "macro_token_acc", "macro_pitch_onset_acc"]
        writer.writerow(keys)
        for sp, methods in summary_all.items():
            for method, by_level in methods.items():
                for level, m in by_level.items():
                    writer.writerow([sp, method, level] + [m.get(k) for k in keys[3:]])
    print(json.dumps({sp: {m: {str(lv): round(v.get("token_acc", 0), 3)
                                for lv, v in by_level.items()}
                          for m, by_level in methods.items()}
                      for sp, methods in summary_all.items()}, indent=1))
    print("wrote", out / "summary.csv")


def cmd_generate(a):
    model, ckpt = load_model(a.model / getattr(a, "checkpoint", "best.pt"), a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(a.seed)
    raw = [w.astype(np.uint8) for w in generate_batch(
        model, a.n, a.length, STEPS, generator=gen, temperature=a.temperature,
        mode=getattr(a, "sampler", "sample"), device=a.device, top_k=a.top_k)]
    repaired = [repair_holds(w)[0] for w in raw]
    fixed = int(sum(repair_holds(w)[1] for w in raw))
    windows = repaired
    train_tokens, _ = load_windows(a.data, "train")
    metrics, rows = generation_metrics(windows, train_tokens)
    np.savez_compressed(out / "generated.npz", tokens=np.stack(windows))
    stats = dict(config=ckpt, seed=a.seed, n=a.n, length=a.length,
                 temperature=a.temperature, top_k=a.top_k, sampler=a.sampler,
                 repaired_invalid_holds=fixed, metrics=metrics)
    (out / "generation.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    (out / "per_sample.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    # Degenerate references make it possible to see whether metrics discriminate music.
    degenerates = degenerate_baselines(a.length, train_tokens, n=a.n, seed=a.seed)
    ref_rows = {}
    for name, samples in degenerates.items():
        agg, _ = generation_metrics(samples, train_tokens)
        ref_rows[name] = agg
    (out / "degenerate_reference.json").write_text(json.dumps(ref_rows, indent=2), encoding="utf8")
    index = []
    for i, tok in enumerate(windows[:a.export]):
        d = out / "audio" / f"{i:02d}"
        info = export_case(d, "generated", tok, title=f"generated seed {a.seed * 1000 + i}")
        info.update(seed=a.seed * 1000 + i, n_notes=len(tokens_to_notes(tok)[0]),
                    file=f"audio/{i:02d}/generated")
        index.append(info)
    with (out / "index.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)
    print(json.dumps(metrics, indent=2))
    print("wrote", out)



def cmd_pack(a):
    """Export a fixed listening pack: reference / noisy / reconstruction per level."""
    from evaluate import reconstruct_batch
    from representation import MASK
    model, cfg = load_model(a.model / getattr(a, "checkpoint", "best.pt"), a.device)
    tokens, meta = load_windows(a.data)
    by_split = defaultdict(list)
    for i, m in enumerate(meta):
        by_split[m["split"]].append(i)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for sp in a.splits:
        idx = by_split.get(sp, [])
        if not idx:
            continue
        pick = [idx[int(round(k * (len(idx) - 1) / max(1, a.n - 1)))] for k in range(a.n)]
        clean = np.stack([np.asarray(tokens[i]) for i in pick]).astype(np.int64)
        for level in a.levels:
            rng = np.random.default_rng(a.seed + int(level * 1000))
            hidden = rng.random(clean.shape) < level
            observed = clean.copy(); observed[hidden] = 0
            pred = reconstruct_batch(model, observed, hidden, round(level * STEPS),
                                     generator=torch.Generator().manual_seed(a.seed + int(level * 1000)),
                                     device=a.device, mode=getattr(a, "sampler", "sample"))
            for k, i in enumerate(pick):
                d = out / sp / f"level{int(level*100):02d}" / f"{k:02d}"
                m = meta[i]
                title = f"{m['artist']} - {m['title']} [{m['section']}] {m['window_id']}"
                export_case(d / "reference", "reference", clean[k], title="reference " + title)
                noisy = clean[k].copy(); noisy[hidden[k]] = REST
                export_case(d / "noisy", "noisy", noisy, title=f"noisy {int(level*100)}% " + title)
                export_case(d / "prediction", "prediction", pred[k], title=f"recon {int(level*100)}% " + title)
                ts = token_scores(clean[k], pred[k], hidden[k])
                no = note_scores(clean[k], pred[k], hidden[k])
                index.append(dict(split=sp, level=level, k=k, window_id=m["window_id"],
                                  song=m["song"], artist=m["artist"], title=m["title"],
                                  section=m["section"], folder=str(d.relative_to(out)).replace("\\", "/"),
                                  hidden=ts["hidden"], pitch_acc=ts.get("pitch_onset_acc"),
                                  token_acc=ts.get("token_acc"), note_f1=no["note_f1"],
                                  contour_acc=no.get("contour_acc")))
    with (out / "index.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader(); w.writerows(index)
    (out / "settings.json").write_text(json.dumps(dict(model=str(a.model), seed=a.seed,
        splits=a.splits, levels=a.levels, n=a.n, steps=STEPS)), encoding="utf8")
    print("wrote", out, "cases", len(index))


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="cmd", required=True)
    p = subs.add_parser("prepare")
    p.add_argument("--root", type=Path, default=Path("data/bimmuda"))
    p.add_argument("--out", type=Path, default=Path("data/bimmuda_4_4"))
    p.add_argument("--window-beats", type=int, default=16)
    p.add_argument("--stride-beats", type=int, default=8)
    p.add_argument("--meters", nargs="+", default=["4/4"])
    p.add_argument("--seed", type=int, default=2026)
    p.set_defaults(func=cmd_prepare)

    p = subs.add_parser("roundtrip")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    p.set_defaults(func=cmd_roundtrip)

    p = subs.add_parser("pack")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["test", "onerepublic"])
    p.add_argument("--levels", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--sampler", choices=["sample", "greedy", "oneshot", "confidence"], default="oneshot")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_pack)

    p = subs.add_parser("train")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--pitch-weight", type=float, default=1.0)
    p.add_argument("--transpose", action="store_true")
    p.add_argument("--arch", choices=["transformer", "conv", "hybrid", "loop", "sparse", "moe"], default="transformer")
    p.add_argument("--reweight", choices=["m02", "none", "mix"], default="m02")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--init-from", type=Path)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--experts", type=int, default=2)
    p.add_argument("--sparse-window", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_train)

    p = subs.add_parser("evaluate")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--levels", nargs="+", type=float, default=[0.1, 0.25, 0.5, 0.75, 0.9])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--methods", nargs="+", default=["diffusion", "identity", "iid", "markov"])
    p.add_argument("--splits", nargs="+", default=["test", "val", "onerepublic"])
    p.add_argument("--examples", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sampler", choices=["sample", "greedy", "oneshot", "confidence", "confidence_sample"], default="sample")
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_evaluate)

    p = subs.add_parser("generate")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--sampler", choices=["sample", "greedy", "confidence", "confidence_sample"], default="sample")
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--export", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_generate)

    a = parser.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
