"""Build song-level subset datasets for the data-efficiency scaling sweep.

Reads ``data/bimmuda_long_1024`` (``windows.npz`` + ``windows.jsonl``) and writes
subset copies under ``data/scaling/bimmuda_long_1024_fracXXXX`` (XXXX = permille
of training data, e.g. 0125 for 12.5%).  Only the *train* split is subsampled:
whole songs are chosen with a fixed seeded shuffle (all windows of each chosen
song are kept) so that ``val`` / ``test`` / ``onerepublic`` stay identical to
the reference dataset across all fractions, and subsets are nested (same
shuffle order, prefixes of it).

Usage (from research/):
    python src/scaling_data.py --fractions 0.125 0.25 0.5 1.0
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def frac_tag(frac: float) -> str:
    return f"{int(round(frac * 1000)):04d}"


def build(src: Path, out_root: Path, frac: float, seed: int = 2026):
    meta = [json.loads(line) for line in (src / "windows.jsonl").open(encoding="utf8") if line.strip()]
    tokens = np.load(src / "windows.npz")["tokens"]
    if len(meta) != len(tokens):
        raise ValueError(f"{src}: windows.jsonl ({len(meta)}) != windows.npz ({len(tokens)})")

    train_songs = sorted({m["song"] for m in meta if m["split"] == "train"})
    if not train_songs:
        raise ValueError(f"{src}: no train songs")
    order = list(train_songs)
    np.random.default_rng(seed).shuffle(order)
    n = len(order) if frac >= 1.0 else max(1, int(round(len(order) * frac)))
    keep = set(order[:n])

    idx = [i for i, m in enumerate(meta) if m["split"] != "train" or m["song"] in keep]
    out = out_root / f"{src.name}_frac{frac_tag(frac)}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "windows.npz", tokens=tokens[idx],
                        grid=4, steps=int(tokens.shape[1]))
    with (out / "windows.jsonl").open("w", encoding="utf8") as f:
        for i in idx:
            f.write(json.dumps(meta[i], ensure_ascii=False) + "\n")

    counts = Counter(meta[i]["split"] for i in idx)
    songs = Counter()
    seen = set()
    for i in idx:
        key = (meta[i]["split"], meta[i]["song"])
        if key not in seen:
            seen.add(key)
            songs[meta[i]["split"]] += 1
    stats = dict(length=int(tokens.shape[1]), stride=int(tokens.shape[1]) // 2,
                 fraction=float(frac), seed=int(seed), source=str(src),
                 selected_train_songs=n, total_train_songs=len(train_songs),
                 windows={k: int(v) for k, v in counts.items()},
                 songs={k: int(v) for k, v in songs.items()},
                 total_windows=len(idx))
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(f"[scaling-data] frac={frac:g} -> {out}  windows={dict(counts)} songs={dict(songs)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/bimmuda_long_1024"))
    ap.add_argument("--out-root", type=Path, default=Path("data/scaling"))
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.125, 0.25, 0.5, 1.0])
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    if not (a.src / "windows.npz").is_file() or not (a.src / "windows.jsonl").is_file():
        raise SystemExit(f"缺少 {a.src}/windows.npz 或 windows.jsonl；请先运行 scripts/fetch_data_linux.sh")
    for frac in a.fractions:
        build(a.src, a.out_root, frac, a.seed)


if __name__ == "__main__":
    main()
