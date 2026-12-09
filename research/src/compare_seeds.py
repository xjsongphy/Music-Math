"""Aggregate seed-level reconstruction results into mean/std tables."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="runs/tr_hybrid*/summary.csv")
    ap.add_argument("--paths", nargs="+")
    ap.add_argument("--method", default="diffusion")
    ap.add_argument("--out", type=Path, default=Path("runs/seed_summary.json"))
    a = ap.parse_args()
    frames = []
    paths = a.paths or glob.glob(a.pattern)
    for path in paths:
        d = pd.read_csv(path)
        d["run"] = str(Path(path).parent.name)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.method == a.method]
    metrics = ["token_acc", "pitch_onset_acc", "pitch_pc_acc", "pitch_within2",
               "note_f1", "note_precision", "note_recall", "contour_acc"]
    per_seed = df.groupby(["run", "split", "level"])[metrics].mean().reset_index()
    out = {}
    for (split, level), g in per_seed.groupby(["split", "level"]):
        out[f"{split}|{level:.2f}"] = {
            m: dict(mean=float(g[m].mean()), std=float(g[m].std(ddof=0)),
                    n=int(g[m].notna().sum()))
            for m in metrics if m in g}
    a.out.write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
