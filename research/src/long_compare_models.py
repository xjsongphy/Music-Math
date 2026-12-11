"""Aggregate long-window evaluation CSVs across models / window lengths."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="runs/*_eval/summary.csv")
    ap.add_argument("--out", type=Path, default=Path("runs/long_model_compare.md"))
    a = ap.parse_args()
    rows = []
    for path in glob.glob(a.pattern):
        d = pd.read_csv(path)
        name = Path(path).parent.name
        for (split, level), g in d.groupby(["split", "level"]):
            if split not in ("test", "val"):
                continue
            rows.append(dict(model=name, split=split, level=level,
                             token=g["token_acc"].mean(), pitch=g["pitch_onset_acc"].mean(),
                             f1=g["note_f1"].mean(),
                             struct=g["struct_corr"].mean() if "struct_corr" in g else None))
    df = pd.DataFrame(rows)
    lines = ["| model | split | level | token | pitch | note F1 | struct corr |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df.sort_values(["model", "split", "level"]).iterrows():
        def f(x):
            return "" if pd.isna(x) else f"{x:.3f}"
        lines.append(f"| {r['model']} | {r['split']} | {r['level']:.2f} | {f(r['token'])} | "
                     f"{f(r['pitch'])} | {f(r['f1'])} | {f(r['struct'])} |")
    a.out.write_text("\n".join(lines) + "\n", encoding="utf8")
    df.to_json(a.out.with_suffix(".json"), orient="records", indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
