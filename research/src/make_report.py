"""Build a concise markdown results note from frozen CSVs/JSONs (no course report)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def recon_table(df, split):
    d = df[df.split == split]
    if d.empty:
        return ""
    lines = ["| method | level | token | pitch | pitch pc | ±2 st | note P | note R | note F1 | macro F1 | contour |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in d.sort_values(["method", "level"]).iterrows():
        def f(k):
            v = r.get(k)
            return "" if pd.isna(v) else f"{v:.3f}"
        lines.append(f"| {r['method']} | {r['level']:.2f} | {f('token_acc')} | {f('pitch_onset_acc')} | "
                     f"{f('pitch_pc_acc')} | {f('pitch_within2')} | {f('note_precision')} | "
                     f"{f('note_recall')} | {f('note_f1')} | {f('macro_note_f1')} | {f('contour_acc')} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=Path("runs/hybrid_eval_fixed/summary.csv"))
    ap.add_argument("--gen", type=Path, default=Path("runs/gen_report.json"))
    ap.add_argument("--out", type=Path, default=Path("../artifacts/RESULTS.md"))
    a = ap.parse_args()
    df = pd.read_csv(a.eval)
    parts = ["# Results snapshot\n",
             f"Reconstruction source: `{a.eval}` (one-shot x0 argmax; 3 repeats, fixed masks).\n"]
    for split in ["test", "val", "onerepublic"]:
        parts.append(f"## {split}\n\n" + recon_table(df, split) + "\n")
    if a.gen.exists():
        g = json.loads(a.gen.read_text(encoding="utf8"))
        parts.append("## Generation distribution (32 seeds, 64 tokens)\n")
        keys = ["density", "rest_fraction", "mean_duration", "pitch_span", "stepwise_ratio",
                "repeat_ratio", "mean_abs_interval", "invalid_holds", "repaired_holds",
                "interval_nn_jaccard", "nonempty"]
        cols = list(g.keys())
        parts.append("| corpus | " + " | ".join(keys) + " |")
        parts.append("|---|" + "|".join(["---"] * len(keys)) + "|")
        for c in cols:
            vals = []
            for k in keys:
                v = g[c].get(k)
                vals.append("" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
            parts.append(f"| {c} | " + " | ".join(vals) + " |")
        parts.append("")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(parts), encoding="utf8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
