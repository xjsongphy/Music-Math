"""Recompute per-sample structure metrics for an existing generation artifact."""
import argparse
import json
from pathlib import Path

import numpy as np

from long_analysis import report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, required=True)
    a = ap.parse_args()
    tokens = np.load(a.artifact / "generated.npz")["tokens"]
    rows = [report(t) for t in tokens]
    (a.artifact / "long_per_sample.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    gj = a.artifact / "generation.json"
    summary = json.loads(gj.read_text())
    keys = ("offdiag_mean", "lag8", "lag16", "lag32", "high_sim_ratio",
            "exact_duplicate_bars", "longest_exact_run", "key_mode_share",
            "motif4_repetition", "motif4_contour_repetition",
            "motif4_fuzzy_repetition", "motif4_rhythm_repetition", "duplicate_ratio")
    agg = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        agg[k] = float(np.mean(vals)) if vals else None
    summary["long"] = agg
    gj.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
