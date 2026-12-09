"""Compare generated token distributions with real data; CLI side report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import load_windows
from metrics import interval_grams, melody_stats, nearest_interval_match
from representation import HOLD, PITCH_BASE, REST, repair_holds


def summarize(tokens, train_interval=None):
    rows = [melody_stats(t) for t in tokens]
    repaired = [repair_holds(t) for t in tokens]
    rows_r = [melody_stats(t) for t, _ in repaired]
    fixed = sum(n for _, n in repaired)
    keys = ["density", "rest_fraction", "mean_duration", "stepwise_ratio", "repeat_ratio",
            "mean_abs_interval", "pitch_span"]
    agg = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    agg.update(nonempty=float(np.mean([r["nonempty"] for r in rows])),
               invalid_holds=int(sum(r["invalid_holds"] for r in rows)),
               repaired_holds=fixed,
               density_repaired=float(np.nanmean([r["density"] for r in rows_r])),
               rest_repaired=float(np.nanmean([r["rest_fraction"] for r in rows_r])),
               n=len(tokens))
    if train_interval is not None:
        agg["interval_nn_jaccard"] = float(np.mean([nearest_interval_match(t, train_interval) for t in tokens]))
    flat = np.concatenate([np.asarray(t) for t in tokens])
    agg["marginal"] = dict(
        pitch=float((flat >= PITCH_BASE).mean()), hold=float((flat == HOLD).mean()),
        rest=float((flat == REST).mean()))
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    train, _ = load_windows(a.data, "train")
    train_interval = [set(interval_grams(t)) for t in train]
    real = summarize(train, train_interval)
    result = {"real_train": real}
    for run in a.runs:
        run = Path(run)
        path = run / "generated.npz"
        if not path.exists():
            print("missing", path); continue
        tokens = np.load(path)["tokens"]
        result[run.name] = summarize(tokens, train_interval)
        result[run.name]["generation_json"] = json.loads((run / "generation.json").read_text(encoding="utf8"))
    a.out.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "generation_json"}
                      for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
