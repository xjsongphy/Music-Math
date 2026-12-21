"""Collect scaling-sweep results into CSVs consumed by archive/legacy_report_figure_kit (fig08).

Scans:
  runs/scale_data_*/scaling_eval.json   -> <out>/data_efficiency.csv
  runs/scale_width_*/scaling_eval.json  -> <out>/model_width.csv

Column headers match archive/legacy_report_figure_kit/templates/*.csv exactly.
  data_fraction  : fraction of training songs used (0.125 .. 1.0)
  n_songs        : number of training songs in the subset
  train_windows  : number of training windows in the subset
  train_tokens   : training token exposure = train_windows * length * epochs
  width/layers/width_ffn/n_params : from the trained model
  val_token_ce   : mean fixed-mask val token CE at 10%/50% noise (checkpoint)
  val_pitch_10/50, test_pitch_10 : pooled pitch-onset accuracy, one-shot, 3 repeats

Usage (from research/):
    python src/scaling_collect.py --out scaling
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # research/


def load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf8"))
    except Exception:
        return None


def resolve_dataset(data: str, runs_root: Path) -> Path:
    """Resolve cfg["data"] (stored relative to research/) from any cwd."""
    p = Path(data)
    if p.is_absolute() or (p / "stats.json").is_file() or (p / "windows.jsonl").is_file():
        return p
    bases = [Path.cwd(), runs_root.resolve().parent, ROOT, runs_root.resolve().parent.parent]
    for base in bases:
        cand = base / p
        if (cand / "stats.json").is_file() or (cand / "windows.jsonl").is_file():
            return cand
    return p


def dataset_stats(data_dir: Path):
    """Prefer scaling_data.py's stats.json; fall back to counting windows.jsonl."""
    st = load_json(data_dir / "stats.json")
    if st:
        return st
    wj = data_dir / "windows.jsonl"
    if not wj.is_file():
        return None
    counts, songs, seen = Counter(), Counter(), set()
    for line in wj.open(encoding="utf8"):
        if not line.strip():
            continue
        r = json.loads(line)
        counts[r["split"]] += 1
        key = (r["split"], r["song"])
        if key not in seen:
            seen.add(key)
            songs[r["split"]] += 1
    length = None
    npz = data_dir / "windows.npz"
    if npz.is_file():
        try:
            import numpy as np
            with np.load(npz) as z:
                length = int(z["tokens"].shape[1])
        except Exception:
            length = None
    tag = data_dir.name.rsplit("frac", 1)
    frac = int(tag[-1]) / 1000.0 if len(tag) == 2 and tag[-1].isdigit() else None
    return dict(fraction=frac, windows=dict(counts), songs=dict(songs), length=length or 1024)


def fmt(v, nd=4):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "scaling")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    # ---- data efficiency ---------------------------------------------------
    data_rows = []
    for d in sorted(a.runs.glob("scale_data_*")):
        ev = load_json(d / "scaling_eval.json")
        if not ev:
            print(f"[skip] {d.name}: 缺少 scaling_eval.json")
            continue
        cfg = load_json(d / "config.json") or {}
        data_dir = resolve_dataset(str(cfg.get("data", ev.get("data", ""))), a.runs)
        stats = dataset_stats(data_dir)
        if not stats:
            print(f"[skip] {d.name}: 读取不到 {data_dir}/stats.json 或 windows.jsonl")
            continue
        frac = stats.get("fraction")
        if frac is None:
            # fallback: parse tag from dataset folder name ..._frac0125
            tag = data_dir.name.rsplit("frac", 1)[-1]
            frac = int(tag) / 1000.0
        tw = stats.get("windows", {}).get("train")
        length = stats.get("length", 1024)
        epochs = cfg.get("epochs") or ev.get("epochs") or 0
        data_rows.append(dict(
            data_fraction=float(frac),
            n_songs=stats.get("songs", {}).get("train"),
            train_windows=tw,
            train_tokens=int(tw) * int(length) * int(epochs) if tw else None,
            val_token_ce=ev.get("val_token_ce"),
            val_pitch_10=ev.get("val_pitch_10"),
            val_pitch_50=ev.get("val_pitch_50"),
            test_pitch_10=ev.get("test_pitch_10"),
        ))
    data_rows.sort(key=lambda r: r["data_fraction"])

    de_path = a.out / "data_efficiency.csv"
    de_cols = ["data_fraction", "n_songs", "train_windows", "train_tokens",
               "val_token_ce", "val_pitch_10", "val_pitch_50", "test_pitch_10"]
    with de_path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(de_cols)
        for r in data_rows:
            w.writerow([fmt(r["data_fraction"], 4), r["n_songs"] if r["n_songs"] is not None else "",
                        r["train_windows"] if r["train_windows"] is not None else "",
                        r["train_tokens"] if r["train_tokens"] is not None else "",
                        fmt(r["val_token_ce"]), fmt(r["val_pitch_10"]),
                        fmt(r["val_pitch_50"]), fmt(r["test_pitch_10"])])

    # ---- model width -------------------------------------------------------
    width_rows = []
    for d in sorted(a.runs.glob("scale_width_*")):
        ev = load_json(d / "scaling_eval.json")
        if not ev:
            print(f"[skip] {d.name}: 缺少 scaling_eval.json")
            continue
        width_rows.append(dict(
            width=ev.get("width"), layers=ev.get("layers"), width_ffn=ev.get("width_ffn"),
            n_params=ev.get("n_params"),
            val_token_ce=ev.get("val_token_ce"), val_pitch_10=ev.get("val_pitch_10"),
            val_pitch_50=ev.get("val_pitch_50"), test_pitch_10=ev.get("test_pitch_10"),
        ))
    width_rows.sort(key=lambda r: r["width"] if r["width"] is not None else 0)

    mw_path = a.out / "model_width.csv"
    mw_cols = ["width", "layers", "width_ffn", "n_params",
               "val_token_ce", "val_pitch_10", "val_pitch_50", "test_pitch_10"]
    with mw_path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(mw_cols)
        for r in width_rows:
            w.writerow([r["width"] if r["width"] is not None else "",
                        r["layers"] if r["layers"] is not None else "",
                        r["width_ffn"] if r["width_ffn"] is not None else "",
                        r["n_params"] if r["n_params"] is not None else "",
                        fmt(r["val_token_ce"]), fmt(r["val_pitch_10"]),
                        fmt(r["val_pitch_50"]), fmt(r["test_pitch_10"])])

    print(f"[collect] {de_path}: {len(data_rows)} 行")
    for r in data_rows:
        print("  ", r)
    print(f"[collect] {mw_path}: {len(width_rows)} 行")
    for r in width_rows:
        print("  ", r)


if __name__ == "__main__":
    main()
