"""Per-epoch training-curve tables for the scaling experiment (fig09 / fig09b).

Every ``runs/scale_width_*`` / ``runs/scale_data_*`` run is one complete
training.  Its ``history.json`` already records, after every epoch, the
fixed-mask validation CE (``diffusion._fixed_losses``: first 128 val windows,
``corrupt(seed=4242+t)`` -- the same masks for every epoch and every run):

  val_low / val_mid            token CE at 10% / 50% mask (all hidden sites)
  val_pitch_low / _mid / _high pitch CE at 10% / 50% / 90% mask (hidden onsets)

Here each epoch is placed on a training-progress axis:

  tokens_seen = epoch * train_windows * window_len      (tokens actually trained on)
  steps       = epoch * ceil(train_windows / batch)     (optimizer updates)
  flops_est   = 6 * n_params * tokens_seen              (standard 6ND estimate)

and written as tidy CSVs consumed by ``docs/report/scripts/plot_report_figures.py`` fig15 / fig16:

  <out>/train_curves.csv          one row per (run, epoch)
  <out>/train_curves_summary.csv  one row per run (endpoint / best / selected)

Cluster definition (only the scale variable differs inside a cluster):
  scale_width_96/128/192/256   identical data (100%), epochs, seed, recipe; width N varies
  scale_data_0125/0250/0500/1000  identical width 192 / recipe; data fraction D varies
                                  (with EQUAL_TOKENS=1 epochs scale as 1/D, so the
                                  curves end at the same cumulative token budget)

Runs whose history does not cover ``config.json["epochs"]`` are skipped as
incomplete (a curve must be one *complete* training).

Usage (from research/):
    python src/scaling_curves.py --runs runs --out scaling
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # research/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scaling_collect import dataset_stats, load_json, resolve_dataset  # noqa: E402

CLUSTERS = [("width", "scale_width_*"), ("data", "scale_data_*")]

CURVE_COLS = [
    "cluster", "run", "scale_var", "scale_value", "width", "data_fraction", "n_params",
    "train_windows", "window_len", "batch", "epochs", "epoch",
    "tokens_seen", "steps", "flops_est",
    "val_token_ce_10", "val_token_ce_50", "val_token_ce_mean",
    "val_pitch_ce_10", "val_pitch_ce_50", "val_pitch_ce_90", "val_pitch_ce_mean",
    "selected",
]

SUMMARY_COLS = [
    "cluster", "run", "scale_var", "scale_value", "width", "n_params", "data_fraction",
    "train_windows", "window_len", "batch", "epochs",
    "tokens_total", "steps_total", "flops_total",
    "last_val_token_ce_mean", "last_val_pitch_ce_mean",
    "best_val_token_ce_mean", "best_val_pitch_ce_mean", "best_val_pitch_epoch",
    "selected_epoch",
]

# config.json keys that must be identical inside a cluster (besides the scale variable)
IGNORE_KEYS = {
    "width": {"width"},
    "data": {"data", "epochs"},      # data subset path; epochs follow EQUAL_TOKENS
}
IGNORE_KEYS_COMMON = {"device"}


def _fnum(v):
    try:
        x = float(v)
        return None if (math.isnan(x) or math.isinf(x)) else x
    except (TypeError, ValueError):
        return None


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _fmt(v, nd=5):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _n_params(run_dir, cfg):
    """n_params from scaling_eval.json; fall back to building the model (needs torch)."""
    ev = load_json(run_dir / "scaling_eval.json")
    if isinstance(ev, dict) and ev.get("n_params"):
        try:
            return int(ev["n_params"])
        except (TypeError, ValueError):
            pass
    try:  # only reached when scaling_eval.json is missing (server has torch)
        from diffusion import build_model
        mc = load_json(run_dir / "model_config.json") or {}
        c = dict(
            arch=cfg.get("arch") or mc.get("arch", "transformer"),
            width=cfg.get("width", mc.get("width", 192)),
            layers=cfg.get("layers", mc.get("layers", 4)),
            heads=cfg.get("heads", mc.get("heads", 4)),
            dropout=cfg.get("dropout", mc.get("dropout", 0.1)),
            max_len=cfg.get("max_len", mc.get("max_len", 1024)),
            loops=cfg.get("loops", mc.get("loops", 3)),
            experts=cfg.get("experts", mc.get("experts", 2)),
            sparse_window=cfg.get("sparse_window", mc.get("sparse_window", 128)),
        )
        model = build_model(c, device="cpu")
        return int(sum(p.numel() for p in model.parameters()))
    except Exception:
        return None


def _fraction(stats, data_dir):
    frac = stats.get("fraction") if stats else None
    if frac is not None:
        return float(frac)
    tag = data_dir.name.rsplit("frac", 1)
    if len(tag) == 2 and tag[-1].isdigit():
        return int(tag[-1]) / 1000.0
    return 1.0


def collect_cluster(runs_root: Path, kind: str, pattern: str):
    """Return list of dicts: name, dir, cfg, rows (per-epoch records)."""
    runs = []
    for d in sorted(runs_root.glob(pattern)):
        cfg = load_json(d / "config.json")
        hist = load_json(d / "history.json")
        if not isinstance(cfg, dict):
            print(f"[跳过] {d.name}: 缺少可读的 config.json")
            continue
        if not isinstance(hist, list) or not hist:
            print(f"[跳过] {d.name}: 缺少 history.json（训练未完成）")
            continue
        epochs = int(cfg.get("epochs") or 0)
        if epochs and len(hist) < epochs:
            print(f"[跳过] {d.name}: history 只有 {len(hist)}/{epochs} 轮（训练未完成，不是一次完整训练）")
            continue

        data_dir = resolve_dataset(str(cfg.get("data", "")), runs_root)
        stats = dataset_stats(data_dir)
        if not stats:
            print(f"[跳过] {d.name}: 读取不到 {data_dir}/stats.json 或 windows.jsonl")
            continue
        tw = (stats.get("windows") or {}).get("train")
        if not tw:
            print(f"[跳过] {d.name}: {data_dir} 没有 train 窗口计数")
            continue
        tw = int(tw)
        wlen = int(stats.get("length") or cfg.get("window_steps") or 1024)
        batch = int(cfg.get("batch") or 32)
        steps_per_epoch = int(math.ceil(tw / batch))
        n_params = _n_params(d, cfg)
        frac = _fraction(stats, data_dir)
        sel = load_json(d / "selection_pitch.json") or {}
        sel_epoch = sel.get("epoch") if isinstance(sel, dict) else None

        if kind == "width":
            scale_var, scale_value = "width", float(cfg.get("width") or 0)
        else:
            scale_var, scale_value = "data_fraction", float(frac)

        rows = []
        for rec in sorted(hist, key=lambda r: r.get("epoch") or 0):
            ep = int(rec.get("epoch") or 0)
            if ep <= 0:
                continue
            tl, tm = _fnum(rec.get("val_low")), _fnum(rec.get("val_mid"))
            pl, pm, ph = (_fnum(rec.get("val_pitch_low")), _fnum(rec.get("val_pitch_mid")),
                          _fnum(rec.get("val_pitch_high")))
            tokens_seen = ep * tw * wlen
            steps = ep * steps_per_epoch
            flops = 6.0 * n_params * tokens_seen if n_params else None
            rows.append(dict(
                cluster=kind, run=d.name, scale_var=scale_var, scale_value=scale_value,
                width=int(cfg.get("width") or 0), data_fraction=frac, n_params=n_params,
                train_windows=tw, window_len=wlen, batch=batch, epochs=epochs, epoch=ep,
                tokens_seen=tokens_seen, steps=steps, flops_est=flops,
                val_token_ce_10=tl, val_token_ce_50=tm, val_token_ce_mean=_mean([tl, tm]),
                val_pitch_ce_10=pl, val_pitch_ce_50=pm, val_pitch_ce_90=ph,
                val_pitch_ce_mean=_mean([pl, pm]),
                selected=1 if (sel_epoch is not None and ep == int(sel_epoch)) else 0,
            ))
        if not rows:
            print(f"[跳过] {d.name}: history.json 中没有有效 epoch 记录")
            continue
        runs.append(dict(name=d.name, dir=d, cfg=cfg, rows=rows, selected_epoch=sel_epoch))
    return runs


def check_cluster(kind: str, runs):
    """Verify that runs inside a cluster differ only by the scale variable."""
    if len(runs) < 2:
        return
    ignore = IGNORE_KEYS.get(kind, set()) | IGNORE_KEYS_COMMON
    keys = set()
    for r in runs:
        keys.update(r["cfg"].keys())
    keys -= ignore
    bad = []
    for k in sorted(keys):
        vals = {json.dumps(r["cfg"].get(k), sort_keys=True, ensure_ascii=False) for r in runs}
        if len(vals) > 1:
            bad.append((k, sorted(vals)))
    if bad:
        for k, vals in bad:
            print(f"[校验] {kind} 簇：配置项 {k} 不一致 -> {vals}")
    else:
        varied = "width" if kind == "width" else "data / epochs"
        print(f"[校验] {kind} 簇：除 {varied} 外其余配置一致（{len(runs)} 个 run）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "scaling")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    all_rows, summary_rows = [], []
    for kind, pattern in CLUSTERS:
        runs = collect_cluster(a.runs, kind, pattern)
        if not runs:
            print(f"[curves] {kind} 簇：没有可用的完整 run（{pattern}）")
            continue
        check_cluster(kind, runs)
        for r in runs:
            rows = r["rows"]
            all_rows.extend(rows)
            last = rows[-1]
            best_p = min(rows, key=lambda x: x["val_pitch_ce_mean"]
                         if x["val_pitch_ce_mean"] is not None else math.inf)
            toks = [x["val_token_ce_mean"] for x in rows if x["val_token_ce_mean"] is not None]
            summary_rows.append(dict(
                cluster=kind, run=r["name"], scale_var=rows[0]["scale_var"],
                scale_value=rows[0]["scale_value"], width=rows[0]["width"],
                n_params=rows[0]["n_params"], data_fraction=rows[0]["data_fraction"],
                train_windows=rows[0]["train_windows"], window_len=rows[0]["window_len"],
                batch=rows[0]["batch"], epochs=rows[0]["epochs"],
                tokens_total=last["tokens_seen"], steps_total=last["steps"],
                flops_total=last["flops_est"],
                last_val_token_ce_mean=last["val_token_ce_mean"],
                last_val_pitch_ce_mean=last["val_pitch_ce_mean"],
                best_val_token_ce_mean=min(toks) if toks else None,
                best_val_pitch_ce_mean=best_p["val_pitch_ce_mean"],
                best_val_pitch_epoch=best_p["epoch"],
                selected_epoch=r["selected_epoch"],
            ))
            print(f"[curves] {r['name']}: epochs={rows[0]['epochs']} "
                  f"tokens={last['tokens_seen'] / 1e6:.1f}M steps={last['steps']} "
                  f"n_params={rows[0]['n_params']} "
                  f"last pitch_CE={_fmt(last['val_pitch_ce_mean'], 4)} "
                  f"token_CE={_fmt(last['val_token_ce_mean'], 4)} "
                  f"selected_ep={r['selected_epoch']}")

    curve_path = a.out / "train_curves.csv"
    with curve_path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(CURVE_COLS)
        for r in all_rows:
            w.writerow([
                r["cluster"], r["run"], r["scale_var"],
                (f"{int(r['scale_value'])}" if r["scale_var"] == "width" else f"{r['scale_value']:.3f}"),
                r["width"], f"{r['data_fraction']:.3f}",
                r["n_params"] if r["n_params"] is not None else "",
                r["train_windows"], r["window_len"], r["batch"], r["epochs"], r["epoch"],
                r["tokens_seen"], r["steps"],
                int(round(r["flops_est"])) if r["flops_est"] is not None else "",
                _fmt(r["val_token_ce_10"]), _fmt(r["val_token_ce_50"]), _fmt(r["val_token_ce_mean"]),
                _fmt(r["val_pitch_ce_10"]), _fmt(r["val_pitch_ce_50"]), _fmt(r["val_pitch_ce_90"]),
                _fmt(r["val_pitch_ce_mean"]), r["selected"],
            ])

    sum_path = a.out / "train_curves_summary.csv"
    with sum_path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_COLS)
        for r in summary_rows:
            w.writerow([
                r["cluster"], r["run"], r["scale_var"],
                (f"{int(r['scale_value'])}" if r["scale_var"] == "width" else f"{r['scale_value']:.3f}"),
                r["width"], r["n_params"] if r["n_params"] is not None else "", f"{r['data_fraction']:.3f}",
                r["train_windows"], r["window_len"], r["batch"], r["epochs"],
                r["tokens_total"], r["steps_total"],
                int(round(r["flops_total"])) if r["flops_total"] is not None else "",
                _fmt(r["last_val_token_ce_mean"]), _fmt(r["last_val_pitch_ce_mean"]),
                _fmt(r["best_val_token_ce_mean"]), _fmt(r["best_val_pitch_ce_mean"]),
                r["best_val_pitch_epoch"] if r["best_val_pitch_epoch"] is not None else "",
                r["selected_epoch"] if r["selected_epoch"] is not None else "",
            ])

    print(f"[curves] {curve_path}: {len(all_rows)} 行（{len(summary_rows)} 个 run）")
    print(f"[curves] {sum_path}: {len(summary_rows)} 行")
    if not all_rows:
        print("[提醒] 没有完整的 scale_width_* / scale_data_* 训练；等训练结束后重跑本脚本")


if __name__ == "__main__":
    main()
