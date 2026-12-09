"""CLI entry point for the event-representation prototype.

Run everything from this directory with ``research/.venv/Scripts/python.exe``:

    python run_all.py build              # event_windows.npz/jsonl + stats.json
    python run_all.py train              # runs/seed2026/{best.pt,history.json,...}
    python run_all.py eval               # reconstruction tables + report.json
    python run_all.py gen                # 32 unconditional melodies + 8 exports
    python run_all.py all                # build -> train -> eval -> gen -> report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from event_data import ROOT, build, load_event_windows, roundtrip_check  # noqa: E402
from event_diffusion import STEPS, load_model, sample_events, train_model  # noqa: E402
import event_eval as ev  # noqa: E402

SPLIT_CSV = ROOT / "data" / "bimmuda_4_4" / "songs.csv"
DATA_DIR = ROOT / "data" / "bimmuda"
LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]
SEED = 2026

# Numbers reported by the grid (16th-note token) baseline in research/src.
GRID_BASELINE = dict(
    test_token_acc={0.1: 0.690, 0.25: 0.735, 0.5: 0.665, 0.75: 0.614, 0.9: 0.496},
    test_pitch_onset_acc_at_10=0.20,
    test_copy_last_pitch_at_10=0.28,
    source="grid 89-way absorbing diffusion, research/src/diffusion.py + evaluate.py",
)


def cmd_build(a):
    t0 = time.time()
    stats, records, pitch, dur = build(DATA_DIR, HERE, SPLIT_CSV, seed=SEED)
    rt, rt_rows = roundtrip_check(records, pitch, dur, n=a.roundtrip_n, seed=SEED)
    stats["roundtrip"] = rt
    stats["build_seconds"] = round(time.time() - t0, 1)
    (HERE / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                     encoding="utf8")
    (HERE / "roundtrip.json").write_text(json.dumps(rt_rows, indent=1), encoding="utf8")
    print(json.dumps(dict(windows=stats["windows"], songs=stats["songs"],
                          songs_by_split=stats["songs_by_split"], roundtrip=rt), indent=2))


def _splits():
    data = {}
    for split in ("train", "val", "test", "onerepublic"):
        data[split] = load_event_windows(HERE, split)
    return data


def cmd_train(a):
    torch.set_float32_matmul_precision("high")
    data = _splits()
    train = dict(pitch=data["train"][0], dur=data["train"][1])
    val = dict(pitch=data["val"][0], dur=data["val"][1])
    run_dir = HERE / "runs" / f"seed{a.seed}"
    if a.smoke:
        run_dir = HERE / "runs" / "smoke"
    model, history = train_model(
        train, val, run_dir, epochs=a.epochs if not a.smoke else 3,
        batch=a.batch, lr=a.lr, seed=a.seed, width=a.width, layers=a.layers,
        patience=a.patience, device=a.device)
    print(f"trained {len(history)} epochs -> {run_dir}", flush=True)


def _predictors(data, model=None, device="cuda"):
    preds = {}
    if model is not None:
        preds["diffusion"] = ev.DiffusionPredictor(model, device=device, temperature=1.0)
        preds["diffusion_greedy"] = ev.DiffusionPredictor(model, device=device, temperature=0.0)
    preds["copy_last_pitch"] = lambda p, d, h, rng: ev.copy_last_pitch(p, d, h)
    preds["unigram"] = ev.UnigramBaseline(data["train"][0], data["train"][1])
    return preds


def cmd_eval(a):
    torch.set_float32_matmul_precision("high")
    if a.model:
        run_dir = Path(a.model).resolve()
    else:
        run_dir = HERE / "runs" / "smoke" if a.smoke else HERE / "runs" / f"seed{SEED}"
    model, cfg = load_model(run_dir, device=a.device)
    data = _splits()
    preds = _predictors(data, model, device=a.device)
    clean_p = np.concatenate([data[s][0] for s in ("test", "onerepublic")])
    clean_d = np.concatenate([data[s][1] for s in ("test", "onerepublic")])
    splits = ["test"] * len(data["test"][0]) + ["onerepublic"] * len(data["onerepublic"][0])
    summary, detail = ev.run_reconstruction(clean_p, clean_d, splits, LEVELS, preds,
                                            repeats=3, seed=SEED, device=a.device)
    with (HERE / "detail.jsonl").open("w", encoding="utf8") as f:
        for row in detail:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    gen_p, gen_d = ev.generate_unconditional(model, n=32, seed=SEED + 1, device=a.device)
    gen_rows = [ev.generation_stats(gen_p[i], gen_d[i], data["train"][0]) for i in range(len(gen_p))]
    gen_agg = ev.aggregate_generation(gen_rows)
    np.savez_compressed(HERE / "samples_generated.npz", pitch=gen_p, dur=gen_d)
    (HERE / "generation.json").write_text(json.dumps(
        dict(summary=gen_agg, samples=gen_rows), indent=1, ensure_ascii=False), encoding="utf8")
    exports = ev.export_examples(HERE, list(zip(gen_p, gen_d)), n=8, split_tag="gen")

    report = dict(
        prototype="event", seed=SEED, model_dir=str(run_dir.relative_to(HERE)),
        model_config=cfg, grid_baseline=GRID_BASELINE,
        reconstruction=summary, generation=dict(summary=gen_agg, exports=exports),
        corpus_reference=dict(train=ev.corpus_reference(data["train"][0], data["train"][1]),
                              test=ev.corpus_reference(data["test"][0], data["test"][1])),
        levels=LEVELS, details=str(HERE / "detail.jsonl"))
    stats_path = HERE / "stats.json"
    if stats_path.exists():
        st = json.loads(stats_path.read_text(encoding="utf8"))
        report["dataset"] = {k: st.get(k) for k in
                             ("sections", "songs", "windows", "songs_by_split",
                              "window_events", "stride_events", "mean_events_per_section",
                              "event_window_fraction", "duration_histogram", "roundtrip",
                              "audit", "splits_are_frozen_songs")}
    report["verdict"] = _verdict(report)
    tag = run_dir.name
    (HERE / f"report_eval_{tag}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    (HERE / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                      encoding="utf8")
    print(json.dumps(_table(summary, "test"), indent=2), flush=True)
    print(json.dumps({"generation": gen_agg}, indent=2), flush=True)


def _verdict(report):
    test = report["reconstruction"].get("test", {})

    def get(method, level, key):
        return test.get(method, {}).get(level, {}).get(key)

    grid10 = GRID_BASELINE["test_pitch_onset_acc_at_10"]
    grid_copy10 = GRID_BASELINE["test_copy_last_pitch_at_10"]
    ev10 = get("diffusion", "0.1", "pitch_exact_acc")
    gr10 = get("diffusion_greedy", "0.1", "pitch_exact_acc")
    copy10 = get("copy_last_pitch", "0.1", "pitch_exact_acc")
    uni10 = get("unigram", "0.1", "pitch_exact_acc")
    out = dict(grid_baseline_pitch_at_10=grid10,
               grid_baseline_copy_last_at_10=grid_copy10,
               event_sampled_pitch_at_10=ev10,
               event_greedy_pitch_at_10=gr10,
               copy_last_pitch_at_10=copy10,
               unigram_pitch_at_10=uni10)
    best = max([x for x in (gr10, ev10) if x is not None], default=None)
    out["event_best_pitch_at_10"] = best
    out["delta_vs_grid"] = None if best is None else best - grid10
    out["delta_vs_measured_copy_last"] = None if (best is None or copy10 is None) else best - copy10
    out["helps_pitch_vs_grid"] = bool(best is not None and best > grid10 + 0.02)
    out["beats_copy_baseline"] = bool(best is not None and copy10 is not None and best > copy10)

    # Fair, decode-matched comparison against the re-evaluated grid checkpoint.
    ref = report.get("grid_reference", {}).get("test", {})

    def ref_get(method, level, key="pitch_onset_acc"):
        return ref.get(method, {}).get(level, {}).get(key)

    fair = {}
    for lv in [str(x) for x in report.get("levels", [])]:
        e_g = get("diffusion_greedy", lv, "pitch_exact_acc")
        g_g = ref_get("diffusion_greedy", lv)
        e_s = get("diffusion", lv, "pitch_exact_acc")
        g_s = ref_get("diffusion", lv)
        fair[lv] = dict(event_greedy=e_g, grid_greedy=g_g,
                        delta_greedy=None if (e_g is None or g_g is None) else e_g - g_g,
                        event_sampled=e_s, grid_sampled=g_s,
                        delta_sampled=None if (e_s is None or g_s is None) else e_s - g_s)
    out["decode_matched_vs_grid_checkpoint"] = fair
    out["reference_checkpoint"] = (report.get("grid_reference", {}).get("config", {})
                                   .get("run"))
    d10 = fair.get("0.1", {}).get("delta_greedy")
    d90 = fair.get("0.9", {}).get("delta_greedy")
    out["helps_pitch_low_masking"] = bool(d10 is not None and d10 > 0.03)
    out["helps_pitch_high_masking"] = bool(d90 is not None and d90 > 0.03)
    out["conclusion"] = (
        "Event tokens do not improve exact pitch recovery at 10% masking: "
        f"decode-matched gain {d10:+.3f} (greedy) / "
        f"{fair.get('0.1', {}).get('delta_sampled'):+.3f} (sampled) vs the grid checkpoint, "
        "and the copy-last baseline stays competitive. The gain appears at heavy masking "
        f"({d90:+.3f} greedy at 90%), because pitch and duration are separate factors."
        if d10 is not None and d90 is not None else "grid reference missing")
    return out


def _table(summary, split):
    keep = ("token_acc", "pitch_exact_acc", "pitch_within2_acc", "rest_exact_acc",
            "duration_acc", "joint_acc", "note_f1", "note_precision", "note_recall",
            "hidden", "pitch_exact_acc_sem")
    out = {}
    for method, by_level in summary.get(split, {}).items():
        out[method] = {lv: {k: round(v, 4) for k, v in m.items() if k in keep}
                       for lv, m in by_level.items()}
    return out


def cmd_gen(a):
    data = _splits()
    run_dir = Path(a.model).resolve() if a.model else HERE / "runs" / f"seed{SEED}"
    model, _ = load_model(run_dir, device=a.device)
    gen_p, gen_d = ev.generate_unconditional(model, n=32, seed=SEED + 1, device=a.device)
    gen_rows = [ev.generation_stats(gen_p[i], gen_d[i], data["train"][0]) for i in range(len(gen_p))]
    gen_agg = ev.aggregate_generation(gen_rows)
    np.savez_compressed(HERE / "samples_generated.npz", pitch=gen_p, dur=gen_d)
    exports = ev.export_examples(HERE, list(zip(gen_p, gen_d)), n=8, split_tag="gen")
    payload = dict(summary=gen_agg, samples=gen_rows, exports=exports)
    (HERE / "generation.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                                          encoding="utf8")
    print(json.dumps({"generation": gen_agg}, indent=2))


def cmd_all(a):
    cmd_build(a)
    cmd_train(a)
    cmd_eval(a)
    cmd_report(a)


COMPARE_KEYS = ("pitch_exact_acc", "pitch_within2_acc", "token_acc", "duration_acc",
                "joint_acc", "note_f1")


def cmd_report(a):
    """Merge the primary eval, the seed-repeat eval and the grid re-evaluation."""
    primary_tag = f"seed{a.seed}"
    primary = HERE / f"report_eval_{primary_tag}.json"
    if not primary.exists():
        raise FileNotFoundError(f"run `eval` first ({primary})")
    report = json.loads(primary.read_text(encoding="utf8"))
    report["commands"] = dict(
        build="python event_data.py",
        train=f"python run_all.py train --seed {a.seed}",
        eval=f"python run_all.py eval --model runs/{primary_tag}",
        report="python run_all.py report",
        grid_reference="python compare_grid.py")

    stability = {}
    for other in sorted(HERE.glob("report_eval_seed*.json")):
        tag = other.stem.replace("report_eval_", "")
        if tag == primary_tag:
            continue
        r = json.loads(other.read_text(encoding="utf8"))
        test = r["reconstruction"].get("test", {})
        stability[tag] = {
            m: {lv: {k: test[m][lv].get(k) for k in ("pitch_exact_acc", "note_f1",
                                                     "duration_acc", "token_acc")}
                for lv in test[m]} for m in ("diffusion", "diffusion_greedy") if m in test}
    if stability:
        report["seed_stability"] = stability

    grid_path = HERE / "grid_reference.json"
    grid = json.loads(grid_path.read_text(encoding="utf8")) if grid_path.exists() else None
    if grid:
        report["grid_reference"] = dict(config=grid.get("config"), test={})
        for m in ("diffusion", "diffusion_greedy", "copy_last_pitch"):
            report["grid_reference"]["test"][m] = {
                lv: {k: mm.get(k) for k in ("token_acc", "pitch_onset_acc", "rest_acc",
                                            "hold_acc", "note_f1", "pitch_onset_acc_sem")}
                for lv, mm in grid.get(m, {}).items()}

    comparison = {}
    ev_test = report["reconstruction"].get("test", {})
    for lv in [str(x) for x in LEVELS]:
        row = {"event": {m: {k: ev_test[m][lv].get(k) for k in COMPARE_KEYS}
                         for m in ("diffusion", "diffusion_greedy", "copy_last_pitch",
                                   "unigram") if m in ev_test and lv in ev_test[m]}}
        if grid:
            row["grid"] = {m: {k: grid[m][lv].get(k) for k in ("token_acc", "pitch_onset_acc",
                                                               "note_f1")
                               if m in grid and lv in grid[m]}
                           for m in ("diffusion", "diffusion_greedy", "copy_last_pitch")}
        g_greedy = None
        if grid and "diffusion_greedy" in grid and lv in grid["diffusion_greedy"]:
            g_greedy = grid["diffusion_greedy"][lv].get("pitch_onset_acc")
        e_greedy = ev_test.get("diffusion_greedy", {}).get(lv, {}).get("pitch_exact_acc")
        row["event_minus_grid_pitch_greedy"] = (None if (g_greedy is None or e_greedy is None)
                                                else e_greedy - g_greedy)
        comparison[lv] = row
    report["comparison"] = comparison
    report["verdict"] = _verdict(report)
    (HERE / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                      encoding="utf8")
    print(json.dumps({"comparison": {lv: {"event_greedy": comparison[lv]["event"]
                                          .get("diffusion_greedy", {}).get("pitch_exact_acc"),
                                          "delta_vs_grid": comparison[lv]
                                          ["event_minus_grid_pitch_greedy"]}
                                     for lv in comparison}}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["build", "train", "eval", "report", "gen", "all"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default=None)
    ap.add_argument("--roundtrip-n", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"build": cmd_build, "train": cmd_train, "eval": cmd_eval, "report": cmd_report,
     "gen": cmd_gen, "all": cmd_all}[a.command](a)


if __name__ == "__main__":
    main()
