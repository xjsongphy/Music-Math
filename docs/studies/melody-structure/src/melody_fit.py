"""Reproduce the two-stage reconstruction run from research/ and audit its results."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from melody_study import LEVELS, digest, save_json


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_data():
    """Check split membership across both lengths, including pretraining."""
    owners = {}
    fingerprints = {}
    for length, counts in [(512, (1169, 153, 125, 12)), (1024, (484, 59, 49, 5))]:
        root = Path(f"data/bimmuda_long_{length}")
        rows = [json.loads(line) for line in (root / "windows.jsonl").read_text(encoding="utf8").splitlines()]
        expected = dict(zip(("train", "val", "test", "onerepublic"), counts))
        if Counter(row["split"] for row in rows) != expected:
            raise ValueError(f"Unexpected {length} split sizes")
        for row in rows:
            for key in ("song", "artist"):
                identity = key, row[key].strip().casefold()
                if owners.setdefault(identity, row["split"]) != row["split"]:
                    raise ValueError(f"Split conflict for {identity}")
        with np.load(root / "windows.npz") as archive:
            x = archive["tokens"]
            if x.shape != (len(rows), length) or not np.isin(x, [0, 1, *range(4, 89)]).all():
                raise ValueError(f"Unexpected {length} tokens")
        fingerprints[str(length)] = {name: digest(root / name)
                                     for name in ("windows.npz", "windows.jsonl")}
        print(length, expected, flush=True)
    print("No shared song IDs or artist labels across splits at either length.", flush=True)
    return fingerprints


def launch(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def fit(run, files):
    run.mkdir(parents=True, exist_ok=False)
    save_json(run / "inputs.json", files)
    for length, lr in [(512, "2e-4"), (1024, "1.5e-4")]:
        extra = ["--init-from", run / "rec_512/best_pitch.pt"] if length == 1024 else []
        launch("src/cli.py", "train", "--data", f"data/bimmuda_long_{length}",
               "--out", run / f"rec_{length}", "--max-len", length, "--lr", lr,
               "--epochs", 150, "--batch", 32, "--width", 192, "--layers", 4,
               "--heads", 4, "--pitch-weight", 4, "--transpose", "--arch", "hybrid",
               "--reweight", "m02", "--seed", 2026, "--device", "cuda", *extra)


def inspect_stage(run, length):
    folder = run / f"rec_{length}"
    cfg = read(folder / "config.json")
    history = read(folder / "history.json")
    choice = read(folder / "selection_pitch.json")
    if (len(history) != cfg["epochs"] or cfg["max_len"] != length
            or [h["epoch"] for h in history] != list(range(1, 151))):
        raise ValueError(f"Incomplete run at length {length}")
    if length == 1024 and Path(cfg["init_from"]).resolve() != (run / "rec_512/best_pitch.pt").resolve():
        raise ValueError("Unexpected warm start")
    fields = ("train_loss", "val_loss", "val_pitch_low", "val_pitch_mid", "val_pitch_high")
    values = np.array([[h[k] for k in fields] for h in history], dtype=float)
    score = values[:, 2:4].mean(axis=1)
    k = choice["epoch"] - 1
    if (not np.isfinite(values).all() or not 0 <= k < len(score)
            or abs(score[k] - choice["score_pitch"]) > 1e-5 or score[k] > score.min() + 1e-5):
        raise ValueError(f"Invalid validation selection at length {length}")
    checkpoint = digest(folder / "best_pitch.pt")
    if checkpoint != digest(folder / "best.pt"):
        raise ValueError("Checkpoint copy mismatch")
    print(length, "selected", k+1, "pitch CE", choice["score_pitch"], checkpoint, flush=True)
    return dict(length=length, checkpoint=checkpoint, epoch=k+1, score=choice["score_pitch"],
                minutes=history[-1]["minutes"], history=history)


def plot(out, stages, rows):
    from melody_figures import Output, style, frame, series, BLUE, GREEN, GREY, GOLD
    dest = Output(out)
    dest.csv("learning", [dict(length=s["length"], selected=int(h["epoch"] == s["epoch"]), **h)
                          for s in stages for h in s["history"]])
    dest.csv("benchmark", rows)
    with style():
        fig = frame("训练    /    BiMMuDa", "从 512 格到 1024 格，模型怎样学会补全旋律？",
                    "上排为加权训练损失。下排为固定验证遮盖下的音高交叉熵，越低越好。虚线标出低、中噪声平均交叉熵最小的一轮。", 7.6)
        for j, s in enumerate(stages):
            x = [h["epoch"] for h in s["history"]]
            for panel, y in enumerate((.54, .15)):
                ax = fig.add_axes([.09 + j*.475, y, .38, .22 if not panel else .27])
                ax.axvline(s["epoch"], color=GREY, ls=":", lw=1.2)
                ax.grid(axis="y", color="#deeaef")
                ax.set_xlim(1, 150)
                ax.set_xticks([1, 30, 60, 90, 120, 150])
                if not panel:
                    ax.set_title(f'{s["length"]} 格    /    选用第 {s["epoch"]} 轮', loc="left", pad=10)
                    ax.plot(x, [h["train_loss"] for h in s["history"]], color=GREEN)
                    ax.set_ylabel("训练损失")
                else:
                    for noise, label, color in [("low", "10%", GREEN), ("mid", "50%", BLUE),
                                                ("high", "90%", GOLD)]:
                        ax.plot(x, [h["val_pitch_"+noise] for h in s["history"]],
                                color=color, label=label)
                    ax.set_xlabel("训练轮次")
                    ax.set_ylabel("验证音高交叉熵")
                    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1))
        dest.save("learning", fig)
        fig = frame("重建    /    1024 格", "遮盖越多，原旋律还能恢复多少？",
                    "仅评价遮盖位置，按窗口汇总计数，每档重复 3 次。OneRepublic 仅有 2 首，作为留出示例单列。")
        for j, (key, title) in enumerate([("pitch_onset_acc", "原起音位置的音高准确率"),
                                            ("note_f1", "音符 F1 · 起音容差一格")]):
            ax = fig.add_axes([.09 + j*.475, .21, .38, .49])
            series(ax, LEVELS)
            ax.set_title(title, loc="left", pad=15)
            ax.set_xlabel("遮盖率")
            for name, label, color in [("test", "测试集", GREEN), ("val", "验证集", BLUE),
                                       ("onerepublic", "OneRepublic", GOLD)]:
                ys = [float(r[key]) for r in rows if r["split"] == name]
                ax.plot(LEVELS, ys, marker="o", color=color, label=label,
                        ls="--" if name == "onerepublic" else "-")
            ax.legend(frameon=False, fontsize=9)
        dest.save("benchmark", fig)


def audit(run, out, stages, files):
    from melody_listen import index
    settings = read(out / "settings.json")
    if settings["checkpoint"] != stages[-1]["checkpoint"] or settings["files"] != files["1024"]:
        raise ValueError("Study model or dataset differs from training")
    with (run / "eval/summary.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for split in ("val", "test", "onerepublic"):
        with (out / split / "predictions/pooled_window_counts.csv").open(encoding="utf-8-sig") as f:
            counts = list(csv.DictReader(f))
        summary = [r for r in rows if r["split"] == split]
        if tuple(float(r["level"]) for r in summary) != LEVELS:
            raise ValueError("Incomplete benchmark")
        for r in summary:
            group = [c for c in counts if float(c["level"]) == float(r["level"])]
            if {c["repeat"] for c in group} != {"0", "1", "2"} or len(group) != 3:
                raise ValueError("Unexpected repeats")
            for key, num, den in [("pitch_onset_acc", "pitch_correct", "pitch_total"),
                                  ("token_acc", "token_correct", "hidden")]:
                actual = sum(int(c[num]) for c in group) / sum(int(c[den]) for c in group)
                if abs(actual - float(r[key])) > 1e-10:
                    raise ValueError(f"Mismatch {split} {r['level']} {key}: {actual} vs {r[key]}")
    from melody_long import export
    plot(out, stages, rows)
    export(out)
    index(out, read(out / "inventory.json"), settings)
    print("Both evaluators agree on all pooled pitch and token scores.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--train", action="store_true", help="Train in a new directory first")
    p.add_argument("--check-data", action="store_true")
    p.add_argument("--study", type=Path, help="Cross-check an existing study and attach figures")
    args = p.parse_args()
    files = check_data()
    if args.check_data:
        return
    run = args.run
    if args.train:
        fit(run, files)
    if (run / "inputs.json").exists() and read(run / "inputs.json") != files:
        raise ValueError("Changed dataset")
    stages = [inspect_stage(run, n) for n in (512, 1024)]
    if args.study:
        audit(run, args.study, stages, files)
    else:
        if (run / "eval").exists():
            raise FileExistsError(run / "eval")
        launch("src/long_eval.py", "--data", "data/bimmuda_long_1024",
               "--model", run / "rec_1024", "--out", run / "eval", "--device", "cuda",
               "--splits", "test", "val", "onerepublic", "--sampler", "oneshot",
               "--levels", *LEVELS, "--repeats", 3, "--seed", 2026)


if __name__ == "__main__":
    main()
