"""Aggregate window-length comparison: data size, reconstruction, generation, real reference."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = [64, 128, 256, 512, 1024]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def load_eval(L):
    cand = ROOT / ("runs/long_eval_final/summary.json" if L == 1024
                   else f"runs/long_rec_{L}_eval/summary.json")
    if not cand.exists():
        return None
    return json.loads(cand.read_text())


def load_gen(L):
    d = ROOT / ("artifacts/long_gen_final" if L == 1024 else f"artifacts/gen_win_{L}")
    gj, ps = d / "generation.json", d / "long_per_sample.json"
    if not gj.exists():
        return None
    g = json.loads(gj.read_text())
    per = json.loads(ps.read_text()) if ps.exists() else []
    return g, per


def main():
    real = json.loads((ROOT / "runs/long_compare_real2/compare.json").read_text())["real"]
    rows = []
    for L in LENGTHS:
        stats = json.loads((ROOT / f"data/bimmuda_long_{L}/stats.json").read_text())
        row = {"L": L, "seconds": L / 8.0,
               "train_windows": stats["windows"]["train"],
               "test_windows": stats["windows"]["test"],
               "val_windows": stats["windows"]["val"],
               "train_songs": stats["songs"]["train"]}
        ev = load_eval(L)
        if ev:
            for split in ("val", "test"):
                for lev in ("0.1", "0.5", "0.9"):
                    m = ev.get(split, {}).get(lev)
                    if not m:
                        continue
                    tag = f"{split}_{int(float(lev)*100)}"
                    row[f"{tag}_pitch"] = m.get("pitch_onset_acc")
                    row[f"{tag}_token"] = m.get("token_acc")
                    row[f"{tag}_f1"] = m.get("note_f1")
                    if split == "test":
                        row[f"{tag}_struct"] = m.get("struct_corr")
                        row[f"{tag}_dup"] = m.get("dup_ratio_pred")
        gen = load_gen(L)
        if gen:
            g, per = gen
            m, lg = g["metrics"], g["long"]
            row.update({
                "gen_density": m.get("density"),
                "gen_rest": m.get("rest_fraction"),
                "gen_span": m.get("pitch_span"),
                "gen_stepwise": m.get("stepwise_ratio"),
                "gen_interval": m.get("mean_abs_interval"),
                "gen_offdiag": lg.get("offdiag_mean"),
                "gen_dup_ratio": mean([p.get("duplicate_ratio") for p in per]),
                "gen_dup_bars": lg.get("exact_duplicate_bars"),
                "gen_motif4": mean([p.get("motif4_repetition") for p in per]),
                "gen_rhythm": mean([p.get("motif4_rhythm_repetition") for p in per]),
                "gen_key_share": lg.get("key_mode_share"),
                "gen_nn": m.get("nearest_train_jaccard"),
            })
        r = real.get(str(L))
        if r:
            row.update({
                "real_density": r.get("density"),
                "real_rest": r.get("rest_fraction"),
                "real_span": r.get("pitch_span"),
                "real_stepwise": r.get("stepwise_ratio"),
                "real_interval": r.get("mean_abs_interval"),
                "real_offdiag": r.get("offdiag_mean"),
                "real_dup_ratio": r.get("duplicate_ratio"),
                "real_dup_bars": r.get("exact_duplicate_bars"),
                "real_motif4": r.get("motif4_repetition"),
                "real_rhythm": r.get("motif4_rhythm_repetition"),
                "real_key_share": r.get("key_mode_share"),
            })
        rows.append(row)

    out = ROOT / "runs/window_length_compare.json"
    out.write_text(json.dumps(rows, indent=1))
    lines = ["# Window-length comparison (test/val, one-shot; generation temp1 top-k20)",
             "",
             "| L | sec@120 | train win | test 10% pitch | test 10% token | test 10% F1 | test 50% pitch | test 90% pitch | test 10% struct |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda k: "-" if r.get(k) is None else f"{r[k]:.3f}"
        lines.append(f"| {r['L']} | {r['seconds']:.0f} | {r['train_windows']} | {f('test_10_pitch')} | "
                     f"{f('test_10_token')} | {f('test_10_f1')} | {f('test_50_pitch')} | "
                     f"{f('test_90_pitch')} | {f('test_10_struct')} |")
    lines += ["", "| L | gen density / real | gen rest / real | gen offdiag / real | gen exact-dup / real | gen rhythm-motif / real |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda k: "-" if r.get(k) is None else f"{r[k]:.3f}"
        lines.append(f"| {r['L']} | {f('gen_density')} / {f('real_density')} | {f('gen_rest')} / {f('real_rest')} | "
                     f"{f('gen_offdiag')} / {f('real_offdiag')} | {f('gen_dup_ratio')} / {f('real_dup_ratio')} | "
                     f"{f('gen_rhythm')} / {f('real_rhythm')} |")
    (ROOT / "runs/window_length_compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
