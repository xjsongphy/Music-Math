"""Command-line entry points for the melody perturbation and reconstruction study."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from corpus import (FORMATS, GRID, MAX_TICKS, REST, encode, load_corpus, logline, new_directory,
                    pieces_from_bytes, prepare, read_bytes)
from models import Counts, METHODS, STEPS, fit_diffusion, load_model
from outputs import export


def rng_for(seed, *keys):
    key = json.dumps([seed, *keys], ensure_ascii=False).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


def fingerprint(path):
    h = hashlib.sha256()
    with (Path(path) / "windows.jsonl").open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def train(args):
    meta = json.loads((args.data / "dataset.json").read_text(encoding="utf8"))
    samples = [np.asarray(row["events"], dtype=np.uint8) for row in load_corpus(args.data, "train")]
    if not samples:
        raise ValueError("empty training split")
    with new_directory(args.out) as out:
        methods = list(dict.fromkeys(args.methods))
        config = dict(window=meta["window"], steps=STEPS, grid=GRID, max_ticks=MAX_TICKS,
                      methods=methods, seed=args.seed, epochs=args.epochs, batch=args.batch,
                      corpus_sha256=fingerprint(args.data))
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
        if {"iid", "markov"}.intersection(methods):
            Counts.fit(samples, out / "counts.npz")
        if "diffusion" in methods:
            val = [np.asarray(row["events"], dtype=np.uint8) for row in load_corpus(args.data, "val")]
            fit_diffusion(samples, val, out, meta["window"], args.epochs, args.batch, args.seed, args.device)


def model_info(args):
    info = json.loads((args.model / "config.json").read_text(encoding="utf8"))
    if (info["steps"], info["grid"], info["max_ticks"]) != (STEPS, GRID, MAX_TICKS):
        raise ValueError("model representation differs from current code")
    return info


def corrupt(clean, mask):
    observed = clean.copy()
    observed[mask] = 0        # placeholder, always interpreted with the separate Boolean mask
    return observed


def save_case(out, original, mask, observed, prediction, bpm):
    if original is not None:
        export(out, "original", original, bpm)
        # Listening proxy only: silence at missing sites, retaining their reference durations.
        preview = original.copy()
        preview[mask, 0] = REST
        export(out, "noisy_preview", preview, bpm)
    export(out, "prediction", prediction, bpm)
    with (out / "observation.json").open("w", encoding="utf8") as handle:
        json.dump([None if hidden else pair.tolist() for pair, hidden in zip(observed, mask)], handle)


def step_for(level):
    return round(level * STEPS)


def load_input(args):
    ext = args.input.suffix.lower()
    if ext == ".json":
        data = json.loads(read_bytes(args.input, None).decode("utf-8-sig"))
        if isinstance(data, dict):
            if args.piece != str(data.get("song", "1")):
                raise ValueError(f"piece {args.piece} missing from input")
            data = data.get("events")
        if not isinstance(data, list) or not data:
            raise ValueError("input JSON must be a nonempty list of events or null")
        for item in data:
            if item is None:
                continue
            if (not isinstance(item, list) or len(item) != 2 or any(type(x) is not int for x in item)
                    or not 0 <= item[0] <= REST or not 1 <= item[1] <= MAX_TICKS):
                raise ValueError(f"bad [pitch, duration_ticks] pair: {item}")
        mask = np.array([x is None for x in data])
        return np.array([[0, 1] if x is None else x for x in data]), mask
    if ext not in FORMATS:
        raise ValueError(f"unsupported score format: {ext}")
    for local, parts, error in pieces_from_bytes(read_bytes(args.input, None), ext):
        if local == args.piece:
            if error:
                raise ValueError(error)
            encoded, _ = encode(parts, args.polyphony)
            return np.frombuffer(encoded, dtype=np.uint8).reshape(-1, 2).astype(int), None
    raise ValueError(f"piece {args.piece} missing from input")


def infer(args):
    info = model_info(args)
    model = load_model(args.model, args.method, args.device)
    window = info["window"]
    if args.command == "generate":
        if args.length > window:
            raise ValueError(f"generation length exceeds model window {window}")
        mask = np.ones(args.length, dtype=bool)
        observed = np.zeros((args.length, 2), dtype=int)
        original, step = None, STEPS
    else:
        seq, explicit = load_input(args)
        if explicit is not None and explicit.any():
            if args.level is not None:
                raise ValueError("omit --level for input containing explicit nulls")
            mask, original = explicit, None
            step = max(1, step_for(float(mask.mean())))
        else:
            original = seq
            step = step_for(0.5 if args.level is None else args.level)
            mask = rng_for(args.seed, "mask").random(len(seq)) < step / STEPS
        observed = corrupt(seq, mask)
    restored = []
    for i in range(0, len(mask), window):
        cut = slice(i, i + window)
        restored.append(model.restore(observed[cut], mask[cut], step, rng_for(args.seed, "infer", i)))
    with new_directory(args.out) as out:
        save_case(out, original, mask, observed, np.concatenate(restored), args.bpm)
        (out / "settings.json").write_text(json.dumps(dict(method=args.method, seed=args.seed, step=step,
            fraction_masked=float(mask.mean()), window=window, bpm=args.bpm)), encoding="utf8")


def measures(clean, pred, mask):
    pitch, duration = clean.T
    restored, reconstructed_duration = pred.T
    # Align by event index. A missing predicted note on a true contour edge counts as wrong.
    true_edges = (pitch[:-1] != REST) & (pitch[1:] != REST)
    pred_edges = (restored[:-1] != REST) & (restored[1:] != REST)
    affected = true_edges & (mask[:-1] | mask[1:])
    direction = np.sign(np.diff(pitch))
    new_dir = np.sign(np.diff(restored))
    result = Counter(events=len(mask), hidden=int(mask.sum()),
                     pitch_hits=int(((pitch == restored) & mask).sum()),
                     duration_hits=int(((duration == reconstructed_duration) & mask).sum()),
                     event_hits=int(((pred == clean).all(axis=1) & mask).sum()),
                     changed_visible=int(((pred != clean).any(axis=1) & ~mask).sum()),
                     affected_edges=int(affected.sum()),
                     contour_hits=int((affected & pred_edges & (direction == new_dir)).sum()))
    for key, d, eligible in (("true", direction, true_edges), ("pred", new_dir, pred_edges)):
        for label, value in (("down", -1), ("flat", 0), ("up", 1)):
            result[f"{key}_{label}"] = int(((d == value) & eligible).sum())
    return result


def ratio(a, b):
    return a / b if b else None


def summary(counts):
    report = dict(counts)
    for label in ("pitch", "duration", "event"):
        report[f"{label}_accuracy_masked"] = ratio(counts[f"{label}_hits"], counts["hidden"])
    report["contour_accuracy_affected"] = ratio(counts["contour_hits"], counts["affected_edges"])
    report["realized_noise"] = ratio(counts["hidden"], counts["events"])
    for key in ("true", "pred"):
        total = sum(counts[f"{key}_{d}"] for d in ("down", "flat", "up"))
        for d in ("down", "flat", "up"):
            report[f"{key}_{d}_share"] = ratio(counts[f"{key}_{d}"], total)
    return report


def evaluate(args):
    info = model_info(args)
    if fingerprint(args.data) != info["corpus_sha256"]:
        raise ValueError("test corpus differs from the saved train/val/test partition")
    methods = list(dict.fromkeys(args.methods or info["methods"]))
    models = {name: load_model(args.model, name, args.device) for name in methods}
    steps = sorted({step_for(level) for level in args.levels})
    totals = defaultdict(Counter)
    piece_totals = defaultdict(Counter)
    rows = pieces = 0
    last_piece = None
    with new_directory(args.out) as out:
        with (out / "per_window.jsonl").open("w", encoding="utf8") as detail:
            for row in load_corpus(args.data, "test"):
                clean = np.asarray(row["events"], dtype=int)
                if row["piece"] != last_piece:
                    if args.limit_pieces and pieces >= args.limit_pieces:
                        break
                    pieces += 1
                    last_piece = row["piece"]
                for rep in range(args.repeats):
                    key = (row["piece"], row["offset"], rep)
                    thresholds = rng_for(args.seed, "mask", *key).random(len(clean))
                    for step in steps:
                        mask = thresholds < step / STEPS
                        observed = corrupt(clean, mask)
                        for method, model in models.items():
                            rng = rng_for(args.seed, "prediction", method, step, *key)
                            pred = model.restore(observed, mask, step, rng)
                            scores = measures(clean, pred, mask)
                            if scores["changed_visible"]:
                                raise RuntimeError("visible event changed during restoration")
                            totals[method, step].update(scores)
                            piece_totals[row["piece"], method, step].update(scores)
                            logline(detail, method=method, step=step, repeat=rep, piece=row["piece"],
                                    group=row["group"], offset=row["offset"], **scores)
                            if rows < args.examples and rep == 0:
                                case = out / "examples" / str(rows) / f"step{step:02d}" / method
                                save_case(case, clean, mask, observed, pred, args.bpm)
                rows += 1
        if not rows:
            raise ValueError("empty test split; prepare at least three distinct piece groups")
        with (out / "per_piece.jsonl").open("w", encoding="utf8") as handle:
            for (piece, method, step), counts in piece_totals.items():
                logline(handle, piece=piece, method=method, step=step, **summary(counts))
        with (out / "summary.csv").open("w", encoding="utf8", newline="") as handle:
            records = [dict(method=m, step=t, noise=t / STEPS, **summary(counts))
                       for (m, t), counts in sorted(totals.items())]
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        settings = dict(seed=args.seed, repeats=args.repeats, levels_requested=args.levels, steps=steps,
                        methods=methods, pieces=pieces, windows=rows, examples=args.examples,
                        bpm=args.bpm, corpus_sha256=info["corpus_sha256"])
        (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf8")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("requires a positive integer")
    return value


def level(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("requires a probability in [0, 1]")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--input", required=True, type=Path)
    prep.add_argument("--window", type=positive, default=96)
    prep.add_argument("--groups", type=Path, help="optional TSV columns piece,group")
    fit = subs.add_parser("train")
    ev = subs.add_parser("evaluate")
    gen = subs.add_parser("generate")
    rec = subs.add_parser("reconstruct")
    for sub in (prep, rec):
        sub.add_argument("--polyphony", choices=("project", "skip"), default="skip")
    for sub in (prep, fit, ev, gen, rec):
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=2026)
        if sub != prep:
            sub.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    for sub in (ev, gen, rec):
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--bpm", type=positive, default=96)
    for sub in (gen, rec):
        sub.add_argument("--method", choices=METHODS, default="diffusion")
    for sub in (ev, fit):
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS if sub == fit else None)
    fit.add_argument("--epochs", type=positive, default=20)
    fit.add_argument("--batch", type=positive, default=32)
    ev.add_argument("--levels", type=level, nargs="+", default=[0, 0.25, 0.5, 0.75, 1])
    ev.add_argument("--repeats", type=positive, default=3)
    ev.add_argument("--examples", type=int, default=1, help="number of windows to export for listening")
    ev.add_argument("--limit-pieces", type=positive, help="evaluate only first N test pieces in dataset order")
    gen.add_argument("--length", type=positive, default=48)
    rec.add_argument("--input", type=Path, required=True)
    rec.add_argument("--piece", default="1", help="local ID for a multi-tune input")
    rec.add_argument("--level", type=level)
    args = parser.parse_args()
    if getattr(args, "examples", 0) < 0:
        parser.error("--examples must be nonnegative")
    if args.command == "prepare":
        prepare(args.input, args.out, args.window, args.seed, args.polyphony, args.groups)
    elif args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()

