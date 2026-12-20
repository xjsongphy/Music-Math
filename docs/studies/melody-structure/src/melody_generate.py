"""Generate a fixed, unfiltered seed panel with the two personal checkpoints."""
from pathlib import Path
import argparse
import json
import time

import numpy as np

from data import load_windows
from melody_study import digest, save_json, save_csv
from metrics import interval_grams, nearest_interval_match
from representation import repair_holds, PAD, MASK, REST, PITCH_BASE

ROOT = Path("artifacts/melody_structure")
STUDY = ROOT / "personal_01"
RUN = Path("runs/personal_01")
DATA = Path("data/bimmuda_long_1024")
SEEDS = tuple(range(2026000, 2026032))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def canonical(x):
    """Preserve raw arrays separately. Render illegal special tokens as rests."""
    x = np.asarray(x)
    if x.shape != (1024,) or x.min() < 0 or x.max() > 88:
        raise ValueError("Bad melody tokens")
    special = (x == PAD) | (x == MASK)
    y, bad = repair_holds(np.where(special, REST, x))
    return y, dict(special=int(special.sum()), orphan_holds=int(bad))


def check_models(run, study):
    rec = run / "rec_1024/best_pitch.pt"
    gen = run / "gen_1024"
    cfg = read(gen / "config.json")
    hist = read(gen / "history.json")
    choice = read(gen / "selection_token.json")
    ref = read(study / "settings.json")
    if (cfg["reweight"] != "mix" or cfg["pitch_weight"] != 0 or cfg["device"] != "cuda"
            or Path(cfg["init_from"]).resolve() != rec.resolve()
            or digest(rec) != ref["checkpoint"] or ref["mode"] != "oneshot"):
        raise ValueError("Check warm start and reference reconstruction")
    if [h["epoch"] for h in hist] != list(range(1, 251)):
        raise ValueError("Incomplete training")
    scores = np.array([(r["val_low"] + r["val_mid"]) / 2 for r in hist])
    best = scores[choice["epoch"] - 1]
    if (not np.isfinite(scores).all() or best > scores.min() + 1e-5
            or abs(choice["score_token"] - best) > 1e-5):
        raise ValueError("Wrong token checkpoint selection")
    if {k: digest(DATA / k) for k in ref["files"]} != ref["files"]:
        raise ValueError("Changed dataset")
    return cfg, choice, hist, {"generated": gen / "best_token.pt", "control": rec}


def panel(model, seeds, torch, generate_batch, mode="confidence_sample"):
    raw = []
    for i, seed in enumerate(seeds):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        x = generate_batch(model, 1, 1024, 128, generator=rng, temperature=1.,
                           top_k=20, mode=mode, device="cuda")
        raw.append(x[0])
        if (i + 1) % 8 == 0:
            print("sampled", i+1, "through seed", seed, flush=True)
    return np.stack(raw)


def sample(out, run, study):
    import torch
    from diffusion import generate_batch, load_model
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    cfg, choice, hist, paths = check_models(run, study)
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(train=cfg, selection=choice, minutes=hist[-1]["minutes"],
                run=str(run), reference=str(study), device=torch.cuda.get_device_name(),
                seed=list(SEEDS), sampler="confidence_sample", temperature=1, top_k=20,
                length=1024, steps=128, filter="none", files=read(study / "settings.json")["files"],
                checkpoint={k: digest(p) for k,p in paths.items()}, archives={})
    save_json(out / "generation.json", meta)
    save_csv(out / "history.csv", hist)
    train = np.stack(load_windows(DATA, "train")[0])
    training = {row.tobytes() for row in train.astype(np.uint8)}
    grams = [set(interval_grams(t)) for t in train]
    stats = []
    for name, path in paths.items():
        print("Sampling", name, path, flush=True)
        model, spec = load_model(path, "cuda")
        if spec["max_len"] != 1024 or spec["steps"] != 128:
            raise ValueError("Unexpected model shape")
        start = time.perf_counter()
        raw = panel(model, SEEDS, torch, generate_batch)
        del model
        cleaned, seen = [], set()
        for seed, x in zip(SEEDS, raw):
            y, counts = canonical(x)
            cleaned.append(y)
            on = y[y >= PITCH_BASE]
            stats.append(dict(panel=name, seed=seed, **counts, notes=len(on), density=len(on)/256,
                              rests=float(np.mean(y == REST)), empty=int(not len(on)),
                              distinct_pitch=len(np.unique(on)), duplicate=int(y.tobytes() in seen),
                              train_match=int(y.tobytes() in training),
                              nearest6=nearest_interval_match(y, grams)))
            seen.add(y.tobytes())
        archive = out / (name + ".npz")
        np.savez_compressed(archive, tokens=np.stack(cleaned), raw=raw, seeds=SEEDS)
        meta["archives"][name] = dict(sha256=digest(archive), seconds=time.perf_counter()-start)
        save_json(out / "generation.json", meta)
        save_csv(out / "sample_audit.csv", stats)
    print("Saved all 32 generated and 32 control windows", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--study", type=Path, default=STUDY)
    p.add_argument("--stage", choices=("sample", "compare", "export", "verify", "all"), default="all")
    args = p.parse_args()
    if args.stage in ("sample", "all"):
        sample(args.out, args.run, args.study)
    if args.stage in ("compare", "all"):
        from melody_groups import compare
        compare(args.out)
    if args.stage in ("export", "all"):
        from melody_gallery import export
        export(args.out)
    if args.stage in ("verify", "all"):
        from melody_gallery import verify
        verify(args.out)


if __name__ == "__main__":
    main()
