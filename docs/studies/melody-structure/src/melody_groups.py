"""Common structure measurements, with songs or generation seeds as sampling units."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import melody_analysis as ma
from melody_generate import DATA, SEEDS, canonical, read, check_models
from melody_study import digest, save_csv, save_json
from data import load_windows

LEVELS = (10, 25, 50, 75, 90)
ORDER = ("real", *("rec"+str(k) for k in LEVELS), "gen", "control")
LENGTH = 60*16
PHASES = tuple(f"phase{k:02d}" for k in range(16))
METRICS = ("exact4", "rhythm4", "near4", "near4_k4", "active4", "candidates",
           "extrema", "peak", "valley", "flat", "slope", "jump", "density", "silence",
           "offbeat", "sustain", "phase_entropy", *PHASES)


def avg(values):
    x = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def div(a, b):
    return float(a / b) if b else None


def phrases(x):
    """One target per bar. Compare only earlier, non-overlapping active four-bar blocks."""
    chunks = []
    for start in range(0, len(x)-63, 16):
        z = x[start:start+64]
        onset = z >= 4
        if onset.reshape(4, 16).any(axis=1).all():
            bitset = int.from_bytes(np.packbits(onset).tobytes(), "big")
            chunks.append((start, z.tobytes(), bitset))
    targets = []
    for start, z, bits in chunks:
        pool = [(k, y, b) for k,y,b in chunks if k+64 <= start]
        if not pool:
            continue
        js = [(bits & b).bit_count() / (bits | b).bit_count() for k,y,b in pool]
        hit = [k for k,y,b in pool if y == z]
        targets.append(dict(bar=start//16+1, candidates=len(pool), exact4=int(bool(hit)),
                            rhythm4=int(max(js) == 1.), near4=max(js),
                            near4_k4=max(js[-4:]) if len(js) >= 4 else None,
                            ref=(hit[0] if hit else pool[int(np.argmax(js))][0])//16+1))
    return len(chunks), targets


def measure(x):
    """Do not count silence-only matches. Undefined conditional metrics stay missing."""
    if x.shape != (LENGTH,) or not np.isin(x, [0, 1, *range(4, 89)]).all():
        raise ValueError("Need exactly 60 valid, aligned bars")
    n, targets = phrases(x)
    stats = {k: avg(t[k] for t in targets)
             for k in ("exact4", "rhythm4", "near4", "near4_k4", "candidates")}
    ts = ma.turns(x)
    counts = Counter(t["kind"] for t in ts)
    pivots = [t for t in ts if t["kind"] in ("peak", "valley")]
    onsets = x >= 4
    loc = np.flatnonzero(onsets)
    eligible = loc[(loc % 4 != 0) & (loc < len(x)-4)]
    held = ma.syncopations(x, x, np.zeros(len(x), bool), 0)
    profile = onsets.reshape(-1, 16).mean(axis=0)
    p = profile[profile > 0]
    p = p / p.sum() if len(p) else p
    stats.update(dict(zip(PHASES, profile.tolist())))
    stats.update(active4=n/57, blocks=n, targets=len(targets),
                 targets_k4=sum(t["candidates"] >= 4 for t in targets),
                 triples=len(ts), pivots=len(pivots), extrema=div(len(pivots), len(ts)),
                 peak=div(counts["peak"],len(ts)), valley=div(counts["valley"],len(ts)),
                 flat=div(counts["flat"],len(ts)), slope=div(counts["up"]+counts["down"],len(ts)),
                 jump=avg((abs(t["d1"])+abs(t["d2"]))/2 for t in pivots),
                 notes=len(loc), density=len(loc)/240, silence=float(np.mean(x==1)),
                 offbeat=div(int((loc%4 != 0).sum()),len(loc)),
                 sustain=div(len(held),len(eligible)), offbeat_n=len(eligible), held_n=len(held),
                 phase_entropy=float(-np.dot(p,np.log2(p))) if len(p) else None)
    return stats, targets


def bootstrap(a, b=None):
    """Independent second population if supplied. Paired comparisons pass differences."""
    if not len(a) or (b is not None and not len(b)):
        return None, None, None
    mean = float(np.mean(a) - (np.mean(b) if b is not None else 0.))
    if len(a) < 5 or (b is not None and len(b) < 5):
        return None, None, None
    rng = np.random.default_rng(2026)
    draws = rng.choice(a, (2000,len(a))).mean(1)
    if b is not None:
        draws -= rng.choice(b, (2000,len(b))).mean(1)
    lo, hi = np.quantile(draws, [.025,.975])
    return mean, float(lo), float(hi)


def summarize(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["group"],row["id"]].append(row)
    units, summary, contrasts = [], [], []
    for (group, key), rows in grouped.items():
        reps = 3 if group.startswith("rec") else 1
        if sorted(r["rep"] for r in rows) != list(range(reps)):
            raise ValueError("Missing or duplicate repeats")
        unit = dict(group=group, id=key, title=rows[0]["title"])
        for metric in METRICS:
            v = [r[metric] for r in rows if r[metric] is not None]
            unit[metric] = avg(v)
            unit[metric+"_n"] = len(v)
        units.append(unit)
    for metric in METRICS:
        by_group = {}
        for group in ORDER:
            d = {r["id"]:r[metric] for r in units if r["group"]==group and r[metric] is not None}
            by_group[group] = d
            mean, lo, hi = bootstrap(list(d.values()))
            summary.append(dict(group=group, metric=metric, n=len(d), mean=mean, lo=lo, hi=hi))
        comparisons = [(g,"real",True) for g in ORDER if g.startswith("rec")]
        comparisons += [("gen",g,False) for g in ORDER if g=="real" or g.startswith("rec")]
        comparisons += [("gen","control",True)]
        for a,b,paired in comparisons:
            left, right = by_group[a], by_group[b]
            if paired:
                ids = sorted(left.keys() & right.keys())
                mean,lo,hi = bootstrap([left[i]-right[i] for i in ids])
                na = nb = len(ids)
            else:
                mean,lo,hi = bootstrap(list(left.values()),list(right.values()))
                na, nb = len(left), len(right)
            contrasts.append(dict(metric=metric, left=a, right=b, paired=paired,
                                  n_left=na, n_right=nb, difference=mean,lo=lo,hi=hi))
    return units,summary,contrasts


def sources(out):
    info = read(out / "generation.json")
    study = Path(info["reference"])
    sub = study / "test"
    m = read(sub / "windows.json")
    dataset, labels = load_windows(DATA, "test")
    if [r["window_id"] for r in m] != [r["window_id"] for r in labels]:
        raise ValueError("Window order mismatch")
    ix = [i for i,row in enumerate(m) if row["start"] == 0]
    if len(ix) != 21 or len({m[i]["song"] for i in ix}) != 21:
        raise ValueError("Expected one initial window for each test song")
    for i in ix:
        row = m[i]
        yield "real", row["song"], row["title"], 0, row["downbeat"], dataset[i]
    with np.load(sub / "ordinary_masks.npz") as masks:
        hidden = masks["hidden"]
    for j,level in enumerate(LEVELS):
        for rep in range(3):
            with np.load(sub / "predictions" / f"level{level}_{rep}.npz") as a:
                x,y,h = a["clean"],a["pred"],a["hidden"]
            if (not np.array_equal(x,dataset) or not np.array_equal(h,hidden[3*j+rep])
                    or not np.array_equal(x[~h],y[~h])):
                raise ValueError("Mismatch in cached reconstruction")
            for i in ix:
                row = m[i]
                yield "rec"+str(level), row["song"], row["title"], rep, row["downbeat"], y[i]
    for archive, name in [("generated","gen"),("control","control")]:
        path = out / (archive+".npz")
        if digest(path) != info["archives"][archive]["sha256"]:
            raise ValueError("Archive changed")
        with np.load(path) as data:
            if tuple(data["seeds"]) != SEEDS or data["raw"].shape != (32,1024):
                raise ValueError("Unexpected sampling panel")
            for seed,raw,fixed in zip(SEEDS,data["raw"],data["tokens"]):
                if not np.array_equal(canonical(raw)[0],fixed):
                    raise ValueError("Inconsistent repair")
                yield name, str(seed), str(seed), 0, 0, raw


def compare(out):
    from melody_generation_plots import draw
    info = read(out / "generation.json")
    cfg, choice, hist, paths = check_models(Path(info["run"]), Path(info["reference"]))
    if (info["checkpoint"] != {k:digest(p) for k,p in paths.items()}
            or cfg != info["train"] or choice != info["selection"]):
        raise ValueError("Provenance mismatch")
    records, excerpts, locations, tokens = [],[],[],[]
    for group,key,title,rep,start,raw in sources(out):
        if start is None or not 0 <= start <= 64:
            raise ValueError("Cannot align 60 full bars")
        y, repairs = canonical(raw)
        x = y[start:start+LENGTH]
        stats,targets = measure(x)
        base = dict(group=group,id=key,title=title,rep=rep,offset=start,index=len(tokens))
        records.append(dict(**base,**repairs,**stats))
        tokens.append(x)
        locations.extend(dict(**base,**t) for t in targets)
        if rep==0 and group in ("real","rec50","gen"):
            excerpts.append(base)
    units,summary,contrasts = summarize(records)
    if len(records)!=400 or len(units)!=190:
        raise ValueError("Check missing seeds or repeated windows")
    save_csv(out/"measurements.csv",records)
    save_csv(out/"motif_sites.csv",locations)
    save_csv(out/"units.csv",units)
    save_csv(out/"summary.csv",summary)
    save_csv(out/"contrasts.csv",contrasts)
    save_json(out/"excerpt_rows.json",excerpts)
    np.savez_compressed(out/"aligned.npz",tokens=np.stack(tokens))
    draw(out,summary,hist,choice["epoch"])
    print("Compared",len(records),"windows,",len(units),"group units, 60 bars each",flush=True)
