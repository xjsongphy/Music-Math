"""Event-based melody representation: one token per onset (or rest) + duration.

An event is ``(pitch, duration)``:
    pitch    0..84  -> MIDI 24..108 (same range as the grid representation)
             85     -> REST (silence gap between sounding notes / at edges)
    duration 1..64  -> length in 16th-note ticks (4 ticks = one quarter note)

Runtime tokens used by the diffusion model (not stored in the dataset, except
as padding):
    MASK = 86  absorbing state
    PAD  = 87  unused slots of a short final window

The dataset is built from the *same* BiMMuDa 4/4 section MIDI files and the
*same* frozen song-level splits as ``research/data/bimmuda_4_4`` (read from
``songs.csv``), so songs/splits are identical to the grid dataset.

Windows hold 64 events with a stride of 32 events.  Sections shorter than 64
events yield one window padded with PAD (padding is masked out of the loss and
of all metrics).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# ---- reuse the frozen grid pipeline (read_notes / quantized_notes / metadata)
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from data import melody_table, quantized_notes, song_table  # noqa: E402

GRID = 4                     # 16th notes per quarter note
PITCH_MIN, PITCH_MAX = 24, 108
N_PITCH = PITCH_MAX - PITCH_MIN + 1   # 85
REST = N_PITCH                         # 85
MASK = N_PITCH + 1                     # 86
PAD = N_PITCH + 2                      # 87
VOCAB_IN = N_PITCH + 3                 # 88 input classes (incl MASK/PAD)
N_OUT = N_PITCH + 1                    # 86 output classes (pitch + REST)
MAX_DUR = 64
WINDOW = 64
STRIDE = 32
MIN_WINDOW_EVENTS = 16


def pitch_token(pitch: int) -> int:
    return int(pitch) - PITCH_MIN


def token_pitch(token) -> int:
    return int(token) + PITCH_MIN


def is_note(token) -> bool:
    return 0 <= int(token) < N_PITCH


# ---------------------------------------------------------------- encode/decode
def _rest_chunks(gap: int, max_dur: int = MAX_DUR) -> list[int]:
    """Split a silence into <=max_dur rest events (canonical, order matters)."""
    out = []
    while gap > 0:
        take = min(gap, max_dur)
        out.append(take)
        gap -= take
    return out


def encode_events(notes, total_ticks: int, max_dur: int = MAX_DUR):
    """Encode ``(start, duration, pitch)`` notes (quarter notes) into events.

    Monophonic: an overlapping note is trimmed to the previous note's end; a
    note that vanishes entirely under that trim is dropped.  Leading, internal
    and trailing silences become REST events (chunked to <= max_dur ticks).
    Returns (pitch uint8[], duration uint8[], audit dict).
    """
    audit = Counter()
    items = []
    for start, dur, pitch in notes:
        if not (PITCH_MIN <= int(pitch) <= PITCH_MAX):
            audit["pitch_out_of_range"] += 1
            continue
        s = int(round(start * GRID))
        d = max(1, int(round(dur * GRID)))
        if s < 0:
            audit["negative_start"] += 1
            continue
        items.append((s, s + d, int(pitch)))
    items.sort()

    pitches: list[int] = []
    durs: list[int] = []
    cursor = 0
    for s, e, pitch in items:
        if s < cursor:                        # overlap with previous note
            s = cursor
            audit["overlap_trimmed"] += 1
        if e <= s:
            audit["overlap_dropped"] += 1
            continue
        d = e - s
        if d > max_dur:
            audit["duration_capped"] += 1
            d = max_dur
        if s > cursor:
            for chunk in _rest_chunks(s - cursor, max_dur):
                pitches.append(REST)
                durs.append(chunk)
                audit["rest_events"] += 1
        pitches.append(pitch_token(pitch))
        durs.append(d)
        audit["note_events"] += 1
        cursor = s + d
    total_ticks = int(max(total_ticks, cursor))
    if total_ticks > cursor:
        for chunk in _rest_chunks(total_ticks - cursor, max_dur):
            pitches.append(REST)
            durs.append(chunk)
            audit["rest_events"] += 1
            audit["trailing_rest_events"] += 1
    audit["total_ticks"] = total_ticks
    return np.asarray(pitches, dtype=np.uint8), np.asarray(durs, dtype=np.uint8), dict(audit)


def decode_events(pitches, durs):
    """Decode events back to ``(start_tick, duration_ticks, pitch)`` notes.

    Consecutive REST events collapse into a single silence.  MASK/PAD slots are
    skipped.  Returns (notes, audit): notes keep 16th-tick units.
    """
    audit = Counter()
    notes = []
    t = 0
    for p, d in zip(pitches, durs):
        p, d = int(p), int(d)
        if p == PAD:
            audit["pads_skipped"] += 1
            continue
        if p == MASK:
            audit["masks_skipped"] += 1
            d = 0
            continue
        if d <= 0:
            audit["invalid_zero_duration"] += 1
            continue
        if d > MAX_DUR:
            audit["duration_over_cap"] += 1
        if is_note(p):
            if notes and notes[-1][0] + notes[-1][1] > t:
                audit["overlap_in_events"] += 1
            notes.append((t, d, token_pitch(p)))
        elif p == REST:
            audit["rest_ticks"] += d
        t += d
    audit["total_ticks"] = t
    return notes, dict(audit)


def notes_from_events(pitches, durs):
    """Notes in quarter-note units, ready for ``src/render.py``."""
    raw, audit = decode_events(pitches, durs)
    return [(s / GRID, d / GRID, p) for s, d, p in raw], audit


def to_grid_tokens(pitches, durs, grid: int = GRID):
    """Grid-token view of an event sequence (for piano-roll plots)."""
    from representation import Note, notes_to_tokens
    notes, _ = notes_from_events(pitches, durs)
    total_beats = sum(int(d) for d in durs) / grid
    return notes_to_tokens([Note(*n) for n in notes], max(total_beats, 1.0))


# ------------------------------------------------------------------- windowing
def _windows_for(n_events: int, window: int = WINDOW, stride: int = STRIDE):
    if n_events >= window:
        starts = list(range(0, n_events - window + 1, stride))
        if (n_events - window) % stride:
            starts.append(n_events - window)
        return starts
    return [0]


def build(root, out, split_csv, window=WINDOW, stride=STRIDE,
          include_meters=("4/4",), beats_per_bar=4, seed=2026, limit_songs=None):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    melodies = melody_table(root / "metadata")
    songs = song_table(root / "metadata")

    frozen = {}
    with Path(split_csv).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            frozen[(row["year"].strip(), row["position"].strip())] = row["split"].strip()
    if not frozen:
        raise ValueError(f"empty frozen split file {split_csv}")

    files = sorted(p for p in (root / "bimmuda_dataset").glob("*/*/*.mid")
                   if "_full" not in p.stem)
    if limit_songs:
        keep = sorted({p.parts[-3] + "/" + p.parts[-2] for p in files})[:limit_songs]
        files = [p for p in files if p.parts[-3] + "/" + p.parts[-2] in keep]

    audit = Counter()
    sections, records, arrays_p, arrays_d = [], [], [], []
    per_section = []
    dur_hist = np.zeros(MAX_DUR + 1, dtype=np.int64)
    song_split = {}
    for path in files:
        rel = path.relative_to(root / "bimmuda_dataset")
        year, position, stem = rel.parts[0], rel.parts[1], path.stem
        meta = melodies.get(stem)
        if meta is None:
            audit["no_melody_metadata"] += 1
            continue
        ts = meta["Time Signature"].strip()
        if ts not in include_meters:
            audit[f"meter_{ts}"] += 1
            continue
        song = songs.get((year, position))
        if song is None:
            audit["no_song_metadata"] += 1
            continue
        split = frozen.get((year, position))
        if split is None:                      # not in the frozen song splits
            audit["song_not_in_frozen_split"] += 1
            continue
        try:
            bars = int(meta["Number of Bars"])
        except (TypeError, ValueError):
            audit["bad_bar_count"] += 1
            continue
        try:
            notes, _midi_meter = quantized_notes(path)
        except Exception as exc:               # corrupt or unsupported file
            audit[f"parse_error:{type(exc).__name__}"] += 1
            continue
        if len(notes) < 4:
            audit["too_few_notes"] += 1
            continue
        beats = bars * beats_per_bar
        last_end = max((n[0] + n[1] for n in notes), default=0.0)
        if last_end > beats + 0.5:
            beats = max(beats, float(np.ceil(last_end)))
        total_ticks = max(1, int(round(beats * GRID)))
        pitches, durs, enc = encode_events(notes, total_ticks)
        for key, val in enc.items():
            audit[key] += val
        if len(pitches) == 0:
            audit["empty_section"] += 1
            continue
        for d in durs:
            dur_hist[int(d)] += 1
        artist = song["Artist"].strip()
        title = song["Title"].strip()
        per_section.append(dict(section=f"{stem}", events=int(len(pitches)),
                                notes=int(sum(1 for p in pitches if is_note(p))),
                                split=split))
        song_split[f"{year}_{position}"] = split
        starts = _windows_for(len(pitches), window, stride)
        for start in starts:
            chunk_p = pitches[start:start + window]
            chunk_d = durs[start:start + window]
            n_real = len(chunk_p)
            if n_real < MIN_WINDOW_EVENTS:
                audit["window_too_short"] += 1
                continue
            n_notes = int(sum(1 for p in chunk_p if is_note(p)))
            if n_notes < 2:
                audit["window_too_sparse"] += 1
                continue
            pad_p = np.full(window, PAD, dtype=np.uint8)
            pad_d = np.zeros(window, dtype=np.uint8)
            pad_p[:n_real] = chunk_p
            pad_d[:n_real] = chunk_d
            arrays_p.append(pad_p)
            arrays_d.append(pad_d)
            records.append(dict(
                window_id=f"{stem}#e{start}", song=f"{year}_{position}",
                artist=artist, title=title, year=year, position=position,
                section=meta["Type"].strip(), meter=ts, split=split,
                start_event=int(start), section_events=int(len(pitches)),
                n_events=int(n_real), n_note_events=int(n_notes),
                section_bars=bars, bpm=song["BPM 1"] or "",
            ))
    if not records:
        raise ValueError(f"no event windows built; audit={dict(audit)}")

    order = sorted(range(len(records)),
                   key=lambda i: (records[i]["split"], records[i]["song"], records[i]["window_id"]))
    records = [records[i] for i in order]
    pitch = np.stack([arrays_p[i] for i in order])
    dur = np.stack([arrays_d[i] for i in order])
    np.savez_compressed(out / "event_windows.npz", pitch=pitch, dur=dur,
                        n_events=np.array([r["n_events"] for r in records], dtype=np.int16),
                        window=window, stride=stride, n_pitch=N_PITCH, rest=REST,
                        mask=MASK, pad=PAD, max_dur=MAX_DUR)
    with (out / "event_windows.jsonl").open("w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r["split"] for r in records)
    songs_by_split = Counter()
    seen = set()
    for r in records:
        key = (r["split"], r["song"])
        if key not in seen:
            seen.add(key)
            songs_by_split[r["split"]] += 1
    stats = dict(
        source_root=str(root), frozen_split_csv=str(split_csv), seed=seed,
        meters=list(include_meters), window_events=window, stride_events=stride,
        sections=len(per_section), songs=len(song_split),
        windows=dict(counts), songs_by_split=dict(songs_by_split),
        event_window_fraction=float(np.mean([r["n_events"] / window for r in records])),
        mean_events_per_section=float(np.mean([s["events"] for s in per_section])),
        mean_notes_per_section=float(np.mean([s["notes"] for s in per_section])),
        duration_histogram={int(i): int(dur_hist[i]) for i in range(1, MAX_DUR + 1) if dur_hist[i]},
        audit=dict(audit),
        splits_are_frozen_songs=bool(all(r["split"] == song_split[r["song"]] for r in records)),
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf8")
    return stats, records, pitch, dur


# ------------------------------------------------------------------- round trip
def roundtrip_check(records, pitch, dur, n=200, seed=2026):
    """Encode/decode audit on real windows: decode -> notes -> re-encode."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(records), size=min(n, len(records)), replace=False)
    rows = []
    for i in idx:
        p = pitch[i][pitch[i] != PAD]
        d = dur[i][:len(p)]
        notes, dec = notes_from_events(p, d)
        total_ticks = int(sum(int(x) for x in d))
        raw_notes = [(s, du, pp) for s, du, pp in notes]
        p2, d2, _enc = encode_events(raw_notes, total_ticks)
        rows.append(dict(
            window_id=records[i]["window_id"], split=records[i]["split"],
            events=int(len(p)), notes=int(len(notes)),
            rest_events=int((np.asarray(p) == REST).sum()),
            invalid_holds=int(dec.get("invalid_zero_duration", 0)),
            overlap_in_events=int(dec.get("overlap_in_events", 0)),
            reencode_equal=int(np.array_equal(p2, p) and np.array_equal(d2, d)),
            total_ticks=int(total_ticks),
        ))
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary["n_windows"] = len(rows)
    summary["all_equal"] = float(np.mean([r["reencode_equal"] for r in rows]))
    summary["total_notes"] = int(sum(r["notes"] for r in rows))
    summary["total_invalid"] = int(sum(r["invalid_holds"] for r in rows))
    return summary, rows


def load_event_windows(out, split=None):
    out = Path(out)
    data = np.load(out / "event_windows.npz")
    pitch, dur = data["pitch"], data["dur"]
    meta = [json.loads(line) for line in (out / "event_windows.jsonl").open(encoding="utf8")]
    if split:
        idx = [i for i, m in enumerate(meta) if m["split"] == split]
        return pitch[idx], dur[idx], [meta[i] for i in idx]
    return pitch, dur, meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="build event windows from BiMMuDa 4/4")
    ap.add_argument("--root", default=str(ROOT / "data" / "bimmuda"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--split-csv", default=str(ROOT / "data" / "bimmuda_4_4" / "songs.csv"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--roundtrip-n", type=int, default=200)
    a = ap.parse_args()
    stats, records, pitch, dur = build(a.root, a.out, a.split_csv, seed=a.seed)
    rt, rt_rows = roundtrip_check(records, pitch, dur, n=a.roundtrip_n, seed=a.seed)
    stats["roundtrip"] = rt
    Path(a.out, "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf8")
    Path(a.out, "roundtrip.json").write_text(json.dumps(rt_rows, indent=1), encoding="utf8")
    print(json.dumps({k: stats[k] for k in
                      ("sections", "songs", "windows",
                       "mean_events_per_section", "event_window_fraction",
                       "duration_histogram", "roundtrip", "audit")},
                     indent=2, ensure_ascii=False))
