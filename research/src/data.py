"""BiMMuDa -> frozen, leakage-aware melody windows.

Only the section-level human transcriptions are used (``<year>_<pos>_<k>.mid``;
``_full`` files are concatenations and would duplicate sections).
Splits are artist-disjoint; every OneRepublic-related song is held out entirely.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import mido
import numpy as np

from representation import GRID, HOLD, REST, Note, notes_to_tokens, token_stats

WINDOW_BEATS = 16     # 4 bars in 4/4
STRIDE_BEATS = 8      # 2 bars
MIN_WINDOW_NOTES = 2


def read_notes(path):
    midi = mido.MidiFile(path)
    now = 0
    active = defaultdict(list)
    notes = []
    meter = None
    for msg in midi.tracks[0]:
        now += msg.time
        if msg.type == "time_signature":
            meter = (msg.numerator, msg.denominator)
        elif msg.type == "note_on" and msg.velocity > 0:
            active[msg.note].append(now)
        elif msg.type in ("note_off", "note_on") and (msg.type == "note_off" or msg.velocity == 0):
            if active[msg.note]:
                start = active[msg.note].pop(0)
                if now > start:
                    notes.append((start / midi.ticks_per_beat, now / midi.ticks_per_beat,
                                  msg.note))
    notes.sort()
    # The transcriber releases notes ~5% early; bridge sub-grid gaps to the next onset.
    merged = []
    for i, (start, end, pitch) in enumerate(notes):
        if i + 1 < len(notes) and 0 <= notes[i + 1][0] - end < 1.0 / GRID:
            end = notes[i + 1][0]
        merged.append((start, end, pitch))
    return merged, meter


def quantized_notes(path):
    raw, meter = read_notes(path)
    notes = []
    for start, end, pitch in raw:
        s = int(round(start * GRID))
        e = max(s + 1, int(round(end * GRID)))
        notes.append((s / GRID, (e - s) / GRID, pitch))
    return notes, meter


def song_table(meta_dir):
    rows = {}
    with (Path(meta_dir) / "bimmuda_per_song_metadata.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[(r["Year"].strip(), r["Position"].strip())] = r
    return rows


def melody_table(meta_dir):
    rows = {}
    with (Path(meta_dir) / "bimmuda_per_melody_metadata.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[r["Melody ID"].strip()] = r
    return rows


def is_onerepublic(artist, title):
    text = f"{artist} {title}".lower()
    return "onerepublic" in text or "one republic" in text or \
        title.strip().lower() in ("apologize", "counting stars") and "timbaland" in artist.lower()


def artist_split(artists, seed=2026):
    """Deterministic artist-disjoint train/val/test assignment."""
    def bucket(name):
        digest = hashlib.sha256(f"split|{seed}|{name}".encode()).hexdigest()
        return int(digest[:8], 16) % 100

    assign = {}
    for artist in artists:
        if is_onerepublic(artist, ""):
            assign[artist] = "onerepublic"
        else:
            b = bucket(artist)
            assign[artist] = "val" if b < 10 else "test" if b < 20 else "train"
    return assign


def build(root, out, window=WINDOW_BEATS, stride=STRIDE_BEATS, beats_per_bar=4, seed=2026,
          include_meters=("4/4",), limit_songs=None):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    songs = song_table(root / "metadata")
    melodies = melody_table(root / "metadata")
    files = sorted(p for p in (root / "bimmuda_dataset").glob("*/*/*.mid")
                   if "_full" not in p.stem)
    if limit_songs:
        keep = sorted({p.parts[-3] + "/" + p.parts[-2] for p in files})[:limit_songs]
        files = [p for p in files if p.parts[-3] + "/" + p.parts[-2] in keep]

    # Collect per-song units first, so splits happen before any windowing.
    units = []
    audit = Counter()
    artist_rows = []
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
        try:
            bars = int(meta["Number of Bars"])
        except (TypeError, ValueError):
            audit["bad_bar_count"] += 1
            continue
        try:
            notes, midi_meter = quantized_notes(path)
        except Exception as exc:  # corrupt or unsupported file
            audit[f"parse_error:{type(exc).__name__}"] += 1
            continue
        if len(notes) < 4:
            audit["too_few_notes"] += 1
            continue
        artist = song["Artist"].strip()
        units.append(dict(path=path, year=year, position=position, stem=stem,
                          artist=artist, title=song["Title"].strip(),
                          section=meta["Type"].strip(), bars=bars, beats=bars * beats_per_bar,
                          notes=notes, song=f"{year}_{position}",
                          meter=ts, bpm=song["BPM 1"] or ""))
        artist_rows.append(artist)

    split_map = artist_split(sorted(set(artist_rows)), seed)
    # Singer-level leakage guard: an artist must not appear in two ordinary splits.
    by_song = defaultdict(list)
    for u in units:
        by_song[u["song"]].append(u)
    records = []
    audio_stats = []
    for song_id, group in by_song.items():
        artists = {u["artist"] for u in group}
        splits = {split_map.get(a, "train") for a in artists}
        split = "onerepublic" if "onerepublic" in splits else \
            ("test" if "test" in splits else "val" if "val" in splits else "train")
        for u in group:
            n_steps = max(1, int(round(u["beats"] * GRID)))
            last_end = max((n[0] + n[1] for n in u["notes"]), default=0.0)
            if last_end > u["beats"] + 0.5:
                u["beats"] = max(u["beats"], float(np.ceil(last_end)))
            tokens = notes_to_tokens([Note(*n) for n in u["notes"]], u["beats"])
            if len(tokens) < window * GRID // 2:
                audit["section_shorter_than_half_window"] += 1
                continue
            w = window * GRID
            s = stride * GRID
            starts = list(range(0, max(1, len(tokens) - w + 1), s))
            if len(tokens) >= w and (len(tokens) - w) % s:
                starts.append(len(tokens) - w)
            for start in starts:
                chunk = tokens[start:start + w].copy()
                if len(chunk) != w:
                    continue
                if chunk[0] == HOLD:
                    k = 0
                    while k < len(chunk) and chunk[k] == HOLD:
                        k += 1
                    chunk[:k] = REST
                    audit["leading_holds_trimmed"] += 1
                n_notes = int((chunk >= 4).sum())
                if n_notes < MIN_WINDOW_NOTES:
                    audit["window_too_sparse"] += 1
                    continue
                records.append(dict(
                    window_id=f"{u['stem']}#{start}", song=song_id, artist=u["artist"],
                    title=u["title"], year=u["year"], position=u["position"],
                    section=u["section"], meter=u["meter"], split=split,
                    start_beat=start / GRID, section_bars=u["bars"], tokens=chunk.astype(np.uint8),
                ))
    if not records:
        raise ValueError(f"no windows built; audit={dict(audit)}")
    records.sort(key=lambda r: (r["split"], r["song"], r["window_id"]))
    arrays = np.stack([r.pop("tokens") for r in records])
    np.savez_compressed(out / "windows.npz", tokens=arrays, vocab=89, grid=GRID, steps=arrays.shape[1])
    with (out / "windows.jsonl").open("w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = Counter(r["split"] for r in records)
    songs_by_split = Counter()
    for r in records:
        songs_by_split[r["split"]] += 0  # placeholder replaced below
    songs_by_split = Counter()
    seen = set()
    for r in records:
        key = (r["split"], r["song"])
        if key not in seen:
            seen.add(key)
            songs_by_split[r["split"]] += 1
    stats = dict(root=str(root), window_beats=window, stride_beats=stride,
                 steps_per_window=int(arrays.shape[1]), seed=seed, meters=list(include_meters),
                 windows=dict(counts), songs=dict(songs_by_split),
                 artists=len(set(artist_rows)), audit=dict(audit),
                 note_min=int(min(min(n[2] for n in u["notes"]) for u in units)),
                 note_max=int(max(max(n[2] for n in u["notes"]) for u in units)),
                 sections=len(units))
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf8")
    with (out / "songs.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["song", "artist", "title", "year", "position", "split", "sections"])
        sec = Counter((u["song"], u["artist"], u["title"], u["year"], u["position"], split_map.get(u["artist"], "train"))
                      for u in units)
        for (song_id, artist, title, year, position, sp), n in sorted(sec.items()):
            row = [song_id, artist, title, year, position, "onerepublic" if "onerepublic" in split_map[artist] else sp, n]
            writer.writerow(row)
    return stats, records, arrays


def load_windows(out, split=None):
    out = Path(out)
    meta = [json.loads(line) for line in (out / "windows.jsonl").open(encoding="utf8")]
    tokens = np.load(out / "windows.npz")["tokens"]
    if split:
        idx = [i for i, m in enumerate(meta) if m["split"] == split]
        return [tokens[i] for i in idx], [meta[i] for i in idx]
    return tokens, meta
