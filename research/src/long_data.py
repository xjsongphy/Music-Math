"""Contiguous long windows cut from complete BiMMuDa songs.

Only ``_full.mid`` files are used, so a window never splices different songs.
Song-level splits are inherited from data/bimmuda_4_4/songs.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from data import quantized_notes
from representation import HOLD, REST, Note, notes_to_tokens


def build(root: Path, out: Path, length: int, stride: int | None = None,
          min_notes: int = 8, trim_leading_hold: bool = True):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # frozen song-level splits from the short-window dataset
    songs = {r["song"]: r for r in csv.DictReader(
        (Path("data/bimmuda_4_4/songs.csv")).open(encoding="utf8"))}
    stride = stride or length // 2
    records, arrays = [], []
    audit = Counter()
    all_tokens = {}
    for f in sorted((root / "bimmuda_dataset").glob("*/*/*_full.mid")):
        song = f"{f.parts[-3]}_{f.parts[-2]}"
        if song not in songs:
            audit["song_not_in_frozen_split"] += 1
            continue
        try:
            notes, _ = quantized_notes(f)
        except Exception:
            audit["parse_error"] += 1
            continue
        if len(notes) < 4:
            audit["too_few_notes"] += 1
            continue
        overlaps = sum(1 for a, b in zip(notes, notes[1:]) if b[0] < a[0] + a[1] - 1e-6)
        if overlaps:
            audit["songs_with_overlap"] += 1
        beats = int((max(n[0] + n[1] for n in notes) + 3.99) // 4 * 4)
        tokens = notes_to_tokens([Note(*n) for n in notes], beats)
        if len(tokens) < length:
            audit["song_shorter_than_window"] += 1
            continue
        starts = list(range(0, max(1, len(tokens) - length + 1), stride))
        if starts[-1] != len(tokens) - length:
            starts.append(len(tokens) - length)
        for start in starts:
            chunk = tokens[start:start + length].copy()
            if trim_leading_hold and chunk[0] == HOLD:
                k = 0
                while k < len(chunk) and chunk[k] == HOLD:
                    k += 1
                chunk[:k] = REST
                audit["windows_leading_hold_trimmed"] += 1
            if int((chunk >= 4).sum()) < min_notes:
                audit["window_too_sparse"] += 1
                continue
            records.append(dict(
                window_id=f"{song}#{start}", song=song, artist=songs[song]["artist"],
                title=songs[song]["title"], split=songs[song]["split"], start=start,
                length=length))
            arrays.append(chunk.astype(np.uint8))
    if not arrays:
        raise ValueError(f"No {length}-token windows; audit={dict(audit)}")
    np.savez_compressed(out / "windows.npz", tokens=np.stack(arrays),
                        grid=4, steps=length)
    with (out / "windows.jsonl").open("w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = Counter(r["split"] for r in records)
    songs_by = Counter()
    seen = set()
    for r in records:
        if (r["split"], r["song"]) not in seen:
            seen.add((r["split"], r["song"]))
            songs_by[r["split"]] += 1
    stats = dict(length=length, stride=stride, windows=dict(counts),
                 songs=dict(songs_by), audit=dict(audit),
                 total_windows=len(records))
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/bimmuda"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--stride", type=int)
    ap.add_argument("--min-notes", type=int, default=8)
    a = ap.parse_args()
    build(a.root, a.out, a.length, a.stride, a.min_notes)
