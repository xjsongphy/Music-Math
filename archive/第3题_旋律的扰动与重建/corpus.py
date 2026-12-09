"""Read symbolic scores and build leakage-aware, variable-length melody windows."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
import statistics
import tempfile
import zipfile
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import mido
from music21 import chord, converter, note, stream

GRID = 12                   # ticks per quarter note
REST = 128
MAX_TICKS = 192             # longest single modeled event, in grid ticks
FORMATS = [".musicxml", ".mxl", ".xml", ".mid", ".midi", ".abc", ".csv", ".tsv", ".json", ".jsonl"]
MAX_FILE = 32 * 1024 * 1024


def logline(handle, **fields):
    handle.write(json.dumps(fields, ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def new_directory(dest):
    """Publish a complete run at once. Require a new destination per run."""
    dest = Path(dest).resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        (stage / ".melody-project-output").touch()
        yield stage
        stage.rename(dest)


def discover(root, issues, staging):
    root = root.resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    groups = defaultdict(list)
    ignored = Counter()

    def add(rel, path, member=None):
        key = str(PurePosixPath(rel).with_suffix(""))
        groups[key].append((FORMATS.index(PurePosixPath(rel).suffix.lower()), rel, path, member))

    def files_in_tree():
        if root.is_file():
            yield root
            return

        def on_error(exc):
            logline(issues, source=exc.filename, status="scan_error", reason=str(exc))

        for current, directories, filenames in os.walk(root, onerror=on_error):
            folder = Path(current)
            directories[:] = sorted(d for d in directories
                                    if not d.startswith(".") and d != "__MACOSX"
                                    and folder / d != staging
                                    and not (folder / d / ".melody-project-output").is_file())
            for filename in sorted(filenames):
                yield folder / filename

    for path in files_in_tree():
        if not path.is_file():
            continue
        rel = path.relative_to(root if root.is_dir() else root.parent).as_posix()
        if any(p.startswith(".") or p == "__MACOSX" for p in PurePosixPath(rel).parts):
            continue
        ext = path.suffix.lower()
        if ext in FORMATS:
            add(rel, path)
        elif ext == ".zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    for member in archive.infolist():
                        name = PurePosixPath(member.filename)
                        if member.is_dir() or any(p.startswith(".") or p == "__MACOSX" for p in name.parts):
                            continue
                        if name.suffix.lower() in FORMATS:
                            add(f"{rel}!/{name}", path, member.filename)
                        else:
                            ignored[name.suffix.lower()] += 1
            except (OSError, zipfile.BadZipFile) as exc:
                logline(issues, source=rel, status="bad_archive", reason=str(exc))
        else:
            ignored[ext] += 1
    return groups, ignored


def read_bytes(path, member):
    if member is None:
        if path.stat().st_size > MAX_FILE:
            raise ValueError("score file exceeds 32 MiB")
        return path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        if archive.getinfo(member).file_size > MAX_FILE:
            raise ValueError("score member exceeds 32 MiB")
        return archive.read(member)


def midi_parts(data):
    midi = mido.MidiFile(file=io.BytesIO(data))
    scale = midi.ticks_per_beat
    if scale <= 0 or midi.type == 2:
        raise ValueError("requires synchronous MIDI with PPQ timing")
    parts = []
    for idx, track in enumerate(midi.tracks):
        now = 0
        active = defaultdict(deque)
        rows = defaultdict(list)
        for msg in track:
            now += msg.time
            if msg.type not in ("note_on", "note_off") or msg.channel == 9:
                continue
            key = (msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity > 0:
                active[key].append(now)
            elif active[key]:
                start = active[key].popleft()
                if now > start:
                    rows[msg.channel].append((start / scale, now / scale, msg.note))
        # Ignore unterminated presses whose duration cannot be measured.
        parts.extend((f"track{idx}/ch{ch}", seq) for ch, seq in sorted(rows.items()))
    return parts


def notation_parts(score):
    parts = []
    for idx, part in enumerate(list(score.parts) or [score]):
        flat = part.stripTies().flatten()
        rows = []
        for item in flat.notesAndRests:
            start = float(item.offset)
            end = start + float(item.quarterLength)
            if isinstance(item, note.Rest):
                rows.append((start, end, REST))
            elif isinstance(item, note.Note):
                rows.append((start, end, int(item.pitch.midi)))
            elif isinstance(item, chord.Chord):
                rows.extend((start, end, int(p.midi)) for p in item.pitches)
        parts.append((f"part{idx}", rows))
    return parts


def table_parts(data, ext):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("gb18030")
    reader = csv.DictReader(io.StringIO(text), delimiter="\t" if ext == ".tsv" else ",")
    reader.fieldnames = [s.strip().lower() for s in reader.fieldnames or []]
    if not {"pitch", "duration"} <= set(reader.fieldnames):
        raise ValueError("table needs pitch,duration columns in quarter-note units")
    pieces = defaultdict(lambda: defaultdict(list))
    cursors = defaultdict(float)
    invalid = {}
    for row in reader:
        song = (row.get("song") or "1").strip()
        part = (row.get("part") or "0").strip()
        try:
            value = row["pitch"].strip().lower()
            pitch = REST if value in ("rest", "r", "-1", "128") else int(value)
            start = float(row["onset"]) if row.get("onset") else cursors[song, part]
            end = start + float(row["duration"])
            if not 0 <= pitch <= REST or not 0 <= start < end or not math.isfinite(end):
                raise ValueError("invalid pitch or time")
            pieces[song][part].append((start, end, pitch))
            cursors[song, part] = end
        except (TypeError, AttributeError, ValueError) as exc:
            invalid[song] = f"line {reader.line_num}: {exc}"
    for song in dict.fromkeys([*pieces, *invalid]):
        yield song, list(pieces[song].items()), invalid.get(song)


def json_parts(data, ext):
    text = data.decode("utf-8-sig")
    lines = text.splitlines() if ext == ".jsonl" else [text]
    for line_num, line in enumerate(lines, 1):
        if not line.strip():
            continue
        song = str(line_num)
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                song = str(obj.get("song", song))
                obj = obj.get("events")
            if not isinstance(obj, list) or not obj:
                raise ValueError("expected a nonempty events list")
            pos = 0
            rows = []
            for event in obj:
                if (not isinstance(event, list) or len(event) != 2
                        or any(type(x) is not int for x in event)):
                    raise ValueError("expected integer [pitch, duration_ticks] pairs")
                pitch, ticks = event
                if not 0 <= pitch <= REST or not 0 < ticks <= 1_000_000:
                    raise ValueError("pitch or duration_ticks out of range")
                rows.append((pos / GRID, (pos + ticks) / GRID, pitch))
                pos += ticks
            yield song, [("0", rows)], None
        except (TypeError, ValueError) as exc:
            yield song, [], str(exc)


def pieces_from_bytes(data, ext):
    if ext in (".csv", ".tsv"):
        yield from table_parts(data, ext)
    elif ext in (".mid", ".midi"):
        yield "1", midi_parts(data), None
    elif ext in (".json", ".jsonl"):
        yield from json_parts(data, ext)
    else:
        if ext == ".mxl":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if sum(i.file_size for i in archive.infolist()) > MAX_FILE:
                    raise ValueError("expanded MusicXML exceeds 32 MiB")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("score" + ext)
            path.write_bytes(data)
            parsed = converter.parse(path, forceSource=True)
            scores = parsed.scores if isinstance(parsed, stream.Opus) else [parsed]
            for idx, score in enumerate(scores, 1):
                yield str(idx), notation_parts(score), None


def encode(parts, polyphony):
    candidates = []
    for name, rows in parts:
        notes = []
        end_of_part = 0
        for start, end, pitch in rows:
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                continue
            onset = round(start * GRID)
            stop = max(onset + 1, round(end * GRID))
            end_of_part = max(end_of_part, stop)
            if pitch != REST:
                notes.append((onset, stop, pitch))
        if not notes:
            continue
        notes.sort(key=lambda n: (n[0], -n[2], -n[1]))
        # Count overlapping attacks before projecting to one voice.
        latest = overlaps = 0
        for start, end, _ in notes:
            overlaps += start < latest
            latest = max(latest, end)
        if overlaps and polyphony == "skip":
            continue
        attacks = []
        for item in notes:
            if not attacks or item[0] != attacks[-1][0]:
                attacks.append(item)
        # Prefer a monophonic part, then the part with more attacks, then higher register.
        rank = (overlaps == 0, len(attacks), statistics.median(n[2] for n in attacks))
        candidates.append((rank, name, attacks, end_of_part, overlaps))
    if not candidates:
        raise ValueError("no usable pitched part under selected polyphony policy")
    _, name, attacks, last, overlaps = max(candidates, key=lambda c: c[0])
    events = bytearray()
    clipped = 0

    def append(pitch, ticks):
        nonlocal clipped
        if ticks > 0:
            clipped += ticks > MAX_TICKS
            events.extend((pitch, min(MAX_TICKS, ticks)))

    pos = 0
    for idx, (start, end, pitch) in enumerate(attacks):
        append(REST, start - pos)
        if idx + 1 < len(attacks):
            end = min(end, attacks[idx + 1][0])
        append(pitch, end - start)
        pos = end
    append(REST, last - pos)
    return bytes(events), dict(part=name, overlapping_attacks=overlaps, clipped_durations=clipped)


def allocate(groups, seed):
    ids = sorted(set(groups))
    random.Random(seed).shuffle(ids)
    hold = max(1, round(len(ids) * 0.1)) if len(ids) >= 3 else 0
    return {g: "test" if i < hold else "val" if i < 2 * hold else "train"
            for i, g in enumerate(ids)}


def prepare(root, out, window, seed, polyphony, aliases=None):
    root, out = Path(root).resolve(), Path(out).resolve()
    group_map = {}
    if aliases:
        with open(aliases, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                group_map[row["piece"]] = row["group"]
    with new_directory(out) as stage:
        songs = []
        seen = {}
        # Union groups linked by duplicate pieces, including other pieces in the same user group.
        parent = {}

        def find(g):
            parent.setdefault(g, g)
            while parent[g] != g:
                parent[g] = parent[parent[g]]
                g = parent[g]
            return g

        with (stage / "audit.jsonl").open("w", encoding="utf8") as audit:
            groups, ignored = discover(root, audit, stage.parent)
            for stem, choices in sorted(groups.items()):
                for i, (_, rel, path, member) in enumerate(sorted(choices)):
                    accepted = 0
                    try:
                        data = read_bytes(path, member)
                        local_ids = set()
                        for local, parts, error in pieces_from_bytes(data, PurePosixPath(rel).suffix.lower()):
                            piece = f"{stem}#{local}"
                            g = group_map.get(piece, piece)
                            try:
                                if error:
                                    raise ValueError(error)
                                if local in local_ids:
                                    raise ValueError("repeated song ID within one source")
                                seq, info = encode(parts, polyphony)
                            except ValueError as exc:
                                logline(audit, source=rel, piece=piece, status="skipped", reason=str(exc))
                                continue
                            digest = hashlib.sha256(seq).hexdigest()
                            local_ids.add(local)
                            accepted += 1
                            if digest in seen:
                                other_group, original = seen[digest]
                                parent[find(g)] = find(other_group)
                                logline(audit, source=rel, piece=piece, status="duplicate", original=original)
                                continue
                            seen[digest] = (g, piece)
                            songs.append((piece, g, seq))
                            logline(audit, source=rel, piece=piece, status="accepted", **info)
                    except Exception as exc:
                        logline(audit, source=rel, status="parse_error", reason=f"{type(exc).__name__}: {exc}")
                    if accepted:
                        for _, alternate, _, _ in sorted(choices)[i + 1:]:
                            logline(audit, source=alternate, status="alternate_format", preferred=rel)
                        break
            if not songs:
                # Preserve the audit for diagnosing a metadata-only checkout or corrupt input.
                logline(audit, status="empty", reason="No usable score files or melodies")
        splits = allocate([find(g) for _, g, _ in songs], seed)
        counts = Counter()
        with (stage / "windows.jsonl").open("w", encoding="utf8") as output:
            for piece, group, seq in songs:
                events = list(zip(seq[::2], seq[1::2]))
                split = splits[find(group)]
                for offset in range(0, len(events), window):
                    segment = events[offset:offset + window]
                    logline(output, piece=piece, group=find(group), split=split, offset=offset, events=segment)
                    counts[split] += 1
        meta = dict(schema=1, grid=GRID, max_ticks=MAX_TICKS, window=window, seed=seed,
                    polyphony=polyphony, songs=len(songs), groups=len(splits), windows=counts,
                    ignored_extensions=ignored)
        (stage / "dataset.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    if not songs:
        raise ValueError(f"No usable scores. See {out / 'audit.jsonl'} and dataset.json")
    if not counts["test"]:
        print("Fewer than three independent groups. Train-only dataset; evaluation requires held-out music.")


def load_corpus(path, split):
    root = Path(path)
    meta = json.loads((root / "dataset.json").read_text(encoding="utf8"))
    if (meta["schema"], meta["grid"], meta["max_ticks"]) != (1, GRID, MAX_TICKS):
        raise ValueError("incompatible prepared data schema")
    with (root / "windows.jsonl").open(encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == split:
                yield row

