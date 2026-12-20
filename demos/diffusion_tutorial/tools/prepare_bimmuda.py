# -*- coding: utf-8 -*-
"""
把下载的 BiMMuDa 4/4 旋律 MIDI 预处理成教学用的小数据集。

输出：
    data/bimmuda_demo.npz        # tokens (N, 32), anchors (N,) 等
    data/bimmuda_demo_meta.json  # 每个窗口来自哪首歌/哪一段，以及汇总统计

教学用的简化表示（为了配合小 MLP）：
    每个窗口 = 2 小节 = 32 个十六分音符格
    token 0 = HOLD（延续前一个音）
    token 1 = REST（休止）
    token 2 = MASK（扩散模型的“被遮住”状态，只出现在加噪后的输入）
    token 3..27 = 相对音高：比本窗口最低音高多少个半音（0..24）
    anchors[i] 记录该窗口最低音的实际 MIDI 音高，用于还原绝对音高。

依赖：只用标准库 + numpy（MIDI 解析器也写在下面，不依赖 mido）。
运行：python tools/prepare_bimmuda.py
"""
from __future__ import annotations

import csv
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT_NPZ = ROOT / "data" / "bimmuda_demo.npz"
OUT_META = ROOT / "data" / "bimmuda_demo_meta.json"

GRID = 4              # 每拍 4 个十六分格
HOLD, REST, MASK = 0, 1, 2
PITCH_BASE = 3
MAX_OFFSET = 24       # 相对最低音最多 24 个半音（2 个八度）
VOCAB = PITCH_BASE + MAX_OFFSET + 1  # 28
WINDOW_STEPS = 32     # 2 小节
STRIDE_STEPS = 16     # 1 小节


# ---------------------------------------------------------------------------
# 极简 Standard MIDI File 解析器（只关心 note on / note off 和时间）
# ---------------------------------------------------------------------------

def _read_vlq(data: bytes, pos: int):
    """读取 MIDI 的可变长度整数（variable-length quantity）。"""
    value = 0
    while True:
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, pos


def read_midi_notes(path: Path):
    """返回 [(start_beat, end_beat, pitch), ...]，时间单位是四分音符（拍）。"""
    data = path.read_bytes()
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    header_len = int.from_bytes(data[4:8], "big")
    _, n_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE time division not supported")
    ticks_per_beat = division
    pos = 8 + header_len
    notes = []

    for _ in range(n_tracks):
        if data[pos:pos + 4] != b"MTrk":
            raise ValueError("bad track header")
        length = int.from_bytes(data[pos + 4:pos + 8], "big")
        end = pos + 8 + length
        p = pos + 8
        tick = 0
        status = None
        active = defaultdict(list)

        while p < end:
            delta, p = _read_vlq(data, p)
            tick += delta
            byte = data[p]
            if byte & 0x80:                 # 带状态字节的新事件
                status = byte
                p += 1
            # 否则沿用上一个 status（running status）

            if status == 0xFF:              # meta event
                p += 1
                meta_len, p = _read_vlq(data, p)
                p += meta_len
                status = None
            elif status in (0xF0, 0xF7):    # sysex
                sysex_len, p = _read_vlq(data, p)
                p += sysex_len
                status = None
            else:
                kind = status & 0xF0
                if kind in (0xC0, 0xD0):    # 单数据字节消息
                    p += 1
                else:
                    d1, d2 = data[p], data[p + 1]
                    p += 2
                    if kind == 0x90 and d2 > 0:
                        active[d1].append(tick)
                    elif kind == 0x80 or (kind == 0x90 and d2 == 0):
                        if active[d1]:
                            start = active[d1].pop(0)
                            if tick > start:
                                notes.append((start / ticks_per_beat,
                                              tick / ticks_per_beat, d1))
        pos = end

    notes.sort()
    return notes


# ---------------------------------------------------------------------------
# BiMMuDa -> 16 分网格 token
# ---------------------------------------------------------------------------

def quantized_notes(path: Path):
    """按 Music-Math 的做法：先把小于一个十六分格的释放缝隙接到下一个起音。"""
    raw = read_midi_notes(path)
    merged = []
    for i, (start, end, pitch) in enumerate(raw):
        if i + 1 < len(raw) and 0 <= raw[i + 1][0] - end < 1.0 / GRID:
            end = raw[i + 1][0]
        merged.append((start, end, pitch))
    out = []
    for start, end, pitch in merged:
        s = int(round(start * GRID))
        e = max(s + 1, int(round(end * GRID)))
        out.append((s / GRID, (e - s) / GRID, pitch))
    return out


def notes_to_tokens(notes, total_beats: float):
    """把量化后的音符铺到 16 分网格上：起音=pitch，持续=HOLD，空=REST。"""
    n = max(1, int(round(total_beats * GRID)))
    tokens = np.full(n, REST, dtype=np.uint8)
    items = []
    for start, duration, pitch in notes:
        s = int(round(start * GRID))
        if s < 0 or s >= n:
            continue
        length = max(1, int(round(duration * GRID)))
        items.append((min(s, n - 1), min(s + length, n), pitch))
    items.sort()
    cursor = 0
    for s, e, pitch in items:
        s = max(s, cursor)                  # 重叠时截断前一个音
        if s >= e:
            continue
        tokens[cursor:s] = REST
        tokens[s] = 4 + (pitch - 24)        # 与 Music-Math 一致的绝对音高编码
        tokens[s + 1:e] = 0                 # HOLD
        cursor = e
    return tokens


def to_relative(chunk: np.ndarray):
    """把绝对音高编码转成教学用的“相对本窗最低音”的紧凑 token。"""
    pitched = np.where(chunk >= 4)[0]
    if len(pitched) < 2:
        return None, None
    pitches = chunk[pitched].astype(np.int64) - 4 + 24
    low, high = int(pitches.min()), int(pitches.max())
    if high - low > MAX_OFFSET:
        return None, None
    out = np.empty_like(chunk, dtype=np.uint8)
    out[chunk == 0] = HOLD
    out[chunk == 1] = REST
    out[chunk >= 4] = PITCH_BASE + (chunk[chunk >= 4].astype(np.int64) - 4 + 24 - low)
    return out, low


def main():
    song_meta = {}
    with (RAW / "metadata" / "bimmuda_per_song_metadata.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            song_meta[(row["Year"].strip(), row["Position"].strip())] = row
    melody_meta = {}
    with (RAW / "metadata" / "bimmuda_per_melody_metadata.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            melody_meta[row["Melody ID"].strip()] = row

    files = sorted(p for p in (RAW / "bimmuda").glob("*/*/*.mid")
                   if "_full" not in p.stem)
    audit = Counter()
    windows = []
    anchors = []
    records = []

    for path in files:
        rel = path.relative_to(RAW / "bimmuda")
        year, position, stem = rel.parts[0], rel.parts[1], path.stem
        meta = melody_meta.get(stem)
        song = song_meta.get((year, position))
        if meta is None or song is None:
            audit["missing_metadata"] += 1
            continue
        if meta["Time Signature"].strip() != "4/4":
            audit["not_4_4"] += 1
            continue
        try:
            bars = int(meta["Number of Bars"])
        except (TypeError, ValueError):
            audit["bad_bars"] += 1
            continue
        try:
            notes = quantized_notes(path)
        except Exception:
            audit["parse_error"] += 1
            continue
        if len(notes) < 4:
            audit["too_few_notes"] += 1
            continue

        beats = float(bars * 4)
        last_end = max((s + d for s, d, _ in notes), default=0.0)
        if last_end > beats + 0.5:
            beats = max(beats, float(np.ceil(last_end)))
        tokens = notes_to_tokens(notes, beats)
        if len(tokens) < WINDOW_STEPS:
            audit["section_too_short"] += 1
            continue

        starts = list(range(0, len(tokens) - WINDOW_STEPS + 1, STRIDE_STEPS))
        if starts and (len(tokens) - WINDOW_STEPS) % STRIDE_STEPS:
            starts.append(len(tokens) - WINDOW_STEPS)
        for start in starts:
            chunk = tokens[start:start + WINDOW_STEPS].copy()
            if chunk[0] == 0:               # 窗口从长音中间开始时，把开头的 HOLD 改成 REST
                k = 0
                while k < len(chunk) and chunk[k] == 0:
                    k += 1
                chunk[:k] = 1
                audit["leading_holds_fixed"] += 1
            rel_tokens, low = to_relative(chunk)
            if rel_tokens is None:
                audit["too_sparse_or_wide"] += 1
                continue
            windows.append(rel_tokens)
            anchors.append(low)
            records.append(dict(
                window_id=f"{stem}#{start}",
                melody_id=stem,
                song=f"{year}_{position}",
                title=song["Title"].strip(),
                artist=song["Artist"].strip(),
                section=meta["Type"].strip(),
                start_step=int(start),
            ))

    if not windows:
        raise SystemExit("no windows built")
    tokens = np.stack(windows).astype(np.uint8)
    anchors = np.asarray(anchors, dtype=np.int16)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ, tokens=tokens, anchors=anchors,
        vocab=VOCAB, steps=WINDOW_STEPS, pitch_base=PITCH_BASE,
        hold=HOLD, rest=REST, mask=MASK, max_offset=MAX_OFFSET,
    )

    pitched = tokens >= PITCH_BASE
    stats = dict(
        source="BiMMuDa (madelinehamilton/BiMMuDa) commit d9b2222f723432ab1b6474cf059d9c9c1e1f73fe",
        files_parsed=len(files),
        windows=int(len(tokens)),
        songs=len({r["song"] for r in records}),
        artists=len({r["artist"] for r in records}),
        steps_per_window=WINDOW_STEPS,
        vocab=VOCAB,
        hold_frac=float(np.mean(tokens == HOLD)),
        rest_frac=float(np.mean(tokens == REST)),
        pitch_frac=float(np.mean(pitched)),
        anchor_min=int(anchors.min()),
        anchor_max=int(anchors.max()),
        audit=dict(audit),
    )
    OUT_META.write_text(json.dumps(dict(stats=stats, windows=records),
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"saved {OUT_NPZ} and {OUT_META}")


if __name__ == "__main__":
    main()
