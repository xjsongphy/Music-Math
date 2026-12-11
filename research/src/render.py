"""Export decoded melodies to MIDI, WAV and piano-roll PNG with one fixed timbre."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

BPM = 110.0
SAMPLE_RATE = 22050
VELOCITY = 88


def write_midi(path, notes, bpm=BPM, program=0):
    """Minimal single-track MIDI writer (safe on Windows, no locale issues)."""
    ticks = 480
    events = []
    for n in notes:
        start = int(round(n.start * ticks))
        end = int(round((n.start + n.duration) * ticks))
        events.append((start, 0, 0x90, int(n.pitch), VELOCITY))
        events.append((max(end, start + 1), 0, 0x80, int(n.pitch), 0))
    events.sort(key=lambda e: (e[0], e[2] == 0x80))
    track = bytearray()
    prev = 0
    for tick, _ch, status, pitch, vel in events:
        delta = tick - prev
        prev = tick
        while delta >= 0x80:
            track.append((delta & 0x7F) | 0x80)
            delta >>= 7
        track.append(delta)
        track += bytes((status, pitch, vel))
    # end of track
    track += b"\x00\xff\x2f\x00"
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks)
    mtrk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    Path(path).write_bytes(header + mtrk)


def _piano_tone(pitch, duration, sr=SAMPLE_RATE):
    t = np.arange(max(1, int(duration * sr))) / sr
    freq = 440.0 * 2 ** ((pitch - 69) / 12)
    tone = np.zeros_like(t)
    for k, amp in enumerate((1.0, 0.45, 0.22, 0.11, 0.05), start=1):
        if freq * k < sr / 2:
            tone += amp * np.sin(2 * np.pi * freq * k * t)
    attack = min(0.015, duration * 0.2)
    env = np.ones_like(t)
    if attack > 0:
        env *= np.minimum(1.0, t / attack)
    env *= np.exp(-2.2 * t / max(duration, 0.1))
    return 0.35 * tone * env


def write_wav(path, notes, bpm=BPM, sr=SAMPLE_RATE, total_beats=None):
    if total_beats is None:
        total_beats = max((n.start + n.duration for n in notes), default=4.0) + 0.5
    seconds_per_beat = 60.0 / bpm
    length = int((total_beats + 1.0) * seconds_per_beat * sr)
    audio = np.zeros(max(length, 1), dtype=np.float32)
    for n in notes:
        start = int(n.start * seconds_per_beat * sr)
        dur = n.duration * seconds_per_beat
        tone = _piano_tone(n.pitch, dur, sr)
        end = min(len(audio), start + len(tone))
        if end > start:
            audio[start:end] += tone[:end - start]
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio / peak * 0.85
    import soundfile as sf
    sf.write(path, audio, sr)


def write_pianoroll(path, tokens, title="", grid=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from representation import HOLD, MASK, PAD, PITCH_BASE, REST, pitch_for_token

    tokens = np.asarray(tokens)
    pitch = np.full(len(tokens), np.nan)
    cur = None
    for i, t in enumerate(tokens):
        t = int(t)
        if t >= PITCH_BASE:
            cur = pitch_for_token(t)
            pitch[i] = cur
        elif t == HOLD:
            pitch[i] = cur
        else:
            cur = None
    fig, ax = plt.subplots(figsize=(min(24, max(8, len(tokens) / 40)), 4.2), dpi=120)
    if np.isfinite(pitch).any():
        ax.plot(np.arange(len(tokens)), pitch, color="#2a6fdb", lw=1.2, alpha=0.85)
        onsets = tokens >= PITCH_BASE
        ax.scatter(np.flatnonzero(onsets), pitch[onsets], s=14, color="#d1495b", zorder=3)
    ax.set_ylim(48, 88)
    ax.set_xlim(0, len(tokens))
    ax.set_xlabel("16th-note grid")
    ax.set_ylabel("MIDI pitch")
    ax.grid(alpha=0.25)
    for b in range(16, len(tokens), 16):
        ax.axvline(b, color="gray", lw=0.5, alpha=0.4)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def export_case(out_dir, name, tokens, title="", total_beats=None, include_pianoroll=True, bpm=BPM):
    from representation import tokens_to_notes

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    notes, invalid = tokens_to_notes(tokens)
    write_midi(out / f"{name}.mid", notes, bpm=bpm)
    write_wav(out / f"{name}.wav", notes, bpm=bpm, total_beats=total_beats)
    if include_pianoroll:
        write_pianoroll(out / f"{name}.png", tokens, title or name)
    return dict(name=name, notes=len(notes), invalid_holds=invalid,
                total_beats=total_beats if total_beats is not None else
                (max((n.start + n.duration for n in notes), default=0.0)))
