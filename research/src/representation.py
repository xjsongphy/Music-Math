"""Reversible 16th-note grid representation for monophonic melody.

Token layout (uint8):
    0 HOLD      continuation of the previous onset
    1 REST      no sounding note at this grid step
    2 PAD       out-of-window padding (never trained/evaluated)
    3 MASK      absorbing state used by the diffusion process
    4..PITCH_MAX-PITCH_MIN+4   sounding pitch onset (MIDI number)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID = 4                      # grid steps per quarter note (16th notes)
PITCH_MIN = 24                # C1
PITCH_MAX = 108               # C8
HOLD, REST, PAD, MASK = 0, 1, 2, 3
PITCH_BASE = 4
N_PITCH = PITCH_MAX - PITCH_MIN + 1
VOCAB = PITCH_BASE + N_PITCH  # 89

# Musical position embedding: 4/4 bar has 16 grid steps.
STEPS_PER_BAR = 16


def token_for_pitch(pitch: int) -> int:
    return PITCH_BASE + int(pitch) - PITCH_MIN


def pitch_for_token(token: int) -> int:
    return int(token) - PITCH_BASE + PITCH_MIN


def is_pitch(token: int) -> bool:
    return token >= PITCH_BASE


@dataclass
class Note:
    start: float   # in quarter notes
    duration: float
    pitch: int


def notes_to_tokens(notes, total_beats: float, grid: int = GRID) -> np.ndarray:
    """Quantize notes onto a grid. Overlaps are clipped at the next onset."""
    n = max(1, int(round(total_beats * grid)))
    tokens = np.full(n, REST, dtype=np.uint8)
    items = []
    for note in notes:
        if not (PITCH_MIN <= note.pitch <= PITCH_MAX):
            continue
        start = int(round(note.start * grid))
        if start < 0 or start >= n:
            continue
        length = max(1, int(round(note.duration * grid)))
        start = min(start, n - 1)
        items.append((start, min(start + length, n), note.pitch))
    items.sort()
    cursor = 0
    for start, end, pitch in items:
        if start < cursor:           # overlap: clip previous note
            start = cursor
        if start >= end:
            continue
        tokens[cursor:start] = REST
        tokens[start] = token_for_pitch(pitch)
        tokens[start + 1:end] = HOLD
        cursor = end
    return tokens


def tokens_to_notes(tokens, grid: int = GRID):
    """Decode grid tokens into notes. Invalid HOLDs are reported, not emitted."""
    notes = []
    invalid_holds = 0
    onset = None
    for i, token in enumerate(tokens):
        token = int(token)
        if token == HOLD:
            if onset is None:
                invalid_holds += 1
        elif token == REST:
            if onset is not None:
                notes.append(Note(onset / grid, (i - onset) / grid, onset_pitch))
                onset = None
        elif token == PAD:
            continue
        elif token == MASK:
            if onset is not None:
                notes.append(Note(onset / grid, (i - onset) / grid, onset_pitch))
                onset = None
        elif is_pitch(token):
            if onset is not None:
                notes.append(Note(onset / grid, (i - onset) / grid, onset_pitch))
            onset, onset_pitch = i, pitch_for_token(token)
    if onset is not None:
        notes.append(Note(onset / grid, (len(tokens) - onset) / grid, onset_pitch))
    return notes, invalid_holds


def token_stats(tokens) -> dict:
    tokens = np.asarray(tokens)
    return dict(
        steps=int(len(tokens)),
        pitches=int(((tokens >= PITCH_BASE)).sum()),
        holds=int((tokens == HOLD).sum()),
        rests=int((tokens == REST).sum()),
        pads=int((tokens == PAD).sum()),
        masks=int((tokens == MASK).sum()),
    )


def key_estimate(tokens) -> tuple[int, float]:
    """Krumhansl-style key estimate from sounding pitches. Returns (tonic pc, confidence)."""
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    notes, _ = tokens_to_notes(tokens)
    if not notes:
        return 0, 0.0
    hist = np.zeros(12)
    for n in notes:
        hist[n.pitch % 12] += n.duration
    if hist.sum() == 0:
        return 0, 0.0
    hist = hist / hist.sum()
    best = (0, 0.0, -np.inf)
    for tonic in range(12):
        for profile in (major, minor):
            rotated = np.roll(profile, tonic)
            score = float(np.corrcoef(hist, rotated)[0, 1])
            if score > best[2]:
                best = (tonic, score, tonic)
    return best[0], best[1]


def repair_holds(tokens):
    """Convert HOLDs that have no active onset into RESTs. Returns (tokens, count)."""
    out = np.array(tokens, dtype=np.uint8, copy=True)
    active = False
    fixed = 0
    for i, t in enumerate(out):
        t = int(t)
        if t == HOLD:
            if not active:
                out[i] = REST
                fixed += 1
        elif t == REST or t == MASK or t == PAD:
            active = False
        elif is_pitch(t):
            active = True
    return out, fixed
