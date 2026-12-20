"""Generate publication-style figures for the Music & Math midterm report.

Run from repository root:
    python docs/report/scripts/plot_report_figures.py

All figures use Arial labels sized for the report text width (~16.5 cm),
consistent Okabe-Ito colours, panel letters instead of in-figure titles, and
verified non-overlapping layouts.  Data sources are the repository's frozen
artifacts.
"""
from __future__ import annotations

import csv
import json
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch, Rectangle, Circle

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = ROOT / "docs" / "report" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Style (modeled on NeurIPS/ICML paper figures)
# ---------------------------------------------------------------------------
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
SKY = "#56B4E9"
YELLOW = "#E69F00"
PURPLE = "#CC79A7"
GRAY = "#595959"
DARK = "#222222"
LIGHT = "#BFC5CC"
GRID = "#E8EBEF"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "lines.linewidth": 1.35,
    "lines.markersize": 3.6,
    "lines.markeredgewidth": 0.6,
    "errorbar.capsize": 1.8,
    "legend.frameon": False,
    "legend.handlelength": 1.3,
    "legend.labelspacing": 0.3,
    "legend.columnspacing": 1.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "mathtext.fontset": "stix",
})


def save(fig, name):
    path = OUTDIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def panel(ax, letter, x=-0.14, y=1.03):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", ha="left", va="bottom", color=DARK)


def lightgrid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
HOLD, REST, PAD, MASK, PITCH_BASE = 0, 1, 2, 3, 4
PITCH_MIN = 24


def token_note_segments(tokens):
    segs, cur = [], None
    for i, t in enumerate(tokens):
        t = int(t)
        if t >= PITCH_BASE:
            if cur is not None:
                segs.append((cur[0], i, cur[1]))
            cur = (i, t - PITCH_BASE + PITCH_MIN)
        elif t == HOLD:
            continue
        elif cur is not None:
            segs.append((cur[0], i, cur[1]))
            cur = None
    if cur is not None:
        segs.append((cur[0], len(tokens), cur[1]))
    return segs


def parse_midi(path):
    """Decode the repo's minimal MIDI writer output into 16th-grid notes."""
    data = Path(path).read_bytes()
    assert data[:4] == b"MThd"
    hlen, fmt, ntrk, div = struct.unpack(">IHHH", data[4:14])
    pos = 8 + hlen
    notes = []
    for _ in range(ntrk):
        assert data[pos:pos + 4] == b"MTrk"
        tlen = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        tr = data[pos + 8:pos + 8 + tlen]
        pos += 8 + tlen
        i = tick = status = 0
        active = {}
        while i < len(tr):
            delta = shift = 0
            while True:
                b = tr[i]
                i += 1
                delta |= (b & 0x7F) << shift
                shift += 7
                if not (b & 0x80):
                    break
            tick += delta
            if i >= len(tr):
                break
            if tr[i] & 0x80:
                status = tr[i]
                i += 1
            if status == 0xFF:
                i += 1
                length = shift = 0
                while True:
                    x = tr[i]
                    i += 1
                    length |= (x & 0x7F) << shift
                    shift += 7
                    if not (x & 0x80):
                        break
                i += length
            elif status in (0xF0, 0xF7):
                length = shift = 0
                while True:
                    x = tr[i]
                    i += 1
                    length |= (x & 0x7F) << shift
                    shift += 7
                    if not (x & 0x80):
                        break
                i += length
            else:
                hi = status & 0xF0
                if hi in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    a, b = tr[i], tr[i + 1]
                    i += 2
                    if hi == 0x90 and b > 0:
                        active[a] = tick
                    elif hi in (0x80, 0x90) and a in active:
                        start = active.pop(a)
                        notes.append((start * 4.0 / div, (tick - start) * 4.0 / div, a))
                else:
                    i += 1
    return sorted(notes)


def draw_notes(ax, notes, x0, x1, ylim, color, height=0.78):
    for s, d, p in notes:
        e = s + d
        if e <= x0 or s >= x1:
            continue
        s2, e2 = max(s, x0), min(e, x1)
        if e2 - s2 < 0.8:
            e2 = min(x1, s2 + 0.8)
        ax.add_patch(Rectangle((s2, p - height / 2), e2 - s2, height,
                               facecolor=color, edgecolor="none", zorder=2))
    ax.set_xlim(x0, x1)
    ax.set_ylim(*ylim)
    lightgrid(ax, "y")
    ax.tick_params(length=2)


def load_summary(path):
    out = {}
    for r in read_csv(path):
        out[(r["split"], float(r["level"]))] = {
            k: (float(v) if v not in ("", None) else None)
            for k, v in r.items() if k not in ("split", "level")
        }
    return out


# ---------------------------------------------------------------------------
# Conference-style diagram kit
# Figures are authored at print size: 1 data unit = 0.05 in on both axes, so a
# 6.2 pt label here is printed at 6.2 pt in the report.  Palette: one accent
# (blue), one warm accent (amber), neutral greys; strokes stay in 0.4-0.7 pt.
# ---------------------------------------------------------------------------
UNIT = 0.05

INK = "#16202B"
SUB = "#4A5768"
FAINT = "#7B8794"
HAIR = "#C3CCD6"
RULE = "#8A97A6"
TINT = "#F4F7FA"
BLUE_T = "#EAF2F9"
BLUE_L = "#B9D2E8"
AMBER = "#B45309"
AMBER_T = "#FBF3E4"
TEAL = "#0F766E"
TEAL_T = "#EDF7F5"
GRAY_T = "#EEF1F4"
MASKC = "#AEB9C4"


def canvas(w_in, h_in):
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, w_in / UNIT)
    ax.set_ylim(0, h_in / UNIT)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc="white", ec=HAIR, lw=0.55, r=1.0, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                linewidth=lw, edgecolor=ec, facecolor=fc,
                                linestyle=ls, zorder=z))


def txt(ax, x, y, s, size=6.2, color=INK, weight="normal", ha="center", va="center",
        z=6, ls=1.25, style="normal"):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
            linespacing=ls, zorder=z, fontstyle=style)


def arrow(ax, p1, p2, color=SUB, lw=0.6, ms=5.0, rad=0.0, ls="-", z=3):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, linewidth=lw, linestyle=ls,
                                 shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


def elbow(ax, pts, color=SUB, lw=0.6, ms=5.0, z=3):
    ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw,
            solid_capstyle="butt", zorder=z)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=ms, z=z)


def token_strip(ax, x, y, w, h, tokens, masked=None, show=False, fs=5.2,
                edge="#D3DBE3", lw=0.3, z=4):
    n = len(tokens)
    cw = w / n
    for i, tk in enumerate(tokens):
        tk = int(tk)
        if (masked is not None and masked[i]) or tk == MASK:
            fc, tc = MASKC, "#35424F"
        elif tk >= PITCH_BASE:
            fc, tc = BLUE, "white"
        elif tk == HOLD:
            fc, tc = BLUE_T, "#2F4A63"
        elif tk == REST:
            fc, tc = "white", FAINT
        else:
            fc, tc = GRAY_T, SUB
        ax.add_patch(Rectangle((x + i * cw, y), cw, h, facecolor=fc,
                               edgecolor=edge, linewidth=lw, zorder=z))
        if show:
            ax.text(x + (i + 0.5) * cw, y + h / 2, str(tk), ha="center", va="center",
                    fontsize=fs, color=tc, zorder=z + 1)


def matrix_glyph(ax, x, y, w, h, color, rows=3, cols=8, seed=0, z=3):
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            v = 0.22 + 0.68 * ((np.sin(0.9 * c + 1.3 * r + seed) + 1) / 2)
            ax.add_patch(Rectangle((x + c * cw, y + r * ch), cw, ch, facecolor=color,
                                   alpha=float(v), edgecolor="none", zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=HAIR,
                           linewidth=0.35, zorder=z + 1))


def conv_glyph(ax, x, y, w, h, d, n=11, color=BLUE, z=4):
    """Dilated 1-D convolution: one output node reads inputs at -d, 0, +d."""
    xs = [x + i * w / (n - 1) for i in range(n)]
    mid = n // 2
    xo, yo = xs[mid], y + h
    for i, xi in enumerate(xs):
        act = abs(i - mid) == d or i == mid
        ax.add_patch(Circle((xi, y), 0.55, facecolor=color if act else "white",
                            edgecolor=color, linewidth=0.45, zorder=z))
    ax.add_patch(Circle((xo, yo), 0.65, facecolor="white", edgecolor=color,
                        linewidth=0.55, zorder=z))
    for i in (mid - d, mid, mid + d):
        ax.plot([xs[i], xo], [y + 0.55, yo - 0.65], color=color, lw=0.45, zorder=z - 1)


def roll_glyph(ax, x, y, w, h, notes, color=BLUE, z=3):
    ymin = min(p for _, _, p in notes) - 1
    ymax = max(p for _, _, p in notes) + 1
    for s, d, p in notes:
        yy = y + (p - ymin) / (ymax - ymin) * (h - 1.4) + 0.7
        ax.add_patch(Rectangle((x + s / 16.0 * w, yy - 0.55),
                               max(0.7, d / 16.0 * w), 1.1,
                               facecolor=color, edgecolor="none", zorder=z))


def fact_list(ax, x, y, items, size=6.0, color=SUB, dy=4.2):
    for k, s in enumerate(items):
        txt(ax, x, y - k * dy, s, size=size, color=color, ha="left")


# ---------------------------------------------------------------------------
# Fig 0: data processing pipeline
# ---------------------------------------------------------------------------
def fig00_pipeline():
    fig, ax = canvas(5.8, 2.95)
    cw, gap, x0 = 25.0, 4.0, 2.0
    y0, y1 = 2.0, 56.0
    xs = [x0 + i * (cw + gap) for i in range(4)]
    stages = [
        ("Raw MIDI", BLUE, BLUE_T, "1,004 sections"),
        ("Filter & quantize", TEAL, TEAL_T, "16th-note events"),
        ("Tokenize", BLUE, BLUE_T, "89 tokens"),
        ("Window & split", AMBER, AMBER_T, "484 / 59 / 49 / 5"),
    ]
    facts = [
        ["BiMMuDa lead melody", "one voice, no chords", "1,004 of 1,153 in 4/4"],
        ["4/4 only, \u2265 4 notes", "merge gaps < 1/16", "4 grid cells per beat"],
        ["0 HOLD, 1 REST", "2 PAD, 3 MASK", "4\u201388 = MIDI 24\u2013108"],
        ["L = 64, 128, \u2026, 1024", "stride = L / 2", "artist-disjoint split"],
    ]

    for i, (x, (title, acc, tint, chip)) in enumerate(zip(xs, stages)):
        box(ax, x, y0, cw, y1 - y0, fc="white", ec=HAIR, lw=0.55, r=1.2)
        ax.add_patch(Circle((x + 2.9, y1 - 4.4), 1.6, facecolor="white",
                            edgecolor=RULE, linewidth=0.5, zorder=4))
        txt(ax, x + 2.9, y1 - 4.4, str(i + 1), size=5.8, color=SUB, weight="bold")
        txt(ax, x + 5.4, y1 - 4.4, title, size=6.5, weight="bold", ha="left")
        ax.plot([x + 1.8, x + cw - 1.8], [y1 - 8.2, y1 - 8.2], color=HAIR, lw=0.45, zorder=3)
        fact_list(ax, x + 1.9, 23.0, facts[i], size=5.6)
        box(ax, x + 1.6, y0 + 2.0, cw - 3.2, 6.2, fc=tint, ec="none", lw=0, r=0.8, z=3)
        txt(ax, x + cw / 2, y0 + 5.1, chip, size=5.7, color=acc, weight="bold")
        if i < 3:
            arrow(ax, (x + cw + 0.7, 29.0), (xs[i + 1] - 0.7, 29.0), color=SUB, lw=0.6, ms=5.0)

    # stage 1: raw melody
    x = xs[0]
    roll_glyph(ax, x + 2.4, 29.0, 20.0, 15.0,
               [(0, 2, 64), (2, 1, 60), (3, 3, 59), (7, 2, 62), (9, 1, 57), (10, 4, 60)])
    ax.plot([x + 2.4, x + 22.4], [28.2, 28.2], color=RULE, lw=0.45, zorder=2)
    arrow(ax, (x + 21.0, 28.2), (x + 22.6, 28.2), color=RULE, lw=0.45, ms=4.0, z=2)
    txt(ax, x + 2.4, 26.4, "time", size=5.4, color=FAINT, ha="left")

    # stage 2: quantisation
    x = xs[1]
    ax.plot([x + 2.4, x + 9.2], [40.5, 40.5], color=TEAL, lw=1.6, solid_capstyle="butt", zorder=4)
    ax.plot([x + 10.2, x + 22.0], [40.5, 40.5], color=TEAL, lw=1.6, solid_capstyle="butt", zorder=4)
    ax.plot([x + 9.2, x + 10.2], [40.5, 40.5], color=AMBER, lw=0.6, ls=(0, (1.6, 1.4)), zorder=5)
    txt(ax, x + 9.7, 43.2, "gap", size=5.4, color=AMBER)
    for g in range(17):
        xx = x + 2.4 + g * 1.225
        ax.plot([xx, xx], [30.5, 33.0 if g % 4 == 0 else 31.8], color=SUB, lw=0.45, zorder=3)
    ax.plot([x + 2.4, x + 22.0], [30.5, 30.5], color=RULE, lw=0.45, zorder=2)
    txt(ax, x + 2.4, 27.2, "16th grid", size=5.4, color=FAINT, ha="left")

    # stage 3: tokenisation
    x = xs[2]
    token_strip(ax, x + 2.4, 33.0, 20.0, 7.0, [1, 1, 44, 0, 0, 0, 40, 0], show=True, fs=5.0)
    txt(ax, x + 12.4, 43.4, "MIDI 64 → token 44", size=5.6, color=BLUE)
    txt(ax, x + 2.4, 30.6, "token = 4 + pitch − 24", size=5.4, color=FAINT, ha="left")

    # stage 4: sliding windows
    x = xs[3]
    ax.add_patch(Rectangle((x + 2.4, 40.0), 20.0, 3.0, facecolor=GRAY_T,
                           edgecolor=HAIR, linewidth=0.4, zorder=3))
    txt(ax, x + 2.4, 44.6, "one song", size=5.4, color=FAINT, ha="left")
    for dx, tint in [(0.0, AMBER_T), (5.0, "#F4DFB4"), (10.0, AMBER_T)]:
        ax.add_patch(FancyBboxPatch((x + 2.4 + dx, 31.6), 10.0, 6.4,
                                    boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor=tint, edgecolor=AMBER, linewidth=0.45, zorder=4))
    ax.plot([x + 2.4, x + 12.4], [29.6, 29.6], color=AMBER, lw=0.5, zorder=4)
    ax.plot([x + 2.4, x + 2.4], [29.0, 30.2], color=AMBER, lw=0.5, zorder=4)
    ax.plot([x + 12.4, x + 12.4], [29.0, 30.2], color=AMBER, lw=0.5, zorder=4)
    txt(ax, x + 7.4, 27.6, "L", size=5.6, color=AMBER)

    save(fig, "fig00_data_pipeline.png")


# ---------------------------------------------------------------------------
# Fig 1: token encoding
# ---------------------------------------------------------------------------
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_name(p):
    return f"{NOTE_NAMES[p % 12]}{p // 12 - 1}"


def fig01():
    z = np.load(ROOT / "research/data/bimmuda_long_1024/windows.npz")
    rows = [json.loads(l) for l in open(ROOT / "research/data/bimmuda_long_1024/windows.jsonl", encoding="utf8")]
    idx = next(i for i, r in enumerate(rows) if r["window_id"] == "2024_4#336")
    tokens = z["tokens"][idx].astype(int)[:32]
    segs = token_note_segments(tokens)
    notes = [(s0, e0 - s0, p) for s0, e0, p in segs]
    pitches = [p for _, _, p in segs]
    ymin, ymax = min(pitches) - 2, max(pitches) + 3

    fig = plt.figure(figsize=(5.8, 4.3))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.05, 1.05, 0.72], hspace=0.58)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2])

    # (a) piano roll
    ax1.add_patch(Rectangle((0, ymin), 16, ymax - ymin, facecolor="#FAFBFC",
                            edgecolor="none", zorder=0))
    draw_notes(ax1, notes, 0, 32, (ymin, ymax), BLUE, height=0.62)
    for b in range(4, 32, 4):
        ax1.axvline(b, color="#E4E9EE", lw=0.35, zorder=0)
    ax1.axvline(16, color=RULE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax1.set_ylabel("MIDI pitch", fontsize=7.0, labelpad=2)
    ticks = np.arange(56, 67, 2)
    ax1.set_yticks(ticks)
    ax1.set_yticklabels([f"{p} ({midi_name(p)})" for p in ticks])
    ax1.tick_params(labelbottom=False, labelsize=6.4, length=2)
    ax1.text(8, ymax - 0.25, "bar 1", ha="center", va="top", fontsize=6.0, color=SUB)
    ax1.text(24, ymax - 0.25, "bar 2", ha="center", va="top", fontsize=6.0, color=SUB)
    ax1.text(0.4, ymin + 0.35, "window 2024_4#336 (I Had Some Help)", ha="left", va="bottom",
             fontsize=5.8, color=FAINT)
    panel(ax1, "a", x=-0.115, y=1.02)

    # (b) token strip
    ax2.set_ylim(0, 1.62)
    token_strip(ax2, 0, 0, 32, 1.0, tokens, show=True, fs=5.6, lw=0.3)
    ax2.annotate("onset 44 = E4 (MIDI 64)", xy=(2.5, 1.02), xytext=(0.3, 1.42), fontsize=6.0,
                 color=BLUE, ha="left", arrowprops=dict(arrowstyle="->", lw=0.5, color=BLUE,
                                                       shrinkA=0, shrinkB=1))
    ax2.annotate("HOLD 0", xy=(4.5, 1.02), xytext=(6.6, 1.20), fontsize=6.0,
                 color=SUB, ha="left", arrowprops=dict(arrowstyle="->", lw=0.5, color=RULE,
                                                       shrinkA=0, shrinkB=1))
    ax2.annotate("REST 1", xy=(25.0, 1.02), xytext=(21.6, 1.38), fontsize=6.0,
                 color=FAINT, ha="left", arrowprops=dict(arrowstyle="->", lw=0.5, color=RULE,
                                                         shrinkA=0, shrinkB=1))
    ax2.axvline(16, color=RULE, lw=0.6, ls=(0, (3, 2)), zorder=5)
    ax2.set_yticks([])
    ax2.set_xlim(0, 32)
    ax2.set_xticks(np.arange(0, 33, 8))
    ax2.tick_params(labelsize=6.4, length=2)
    ax2.set_xlabel("16th-note grid position (32 cells = 2 bars = 8 beats)", fontsize=6.8, labelpad=2)
    for sp in ["left", "top", "right"]:
        ax2.spines[sp].set_visible(False)
    ax2.spines["bottom"].set_color("#334155")
    ax2.spines["bottom"].set_linewidth(0.55)
    panel(ax2, "b", x=-0.115, y=1.02)

    # (c) vocabulary
    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, 1.0)
    ax3.axis("off")
    specials = [("0", "HOLD", BLUE_T, "#2F4A63"), ("1", "REST", "white", FAINT),
                ("2", "PAD", "#DDE3EA", SUB), ("3", "MASK", MASKC, "#35424F")]
    for j, (val, name, fc, tc) in enumerate(specials):
        x = 0.5 + j * 5.0
        ax3.add_patch(Rectangle((x, 0.34), 4.2, 0.38, facecolor=fc, edgecolor=HAIR, lw=0.4))
        ax3.text(x + 2.1, 0.53, val, ha="center", va="center", fontsize=5.6, color=tc)
        ax3.text(x + 2.1, 0.16, name, ha="center", va="center", fontsize=5.4, color=SUB)
    ax3.text(0.5, 0.92, "special tokens", ha="left", va="center", fontsize=5.8, color=SUB)
    x0, x1 = 28.0, 99.0
    cmap = plt.get_cmap("Blues")
    for k in range(84):
        ax3.add_patch(Rectangle((x0 + k * (x1 - x0) / 84.0, 0.27), (x1 - x0) / 84.0 + 0.05, 0.52,
                                facecolor=cmap(0.26 + 0.68 * k / 83.0), edgecolor="none"))
    ax3.add_patch(Rectangle((x0, 0.27), x1 - x0, 0.52, facecolor="none", edgecolor=HAIR, lw=0.4))
    ax3.text((x0 + x1) / 2, 0.92, "pitch onsets: token = 4 + MIDI pitch − 24",
             ha="center", va="center", fontsize=5.8, color=BLUE)
    for x, lab in [(x0, "4 = MIDI 24"), ((x0 + x1) / 2, "46 = MIDI 66"), (x1, "88 = MIDI 108")]:
        ax3.plot([x, x], [0.22, 0.27], color=RULE, lw=0.4)
        ax3.text(x, 0.13, lab, ha="center", va="top", fontsize=5.2, color=SUB)
    panel(ax3, "c", x=-0.115, y=0.96)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.965, bottom=0.04)
    save(fig, "fig01_encoding.png")


# ---------------------------------------------------------------------------
# Fig 2: denoiser architecture
# ---------------------------------------------------------------------------
def fig02():
    fig, ax = canvas(5.8, 6.6)
    W = 5.8 / UNIT
    cx = W / 2

    # ---- input ------------------------------------------------------------
    box(ax, 3.0, 120.0, W - 6.0, 9.0, fc="white", ec=HAIR, lw=0.55, r=1.0)
    txt(ax, 6.0, 126.2, "input tokens", size=6.6, weight="bold", ha="left")
    txt(ax, 6.0, 122.4, r"$x_t \in \{0,\dots,88\}^{L}$,  $L = 1024$ (64 bars)",
        size=6.0, color=SUB, ha="left")
    strip = [44, 0, 0, 1, 40, 0, 0, 39, 0, 0, 1, 1, 40, 0, 0, 0]
    masked = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    token_strip(ax, 68.0, 123.6, 41.0, 4.8, strip, masked=masked, lw=0.3)
    txt(ax, 68.0, 121.6, "grey = MASK, to be denoised", size=5.2, color=FAINT, ha="left")
    arrow(ax, (cx, 120.0), (cx, 117.2))

    # ---- embeddings -------------------------------------------------------
    box(ax, 3.0, 96.0, W - 6.0, 20.0, fc=TINT, ec=HAIR, lw=0.55, r=1.0)
    emb = [("token", "89 \u00d7 192", 1), ("position", "1024 \u00d7 192", 2),
           ("bar phase", "16 \u00d7 192", 3), ("diffusion step", "129 \u00d7 192", 4)]
    for (name, shape, seed), x in zip(emb, [3.0, 31.0, 59.0, 87.0]):
        box(ax, x, 100.0, 24.0, 13.4, fc="white", ec=HAIR, lw=0.5, r=0.8)
        matrix_glyph(ax, x + 2.5, 108.6, 19.0, 3.8, BLUE, rows=3, cols=9, seed=seed)
        txt(ax, x + 12.0, 105.8, name, size=6.2, weight="bold")
        txt(ax, x + 12.0, 102.8, shape, size=5.6, color=FAINT)
    for x in [29.0, 57.0, 85.0]:
        ax.add_patch(Circle((x, 110.5), 1.7, facecolor="white", edgecolor=RULE, lw=0.5, zorder=5))
        txt(ax, x, 110.5, "+", size=7.0, color=SUB, weight="bold")
    txt(ax, cx, 98.4, "summed per position  \u2192  hidden state  1024 \u00d7 192",
        size=5.8, color=SUB)
    arrow(ax, (cx, 96.0), (cx, 93.2))

    # ---- hybrid denoiser --------------------------------------------------
    box(ax, 3.0, 31.0, W - 6.0, 61.0, fc="white", ec=RULE, lw=0.6, r=1.2, ls=(0, (3.2, 2.0)))
    txt(ax, 6.0, 88.4, "Hybrid denoiser", size=6.8, weight="bold", ha="left")
    txt(ax, 28.5, 88.4, r"$f_\theta(x_t, t)$,  $d = 192$, 4 heads, 2.59M parameters",
        size=6.0, color=SUB, ha="left")
    ax.plot([5.0, W - 5.0], [85.4, 85.4], color=HAIR, lw=0.4, zorder=3)

    # conv stem
    txt(ax, 6.0, 82.2, "stem: 3 \u00d7 dilated residual Conv1d (kernel 3, FiLM on t)",
        size=6.2, weight="bold", color=BLUE, ha="left")
    conv_x = [5.0, 41.5, 78.0]
    for x, d in zip(conv_x, [1, 2, 4]):
        box(ax, x, 64.0, 33.0, 15.0, fc="white", ec=HAIR, lw=0.5, r=0.8)
        txt(ax, x + 16.5, 76.6, f"dilation $d = {d}$", size=6.0, weight="bold")
        conv_glyph(ax, x + 3.5, 67.4, 26.0, 6.4, d)
        txt(ax, x + 16.5, 65.6, "GELU + LayerNorm, residual", size=5.4, color=FAINT)
    for x1, x2 in zip(conv_x[:-1], conv_x[1:]):
        arrow(ax, (x1 + 33.0 + 0.4, 71.5), (x2 - 0.4, 71.5), lw=0.55, ms=4.6)
    arrow(ax, (cx, 64.0), (cx, 61.4))

    # transformer encoder
    txt(ax, 6.0, 58.8, "4 \u00d7 bidirectional Transformer encoder (pre-norm)",
        size=6.2, weight="bold", color=BLUE, ha="left")
    box(ax, 5.0, 31.0, 68.0, 25.0, fc="white", ec=HAIR, lw=0.5, r=0.8)
    rows = [(49.9, 4.4, "multi-head self-attention (4 heads)", BLUE_T),
            (44.7, 2.8, "add & norm", TINT),
            (37.9, 4.4, "FFN 192 \u2192 768 \u2192 192, GELU", BLUE_T),
            (32.7, 2.8, "add & norm", TINT)]
    for yy, hh, lab, fc in rows:
        box(ax, 17.0, yy, 50.0, hh, fc=fc, ec=BLUE_L, lw=0.45, r=0.6)
        txt(ax, 42.0, yy + hh / 2, lab, size=5.8)
    for y1, y2 in [(49.9, 47.5), (44.7, 42.3), (37.9, 35.5)]:
        arrow(ax, (42.0, y1), (42.0, y2), lw=0.5, ms=4.4)
    for ytop, ymid in [(55.2, 46.1), (42.3, 34.1)]:
        ax.plot([11.0, 11.0], [ytop, ymid], color=RULE, lw=0.5, ls=(0, (1.8, 1.6)), zorder=3)
        ax.plot([11.0, 16.2], [ymid, ymid], color=RULE, lw=0.5, ls=(0, (1.8, 1.6)), zorder=3)
        arrow(ax, (16.2, ymid), (17.0, ymid), color=RULE, lw=0.5, ms=4.2)
        txt(ax, 8.6, ymid, "+", size=6.4, color=SUB)

    # attention inset
    box(ax, 77.0, 31.0, 34.0, 25.0, fc="white", ec=HAIR, lw=0.5, r=0.8)
    n = 16
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    M = np.exp(-((ii - jj) ** 2) / 14.0) + 0.5 * np.exp(-((ii - jj - 6) ** 2) / 6.0) * (ii > jj)
    ax.imshow(M / M.max(), extent=(80.0, 108.0, 36.0, 49.0), origin="lower", cmap="Blues",
              vmin=0, vmax=1, aspect="auto", zorder=3)
    ax.add_patch(Rectangle((80.0, 36.0), 28.0, 13.0, facecolor="none", edgecolor=HAIR,
                           linewidth=0.4, zorder=4))
    txt(ax, 94.0, 52.4, "attention weights", size=5.6, color=SUB)
    txt(ax, 94.0, 33.4, "all-to-all over 1024 positions", size=5.4, color=FAINT)
    arrow(ax, (cx, 31.0), (cx, 28.6))

    # ---- output head ------------------------------------------------------
    box(ax, 3.0, 19.5, 67.0, 9.0, fc="white", ec=RULE, lw=0.55, r=0.8)
    txt(ax, 36.5, 25.6, "LayerNorm  \u2192  Linear (192 \u2192 89)", size=6.4)
    txt(ax, 36.5, 22.0, "logits  1024 \u00d7 89", size=5.8, color=SUB)
    box(ax, 74.0, 19.5, 39.0, 9.0, fc="white", ec=HAIR, lw=0.5, r=0.8)
    txt(ax, 93.5, 26.2, r"per-position $\hat p_\theta(x_0\,|\,x_t)$", size=5.8, color=SUB)
    heights = [0.18, 0.34, 0.22, 0.92, 0.42, 0.26, 0.58, 0.30, 0.20, 0.12]
    cols = [GRAY_T, "white", GRAY_T] + [BLUE] * 7
    for j, (h, c) in enumerate(zip(heights, cols)):
        ax.add_patch(Rectangle((77.0 + j * 3.3, 20.6), 2.3, h * 3.8, facecolor=c,
                               edgecolor=HAIR if c != BLUE else "none", linewidth=0.35, zorder=3))
    ax.plot([77.0 + 3 * 3.3 + 1.15] * 2, [20.2, 24.8], color=AMBER, lw=0.7, zorder=4)

    elbow(ax, [(36.5, 19.5), (36.5, 17.6), (30.0, 17.6), (30.0, 16.2)])
    elbow(ax, [(93.5, 19.5), (93.5, 17.6), (86.0, 17.6), (86.0, 16.2)])

    # ---- objective / inference -------------------------------------------
    box(ax, 3.0, 2.0, 53.0, 14.0, fc="white", ec=HAIR, lw=0.55, r=0.8)
    txt(ax, 6.0, 13.0, "training objective (masked positions only)", size=6.2,
        weight="bold", ha="left")
    txt(ax, 6.0, 9.4, r"$\mathcal{L}(\theta)=\sum_{i \in M} w(t)\,(1+\lambda\,\mathbb{I}[x_0^{(i)} \geq 4])\,$"
                   r"$CE(\hat p_\theta(\cdot\,|\,x_t), x_0^{(i)})$", size=5.5, ha="left")
    txt(ax, 6.0, 4.6, r"$w(t)=\max(0,\,T-t-1)/T$; $\lambda=4$ (reconstruction) or $0$ (generation)",
        size=5.2, color=SUB, ha="left")

    box(ax, 60.0, 2.0, 53.0, 14.0, fc="white", ec=HAIR, lw=0.55, r=0.8)
    txt(ax, 63.0, 13.0, "inference", size=6.2, weight="bold", ha="left")
    txt(ax, 63.0, 9.6, "reconstruction: argmax at masked positions", size=5.5, ha="left")
    txt(ax, 63.0, 6.4, r"generation: 128 steps, reveal $k=\lceil n_{miss}/t \rceil$ positions",
        size=5.5, ha="left")
    txt(ax, 63.0, 3.4, "highest confidence first, top-k 20, temperature 1.0",
        size=5.5, color=SUB, ha="left")

    save(fig, "fig02_architecture.png")


# Fig 3: diffusion process
# ---------------------------------------------------------------------------
def fig03():
    z = np.load(ROOT / "research/data/bimmuda_long_1024/windows.npz")
    rows = [json.loads(l) for l in open(ROOT / "research/data/bimmuda_long_1024/windows.jsonl", encoding="utf8")]
    idx = next(i for i, r in enumerate(rows) if r["window_id"] == "2024_4#336")
    tokens = z["tokens"][idx][:64].astype(int)
    rng = np.random.default_rng(2026)

    fig = plt.figure(figsize=(5.8, 4.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.0], width_ratios=[1.52, 1.0],
                          hspace=0.44, wspace=0.22)

    # (a) forward masking
    ax = fig.add_subplot(gs[0, :])
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    for row, lev in enumerate(levels):
        y = len(levels) - 1 - row
        hide = rng.random(len(tokens)) < lev if lev > 0 else np.zeros(len(tokens), bool)
        token_strip(ax, 0, y, len(tokens), 0.84, tokens, masked=hide, lw=0.18)
        ax.text(-1.4, y + 0.42, rf"$t/T = {lev:.2f}$", ha="right", va="center", fontsize=6.4)
        ax.text(65.4, y + 0.42, f"{int(hide.sum()):2d} / 64 masked", ha="left", va="center",
                fontsize=5.8, color=SUB)
    ax.annotate("", xy=(81.0, 0.35), xytext=(81.0, 4.5),
                arrowprops=dict(arrowstyle="-|>", color=SUB, lw=0.6, mutation_scale=5))
    ax.text(82.6, 2.4, "forward: mask with probability $t/T$", rotation=90, ha="center",
            va="center", fontsize=5.8, color=SUB)
    ax.set_xlim(-12, 90)
    ax.set_ylim(-0.3, 5.95)
    ax.set_yticks([])
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.tick_params(labelsize=6.4, length=2)
    ax.set_xlabel("16th-note grid position (64 cells = 4 bars)", fontsize=6.8, labelpad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    panel(ax, "a", x=-0.075, y=1.06)
    ax.legend(handles=[Patch(facecolor=MASKC, label="MASK"),
                       Patch(facecolor=BLUE, label="onset"),
                       Patch(facecolor=BLUE_T, label="HOLD"),
                       Patch(facecolor="white", edgecolor=HAIR, label="REST")],
              loc="upper center", bbox_to_anchor=(0.42, 1.0), ncol=4,
              fontsize=6.0, handlelength=0.9, columnspacing=1.2)

    # (b) one reverse step
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 66)
    ax2.set_aspect("equal")
    ax2.axis("off")
    panel(ax2, "b", x=-0.02, y=1.02)
    seg = tokens[16:32].copy()
    rng2 = np.random.default_rng(7)
    hide_mask = rng2.random(16) < 0.5
    token_strip(ax2, 6.0, 56.0, 88.0, 5.0, seg, masked=hide_mask, lw=0.25)
    txt(ax2, 3.0, 58.5, r"$x_t$", size=6.4, ha="right")
    txt(ax2, 94.0, 63.4, r"repeat for $t = T, T-1, \dots, 1$", size=5.6, color=SUB, ha="right")
    arrow(ax2, (50.0, 56.0), (50.0, 51.6), lw=0.55, ms=4.6)
    box(ax2, 18.0, 42.0, 64.0, 9.4, fc=BLUE_T, ec=BLUE_L, lw=0.5, r=0.8)
    txt(ax2, 50.0, 48.2, r"denoiser $f_\theta(x_t, t)$", size=6.2, weight="bold", color=BLUE)
    txt(ax2, 50.0, 44.6, r"predicts $x_0$ at every position", size=5.6, color=SUB)
    arrow(ax2, (50.0, 42.0), (50.0, 38.6), lw=0.55, ms=4.6)
    box(ax2, 12.0, 21.0, 76.0, 17.0, fc="white", ec=HAIR, lw=0.5, r=0.8)
    rng3 = np.random.default_rng(11)
    H = rng3.random((6, 16))
    H[:, hide_mask] *= 1.25
    ax2.imshow(np.clip(H, 0, 1), extent=(15.0, 85.0, 22.6, 33.4), origin="lower", cmap="Blues",
               vmin=0, vmax=1.2, aspect="auto", zorder=3)
    col_idx = int(np.flatnonzero(hide_mask)[0])
    ax2.add_patch(Rectangle((15.0 + col_idx * 70 / 16, 22.6), 70 / 16, 10.8, facecolor="none",
                            edgecolor=AMBER, lw=0.8, zorder=4))
    txt(ax2, 50.0, 35.6, r"per-position $\hat p_\theta(x_0\,|\,x_t)$", size=5.6, color=SUB)
    arrow(ax2, (30.0, 21.0), (26.0, 17.8), color=RULE, lw=0.55, ms=4.6)
    arrow(ax2, (70.0, 21.0), (74.0, 17.8), color=RULE, lw=0.55, ms=4.6)
    box(ax2, 6.0, 9.4, 44.0, 8.2, fc=TINT, ec=HAIR, lw=0.5, r=0.8)
    txt(ax2, 28.0, 14.6, "stay MASK", size=6.0, weight="bold", color=SUB)
    txt(ax2, 28.0, 11.4, r"probability $(t-1)/t$", size=5.6, color=SUB)
    box(ax2, 52.0, 9.4, 44.0, 8.2, fc=BLUE_T, ec=BLUE_L, lw=0.5, r=0.8)
    txt(ax2, 74.0, 14.6, r"reveal $x_0 \sim \hat p_\theta$", size=6.0, weight="bold", color=BLUE)
    txt(ax2, 74.0, 11.4, r"probability $1/t$", size=5.6, color=SUB)
    arrow(ax2, (28.0, 9.4), (40.0, 5.6), color=RULE, lw=0.55, ms=4.6)
    arrow(ax2, (74.0, 9.4), (62.0, 5.6), color=RULE, lw=0.55, ms=4.6)
    out = seg.copy()
    out[hide_mask] = MASK
    out[col_idx] = 44
    masked_out = hide_mask.copy()
    masked_out[col_idx] = False
    token_strip(ax2, 6.0, 1.0, 88.0, 4.4, out, masked=masked_out, lw=0.25)
    txt(ax2, 3.0, 3.2, r"$x_{t-1}$", size=6.4, ha="right")

    # (c) reveal schedule
    ax3 = fig.add_subplot(gs[1, 1])
    lightgrid(ax3)
    T, L = 128, 1024
    rng4 = np.random.default_rng(5)
    steps = np.arange(T, -1, -1)
    n = L
    conf = {T: 1.0}
    for t in range(T, 0, -1):
        n -= int(np.ceil(n / t))
        conf[t - 1] = max(n, 0) / L
    n = L
    rand = {T: 1.0}
    for t in range(T, 0, -1):
        n -= int(rng4.binomial(n, 1.0 / t))
        rand[t - 1] = max(n, 0) / L
    ax3.plot(steps, [rand[t] for t in steps], color=BLUE, lw=1.1, label="random ancestral")
    ax3.plot(steps, [conf[t] for t in steps], color=AMBER, lw=1.1, ls=(0, (3, 1.6)),
             label="confidence top-k")
    ax3.set_xlim(T + 2, 0)
    ax3.set_ylim(-0.04, 1.06)
    ax3.set_xticks([128, 96, 64, 32, 0])
    ax3.tick_params(labelsize=6.4, length=2)
    ax3.set_xlabel("reverse step $t$", fontsize=6.8, labelpad=2)
    ax3.set_ylabel("remaining masked fraction", fontsize=6.6, labelpad=2)
    ax3.legend(loc="upper right", fontsize=5.8, handlelength=1.4, labelspacing=0.3)
    ax3.text(0.04, 0.08, "both rules reveal\n$n_{miss}/t$ positions per step",
             transform=ax3.transAxes, ha="left", va="bottom", fontsize=5.6, color=SUB)
    panel(ax3, "c", x=-0.26, y=1.03)
    save(fig, "fig03_diffusion.png")


# ---------------------------------------------------------------------------
# Fig 4: reconstruction metrics
# ---------------------------------------------------------------------------
def fig04():
    prog = load_summary(ROOT / "research/runs/long_prog_1024_full/summary.csv")
    direct = load_summary(ROOT / "research/runs/long_eval_final/summary.csv")
    levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    x = [10, 25, 50, 75, 90]

    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.75))
    fig.subplots_adjust(wspace=0.33, hspace=0.42, left=0.09, right=0.985, top=0.95, bottom=0.1)

    ax = axes[0, 0]
    lightgrid(ax)
    for key, label, col, mk in [
        ("token_acc", "Token acc.", GRAY, "D"),
        ("pitch_onset_acc", "Pitch acc.", BLUE, "o"),
        ("note_f1", "Note F1", ORANGE, "v"),
        ("struct_corr", "Struct. corr.", GREEN, "s"),
        ("key_match", "Key match", YELLOW, "^"),
    ]:
        ax.plot(x, [prog[("test", l)][key] for l in levels], marker=mk, color=col, label=label, ms=3.2)
    ax.set_xticks(x)
    ax.set_xlabel("Mask ratio (%)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.04)
    ax.legend(loc="lower left", ncol=2, fontsize=6.4, bbox_to_anchor=(-0.01, -0.02))
    panel(ax, "a")

    ax = axes[0, 1]
    lightgrid(ax)
    for split, label, col in [("val", "Validation", GREEN), ("test", "Test", BLUE),
                              ("onerepublic", "OneRepublic", ORANGE)]:
        ax.plot(x, [prog[(split, l)]["pitch_onset_acc"] for l in levels], marker="o", color=col, label=label, ms=3.2)
    ax.plot(x, [direct[("test", l)]["pitch_onset_acc"] for l in levels], marker="o", ls="--",
            color="#9AA3AD", label="Direct 1024 (test)", ms=3.0)
    ax.set_xticks(x)
    ax.set_xlabel("Mask ratio (%)")
    ax.set_ylabel("Pitch onset accuracy")
    ax.set_ylim(0.2, 0.92)
    ax.legend(loc="lower left", fontsize=6.4)
    panel(ax, "b")

    ax = axes[1, 0]
    lightgrid(ax)
    for split, label, col in [("test", "Test", BLUE), ("onerepublic", "OneRepublic", ORANGE)]:
        ax.plot(x, [prog[(split, l)]["struct_corr"] for l in levels], marker="s", color=col, label=f"{label} struct. corr.", ms=3.2)
        ax.plot(x, [prog[(split, l)]["key_match"] for l in levels], marker="^", ls="--", color=col,
                alpha=0.75, label=f"{label} key match", ms=3.0)
    ax.set_xticks(x)
    ax.set_xlabel("Mask ratio (%)")
    ax.set_ylabel("Correlation / match rate")
    ax.set_ylim(0.3, 1.03)
    ax.legend(loc="lower left", ncol=1, fontsize=6.2)
    panel(ax, "c")

    ax = axes[1, 1]
    lightgrid(ax)
    for split, label, col in [("test", "Test", BLUE), ("onerepublic", "OneRepublic", ORANGE)]:
        ax.plot(x, [prog[(split, l)]["dup_pred"] for l in levels], marker="o", color=col, label=f"{label} pred.", ms=3.2)
        tgt = prog[(split, levels[0])]["dup_target"]
        ax.axhline(tgt, color=col, ls=(0, (1.5, 1.5)), lw=0.9, alpha=0.9)
        ax.text(90, tgt + 0.014, f"{label} target {tgt:.2f}", color=col, fontsize=6.3, ha="right")
    ax.set_xticks(x)
    ax.set_xlabel("Mask ratio (%)")
    ax.set_ylabel("Exact duplicate bar ratio")
    ax.set_ylim(0, 0.7)
    ax.legend(loc="lower left", fontsize=6.4)
    panel(ax, "d")
    save(fig, "fig04_recon_metrics.png")


# ---------------------------------------------------------------------------
# Fig 5 / 6: reconstruction grids
# ---------------------------------------------------------------------------
def recon_grid(root, levels, n_bars, outname, metrics=None, color=BLUE, figsize=(6.6, 6.1)):
    x1 = n_bars * 16
    fig, axes = plt.subplots(len(levels), 3, figsize=figsize, sharex="col", sharey="row",
                             gridspec_kw=dict(wspace=0.1, hspace=0.14))
    fig.subplots_adjust(left=0.16, right=0.99, top=0.94, bottom=0.085)
    col_titles = ["Original", "Masked input", "Reconstruction"]
    for r, lev in enumerate(levels):
        base = root / f"level{lev}"
        ref = parse_midi(base / "reference.mid")
        noi = parse_midi(base / "noisy.mid")
        pre = parse_midi(base / "prediction.mid")
        allp = [p for _, _, p in ref + pre]
        ymin, ymax = min(allp) - 2, max(allp) + 2
        for c, notes in enumerate([ref, noi, pre]):
            ax = axes[r, c]
            draw_notes(ax, notes, 0, x1, (ymin, ymax), color if c != 1 else YELLOW, height=0.8)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=7.8, pad=4)
            if c == 0:
                if metrics and metrics.get(lev):
                    p, f1 = metrics[lev]
                    lab = f"{lev}%\nP {p:.2f}\nF1 {f1:.2f}"
                else:
                    lab = f"{lev}%"
                ax.set_ylabel(lab, rotation=0, ha="right", va="center", labelpad=14,
                              fontsize=6.6, linespacing=1.35)
            if r == len(levels) - 1:
                ax.set_xlabel("16th-note grid")
            ax.set_yticks(np.arange(45, 76, 5))
            for b in range(64, x1 + 1, 64):
                ax.axvline(b, color="#AEB6C0", lw=0.45, ls=(0, (3, 2)), alpha=0.7)
    save(fig, outname)


def fig05():
    root = ROOT / "docs/report/assets/reconstruction_test"
    metrics = {}
    for r in read_csv(root / "metrics.csv"):
        metrics[int(round(float(r["level"]) * 100))] = (float(r["pitch_acc"]), float(r["note_f1"]))
    recon_grid(root, [25, 50, 75, 90], 16, "fig05_recon_examples_test.png", metrics=metrics, color=BLUE)


def fig06():
    root = ROOT / "docs/report/assets/reconstruction_counting_stars"
    metrics = {}
    for r in read_csv(root / "metrics.csv"):
        metrics[int(round(float(r["level"]) * 100))] = (float(r["pitch_acc"]), float(r["note_f1"]))
    recon_grid(root, [25, 50, 75, 90], 12, "fig06_counting_stars.png", metrics=metrics, color=ORANGE)


# ---------------------------------------------------------------------------
# Fig 7: generated samples
# ---------------------------------------------------------------------------
def fig07():
    z = np.load(ROOT / "docs/report/data/generated_tokens.npz")
    tokens = z["tokens"]
    idx = read_csv(ROOT / "docs/report/assets/generated_1024/metrics.csv")
    picks = [0, 3, 5, 7]
    all_p = []
    for i in picks:
        all_p += [p for _, _, p in token_note_segments(tokens[i])]
    ymin, ymax = min(all_p) - 2, max(all_p) + 2
    fig, axes = plt.subplots(len(picks), 1, figsize=(6.6, 5.0), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.16))
    fig.subplots_adjust(left=0.13, right=0.99, top=0.97, bottom=0.085)
    for ax, i in zip(axes, picks):
        notes = [(s0, e0 - s0, p) for s0, e0, p in token_note_segments(tokens[i])]
        draw_notes(ax, notes, 0, 1024, (ymin, ymax), BLUE, height=0.78)
        for b in range(64, 1025, 64):
            ax.axvline(b, color="#DFE4EA", lw=0.35, zorder=0)
        r = idx[i]
        ax.set_ylabel(f"Sample {i:02d}\nseed {r['seed']}", rotation=0, ha="right",
                      va="center", labelpad=10, fontsize=6.6, linespacing=1.4)
        ax.text(1018, ymax - 1.2,
                f"density {float(r['density']):.2f}  ·  rest {float(r['rest_fraction']):.2f}  ·  range {r['pitch_span']}",
                ha="right", va="top", fontsize=6.3, color="#4D5661",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2), zorder=5)
    axes[-1].set_xlabel("16th-note grid (1024 cells = 64 bars ≈ 128.5 s at 120 BPM)")
    axes[-1].set_xticks(np.arange(0, 1025, 128))
    save(fig, "fig07_generated_samples.png")


# ---------------------------------------------------------------------------
# Fig 8: perturbation E069/E070
# ---------------------------------------------------------------------------
def fig08():
    base = ROOT / "docs/studies/noise-perturbation"
    e69 = read_csv(base / "E069/summary.csv")
    e70 = read_csv(base / "E070/summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.55))
    fig.subplots_adjust(wspace=0.48, left=0.075, right=0.99, top=0.86, bottom=0.21)

    ax = axes[0]
    lightgrid(ax)
    styles = {"pick": ("Symbol only", BLUE, "o"), "time": ("Reveal time only", YELLOW, "s"),
              "both": ("Both", GREEN, "^")}
    xs = [0, 1, 10, 51, 102]
    for kind, (label, col, mk) in styles.items():
        rows = [r for r in e69 if r["kind"] == kind and int(r["n"]) > 0]
        rows.sort(key=lambda r: int(r["n"]))
        xp = [xs.index(int(r["n"])) for r in rows]
        vals = [float(r["strict_f1"]) for r in rows]
        lo = [float(r["strict_f1"]) - float(r["strict_lo"]) for r in rows]
        hi = [float(r["strict_hi"]) - float(r["strict_f1"]) for r in rows]
        ax.errorbar(xp, vals, yerr=[lo, hi], marker=mk, color=col, lw=1.1, ms=3.1,
                    elinewidth=0.8, label=label)
    ax.axhline(1.0, color="#9AA3AD", ls=(0, (2, 2)), lw=0.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels([str(v) for v in xs])
    ax.set_xlabel("Resampled cells")
    ax.set_ylabel("Strict F1")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", fontsize=5.9, handlelength=1.0, borderaxespad=0.2)
    panel(ax, "a", x=-0.22)

    ax = axes[1]
    lightgrid(ax)
    stages = ["Q1", "Q2", "Q3", "Q4"]
    for prefix, label, col, mk in [("pick10", "Resample 10 cells", BLUE, "o"),
                                   ("force1", "Force-change 1 cell", ORANGE, "s")]:
        rows = [next(r for r in e70 if r["condition"] == f"{prefix}_{q}") for q in stages]
        vals = [float(r["strict_f1"]) for r in rows]
        lo = [float(r["strict_f1"]) - float(r["strict_lo"]) for r in rows]
        hi = [float(r["strict_hi"]) - float(r["strict_f1"]) for r in rows]
        ax.errorbar(range(4), vals, yerr=[lo, hi], marker=mk, color=col, lw=1.1, ms=3.1,
                    elinewidth=0.8, label=label)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1\n128–97", "Q2\n96–65", "Q3\n64–33", "Q4\n32–1"], fontsize=6.6)
    ax.set_xlabel("Generation stage (early → late)")
    ax.set_ylabel("Strict F1")
    ax.set_ylim(0.55, 1.03)
    ax.legend(loc="lower right", fontsize=5.9, handlelength=1.0, borderaxespad=0.2)
    panel(ax, "b", x=-0.22)

    ax = axes[2]
    lightgrid(ax)
    rows = [next(r for r in e70 if r["condition"] == f"pick10_{q}") for q in stages]
    bars = [float(r["bars_changed"]) for r in rows]
    ax.bar(range(4), bars, color=[BLUE, SKY, YELLOW, ORANGE], width=0.62, zorder=2)
    for i, v in enumerate(bars):
        ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=6.4)
    ax.set_xticks(range(4))
    ax.set_xticklabels(stages)
    ax.set_xlabel("Generation stage")
    ax.set_ylabel("Changed bars (of 64)")
    ax.set_ylim(0, 54)
    panel(ax, "c", x=-0.22)
    save(fig, "fig08_perturbation.png")


# ---------------------------------------------------------------------------
# Fig 9: repetition / motif statistics
# ---------------------------------------------------------------------------
def load_study_summary():
    out = {}
    for r in read_csv(ROOT / "docs/studies/melody-structure/04-generation/summary.csv"):
        out[(r["group"], r["metric"])] = (float(r["mean"]), float(r["lo"]), float(r["hi"]), int(r["n"]))
    return out


def fig09():
    s = load_study_summary()
    groups = ["real", "rec10", "rec25", "rec50", "rec75", "rec90", "gen"]
    glabels = ["Real", "10", "25", "50", "75", "90", "Gen"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6))
    fig.subplots_adjust(wspace=0.46, left=0.075, right=0.99, top=0.93, bottom=0.19)

    ax = axes[0]
    lightgrid(ax)
    x = np.arange(len(groups))
    for metric, label, col, mk in [("exact4", "4-bar exact", BLUE, "o"),
                                   ("rhythm4", "4-bar rhythm", ORANGE, "s")]:
        vals = [s[(g, metric)][0] for g in groups]
        lo = [s[(g, metric)][0] - s[(g, metric)][1] for g in groups]
        hi = [s[(g, metric)][2] - s[(g, metric)][0] for g in groups]
        ax.errorbar(x, vals, yerr=[lo, hi], marker=mk, color=col, lw=1.0, ms=2.9, elinewidth=0.7, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(glabels, fontsize=6.6)
    ax.set_xlabel("Mask ratio (%) / generated", fontsize=7.4)
    ax.set_ylabel("Repetition rate")
    ax.set_ylim(-0.02, 0.58)
    ax.legend(loc="upper right", fontsize=5.9, handlelength=1.0)
    panel(ax, "a", x=-0.22)

    ax = axes[1]
    lightgrid(ax)
    names = ["Keep", "Swap", "Hide"]
    vals = [66.05, 58.83, 50.15]
    bars = ax.bar(range(3), vals, color=[BLUE, YELLOW, ORANGE], width=0.6, zorder=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=6.4)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    ax.set_xlabel("Repeat cue condition")
    ax.set_ylabel("Pitch accuracy (%)")
    ax.set_ylim(0, 78)
    panel(ax, "b", x=-0.22)

    ax = axes[2]
    lightgrid(ax)
    cmp_ = load_json(ROOT / "demos/long_1024/metrics/compare.json")
    real = cmp_["real"]["1024"]
    gen = cmp_["generated"]["1024"]
    metrics = [("duplicate_ratio", "Dup.\nbar"), ("motif4_repetition", "4-bar\nmotif"),
               ("high_sim_ratio", "High-sim\npair"), ("long_high_sim_ratio", "Long\nhigh-sim")]
    xs = np.arange(len(metrics))
    w = 0.36
    rv = [real[k] for k, _ in metrics]
    gv = [gen[k] for k, _ in metrics]
    ax.bar(xs - w / 2, rv, width=w, color=GRAY, label="Real test", zorder=2)
    ax.bar(xs + w / 2, gv, width=w, color=ORANGE, label="Generated", zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([n for _, n in metrics], fontsize=6.3)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("Ratio (1024 tokens)")
    ax.set_xlabel("Structure metric")
    ax.legend(loc="upper right", fontsize=5.9)
    panel(ax, "c", x=-0.22)
    save(fig, "fig09_repetition.png")


# ---------------------------------------------------------------------------
# Fig 10: contour and rhythm
# ---------------------------------------------------------------------------
def fig10():
    s = load_study_summary()
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.75))
    fig.subplots_adjust(wspace=0.33, hspace=0.55, left=0.09, right=0.985, top=0.95, bottom=0.1)

    ax = axes[0, 0]
    lightgrid(ax)
    parts = [("peak", "Peak", BLUE), ("valley", "Valley", SKY),
             ("flat", "Flat / repeat", "#D5DBE2"), ("slope", "Monotone", YELLOW)]
    groups = ["real", "rec50", "gen"]
    labels = ["Real", "50% rec.", "Generated"]
    bottom = np.zeros(3)
    for key, label, col in parts:
        vals = np.array([s[(g, key)][0] for g in groups]) * 100
        ax.bar(range(3), vals, bottom=bottom, color=col, width=0.58, label=label,
               edgecolor="white", lw=0.4, zorder=2)
        bottom += vals
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Three-note group share (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2,
              handlelength=1.0, columnspacing=0.8)
    panel(ax, "a")

    ax = axes[0, 1]
    lightgrid(ax)
    ng = ["real", "rec10", "rec25", "rec50", "rec75", "rec90"]
    nl = ["Real", "10", "25", "50", "75", "90"]
    vals = [s[(g, "jump")][0] for g in ng]
    lo = [s[(g, "jump")][0] - s[(g, "jump")][1] for g in ng]
    hi = [s[(g, "jump")][2] - s[(g, "jump")][0] for g in ng]
    ax.errorbar(range(6), vals, yerr=[lo, hi], marker="o", color=BLUE, lw=1.1, ms=3.0,
                elinewidth=0.7, label="Reconstruction")
    ax.axhline(s[("real", "jump")][0], color=GRAY, ls=(0, (2, 2)), lw=0.8)
    ax.plot([6], [s[("gen", "jump")][0]], marker="D", color=ORANGE, ms=4.2, label="Generated")
    ax.set_xticks(range(7))
    ax.set_xticklabels(nl + ["Gen"], fontsize=6.6)
    ax.set_xlabel("Mask ratio (%) / generated")
    ax.set_ylabel("Mean interval around extrema (st.)")
    ax.set_ylim(2.5, 6.6)
    ax.legend(loc="upper left", fontsize=6.1)
    panel(ax, "b")

    ax = axes[1, 0]
    lightgrid(ax)
    rm = [("density", "Onsets/\nbeat"), ("offbeat", "Offbeat\nshare"),
          ("sustain", "Sustain\nrate"), ("silence", "Rest\nshare")]
    x = np.arange(len(rm))
    w = 0.25
    for j, (g, label, col) in enumerate([("real", "Real", GRAY), ("rec50", "50% rec.", BLUE), ("gen", "Generated", ORANGE)]):
        vals = [s[(g, k)][0] for k, _ in rm]
        ax.bar(x + (j - 1) * w, vals, width=w, color=col, label=label, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in rm], fontsize=6.2)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Value")
    ax.set_xlabel("Rhythm metric")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=6.0,
              handlelength=1.0, columnspacing=0.8)
    panel(ax, "c")

    ax = axes[1, 1]
    lightgrid(ax)
    rr = read_csv(ROOT / "docs/studies/melody-structure/04-generation/random_reveal/comparison.csv")
    rr_map = {r["metric"]: r for r in rr}
    metrics = [("density", "Onsets/beat"), ("sustain", "Sustain rate")]
    x = np.arange(2)
    w = 0.25
    conf = [float(rr_map[k]["confidence"]) for k, _ in metrics]
    rand = [float(rr_map[k]["random"]) for k, _ in metrics]
    realv = [s[("real", k)][0] for k, _ in metrics]
    ax.bar(x - w, realv, width=w, color=GRAY, label="Real", zorder=2)
    ax.bar(x, conf, width=w, color=BLUE, label="Confidence", zorder=2)
    ax.bar(x + w, rand, width=w, color=GREEN, label="Random reveal", zorder=2)
    for i, v in enumerate(conf):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.0)
    for i, v in enumerate(rand):
        ax.text(i + w, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.0)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in metrics], fontsize=6.6)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Value")
    ax.set_xlabel("Rhythm metric")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=6.0,
              handlelength=1.0, columnspacing=0.8)
    panel(ax, "d")
    save(fig, "fig10_contour_rhythm.png")


# ---------------------------------------------------------------------------
# Fig 11: long-range structure
# ---------------------------------------------------------------------------
def fig11():
    cmp_ = load_json(ROOT / "demos/long_1024/metrics/compare.json")
    real = cmp_["real"]["1024"]
    gen = cmp_["generated"]["1024"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6))
    fig.subplots_adjust(wspace=0.46, left=0.075, right=0.99, top=0.92, bottom=0.22)

    ax = axes[0]
    lightgrid(ax)
    keys = [("density", "Density"), ("rest_fraction", "Rest"),
            ("stepwise_ratio", "Stepwise"), ("key_mode_share", "Key")]
    x = np.arange(len(keys))
    w = 0.36
    ax.bar(x - w / 2, [real[k] for k, _ in keys], width=w, color=GRAY, label="Real test", zorder=2)
    ax.bar(x + w / 2, [gen[k] for k, _ in keys], width=w, color=ORANGE, label="Generated", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in keys], fontsize=6.6)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Value")
    ax.set_xlabel("Local statistic")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, fontsize=5.9,
              handlelength=1.0, columnspacing=0.8)
    panel(ax, "a", x=-0.22)

    ax = axes[1]
    lightgrid(ax)
    keys = [("duplicate_ratio", "Dup.\nbar"), ("motif4_repetition", "4-bar\nmotif"),
            ("high_sim_ratio", "High-sim\npair"), ("long_high_sim_ratio", "Long\nhigh-sim")]
    x = np.arange(len(keys))
    ax.bar(x - w / 2, [real[k] for k, _ in keys], width=w, color=GRAY, zorder=2)
    ax.bar(x + w / 2, [gen[k] for k, _ in keys], width=w, color=ORANGE, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in keys], fontsize=6.2)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("Ratio (1024 tokens)")
    ax.set_xlabel("Structure metric")
    panel(ax, "b", x=-0.22)

    ax = axes[2]
    lightgrid(ax)
    lags = [4, 8, 16, 32]
    ax.plot(lags, [real[f"lag{l}"] for l in lags], marker="o", color=GRAY, label="Real test", ms=3.2)
    ax.plot(lags, [gen[f"lag{l}"] for l in lags], marker="s", color=ORANGE, label="Generated", ms=3.2)
    ax.set_xticks(lags)
    ax.set_xlabel("Lag (bars)")
    ax.set_ylabel("Mean self-similarity")
    ax.set_ylim(0.28, 0.41)
    ax.legend(loc="lower right", fontsize=5.9)
    panel(ax, "c", x=-0.22)
    save(fig, "fig11_structure_long.png")


# ---------------------------------------------------------------------------
# Fig 12: window length
# ---------------------------------------------------------------------------
def fig12():
    data = load_json(ROOT / "demos/long_1024/metrics/window_length_compare.json")
    Ls = [r["L"] for r in data]
    x = np.arange(len(Ls))
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.5))
    fig.subplots_adjust(wspace=0.34, hspace=0.46, left=0.09, right=0.985, top=0.95, bottom=0.11)

    ax = axes[0, 0]
    lightgrid(ax)
    for level, label, col, mk in [(10, "10% mask", BLUE, "o"), (50, "50% mask", YELLOW, "s"),
                                  (90, "90% mask", ORANGE, "^")]:
        ax.plot(x, [r[f"test_{level}_pitch"] for r in data], marker=mk, color=col, label=label, ms=3.0)
    ax.plot(x[-1], 0.750, marker="*", color=GREEN, ms=8.5, ls="none", label="1024 progressive")
    ax.plot(x[-2], 0.630, marker="D", color=GREEN, ms=4.0, ls="none", label="512 (300 ep)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n{r['seconds']:.0f}s" for l, r in zip(Ls, data)], fontsize=6.4)
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Test pitch accuracy")
    ax.set_ylim(0.15, 0.84)
    ax.legend(loc="upper left", ncol=2, fontsize=5.8, handlelength=1.0, columnspacing=0.8)
    panel(ax, "a")

    ax = axes[0, 1]
    lightgrid(ax)
    for key, label, col, mk in [("test_10_token", "Token acc.", GRAY, "D"),
                                ("test_10_f1", "Note F1", ORANGE, "v"),
                                ("test_10_struct", "Struct. corr.", GREEN, "s")]:
        ax.plot(x, [r[key] for r in data], marker=mk, color=col, label=label, ms=3.0)
    ax.set_xticks(x)
    ax.set_xticklabels(Ls, fontsize=6.6)
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Score at 10% mask")
    ax.set_ylim(0.3, 1.03)
    ax.legend(loc="lower right", fontsize=5.9)
    panel(ax, "b")

    ax = axes[1, 0]
    lightgrid(ax)
    ax.plot(x, [r["gen_rhythm"] for r in data], marker="o", color=ORANGE, label="Generated", ms=3.2)
    ax.plot(x, [r["real_rhythm"] for r in data], marker="s", ls=(0, (3, 2)), color=GRAY, label="Real (same length)", ms=3.0)
    ax.set_xticks(x)
    ax.set_xticklabels(Ls, fontsize=6.6)
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("4-bar rhythm-motif repeat")
    ax.set_ylim(-0.02, 0.41)
    ax.legend(loc="upper left", fontsize=5.9)
    panel(ax, "c")

    ax = axes[1, 1]
    lightgrid(ax)
    ax.plot(x, [r["train_windows"] for r in data], marker="o", color=BLUE, label="Train windows", ms=3.2)
    ax.plot(x, [r["test_windows"] for r in data], marker="s", ls=(0, (3, 2)), color=GRAY, label="Test windows", ms=3.0)
    ax.set_yscale("log")
    for i, r in enumerate(data):
        ax.text(i, r["train_windows"] * 1.22, f"{r['train_windows']}", ha="center", fontsize=5.9)
    ax.set_xticks(x)
    ax.set_xticklabels(Ls, fontsize=6.6)
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Number of windows (log)")
    ax.set_ylim(30, 18000)
    ax.legend(loc="lower left", fontsize=5.9)
    panel(ax, "d")
    save(fig, "fig12_window_length.png")


# ---------------------------------------------------------------------------
# Fig 13: training curves
# ---------------------------------------------------------------------------
def fig13():
    runs = {
        "direct_rec": ROOT / "research/runs/long_rec_1024/history.json",
        "prog_rec": ROOT / "research/runs/long_prog_1024/history.json",
        "gen": ROOT / "research/runs/long_gen_1024/history.json",
    }
    hist = {k: load_json(p) for k, p in runs.items()}
    sel_prog = load_json(ROOT / "research/runs/long_prog_1024/selection_pitch.json")
    sel_gen = load_json(ROOT / "research/runs/long_gen_1024/selection_token.json")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.55))
    fig.subplots_adjust(wspace=0.44, left=0.075, right=0.99, top=0.93, bottom=0.2)

    ax = axes[0]
    lightgrid(ax)
    for name, label, col in [("direct_rec", "Direct 1024 (rec.)", "#9AA3AD"),
                             ("prog_rec", "Progressive (rec.)", BLUE),
                             ("gen", "Generation", ORANGE)]:
        h = hist[name]
        ax.plot([r["epoch"] for r in h], [r["val_loss"] for r in h], color=col, lw=1.2, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.legend(loc="upper right", fontsize=5.8)
    panel(ax, "a", x=-0.24)

    ax = axes[1]
    lightgrid(ax)
    h = hist["prog_rec"]
    ep = [r["epoch"] for r in h]
    for key, label, col in [("val_pitch_low", "10%", GREEN), ("val_pitch_mid", "50%", YELLOW),
                            ("val_pitch_high", "90%", ORANGE)]:
        ax.plot(ep, [r[key] for r in h], color=col, lw=1.1)
        ax.text(ep[-1] + 2.5, h[-1][key], label, color=col, fontsize=6.3, va="center", ha="left")
    ax.plot(sel_prog["epoch"], sel_prog["pitch_low"], marker="*", color=GREEN, ms=7.5, zorder=5)
    ax.axvline(sel_prog["epoch"], color="#9AA3AD", ls=(0, (2, 2)), lw=0.8)
    ax.text(sel_prog["epoch"] - 4, 1.12, f"selected ep {sel_prog['epoch']}", ha="right", va="bottom",
            fontsize=6.1, color="#4D5661", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation pitch CE")
    ax.set_ylim(0.8, 2.55)
    ax.set_xlim(0, 168)
    panel(ax, "b", x=-0.24)

    ax = axes[2]
    lightgrid(ax)
    h = hist["gen"]
    ep = [r["epoch"] for r in h]
    for key, label, col in [("val_low", "10%", GREEN), ("val_mid", "50%", YELLOW)]:
        ax.plot(ep, [r[key] for r in h], color=col, lw=1.1)
        ax.text(ep[-1] + 3, h[-1][key], label, color=col, fontsize=6.3, va="center", ha="left")
    ax.plot(sel_gen["epoch"], sel_gen["token_low"], marker="*", color=GREEN, ms=7.5, zorder=5)
    ax.axvline(sel_gen["epoch"], color="#9AA3AD", ls=(0, (2, 2)), lw=0.8)
    ax.text(sel_gen["epoch"] - 6, 1.25, f"selected ep {sel_gen['epoch']}", ha="right", va="bottom",
            fontsize=6.1, color="#4D5661", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation token CE")
    ax.set_ylim(0.25, 2.35)
    ax.set_xlim(0, 278)
    panel(ax, "c", x=-0.24)
    save(fig, "fig13_training_curves.png")


# ---------------------------------------------------------------------------
# Fig 14: scaling curves (digitized)
# ---------------------------------------------------------------------------
def fig14():
    d = load_json(ROOT / "docs/report/data/scaling_digitized.json")
    frac = d["data_fraction"]
    labels = d["model_params_label"]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.45))
    fig.subplots_adjust(wspace=0.34, hspace=0.46, left=0.1, right=0.985, top=0.95, bottom=0.11)

    ax = axes[0, 0]
    lightgrid(ax)
    vals = d["data_token_ce"]
    ax.plot(range(4), vals, marker="o", color=BLUE, ms=3.4)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.018, f"{v:.3f}", ha="center", fontsize=6.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{f:g}%" for f in frac])
    ax.set_xlabel("Training data fraction")
    ax.set_ylabel("Val. token CE (10% / 50%)")
    ax.set_ylim(0.54, 0.83)
    panel(ax, "a")

    ax = axes[0, 1]
    lightgrid(ax)
    vals = d["data_pitch"]
    ax.plot(range(4), vals, marker="o", color=GREEN, ms=3.4)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{f:g}%" for f in frac])
    ax.set_xlabel("Training data fraction")
    ax.set_ylabel("Val. 10% pitch accuracy")
    ax.set_ylim(0.57, 0.76)
    panel(ax, "b")

    ax = axes[1, 0]
    lightgrid(ax)
    vals = d["width_token_ce"]
    ax.plot(range(4), vals, marker="s", color=BLUE, ms=3.4)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.018, f"{v:.3f}", ha="center", fontsize=6.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Model parameters (width 96/128/192/256)")
    ax.set_ylabel("Val. token CE (10% / 50%)")
    ax.set_ylim(0.5, 0.9)
    panel(ax, "c")

    ax = axes[1, 1]
    lightgrid(ax)
    vals = d["width_pitch"]
    ax.plot(range(4), vals, marker="s", color=GREEN, ms=3.4)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Model parameters")
    ax.set_ylabel("Val. 10% pitch accuracy")
    ax.set_ylim(0.40, 0.81)
    panel(ax, "d")
    save(fig, "fig14_scaling.png")


FIGURES = {
    "fig00": fig00_pipeline, "fig01": fig01, "fig02": fig02, "fig03": fig03,
    "fig04": fig04, "fig05": fig05, "fig06": fig06, "fig07": fig07,
    "fig08": fig08, "fig09": fig09, "fig10": fig10, "fig11": fig11,
    "fig12": fig12, "fig13": fig13, "fig14": fig14,
}


if __name__ == "__main__":
    import sys

    wanted = [a for a in sys.argv[1:] if a in FIGURES] or list(FIGURES)
    for key in wanted:
        FIGURES[key]()
