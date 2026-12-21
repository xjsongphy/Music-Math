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
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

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
    "savefig.dpi": 600,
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
# Paper-figure kit (NeurIPS/ICML/CVPR conventions)
#   * thin dark outlines + pastel fills, one hue per module role
#   * tensor shapes written inside the boxes
#   * operator circles, curved residual bypasses, "x N" repeat markers
#   * dashed zoom lines, and a legend that defines the line semantics
# Units: 1 unit = 0.05 in on both axes (figures are authored at print size).
# ---------------------------------------------------------------------------
UNIT = 0.05

PB_INK = "#16181D"
PB_LINE = "#2E3440"
PB_GRAY = "#6B7280"
PB_HAIR = "#C8CFD8"

PB_MASK = "#C9D1DA"      # masked / unknown cell
PB_ONSET = "#2F4E79"     # pitch onset
PB_HOLD = "#8FB0D6"      # sustain
PB_REST = "#F2F5F8"      # rest

PB_EMB = "#F7DDE1"       # embeddings / input
PB_ATT = "#F8DDB5"       # attention
PB_FFN = "#CFE4F6"       # feed-forward / convolution
PB_NORM = "#FBF1C8"      # norm / add
PB_OUT = "#D5EBDB"       # output head
PB_NEUTRAL = "#F3F5F8"
PB_COND = "#E7DDF3"      # conditioning (diffusion step)


def canvas(w_in, h_in):
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, w_in / UNIT)
    ax.set_ylim(0, h_in / UNIT)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def pbox(ax, x, y, w, h, label, shape=None, fc=PB_NEUTRAL, ec=PB_LINE, lw=0.6, r=0.6,
         size=6.0, weight="normal", color=PB_INK, z=3, tsize=None, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=z))
    if shape:
        ax.text(x + w / 2, y + h * 0.64, label, fontsize=size, color=color, ha="center",
                va="center", fontweight=weight, zorder=z + 2)
        ax.text(x + w / 2, y + h * 0.30, shape, fontsize=tsize or size - 0.6, color=PB_GRAY,
                ha="center", va="center", zorder=z + 2)
    else:
        ax.text(x + w / 2, y + h / 2, label, fontsize=size, color=color, ha="center",
                va="center", fontweight=weight, zorder=z + 2)


def ptext(ax, x, y, s, size=6.0, color=PB_INK, weight="normal", ha="center", va="center",
          z=6, style="normal"):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
            zorder=z, fontstyle=style)


def op(ax, x, y, sym="+", r=1.5, lw=0.6, z=5):
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=PB_LINE, linewidth=lw, zorder=z))
    ax.text(x, y, sym, fontsize=6.6, color=PB_INK, ha="center", va="center", zorder=z + 1)


def parrow(ax, p1, p2, color=PB_LINE, lw=0.6, ms=5.0, rad=0.0, ls="-", z=3):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


def ppoly(ax, pts, color=PB_LINE, lw=0.6, ms=5.0, ls="-", z=3):
    ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw,
            linestyle=ls, solid_joinstyle="round", solid_capstyle="round", zorder=z)
    parrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=ms, z=z)


def tgrid(ax, x, y, w, h, colors, gap=0.14, z=4):
    n = len(colors)
    cw = w / n
    for i, c in enumerate(colors):
        ax.add_patch(Rectangle((x + i * cw + gap / 2, y + gap / 2), cw - gap, h - gap,
                               facecolor=c, edgecolor="none", zorder=z))


def tgrid2d(ax, x, y, size, cols, colors, gap=0.12, z=4):
    """Draw a token sequence as a square-ish block of cells (rows wrap)."""
    rows = int(np.ceil(len(colors) / cols))
    cell = size / cols
    for i, c in enumerate(colors):
        r, cc = divmod(i, cols)
        yy = y + (rows - 1 - r) * cell
        ax.add_patch(Rectangle((x + cc * cell + gap / 2, yy + gap / 2),
                               cell - gap, cell - gap, facecolor=c, edgecolor="none", zorder=z))


def tok_colors(tokens, masked=None):
    out = []
    for i, t in enumerate(tokens):
        t = int(t)
        if (masked is not None and masked[i]) or t == MASK:
            out.append(PB_MASK)
        elif t >= PITCH_BASE:
            out.append(PB_ONSET)
        elif t == HOLD:
            out.append(PB_HOLD)
        elif t == REST:
            out.append(PB_REST)
        else:
            out.append(PB_NEUTRAL)
    return out


def legend_row(ax, x, y, items, size=5.6, dx=26.0):
    """items: list of (kind, label) with kind in {arrow, dashed, plus, box}."""
    for k, (kind, label) in enumerate(items):
        cx = x + k * dx
        if kind == "arrow":
            parrow(ax, (cx, y), (cx + 5.0, y), lw=0.6, ms=4.6)
        elif kind == "dashed":
            ax.plot([cx, cx + 5.0], [y, y], color=PB_GRAY, lw=0.6, ls=(0, (2.2, 1.6)), zorder=3)
        elif kind == "plus":
            op(ax, cx + 2.5, y, r=1.3)
        elif kind == "cond":
            ax.plot([cx, cx + 5.0], [y, y], color="#8B5FBF", lw=0.6, ls=(0, (3, 1.4)), zorder=3)
        ptext(ax, cx + 6.6, y, label, size=size, color=PB_GRAY, ha="left")


def roll_glyph(ax, x, y, w, h, notes, color=PB_ONSET, z=3):
    ymin = min(p for _, _, p in notes) - 1
    ymax = max(p for _, _, p in notes) + 1
    for s, d, p in notes:
        yy = y + (p - ymin) / (ymax - ymin) * (h - 1.4) + 0.7
        ax.add_patch(Rectangle((x + s / 16.0 * w, yy - 0.55),
                               max(0.7, d / 16.0 * w), 1.1,
                               facecolor=color, edgecolor="none", zorder=z))


# ---------------------------------------------------------------------------
# Fig 0: data processing pipeline
# ---------------------------------------------------------------------------
def fig00_pipeline():
    fig, ax = canvas(5.8, 3.05)
    W = 5.8 / UNIT

    regions = [
        (2.0, "MIDI space", PB_EMB, 0.0),
        (41.0, "16th-note grid", PB_FFN, 0.0),
        (80.0, "token dataset", PB_OUT, 0.0),
    ]
    for x, title, fc, _ in regions:
        pbox(ax, x, 18.0, 34.0, 38.0, "", fc="white", ec=PB_HAIR, lw=0.6, r=1.0)
        ax.add_patch(FancyBboxPatch((x, 50.0), 34.0, 6.0,
                                    boxstyle="round,pad=0,rounding_size=1.0",
                                    facecolor=fc, edgecolor=PB_HAIR, linewidth=0.6, zorder=3))
        ptext(ax, x + 17.0, 53.0, title, size=6.2, weight="bold")

    # region 1: raw MIDI
    x = 2.0
    roll_glyph(ax, x + 3.0, 30.0, 28.0, 14.0,
               [(0, 2, 64), (2, 1, 60), (3, 3, 59), (7, 2, 62), (9, 1, 57), (10, 4, 60)],
               color=PB_ONSET)
    pbox(ax, x + 3.0, 21.0, 28.0, 7.0, "BiMMuDa lead melody", "1,153 IDs, 1,004 in 4/4",
         fc=PB_NEUTRAL, size=6.0)

    # region 2: grid
    x = 41.0
    for g in range(17):
        xx = x + 3.0 + g * 1.75
        ax.plot([xx, xx], [30.0, 46.0], color="#DCE3EB", lw=0.45, zorder=2)
        ax.plot([xx, xx], [30.0, 33.5 if g % 4 == 0 else 31.8], color=PB_GRAY, lw=0.5, zorder=3)
    ax.plot([x + 3.0, x + 31.0], [30.0, 30.0], color=PB_GRAY, lw=0.5, zorder=3)
    for s, d, p in [(0, 2, 64), (3, 1, 60), (4, 3, 59), (8, 2, 62), (11, 1, 57), (12, 3, 60)]:
        yy = 36.0 + (p - 56) / 9.0 * 7.0
        ax.add_patch(Rectangle((x + 3.0 + s * 1.75, yy), d * 1.75 - 0.3, 1.4,
                               facecolor=PB_ONSET, edgecolor="none", zorder=5))
    pbox(ax, x + 3.0, 21.0, 28.0, 7.0, "quantized note events", "4 cells per beat, gaps merged",
         fc=PB_NEUTRAL, size=6.0)

    # region 3: tokens — one integer per 16th-note step, shown as a 1-D sequence
    x = 80.0
    toks = [1, 1, 44, 0, 0, 0, 40, 0, 39, 0, 1, 1, 40, 0, 0, 0]
    cw, ch = 1.65, 4.2
    x0, y0 = x + 3.2, 38.0
    ptext(ax, x + 17.0, 47.2, "token sequence $x_0$: $L$ integers", size=5.4, color=PB_GRAY)
    for i, t in enumerate(toks):
        c = tok_colors([t])[0]
        cx = x0 + i * cw
        ax.add_patch(Rectangle((cx + 0.08, y0), cw - 0.16, ch,
                               facecolor=c, edgecolor="white", linewidth=0.4, zorder=4))
        txt_c = "white" if (t >= PITCH_BASE or t == MASK) else PB_INK
        ptext(ax, cx + cw / 2, y0 + ch / 2, str(t), size=4.4, color=txt_c)
    ptext(ax, x0, y0 - 2.3, "step 0", size=4.6, color=PB_GRAY, ha="left")
    ptext(ax, x0 + len(toks) * cw, y0 - 2.3, "step $L - 1$  ($L = 64$–$1024$)",
          size=4.6, color=PB_GRAY, ha="right")
    ptext(ax, x + 17.0, 32.0, "one integer per 16th-note grid cell", size=4.9, color=PB_GRAY)
    pbox(ax, x + 3.0, 21.0, 28.0, 7.0, "89-token vocabulary", "0-3 specials, 4-88 pitch onsets",
         fc=PB_NEUTRAL, size=6.0)

    parrow(ax, (36.6, 37.0), (40.4, 37.0), lw=0.6, ms=4.8)
    parrow(ax, (75.6, 37.0), (79.4, 37.0), lw=0.6, ms=4.8)
    ptext(ax, 19.0, 14.6, "filter: 4/4 only, at least 4 notes", size=5.8, color=PB_GRAY)
    ptext(ax, 58.0, 14.6, "encode: token = 4 + MIDI pitch - 24", size=5.8, color=PB_GRAY)
    ptext(ax, 97.0, 14.6, "windows: stride L/2", size=5.8, color=PB_GRAY)

    legend_row(ax, 4.0, 7.0, [("arrow", "data flow")], size=5.6, dx=26.0)
    pbox(ax, 26.0, 4.6, 30.0, 5.0, "artist-disjoint split", fc=PB_NEUTRAL, size=5.8)
    ptext(ax, 59.0, 7.1, "train 484 / val 59 / test 49 / OneRepublic 5 (L = 1024)",
          size=5.8, color=PB_GRAY, ha="left")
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
    pitches = [p for _, _, p in segs]
    pmin, pmax = min(pitches) - 1, max(pitches) + 1

    fig, ax = canvas(5.8, 5.0)
    X0, X1 = 22.0, 112.0
    CW = (X1 - X0) / 8.0
    band_h, tok_h = 12.0, 4.0
    ptext(ax, 2.0, 96.0, "(a)", size=8.2, weight="bold", ha="left")
    ptext(ax, 8.0, 96.0, "piano roll and token rows, one bar per two rows", size=6.0,
          color=PB_GRAY, ha="left")

    for k in range(4):
        ytop = 92.0 - k * 20.0
        ybot = ytop - band_h
        ax.add_patch(Rectangle((X0, ybot), X1 - X0, band_h, facecolor="#FAFBFC",
                               edgecolor=PB_HAIR, linewidth=0.4, zorder=1))
        ax.plot([X0 + 4 * CW, X0 + 4 * CW], [ybot, ytop], color=PB_GRAY, lw=0.5,
                ls=(0, (3, 2)), zorder=2)
        first = True
        for s0, e0, p in segs:
            a, b = max(s0, k * 8), min(e0, (k + 1) * 8)
            if b <= a:
                continue
            x = X0 + (a - k * 8) * CW
            w = (b - a) * CW
            y = ybot + 1.8 + (p - pmin) / (pmax - pmin) * (band_h - 3.6)
            ax.add_patch(Rectangle((x, y - 0.6), w - 0.25, 1.2, facecolor=PB_ONSET,
                                   edgecolor="none", zorder=3))
            if first:
                if x + w + 5.0 < X1:
                    ptext(ax, x + w + 0.9, min(y + 1.4, ytop - 1.1), str(p), size=5.0,
                          color=PB_GRAY, ha="left")
                else:
                    ptext(ax, x - 0.9, min(y + 1.4, ytop - 1.1), str(p), size=5.0,
                          color=PB_GRAY, ha="right")
                first = False
        ty = ybot - 1.4 - tok_h
        for c in range(8):
            t = int(tokens[k * 8 + c])
            ax.add_patch(Rectangle((X0 + c * CW + 0.12, ty), CW - 0.24, tok_h,
                                   facecolor=tok_colors([t])[0], edgecolor="none", zorder=3))
            ax.text(X0 + (c + 0.5) * CW, ty + tok_h / 2, str(t), ha="center", va="center",
                    fontsize=5.6, color="white" if t >= PITCH_BASE else PB_GRAY, zorder=4)
        bar = "bar 1" if k < 2 else "bar 2"
        ptext(ax, X0 - 2.0, ybot + band_h / 2, f"{bar}, beats {k % 2 * 4 + 1}-{k % 2 * 4 + 4}",
              size=5.4, color=PB_GRAY, ha="right")
        if k == 0:
            ptext(ax, X0 - 2.0, ty + tok_h / 2, "tokens", size=5.2, color=PB_HAIR, ha="right")

    ptext(ax, 2.0, 13.4, "(b)", size=8.2, weight="bold", ha="left")
    ptext(ax, 8.0, 13.4, "vocabulary", size=6.0, color=PB_GRAY, ha="left")
    specials = [("0", "HOLD", PB_HOLD, "white"), ("1", "REST", PB_REST, PB_GRAY),
                ("2", "PAD", PB_NEUTRAL, PB_GRAY), ("3", "MASK", PB_MASK, "white"),
                ("4-88", "onset", PB_ONSET, "white")]
    for j, (val, name, fc, tc) in enumerate(specials):
        x = 22.0 + j * 13.0
        ax.add_patch(Rectangle((x, 5.0), 11.0, 4.6, facecolor=fc, edgecolor=PB_HAIR, lw=0.4, zorder=3))
        ptext(ax, x + 5.5, 7.3, val, size=5.6, color=tc)
        ptext(ax, x + 5.5, 3.0, name, size=5.2, color=PB_GRAY)
    cmap = plt.get_cmap("Blues")
    gx0, gx1 = 90.0, 112.0
    for k in range(84):
        ax.add_patch(Rectangle((gx0 + k * (gx1 - gx0) / 84.0, 5.0), (gx1 - gx0) / 84.0 + 0.05, 4.6,
                               facecolor=cmap(0.26 + 0.68 * k / 83.0), edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((gx0, 5.0), gx1 - gx0, 4.6, facecolor="none", edgecolor=PB_HAIR,
                           linewidth=0.4, zorder=4))
    ptext(ax, (gx0 + gx1) / 2, 10.4, "token = 4 + MIDI pitch - 24", size=5.4, color=PB_ONSET)
    for x, lab in [(gx0, "24"), ((gx0 + gx1) / 2, "66"), (gx1, "108")]:
        ax.plot([x, x], [4.4, 5.0], color=PB_GRAY, lw=0.4, zorder=3)
        ptext(ax, x, 3.2, lab, size=5.0, color=PB_GRAY)
    save(fig, "fig01_encoding.png")


# Fig 2: denoiser architecture
# ---------------------------------------------------------------------------
def fig02():
    """Compact architecture schematic; operator order matches HybridDenoiser."""
    # Local style: keep the architecture legible at the report's text width.
    fig = plt.figure(figsize=(6.5, 4.2))
    ax = fig.add_axes([0.02, 0.025, 0.96, 0.95])
    ax.set(xlim=(0, 156), ylim=(0, 100))
    ax.axis("off")
    ink, muted = "#253241", "#5F6C79"
    local, local_fill = "#357C9B", "#E5F1F5"
    global_, global_fill = "#A97024", "#FCF1DE"
    cond, cond_fill = "#78549D", "#F1EAF8"
    neutral, neutral_fill = "#758392", "#F5F7F9"

    def txt(x, y, text, size=8.1, color=ink, weight="normal", ha="center"):
        ax.text(x, y, text, fontsize=size, color=color, fontweight=weight,
                fontfamily="Liberation Sans", ha=ha, va="center", zorder=7)

    def box(x, y, w, h, label, sub=None, fill=neutral_fill, edge=neutral,
            fs=8.0, subfs=7.0, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                  boxstyle="round,pad=0.13,rounding_size=0.7",
                                  facecolor=fill, edgecolor=edge, linewidth=0.75,
                                  zorder=4))
        txt(x+w/2, y+h/2+(1.45 if sub else 0), label, fs, weight=weight)
        if sub:
            txt(x+w/2, y+h/2-1.9, sub, subfs, muted)

    def arr(x0, y0, x1, y1, color=ink, dashed=False, lw=0.83, z=3):
        style = (0, (3, 2)) if dashed else "-"
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                    mutation_scale=7, color=color, linewidth=lw,
                                    linestyle=style, shrinkA=0, shrinkB=0, zorder=z))

    def line(xs, ys, color=ink, dashed=False, lw=0.78):
        ax.plot(xs, ys, color=color, linewidth=lw,
                linestyle=(0,(3,2)) if dashed else "-", zorder=2)

    def plus(x, y):
        ax.add_patch(Circle((x, y), 1.7, facecolor="white", edgecolor=ink,
                            linewidth=0.85, zorder=5))
        txt(x, y, "+", 9.0, weight="bold")

    def heading(x, title):
        txt(x, 97.2, title, 9.1, weight="bold", ha="left")

    heading(1, "(a) Hybrid denoiser")
    heading(70, "(b) Dilated conv block")
    heading(113, "(c) Transformer layer")
    line([67,67], [5,93], "#D6DCE1", lw=0.65)
    line([111,111], [5,93], "#D6DCE1", lw=0.65)

    # (a) Overall network. Tensor dimensions are schematic, not pixel arrays.
    cx = 31.5
    txt(cx, 89.6, r"Noisy tokens $x_t$   ($L$)", 8.4, weight="bold")
    arr(cx, 87.1, cx, 84.4)
    ax.add_patch(FancyBboxPatch((1.5, 64.0), 60.0, 20.4,
                                boxstyle="round,pad=0.2,rounding_size=0.8",
                                facecolor="#FBFCFD", edgecolor="#BAC4CC",
                                linewidth=0.8, zorder=1))
    txt(cx, 81.6, "Learned embeddings", 8.0, weight="bold")
    for x, lab, sub, fc, ec in [
        (3.5, "Token", "89", neutral_fill, neutral),
        (17.5, "Position", "1,024", neutral_fill, neutral),
        (31.5, "Bar phase", "16", neutral_fill, neutral),
        (45.5, "Step", "129", cond_fill, cond),
    ]:
        box(x, 71.4, 12.1, 7.6, lab, sub, fc, ec, fs=7.4, subfs=7.0)
        line([x+6.05,x+6.05],[71.4,69.0], neutral if lab!="Step" else cond)
    line([9.55,51.55],[69,69],neutral)
    arr(cx, 69.0, cx, 67.3)
    plus(cx, 65.6)
    arr(cx, 63.9, cx, 58.5)
    txt(cx-4, 61.2, r"$L\times192$", 7.7, muted, ha="right")

    box(6.0, 46.3, 51.0, 12.2, "", 
        None, local_fill, local, weight="bold")
    # Ordered dilation chips: the three residual blocks run sequentially.
    txt(cx, 55.4, "Dilated convolution ×3  (b)", 8.2, local, weight="bold")
    for j, d in enumerate([1,2,4]):
        xx=9.0+j*15.5
        ax.add_patch(FancyBboxPatch((xx,47.6), 12.2,4.8,
                                    boxstyle="round,pad=0.05,rounding_size=0.4",
                                    facecolor="white",edgecolor=local,linewidth=0.6,zorder=9))
        ax.text(xx+6.1,50.0,rf"$d={d}$",fontsize=8.0,color=local,
                ha="center",va="center",zorder=10)
        if j < 2:
            arr(xx+12.4,50.0,xx+15.2,50.0,local,lw=0.65,z=10)
    line([57.6,64.0,64.0], [75.2,75.2,52.4], cond, dashed=True)
    arr(64.0,52.4,57.0,52.4,cond,dashed=True)
    txt(62.5,60.0,r"$e_t$",7.3,cond,ha="right")

    arr(cx,46.3,cx,41.7)
    box(6.0,31.2,51.0,10.5,"Transformer encoder ×4  (c)",
        "Bidirectional self-attention",global_fill,global_,fs=8.1,subfs=7.5,weight="bold")
    arr(cx,31.2,cx,26.6)
    box(6.0,19.1,51.0,7.5,"LayerNorm  →  Linear (192 → 89)",
        fill=neutral_fill,edge=neutral,fs=8.1)
    arr(cx,19.1,cx,15.0)
    txt(cx,12.5,r"Logits $z_\theta(x_t,t)$   ($L\times89$)",8.4,weight="bold")
    txt(cx,7.6,r"$\hat p_\theta(x_0\mid x_t,t)=\mathrm{softmax}(z_\theta)$",8.0,muted)

    # (b) Residual convolution: Conv1d -> FiLM -> LN -> GELU -> Dropout -> Add.
    # e_t is the very same learned time embedding used in (a).
    x = 87.3
    txt(x,89.0,r"Hidden state $h$",8.1,weight="bold")
    arr(x,86.4,x,79.8)
    box(77.5,70.3,19.6,9.5,"Conv1d",r"$k=3,\ d\in\{1,2,4\}$",
        local_fill,local,fs=8.1,subfs=7.0)
    arr(x,70.3,x,64.8)
    box(77.5,54.7,19.6,10.1,"FiLM",r"$(1+\gamma)u+\beta$",
        cond_fill,cond,fs=8.0,subfs=7.4)
    txt(103.0,83.0,r"$e_t$",7.8,cond)
    arr(103.0,81.0,103.0,77.8,cond,dashed=True)
    box(98.6,69.4,8.8,8.4,"Linear","384",cond_fill,cond,fs=6.8,subfs=6.7)
    line([103.0,103.0],[69.4,59.6],cond,dashed=True)
    arr(103.0,59.6,97.1,59.6,cond,dashed=True)
    txt(102.0,66.9,r"$\gamma,\beta$",7.1,cond,ha="right")
    arr(x,54.7,x,50.3)
    box(77.5,43.0,19.6,7.3,"LayerNorm",fill=neutral_fill,edge=neutral,fs=8.0)
    arr(x,43.0,x,39.0)
    box(77.5,31.3,19.6,7.7,"GELU → dropout",fill=neutral_fill,edge=neutral,fs=7.0)
    arr(x,31.3,x,25.7)
    plus(x,24.0)
    # Residual bypass, continuing from the input before Conv1d.
    line([x,72.8,72.8],[83.1,83.1,24.0])
    arr(72.8,24.0,x-1.7,24.0)
    arr(x,22.3,x,16.6)
    txt(x,13.9,r"$h^{\prime}$  ($L\times192$)",8.2,weight="bold")
    txt(90.2,7.5,"One block per dilation",7.6,muted)

    # (c) Explicit pre-norm encoder. Residual addition follows each sublayer.
    x=134.3
    txt(x,89.0,r"Hidden state $h$",8.1,weight="bold")
    arr(x,86.4,x,81.3)
    box(118.0,74.1,32.6,7.2,"LayerNorm",fill=neutral_fill,edge=neutral,fs=8.0)
    arr(x,74.1,x,70.0)
    box(118.0,59.2,32.6,10.8,"Self-attention", "4 heads · dropout",
        global_fill,global_,fs=8.1,subfs=7.5)
    arr(x,59.2,x,54.7)
    plus(x,53.0)
    line([x,154.0,154.0],[83.5,83.5,53.0])
    arr(154.0,53.0,x+1.7,53.0)
    arr(x,51.3,x,46.4)
    box(118.0,39.2,32.6,7.2,"LayerNorm",fill=neutral_fill,edge=neutral,fs=8.0)
    arr(x,39.2,x,35.5)
    box(118.0,22.0,32.6,13.5,"",fill=global_fill,edge=global_)
    txt(x,32.2,"Feed-forward network",7.7)
    txt(x,28.7,"192 → 768 → 192",7.4,muted)
    txt(x,25.3,"GELU · dropout",7.0,muted)
    arr(x,22.0,x,16.7)
    plus(x,15.0)
    line([x,154.0,154.0],[49.3,49.3,15.0])
    arr(154.0,15.0,x+1.7,15.0)
    arr(x,13.3,x,9.2)
    txt(x,7.0,r"$h^{\prime}$  ($L\times192$)",8.2,weight="bold")

    # Vector and raster figures share the exact same source.
    fig.savefig(OUTDIR / "fig02_architecture.svg", facecolor="white",
                bbox_inches=None, pad_inches=0)
    fig.savefig(OUTDIR / "fig02_architecture.png", dpi=300, facecolor="white",
                bbox_inches=None, pad_inches=0)
    plt.close(fig)
    print("wrote", OUTDIR / "fig02_architecture.svg")


# ---------------------------------------------------------------------------
# Fig 3: diffusion process
# ---------------------------------------------------------------------------
def fig03():
    z = np.load(ROOT / "research/data/bimmuda_long_1024/windows.npz")
    rows = [json.loads(l) for l in open(ROOT / "research/data/bimmuda_long_1024/windows.jsonl", encoding="utf8")]
    idx = next(i for i, r in enumerate(rows) if r["window_id"] == "2024_4#336")
    tokens = z["tokens"][idx][:64].astype(int)
    rng = np.random.default_rng(2026)

    fig = plt.figure(figsize=(5.8, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.82, 1.0], width_ratios=[1.5, 1.0],
                          hspace=0.28, wspace=0.2)

    # ---------------- (a) forward masking, one square grid per level -------
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 116)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal")
    ax.axis("off")
    panel(ax, "a", x=-0.02, y=1.03)
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    size, gap, x0 = 18.0, 3.5, 5.0
    for k, lev in enumerate(levels):
        hide = rng.random(64) < lev if lev > 0 else np.zeros(64, bool)
        gx = x0 + k * (size + gap)
        tgrid2d(ax, gx, 12.0, size, 8, tok_colors(tokens, masked=hide))
        ptext(ax, gx + size / 2, 8.4, rf"$t/T = {lev:.2f}$", size=6.2)
        ptext(ax, gx + size / 2, 4.4, f"{int(hide.sum())} / 64 masked", size=5.4, color=PB_GRAY)
    parrow(ax, (5.0, 34.0), (111.0, 34.0), lw=0.6, ms=5.0)
    ptext(ax, 58.0, 36.6, "forward: each position is masked with probability $t/T$",
          size=5.8, color=PB_GRAY)
    ax.legend(handles=[Patch(facecolor=PB_MASK, label="MASK"),
                       Patch(facecolor=PB_ONSET, label="onset"),
                       Patch(facecolor=PB_HOLD, label="HOLD"),
                       Patch(facecolor=PB_REST, edgecolor=PB_HAIR, label="REST")],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
              fontsize=6.0, handlelength=0.9, columnspacing=1.4)

    # ---------------- (b) one reverse step ---------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 60)
    ax2.set_aspect("equal")
    ax2.axis("off")
    panel(ax2, "b", x=-0.02, y=1.03)

    seg = tokens[16:32].copy()
    rng2 = np.random.default_rng(7)
    hide_mask = rng2.random(16) < 0.5
    tgrid2d(ax2, 6.0, 40.0, 16.0, 4, tok_colors(seg, masked=hide_mask))
    ptext(ax2, 14.0, 57.4, r"$x_t$", size=6.4)
    parrow(ax2, (22.0, 48.0), (25.0, 48.0), lw=0.55, ms=4.6)
    pbox(ax2, 25.0, 42.0, 35.0, 12.0, r"denoiser $f_\theta(x_t, t)$",
         r"predicts $x_0$ everywhere", fc=PB_FFN, size=6.0, weight="bold")
    parrow(ax2, (60.0, 48.0), (63.0, 48.0), lw=0.55, ms=4.6)
    pbox(ax2, 63.0, 34.0, 33.0, 22.0, "", fc="white", ec=PB_HAIR, lw=0.5, r=0.8)
    ptext(ax2, 79.5, 53.4, r"per-position $\hat p_\theta(x_0\,|\,x_t)$", size=5.6, color=PB_GRAY)
    rng3 = np.random.default_rng(11)
    H = rng3.random((6, 16))
    H[:, hide_mask] *= 1.25
    ax2.imshow(np.clip(H, 0, 1), extent=(65.0, 94.0, 36.0, 50.0), origin="lower", cmap="Blues",
               vmin=0, vmax=1.2, aspect="auto", zorder=3)
    col_idx = int(np.flatnonzero(hide_mask)[0])
    ax2.add_patch(Rectangle((65.0 + col_idx * 29 / 16, 36.0), 29 / 16, 14.0, facecolor="none",
                            edgecolor="#B45309", lw=0.8, zorder=4))
    ppoly(ax2, [(79.5, 34.0), (79.5, 32.4), (47.0, 32.4), (47.0, 30.2)], color=PB_GRAY, lw=0.55, ms=4.4)
    ppoly(ax2, [(79.5, 34.0), (79.5, 32.4), (77.0, 32.4), (77.0, 30.2)], color=PB_GRAY, lw=0.55, ms=4.4)
    pbox(ax2, 34.0, 18.0, 26.0, 12.0, "stay MASK", r"probability $(t-1)/t$", fc=PB_NEUTRAL, size=6.0)
    pbox(ax2, 64.0, 18.0, 26.0, 12.0, r"reveal $x_0 \sim \hat p_\theta$", r"probability $1/t$",
         fc=PB_ATT, size=6.0)
    ppoly(ax2, [(47.0, 18.0), (47.0, 15.4), (24.0, 15.4), (22.4, 13.4)], color=PB_GRAY, lw=0.55, ms=4.4)
    ax2.plot([77.0, 77.0, 47.0], [18.0, 15.4, 15.4], color=PB_GRAY, lw=0.55, zorder=3)

    out = seg.copy()
    out[hide_mask] = MASK
    out[col_idx] = 44
    masked_out = hide_mask.copy()
    masked_out[col_idx] = False
    tgrid2d(ax2, 6.0, 4.0, 16.0, 4, tok_colors(out, masked=masked_out))
    ptext(ax2, 14.0, 2.2, r"$x_{t-1}$", size=6.4)
    ptext(ax2, 96.0, 2.2, r"repeat for $t = T, T-1, \dots, 1$", size=5.4, color=PB_GRAY, ha="right")

    # ---------------- (c) reveal schedule ----------------------------------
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
    ax3.plot(steps, [rand[t] for t in steps], color=PB_ONSET, lw=1.1, label="random ancestral")
    ax3.plot(steps, [conf[t] for t in steps], color="#B45309", lw=1.1, ls=(0, (3, 1.6)),
             label="confidence top-k")
    ax3.set_xlim(T + 2, 0)
    ax3.set_ylim(-0.04, 1.06)
    ax3.set_xticks([128, 96, 64, 32, 0])
    ax3.tick_params(labelsize=6.4, length=2)
    ax3.set_xlabel("reverse step $t$", fontsize=6.8, labelpad=2)
    ax3.set_ylabel("remaining masked fraction", fontsize=6.6, labelpad=2)
    ax3.legend(loc="upper right", fontsize=5.8, handlelength=1.4, labelspacing=0.3)
    ax3.text(0.04, 0.08, "both rules reveal\n$n_{miss}/t$ positions per step",
             transform=ax3.transAxes, ha="left", va="bottom", fontsize=5.6, color=PB_GRAY)
    panel(ax3, "c", x=-0.26, y=1.03)
    save(fig, "fig03_diffusion.png")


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
# Fig 14-16: scaling experiments (real CSVs in research/scaling/)
#   fig14  endpoint scaling curves: data efficiency & model width
#   fig15  training-curve clusters: width N / data fraction D vs tokens seen
#   fig16  width cluster vs estimated training compute (6ND FLOPs)
# ---------------------------------------------------------------------------
SCALING_DIR = ROOT / "research" / "scaling"
SCALE_COLORS = ["#9AA3AD", SKY, BLUE, ORANGE]   # ordered by the scale variable
CURVE_STR_COLS = {"cluster", "run", "scale_var"}


def load_scaling_tables():
    de = sorted(read_csv(SCALING_DIR / "data_efficiency.csv"),
                key=lambda r: float(r["data_fraction"]))
    mw = sorted(read_csv(SCALING_DIR / "model_width.csv"),
                key=lambda r: int(r["width"]))
    return de, mw


def load_train_curves():
    """Rows of research/scaling/train_curves.csv grouped by run."""
    runs = {}
    for r in read_csv(SCALING_DIR / "train_curves.csv"):
        row = {k: (v if k in CURVE_STR_COLS else float(v)) for k, v in r.items()}
        runs.setdefault(r["run"], {"cluster": r["cluster"], "rows": []})["rows"].append(row)
    for ent in runs.values():
        ent["rows"].sort(key=lambda x: x["epoch"])
    return runs


def _densify(xy, step=2.0):
    """Insert points along each polyline segment so every step is <= `step` px."""
    parts = [xy[:1]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(1, int(np.hypot(*(b - a)) / step))
        if n > 1:
            t = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
            parts.append(a + (b - a) * t)
        parts.append(b[None, :])
    return np.vstack(parts)


DEFAULT_CANDIDATES = [
    ("center", "bottom", 0.0, 4.0), ("center", "top", 0.0, -4.0),
    ("left", "bottom", 3.5, 2.0), ("right", "bottom", -3.5, 2.0),
    ("left", "top", 3.5, -2.0), ("right", "top", -3.5, -2.0),
    ("center", "bottom", 0.0, 9.5), ("center", "top", 0.0, -9.5),
    ("left", "top", 5.0, -7.0), ("right", "top", -5.0, -7.0),
    ("left", "bottom", 5.0, 7.0), ("right", "bottom", -5.0, 7.0),
]


def place_labels(ax, items, fontsize=6.2, color=DARK, pad=2.5):
    """Annotate points with value labels avoiding plotted lines and each other.

    items: list of (x, y, text) or (x, y, text, candidates) where candidates is
    a list of (ha, va, dx, dy) offsets in points.  Each label tries the
    candidates in order and keeps the first collision-free one (or the least
    bad one).
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(renderer)
    line_pts = []
    for ln in ax.get_lines():
        if ln.get_linestyle() in ("None", "none", ""):
            continue
        xy = ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))
        line_pts.append(_densify(xy, step=2.0))
    placed = []

    def cost(bb):
        c = 0
        if (bb.x0 < ax_box.x0 + 1 or bb.x1 > ax_box.x1 - 1 or
                bb.y0 < ax_box.y0 + 1 or bb.y1 > ax_box.y1 - 1):
            c += 500
        x0, y0, x1, y1 = bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad
        for pts in line_pts:
            c += int(((pts[:, 0] >= x0) & (pts[:, 0] <= x1) &
                      (pts[:, 1] >= y0) & (pts[:, 1] <= y1)).sum())
        pb = bb.expanded(1.0, 1.0).padded(1.5)
        for ob in placed:
            if pb.overlaps(ob):
                c += 200
        return c

    for item in items:
        if len(item) == 4:
            x, y, s, cands = item
        else:
            x, y, s = item
            cands = DEFAULT_CANDIDATES
        best = None
        for ha, va, dx, dy in cands:
            ann = ax.annotate(s, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                              ha=ha, va=va, fontsize=fontsize, color=color, zorder=6)
            bb = ann.get_window_extent(renderer)
            c = cost(bb)
            if best is None or c < best[0]:
                if best is not None:
                    best[1].remove()
                best = (c, ann, bb)
            else:
                ann.remove()
            if best[0] == 0:
                break
        placed.append(best[2].expanded(1.0, 1.0).padded(1.5))


def fig14():
    de, mw = load_scaling_tables()
    de_xt = [f"{float(r['data_fraction']) * 100:g}%\n{int(r['n_songs'])} songs" for r in de]
    mw_xt = []
    for r in mw:
        n = int(r["n_params"])
        size = f"{n / 1e3:,.0f}k" if n < 1e6 else f"{n / 1e6:.2f}M"
        mw_xt.append(f"{size}\nwidth {int(r['width'])}")

    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6))
    fig.subplots_adjust(wspace=0.30, hspace=0.50, left=0.09, right=0.985, top=0.95, bottom=0.12)

    def panel_curve(ax, vals, xt, xlabel, ylabel, ylim, letter, color, marker):
        lightgrid(ax)
        ax.plot(range(len(vals)), vals, marker=marker, color=color, ms=3.5, lw=1.35, zorder=3)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(xt, fontsize=6.8)
        ax.set_xlim(-0.35, len(vals) - 0.65)
        ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        # place value labels after the final axes limits are fixed
        place_labels(ax, [(i, v, f"{v:.4f}") for i, v in enumerate(vals)])
        panel(ax, letter)

    panel_curve(axes[0, 0], [float(r["val_token_ce"]) for r in de], de_xt,
                "Training data fraction", "Val. token CE (10% / 50%)",
                (0.545, 0.825), "a", BLUE, "o")
    panel_curve(axes[0, 1], [float(r["val_pitch_10"]) for r in de], de_xt,
                "Training data fraction", "Val. 10% pitch accuracy",
                (0.57, 0.78), "b", GREEN, "o")
    panel_curve(axes[1, 0], [float(r["val_token_ce"]) for r in mw], mw_xt,
                "Model parameters (width)", "Val. token CE (10% / 50%)",
                (0.505, 0.885), "c", BLUE, "s")
    panel_curve(axes[1, 1], [float(r["val_pitch_10"]) for r in mw], mw_xt,
                "Model parameters (width)", "Val. 10% pitch accuracy",
                (0.395, 0.80), "d", GREEN, "s")
    save(fig, "fig14_scaling.png")


def fig15():
    de, _ = load_scaling_tables()
    runs = load_train_curves()
    songs = {round(float(r["data_fraction"]), 3): int(r["n_songs"]) for r in de}
    width_keys = ["scale_width_96", "scale_width_128", "scale_width_192", "scale_width_256"]
    data_keys = ["scale_data_0125", "scale_data_0250", "scale_data_0500", "scale_data_1000"]

    labels = {}
    for run in width_keys:
        r0 = runs[run]["rows"][0]
        labels[run] = f"width {int(r0['width'])} ({r0['n_params'] / 1e6:.2f}M)"
    for run in data_keys:
        frac = round(runs[run]["rows"][0]["data_fraction"], 3)
        labels[run] = f"{frac * 100:g}% ({songs.get(frac, '?')} songs)"

    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.75))
    fig.subplots_adjust(wspace=0.30, hspace=0.46, left=0.095, right=0.985, top=0.95, bottom=0.105)

    def curve_panel(ax, keys, ykey, ylabel, ylim, letter, xlabel=None):
        lightgrid(ax)
        handles = []
        for k, run in enumerate(keys):
            rr = runs[run]["rows"]
            ax.plot([r["tokens_seen"] / 1e6 for r in rr], [r[ykey] for r in rr],
                    color=SCALE_COLORS[k], lw=1.05, label=labels[run], zorder=3)
            for r in rr:
                if r["selected"] == 1:
                    ax.plot(r["tokens_seen"] / 1e6, r[ykey], marker="*", ms=8.2,
                            color=SCALE_COLORS[k], markeredgecolor=DARK, markeredgewidth=0.35,
                            ls="none", zorder=5)
            handles.append(Line2D([], [], color=SCALE_COLORS[k], lw=1.05, label=labels[run]))
        handles.append(Line2D([], [], marker="*", ms=6.5, ls="none", color=GRAY,
                              markeredgecolor=DARK, markeredgewidth=0.3, label="selected epoch"))
        ax.set_xscale("log")
        ax.set_xlim(0.045, 300)
        ax.set_ylim(*ylim)
        ax.set_xticks([0.1, 1, 10, 100])
        ax.set_xticklabels(["0.1", "1", "10", "100"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(ylabel)
        if xlabel:
            ax.set_xlabel(xlabel)
        ax.legend(handles=handles, loc="upper right", fontsize=5.8, handlelength=1.25,
                  labelspacing=0.28, borderaxespad=0.25)
        panel(ax, letter)

    curve_panel(axes[0, 0], width_keys, "val_token_ce_mean", "Val. token CE (10% / 50%)",
                (0.45, 3.05), "a")
    curve_panel(axes[0, 1], width_keys, "val_pitch_ce_mean", "Val. pitch CE (10% / 50%)",
                (0.95, 4.9), "b")
    curve_panel(axes[1, 0], data_keys, "val_token_ce_mean", "Val. token CE (10% / 50%)",
                (0.45, 3.6), "c", xlabel="Training tokens seen (M, log scale)")
    curve_panel(axes[1, 1], data_keys, "val_pitch_ce_mean", "Val. pitch CE (10% / 50%)",
                (1.0, 4.85), "d", xlabel="Training tokens seen (M, log scale)")
    save(fig, "fig15_scaling_curves.png")


def fig16():
    runs = load_train_curves()
    keys = ["scale_width_96", "scale_width_128", "scale_width_192", "scale_width_256"]
    # endpoint labels: the last two endpoints are close in log-x, so the
    # widest model takes a label to the right of its point.
    ep_cands = [
        [("center", "bottom", 0, 4), ("left", "bottom", 3.5, 2), ("right", "bottom", -3.5, 2),
         ("center", "top", 0, -4), ("center", "bottom", 0, 9.5), ("center", "top", 0, -9.5)],
        [("center", "bottom", 0, 4), ("right", "bottom", -3.5, 2), ("left", "bottom", 3.5, 2),
         ("center", "top", 0, -4), ("center", "bottom", 0, 9.5), ("center", "top", 0, -9.5)],
        [("center", "bottom", 0, 4), ("left", "top", 3.5, -2), ("left", "bottom", 3.5, 2),
         ("right", "bottom", -3.5, 2), ("center", "bottom", 0, 9.5), ("center", "top", 0, -9.5)],
        [("left", "center", 5, 0), ("left", "bottom", 4, 2), ("left", "top", 4, -2),
         ("center", "top", 0, -4), ("center", "bottom", 0, 4), ("right", "center", -5, 0)],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.85))
    fig.subplots_adjust(wspace=0.30, left=0.085, right=0.985, top=0.95, bottom=0.215)

    for ax, ykey, ylabel, ylim, letter in [
        (axes[0], "val_token_ce_mean", "Val. token CE (10% / 50%)", (0.45, 3.05), "a"),
        (axes[1], "val_pitch_ce_mean", "Val. pitch CE (10% / 50%)", (0.95, 4.9), "b"),
    ]:
        lightgrid(ax)
        handles, items = [], []
        for k, run in enumerate(keys):
            rr = runs[run]["rows"]
            n = rr[0]["n_params"]
            x = [r["flops_est"] / 1e15 for r in rr]
            y = [r[ykey] for r in rr]
            lab = f"width {int(rr[0]['width'])} ({n / 1e6:.2f}M) · {x[-1]:.2f} PFLOPs"
            ax.plot(x, y, color=SCALE_COLORS[k], lw=1.05, label=lab, zorder=3)
            handles.append(Line2D([], [], color=SCALE_COLORS[k], lw=1.05, label=lab))
            for r in rr:
                if r["selected"] == 1:
                    ax.plot(r["flops_est"] / 1e15, r[ykey], marker="*", ms=8.2,
                            color=SCALE_COLORS[k], markeredgecolor=DARK, markeredgewidth=0.35,
                            ls="none", zorder=5)
            items.append((x[-1], y[-1], f"{y[-1]:.3f}", ep_cands[k]))
        ax.set_xscale("log")
        ax.set_xlim(0.0015, 30)
        ax.set_ylim(*ylim)
        ax.set_xticks([0.01, 0.1, 1, 10])
        ax.set_xticklabels(["0.01", "0.1", "1", "10"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Estimated compute 6ND (PFLOPs, log scale)")
        ax.set_ylabel(ylabel)
        place_labels(ax, items)
        ax.legend(handles=handles, loc="upper right", fontsize=5.8, handlelength=1.25,
                  labelspacing=0.28, borderaxespad=0.25)
        panel(ax, letter)
    save(fig, "fig16_scaling_flops.png")




FIGURES = {
    "fig00": fig00_pipeline, "fig01": fig01, "fig02": fig02, "fig03": fig03,
    "fig04": fig04, "fig05": fig05, "fig06": fig06, "fig07": fig07,
    "fig08": fig08, "fig09": fig09, "fig10": fig10, "fig11": fig11,
    "fig12": fig12, "fig13": fig13, "fig14": fig14, "fig15": fig15, "fig16": fig16,
}


if __name__ == "__main__":
    import sys

    wanted = [a for a in sys.argv[1:] if a in FIGURES] or list(FIGURES)
    for key in wanted:
        FIGURES[key]()

