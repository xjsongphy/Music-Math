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
# Fig 1: token encoding
# ---------------------------------------------------------------------------
def fig01():
    z = np.load(ROOT / "research/data/bimmuda_long_1024/windows.npz")
    rows = [json.loads(l) for l in open(ROOT / "research/data/bimmuda_long_1024/windows.jsonl", encoding="utf8")]
    idx = next(i for i, r in enumerate(rows) if r["window_id"] == "2024_4#336")
    tokens = z["tokens"][idx].astype(int)[:32]
    segs = token_note_segments(tokens)
    notes = [(s0, e0 - s0, p) for s0, e0, p in segs]
    pitches = [p for _, _, p in segs]
    ymin, ymax = min(pitches) - 2, max(pitches) + 2

    fig = plt.figure(figsize=(6.6, 4.25))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.1, 1.0, 0.72], hspace=0.5)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2])

    # (a) piano roll with beat/bar grid
    draw_notes(ax1, notes, 0, 32, (ymin, ymax), BLUE, height=0.72)
    for b in range(0, 33, 4):
        ax1.axvline(b, color="#E3E7EC", lw=0.4, zorder=0)
    ax1.axvline(16, color="#8C97A3", lw=0.7, ls=(0, (3, 2)))
    ax1.set_ylabel("MIDI pitch")
    ax1.tick_params(labelbottom=False)
    ax1.set_yticks(np.arange(56, 67, 2))
    ax1.text(8, ymax - 0.2, "bar 1", ha="center", va="top", fontsize=6.2, color="#6B7480")
    ax1.text(24, ymax - 0.2, "bar 2", ha="center", va="top", fontsize=6.2, color="#6B7480")
    panel(ax1, "a", x=-0.09, y=1.02)

    # (b) token strip with callouts
    cmap = plt.get_cmap("Blues")
    ax2.set_ylim(0, 1.62)
    for i, t in enumerate(tokens):
        if t >= PITCH_BASE:
            col = cmap(0.48 + 0.4 * (t - PITCH_BASE) / 84.0)
            txt, tc = str(t), "white"
        elif t == HOLD:
            col, txt, tc = "#DCE3EA", "0", "#4D5661"
        else:
            col, txt, tc = "#FFFFFF", "1", "#7A828C"
        ax2.add_patch(Rectangle((i, 0), 1, 1, facecolor=col, edgecolor="#C4CBD3", lw=0.4))
        ax2.text(i + 0.5, 0.5, txt, ha="center", va="center", fontsize=5.9, color=tc)
    ax2.annotate("onset token 44 = 4 + 64 − 24  (E4)",
                 xy=(2.5, 1.0), xytext=(0.3, 1.43), fontsize=6.0, color="#2B5F8A", ha="left",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="#5A7D9A"))
    ax2.annotate("HOLD = 0 extends the note", xy=(4.5, 1.0), xytext=(7.0, 1.08),
                 fontsize=6.0, color="#4D5661", ha="left",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="#8C97A3"))
    ax2.annotate("REST = 1", xy=(25.0, 1.0), xytext=(22.0, 1.35), fontsize=6.0, color="#6B7480", ha="left",
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="#8C97A3"))
    ax2.set_yticks([])
    ax2.set_xlim(0, 32)
    ax2.set_xticks(np.arange(0, 33, 8))
    ax2.set_xlabel("16th-note grid (32 cells = 2 bars, 8 beats)")
    for sp in ["left", "top", "right"]:
        ax2.spines[sp].set_visible(False)
    ax2.spines["bottom"].set_color("#333333")
    ax2.spines["bottom"].set_linewidth(0.6)
    panel(ax2, "b", x=-0.09, y=1.02)

    # (c) vocabulary schematic: 4 special tokens + pitch range
    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, 1.0)
    ax3.axis("off")
    specials = [("0", "HOLD", "#DCE3EA", "#4D5661"), ("1", "REST", "#F4F6F8", "#6B7480"),
                ("2", "PAD", "#FFF3D6", "#8A6A1F"), ("3", "MASK", "#6F7B88", "white")]
    for j, (val, name, fc, tc) in enumerate(specials):
        x = 0.5 + j * 5.3
        ax3.add_patch(Rectangle((x, 0.32), 4.5, 0.42, facecolor=fc, edgecolor="#B7C0CA", lw=0.5))
        ax3.text(x + 2.25, 0.53, val, ha="center", va="center", fontsize=5.8, color=tc)
        ax3.text(x + 2.25, 0.14, name, ha="center", va="center", fontsize=5.3, color="#4D5661")
    ax3.text(0.5, 0.93, "special tokens", ha="left", va="center", fontsize=6.0, color="#4D5661")
    x0, x1 = 24.5, 99.0
    for k in range(84):
        col = cmap(0.28 + 0.67 * k / 83.0)
        ax3.add_patch(Rectangle((x0 + k * (x1 - x0) / 84.0, 0.24), (x1 - x0) / 84.0 + 0.05, 0.56,
                                facecolor=col, edgecolor="none"))
    ax3.add_patch(Rectangle((x0, 0.24), x1 - x0, 0.56, facecolor="none", edgecolor="#B7C0CA", lw=0.5))
    ax3.text((x0 + x1) / 2, 0.93, "pitch onsets: token = 4 + MIDI pitch − 24   (tokens 4–88  ↔  MIDI 24–108)",
             ha="center", va="center", fontsize=6.0, color="#2B5F8A")
    for x, lab in [(x0, "4 / MIDI 24"), ((x0 + x1) / 2, "46 / MIDI 66"), (x1, "88 / MIDI 108")]:
        ax3.plot([x, x], [0.19, 0.24], color="#6B7480", lw=0.5)
        ax3.text(x, 0.13, lab, ha="center", va="top", fontsize=5.2, color="#6B7480")
    panel(ax3, "c", x=-0.09, y=0.96)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.96, bottom=0.04)
    save(fig, "fig01_encoding.png")


# ---------------------------------------------------------------------------
# Diagram helpers
# ---------------------------------------------------------------------------
def rbox(ax, x, y, w, h, text="", face="#F7F9FB", edge="#8C97A3", lw=0.8,
         size=7.4, weight="normal", color="#222222", radius=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0.15,rounding_size={radius}",
                                linewidth=lw, edgecolor=edge, facecolor=face,
                                zorder=2, mutation_aspect=1))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size, color=color, weight=weight, zorder=3,
                linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color="#4D5661", lw=0.9, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=8, color=color, linewidth=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, zorder=1))


def mini_matrix(ax, x, y, w, h, base_color, rows=3, cols=6, seed=0):
    rng = np.random.default_rng(seed)
    for r in range(rows):
        for c in range(cols):
            # vary alpha smoothly to suggest embedding rows
            v = 0.25 + 0.65 * ((np.sin(0.9 * c + 0.7 * r + seed) + 1) / 2)
            ax.add_patch(Rectangle((x + c * w / cols, y + r * h / rows), w / cols, h / rows,
                                   facecolor=base_color, alpha=float(v), edgecolor="none", zorder=3))


def fig02():
    fig, ax = plt.subplots(figsize=(6.6, 7.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 155)
    ax.axis("off")

    # ---------------- input ----------------
    rbox(ax, 3, 141, 94, 11.5, "", face="#F7F9FB", edge="#8C97A3", lw=0.8)
    ax.text(5.2, 149.0, "Input token sequence", ha="left", va="center", fontsize=7.1, weight="bold", color=DARK)
    ax.text(5.2, 145.2, "x(t) in {0..88}, L = 1024 (64 bars); visible tokens + MASK", ha="left", va="center",
            fontsize=6.6, color="#4D5661")
    mini = [BLUE, "#DCE3EA", "#FFFFFF", GREEN, "#7B8794", BLUE, "#FFFFFF", "#DCE3EA",
            BLUE, "#7B8794", GREEN, "#DCE3EA", "#FFFFFF", BLUE, "#7B8794", "#FFFFFF"]
    for i, c in enumerate(mini):
        ax.add_patch(Rectangle((65.0 + i * 1.85, 143.2), 1.65, 7.2, facecolor=c,
                               edgecolor="#C4CBD3", lw=0.3, zorder=4))
    arrow(ax, 50, 141, 50, 136.5)

    # ---------------- embeddings ----------------
    rbox(ax, 3, 111, 94, 25.5, "", face="#FBFCFD", edge="#B4BDC7", lw=0.8)
    ax.text(5, 133.6, "Embeddings (summed per position)", ha="left", va="center",
            fontsize=7.0, weight="bold", color="#4D5661")
    emb = [
        ("Token", "89 × 192", BLUE, "#E6F0FA", 0, 1),
        ("Position", "1024 × 192", GREEN, "#E6F5F1", 1, 2),
        ("Bar phase", "16 × 192", YELLOW, "#FDF2E3", 2, 3),
        ("Diffusion step", "129 × 192", PURPLE, "#F5EAF2", 3, 4),
    ]
    x_positions = [5.0, 28.2, 51.4, 74.6]
    for (name, shape, ec, fc, mi, seed), x in zip(emb, x_positions):
        rbox(ax, x, 113.4, 19.4, 16.5, "", face=fc, edge=ec, lw=0.8)
        mini_matrix(ax, x + 2.0, 122.2, 15.4, 5.6, ec, rows=3, cols=7, seed=seed + 1)
        ax.text(x + 9.7, 119.2, name, ha="center", va="center", fontsize=6.8, weight="bold", color=DARK)
        ax.text(x + 9.7, 115.8, shape, ha="center", va="center", fontsize=6.2, color="#4D5661")
    for x in [26.7, 49.9, 73.1]:
        ax.add_patch(Circle((x, 121.5), 1.55, facecolor="white", edgecolor="#8C97A3", lw=0.6, zorder=3))
        ax.text(x, 121.5, "+", ha="center", va="center", fontsize=9, color="#4D5661", weight="bold", zorder=4)
    arrow(ax, 50, 111, 50, 106.5)

    # ---------------- hybrid backbone ----------------
    rbox(ax, 3, 40, 94, 66, "", face="#FBFCFD", edge=BLUE, lw=0.9)
    ax.text(5, 103.3, "Hybrid denoiser  (d = 192, 4 heads, 2.59M parameters)",
            ha="left", va="center", fontsize=7.2, weight="bold", color=BLUE)

    # conv stem
    ax.text(5, 98.5, "3 × dilated residual Conv1D blocks (kernel 3)", ha="left", va="center",
            fontsize=6.7, color="#2B5F8A", weight="bold")
    conv_x = [5.2, 34.8, 64.4]
    dilations = [1, 2, 4]
    for ci, (x, d) in enumerate(zip(conv_x, dilations)):
        w = 28.0
        rbox(ax, x, 80.0, w, 16.0, "", face="#E6F0FA", edge=BLUE, lw=0.7)
        ax.text(x + w / 2, 94.5, f"dilation d = {d}", ha="center", va="center", fontsize=6.3, weight="bold", color="#2B5F8A")
        # node glyph: 7 nodes in a row, arcs for dilation
        xs = [x + 2.2 + j * 3.55 for j in range(7)]
        y0 = 86.8
        for j, xj in enumerate(xs):
            ax.add_patch(Circle((xj, y0), 0.55, facecolor="white", edgecolor=BLUE, lw=0.5, zorder=4))
        for j in range(7 - d):
            ax.add_patch(FancyArrowPatch((xs[j], y0 + 0.55), (xs[j + d], y0 + 0.55),
                                         arrowstyle="-", connectionstyle="arc3,rad=-0.25",
                                         color=BLUE, lw=0.55, alpha=0.8, zorder=3))
        ax.text(x + w / 2, 83.0, "FiLM(t) + residual", ha="center", va="center", fontsize=5.9, color="#4D5661")
        if ci < 2:
            arrow(ax, x + w + 0.2, 88.0, x + w + 2.4, 88.0, lw=0.8)
    arrow(ax, 50, 80.0, 50, 76.2)

    # transformer block + attention inset
    ax.text(5, 73.0, "4 × Transformer encoder layers (bidirectional, pre-norm)", ha="left", va="center",
            fontsize=6.7, color="#1F6F5C", weight="bold")
    rbox(ax, 4.8, 46.0, 62.5, 24.5, "", face="#E6F5F1", edge=GREEN, lw=0.7)
    # internal components
    rbox(ax, 12.5, 63.2, 48.5, 5.4, "Multi-head self-attention  (4 heads)", face="white", edge=GREEN, lw=0.6, size=5.9)
    rbox(ax, 20.5, 57.0, 32.5, 4.0, "Add & Norm", face="white", edge="#8C97A3", lw=0.5, size=5.6)
    rbox(ax, 12.5, 50.5, 48.5, 4.8, "FFN: 192 → 768 → 192, GELU", face="white", edge=GREEN, lw=0.6, size=5.9)
    rbox(ax, 20.5, 46.5, 32.5, 3.6, "Add & Norm", face="white", edge="#8C97A3", lw=0.5, size=5.6)
    arrow(ax, 36.8, 64.0, 36.8, 61.2, lw=0.7)
    arrow(ax, 36.8, 57.0, 36.8, 55.5, lw=0.7)
    arrow(ax, 36.8, 50.5, 36.8, 50.2, lw=0.7)
    # residual bypasses on the left
    ax.plot([8.2, 8.2, 17.0], [65.9, 59.0, 59.0], color="#8C97A3", lw=0.6, ls=(0, (2, 2)))
    arrow(ax, 17.0, 59.0, 20.2, 59.0, color="#8C97A3", lw=0.6)
    ax.plot([8.2, 8.2, 17.0], [55.5, 48.3, 48.3], color="#8C97A3", lw=0.6, ls=(0, (2, 2)))
    arrow(ax, 17.0, 48.3, 20.2, 48.3, color="#8C97A3", lw=0.6)
    ax.text(6.6, 59.0, "+", fontsize=7, color="#4D5661", ha="center", va="center")
    ax.text(6.6, 48.3, "+", fontsize=7, color="#4D5661", ha="center", va="center")

    # attention inset (schematic)
    rbox(ax, 71.0, 46.0, 24.0, 24.5, "", face="white", edge=GREEN, lw=0.6)
    ax.text(83.0, 68.3, "attention map (schematic)", ha="center", va="center", fontsize=5.4, color="#4D5661")
    n = 14
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    M = np.exp(-((ii - jj) ** 2) / 18.0) + 0.45 * np.exp(-((ii - jj - 5) ** 2) / 9.0) * (ii > jj)
    M = M / M.max()
    ax.imshow(M, extent=(73.2, 92.8, 48.2, 66.0), origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto", zorder=2)
    ax.text(83.0, 44.0, "all 1024 positions attend to each other", ha="center", va="center", fontsize=5.1, color="#6B7480")

    arrow(ax, 50, 40, 50, 35.5)

    # ---------------- output head ----------------
    rbox(ax, 7, 25.5, 60.0, 10.0, "LayerNorm → Linear (192 → 89)\nlogits  [1024 × 89]",
         face="#FFFFFF", edge="#4D5661", lw=0.8, size=6.7)
    # mini distribution glyph
    rbox(ax, 70.0, 25.5, 25.0, 10.0, "", face="white", edge="#8C97A3", lw=0.6)
    ax.text(82.5, 33.4, "per-position p(x0 | xt)", ha="center", va="center", fontsize=5.3, color="#4D5661")
    heights = [0.15, 0.35, 0.20, 0.85, 0.40, 0.25, 0.55, 0.30, 0.18, 0.10]
    cols = ["#DCE3EA", "#F4F6F8", "#FFF3D6", BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE]
    for j, (h, c) in enumerate(zip(heights, cols)):
        ax.add_patch(Rectangle((72.0 + j * 2.15, 27.2), 1.55, h * 4.4, facecolor=c, edgecolor="none", zorder=3))
    ax.plot([72.0 + 3 * 2.15 + 0.77, 72.0 + 3 * 2.15 + 0.77], [26.8, 32.2], color=ORANGE, lw=0.7, zorder=4)
    # split arrows to training / inference
    ax.plot([37, 37, 25], [25.5, 22.8, 22.8], color="#4D5661", lw=0.8)
    arrow(ax, 25, 22.8, 25, 20.2)
    ax.plot([63, 63, 75], [25.5, 22.8, 22.8], color="#4D5661", lw=0.8)
    arrow(ax, 75, 22.8, 75, 20.2)

    # ---------------- bottom blocks ----------------
    rbox(ax, 3, 2.0, 46, 18.2, "", face="#FDF2E3", edge=YELLOW, lw=0.8)
    ax.text(26, 17.5, "Training objective", ha="center", va="center", fontsize=6.8, weight="bold", color="#8A6A1F")
    ax.text(26, 13.4, "only masked positions contribute", ha="center", va="center", fontsize=5.8, color="#4D5661")
    ax.text(26, 9.6, "L = Σ w(t) (1 + λ I_pitch) CE", ha="center", va="center", fontsize=6.1, color=DARK)
    ax.text(26, 5.7, "w(t) = (T−t−1)/T;  λ = 4 (rec.) / 0 (gen)", ha="center", va="center", fontsize=5.6, color="#4D5661")

    rbox(ax, 51, 2.0, 46, 18.2, "", face="#FCECE6", edge=ORANGE, lw=0.8)
    ax.text(74, 17.5, "Inference", ha="center", va="center", fontsize=6.8, weight="bold", color="#9C3D00")
    ax.text(74, 13.2, "Reconstruction: one-shot argmax", ha="center", va="center", fontsize=5.8, color="#4D5661")
    ax.text(74, 9.8, "Generation: 128-step ancestral reveal", ha="center", va="center", fontsize=5.8, color="#4D5661")
    ax.text(74, 5.9, "confidence top-k / random;  top-k 20, temp 1.0", ha="center", va="center", fontsize=5.5, color="#4D5661")
    save(fig, "fig02_architecture.png")


# ---------------------------------------------------------------------------
# Fig 3: diffusion process
# ---------------------------------------------------------------------------
def fig03():
    z = np.load(ROOT / "research/data/bimmuda_long_1024/windows.npz")
    rows = [json.loads(l) for l in open(ROOT / "research/data/bimmuda_long_1024/windows.jsonl", encoding="utf8")]
    idx = next(i for i, r in enumerate(rows) if r["window_id"] == "2024_4#336")
    tokens = z["tokens"][idx][:64].astype(int)
    rng = np.random.default_rng(2026)

    fig = plt.figure(figsize=(6.6, 5.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.45, 1.0],
                          hspace=0.55, wspace=0.28)
    # (a) forward masking
    ax = fig.add_subplot(gs[0, :])
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    cmap = plt.get_cmap("Blues")
    hidden_counts = []
    for row, lev in enumerate(levels):
        y = len(levels) - 1 - row
        hide = rng.random(len(tokens)) < lev if lev > 0 else np.zeros(len(tokens), bool)
        hidden_counts.append(int(hide.sum()))
        for i, t in enumerate(tokens):
            if hide[i]:
                col = "#6F7B88"
            elif t >= PITCH_BASE:
                col = cmap(0.50 + 0.42 * (t - PITCH_BASE) / 84.0)
            elif t == HOLD:
                col = "#DCE3EA"
            else:
                col = "#FFFFFF"
            ax.add_patch(Rectangle((i, y), 1, 0.84, facecolor=col,
                                   edgecolor="#DDE2E7", lw=0.2))
        ax.text(-1.2, y + 0.42, f"t / T = {lev:.2f}", ha="right", va="center", fontsize=6.9)
        ax.text(65.0, y + 0.42, f"{hidden_counts[-1]:2d} MASK", ha="left", va="center",
                fontsize=5.9, color="#6B7480")
    ax.annotate("", xy=(72.3, 0.4), xytext=(72.3, 4.45),
                arrowprops=dict(arrowstyle="-|>", color="#6B7480", lw=0.9,
                                connectionstyle="arc3,rad=0"))
    ax.text(74.2, 2.45, "forward: mask each site\nwith prob t/T", rotation=90,
            ha="center", va="center", fontsize=5.9, color="#4D5661")
    ax.set_xlim(-12, 80)
    ax.set_ylim(-0.25, 5.15)
    ax.set_yticks([])
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.set_xlabel("16th-note grid (64 cells = 4 bars)")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(-0.075, 1.08, "(a)", transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
    ax.legend(handles=[Patch(facecolor="#6F7B88", label="MASK"),
                       Patch(facecolor=BLUE, label="Onset"),
                       Patch(facecolor="#DCE3EA", label="HOLD"),
                       Patch(facecolor="#FFFFFF", edgecolor="#C4CBD3", label="REST")],
              loc="lower center", bbox_to_anchor=(0.32, -0.52), ncol=4,
              fontsize=6.2, handlelength=1.0, columnspacing=0.9)

    # (b) reverse step zoom
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 68)
    ax2.axis("off")
    ax2.text(-5.0, 64.5, "(b)", fontsize=8.5, fontweight="bold", ha="left", va="center")
    seg = tokens[16:32].copy()
    rng2 = np.random.default_rng(7)
    hide_mask = rng2.random(16) < 0.5
    for i in range(16):
        t = seg[i]
        if hide_mask[i]:
            col = "#6F7B88"
        elif t >= PITCH_BASE:
            col = cmap(0.55 + 0.35 * (t - PITCH_BASE) / 84.0)
        elif t == HOLD:
            col = "#DCE3EA"
        else:
            col = "#FFFFFF"
        ax2.add_patch(Rectangle((4 + i * 2.55, 57), 2.55, 5.0, facecolor=col,
                                edgecolor="#C4CBD3", lw=0.35))
    ax2.text(2.5, 59.5, "x(t)", ha="right", va="center", fontsize=6.4)
    ax2.text(96, 64.5, "repeat t = T, T−1, …, 1", ha="right", va="center", fontsize=5.6, color="#6B7480")
    arrow(ax2, 24, 57, 24, 51.8)
    rbox(ax2, 6, 43.5, 36, 8.2, "Denoiser  fθ(x(t), t)\npredict x0 at every position", face="#E6F0FA", edge=BLUE,
         lw=0.7, size=5.8)
    arrow(ax2, 24, 43.5, 24, 38.5)
    rbox(ax2, 4, 23.5, 54, 15.8, "", face="white", edge="#4D5661", lw=0.6)
    rng3 = np.random.default_rng(11)
    H = rng3.random((6, 16))
    H[:, hide_mask] *= 1.25
    H = np.clip(H, 0, 1)
    ax2.imshow(H, extent=(6, 50, 25.2, 34.4), origin="lower", cmap="Blues", vmin=0, vmax=1.2, aspect="auto", zorder=2)
    col_idx = int(np.flatnonzero(hide_mask)[0])
    ax2.add_patch(Rectangle((6 + col_idx * 44 / 16, 25.2), 44 / 16, 9.2, facecolor="none", edgecolor=ORANGE, lw=1.0, zorder=4))
    ax2.text(31, 36.8, "per-position class distribution  pθ(x0 | x(t))", ha="center", va="center", fontsize=5.3, color="#4D5661")
    arrow(ax2, 20, 23.5, 26, 19.2, color="#8C97A3", lw=0.7)
    arrow(ax2, 43, 23.5, 70, 19.2, color="#8C97A3", lw=0.7)
    rbox(ax2, 4, 10.2, 46, 8.4, "stay MASK\nprob (t−1)/t", face="#F4F6F8", edge="#6F7B88", lw=0.7, size=5.8)
    rbox(ax2, 52, 10.2, 44, 8.4, "reveal x0 ~ pθ\nprob 1/t", face="#E6F0FA", edge=BLUE, lw=0.7, size=5.8)
    # x_{t-1} strip below
    for i in range(16):
        col = "#DCE3EA" if i in np.flatnonzero(hide_mask)[:4] else "#FFFFFF"
        if i == col_idx:
            col = BLUE
        ax2.add_patch(Rectangle((28 + i * 2.55, 1.2), 2.55, 4.4, facecolor=col, edgecolor="#C4CBD3", lw=0.3))
    ax2.text(26, 3.4, "x(t−1)", ha="right", va="center", fontsize=6.2)
    arrow(ax2, 27, 10.2, 39, 6.0, color="#8C97A3", lw=0.7)
    arrow(ax2, 74, 10.2, 60, 6.0, color="#8C97A3", lw=0.7)

    # (c) remaining masked fraction schedules
    ax3 = fig.add_subplot(gs[1, 1])
    lightgrid(ax3)
    T = 128
    steps = np.arange(T, -1, -1)
    rem_random = np.maximum(steps - 1, 0) / T
    n = 1024
    rem_conf = []
    vals = {T: 1.0}
    for t in range(T, 0, -1):
        n -= int(np.ceil(n / t))
        vals[t - 1] = max(n, 0) / 1024.0
    rem_conf = [vals[t] for t in steps]
    ax3.plot(steps, rem_random, color=BLUE, lw=1.2, label="random ancestor (expected)")
    ax3.plot(steps, rem_conf, color=ORANGE, lw=1.2, label="confidence (k = ceil(n/t))")
    ax3.set_xlim(T + 2, 0)
    ax3.set_ylim(-0.03, 1.04)
    ax3.set_xlabel("Reverse step t")
    ax3.set_ylabel("Remaining masked fraction")
    ax3.legend(loc="upper right", fontsize=5.6)
    ax3.text(-0.26, 1.04, "(c)", transform=ax3.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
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
def recon_grid(root, split, case, levels, n_bars, outname, metrics=None, color=BLUE, figsize=(6.6, 6.1)):
    x1 = n_bars * 16
    fig, axes = plt.subplots(len(levels), 3, figsize=figsize, sharex="col", sharey="row",
                             gridspec_kw=dict(wspace=0.1, hspace=0.14))
    fig.subplots_adjust(left=0.16, right=0.99, top=0.94, bottom=0.085)
    col_titles = ["Original", "Masked input", "Reconstruction"]
    for r, lev in enumerate(levels):
        base = root / split / f"level{lev:02d}" / case
        ref = parse_midi(base / "reference" / "reference.mid")
        noi = parse_midi(base / "noisy" / "noisy.mid")
        pre = parse_midi(base / "prediction" / "prediction.mid")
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
    idx = read_csv(ROOT / "research/artifacts/long_pack_prog/index.csv")
    metrics = {}
    for r in idx:
        if r["split"] == "test" and r["j"] == "1":
            metrics[int(round(float(r["level"]) * 100))] = (float(r["pitch_acc"]), float(r["note_f1"]))
    recon_grid(ROOT / "research/artifacts/long_pack_prog", "test", "01",
               [25, 50, 75, 90], 16, "fig05_recon_examples_test.png", metrics=metrics, color=BLUE)


def fig06():
    idx = read_csv(ROOT / "artifacts/long_recon/index.csv")
    metrics = {}
    for r in idx:
        if r["split"] == "onerepublic":
            metrics[int(round(float(r["level"]) * 100))] = (float(r["pitch_acc"]), float(r["note_f1"]))
    recon_grid(ROOT / "artifacts/long_recon", "onerepublic", "00",
               [25, 50, 75, 90], 12, "fig06_counting_stars.png", metrics=metrics, color=ORANGE)


# ---------------------------------------------------------------------------
# Fig 7: generated samples
# ---------------------------------------------------------------------------
def fig07():
    z = np.load(ROOT / "research/artifacts/long_gen_final/generated.npz")
    tokens = z["tokens"]
    idx = read_csv(ROOT / "research/artifacts/long_gen_final/index.csv")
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
    base = ROOT / "Melody-Noise-E069-E070-Upload"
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
    for r in read_csv(ROOT / "Melody-Structure-E061-E068-Upload/04-generation/summary.csv"):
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
    cmp_ = load_json(ROOT / "LONG_DEMO/metrics/compare.json")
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
    rr = read_csv(ROOT / "Melody-Structure-E061-E068-Upload/04-generation/random_reveal/comparison.csv")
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
    cmp_ = load_json(ROOT / "LONG_DEMO/metrics/compare.json")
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
    data = load_json(ROOT / "LONG_DEMO/metrics/window_length_compare.json")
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


if __name__ == "__main__":
    fig01()
    fig02()
    fig03()
    fig04()
    fig05()
    fig06()
    fig07()
    fig08()
    fig09()
    fig10()
    fig11()
    fig12()
    fig13()
    fig14()
