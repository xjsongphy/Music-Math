"""Generate all figures for the Music & Math midterm report.

Run from repository root:
    python docs/midterm_report/scripts/plot_report_figures.py

Data sources are the repository's frozen artifacts (research/runs, LONG_DEMO,
Melody-Structure-E061-E068-Upload, Melody-Noise-E069-E070-Upload and
report_figures_out/fig08_scaling.png digitized by digitize_scaling.py).
Outputs go to docs/midterm_report/figures/.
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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = ROOT / "docs" / "midterm_report" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
C_BLUE = "#2B6CB0"
C_TEAL = "#2C7A7B"
C_AMBER = "#B7791F"
C_RED = "#C53030"
C_PURPLE = "#6B46C1"
C_GRAY = "#4A5568"
C_LIGHT = "#CBD5E0"
C_ORANGE = "#DD6B20"

plt.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.color": "#D9DEE5",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.75,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
    "savefig.dpi": 230,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "mathtext.fontset": "stix",
})


def save(fig, name):
    path = OUTDIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


# ----------------------------------------------------------------------------
# Token / MIDI helpers
# ----------------------------------------------------------------------------
HOLD, REST, PAD, MASK, PITCH_BASE = 0, 1, 2, 3, 4
PITCH_MIN = 24


def token_note_segments(tokens):
    segs = []
    cur = None
    for i, t in enumerate(tokens):
        t = int(t)
        if t >= PITCH_BASE:
            if cur is not None:
                segs.append((cur[0], i, cur[1]))
            cur = (i, t - PITCH_BASE + PITCH_MIN)
        elif t == HOLD:
            continue
        else:
            if cur is not None:
                segs.append((cur[0], i, cur[1]))
                cur = None
    if cur is not None:
        segs.append((cur[0], len(tokens), cur[1]))
    return segs


def parse_midi(path):
    """Parse the repo's own minimal MIDI writer output.

    render.write_midi encodes delta times little-endian 7-bit group order,
    so decode accordingly; note starts/durations are returned in 16th-note grid
    steps (4 steps per quarter note).
    """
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
                typ = tr[i]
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


def draw_token_roll(ax, tokens, x0=0, x1=None, ylim=None, color=C_BLUE, lw=1.4, ms=4.0,
                    mask_color="#9AA5B1"):
    tokens = np.asarray(tokens)
    if x1 is None:
        x1 = len(tokens)
    segs = token_note_segments(tokens)
    for s, e, p in segs:
        if e <= x0 or s >= x1:
            continue
        s2, e2 = max(s, x0), min(e, x1)
        ax.plot([s2, e2], [p, p], color=color, lw=lw, solid_capstyle="butt", zorder=2)
        if x0 <= s < x1:
            ax.plot([s], [p], "o", color=color, ms=ms, zorder=3)
    if mask_color is not None:
        mk = np.flatnonzero(tokens == MASK)
        for i in mk:
            if x0 <= i < x1:
                ax.plot([i, i], [ylim[0] if ylim else 0, ylim[1] if ylim else 80],
                        color=mask_color, lw=1.0, alpha=0.8, zorder=1)
    ax.set_xlim(x0, x1)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="both", alpha=0.25, lw=0.5)
    ax.tick_params(length=2)


def draw_note_roll(ax, notes, x0=0, x1=192, ylim=(50, 82), color=C_BLUE, lw=1.4, ms=4.0):
    for s, d, p in notes:
        e = s + d
        if e <= x0 or s >= x1:
            continue
        if e - s < 0.6:
            e = s + 0.6
        s2, e2 = max(s, x0), min(e, x1)
        ax.plot([s2, e2], [p, p], color=color, lw=lw, solid_capstyle="butt", zorder=2)
        if x0 <= s < x1:
            ax.plot([s], [p], "o", color=color, ms=ms, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(*ylim)
    ax.grid(axis="both", alpha=0.25, lw=0.5)
    ax.tick_params(length=2)


# ----------------------------------------------------------------------------
# fig01: token encoding
# ----------------------------------------------------------------------------
def fig01():
    z = np.load(ROOT / "research/data/bimmuda_long_1024/windows.npz")
    rows = [json.loads(l) for l in open(ROOT / "research/data/bimmuda_long_1024/windows.jsonl", encoding="utf8")]
    idx = next(i for i, r in enumerate(rows) if r["split"] == "test" and r["window_id"] == "1952_5#80")
    meta = rows[idx]
    tokens = z["tokens"][idx].astype(int)
    n = 64
    segs = token_note_segments(tokens[:n])
    pitches = [p for _, _, p in segs]
    ymin, ymax = min(pitches) - 2, max(pitches) + 2

    fig = plt.figure(figsize=(9.2, 4.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.0], hspace=0.06)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    for s, e, p in segs:
        ax1.plot([s, e], [p, p], color=C_BLUE, lw=3.6, solid_capstyle="butt", zorder=2)
        ax1.plot([s], [p], "o", color=C_RED, ms=4.5, zorder=3)
    for b in range(0, n + 1, 16):
        ax1.axvline(b, color="#A0AEC0", lw=0.7, ls="--", alpha=0.8)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlim(0, n)
    ax1.set_ylabel("MIDI 音高")
    ax1.set_title(f"由整数 token 解码的钢琴卷帘（前 4 小节）：{meta['title']} — {meta['artist']}")
    ax1.grid(axis="y", alpha=0.25)
    ax1.tick_params(labelbottom=False)
    for b in range(4):
        ax1.text(b * 16 + 8, ymin + 0.35, f"第 {b + 1} 小节", ha="center", va="bottom", fontsize=7.5, color=C_GRAY)

    # token strip
    cmap = plt.get_cmap("Blues")
    for i in range(n):
        t = tokens[i]
        if t >= PITCH_BASE:
            frac = (t - PITCH_BASE) / (88 - 4)
            col = cmap(0.35 + 0.6 * frac)
            txt = str(int(t))
            tc = "white"
        elif t == HOLD:
            col = "#D9DEE5"
            txt = "0"
            tc = "#4A5568"
        elif t == REST:
            col = "#FFFFFF"
            txt = "1"
            tc = "#718096"
        else:
            col = "#FBD38D"
            txt = str(int(t))
            tc = "#744210"
        ax2.add_patch(plt.Rectangle((i, 0), 1, 1, facecolor=col, edgecolor="#C5CDD8", lw=0.45))
        ax2.text(i + 0.5, 0.5, txt, ha="center", va="center", fontsize=4.6, color=tc)
    ax2.set_ylim(0, 1)
    ax2.set_yticks([])
    ax2.set_xlim(0, n)
    ax2.set_xticks(np.arange(0, n + 1, 8))
    ax2.set_xlabel("十六分音符网格（64 格 = 4 小节，每小节 16 格）")
    ax2.spines["left"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    # legend patches
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=C_BLUE, label="起音：token = 4 + MIDI 音高 − 24"),
               Patch(facecolor="#D9DEE5", label="延音 HOLD = 0"),
               Patch(facecolor="#FFFFFF", edgecolor="#C5CDD8", label="休止 REST = 1"),
               Patch(facecolor="#9AA5B1", label="遮盖 MASK = 3（扩散吸收态）")]
    ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=4,
               frameon=False, handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(bottom=0.2)
    save(fig, "fig01_encoding.png")


# ----------------------------------------------------------------------------
# fig02: architecture diagram
# ----------------------------------------------------------------------------
def box(ax, x, y, w, h, text, face="#EAF2FB", edge=C_BLUE, size=7.6, weight="normal",
        radius=1.2, lw=1.0, color="#1A202C"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={radius}",
                           linewidth=lw, edgecolor=edge, facecolor=face, zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=color, weight=weight, zorder=3, linespacing=1.25)
    return patch


def arrow(ax, x1, y1, x2, y2, color=C_GRAY, lw=1.1, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
                                 color=color, linewidth=lw, linestyle=ls, zorder=1))


def fig02():
    fig, ax = plt.subplots(figsize=(9.6, 8.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # input
    box(ax, 4, 88, 46, 9, "输入序列 x_t ∈ {0,…,88}^1024\n（64 小节，可见符号与 MASK）",
        face="#F7FAFC", edge=C_GRAY, size=8.2)
    # draw mini token strip inside input box
    cols = ["#2B6CB0", "#D9DEE5", "#FFFFFF", "#2C7A7B", "#9AA5B1", "#2B6CB0", "#FFFFFF", "#D9DEE5",
            "#2B6CB0", "#9AA5B1", "#2C7A7B", "#FFFFFF", "#D9DEE5", "#2B6CB0", "#9AA5B1", "#FFFFFF"]
    for i, c in enumerate(cols):
        ax.add_patch(plt.Rectangle((50 + i * 2.6, 89.2), 2.4, 5.0, facecolor=c,
                                   edgecolor="#A0AEC0", lw=0.4))
    ax.text(70.8, 86.2, "前 16 格示意", ha="center", fontsize=6.5, color=C_GRAY)

    # embedding frame
    box(ax, 4, 70, 92, 13, "", face="#F7FAFC", edge="#A0AEC0", lw=0.9)
    ax.text(6, 80.6, "嵌入层（逐位置相加 ⊕）", fontsize=8.0, color=C_GRAY, ha="left")
    ew = 19.5
    box(ax, 7, 71.8, ew, 6.8, "Token 嵌入\n89 × 192", face="#EAF2FB", size=7.2)
    box(ax, 29.5, 71.8, ew, 6.8, "绝对位置嵌入\n1024 × 192", face="#E6FFFA", edge=C_TEAL, size=7.2)
    box(ax, 52, 71.8, ew, 6.8, "小节拍位嵌入\n16 × 192", face="#FFFAF0", edge=C_AMBER, size=7.2)
    box(ax, 74.5, 71.8, ew, 6.8, "扩散步嵌入\n129 × 192", face="#F3E8FF", edge=C_PURPLE, size=7.2)
    for x in (26.8, 49.3, 71.8):
        ax.text(x, 75.2, "+", ha="center", va="center", fontsize=13, color=C_GRAY)
    arrow(ax, 27, 88, 27, 83.2)
    arrow(ax, 27, 70, 50, 61.2)

    # hybrid frame
    box(ax, 4, 27, 92, 33, "", face="#F8FAFC", edge=C_BLUE, lw=1.2)
    ax.text(6, 57.2, "Hybrid 去噪主干（d = 192，2.59M 参数）", fontsize=8.6, color=C_BLUE, weight="bold")
    box(ax, 8, 46.5, 84, 8.2, "3 × 膨胀一维卷积块：Conv1D(k=3, dilation=1,2,4) + FiLM(t) + 残差 + GELU + LayerNorm",
        face="#EAF2FB", edge=C_BLUE, size=7.4)
    arrow(ax, 50, 46.5, 50, 42.0)
    box(ax, 8, 32.0, 84, 9.5, "4 × Transformer Encoder 层：4 头自注意力 + FFN(192→768→192) + 残差 + LayerNorm\n（双向全序列注意力，pre-norm，dropout 0.1）",
        face="#E6FFFA", edge=C_TEAL, size=7.4)
    ax.text(86, 28.2, "局部卷积先验 + 全序列上下文", fontsize=6.8, color=C_GRAY, ha="right")

    # output
    arrow(ax, 50, 27, 50, 23.5)
    box(ax, 12, 15.0, 76, 8.0, "LayerNorm → Linear(192 → 89) → 每个位置预测 p_θ(x₀ | x_t)\n输出维度 1024 × 89",
        face="#FFFFFF", edge=C_GRAY, size=7.8)
    arrow(ax, 30, 15, 28, 10.5)
    arrow(ax, 70, 15, 72, 10.5)
    box(ax, 4, 1.5, 44, 8.6, "训练：仅对遮盖位置计算交叉熵\n步权重 w(t) × 音高权重（重建 1+4，生成 1）",
        face="#FFFAF0", edge=C_AMBER, size=7.4)
    box(ax, 52, 1.5, 44, 8.6, "推理：重建 one-shot argmax；生成从全 MASK 出发\n128 步祖先揭盖，top-k 20 / 温度 1.0",
        face="#FFF5F5", edge=C_RED, size=7.4)
    save(fig, "fig02_architecture.png")


# ----------------------------------------------------------------------------
# fig03: diffusion process
# ----------------------------------------------------------------------------
def fig03():
    z = np.load(ROOT / "research/data/bimmuda_long_1024/windows.npz")
    rows = [json.loads(l) for l in open(ROOT / "research/data/bimmuda_long_1024/windows.jsonl", encoding="utf8")]
    idx = next(i for i, r in enumerate(rows) if r["split"] == "test" and r["window_id"] == "1952_5#80")
    tokens = z["tokens"][idx][:64].astype(int)
    rng = np.random.default_rng(2026)

    fig = plt.figure(figsize=(9.6, 5.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.33)
    ax = fig.add_subplot(gs[0])
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    cmap = plt.get_cmap("Blues")
    for row, lev in enumerate(levels):
        y = len(levels) - 1 - row
        hide = rng.random(len(tokens)) < lev if lev > 0 else np.zeros(len(tokens), bool)
        for i, t in enumerate(tokens):
            if hide[i]:
                col = "#718096" if t != MASK else "#A0AEC0"
            elif t >= PITCH_BASE:
                col = cmap(0.45 + 0.5 * (t - PITCH_BASE) / 84)
            elif t == HOLD:
                col = "#D9DEE5"
            else:
                col = "#FFFFFF"
            ax.add_patch(plt.Rectangle((i, y), 1, 0.86, facecolor=col, edgecolor="#CBD5E0", lw=0.25))
        ax.text(-1.5, y + 0.43, f"t/T = {lev:.2f}", ha="right", va="center", fontsize=7.8)
    ax.set_xlim(-16, 64)
    ax.set_ylim(-0.2, 5.2)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, 65, 16))
    ax.set_xlabel("十六分音符网格（前 64 格 = 4 小节）")
    ax.set_title("前向加噪 q(x_t | x₀)：每个位置以概率 t/T 被替换为吸收态 MASK（深灰）", pad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#718096", label="MASK (3)"),
                       Patch(facecolor=C_BLUE, label="起音"),
                       Patch(facecolor="#D9DEE5", label="HOLD"),
                       Patch(facecolor="white", edgecolor="#CBD5E0", label="REST")],
              loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=4, frameon=False)

    # reverse pipeline
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 36)
    ax2.axis("off")
    ax2.text(0, 34, "反向生成 / 重建 p_θ(x_{t−1} | x_t)：先由网络预测 x₀ 分布，再按吸收核揭盖", fontsize=8.8, color=C_BLUE)
    boxes = [
        (1, 17, 16, 12, "x_T\n全 MASK", "#F7FAFC", C_GRAY),
        (20, 17, 19, 12, "网络 f_θ(x_t, t)\n每位置输出 x₀ 分布", "#EAF2FB", C_BLUE),
        (42, 17, 18, 12, "揭盖规则\n随机 / 置信度", "#E6FFFA", C_TEAL),
        (63, 17, 16, 12, "x_{t−1}\n部分已确定", "#FFFAF0", C_AMBER),
        (82, 17, 16, 12, "x₀\n完整旋律", "#FFF5F5", C_RED),
    ]
    for x, y, w, h, txt, fc, ec in boxes:
        box(ax2, x, y, w, h, txt, face=fc, edge=ec, size=7.0)
    for x1, x2 in [(17, 20), (39, 42), (60, 63), (79, 82)]:
        arrow(ax2, x1, 23, x2, 23)
    # loop-back arrow
    arrow(ax2, 71, 17, 29.5, 10.5, color=C_GRAY, ls="--")
    ax2.plot([71, 29.5], [10.5, 10.5], color=C_GRAY, lw=1.0, ls="--")
    arrow(ax2, 29.5, 10.5, 29.5, 16.5, color=C_GRAY, ls="--")
    ax2.text(50, 7.0, "重复 t = T, T−1, …, 1；仍遮盖位置以 1/t 概率揭盖并采样（随机祖先），"
                      "或每步揭最高置信度的 ceil(n_miss / t) 个位置（置信度优先）",
             ha="center", fontsize=7.3, color=C_GRAY)
    ax2.text(50, 1.5, "重建：一次前向对全部遮盖位置取 argmax（one-shot）；生成：从 x_T 全遮盖经 128 步生成完整 1024 格序列",
             ha="center", fontsize=7.3, color=C_GRAY)
    save(fig, "fig03_diffusion.png")


# ----------------------------------------------------------------------------
# fig04: reconstruction metrics
# ----------------------------------------------------------------------------
def load_summary(path):
    out = {}
    for r in read_csv(path):
        out[(r["split"], float(r["level"]))] = {k: (float(v) if v not in ("", None) else None)
                                                for k, v in r.items() if k not in ("split", "level")}
    return out


def fig04():
    prog = load_summary(ROOT / "research/runs/long_prog_1024_full/summary.csv")
    direct = load_summary(ROOT / "research/runs/long_eval_final/summary.csv")
    levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    x = [int(l * 100) for l in levels]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.5))
    ax = axes[0, 0]
    for key, label, col, mk in [
        ("token_acc", "token 准确率", C_GRAY, "D"),
        ("pitch_onset_acc", "音高起音准确率", C_BLUE, "o"),
        ("note_f1", "音符 F1", C_RED, "v"),
        ("struct_corr", "结构相关", C_TEAL, "s"),
        ("key_match", "调性匹配", C_AMBER, "^"),
    ]:
        vals = [prog[("test", l)][key] for l in levels]
        ax.plot(x, vals, marker=mk, color=col, label=label)
    ax.set_xticks(x)
    ax.set_xlabel("遮盖比例 (%)")
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1.02)
    ax.set_title("(a) test：各指标随遮盖比例变化")
    ax.legend(frameon=False, ncol=2, loc="lower left")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for split, label, col in [("val", "验证集", C_TEAL), ("test", "test", C_BLUE),
                              ("onerepublic", "OneRepublic 留出", C_RED)]:
        ax.plot(x, [prog[(split, l)]["pitch_onset_acc"] for l in levels], marker="o", color=col, label=label)
    ax.plot(x, [direct[("test", l)]["pitch_onset_acc"] for l in levels], marker="o", ls="--",
            color="#A0AEC0", label="直接 1024（test）")
    ax.set_xticks(x)
    ax.set_xlabel("遮盖比例 (%)")
    ax.set_ylabel("音高起音准确率")
    ax.set_ylim(0.2, 0.9)
    ax.set_title("(b) 三套划分与直接 1024 对照")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for split, label, col in [("test", "test", C_BLUE), ("onerepublic", "OneRepublic", C_RED)]:
        ax.plot(x, [prog[(split, l)]["struct_corr"] for l in levels], marker="s", color=col, label=f"{label} 结构相关")
        ax.plot(x, [prog[(split, l)]["key_match"] for l in levels], marker="^", ls="--", color=col,
                alpha=0.75, label=f"{label} 调性匹配")
    ax.set_xticks(x)
    ax.set_xlabel("遮盖比例 (%)")
    ax.set_ylabel("相关 / 匹配率")
    ax.set_ylim(0.3, 1.03)
    ax.set_title("(c) 长程结构相关与调性匹配")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    for split, label, col in [("test", "test", C_BLUE), ("onerepublic", "OneRepublic", C_RED)]:
        ax.plot(x, [prog[(split, l)]["dup_pred"] for l in levels], marker="o", color=col, label=f"{label} 预测")
        tgt = prog[(split, levels[0])]["dup_target"]
        ax.axhline(tgt, color=col, ls=":", lw=1.2, alpha=0.8)
        ax.text(90, tgt + 0.012, f"{label} 目标 {tgt:.2f}", color=col, fontsize=7.2, ha="right")
    ax.set_xticks(x)
    ax.set_xlabel("遮盖比例 (%)")
    ax.set_ylabel("精确重复小节比例")
    ax.set_ylim(0, 0.7)
    ax.set_title("(d) 精确重复小节比例：预测 vs 真实目标")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig04_recon_metrics.png")


# ----------------------------------------------------------------------------
# fig05 / fig06: reconstruction example grids
# ----------------------------------------------------------------------------
def recon_grid(root, split, case, levels, n_bars, title, outname, metrics=None,
               row_label="遮盖", color=C_BLUE, figsize=(9.8, 7.2)):
    x1 = n_bars * 16
    fig, axes = plt.subplots(len(levels), 3, figsize=figsize, sharex="col", sharey="row")
    col_titles = ["原旋律", "加遮盖输入", "模型重建"]
    for r, lev in enumerate(levels):
        base = root / split / f"level{lev:02d}" / case
        ref = parse_midi(base / "reference" / "reference.mid")
        noi = parse_midi(base / "noisy" / "noisy.mid")
        pre = parse_midi(base / "prediction" / "prediction.mid")
        allp = [p for _, _, p in ref + pre]
        ymin, ymax = min(allp) - 2, max(allp) + 2
        for c, notes in enumerate([ref, noi, pre]):
            ax = axes[r, c]
            draw_note_roll(ax, notes, 0, x1, (ymin, ymax), color=color if c != 1 else C_AMBER)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.5, pad=5)
            if c == 0:
                lbl = f"{row_label} {lev}%"
                if metrics:
                    m = metrics.get(lev)
                    if m:
                        lbl += f"\n音高 {m[0]:.2f}  音符F1 {m[1]:.2f}"
                ax.set_ylabel(lbl, fontsize=8.0)
            if r == len(levels) - 1:
                ax.set_xlabel("网格位置（十六分音符）")
            for b in range(0, x1 + 1, 64):
                ax.axvline(b, color="#A0AEC0", lw=0.45, ls="--", alpha=0.6)
    fig.suptitle(title, fontsize=10.5, y=1.005)
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    save(fig, outname)


def fig05():
    idx = read_csv(ROOT / "research/artifacts/long_pack_prog/index.csv")
    metrics = {}
    for r in idx:
        if r["split"] == "test" and r["j"] == "1":
            metrics[int(round(float(r["level"]) * 100))] = (float(r["pitch_acc"]), float(r["note_f1"]))
    recon_grid(ROOT / "research/artifacts/long_pack_prog", "test", "01",
               [25, 50, 75, 90], 16,
               "test 示例：I Had Some Help（窗口 2024_4#336）前 16 小节在不同遮盖比例下的重建",
               "fig05_recon_examples_test.png", metrics=metrics)


def fig06():
    idx = read_csv(ROOT / "artifacts/long_recon/index.csv")
    metrics = {}
    for r in idx:
        if r["split"] == "onerepublic":
            metrics[int(round(float(r["level"]) * 100))] = (float(r["pitch_acc"]), float(r["note_f1"]))
    recon_grid(ROOT / "artifacts/long_recon", "onerepublic", "00",
               [25, 50, 75, 90], 12,
               "Counting Stars 经典副歌片段（窗口 2014_5#0，前 12 小节）重建",
               "fig06_counting_stars.png", metrics=metrics, color=C_RED, figsize=(9.8, 7.2))


# ----------------------------------------------------------------------------
# fig07: generated samples piano rolls
# ----------------------------------------------------------------------------
def fig07():
    z = np.load(ROOT / "research/artifacts/long_gen_final/generated.npz")
    tokens = z["tokens"]
    idx = read_csv(ROOT / "research/artifacts/long_gen_final/index.csv")
    picks = [0, 3, 5, 7]
    all_p = []
    for i in picks:
        all_p += [p for _, _, p in token_note_segments(tokens[i])]
    ymin, ymax = min(all_p) - 2, max(all_p) + 2
    fig, axes = plt.subplots(len(picks), 1, figsize=(9.6, 5.8), sharex=True, sharey=True)
    for ax, i in zip(axes, picks):
        draw_token_roll(ax, tokens[i], 0, 1024, (ymin, ymax), color=C_BLUE, lw=1.1, ms=2.5, mask_color=None)
        for b in range(0, 1025, 64):
            ax.axvline(b, color="#A0AEC0", lw=0.4, ls="--", alpha=0.6)
        r = idx[i]
        ax.set_ylabel(f"样本 {i:02d}\nseed {r['seed']}", fontsize=7.8)
        ax.text(1012, ymax - 1.2, f"密度 {float(r['density']):.2f} · 休止 {float(r['rest_fraction']):.2f} · 音域 {r['pitch_span']}",
                ha="right", va="top", fontsize=7.0, color=C_GRAY,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.5))
    axes[-1].set_xlabel("十六分音符网格（1024 格 = 64 小节 ≈ 128.5 秒 @120 BPM）")
    axes[0].set_title("1024 token 无条件生成样本（从 10 首中选取 4 首）：完整 2 分钟钢琴卷帘", pad=6)
    fig.tight_layout(h_pad=0.35)
    save(fig, "fig07_generated_samples.png")


# ----------------------------------------------------------------------------
# fig08: perturbation E069/E070
# ----------------------------------------------------------------------------
def fig08():
    base = ROOT / "Melody-Noise-E069-E070-Upload"
    e69 = read_csv(base / "E069/summary.csv")
    e70 = read_csv(base / "E070/summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    ax = axes[0]
    styles = {"pick": ("仅符号", C_BLUE, "o"), "time": ("仅揭盖时间", C_AMBER, "s"),
              "both": ("联合重抽", C_TEAL, "^")}
    xs = [0, 1, 10, 51, 102]
    xpos = np.arange(len(xs))
    for kind, (label, col, mk) in styles.items():
        rows = [r for r in e69 if r["kind"] == kind and int(r["n"]) > 0]
        rows.sort(key=lambda r: int(r["n"]))
        xp = [xs.index(int(r["n"])) for r in rows]
        vals = [float(r["strict_f1"]) for r in rows]
        lo = [float(r["strict_f1"]) - float(r["strict_lo"]) for r in rows]
        hi = [float(r["strict_hi"]) - float(r["strict_f1"]) for r in rows]
        ax.errorbar(xp, vals, yerr=[lo, hi], marker=mk, color=col, capsize=2.5, lw=1.4,
                    label=label, ms=4.5)
    ax.axhline(1.0, color="#A0AEC0", ls=":", lw=1.0)
    ax.plot([0], [1.0], marker="o", color=C_GRAY, ms=4.5)
    ax.text(0.1, 0.985, "参照（0）", fontsize=6.8, color=C_GRAY, va="top")
    ax.set_xticks(xpos)
    ax.set_xticklabels([str(v) for v in xs])
    ax.set_xlabel("重抽位置数（占 1024 格）")
    ax.set_ylabel("严格 F1（起音+音高）")
    ax.set_ylim(0, 1.03)
    ax.set_title("(a) 扰动规模与全曲严格 F1")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.3)

    ax = axes[1]
    stages = ["Q1", "Q2", "Q3", "Q4"]
    for prefix, label, col, mk in [("pick10", "重抽 10 格符号", C_BLUE, "o"),
                                   ("force1", "强制改变 1 格符号", C_RED, "s")]:
        rows = [next(r for r in e70 if r["condition"] == f"{prefix}_{q}") for q in stages]
        vals = [float(r["strict_f1"]) for r in rows]
        lo = [float(r["strict_f1"]) - float(r["strict_lo"]) for r in rows]
        hi = [float(r["strict_hi"]) - float(r["strict_f1"]) for r in rows]
        ax.errorbar(range(4), vals, yerr=[lo, hi], marker=mk, color=col, capsize=2.5, label=label)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1\n步128–97", "Q2\n96–65", "Q3\n64–33", "Q4\n32–1"])
    ax.set_ylabel("严格 F1")
    ax.set_ylim(0.55, 1.03)
    ax.set_title("(b) 生成阶段（早 → 晚）的保留程度")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[2]
    rows = [next(r for r in e70 if r["condition"] == f"pick10_{q}") for q in stages]
    bars = [float(r["bars_changed"]) for r in rows]
    ax.bar(range(4), bars, color=[C_RED, C_ORANGE, C_AMBER, C_TEAL], width=0.62)
    for i, v in enumerate(bars):
        ax.text(i, v + 1.0, f"{v:.1f}", ha="center", fontsize=7.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
    ax.set_ylabel("整首 64 小节中变化的小节数")
    ax.set_ylim(0, 55)
    ax.set_title("(c) 每阶段重抽 10 格导致的波及范围")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig08_perturbation.png")


# ----------------------------------------------------------------------------
# fig09: repetition / motif statistics
# ----------------------------------------------------------------------------
def load_study_summary():
    out = {}
    for r in read_csv(ROOT / "Melody-Structure-E061-E068-Upload/04-generation/summary.csv"):
        out[(r["group"], r["metric"])] = (float(r["mean"]), float(r["lo"]), float(r["hi"]), int(r["n"]))
    return out


def fig09():
    s = load_study_summary()
    groups = ["real", "rec10", "rec25", "rec50", "rec75", "rec90", "gen"]
    glabels = ["原曲", "10%", "25%", "50%", "75%", "90%", "生成"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    ax = axes[0]
    x = np.arange(len(groups))
    for metric, label, col, mk in [("exact4", "四小节精确复现", C_BLUE, "o"),
                                   ("rhythm4", "四小节起音节奏复现", C_AMBER, "s")]:
        vals = [s[(g, metric)][0] for g in groups]
        lo = [s[(g, metric)][0] - s[(g, metric)][1] for g in groups]
        hi = [s[(g, metric)][2] - s[(g, metric)][0] for g in groups]
        ax.errorbar(x, vals, yerr=[lo, hi], marker=mk, color=col, capsize=2.5, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(glabels)
    ax.set_xlabel("条件（原曲 / 不同遮盖比例重建 / 生成）")
    ax.set_ylabel("重复率")
    ax.set_ylim(-0.02, 0.56)
    ax.set_title("(a) 四小节重复率随遮盖比例下降")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    names = ["保留重复线索", "随机交换", "遮住重复线索"]
    vals = [66.05, 58.83, 50.15]
    cols = [C_BLUE, C_AMBER, C_RED]
    ax.bar(range(3), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.2f}%", ha="center", fontsize=7.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=7.6)
    ax.set_ylim(0, 90)
    ax.set_ylabel("遮盖位置音高准确率 (%)")
    ax.set_title("(b) 50% 遮盖：重复乐句线索的净效应")
    ax.text(0.5, 0.92, "保留 − 遮住 = +15.91 个百分点\n25% / 75% 遮盖增益为 +18.15 / +15.41",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.1, color=C_GRAY)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    cmp_ = load_json(ROOT / "LONG_DEMO/metrics/compare.json")
    real = cmp_["real"]["1024"]
    gen = cmp_["generated"]["1024"]
    metrics = [("精确重复小节", "duplicate_ratio", "%.3f"),
               ("四小节精确动机", "motif4_repetition", "%.3f"),
               ("高相似小节对", "high_sim_ratio", "%.3f"),
               ("远距高相似", "long_high_sim_ratio", "%.3f")]
    xs = np.arange(len(metrics))
    w = 0.36
    rv = [real[k] for _, k, _ in metrics]
    gv = [gen[k] for _, k, _ in metrics]
    ax.bar(xs - w / 2, rv, width=w, color=C_GRAY, label="真实 test (49 窗)")
    ax.bar(xs + w / 2, gv, width=w, color=C_RED, label="模型生成 (10 首)")
    for i in range(len(metrics)):
        ax.text(xs[i] - w / 2, rv[i] + 0.008, f"{rv[i]:.3f}", ha="center", fontsize=6.8)
        ax.text(xs[i] + w / 2, gv[i] + 0.008, f"{gv[i]:.3f}", ha="center", fontsize=6.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([n for n, _, _ in metrics], fontsize=7.4)
    ax.set_ylim(0, 0.56)
    ax.set_ylabel("比例")
    ax.set_title("(c) 1024 长旋律长程重复：真实 vs 生成")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig09_repetition.png")


# ----------------------------------------------------------------------------
# fig10: contour and rhythm
# ----------------------------------------------------------------------------
def fig10():
    s = load_study_summary()
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6))
    ax = axes[0, 0]
    parts = [("peak", "峰", "#2B6CB0"), ("valley", "谷", "#63B3ED"),
             ("flat", "含同音/水平", "#E2E8F0"), ("slope", "连续上升/下降", "#B7791F")]
    groups = ["real", "rec50", "gen"]
    labels = ["原曲", "50% 重建", "自主生成"]
    bottom = np.zeros(3)
    for key, label, col in parts:
        vals = np.array([s[(g, key)][0] for g in groups]) * 100
        ax.bar(range(3), vals, bottom=bottom, color=col, width=0.58, label=label,
               edgecolor="white", lw=0.5)
        bottom += vals
    for i in range(3):
        ax.text(i, 101, f"峰谷 {s[(groups[i], 'extrema')][0]*100:.1f}%", ha="center", fontsize=7.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("三音组占比 (%)")
    ax.set_title("(a) 三音旋律轮廓构成")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=2, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    noise_groups = ["real", "rec10", "rec25", "rec50", "rec75", "rec90"]
    noise_labels = ["原曲", "10", "25", "50", "75", "90"]
    vals = [s[(g, "jump")][0] for g in noise_groups]
    lo = [s[(g, "jump")][0] - s[(g, "jump")][1] for g in noise_groups]
    hi = [s[(g, "jump")][2] - s[(g, "jump")][0] for g in noise_groups]
    ax.errorbar(range(6), vals, yerr=[lo, hi], marker="o", color=C_BLUE, capsize=2.5)
    ax.axhline(s[("real", "jump")][0], color=C_GRAY, ls=":", lw=1.0)
    ax.plot([6], [s[("gen", "jump")][0]], marker="D", color=C_RED, ms=6, label="自主生成")
    ax.set_xticks(range(7))
    ax.set_xticklabels(noise_labels + ["生成"])
    ax.set_xlabel("条件（% 遮盖 / 生成）")
    ax.set_ylabel("峰谷两侧平均音程（半音）")
    ax.set_ylim(2.5, 6.6)
    ax.set_title("(b) 转折幅度随遮盖比例增大")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    rm = [("density", "每拍起音数"), ("offbeat", "拍间起音占比"), ("sustain", "拍间跨拍率"), ("silence", "休止格占比")]
    x = np.arange(len(rm))
    w = 0.26
    for j, (g, label, col) in enumerate([("real", "原曲", C_GRAY), ("rec50", "50% 重建", C_BLUE), ("gen", "生成", C_RED)]):
        vals = [s[(g, k)][0] for k, _ in rm]
        ax.bar(x + (j - 1) * w, vals, width=w, color=col, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in rm], fontsize=7.4)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("数值")
    ax.set_title("(c) 节奏组织：密度、拍位与延音")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    # confidence vs random reveal comparison (32 seeds)
    rr = read_csv(ROOT / "Melody-Structure-E061-E068-Upload/04-generation/random_reveal/comparison.csv")
    rr_map = {r["metric"]: r for r in rr}
    metrics = [("density", "每拍起音数"), ("sustain", "拍间跨拍率")]
    x = np.arange(2)
    w = 0.26
    conf = [float(rr_map[k]["confidence"]) for k, _ in metrics]
    rand = [float(rr_map[k]["random"]) for k, _ in metrics]
    realv = [s[("real", k)][0] for k, _ in metrics]
    ax.bar(x - w, realv, width=w, color=C_GRAY, label="原曲")
    ax.bar(x, conf, width=w, color=C_BLUE, label="置信度优先")
    ax.bar(x + w, rand, width=w, color=C_TEAL, label="随机揭盖")
    for i, v in enumerate(conf):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.0)
    for i, v in enumerate(rand):
        ax.text(i + w, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("数值")
    ax.set_title("(d) 采样揭盖方式对照（32 个相同种子）")
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=7.0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig10_contour_rhythm.png")


# ----------------------------------------------------------------------------
# fig11: long-range structure real vs generated
# ----------------------------------------------------------------------------
def fig11():
    cmp_ = load_json(ROOT / "LONG_DEMO/metrics/compare.json")
    real = cmp_["real"]["1024"]
    gen = cmp_["generated"]["1024"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    ax = axes[0]
    keys = [("density", "音符密度"), ("rest_fraction", "休止占比"),
            ("stepwise_ratio", "级进比例"), ("key_mode_share", "调性稳定度")]
    x = np.arange(len(keys))
    w = 0.36
    ax.bar(x - w / 2, [real[k] for k, _ in keys], width=w, color=C_GRAY, label="真实 test")
    ax.bar(x + w / 2, [gen[k] for k, _ in keys], width=w, color=C_RED, label="模型生成")
    for i, (k, _) in enumerate(keys):
        ax.text(x[i] - w / 2, real[k] + 0.02, f"{real[k]:.2f}", ha="center", fontsize=6.8)
        ax.text(x[i] + w / 2, gen[k] + 0.02, f"{gen[k]:.2f}", ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in keys], fontsize=7.4)
    ax.set_ylim(0, 1.18)
    ax.set_title("(a) 局部统计")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    keys = [("duplicate_ratio", "精确重复\n小节"), ("motif4_repetition", "4 小节\n精确动机"),
            ("high_sim_ratio", "高相似\n小节对"), ("long_high_sim_ratio", "远距\n高相似")]
    x = np.arange(len(keys))
    ax.bar(x - w / 2, [real[k] for k, _ in keys], width=w, color=C_GRAY, label="真实 test")
    ax.bar(x + w / 2, [gen[k] for k, _ in keys], width=w, color=C_RED, label="模型生成")
    for i, (k, _) in enumerate(keys):
        ax.text(x[i] - w / 2, real[k] + 0.008, f"{real[k]:.3f}", ha="center", fontsize=6.8)
        ax.text(x[i] + w / 2, gen[k] + 0.008, f"{gen[k]:.3f}", ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in keys], fontsize=7.4)
    ax.set_ylim(0, 0.56)
    ax.set_title("(b) 长程重复结构")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    lags = [4, 8, 16, 32]
    rv = [real[f"lag{l}"] for l in lags]
    gv = [gen[f"lag{l}"] for l in lags]
    ax.plot(lags, rv, marker="o", color=C_GRAY, label="真实 test")
    ax.plot(lags, gv, marker="s", color=C_RED, label="模型生成")
    ax.set_xticks(lags)
    ax.set_xlabel("相隔小节数 lag")
    ax.set_ylabel("平均自相似度")
    ax.set_ylim(0.28, 0.41)
    ax.set_title("(c) 小节自相似度随间隔变化")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig11_structure_long.png")


# ----------------------------------------------------------------------------
# fig12: window length study
# ----------------------------------------------------------------------------
def fig12():
    data = load_json(ROOT / "LONG_DEMO/metrics/window_length_compare.json")
    Ls = [r["L"] for r in data]
    x = np.arange(len(Ls))
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.4))
    ax = axes[0, 0]
    for level, label, col, mk in [(10, "10% 遮盖", C_BLUE, "o"), (50, "50% 遮盖", C_AMBER, "s"),
                                  (90, "90% 遮盖", C_RED, "^")]:
        ax.plot(x, [r[f"test_{level}_pitch"] for r in data], marker=mk, color=col, label=label)
    ax.plot(x[-1], 0.750, marker="*", color=C_TEAL, ms=11, label="1024 渐进式")
    ax.plot(x[-2], 0.630, marker="D", color=C_TEAL, ms=5, label="512（300 epoch）")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n({r['seconds']:.0f}s)" for l, r in zip(Ls, data)])
    ax.set_xlabel("窗口长度 token（@120 BPM 时长）")
    ax.set_ylabel("test 音高起音准确率")
    ax.set_ylim(0.15, 0.82)
    ax.set_title("(a) 重建：上下文越长，音高恢复越高")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.0)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for key, label, col, mk in [("test_10_token", "token 准确率", C_GRAY, "D"),
                                ("test_10_f1", "音符 F1", C_RED, "v"),
                                ("test_10_struct", "结构相关", C_TEAL, "s")]:
        ax.plot(x, [r[key] for r in data], marker=mk, color=col, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(Ls)
    ax.set_xlabel("窗口长度 token")
    ax.set_ylabel("10% 遮盖下指标")
    ax.set_ylim(0.3, 1.02)
    ax.set_title("(b) 重建：10% 遮盖下的 token / 音符 / 结构")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(x, [r["gen_rhythm"] for r in data], marker="o", color=C_RED, label="模型生成")
    ax.plot(x, [r["real_rhythm"] for r in data], marker="s", ls="--", color=C_GRAY, label="真实同长度")
    ax.set_xticks(x)
    ax.set_xticklabels(Ls)
    ax.set_xlabel("窗口长度 token")
    ax.set_ylabel("4 小节节奏动机重复率")
    ax.set_ylim(-0.02, 0.42)
    ax.set_title("(c) 生成：长程节奏动机重复仍缺失")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(x, [r["train_windows"] for r in data], marker="o", color=C_BLUE, label="训练窗口数")
    ax.plot(x, [r["test_windows"] for r in data], marker="s", ls="--", color=C_GRAY, label="test 窗口数")
    ax.set_yscale("log")
    for i, r in enumerate(data):
        ax.text(i, r["train_windows"] * 1.15, f"{r['train_windows']}", ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(Ls)
    ax.set_xlabel("窗口长度 token")
    ax.set_ylabel("窗口数（对数轴）")
    ax.set_ylim(30, 15000)
    ax.set_title("(d) 窗口数随长度下降（重叠窗口）")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig12_window_length.png")


# ----------------------------------------------------------------------------
# fig13: training curves
# ----------------------------------------------------------------------------
def fig13():
    runs = {
        "direct_rec": ROOT / "research/runs/long_rec_1024/history.json",
        "prog_rec": ROOT / "research/runs/long_prog_1024/history.json",
        "gen": ROOT / "research/runs/long_gen_1024/history.json",
    }
    hist = {k: load_json(p) for k, p in runs.items()}
    sel_prog = load_json(ROOT / "research/runs/long_prog_1024/selection_pitch.json")
    sel_gen = load_json(ROOT / "research/runs/long_gen_1024/selection_token.json")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    ax = axes[0]
    for name, label, col in [("direct_rec", "直接 1024 重建", "#A0AEC0"),
                             ("prog_rec", "渐进 512→1024 重建", C_BLUE),
                             ("gen", "1024 生成", C_RED)]:
        h = hist[name]
        ep = [r["epoch"] for r in h]
        ax.plot(ep, [r["train_loss"] for r in h], color=col, lw=1.2, label=f"{label} train")
        ax.plot(ep, [r["val_loss"] for r in h], color=col, lw=1.2, ls="--", label=f"{label} val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("损失（各 run 自身加权目标）")
    ax.set_title("(a) 训练 / 验证损失")
    ax.legend(frameon=False, fontsize=6.3, loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    h = hist["prog_rec"]
    ep = [r["epoch"] for r in h]
    for key, label, col, mk in [("val_pitch_low", "10% 遮盖", C_TEAL, "o"),
                            ("val_pitch_mid", "50% 遮盖", C_AMBER, "s"),
                            ("val_pitch_high", "90% 遮盖", C_RED, "^")]:
        ax.plot(ep, [r[key] for r in h], color=col, label=label)
    ax.plot(sel_prog["epoch"], sel_prog["pitch_low"], marker="*", color=C_TEAL, ms=10, zorder=5)
    ax.plot(sel_prog["epoch"], sel_prog["pitch_mid"], marker="*", color=C_AMBER, ms=10, zorder=5)
    ax.axvline(sel_prog["epoch"], color=C_GRAY, ls=":", lw=1.0)
    ax.text(sel_prog["epoch"] - 4, 1.12, f"选中 epoch {sel_prog['epoch']}", ha="right", fontsize=7.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("验证集音高交叉熵")
    ax.set_ylim(0.8, 2.55)
    ax.set_title("(b) 渐进重建：按验证音高 CE 选模")
    ax.legend(frameon=False, loc="center right")
    ax.grid(alpha=0.3)

    ax = axes[2]
    h = hist["gen"]
    ep = [r["epoch"] for r in h]
    for key, label, col, mk in [("val_low", "10% 遮盖 token CE", C_TEAL, "o"),
                            ("val_mid", "50% 遮盖 token CE", C_AMBER, "s")]:
        ax.plot(ep, [r[key] for r in h], color=col, label=label)
    ax.plot(sel_gen["epoch"], sel_gen["token_low"], marker="*", color=C_TEAL, ms=10, zorder=5)
    ax.plot(sel_gen["epoch"], sel_gen["token_mid"], marker="*", color=C_AMBER, ms=10, zorder=5)
    ax.axvline(sel_gen["epoch"], color=C_GRAY, ls=":", lw=1.0)
    ax.text(sel_gen["epoch"] - 6, 1.35, f"选中 epoch {sel_gen['epoch']}", ha="right", fontsize=7.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("验证集 token 交叉熵")
    ax.set_ylim(0.25, 2.45)
    ax.set_title("(c) 生成模型：按验证 token CE 选模")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.98))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig13_training_curves.png")


# ----------------------------------------------------------------------------
# fig14: scaling curves (digitized from server figure)
# ----------------------------------------------------------------------------
def fig14():
    d = load_json(ROOT / "docs/midterm_report/data/scaling_digitized.json")
    frac = d["data_fraction"]
    params = d["model_params_m"]
    labels = d["model_params_label"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4))
    ax = axes[0, 0]
    ax.plot(range(4), d["data_token_ce"], marker="o", color=C_BLUE)
    for i, v in enumerate(d["data_token_ce"]):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{f:g}%" for f in frac])
    ax.set_xlabel("训练数据比例（按整首歌抽取）")
    ax.set_ylabel("验证 token CE（10%/50% 平均）")
    ax.set_ylim(0.54, 0.83)
    ax.set_title("(a) 数据效率：验证 token CE")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(range(4), d["data_pitch"], marker="o", color=C_TEAL)
    for i, v in enumerate(d["data_pitch"]):
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{f:g}%" for f in frac])
    ax.set_xlabel("训练数据比例")
    ax.set_ylabel("验证 10% 音高准确率")
    ax.set_ylim(0.57, 0.76)
    ax.set_title("(b) 数据效率：验证 10% 音高准确率")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(range(4), d["width_token_ce"], marker="s", color=C_BLUE)
    for i, v in enumerate(d["width_token_ce"]):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_xlabel("模型参数量（宽度 96/128/192/256）")
    ax.set_ylabel("验证 token CE")
    ax.set_ylim(0.50, 0.90)
    ax.set_title("(c) 模型规模：验证 token CE")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(range(4), d["width_pitch"], marker="s", color=C_TEAL)
    for i, v in enumerate(d["width_pitch"]):
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_xlabel("模型参数量")
    ax.set_ylabel("验证 10% 音高准确率")
    ax.set_ylim(0.40, 0.81)
    ax.set_title("(d) 模型规模：验证 10% 音高准确率")
    ax.grid(alpha=0.3)
    fig.tight_layout()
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
