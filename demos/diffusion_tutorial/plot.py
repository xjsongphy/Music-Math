# -*- coding: utf-8 -*-
"""绘图：双月扩散示意（实验 1）和旋律钢琴卷帘（实验 2）。

图中的文字默认用中文；如果当前机器没有任何中文字体（比如精简的 Linux
服务器），会自动改用英文标签，避免 matplotlib 报“缺字形”警告或画出方块。
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

from config import (DEVICE, FIG_DIR, HOLD, MASK, PITCH_BASE, REST, SEED,
                    T_CONT)
from diffusion import abar_cont

# 按优先级尝试的中文字体名（Windows / macOS / 常见 Linux 发行版）
CJK_CANDIDATES = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB",
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC",
    "Noto Sans CJK KR", "Noto Sans SC", "Source Han Sans SC",
    "Source Han Sans CN", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
    "Droid Sans Fallback", "AR PL UMing CN", "STHeiti", "Heiti SC",
]


def _supports_chinese(path):
    """字体文件里能否找到“真实数据休止”这几个字的字形。"""
    try:
        from matplotlib.ft2font import FT2Font
        font = FT2Font(path)
        return all(font.get_char_index(ord(ch)) != 0 for ch in "真实数据休止")
    except Exception:
        return False


def _find_cjk_font():
    """返回一个能显示中文的字体名；找不到就返回 None（图里改用英文标签）。"""
    entries = font_manager.fontManager.ttflist
    by_name = {f.name for f in entries}
    for name in CJK_CANDIDATES:
        if name in by_name:
            return name
    # 候选名都没命中：检查已缓存字体的文件本身是否含中文字形
    seen = set()
    for f in entries:
        if f.fname in seen:
            continue
        seen.add(f.fname)
        if _supports_chinese(f.fname):
            return f.name
    # 最后扫描系统字体文件（例如 Linux 上的 Noto CJK / 文泉驿）
    for path in font_manager.findSystemFonts():
        if path in seen:
            continue
        seen.add(path)
        if _supports_chinese(path):
            try:
                font_manager.fontManager.addfont(path)
                return font_manager.FontProperties(fname=path).get_name()
            except Exception:
                continue
    return None


CJK_FONT = _find_cjk_font()
HAS_CJK = CJK_FONT is not None
if HAS_CJK:
    plt.rcParams["font.sans-serif"] = [CJK_FONT, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _text(zh, en):
    """有中文字体时用中文，否则用英文（英文分支只含 ASCII，DejaVu Sans 一定能画）。"""
    return zh if HAS_CJK else en


def make_cont_figure(data, generated, traj):
    """实验 1 的 2x3 图：真实数据、前向加噪、生成对比和反向轨迹。"""
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.ravel()

    def scatter(ax, pts, title, color="#1f77b4", alpha=0.4):
        ax.scatter(pts[:, 0], pts[:, 1], s=3, c=color, alpha=alpha, edgecolors="none")
        ax.set_title(title, fontsize=12)
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    scatter(axes[0], data, _text("① 真实数据 x0（标准化后的双月）",
                                 "1) Real data x0 (standardized two moons)"))
    for ax, frac in zip(axes[1:4], [0.25, 0.5, 0.8]):
        t = int(round(frac * T_CONT))
        a = abar_cont(t)
        noisy = math.sqrt(a) * data[:1500] + math.sqrt(1.0 - a) * torch.randn(
            1500, 2, device=DEVICE).cpu().numpy()
        scatter(ax, noisy, _text(f"② 前向加噪：t/T = {frac:.0%}（无需学习）",
                                 f"2) Forward noising: t/T = {frac:.0%} (no learning)"),
                color="#ff7f0e")

    scatter(axes[4], data[:1500], "", color="#1f77b4", alpha=0.3)
    scatter(axes[4], generated,
            _text(f"③ 真实（蓝）vs 反向采样生成（红），T={T_CONT}",
                  f"3) Real (blue) vs reverse-sampled (red), T={T_CONT}"),
            color="#d62728", alpha=0.35)

    ax = axes[5]
    for i in range(traj.shape[1]):
        ax.plot(traj[:, i, 0], traj[:, i, 1], color="#1f77b4", alpha=0.55, lw=1.2)
        ax.scatter(traj[0, i, 0], traj[0, i, 1], color="#333333", s=25, marker="x", zorder=3)
        ax.scatter(traj[-1, i, 0], traj[-1, i, 1], color="#d62728", s=28, zorder=3)
    ax.set_title(_text("④ 反向轨迹：× 纯噪声 → ● 最终采样",
                       "4) Reverse trajectories: x = pure noise, dot = final sample"),
                 fontsize=12)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    fig.suptitle(_text("实验 1：连续扩散 = 学一个“从噪声猜回干净数据”的小网络",
                       "Experiment 1: Continuous diffusion learns to denoise back to data"),
                 fontsize=14)
    fig.tight_layout()
    out = FIG_DIR / "continuous_2d.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def draw_melody(ax, tokens, title, pitch_tokens, show_ylabels=False):
    """把 32 格 token 画成钢琴卷帘：纵轴是相对最低音的半音数，最底行是休止。"""
    steps = len(tokens)
    top = pitch_tokens + 2
    ax.set_xlim(0, steps)
    ax.set_ylim(0, top)
    for j in range(0, steps + 1, 4):
        ax.axvline(j, color="#e3e3e3", lw=0.5, zorder=0)
    for p in range(top + 1):
        ax.axhline(p, color="#e3e3e3", lw=0.5, zorder=0)
    ax.axvline(steps // 2, color="#888888", lw=1.1, zorder=1)

    cmap = plt.get_cmap("viridis")
    active = None
    uncertain = False        # 起音被 MASK 后，后续 HOLD 的具体音高就未知了
    for j, tok in enumerate(tokens):
        tok = int(tok)
        if tok == MASK:
            uncertain = True
            ax.add_patch(plt.Rectangle((j, 0), 1, top, facecolor="#eeeeee",
                                       edgecolor="#999999", hatch="///", lw=0.6, zorder=2))
            ax.text(j + 0.5, top / 2, "?", ha="center", va="center",
                    color="#666666", fontsize=7, zorder=3)
        elif tok == REST:
            active, uncertain = None, False
            ax.add_patch(plt.Rectangle((j + 0.12, 0.15), 0.76, 0.7,
                                       facecolor="#b0b0b0", edgecolor="none", zorder=2))
        elif tok == HOLD:
            if active is not None:      # 用浅色方块表示音还在延续
                color = cmap(active / max(1, pitch_tokens - 1))
                if uncertain:
                    # 前面的起音被遮住了，延续的是哪个音无从得知：用虚线空框表示
                    ax.add_patch(plt.Rectangle((j + 0.12, active + 1.15), 0.76, 0.7,
                                               facecolor="none", edgecolor="#999999",
                                               ls=":", lw=0.7, zorder=2))
                else:
                    ax.add_patch(plt.Rectangle((j + 0.12, active + 1.15), 0.76, 0.7,
                                               facecolor=color, alpha=0.35,
                                               edgecolor="none", zorder=2))
        else:
            active, uncertain = tok - PITCH_BASE, False
            color = cmap(active / max(1, pitch_tokens - 1))
            ax.add_patch(plt.Rectangle((j + 0.1, active + 1.1), 0.8, 0.8,
                                       facecolor=color, edgecolor="none", zorder=2))

    ax.set_xticks([steps // 4, 3 * steps // 4])
    ax.set_xticklabels([_text("第 1 小节", "Bar 1"), _text("第 2 小节", "Bar 2")],
                       fontsize=7)
    ax.tick_params(axis="x", length=0, pad=2)
    if show_ylabels:
        offsets = list(range(4, pitch_tokens, 4))
        ticks = [0.5] + [k + 1.5 for k in offsets]
        labels = [_text("休止", "REST")] + [f"+{k}" for k in offsets]
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, fontsize=7)
    else:
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#bbbbbb")
    ax.set_title(title, fontsize=9, pad=4)


def make_discrete_figure(demo, snapshots, generated, pitch_tokens, steps):
    """实验 2 的 3x4 图：前向遮挡、反向采样快照、无条件生成。"""
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 4, hspace=0.4, wspace=0.1)

    mask_rng = np.random.default_rng(SEED + 7)
    u = mask_rng.random(steps)      # 同一组随机数做阈值，遮挡位置随比例嵌套递增
    for col, frac in enumerate([0.0, 0.25, 0.5, 0.75]):
        noisy = demo.copy()
        if frac > 0:
            noisy[u < frac] = MASK
        ax = fig.add_subplot(gs[0, col])
        draw_melody(ax, noisy, _text(f"真实窗口 · 前向加噪 {frac:.0%}",
                                     f"Real window - forward masking {frac:.0%}"),
                    pitch_tokens, show_ylabels=(col == 0))

    panels = [("start", _text("反向采样 · 起点（全 MASK）", "Reverse - start (all MASK)")),
              (20, _text("反向采样 · t=20", "Reverse - t=20")),
              (8, _text("反向采样 · t=8", "Reverse - t=8")),
              ("final", _text("反向采样 · 完成", "Reverse - done"))]
    for col, (key, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, col])
        draw_melody(ax, snapshots[key][0], title, pitch_tokens,
                    show_ylabels=(col == 0))

    for col in range(4):
        ax = fig.add_subplot(gs[2, col])
        draw_melody(ax, generated[col],
                    _text(f"生成旋律 #{col + 1}", f"Generated melody #{col + 1}"),
                    pitch_tokens, show_ylabels=(col == 0))

    fig.suptitle(_text(
        "实验 2：真实 BiMMuDa 旋律上的离散吸收态扩散（2 小节 = 32 个十六分格；"
        "浅色块 = HOLD 延续，纵轴 = 相对最低音的半音数）",
        "Experiment 2: Absorbing-state discrete diffusion on real BiMMuDa melodies "
        "(2 bars = 32 sixteenth steps; light = HOLD, y = semitones above lowest note)"),
        fontsize=13)
    out = FIG_DIR / "discrete_bimmuda.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
