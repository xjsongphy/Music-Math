# -*- coding: utf-8 -*-
"""《音乐与数学》选题 3「旋律的扰动与重建」报告配图生成脚本。

用法（在 Music-Math 仓库根目录运行，或任意位置用 --repo 指定仓库路径）：

    python plot_report_figures.py                  # 生成所有能生成的图
    python plot_report_figures.py --only fig03,fig04
    python plot_report_figures.py --list           # 查看图清单
    python plot_report_figures.py --runs long_prog_1024_full,long_rec_1024,long_gen_1024

输出默认写到 <repo>/archive/legacy_report_figures_out/。
只读仓库文件，不会修改它们。每张图独立 try/except：缺数据的图会打印原因并跳过。

只依赖 numpy + matplotlib（Pillow 随 matplotlib 自动安装），不依赖 torch / pandas / 仓库代码。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

# --------------------------------------------------------------------------- 常量

HOLD, REST, PAD, MASK = 0, 1, 2, 3
PITCH_MIN, PITCH_BASE = 24, 4
NOISE_LEVELS = [10, 25, 50, 75, 90]

C = {
    "blue": "#1f6feb", "red": "#d1495b", "green": "#2e7d32", "orange": "#e08a1e",
    "purple": "#7a5195", "gray": "#5f6368", "light": "#b0b0b0", "teal": "#0f8b8d",
    "navy": "#2f4b7c",
}

# --------------------------------------------------------------------------- 中文字体 / 标签


CJK_CANDIDATES = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB",
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC", "Noto Sans CJK KR",
    "Noto Sans SC", "Source Han Sans SC", "Source Han Sans CN",
    "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "Droid Sans Fallback",
    "AR PL UMing CN", "STHeiti", "Heiti SC",
]


def _supports_chinese(path):
    try:
        from matplotlib.ft2font import FT2Font
        font = FT2Font(path)
        return all(font.get_char_index(ord(ch)) != 0 for ch in "真实数据休止")
    except Exception:
        return False


def _find_cjk_font():
    entries = font_manager.fontManager.ttflist
    by_name = {f.name for f in entries}
    for name in CJK_CANDIDATES:
        if name in by_name:
            return name
    seen = set()
    for f in entries:
        if f.fname in seen:
            continue
        seen.add(f.fname)
        if _supports_chinese(f.fname):
            return f.name
    for path in font_manager.findSystemFonts():
        if path in seen:
            continue
        seen.add(path)
        if _supports_chinese(path):
            try:
                return font_manager.FontProperties(fname=path).get_name()
            except Exception:
                continue
    return None


_CJK = _find_cjk_font()
if _CJK:
    plt.rcParams["font.sans-serif"] = [_CJK, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def T(zh, en):
    """有中文字体时用中文，否则退回英文标签。"""
    return zh if _CJK else en


class Skip(Exception):
    """数据缺失等可预期原因，跳过该图。"""


# --------------------------------------------------------------------------- 通用工具


def _f(x):
    try:
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {p}")
    return p


def _find_repo(explicit):
    cands = []
    if explicit:
        cands.append(Path(explicit))
    env = os.environ.get("MUSIC_MATH_ROOT")
    if env:
        cands.append(Path(env))
    here = Path(__file__).resolve()
    for p in [Path.cwd(), *Path.cwd().parents, here.parent, *here.parents]:
        cands.append(p)
    seen = set()
    for c in cands:
        try:
            c = c.resolve()
        except Exception:
            continue
        if c in seen:
            continue
        seen.add(c)
        if (c / "demos" / "long_1024" / "metrics" / "summary.csv").is_file():
            return c
        if (c / "research" / "src" / "long_data.py").is_file():
            return c
    raise SystemExit(
        "找不到 Music-Math 仓库根目录：请在仓库根目录运行本脚本，或用 --repo 指定（例：--repo D:\\Music-Math）。"
    )


# --------------------------------------------------------------------------- 图 1：数据与编码示意


def _decode_notes(seq):
    """token 序列 -> [(start, length, pitch), ...]（与 research/src/representation.py 同约定）。"""
    notes, i, n = [], 0, len(seq)
    while i < n:
        t = int(seq[i])
        if t >= PITCH_BASE:
            p = t - PITCH_BASE + PITCH_MIN
            j = i + 1
            while j < n and int(seq[j]) == HOLD:
                j += 1
            notes.append((i, j - i, p))
            i = j
        else:
            i += 1
    return notes


def _find_encoding_data(repo):
    for rel in ["research/data/bimmuda_long_1024", "research/data/bimmuda_long_64",
                "research/data/bimmuda_4_4"]:
        d = repo / rel
        if (d / "windows.npz").is_file() and (d / "windows.jsonl").is_file():
            return d
    return None


def fig01(repo, out, **kw):
    d = _find_encoding_data(repo)
    if d is None:
        raise Skip("未找到 research/data/bimmuda_long_1024（或 bimmuda_4_4）的 windows.npz/jsonl；"
                   "这些数据只在学长机器上。请在仓库根目录（含 research/data）下重跑。")
    tokens = np.load(d / "windows.npz")["tokens"]
    meta = [json.loads(line) for line in open(d / "windows.jsonl", encoding="utf-8") if line.strip()]
    assert len(meta) == len(tokens), "windows.jsonl 与 windows.npz 行数不一致"

    # 优先 test 划分；找前 64 格内至少有 8 个起音、没有 PAD/MASK 的窗口
    order = [i for i, m in enumerate(meta) if m.get("split") == "test"] + \
            [i for i, m in enumerate(meta) if m.get("split") != "test"]
    pick = None
    for i in order:
        seq = tokens[i][:64]
        if (seq == PAD).any() or (seq == MASK).any():
            continue
        if int((seq >= PITCH_BASE).sum()) >= 8:
            pick = i
            break
    if pick is None:
        pick = order[0]
    full = tokens[pick]
    seq = full[:64]
    m = meta[pick]
    title = m.get("title") or m.get("song") or m.get("window_id") or "window"
    extra = " · ".join(str(s) for s in [m.get("artist"), m.get("year")] if s)
    notes = _decode_notes(seq)
    pitches = [p for _, _, p in notes] or [60]
    full_sec = len(full) / 8.0  # 120 BPM 下每秒 8 个十六分格

    fig = plt.figure(figsize=(14.5, 5.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 1.0], hspace=0.16)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=ax0)

    # 面板 A：由 token 解码出的钢琴卷帘
    pmin, pmax = min(pitches) - 2, max(pitches) + 2
    for b in range(0, 65, 16):
        ax0.axvline(b, color="#cfcfcf", lw=0.9, ls="--", zorder=0)
    for s, dur, p in notes:
        ax0.plot([s, s + dur], [p, p], lw=5, color=C["blue"], solid_capstyle="butt", alpha=0.9, zorder=2)
        ax0.scatter([s], [p], s=28, color=C["red"], zorder=3)
    ax0.set_xlim(0, 64)
    ax0.set_ylim(pmin, pmax)
    ax0.set_ylabel(T("MIDI 音高", "MIDI pitch"))
    ax0.grid(axis="y", alpha=0.25)
    ax0.set_title(T("① 由整数 token 解码回旋律：红点 = 音符起音，横线 = 延音（HOLD）",
                    "① Decoded melody: red dot = onset, bar = HOLD"), fontsize=11)
    for k in range(4):
        ax0.text(k * 16 + 8, pmin + 0.4, T(f"第 {k + 1} 小节", f"bar {k + 1}"), ha="center", va="bottom",
                 fontsize=8.5, color="#666")

    # 面板 B：token 序列（每格印出整数）
    cmap = plt.get_cmap("Blues")
    lo, hi = min(pitches), max(pitches)
    for i in range(64):
        t = int(seq[i])
        if t >= PITCH_BASE:
            frac = 0.45 + 0.5 * ((t - PITCH_BASE + PITCH_MIN) - lo) / max(1, hi - lo)
            color = cmap(frac)
            txt_color = "white"
        elif t == HOLD:
            color, txt_color = "#e6e6e6", "#666"
        elif t == REST:
            color, txt_color = "#ffffff", "#999"
        else:
            color, txt_color = "#f2c14e", "#333"
        ax1.add_patch(Rectangle((i, 0), 1, 1, facecolor=color, edgecolor="#c8c8c8", lw=0.6))
        ax1.text(i + 0.5, 0.5, str(t), ha="center", va="center", fontsize=5.8, color=txt_color)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([])
    ax1.set_xticks(range(0, 65, 8))
    ax1.set_xlabel(T("十六分音符网格（64 格 = 4 小节；每小节 16 格）", "16th-note grid (64 steps = 4 bars)"))
    for b in range(0, 65, 16):
        ax1.axvline(b, color="#888", lw=1.0, zorder=4)
    for sp in ax1.spines.values():
        sp.set_visible(False)

    legend_items = [
        Patch(facecolor=cmap(0.75), label=T("起音：token = 4 + 音高 − 24（如音高 62 → token 42）",
                                            "onset: token = 4 + pitch - 24")),
        Patch(facecolor="#e6e6e6", label=T("延音 HOLD = 0", "HOLD = 0")),
        Patch(facecolor="#ffffff", edgecolor="#c8c8c8", label=T("休止 REST = 1", "REST = 1")),
    ]
    ax1.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.42),
               ncol=3, frameon=False, fontsize=9)

    sub = f" —— {title}" + (f"（{extra}）" if extra else "")
    fig.suptitle(T(f"图1  旋律的整数编码（{m.get('split', '')} 窗口前 4 小节）", "Fig 1  Melody encoding") + sub,
                 fontsize=12.5, y=0.99)
    fig.text(0.5, -0.04,
             T(f"注：完整窗口为 {len(full)} 格（{len(full) // 16} 小节 ≈ {full_sec:.0f} 秒 @120 BPM），此处展示开头 64 格；"
               f"词表：0=HOLD，1=REST，2=PAD，3=MASK，4..88=起音音高 MIDI 24..108；数据源 {d.relative_to(repo)}。",
               f"Full window: {len(full)} steps; showing first 64."),
             ha="center", fontsize=8.5, color="#555")
    _save(fig, out, "fig01_data_encoding.png")


# --------------------------------------------------------------------------- 图 2：重建三联图（拼接仓库已有 PNG）


def _compose_recon_grid(repo, out, case, sample, title, filename, levels=(25, 50, 75, 90)):
    from PIL import Image

    base = repo / "demos" / "long_1024" / "reconstruction" / case
    cols = [
        ("reference", "reference.png", T("原旋律（reference）", "reference")),
        ("noisy", "noisy.png", T("加遮盖（扰动输入）", "noisy input")),
        ("prediction", "prediction.png", T("模型重建（prediction）", "prediction")),
    ]
    rows_ok = []
    for lv in levels:
        paths = [base / f"level{lv}" / sample / s / fn for s, fn, _ in cols]
        if all(p.is_file() for p in paths):
            rows_ok.append((lv, paths))
    if not rows_ok:
        return False
    n = len(rows_ok)
    rows_ims, aspect = [], None
    for lv, paths in rows_ok:
        ims = [Image.open(p).convert("RGB") for p in paths]
        rows_ims.append((lv, ims))
        if aspect is None:
            aspect = ims[0].size[1] / ims[0].size[0]
    fig_w = 16.5
    cell_w = fig_w / 3 * 0.945
    row_h = cell_w * aspect
    fig_h = n * row_h * 1.14 + 0.6
    fig, axes = plt.subplots(n, 3, figsize=(fig_w, fig_h), squeeze=False)
    for r, (lv, ims) in enumerate(rows_ims):
        for c, (im, (_, _, lab)) in enumerate(zip(ims, cols)):
            ax = axes[r][c]
            ax.imshow(im)
            ax.set_axis_off()
            if r == 0:
                ax.set_title(lab, fontsize=12.5, pad=4)
            if c == 0:
                ax.text(-0.012, 0.5, T(f"遮盖 {lv}%", f"{lv}% masked"), transform=ax.transAxes,
                        rotation=90, va="center", ha="right", fontsize=12, color=C["navy"])
    fig.suptitle(title, fontsize=13, y=0.998, va="top")
    fig.subplots_adjust(wspace=0.015, hspace=0.10, left=0.035, right=0.995,
                        top=1 - 0.42 / fig_h, bottom=0.005)
    _save(fig, out, filename)
    return True


def fig02(repo, out, **kw):
    if not (repo / "demos" / "long_1024" / "reconstruction").is_dir():
        raise Skip("未找到 demos/long_1024/reconstruction/")
    done = 0
    ok = _compose_recon_grid(
        repo, out, "test", "00",
        T("图2a  test 集未见长旋律的重建：同一段 2 分钟旋律在 25/50/75/90% 遮盖下的原曲、扰动输入与模型重建（样本 00，Vera Lynn《Auf Wiederseh'n Sweetheart》）",
          "Fig 2a  Long-melody reconstruction on test (sample 00)"),
        "fig02a_recon_grid_test.png")
    done += int(ok)
    ok = _compose_recon_grid(
        repo, out, "onerepublic", "00",
        T("图2b  留出艺人 OneRepublic 的长旋律重建（训练时完全未见过，样本 00；25/50/75/90% 遮盖）",
          "Fig 2b  OneRepublic held-out reconstruction (sample 00)"),
        "fig02b_recon_grid_onerepublic.png")
    done += int(ok)
    if done == 0:
        raise Skip("demos/long_1024/reconstruction/ 下没有成对的 reference/noisy/prediction PNG")


# --------------------------------------------------------------------------- 图 3：长序列重建主结果


def _load_summary_rows(path):
    rows = {}
    for r in _read_csv(path):
        sp = (r.get("split") or "").strip()
        lv = _f(r.get("level"))
        if not sp or lv is None:
            continue
        rows.setdefault(sp, {})[int(round(lv * 100))] = r
    return rows


SPLIT_LABEL = {"val": T("验证集 val", "val"), "test": "test", "onerepublic": "OneRepublic"}


def fig03(repo, out, **kw):
    prog = repo / "research" / "runs" / "long_prog_1024_full" / "summary.csv"
    direct = repo / "demos" / "long_1024" / "metrics" / "summary.csv"
    if prog.is_file():
        main_path, main_label = prog, T("渐进式 512→1024 最终主模型（research/runs/long_prog_1024_full/summary.csv）",
                                        "progressive 512->1024 final model")
    elif direct.is_file():
        main_path, main_label = direct, T("直接 1024 模型（仓库 demos/long_1024/metrics/summary.csv；渐进式最终版在学长机器的 research/runs/long_prog_1024_full/）",
                                          "direct 1024 model (repo summary.csv)")
    else:
        raise Skip("缺少 demos/long_1024/metrics/summary.csv（以及 research/runs/long_prog_1024_full/summary.csv）")
    rows = _load_summary_rows(main_path)
    direct_rows = _load_summary_rows(direct) if (main_path != direct and direct.is_file()) else None

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    ax = axes[0][0]
    series = [
        ("pitch_onset_acc", T("音高准确率", "pitch onset acc"), C["blue"], "o"),
        ("pitch_within2", T("音高 ±2 半音内", "pitch ±2 st"), C["teal"], "s"),
        ("pitch_pc_acc", T("音级（pitch class）准确率", "pitch-class acc"), C["purple"], "^"),
        ("token_acc", T("token 准确率", "token acc"), C["gray"], "D"),
        ("note_f1", T("note F1", "note F1"), C["red"], "v"),
    ]
    if "test" in rows:
        for col, lab, color, mk in series:
            lvs = sorted(rows["test"])
            ys = [_f(rows["test"][lv].get(col)) for lv in lvs]
            pts = [(x, y) for x, y in zip(lvs, ys) if y is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ms=5.5, lw=1.8,
                        color=color, label=lab)
        if direct_rows and "test" in direct_rows and main_path != direct:
            lvs = sorted(direct_rows["test"])
            ys = [_f(direct_rows["test"][lv].get("pitch_onset_acc")) for lv in lvs]
            pts = [(x, y) for x, y in zip(lvs, ys) if y is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="--", lw=1.3, color=C["light"],
                        marker="o", ms=4, label=T("直接 1024 对照：音高准确率", "direct 1024: pitch acc"))
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel(T("遮盖比例（%）", "masked fraction (%)"))
    ax.set_ylabel(T("准确率 / F1", "accuracy / F1"))
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(T("(a) test 集：遮盖比例 vs 重建指标", "(a) test: masked fraction vs metrics"))

    ax = axes[0][1]
    split_colors = {"val": C["light"], "test": C["blue"], "onerepublic": C["red"]}
    for sp in ["val", "test", "onerepublic"]:
        if sp not in rows:
            continue
        lvs = sorted(rows[sp])
        for col, mk, ls, tag in [("pitch_onset_acc", "o", "-", T("音高", "pitch")),
                                 ("note_f1", "s", "--", "note F1")]:
            ys = [_f(rows[sp][lv].get(col)) for lv in lvs]
            pts = [(x, y) for x, y in zip(lvs, ys) if y is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ms=4.5, lw=1.5,
                        ls=ls, color=split_colors[sp], label=f"{SPLIT_LABEL[sp]} · {tag}")
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel(T("遮盖比例（%）", "masked fraction (%)"))
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left", ncol=1)
    ax.set_title(T("(b) 三套划分：音高准确率（实线）与 note F1（虚线）", "(b) splits: pitch (solid) / F1 (dashed)"))

    ax = axes[1][0]
    for sp in ["val", "test", "onerepublic"]:
        if sp not in rows:
            continue
        lvs = sorted(rows[sp])
        for col, mk, ls, tag in [("struct_corr", "o", "-", T("结构相关", "structure corr")),
                                 ("key_match", "s", "--", T("调性匹配", "key match"))]:
            ys = [_f(rows[sp][lv].get(col)) for lv in lvs]
            pts = [(x, y) for x, y in zip(lvs, ys) if y is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ms=4.5, lw=1.5,
                        ls=ls, color=split_colors[sp], label=f"{SPLIT_LABEL[sp]} · {tag}")
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel(T("遮盖比例（%）", "masked fraction (%)"))
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title(T("(c) 长程结构：自相似矩阵相关（实线）与调性匹配率（虚线）",
                   "(c) structure corr (solid) / key match (dashed)"))

    ax = axes[1][1]
    for sp, colr in [("test", C["blue"]), ("onerepublic", C["red"])]:
        if sp not in rows:
            continue
        lvs = sorted(rows[sp])
        pred = [_f(rows[sp][lv].get("dup_pred")) for lv in lvs]
        tgt = [_f(rows[sp][lv].get("dup_target")) for lv in lvs]
        pts = [(x, y) for x, y in zip(lvs, pred) if y is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=5, lw=1.8, color=colr,
                    label=T(f"{SPLIT_LABEL[sp]} 预测", f"{sp} predicted"))
        tv = next((t for t in tgt if t is not None), None)
        if tv is not None:
            ax.axhline(tv, color=colr, ls=":", lw=1.6, alpha=0.85,
                       label=T(f"{SPLIT_LABEL[sp]} 真实目标 = {tv:.2f}", f"{sp} target = {tv:.2f}"))
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel(T("遮盖比例（%）", "masked fraction (%)"))
    ax.set_ylabel(T("精确重复小节的比例", "exact-duplicate bar ratio"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(T("(d) 结构指标：精确重复小节比例（预测 vs 真实目标）",
                   "(d) exact-duplicate bar ratio: predicted vs target"))

    fig.suptitle(T(f"图3  长序列（1024 格 ≈ 128 秒）重建主结果 —— {main_label}", "Fig 3  Long-sequence reconstruction"),
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out, "fig03_reconstruction_metrics.png")


# --------------------------------------------------------------------------- 图 4：生成 vs 真实（结构差距）


def _bar_pair(ax, labels, real_vals, gen_vals, real_name, gen_name, fmt="{:.3f}"):
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax.bar(x - w / 2, real_vals, w, color=C["gray"], label=real_name)
    b2 = ax.bar(x + w / 2, gen_vals, w, color=C["red"], label=gen_name)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)


def fig04(repo, out, **kw):
    p = repo / "demos" / "long_1024" / "metrics" / "compare.json"
    if not p.is_file():
        raise Skip("未找到 demos/long_1024/metrics/compare.json")
    d = _read_json(p)
    real = d.get("real", {}).get("1024")
    gen = d.get("generated", {}).get("1024")
    if not real or not gen:
        raise Skip("compare.json 缺少 real['1024'] 或 generated['1024'] 两项")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    real_name, gen_name = T("真实曲（test, 49 窗）", "real (test, 49 windows)"), T("模型生成（10 首）", "generated (10)")

    ax = axes[0]
    keys = [("density", T("音符密度", "density")), ("rest_fraction", T("休止占比", "rest fraction")),
            ("stepwise_ratio", T("级进比例", "stepwise ratio")), ("key_mode_share", T("调性稳定度", "key stability"))]
    _bar_pair(ax, [lbl for _, lbl in keys], [real.get(k, 0) or 0 for k, _ in keys],
              [gen.get(k, 0) or 0 for k, _ in keys], real_name, gen_name)
    ax.set_ylim(0, 1.32)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.95)
    ax.set_title(T("(a) 局部统计：生成与真实接近", "(a) local statistics"))

    ax = axes[1]
    keys = [("duplicate_ratio", T("精确重复\n小节比例", "dup bar ratio")),
            ("motif4_repetition", T("4 小节动机\n重复率", "4-bar motif rep")),
            ("high_sim_ratio", T("高相似小节对\n(≥0.90)", "high-sim pairs")),
            ("long_high_sim_ratio", T("远距高相似\n(间隔≥8小节)", "long high-sim"))]
    _bar_pair(ax, [lbl for _, lbl in keys], [real.get(k, 0) or 0 for k, _ in keys],
              [gen.get(k, 0) or 0 for k, _ in keys], real_name, gen_name)
    ax.set_ylim(0, max(0.55, max([real.get(k, 0) or 0 for k, _ in keys]) * 1.25))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(T("(b) 长程重复结构：真实曲明显更高", "(b) long-range repetition"))

    ax = axes[2]
    lags = [4, 8, 16, 32]
    rv = [real.get(f"lag{l}") for l in lags]
    gv = [gen.get(f"lag{l}") for l in lags]
    if any(v is not None for v in rv):
        ax.plot(lags, [v if v is not None else np.nan for v in rv], "-o", color=C["gray"], lw=2, ms=6,
                label=real_name)
    if any(v is not None for v in gv):
        ax.plot(lags, [v if v is not None else np.nan for v in gv], "-s", color=C["red"], lw=2, ms=6,
                label=gen_name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lags)
    ax.set_xticklabels([str(l) for l in lags])
    ax.minorticks_off()
    ax.set_xlabel(T("相隔小节数（lag）", "bar lag"))
    ax.set_ylabel(T("平均自相似度", "mean self-similarity"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(T("(c) 自相似度随小节间隔的变化", "(c) self-similarity vs lag"))

    fig.suptitle(T("图4  生成旋律 vs 真实旋律：局部统计接近，但长程重复（动机回归）明显缺失",
                   "Fig 4  Generated vs real: local stats close, long-range repetition missing"), fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, "fig04_structure_gap.png")


# --------------------------------------------------------------------------- 图 5：生成样本的局部统计分布


REAL_MEAN_INTERVAL_1024 = 2.22  # 来自 demos/long_1024/RESULTS.md 的 1024 真实参照（compare.json 未收录该字段）


def fig05(repo, out, **kw):
    ps_path = repo / "demos" / "long_1024" / "metrics" / "long_per_sample.json"
    if not ps_path.is_file():
        raise Skip("未找到 demos/long_1024/metrics/long_per_sample.json")
    ps = _read_json(ps_path)
    if not isinstance(ps, list) or not ps:
        raise Skip("long_per_sample.json 为空")
    cmp_path = repo / "demos" / "long_1024" / "metrics" / "compare.json"
    real = {}
    if cmp_path.is_file():
        real = _read_json(cmp_path).get("real", {}).get("1024", {}) or {}

    panels = [
        ("density", T("音符密度", "density"), _f(real.get("density"))),
        ("rest_fraction", T("休止占比", "rest fraction"), _f(real.get("rest_fraction"))),
        ("stepwise_ratio", T("级进比例（相邻音程≤2 半音）", "stepwise ratio"), _f(real.get("stepwise_ratio"))),
        ("mean_abs_interval", T("平均相邻音程（半音）", "mean |interval|"), REAL_MEAN_INTERVAL_1024),
        ("pitch_span", T("音域（半音）", "pitch span"), _f(real.get("pitch_span"))),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(16.5, 3.6))
    rng = np.random.default_rng(0)
    for ax, (key, lab, ref) in zip(axes, panels):
        ys = [_f(r.get(key)) for r in ps]
        ys = [v for v in ys if v is not None]
        if not ys:
            ax.set_axis_off()
            ax.set_title(f"{lab}\n{T('（无数据）', '(no data)')}", fontsize=9)
            continue
        xs = np.arange(len(ys)) + rng.uniform(-0.14, 0.14, len(ys))
        ax.scatter(xs, ys, s=30, color=C["blue"], alpha=0.85, zorder=3, label=T("10 首生成样本", "10 generated"))
        mean_v = float(np.mean(ys))
        ax.hlines(mean_v, -0.35, len(ys) - 0.65, color=C["blue"], lw=1.4, alpha=0.8)
        if ref is not None:
            ax.axhline(ref, color=C["orange"], ls="--", lw=1.8, label=T("真实参照", "real reference"))
            ax.set_title(f"{lab}\n" + T(f"真实 {ref:.2f} ｜ 生成均值 {mean_v:.2f}",
                                         f"real {ref:.2f} | gen mean {mean_v:.2f}"), fontsize=9.5)
        else:
            ax.set_title(f"{lab}\n" + T(f"生成均值 {mean_v:.2f}", f"gen mean {mean_v:.2f}"), fontsize=9.5)
        ax.set_xlim(-0.6, len(ys) - 0.4)
        ax.set_xticks([])
        ax.grid(axis="y", alpha=0.3)
        lo = min(min(ys), ref if ref is not None else min(ys))
        hi = max(max(ys), ref if ref is not None else max(ys))
        pad = max(0.15, 0.18 * (hi - lo if hi > lo else 1))
        ax.set_ylim(lo - pad, hi + pad)
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle(T("图5  1024 无条件生成（10 首 2 分钟样本）的局部统计：蓝点 = 单首样本，蓝横线 = 均值，橙虚线 = 真实曲参照",
                   "Fig 5  Generation statistics (10 samples)"), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, out, "fig05_generation_vs_real.png")


# --------------------------------------------------------------------------- 图 6：窗口长度对照


def _log_xticks(ax, xs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.minorticks_off()


def fig06(repo, out, **kw):
    p = repo / "demos" / "long_1024" / "metrics" / "window_length_compare.json"
    if not p.is_file():
        raise Skip("未找到 demos/long_1024/metrics/window_length_compare.json")
    rows = sorted(_read_json(p), key=lambda r: r["L"])
    if not rows:
        raise Skip("window_length_compare.json 为空")
    L = [r["L"] for r in rows]

    def col(key):
        return [_f(r.get(key)) for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4))
    ax = axes[0][0]
    for lev, mk, color in [("10", "o", C["green"]), ("50", "s", C["orange"]), ("90", "^", C["red"])]:
        ys = col(f"test_{lev}_pitch")
        if any(v is not None for v in ys):
            ax.plot(L, [v if v is not None else np.nan for v in ys], marker=mk, lw=1.8, ms=6, color=color,
                    label=T(f"{lev}% 遮盖", f"{lev}% masked"))
    _log_xticks(ax, L)
    ax.set_xlabel(T("窗口长度（token 数；1024 ≈ 128 秒）", "window length (tokens)"))
    ax.set_ylabel(T("test 音高准确率", "test pitch onset acc"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(T("(a) 重建：test 音高准确率随窗口长度上升", "(a) reconstruction pitch vs window length"))

    ax = axes[0][1]
    for key, mk, color, lab in [("test_10_token", "D", C["gray"], T("token 准确率", "token acc")),
                                ("test_10_f1", "s", C["blue"], T("note F1", "note F1")),
                                ("test_10_struct", "o", C["purple"], T("结构相关", "structure corr"))]:
        ys = col(key)
        if any(v is not None for v in ys):
            ax.plot(L, [v if v is not None else np.nan for v in ys], marker=mk, lw=1.8, ms=6, color=color,
                    label=lab)
    _log_xticks(ax, L)
    ax.set_xlabel(T("窗口长度（token 数）", "window length (tokens)"))
    ax.set_ylabel(T("test 指标（10% 遮盖）", "test score @10% mask"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(T("(b) 重建：10% 遮盖下的 token / note / 结构", "(b) reconstruction: token / F1 / structure"))

    ax = axes[1][0]
    g, rv = col("gen_rhythm"), col("real_rhythm")
    if any(v is not None for v in g):
        ax.plot(L, [v if v is not None else np.nan for v in g], "-o", color=C["red"], lw=1.8, ms=6,
                label=T("模型生成", "generated"))
    if any(v is not None for v in rv):
        ax.plot(L, [v if v is not None else np.nan for v in rv], "--s", color=C["gray"], lw=1.8, ms=6,
                label=T("真实曲", "real"))
    _log_xticks(ax, L)
    ax.set_xlabel(T("窗口长度（token 数）", "window length (tokens)"))
    ax.set_ylabel(T("4 小节节奏动机重复率", "rhythm motif repetition"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(T("(c) 生成：节奏动机重复率（生成 vs 真实）", "(c) generation: rhythmic motif repetition"))

    ax = axes[1][1]
    tw, vw = col("train_windows"), col("test_windows")
    if any(v is not None for v in tw):
        ax.plot(L, [v if v is not None else np.nan for v in tw], "-o", color=C["navy"], lw=1.8, ms=6,
                label=T("训练窗口数", "train windows"))
    if any(v is not None for v in vw):
        ax.plot(L, [v if v is not None else np.nan for v in vw], "--s", color=C["light"], lw=1.6, ms=5,
                label=T("测试窗口数", "test windows"))
    ax.set_yscale("log")
    _log_xticks(ax, L)
    for x, v in zip(L, tw):
        if v is not None:
            ax.annotate(f"{int(v)}", (x, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xlabel(T("窗口长度（token 数）", "window length (tokens)"))
    ax.set_ylabel(T("窗口数（对数轴）", "windows (log)"))
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title(T("(d) 注意：窗口变长时训练窗口数同时从 8271 降到 484", "(d) train windows shrink with length"))

    fig.suptitle(T("图6  窗口长度对照（64→1024 token）：重建与生成随上下文变长而改善——但训练窗口数/曝光量同时在变，属“窗口长度研究”，不是干净的 scaling law",
                   "Fig 6  Window-length comparison"), fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out, "fig06_window_length.png")


# --------------------------------------------------------------------------- 图 7：训练 / 选模曲线（需要 research/runs）


def _history_xy(hist, key):
    xs, ys = [], []
    for r in hist:
        v = r.get(key)
        if v is None:
            continue
        xs.append(r.get("epoch"))
        ys.append(v)
    return xs, ys


def _read_selection(run_dir, fname):
    p = Path(run_dir) / fname
    if p.is_file():
        try:
            return _read_json(p)
        except Exception:
            return None
    return None


def fig07(repo, out, runs=None, **kw):
    runs_root = repo / "research" / "runs"
    if not runs_root.is_dir():
        raise Skip("未找到 research/runs/（训练日志 history.json 只保存在学长机器上，克隆仓库里没有）。"
                   "把本脚本放到带 research/runs 的仓库根目录再跑。")
    hist = {}
    for d in sorted(runs_root.iterdir()):
        h = d / "history.json"
        if h.is_file():
            try:
                obj = _read_json(h)
                if isinstance(obj, list) and obj:
                    hist[d.name] = obj
            except Exception:
                pass
    if not hist:
        raise Skip("research/runs/*/history.json 均不可读或为空")

    if runs:
        listed = [n.strip() for n in runs if n.strip() in hist]
        if not listed:
            raise Skip(f"--runs 指定的 run 都不存在；可用的 history.json: {', '.join(sorted(hist))}")
        gen_name = next((n for n in listed if "gen" in n), None)
        rec_names = [n for n in listed if n != gen_name]
        if not rec_names:
            rec_names, gen_name = [gen_name], None
    else:
        order = ["long_prog_1024_full", "long_prog_1024", "long_rec_1024"]
        rec_names = [n for n in order if n in hist][:2]
        if not rec_names:
            cands = [n for n in hist if "1024" in n and "gen" not in n]
            if not cands:
                raise Skip("没找到名字含 1024 的训练 run；可用的 history.json: "
                           f"{', '.join(sorted(hist))}。可用 --runs 手动指定。")
            cands.sort(key=lambda n: -len(hist[n]))
            rec_names = cands[:1]
        gen_name = "long_gen_1024" if ("long_gen_1024" in hist and "long_gen_1024" not in rec_names) else None

    primary = rec_names[0]
    ncols = 3 if gen_name else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.6 * ncols, 4.4))
    if ncols == 1:
        axes = [axes]

    ax = axes[0]
    run_colors = [C["blue"], C["gray"], C["purple"]]
    for i, name in enumerate(rec_names):
        colr = run_colors[i % len(run_colors)]
        xs, ys = _history_xy(hist[name], "train_loss")
        if xs:
            ax.plot(xs, ys, color=colr, lw=1.6, label=f"{name} · train")
        xs, ys = _history_xy(hist[name], "val_loss")
        if xs:
            ax.plot(xs, ys, color=colr, lw=1.6, ls="--", label=f"{name} · val")
    ax.set_xlabel("epoch")
    ax.set_ylabel(T("加权 CE（仅同一 run 内可比）", "weighted CE"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title(T("(a) 训练 / 验证损失", "(a) train / val loss"))

    noise_specs = [("val_pitch_low", T("10% 遮盖", "10% mask"), C["green"]),
                   ("val_pitch_mid", T("50% 遮盖", "50% mask"), C["orange"]),
                   ("val_pitch_high", T("90% 遮盖", "90% mask"), C["red"])]

    def _noise_panel(ax, name, sel_file, title):
        h = hist[name]
        for key, lab, colr in noise_specs:
            xs, ys = _history_xy(h, key)
            if xs:
                ax.plot(xs, ys, color=colr, lw=1.6, label=lab)
        sel = _read_selection(runs_root / name, sel_file)
        if sel and sel.get("epoch") is not None:
            ax.axvline(sel["epoch"], color="#999999", lw=0.9, ls=":")
            for skey, colr in [("pitch_low", C["green"]), ("pitch_mid", C["orange"]),
                               ("pitch_high", C["red"])]:
                v = _f(sel.get(skey))
                if v is not None:
                    ax.scatter([sel["epoch"]], [v], marker="*", s=190, color=colr, edgecolor="black",
                               linewidth=0.6, zorder=5)
            ylo, yhi = ax.get_ylim()
            ax.annotate(T(f"选模 epoch {sel['epoch']}", f"selected ep {sel['epoch']}"),
                        xy=(sel["epoch"], yhi), xytext=(4, -12), textcoords="offset points",
                        fontsize=8, color="#444")
        ax.set_xlabel("epoch")
        ax.set_ylabel(T("验证集音高 CE（越低越好）", "val pitch CE"))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title(title, fontsize=10.5)

    _noise_panel(axes[1], primary, "selection_pitch.json",
                 T(f"(b) {primary}：按噪声的验证音高 CE（★ = 选模点）",
                   f"(b) {primary}: val pitch CE by noise"))
    if gen_name:
        _noise_panel(axes[2], gen_name, "selection_token.json",
                     T(f"(c) {gen_name}：验证音高 CE（★ = 选模点）",
                       f"(c) {gen_name}: val pitch CE"))
    fig.suptitle(T("图7  长序列模型的训练 / 选模曲线（数据源：research/runs/*/history.json 与 selection_*.json）",
                   "Fig 7  Training curves"), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, "fig07_training_curves.png")


# --------------------------------------------------------------------------- 图 8：scaling law（模板见 templates/）


def _rows_clean(path):
    if not Path(path).is_file():
        return []
    return [r for r in _read_csv(path) if any((v or "").strip() for v in r.values())]


def _fmt_x(v, xcol):
    if xcol == "n_params":
        if v >= 1e6:
            return f"{v / 1e6:.2f}M"
        if v >= 1e3:
            return f"{v / 1e3:.0f}k"
    return f"{v:g}"


def fig08(repo, out, scaling_dir=None, **kw):
    sdir = Path(scaling_dir) if scaling_dir else (repo / "research" / "scaling")
    de = _rows_clean(sdir / "data_efficiency.csv")
    mw = _rows_clean(sdir / "model_width.csv")
    if not de and not mw:
        raise Skip(f"未找到已填好的 {sdir}/data_efficiency.csv 或 model_width.csv。"
                   "scaling 实验尚未产出时忽略本图；跑完后按 templates/ 里的表头填数据（放到 research/scaling/）再重跑。")

    tables = []
    if de:
        tables.append(("data_efficiency", de, "data_fraction", T("训练数据比例（%）", "data fraction (%)")))
    if mw:
        tables.append(("model_width", mw, "n_params", T("模型参数量", "model params")))

    metrics = [("val_token_ce", T("验证 token CE", "val token CE"), "ce"),
               ("val_pitch_10", T("验证 10% 遮盖音高准确率", "val pitch@10%"), "acc")]
    fig, axes = plt.subplots(len(tables), 2, figsize=(11.5, 4.1 * len(tables)), squeeze=False)
    for i, (name, rows, xcol, xlabel) in enumerate(tables):
        for j, (mcol, mlab, kind) in enumerate(metrics):
            ax = axes[i][j]
            pts = []
            for r in rows:
                xv, yv = _f(r.get(xcol)), _f(r.get(mcol))
                if xv is not None and yv is not None:
                    if xcol == "data_fraction" and xv <= 1.0:
                        xv *= 100.0
                    pts.append((xv, yv))
            if not pts:
                ax.set_axis_off()
                ax.set_title(T(f"{name}：缺少列 {mcol}", f"{name}: missing {mcol}"), fontsize=9)
                continue
            pts.sort()
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(xs, ys, "-o", lw=1.8, ms=6, color=C["blue"])
            for xv, yv in pts:
                ax.annotate(_fmt_x(xv, xcol), (xv, yv), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=7.5, color="#555")
            if len(set(xs)) >= 2 and min(xs) > 0 and max(xs) / min(xs) >= 2:
                ax.set_xscale("log")
                ax.set_xticks(xs)
                ax.set_xticklabels([_fmt_x(v, xcol) for v in xs])
                ax.minorticks_off()
                ax.set_xlim(min(xs) / 1.4, max(xs) * 1.4)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(mlab)
            ax.grid(alpha=0.3)
            ax.set_title(f"{name} · {mlab}", fontsize=10.5)
    fig.suptitle(T("图8  scaling law：数据效率 / 模型规模 曲线（口径与样本量以实际实验为准，勿外推）",
                   "Fig 8  scaling curves"), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, out, "fig08_scaling.png")


# 图 9：scaling 训练曲线簇（每条线 = 一次完整训练，簇内只差一个规模变量）


def _curve_scale_label(cluster, r):
    """Legend label for one curve from the first CSV row of that run."""
    if cluster == "width":
        w = _f(r.get("width"))
        np_ = _f(r.get("n_params"))
        lab = T(f"width {int(w)}", f"width {int(w)}") if w is not None else (r.get("run") or "?")
        if np_:
            lab += f" ({np_ / 1e6:.2f}M)"
        return lab
    fr = _f(r.get("data_fraction"))
    if fr is not None:
        return T(f"数据 {fr * 100:g}%", f"D = {fr * 100:g}%")
    return r.get("run") or "?"


# 算力横轴（x = 估算训练 FLOPs = 6 × N × tokens_seen，单位 PFLOPs = 10^15 FLOPs）
CURVE_FLOPS = {
    "label": T("估算训练算力 6ND（PFLOPs = 10^15 FLOPs；对数轴）",
               "estimated training FLOPs 6ND (PFLOPs, log)"),
    "fmt": lambda v: f"{v:g}P",
}


def _curve_flops_at(meta, tokens_seen):
    """某一 epoch 的估算训练算力（PFLOPs）：优先 6*N*tokens_seen；缺 n_params 时按
    flops_est / tokens_seen 的比例从该 run 首行外推。"""
    if tokens_seen is None:
        return None
    n_par = _f(meta.get("n_params"))
    if n_par is not None:
        return 6.0 * n_par * tokens_seen / 1e15
    f1, t1 = _f(meta.get("flops_est")), _f(meta.get("tokens_seen"))
    if f1 is not None and t1:
        return f1 / t1 * tokens_seen / 1e15
    return None


def _load_train_curves(sdir):
    """读 train_curves.csv -> (rows, curves)；curves[cluster][run] = {meta, pts}。"""
    rows = _rows_clean(sdir / "train_curves.csv")
    if not rows:
        raise Skip(f"未找到 {sdir}/train_curves.csv（由 research/src/scaling_curves.py 从 "
                   "runs/scale_*/history.json 生成；训练完成后重跑 scaling 流程即可）")
    need = ["cluster", "run", "epoch", "tokens_seen", "val_pitch_ce_mean", "val_token_ce_mean"]
    missing = [k for k in need if k not in rows[0]]
    if missing:
        raise Skip(f"train_curves.csv 缺少列 {missing}")

    # 按簇拼接每条曲线的逐 epoch 点
    curves = {"width": {}, "data": {}}
    for r in rows:
        cl = (r.get("cluster") or "").strip()
        if cl not in curves:
            continue
        name = r.get("run")
        c = curves[cl].setdefault(name, {"meta": r, "pts": []})
        ep, tok = _f(r.get("epoch")), _f(r.get("tokens_seen"))
        if ep is None or tok is None:
            continue
        c["pts"].append((ep, tok, _f(r.get("val_pitch_ce_mean")),
                         _f(r.get("val_token_ce_mean")), _f(r.get("selected"))))
    for cl in curves:
        for c in curves[cl].values():
            c["pts"].sort(key=lambda p: p[0])
        curves[cl] = {k: v for k, v in curves[cl].items() if v["pts"]}
    if not curves["width"] and not curves["data"]:
        raise Skip("train_curves.csv 里没有有效曲线")
    return rows, curves


def fig09(repo, out, scaling_dir=None, **kw):
    sdir = Path(scaling_dir) if scaling_dir else (repo / "research" / "scaling")
    _, curves = _load_train_curves(sdir)

    cluster_specs = [
        ("width", T("模型规模簇（数据 100%，仅 width 变化）", "model-size cluster (width)")),
        ("data", T("数据规模簇（width 192，仅训练数据量变化）", "data-size cluster (fraction)")),
    ]
    metric_specs = [
        ("pitch", T("val pitch CE", "val pitch CE"),
         T("val pitch CE（固定 mask 10%/50% 均值）", "val pitch CE (fixed mask)"), 2),
        ("token", T("val token CE", "val token CE"),
         T("val token CE（固定 mask 10%/50% 均值）", "val token CE (fixed mask)"), 3),
    ]
    palette = [C["blue"], C["teal"], C["orange"], C["red"], C["purple"], C["navy"]]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]
    pi = 0
    for ci, (cl, cl_title) in enumerate(cluster_specs):
        cl_curves = curves[cl]
        # 按规模值排序：width -> width；data -> fraction
        ordered = sorted(cl_curves.values(),
                         key=lambda c: (_f(c["meta"].get("width")) if cl == "width"
                                        else _f(c["meta"].get("data_fraction"))) or 0)
        for mi, (mkey, mshort, mlabel, yidx) in enumerate(metric_specs):
            ax = axes[ci][mi]
            drawn = 0
            all_x = []
            for k, c in enumerate(ordered):
                colr = palette[k % len(palette)]
                xs = [p[1] / 1e6 for p in c["pts"] if p[yidx] is not None]
                ys = [p[yidx] for p in c["pts"] if p[yidx] is not None]
                if not xs:
                    continue
                all_x.extend(xs)
                ax.plot(xs, ys, "-", lw=1.5, color=colr, alpha=0.9,
                        label=_curve_scale_label(cl, c["meta"]))
                drawn += 1
                if mkey == "pitch":  # ★ = selection_pitch.json 选中的 epoch
                    sel = [p for p in c["pts"] if p[4] == 1 and p[yidx] is not None]
                    if sel:
                        ax.scatter([sel[0][1] / 1e6], [sel[0][yidx]], marker="*", s=140,
                                   color=colr, edgecolor="black", linewidth=0.5, zorder=5)
            if drawn == 0:
                ax.set_axis_off()
                ax.set_title(f"{panel_tags[pi]} {cl_title} · {mshort}\n{T('（无数据）', '(no data)')}",
                             fontsize=9.5)
                pi += 1
                continue
            xmin, xmax = min(all_x), max(all_x)
            if xmax > 0 and xmin > 0 and xmax / xmin >= 2:
                ax.set_xscale("log")
                ax.set_xlim(xmin / 1.35, xmax * 1.35)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}M"))
                ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(T("累计训练 token 数（百万；对数轴）", "training tokens seen (millions, log)"))
            ax.set_ylabel(mlabel)
            ax.grid(alpha=0.3, which="major")
            ax.legend(fontsize=8, loc="best", framealpha=0.9)
            ax.set_title(f"{panel_tags[pi]} {cl_title} · {mshort}", fontsize=10)
            pi += 1

    # 数据簇终点累计 token 的接近程度（等 token 预算时 epochs 按 1/比例 放大；
    # 整首歌抽样使各子集窗口数的比例略有取整差异）
    end_note = ""
    if curves["data"]:
        ends = [max(p[1] for p in c["pts"]) for c in curves["data"].values()]
        if len(ends) >= 2 and min(ends) > 0:
            ratio = max(ends) / min(ends)
            if ratio < 1.02:
                end_note = T("数据簇各 curve 终点累计 token 相同（等 token 预算）。",
                             "Data-cluster curves end at the same token budget.")
            elif ratio < 1.15:
                end_note = T(f"数据簇各 curve 终点累计 token 接近（最大/最小 = {ratio:.2f}；"
                             "等 token 预算，整首歌子集窗口数取整带来的小差异）。",
                             f"Data-cluster curves end at nearly the same token budget (max/min = {ratio:.2f}).")
            else:
                end_note = T(f"数据簇各 curve 终点累计 token 不同（最大/最小 = {ratio:.2f}）。",
                             f"Data-cluster curves end at different token counts (max/min = {ratio:.2f}).")
    fig.suptitle(T("图9  scaling 训练曲线簇：固定 mask 验证 loss 随累计训练 token 数"
                   "（每条线 = 一次完整训练；簇内曲线只差一个规模变量 N 或 D）",
                   "Fig 9  Scaling training-curve clusters"), fontsize=12.5)
    fig.text(0.5, 0.008,
             T("注：固定验证口径 = 前 128 个 val 窗口、固定 mask（seed 4242+t），与训练日志 _fixed_losses 同口径；"
               "pitch CE 只统计被遮盖的起音位，token CE 统计所有被遮盖位，均取 10%/50% 遮掩盖的均值；"
               "★ = selection_pitch 选中的 epoch。" + end_note,
               "Note: fixed val windows and fixed masks (seed 4242+t); pitch CE on masked onsets, "
               "token CE on all masked sites; 10%/50% averaged. Star = selected epoch." + end_note),
             ha="center", va="bottom", fontsize=8, color="#555", wrap=True)
    fig.tight_layout(rect=(0, 0.035, 1, 0.955))
    _save(fig, out, "fig09_scaling_training_curves.png")


def fig09b(repo, out, scaling_dir=None, **kw):
    """宽度簇的算力视角（x = 估算训练算力 6ND）：1×2，val pitch CE / val token CE。"""
    sdir = Path(scaling_dir) if scaling_dir else (repo / "research" / "scaling")
    _, curves = _load_train_curves(sdir)
    if not curves["width"]:
        raise Skip("train_curves.csv 里没有 width 簇曲线（需 runs/scale_width_* 已完成训练）")
    xspec = CURVE_FLOPS
    ordered = sorted(curves["width"].values(),
                     key=lambda c: _f(c["meta"].get("width")) or 0)
    metric_specs = [
        ("pitch", T("val pitch CE", "val pitch CE"),
         T("val pitch CE（固定 mask 10%/50% 均值）", "val pitch CE (fixed mask)"), 2),
        ("token", T("val token CE", "val token CE"),
         T("val token CE（固定 mask 10%/50% 均值）", "val token CE (fixed mask)"), 3),
    ]
    palette = [C["blue"], C["teal"], C["orange"], C["red"], C["purple"], C["navy"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    drawn_any = False
    for mi, (mkey, mshort, mlabel, yidx) in enumerate(metric_specs):
        ax = axes[mi]
        drawn = 0
        all_x = []
        for k, c in enumerate(ordered):
            colr = palette[k % len(palette)]
            xs, ys = [], []
            for p in c["pts"]:
                x = _curve_flops_at(c["meta"], p[1])
                if x is None or p[yidx] is None:
                    continue
                xs.append(x)
                ys.append(p[yidx])
            if not xs:
                continue
            all_x.extend(xs)
            lab = _curve_scale_label("width", c["meta"]) + f" · {xs[-1]:.2f} PFLOPs"
            ax.plot(xs, ys, "-", lw=1.6, color=colr, alpha=0.9, label=lab)
            ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", ha="left",
                        fontsize=8, color=colr)
            drawn += 1
            if mkey == "pitch":  # ★ = selection_pitch.json 选中的 epoch
                for p in c["pts"]:
                    x = _curve_flops_at(c["meta"], p[1])
                    if p[4] == 1 and p[yidx] is not None and x is not None:
                        ax.scatter([x], [p[yidx]], marker="*", s=140, color=colr,
                                   edgecolor="black", linewidth=0.5, zorder=5)
                        break
        if drawn == 0:
            ax.set_axis_off()
            ax.set_title(f"({'ab'[mi]}) {mshort}\n{T('（缺少 flops_est / n_params，无法计算 6ND 算力）', '(no FLOPs data)')}",
                         fontsize=9.5)
            continue
        drawn_any = True
        xmin, xmax = min(all_x), max(all_x)
        if xmax > 0 and xmin > 0 and xmax / xmin >= 2:
            ax.set_xscale("log")
            ax.set_xlim(xmin / 1.35, xmax * 1.35)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: xspec["fmt"](v)))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_xlim(xmin * 0.85, xmax * 1.15)
        ax.set_xlabel(xspec["label"])
        ax.set_ylabel(mlabel)
        ax.grid(alpha=0.3, which="major")
        ax.legend(fontsize=8, loc="best", framealpha=0.9)
        ax.set_title(f"({'ab'[mi]}) {T('宽度簇（数据 100%，仅 width 变化）', 'width cluster')} · {mshort}",
                     fontsize=10)
    if not drawn_any:
        plt.close(fig)
        raise Skip("width 簇缺少 flops_est / n_params（或 n_params 与 tokens_seen），无法计算 6ND 算力")

    fig.suptitle(T("图9b  宽度簇算力视角：固定 mask 验证 loss 随估算训练算力 6ND"
                   "（四个模型数据与 token 预算相同，仅 width 不同）",
                   "Fig 9b  Width cluster vs estimated training FLOPs (6ND)"), fontsize=12.5)
    fig.text(0.5, 0.008,
             T("注：FLOPs ≈ 6 × 参数量 N × 累计 token 数（前向+反向的常用 6ND 估算，未计注意力项）；"
               "四个宽度 run 同为全量 484 窗 × 1024 格 × 400 epoch = 198.2M tokens，"
               "故终点算力之比 = 参数量之比 0.72M : 1.21M : 2.59M : 4.49M ≈ 1 : 1.7 : 3.6 : 6.3；"
               "纵轴口径同图9（固定 mask 10%/50% 均值），★ = selection_pitch 选中 epoch，末端数字 = 最终 loss。",
               "Note: FLOPs ≈ 6 * N * tokens seen; same data/token budget across widths, so final FLOPs "
               "scale with N (0.72M : 1.21M : 2.59M : 4.49M). Fixed-mask val CE, 10%/50% averaged; "
               "star = selected epoch."),
             ha="center", va="bottom", fontsize=8, color="#555", wrap=True)
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    _save(fig, out, "fig09b_scaling_width_flops.png")


# --------------------------------------------------------------------------- 入口


FIGURES = [
    ("fig01", "数据与编码示意：旋律 <-> 整数 token（需 research/data）", fig01),
    ("fig02", "重建示例总览：test 与 OneRepublic 三联图（拼接仓库 PNG）", fig02),
    ("fig03", "长序列重建主结果：遮盖比例 vs 各指标（summary.csv）", fig03),
    ("fig04", "生成 vs 真实：局部统计、长程重复、自相似随 lag（compare.json）", fig04),
    ("fig05", "10 首生成样本的局部统计分布 + 真实参照（long_per_sample.json）", fig05),
    ("fig06", "窗口长度对照 64 -> 1024（window_length_compare.json）", fig06),
    ("fig07", "训练 / 选模曲线（需 research/runs/*/history.json）", fig07),
    ("fig08", "scaling law 曲线（需按 templates/ 填 research/scaling/*.csv）", fig08),
    ("fig09", "scaling 训练曲线簇：val pitch/token CE 随累计 token（需 research/scaling/train_curves.csv）", fig09),
    ("fig09b", "宽度簇 x=估算算力 6ND（FLOPs）对比：固定 mask val pitch/token CE（需 train_curves.csv）", fig09b),
]


def main(argv=None):
    try:  # Windows 控制台常是 GBK，避免个别符号触发 UnicodeEncodeError
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="《音乐与数学》选题3 报告配图生成")
    ap.add_argument("--repo", type=Path, default=None,
                    help="Music-Math 仓库根目录（默认自动向上查找；或设环境变量 MUSIC_MATH_ROOT）")
    ap.add_argument("--out", type=Path, default=None,
                    help="输出目录（默认 <repo>/archive/legacy_report_figures_out/）")
    ap.add_argument("--only", type=str, default=None,
                    help="只画指定图，逗号分隔，如 fig03,fig04（默认全部）")
    ap.add_argument("--runs", type=str, default=None,
                    help="fig07 手动指定 run 目录名（逗号分隔，名字含 gen 的当生成模型），"
                         "如 long_prog_1024_full,long_rec_1024,long_gen_1024")
    ap.add_argument("--scaling-dir", type=Path, default=None,
                    help="fig08 / fig09 的 CSV 目录（默认 <repo>/research/scaling）")
    ap.add_argument("--list", action="store_true", help="列出图清单后退出")
    a = ap.parse_args(argv)

    if a.list:
        print("图清单：")
        for fid, desc, _ in FIGURES:
            print(f"  {fid}  {desc}")
        return 0

    repo = _find_repo(a.repo)
    out = a.out if a.out else repo / "archive" / "legacy_report_figures_out"
    wanted = None
    if a.only:
        wanted = {s.strip().lower() for s in a.only.split(",") if s.strip()}
    runs = [s.strip() for s in a.runs.split(",") if s.strip()] if a.runs else None

    print(f"仓库: {repo}")
    print(f"输出: {out}")
    print(f"中文字体: {_CJK or '未找到（图中改用英文标签）'}")
    done, skipped, failed = [], [], []
    for fid, desc, fn in FIGURES:
        if wanted is not None and fid not in wanted:
            continue
        print(f"[{fid}] {desc}")
        try:
            kw = {}
            if fid == "fig07":
                kw["runs"] = runs
            if fid in ("fig08", "fig09", "fig09b"):
                kw["scaling_dir"] = a.scaling_dir
            fn(repo, out, **kw)
            done.append(fid)
        except Skip as e:
            print(f"  [跳过] {e}")
            skipped.append((fid, str(e)))
        except Exception as e:  # noqa: BLE001
            print(f"  [失败] {type(e).__name__}: {e}")
            traceback.print_exc()
            failed.append((fid, f"{type(e).__name__}: {e}"))

    print("\n==== 汇总 ====")
    print("完成:", ", ".join(done) if done else "无")
    for fid, msg in skipped:
        print(f"跳过 {fid}: {msg}")
    for fid, msg in failed:
        print(f"失败 {fid}: {msg}")
    print(f"输出目录: {out}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
