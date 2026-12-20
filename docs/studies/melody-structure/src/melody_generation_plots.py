"""Figures for the cross-sectional comparison and the generator fit."""
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from melody_figures import Output, frame, style, INK, GREY, BLUE, GREEN, GOLD


ORDER = ("real", "rec10", "rec25", "rec50", "rec75", "rec90", "gen")
LABELS = ("原曲", "重建 10%", "重建 25%", "重建 50%", "重建 75%", "重建 90%", "纯生成")
COLORS = (GREEN, BLUE, BLUE, BLUE, BLUE, BLUE, GOLD)
SYMBOLS = ("D", "o", "o", "o", "o", "o", "s")
GRID = "#dce6ec"
NOTE = "点为均值，横线为 95% 区间，括号内为有效曲数。重建组标注遮盖率。纯生成单独统计。"


def _intervals(ax, rows, metric, label, pct=True, first=False):
    """Fixed annotation column keeps values clear of the confidence intervals."""
    y = np.array([0, 1.3, 2.3, 3.3, 4.3, 5.3, 6.6])
    vals = [rows.get((g, metric), {}) for g in ORDER]
    means, lows, highs = (np.array([v.get(key) for v in vals], dtype=float)
                          for key in ("mean", "lo", "hi"))
    largest = np.nanmax(np.r_[0, highs, means])
    upper = min(1, max(.05, 1.1*largest)) if pct else max(.1, 1.1*largest)
    ax.set_xlim(-.035*upper, 1.025*upper)
    ax.set_ylim(y[-1]+.57, -.57)
    ax.set_yticks(y, labels=LABELS if first else [""]*len(y))
    for tick, color in zip(ax.get_yticklabels(), COLORS):
        tick.set_color(color)
        tick.set_fontweight("bold")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    if pct:
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0 if upper >= .1 else 1))
    ax.tick_params(axis="x", labelsize=9, colors=GREY, pad=6)
    ax.tick_params(axis="y", pad=10)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="x", lw=.7, color=GRID)
    ax.axhspan(y[0]-.48, y[0]+.48, color="#edf8f5", zorder=-1)
    ax.axhspan(y[-1]-.48, y[-1]+.48, color="#fcf2ed", zorder=-1)
    ax.set_title(label, loc="left", pad=13, fontsize=11, weight="bold")
    for j, (mu, lo, hi) in enumerate(zip(means, lows, highs)):
        color, yy = COLORS[j], y[j]
        if np.isfinite(mu):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [yy, yy], color=color, lw=1.8, marker="|", ms=7)
            ax.plot(mu, yy, marker=SYMBOLS[j], color=color, ms=7,
                    markeredgecolor="white", markeredgewidth=.9)
            text = f"{mu:.1%}" if pct else f"{mu:.2f}"
        else:
            text = "–"
        if vals[j].get("n") is not None:
            text += f"  ({int(vals[j]['n'])})"
        ax.text(1.05, yy, text, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=9.5, color=color)


def _three(dest, rows, stem, tag, title, metrics, note):
    fig = frame(tag, title, note, h=6.4)
    for i, spec in enumerate(metrics):
        ax = fig.add_axes([.114 + i*.296, .175, .195, .553])
        _intervals(ax, rows, *spec, first=(i == 0))
    dest.save(stem, fig)


def _rhythm(dest, rows):
    fig = frame("03    /    节奏", "起音位置、音符密度与跨拍延音",
                "网格以各窗口的小节原点对齐，未核验弱起时仅解释相位分布。下图横线为 95% 区间，括号内为有效曲数。", h=8.9)
    ax = fig.add_axes([.114, .555, .80, .224])
    ax.set_title("小节内各格的起音概率", loc="left", fontsize=11, weight="bold", pad=13)
    ax.set_xlim(-.45, 15.45)
    ax.set_xticks(np.arange(16))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y", color=GRID, lw=.7)
    for start in (0, 8):
        ax.axvspan(start-.45, start+3.5, color="#f1f6f9", zorder=-1)
    x = np.arange(16)
    for j in (0, 3, 6):
        ys = np.array([rows.get((ORDER[j], f"phase{i:02d}"), {}).get("mean") for i in x], float)
        ax.plot(x, ys, color=COLORS[j], marker=SYMBOLS[j], label=LABELS[j],
                ms=5.7, lw=1.7, markeredgecolor="white", markeredgewidth=.7)
    ax.set_ylim(0, max(.05, ax.get_ylim()[1]*1.02))
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncol=3,
              frameon=False, borderaxespad=0)
    for j, (metric, label) in enumerate([("density", "每拍起音数"),
                                        ("sustain", "拍间起音中延续到下一拍的比例")]):
        lower = fig.add_axes([.114+.445*j, .12, .344, .318])
        _intervals(lower, rows, metric, label, pct=bool(j), first=not j)
    dest.save("rhythm", fig)


def _fit(dest, history, epoch):
    epochs = np.array([h["epoch"] for h in history], int)
    train, low, mid = [np.array([h.get(k) for h in history], float)
                       for k in ("train_loss", "val_low", "val_mid")]
    chosen = np.flatnonzero(epochs == epoch)
    if not chosen.size:
        raise ValueError(f"Selection epoch {epoch} not found in generation history")
    score = (low + mid) / 2
    j = chosen[0]
    note = ("两图使用独立纵轴。虚线标记所选的第 " + str(epoch)
            + " 轮。选模依据为低、中噪声验证 token 交叉熵的算术平均值。")
    fig = frame("04    /    生成模型拟合", "训练损失与固定噪声下的验证表现", note, h=6.3)
    for i in range(2):
        ax = fig.add_axes([.09+.465*i, .198, .39, .47])
        ax.set_title(("训练目标函数", "验证集 token 交叉熵")[i],
                     loc="left", fontsize=12, weight="bold", pad=38)
        ax.grid(axis="y", color=GRID)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.set_xlabel("训练轮次", labelpad=8)
        ax.axvline(epoch, color=GOLD, lw=1.1, ls="--")
        if not i:
            ax.plot(epochs, train, label="训练损失", color=BLUE, lw=1.6)
        else:
            ax.plot(epochs, low, label="低噪声", color=GREEN, lw=1.3)
            ax.plot(epochs, mid, label="中噪声", color=BLUE, lw=1.3)
            ax.plot(epochs, score, label="选模均值", color=INK, lw=1.7)
        y = (train if not i else score)[j]
        if np.isfinite(y):
            ax.plot(epoch, y, "o", color=GOLD, mec="white", ms=7, zorder=5)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False,
                  borderaxespad=0, ncol=3, fontsize=9)
        ax.margins(x=.04, y=.09)
    if np.isfinite(score[j]):
        fig.text(.944, .86, f"第 {epoch} 轮    /    均值 {score[j]:.4f}", ha="right",
                 color=GOLD, fontsize=11, weight="bold")
    dest.save("fit", fig)


def draw(out, summary, history, epoch):
    """Write paired PNG and vector SVG files. summary is a long, one-split table."""
    dest = Output(out)
    rows = {(r["group"], r["metric"]): r for r in summary}
    with style():
        _three(dest, rows, "motif", "01    /    重复动机", "四小节乐句的复现与节奏相似性",
               [("exact4", "精确复现比例"), ("rhythm4", "起音节奏复现比例"),
                ("near4", "最高起音 Jaccard 均值")],
               NOTE + "   Jaccard 参照此前不重叠片段。")
        _three(dest, rows, "contour", "02    /    旋律轮廓", "三音片段的峰谷、同音与音程跨度",
               [("extrema", "峰谷占比"), ("flat", "含同音占比"),
                ("jump", "峰谷两侧平均绝对音程（半音）", False)], NOTE)
        _rhythm(dest, rows)
        _fit(dest, history, int(epoch))
    return dest.files
