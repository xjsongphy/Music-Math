# -*- coding: utf-8 -*-
"""简单的旋律局部统计，用来对比真实与生成的窗口。"""
import numpy as np

from config import HOLD, PITCH_BASE, REST


def melody_stats(tokens):
    """统计休止/延续/起音比例以及相邻起音的级进比例和平均音程。"""
    rest = float(np.mean(tokens == REST))
    hold = float(np.mean(tokens == HOLD))
    pitch = float(np.mean(tokens >= PITCH_BASE))
    intervals = []
    for row in tokens:
        prev = None
        for tok in row:
            tok = int(tok)
            if tok >= PITCH_BASE:
                offset = tok - PITCH_BASE
                if prev is not None:
                    intervals.append(abs(offset - prev))
                prev = offset
    intervals = np.asarray(intervals) if intervals else np.zeros(1)
    return {
        "休止(REST)比例": rest,
        "延续(HOLD)比例": hold,
        "起音比例": pitch,
        "相邻起音级进(≤2半音)比例": float(np.mean(intervals <= 2)),
        "平均相邻音程(半音)": float(np.mean(intervals)),
    }
