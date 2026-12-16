# -*- coding: utf-8 -*-
"""数据：双月点云（实验 1）和 BiMMuDa 旋律窗口（实验 2）。"""
import math

import numpy as np
import torch

from config import DATA_PATH, DEVICE, PITCH_BASE, SEED


def make_two_moons(n, noise=0.07):
    """两个半圆组成的“双月”点云，标准化到均值 0、方差 1。"""
    half = n // 2
    theta = torch.rand(half) * math.pi
    moon1 = torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)
    moon2 = torch.stack([1.0 - torch.cos(theta), 0.5 - torch.sin(theta)], dim=1)
    x = torch.cat([moon1, moon2], dim=0) + noise * torch.randn(n, 2)
    x = (x - x.mean(dim=0)) / x.std(dim=0)
    return x.to(DEVICE)


def load_bimmuda():
    """读取预处理好的窗口并做 90/10 划分，返回 (train, val, steps, vocab)。"""
    if not DATA_PATH.exists():
        raise SystemExit(f"找不到 {DATA_PATH}；请先运行 python tools/prepare_bimmuda.py")

    data = np.load(DATA_PATH)
    tokens_all = data["tokens"].astype(np.int64)
    vocab = int(data["vocab"])
    steps = tokens_all.shape[1]

    split_rng = np.random.default_rng(SEED + 101)
    order = split_rng.permutation(len(tokens_all))
    n_val = max(1, len(tokens_all) // 10)
    val = tokens_all[order[:n_val]]
    train = torch.from_numpy(tokens_all[order[n_val:]]).to(DEVICE)
    return train, val, steps, vocab


def pick_demo_window(val):
    """选一条音符数量适中的真实验证窗口做前向加噪展示。"""
    return next((row for row in val
                 if 4 <= int((row >= PITCH_BASE).sum()) <= 16
                 and row[row >= PITCH_BASE].max() - row[row >= PITCH_BASE].min() >= 4),
                val[0])
