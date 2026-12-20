# -*- coding: utf-8 -*-
"""去噪网络：两层 tanh 隐藏层 + 一层线性输出的 MLP。"""
import torch.nn as nn

from config import DEVICE


def make_mlp(dims):
    """dims = [输入维, 隐藏1, 隐藏2, 输出维]。"""
    layers = []
    for i in range(len(dims) - 2):
        layers += [nn.Linear(dims[i], dims[i + 1]), nn.Tanh()]
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers).to(DEVICE)
