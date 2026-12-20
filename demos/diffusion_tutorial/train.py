# -*- coding: utf-8 -*-
"""训练循环：实验 1 用 MSE 学 x0，实验 2 只对被 MASK 的位置算交叉熵。"""
import time

import torch
import torch.nn.functional as F

from config import (CONT_BATCH, CONT_HIDDEN, CONT_LR, CONT_STEPS, DEVICE,
                    DISC_BATCH, DISC_HIDDEN, DISC_LR, DISC_STEPS, T_CONT, T_DISC)
from diffusion import abar_cont, corrupt_discrete
from model import make_mlp


def train_continuous(data):
    model = make_mlp([3, CONT_HIDDEN, CONT_HIDDEN, 2])
    opt = torch.optim.Adam(model.parameters(), lr=CONT_LR)
    t0 = time.time()
    for step in range(1, CONT_STEPS + 1):
        x0 = data[torch.randint(0, len(data), (CONT_BATCH,), device=DEVICE)]
        t = torch.randint(1, T_CONT + 1, (CONT_BATCH,), device=DEVICE)
        a = abar_cont(t).unsqueeze(1)
        xt = a.sqrt() * x0 + (1.0 - a).sqrt() * torch.randn_like(x0)

        inp = torch.cat([xt, (t / T_CONT).unsqueeze(1)], dim=1)
        loss = F.mse_loss(model(inp), x0)       # 预测 x0，均方误差

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 500 == 0 or step == 1:
            print(f"  [连续扩散] step {step:4d}  MSE(x0) = {loss.item():.4f}  "
                  f"({time.time() - t0:.1f}s)", flush=True)
    return model


def train_discrete(train, steps, vocab):
    model = make_mlp([steps * vocab + 1, DISC_HIDDEN, DISC_HIDDEN, steps * vocab])
    opt = torch.optim.Adam(model.parameters(), lr=DISC_LR)
    t0 = time.time()
    for step in range(1, DISC_STEPS + 1):
        batch = min(DISC_BATCH, len(train))
        x0 = train[torch.randint(0, len(train), (batch,), device=DEVICE)]
        t = torch.randint(1, T_DISC + 1, (batch,), device=DEVICE)
        noisy, mask = corrupt_discrete(x0, t)

        feat = torch.cat([F.one_hot(noisy, vocab).float().flatten(1),
                          (t / T_DISC).unsqueeze(1)], dim=1)
        logits = model(feat).view(batch, steps, vocab)

        # 交叉熵只算被遮住的位置（一行搞定，梯度由 PyTorch 自动求导）
        loss = F.cross_entropy(logits[mask], x0[mask])

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 300 == 0 or step == 1:
            acc = (logits[mask].argmax(-1) == x0[mask]).float().mean().item()
            print(f"  [离散扩散] step {step:4d}  CE = {loss.item():.3f}  "
                  f"masked acc = {acc:.3f}  ({time.time() - t0:.1f}s)", flush=True)
    return model
