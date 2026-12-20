# -*- coding: utf-8 -*-
"""扩散过程：前向加噪和反向采样（实验 1 连续扩散 / 实验 2 离散吸收态扩散）。"""
import math

import torch
import torch.nn.functional as F

from config import DEVICE, MASK, T_CONT, T_DISC


# =============================================================================
# 实验 1：连续扩散（线性调度 abar_t = 1 - t / T_CONT）
# =============================================================================
# 前向（无需学习）：x_t = sqrt(abar_t) * x0 + sqrt(1 - abar_t) * eps
# 采样：从 N(0, I) 出发，t = T..1，用模型猜出的 x0 做一步高斯后验采样。

def abar_cont(t):
    return 1.0 - t / T_CONT


@torch.no_grad()
def sample_continuous(model, n, trace=False):
    """从纯噪声反向采样 n 个点；trace=True 时记录每个时刻的位置。"""
    x = torch.randn(n, 2, device=DEVICE)
    path = [x.clone()]
    for t in range(T_CONT, 0, -1):
        inp = torch.cat([x, torch.full((n, 1), t / T_CONT, device=DEVICE)], dim=1)
        pred_x0 = model(inp).clamp(-3.0, 3.0)

        # 已知 x_t 和猜出的 x0，取 x_{t-1} 的高斯后验 q(x_{t-1} | x_t, x0)
        a_t, a_prev = abar_cont(t), abar_cont(t - 1)
        alpha = a_t / a_prev
        beta = 1.0 - alpha
        mu = (math.sqrt(a_prev) * beta / (1.0 - a_t)) * pred_x0 \
            + (math.sqrt(alpha) * (1.0 - a_prev) / (1.0 - a_t)) * x
        var = (1.0 - a_prev) / (1.0 - a_t) * beta
        x = mu + math.sqrt(max(var, 0.0)) * torch.randn(n, 2, device=DEVICE)
        path.append(x.clone())
    return (x, torch.stack(path)) if trace else x


# =============================================================================
# 实验 2：离散吸收态扩散
# =============================================================================
# 前向：每个位置以概率 t/T 被替换成 MASK（t 从 1 到 T）。
# 采样：从全 MASK 开始，t = T..1，对仍被遮的位置以 1/t 的概率揭开并从模型采样。

def corrupt_discrete(tokens, t):
    """前向加噪：每个位置以概率 t/T 被替换成 MASK。tokens: (batch, steps) long。"""
    mask = torch.rand(tokens.shape, device=tokens.device) < (t / T_DISC).unsqueeze(1)
    # 保证每条样本至少有一个被遮位置，否则这条样本没有训练信号
    for row in torch.where(~mask.any(dim=1))[0]:
        mask[row, torch.randint(0, tokens.shape[1], (1,), device=tokens.device)] = True
    noisy = tokens.masked_fill(mask, MASK)
    return noisy, mask


@torch.no_grad()
def sample_discrete(model, n, steps, vocab, snapshot_steps=()):
    """反向采样：从全 MASK 出发，每一步按 1/t 的概率揭开仍被遮的位置。"""
    tokens = torch.full((n, steps), MASK, dtype=torch.long, device=DEVICE)
    snapshots = {"start": tokens.clone()}
    for step in range(T_DISC, 0, -1):
        if step in snapshot_steps:
            snapshots[step] = tokens.clone()
        feat = torch.cat([F.one_hot(tokens, vocab).float().flatten(1),
                          torch.full((n, 1), step / T_DISC, device=DEVICE)], dim=1)
        probs = F.softmax(model(feat).view(n, steps, vocab), dim=-1)

        picks = torch.multinomial(probs.view(-1, vocab), 1).view(n, steps)
        missing = tokens == MASK
        reveal = missing & (torch.rand(n, steps, device=DEVICE) < 1.0 / step)
        tokens[reveal] = picks[reveal]
    snapshots["final"] = tokens.clone()
    return tokens, snapshots
