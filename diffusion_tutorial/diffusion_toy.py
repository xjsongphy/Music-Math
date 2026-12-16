# -*- coding: utf-8 -*-
"""
扩散模型教学示例（形态 A，PyTorch 简洁版）：训练并采样两个扩散模型。

本文件是入口，把两个实验串起来；其余代码按职责拆在旁边的模块里：
    config.py         超参数、路径、设备、token 常量（“可以改的地方”都在这里）
    data.py           双月点云（实验 1）+ BiMMuDa 窗口加载与划分（实验 2）
    model.py          去噪网络（两层 tanh MLP）
    diffusion.py      前向加噪 / 反向采样
    train.py          训练循环
    metrics.py        旋律局部统计
    plot.py           绘图

依赖：numpy + matplotlib + PyTorch（默认 CPU；有 GPU 时把 config.py 里的 DEVICE 改成 "cuda"）。

实验 1（连续扩散）：二维“双月”点云，前向逐步加高斯噪声；
    训练一个小 MLP 从带噪点猜回原始点，再从纯噪声一步步采样回双月。
实验 2（离散吸收态扩散，和 Music-Math 同款）：真实 BiMMuDa 流行旋律的
    2 小节窗口（32 个十六分格），前向把 token 随机替换成 MASK；
    训练一个小 MLP 还原被遮住的 token，再从全 MASK 一步步采样出旋律。

运行：
    python diffusion_toy.py
输出：
    终端训练日志 + 两张图：
        figures/continuous_2d.png
        figures/discrete_bimmuda.png
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

from config import FIG_DIR, PITCH_BASE, SEED
from data import load_bimmuda, make_two_moons, pick_demo_window
from diffusion import sample_continuous, sample_discrete
from metrics import melody_stats
from plot import make_cont_figure, make_discrete_figure
from train import train_continuous, train_discrete

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def run_continuous_demo():
    print("\n=== 实验 1：连续 2D 扩散（双月） ===", flush=True)
    data_t = make_two_moons(4000)
    model = train_continuous(data_t)
    generated = sample_continuous(model, 1500).cpu().numpy()
    _, traj = sample_continuous(model, 8, trace=True)

    out = make_cont_figure(data_t.cpu().numpy(), generated, traj.cpu().numpy())
    print(f"  已保存图像：{out}", flush=True)


def run_discrete_demo():
    print("\n=== 实验 2：离散吸收态扩散（真实 BiMMuDa 旋律） ===", flush=True)
    train, val, steps, vocab = load_bimmuda()
    pitch_tokens = vocab - PITCH_BASE
    print(f"  数据：{len(train) + len(val)} 个 {steps} 格窗口（BiMMuDa 4/4 旋律，2 小节/窗，"
          f"词表 {vocab}）", flush=True)
    print(f"  训练 {len(train)} 窗 / 验证 {len(val)} 窗", flush=True)

    model = train_discrete(train, steps, vocab)

    generated_t, snapshots_t = sample_discrete(model, 128, steps, vocab,
                                               snapshot_steps=(20, 8))
    generated = generated_t.cpu().numpy()
    snapshots = {k: v.cpu().numpy() for k, v in snapshots_t.items()}

    print("\n  真实验证集 vs 模型无条件采样（128 条）的局部统计：")
    real_stats = melody_stats(val)
    gen_stats = melody_stats(generated)
    for key in real_stats:
        print(f"    {key:22s} 真实 {real_stats[key]:.3f}   生成 {gen_stats[key]:.3f}")

    # 选一条音符数量适中的真实窗口做前向加噪展示
    demo = pick_demo_window(val)
    out = make_discrete_figure(demo, snapshots, generated, pitch_tokens, steps)
    print(f"\n  已保存图像：{out}", flush=True)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()
    run_continuous_demo()
    run_discrete_demo()
    print(f"\n全部完成，总耗时 {time.time() - t0:.1f}s")
    print("图片在 figures/ 下；原理、数据来源和可以动手改的实验见 README.md。")


if __name__ == "__main__":
    main()
