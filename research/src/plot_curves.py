"""Export training and reconstruction curves as PNG evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/tr_hybrid"))
    ap.add_argument("--eval", type=Path, default=Path("runs/hybrid_eval_oneshot/summary.csv"))
    ap.add_argument("--out", type=Path, default=Path("../artifacts/curves"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    h = json.loads((a.run / "history.json").read_text(encoding="utf8"))
    ep = [r["epoch"] for r in h]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=130)
    ax[0].plot(ep, [r["train_loss"] for r in h], label="train")
    ax[0].plot(ep, [r["val_loss"] for r in h], label="val")
    ax[0].set(xlabel="epoch", ylabel="weighted CE", title="token loss")
    ax[0].legend(); ax[0].grid(alpha=.3)
    for key, label in [("val_pitch_low", "10% mask"), ("val_pitch_mid", "50%"),
                       ("val_pitch_high", "90%")]:
        ax[1].plot(ep, [r.get(key) for r in h], label=label)
    ax[1].set(xlabel="epoch", ylabel="pitch CE", title="pitch loss by noise")
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(a.out / "learning_curves.png"); plt.close(fig)

    d = pd.read_csv(a.eval)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=130)
    for split in ["test", "val", "onerepublic"]:
        for method in ["diffusion", "markov", "iid"]:
            g = d[(d.split == split) & (d.method == method)].sort_values("level")
            if g.empty:
                continue
            ax[0].plot(g.level, g.pitch_onset_acc, marker="o", label=f"{split}/{method}")
            ax[1].plot(g.level, g.token_acc, marker="o", label=f"{split}/{method}")
    ax[0].set(xlabel="masked fraction", ylabel="exact pitch acc", title="masked pitch reconstruction")
    ax[1].set(xlabel="masked fraction", ylabel="token acc", title="masked token reconstruction")
    for x in ax:
        x.grid(alpha=.3); x.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(a.out / "reconstruction_curves.png"); plt.close(fig)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
