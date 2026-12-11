"""Plot generation-vs-real statistics across window lengths."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "runs/window_length_compare.json").read_text())
rows = [r for r in rows if r.get("gen_density") is not None]
L = [r["L"] for r in rows]


def get(key):
    return [r.get(key) for r in rows]


fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), dpi=150)
for key, label in (("density", "note density"), ("rest", "rest fraction"), ("offdiag", "offdiag similarity")):
    axes[0 if key != "offdiag" else 2].plot(L, get(f"gen_{key}"), "-o", label="generated")
    axes[0 if key != "offdiag" else 2].plot(L, get(f"real_{key}"), "--s", label="real")
axes[0].set_title("density / rest")
axes[0].set_ylabel("fraction")
axes[2].set_title("self-similarity")
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(L)
    ax.set_xticklabels([str(x) for x in L])
    ax.set_xlabel("window length (tokens)")
    ax.grid(alpha=.25)
axes[0].legend()
axes[2].plot(L, get("gen_rhythm"), "-o", label="gen rhythm motif rep")
axes[2].plot(L, get("real_rhythm"), "--s", label="real rhythm motif rep")
axes[2].legend(fontsize=7)
fig.tight_layout()
out = ROOT / "runs/window_generation_compare.png"
fig.savefig(out)
print("wrote", out)
