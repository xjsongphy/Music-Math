"""Plot reconstruction vs window length from window_length_compare.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "runs/window_length_compare.json").read_text())
L = [r["L"] for r in rows]


def series(key):
    return [r.get(key) for r in rows]


fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
for lev, style in (("10", "-o"), ("50", "-s"), ("90", "-^")):
    axes[0].plot(L, series(f"test_{lev}_pitch"), style, label=f"{lev}% masked")
axes[0].set(xlabel="window length (tokens)", ylabel="pitch onset accuracy",
            title="reconstruction pitch vs context", xscale="log", xticks=L,
            xticklabels=[str(x) for x in L])
axes[0].grid(alpha=.25)
axes[0].legend()
axes[1].plot(L, series("test_10_f1"), "-o", label="note F1 @10%")
axes[1].plot(L, series("test_10_struct"), "-s", label="structure corr @10%")
axes[1].set(xlabel="window length (tokens)", ylabel="score",
            title="note and structure recovery", xscale="log", xticks=L,
            xticklabels=[str(x) for x in L], ylim=(0.3, 1.02))
axes[1].grid(alpha=.25)
axes[1].legend()
fig.tight_layout()
out = ROOT / "runs/window_length_compare.png"
fig.savefig(out)
print("wrote", out)
