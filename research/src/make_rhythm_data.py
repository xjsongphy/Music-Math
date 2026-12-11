"""Create a rhythm-only copy of long windows: every onset becomes a single ONSET token."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from representation import HOLD, PAD, PITCH_BASE, REST

ONSET = PITCH_BASE  # token 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.src / "windows.npz")
    tok = z["tokens"].copy()
    rhythm = np.where(tok >= PITCH_BASE, ONSET, tok)
    rhythm = np.where((rhythm == HOLD) | (rhythm == PAD) | (rhythm == REST) | (rhythm == ONSET),
                      rhythm, REST)
    np.savez_compressed(a.out / "windows.npz", tokens=rhythm.astype(np.uint8),
                        grid=z["grid"], steps=z["steps"])
    for name in ("windows.jsonl", "songs.csv"):
        if (a.src / name).exists():
            shutil.copyfile(a.src / name, a.out / name)
    if (a.src / "stats.json").exists():
        stats = json.loads((a.src / "stats.json").read_text())
        stats["rhythm_only"] = True
        (a.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print("wrote", a.out, "tokens", rhythm.shape)


if __name__ == "__main__":
    main()
