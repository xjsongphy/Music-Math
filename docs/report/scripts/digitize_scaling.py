"""Digitize the four panels of the server-generated scaling figure.

The raw scaling CSVs were produced on the remote GPU server and are not part of
the local snapshot.  This script reads `docs/report/data/source_fig08_scaling.png`
and recovers the plotted y values from marker pixel positions and the known
grid-line values.  Output: `docs/report/data/scaling_digitized.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
IMG = ROOT / "docs" / "report" / "data" / "source_fig08_scaling.png"
OUT = ROOT / "docs" / "report" / "data" / "scaling_digitized.json"

# panel: (x0, x1, y0, y1, top_grid_y, top_grid_value, px_per_tick, tick_value)
# grid lines were detected with light-gray rows inside each panel.
PANELS = {
    "data_token_ce": (120, 1030, 200, 800, 347.5, 0.75, 120.5, 0.05),
    "data_pitch": (1240, 2180, 200, 800, 289.5, 0.72, 77.5, 0.02),
    "width_token_ce": (120, 1030, 900, 1520, 955.5, 0.85, 86.33, 0.05),
    "width_pitch": (1240, 2180, 900, 1520, 975.5, 0.75, 83.17, 0.05),
}


def markers(blue_mask, box):
    x0, x1, y0, y1 = box[:4]
    r = 5
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) <= r * r
    sub = blue_mask[y0:y1, x0:x1]
    op = ndimage.binary_opening(sub, structure=disk)
    lab, n = ndimage.label(op)
    pts = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) >= 200:
            pts.append((float(xs.mean() + x0), float(ys.mean() + y0)))
    pts.sort(key=lambda p: p[0])
    return pts


def main():
    a = np.asarray(Image.open(IMG).convert("RGB"))
    blue = (a[:, :, 2] > 180) & (a[:, :, 0] < 80) & (a[:, :, 1] < 160)
    out = {}
    for name, (x0, x1, y0, y1, top_y, top_val, px_per_tick, tick) in PANELS.items():
        pts = markers(blue, (x0, x1, y0, y1))
        vals = [top_val - (py - top_y) / px_per_tick * tick for _, py in pts]
        out[name] = [round(float(v), 3) for v in vals]
        print(name, "raw markers:", [(round(px, 1), round(py, 1)) for px, py in pts],
              "->", out[name])
    out["data_fraction"] = [12.5, 25.0, 50.0, 100.0]
    out["model_params_m"] = [0.717, 1.21, 2.59, 4.49]
    out["model_params_label"] = ["717k", "1.21M", "2.59M", "4.49M"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
