#!/usr/bin/env bash
# H19 stage 1: rhythm-only diffusion on 1024-token windows.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
.venv/Scripts/python.exe src/make_rhythm_data.py --src data/bimmuda_long_1024 --out data/bimmuda_long_1024_rhythm
rm -rf runs/rhythm_1024
$PY src/cli.py train --data data/bimmuda_long_1024_rhythm --out runs/rhythm_1024 \
  --epochs 200 --batch 32 --width 192 --layers 4 --heads 4 --lr 2e-4 \
  --pitch-weight 0 --arch hybrid --reweight mix --max-len 1024 \
  --seed 2026 --device cuda > runs/rhythm_1024.log 2>&1
echo done rhythm
