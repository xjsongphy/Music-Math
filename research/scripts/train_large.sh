#!/usr/bin/env bash
# Larger hybrid (12-14GB budget) on denser 1024 windows; compare train/val gap.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
rm -rf runs/long_large runs/long_large_eval
$PY src/cli.py train --data data/bimmuda_long_1024_s256 --out runs/long_large \
  --epochs 100 --batch 32 --width 256 --layers 6 --heads 8 --lr 1e-4 \
  --pitch-weight 4 --transpose --arch hybrid --reweight m02 --max-len 1024 \
  --dropout 0.15 --seed 2026 --device cuda > runs/long_large.log 2>&1
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/long_large \
  --out runs/long_large_eval --splits test val --levels 0.1 0.5 0.9 --repeats 2 \
  --sampler oneshot --device cuda > runs/long_large_eval.log 2>&1
