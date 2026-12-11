#!/usr/bin/env bash
# H11: progressive 512 -> 1024 vs direct 1024. Requires runs/long_rec_512.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
rm -rf runs/long_prog_1024 runs/long_prog_1024_eval
$PY src/cli.py train --data data/bimmuda_long_1024 --out runs/long_prog_1024 \
  --epochs 150 --batch 32 --width 192 --layers 4 --heads 4 --lr 1.5e-4 \
  --pitch-weight 4 --transpose --arch hybrid --reweight m02 --max-len 1024 \
  --seed 2026 --device cuda --init-from runs/long_rec_512/best_pitch.pt \
  > runs/long_prog_1024.log 2>&1
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/long_prog_1024 \
  --out runs/long_prog_1024_eval --splits test val --levels 0.1 0.5 0.9 \
  --repeats 2 --sampler oneshot --seed 2026 --device cuda \
  > runs/long_prog_1024_eval.log 2>&1
echo done progressive
