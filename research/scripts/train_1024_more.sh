#!/usr/bin/env bash
# Continue the interrupted 1024 reconstruction model (~227 -> ~327 epochs) at low LR.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
rm -rf runs/long_rec_1024_more runs/long_rec_1024_more_eval
$PY src/cli.py train --data data/bimmuda_long_1024 --out runs/long_rec_1024_more \
  --epochs 100 --batch 32 --width 192 --layers 4 --heads 4 --lr 1e-4 \
  --pitch-weight 4 --transpose --arch hybrid --reweight m02 --max-len 1024 \
  --seed 2027 --device cuda --init-from runs/long_rec_1024/best_pitch.pt \
  > runs/long_rec_1024_more.log 2>&1
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/long_rec_1024_more \
  --out runs/long_rec_1024_more_eval --splits test val --levels 0.1 0.5 0.9 \
  --repeats 2 --sampler oneshot --seed 2026 --device cuda \
  > runs/long_rec_1024_more_eval.log 2>&1
echo done 1024-more
