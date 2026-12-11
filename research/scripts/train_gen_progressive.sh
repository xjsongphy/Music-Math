#!/usr/bin/env bash
# H11-generation: expand the 512 generation checkpoint to 1024.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
rm -rf runs/long_gen_prog_1024
$PY src/cli.py train --data data/bimmuda_long_1024 --out runs/long_gen_prog_1024 \
  --epochs 150 --batch 32 --width 192 --layers 4 --heads 4 --lr 1.5e-4 \
  --pitch-weight 0 --transpose --arch hybrid --reweight mix --max-len 1024 \
  --seed 2027 --device cuda --init-from runs/long_gen_512/best_token.pt \
  > runs/long_gen_prog_1024.log 2>&1
echo done gen-progressive
