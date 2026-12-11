#!/usr/bin/env bash
# Small architecture candidates at 1024 tokens; one mechanism at a time.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
$PY src/cli.py train --data data/bimmuda_long_1024 --out runs/arch_loop \
  --epochs 80 --batch 32 --width 192 --layers 2 --heads 4 --lr 2e-4 \
  --pitch-weight 4 --transpose --arch loop --loops 4 --reweight m02 \
  --max-len 1024 --seed 2026 --device cuda > runs/arch_loop.log 2>&1
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/arch_loop \
  --out runs/arch_loop_eval --splits test val --levels 0.1 0.5 0.9 --repeats 2 \
  --sampler oneshot --device cuda > runs/arch_loop_eval.log 2>&1

$PY src/cli.py train --data data/bimmuda_long_1024 --out runs/arch_sparse \
  --epochs 80 --batch 32 --width 192 --layers 2 --heads 4 --lr 2e-4 \
  --pitch-weight 4 --transpose --arch sparse --sparse-window 128 --reweight m02 \
  --max-len 1024 --seed 2026 --device cuda > runs/arch_sparse.log 2>&1
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/arch_sparse \
  --out runs/arch_sparse_eval --splits test val --levels 0.1 0.5 0.9 --repeats 2 \
  --sampler oneshot --device cuda > runs/arch_sparse_eval.log 2>&1

$PY src/cli.py train --data data/bimmuda_long_1024 --out runs/arch_moe \
  --epochs 80 --batch 32 --width 192 --layers 2 --heads 4 --lr 2e-4 \
  --pitch-weight 4 --transpose --arch moe --experts 2 --reweight m02 \
  --max-len 1024 --seed 2026 --device cuda > runs/arch_moe.log 2>&1
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/arch_moe \
  --out runs/arch_moe_eval --splits test val --levels 0.1 0.5 0.9 --repeats 2 \
  --sampler oneshot --device cuda > runs/arch_moe_eval.log 2>&1
