#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
# Param-matched dense depth control: transformer d192 L2.
rm -rf runs/arch_tf_l2 runs/arch_tf_l2_eval
$PY src/cli.py train --data data/bimmuda_long_1024 --out runs/arch_tf_l2 \
  --epochs 80 --batch 32 --width 192 --layers 2 --heads 4 --lr 2e-4 \
  --pitch-weight 4 --transpose --arch transformer --reweight m02 --max-len 1024 \
  --seed 2026 --device cuda > runs/arch_tf_l2.log 2>&1
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/arch_tf_l2 \
  --out runs/arch_tf_l2_eval --splits test val --levels 0.1 0.5 0.9 --repeats 2 \
  --sampler oneshot --device cuda > runs/arch_tf_l2_eval.log 2>&1

# Improved sparse: local window 128 + 64 per-bar summaries.
rm -rf runs/arch_sparse2 runs/arch_sparse2_eval
$PY src/cli.py train --data data/bimmuda_long_1024 --out runs/arch_sparse2 \
  --epochs 80 --batch 32 --width 192 --layers 3 --heads 4 --lr 2e-4 \
  --pitch-weight 4 --transpose --arch sparse --sparse-window 128 --reweight m02 \
  --max-len 1024 --seed 2026 --device cuda > runs/arch_sparse2.log 2>&1
$PY src/long_eval.py --data data/bimmuda_long_1024 --model runs/arch_sparse2 \
  --out runs/arch_sparse2_eval --splits test val --levels 0.1 0.5 0.9 --repeats 2 \
  --sampler oneshot --device cuda > runs/arch_sparse2_eval.log 2>&1
