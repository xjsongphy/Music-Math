#!/usr/bin/env bash
# Unconditional generation per window length, matched to real data of the same length.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
for L in 64 128 256 512; do
  if [ -f artifacts/gen_win_$L/generation.json ]; then echo "skip L=$L"; continue; fi
  rm -rf artifacts/gen_win_$L
  $PY src/long_gen.py --data data/bimmuda_long_$L --model runs/long_gen_$L \
    --checkpoint best_token.pt --out artifacts/gen_win_$L \
    --n 10 --length $L --bpm 120 --temperature 1.0 --top-k 20 \
    --sampler confidence_sample --seed 2026 --export 3 --device cuda \
    > artifacts/gen_win_$L.log 2>&1
  echo "done gen samples L=$L"
done
