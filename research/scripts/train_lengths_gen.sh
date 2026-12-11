#!/usr/bin/env bash
# Generation-specific models per window length: same rec config but reweight=mix, pw0.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
for L in 64 128 256 512; do
  case $L in
    64|128) B=128 ;;
    256) B=64 ;;
    512) B=32 ;;
  esac
  rm -rf runs/long_gen_$L
  $PY src/cli.py train --data data/bimmuda_long_$L --out runs/long_gen_$L \
    --epochs 200 --batch $B --width 192 --layers 4 --heads 4 --lr 2e-4 \
    --pitch-weight 0 --transpose --arch hybrid --reweight mix --max-len $L \
    --seed 2026 --device cuda > runs/long_gen_$L.log 2>&1
  echo "done gen L=$L"
done
