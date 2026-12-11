#!/usr/bin/env bash
# Fair-ish window-length comparison: same architecture/objective, 150 epochs.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
for L in 64 128 256 512; do
  case $L in
    64|128) B=128 ;;
    256) B=64 ;;
    512) B=32 ;;
  esac
  rm -rf runs/long_rec_$L runs/long_rec_${L}_eval
  $PY src/cli.py train --data data/bimmuda_long_$L --out runs/long_rec_$L \
    --epochs 150 --batch $B --width 192 --layers 4 --heads 4 --lr 2e-4 \
    --pitch-weight 4 --transpose --arch hybrid --reweight m02 --max-len $L \
    --seed 2026 --device cuda > runs/long_rec_$L.log 2>&1
  $PY src/long_eval.py --data data/bimmuda_long_$L --model runs/long_rec_$L \
    --out runs/long_rec_${L}_eval --splits test val --levels 0.1 0.5 0.9 \
    --repeats 2 --sampler oneshot --seed 2026 --device cuda > runs/long_rec_${L}_eval.log 2>&1
  echo "done L=$L"
done
