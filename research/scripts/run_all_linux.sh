#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 《音乐与数学》选题 3「旋律的扰动与重建」Linux 一键运行脚本：
#   环境检查 -> 原始数据/冻结数据集 -> 训练 -> 评估/生成/汇总/导出
#   -> scaling 实验（图8/图9/图9b）-> demos/long_1024 -> 报告配图
#
# 用法（在任意目录；脚本会自动进入 research/）：
#   bash research/scripts/run_all_linux.sh            # 全流程（已存在的产物自动跳过）
#   bash research/scripts/run_all_linux.sh data       # 只做数据
#   bash research/scripts/run_all_linux.sh train      # 只训练缺失的 run
#   bash research/scripts/run_all_linux.sh eval       # 只做评估/生成/汇总导出
#   bash research/scripts/run_all_linux.sh scaling    # 只做 scaling 实验（产出 research/scaling/*.csv + 图8/图9/图9b）
#   bash research/scripts/run_all_linux.sh export     # 只重拼 demos/long_1024
#   bash research/scripts/run_all_linux.sh figures    # 只跑 archive/legacy_report_figure_kit（可追加参数，如 --only fig03,fig09,fig09b）
#
# 前置条件：
#   cd research && uv sync          # research/.venv（torch cu126, Python 3.11）
#   需要 NVIDIA GPU + CUDA。
#   仓库根下需有 archive/legacy_report_figure_kit/ 文件夹（仅 figures 阶段需要）。
#
# 断点续跑：训练/评估/生成产物都以「关键输出文件是否已存在」判断，存在即跳过；
#           不会删除已有 runs/ 或 demos/long_1024（重拼 demos/long_1024 前会自动备份）。
#
# 可选环境变量：
#   PY=/path/to/python        指定 Python（默认 research/.venv/bin/python）
#   BIMMUDA_ROOT=/path/bimmuda  已有原始数据的路径（传给 fetch_data_linux.sh）
#   FORCE=1                   无视已存在产物，重跑 eval/生成/汇总（不会重训）
#   SKIP_SCALING=1            stage=all 时跳过 scaling 实验（8 个 1024 长度 run，耗时较长）
#   GPUS="0 1 2 ..."          透传给 scaling_linux.sh：指定并行使用的 GPU（默认自动探测空闲卡）
#   EPOCHS=400                透传给 scaling_linux.sh：scaling 全量 run 的训练轮数
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."                                    # -> research/
REPO_ROOT="$(cd .. && pwd)"
PY="${PY:-$PWD/.venv/bin/python}"
FORCE="${FORCE:-0}"

STAGE="${1:-all}"
if [ "$#" -gt 0 ]; then shift; fi
case "$STAGE" in
  all|data|train|eval|scaling|export|figures) ;;
  *) echo "用法: bash research/scripts/run_all_linux.sh [all|data|train|eval|scaling|export|figures] [-- figures 额外参数]"; exit 2 ;;
esac

step() { printf '\n========== %s ==========\n' "$*"; }
die()  { echo "[错误] $*" >&2; exit 1; }

if [ ! -x "$PY" ]; then
  die "未找到 $PY；请先执行: cd \"$REPO_ROOT/research\" && uv sync"
fi

need_cuda() {
  "$PY" - <<'EOF' || die "PyTorch CUDA 不可用（检查驱动/环境 research/.venv）"
import sys, torch
print("torch", torch.__version__, "| cuda_available", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
sys.exit(0 if torch.cuda.is_available() else 1)
EOF
}

# 仅当 $1（关键输出文件）不存在时执行后面的命令
run_if_missing() {
  local sentinel="$1"; shift
  if [ "$FORCE" != "1" ] && [ -f "$sentinel" ]; then
    echo "[跳过] 已存在 $sentinel"
    return 0
  fi
  echo "[运行] $*"
  "$@"
}

# 仅当 runs/<id>/history.json 不存在时训练；目录存在但无 history.json 则提醒人工检查
train_if_missing() {
  local id="$1"; shift
  if [ -f "runs/$id/history.json" ]; then
    echo "[跳过] runs/$id 已训练完成"
    return 0
  fi
  if [ -d "runs/$id" ]; then
    echo "[提醒] runs/$id 存在但没有 history.json（可能训练中断）；人工检查后删除或改名该目录再重跑"
    return 0
  fi
  echo "[训练] $id"
  "$PY" src/cli.py train --out "runs/$id" "$@" --device cuda
}

# ===========================================================================
# 1. 原始数据 + 冻结数据集
# ===========================================================================
if [ "$STAGE" = "all" ] || [ "$STAGE" = "data" ]; then
  step "1/6 数据：BiMMuDa 原始数据 + 冻结数据集"
  if [ -f data/bimmuda_long_1024/windows.npz ] && [ -f data/bimmuda_long_1024/windows.jsonl ] \
     && [ -f data/bimmuda_4_4/songs.csv ] \
     && [ -f data/bimmuda/metadata/bimmuda_per_song_metadata.csv ]; then
    echo "[跳过] 数据已就绪（data/bimmuda*）"
  else
    bash scripts/fetch_data_linux.sh
  fi
fi

# ===========================================================================
# 2. 训练（GPU）
# ===========================================================================
if [ "$STAGE" = "all" ] || [ "$STAGE" = "train" ]; then
  step "2/6 训练长序列模型"
  need_cuda
  mkdir -p runs artifacts

  # 2.1 窗口长度重建对照：64 / 128 / 256 / 512（同架构/同目标，150 epochs）
  train_if_missing long_rec_64  --data data/bimmuda_long_64  --epochs 150 --batch 128 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 4 --transpose \
    --arch hybrid --reweight m02 --max-len 64  --seed 2026
  train_if_missing long_rec_128 --data data/bimmuda_long_128 --epochs 150 --batch 128 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 4 --transpose \
    --arch hybrid --reweight m02 --max-len 128 --seed 2026
  train_if_missing long_rec_256 --data data/bimmuda_long_256 --epochs 150 --batch 64 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 4 --transpose \
    --arch hybrid --reweight m02 --max-len 256 --seed 2026
  train_if_missing long_rec_512 --data data/bimmuda_long_512 --epochs 150 --batch 32 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 4 --transpose \
    --arch hybrid --reweight m02 --max-len 512 --seed 2026

  # 2.2 直接 1024 重建（对照；原始 run 在 ~227/300 epoch 被中断，这里跑满 300）
  train_if_missing long_rec_1024 --data data/bimmuda_long_1024 --epochs 300 --batch 32 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 4 --transpose \
    --arch hybrid --reweight m02 --max-len 1024 --seed 2026

  # 2.3 渐进式 512 -> 1024 重建（最终重建主模型；依赖 long_rec_512/best_pitch.pt）
  if [ -f runs/long_rec_512/best_pitch.pt ]; then
    train_if_missing long_prog_1024 --data data/bimmuda_long_1024 --epochs 150 --batch 32 \
      --width 192 --layers 4 --heads 4 --lr 1.5e-4 --pitch-weight 4 --transpose \
      --arch hybrid --reweight m02 --max-len 1024 --seed 2026 \
      --init-from runs/long_rec_512/best_pitch.pt
  else
    echo "[提醒] 缺少 runs/long_rec_512/best_pitch.pt，跳过渐进式模型"
  fi

  # 2.4 窗口长度生成对照模型：64 / 128 / 256 / 512（mix / pw0，200 epochs）
  train_if_missing long_gen_64  --data data/bimmuda_long_64  --epochs 200 --batch 128 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 0 --transpose \
    --arch hybrid --reweight mix --max-len 64  --seed 2026
  train_if_missing long_gen_128 --data data/bimmuda_long_128 --epochs 200 --batch 128 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 0 --transpose \
    --arch hybrid --reweight mix --max-len 128 --seed 2026
  train_if_missing long_gen_256 --data data/bimmuda_long_256 --epochs 200 --batch 64 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 0 --transpose \
    --arch hybrid --reweight mix --max-len 256 --seed 2026
  train_if_missing long_gen_512 --data data/bimmuda_long_512 --epochs 200 --batch 32 \
    --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 0 --transpose \
    --arch hybrid --reweight mix --max-len 512 --seed 2026

  # 2.5 直接 1024 生成模型（最终生成模型；mix/pw0/250 epochs，从直接 1024 重建模型热启动）
  if [ -f runs/long_rec_1024/best_pitch.pt ]; then
    train_if_missing long_gen_1024 --data data/bimmuda_long_1024 --epochs 250 --batch 32 \
      --width 192 --layers 4 --heads 4 --lr 2e-4 --pitch-weight 0 --transpose \
      --arch hybrid --reweight mix --max-len 1024 --seed 2026 \
      --init-from runs/long_rec_1024/best_pitch.pt
  else
    echo "[提醒] 缺少 runs/long_rec_1024/best_pitch.pt，跳过最终生成模型"
  fi
fi

# ===========================================================================
# 3. 评估 / 生成 / 汇总 / 导出（GPU）
# ===========================================================================
if [ "$STAGE" = "all" ] || [ "$STAGE" = "eval" ]; then
  step "3/6 评估、生成与汇总导出"
  need_cuda
  mkdir -p runs artifacts

  # 3.1 窗口长度重建评估（train_lengths.sh 同口径：test/val，3 档遮盖，2 repeats）
  for L in 64 128 256 512; do
    run_if_missing "runs/long_rec_${L}_eval/summary.json" \
      "$PY" src/long_eval.py --data "data/bimmuda_long_$L" --model "runs/long_rec_$L" \
      --out "runs/long_rec_${L}_eval" --splits test val --levels 0.1 0.5 0.9 \
      --repeats 2 --sampler oneshot --seed 2026 --device cuda
  done

  # 3.2 直接 1024 最终评估（图3 灰色对照线 / 图6 的 1024 行）
  run_if_missing "runs/long_eval_final/summary.json" \
    "$PY" src/long_eval.py --data data/bimmuda_long_1024 --model runs/long_rec_1024 \
    --out runs/long_eval_final --splits test val onerepublic \
    --levels 0.1 0.25 0.5 0.75 0.9 --repeats 3 --sampler oneshot --seed 2026 --device cuda

  # 3.3 渐进式重建最终评估（图3 主数据源：runs/long_prog_1024_full/summary.csv）
  run_if_missing "runs/long_prog_1024_full/summary.csv" \
    "$PY" src/long_eval.py --data data/bimmuda_long_1024 --model runs/long_prog_1024 \
    --out runs/long_prog_1024_full --splits test val onerepublic \
    --levels 0.1 0.25 0.5 0.75 0.9 --repeats 3 --sampler oneshot --seed 2026 --device cuda

  # 3.4 2 分钟无条件生成（10 首健康样本，temp 1.0，top-k 20）
  run_if_missing "artifacts/long_gen_final/generation.json" \
    "$PY" src/long_gen.py --data data/bimmuda_long_1024 --model runs/long_gen_1024 \
    --checkpoint best_token.pt --out artifacts/long_gen_final \
    --n 10 --length 1024 --bpm 120 --temperature 1.0 --top-k 20 \
    --sampler confidence_sample --seed 2026 --export 10 --device cuda

  # 3.5 各窗口长度生成样本（10 首/长度）
  for L in 64 128 256 512; do
    run_if_missing "artifacts/gen_win_${L}/generation.json" \
      "$PY" src/long_gen.py --data "data/bimmuda_long_$L" --model "runs/long_gen_$L" \
      --checkpoint best_token.pt --out "artifacts/gen_win_$L" \
      --n 10 --length "$L" --bpm 120 --temperature 1.0 --top-k 20 \
      --sampler confidence_sample --seed 2026 --export 3 --device cuda
  done

  # 3.6 生成 vs 真实的结构对比（图4/图5 的真实参照线）
  if [ "$FORCE" = "1" ] || [ ! -f runs/long_compare_real2/compare.json ] \
     || [ ! -f runs/long_compare/compare.json ]; then
    rm -rf runs/long_compare_real2 runs/long_compare
    "$PY" src/long_compare.py --long-root data --lengths 64 128 256 512 1024 \
      --gen artifacts/long_gen_final/generated.npz --out runs/long_compare_real2
    mkdir -p runs/long_compare
    cp runs/long_compare_real2/compare.json runs/long_compare/compare.json
  else
    echo "[跳过] runs/long_compare{,_real2}/compare.json 已存在"
  fi

  # 3.7 窗口长度汇总（图6 的直接数据源）
  run_if_missing "runs/window_length_compare.json" "$PY" src/compare_windows.py
  run_if_missing "runs/window_length_compare.png"  "$PY" src/plot_window_study.py
  run_if_missing "runs/window_generation_compare.png" "$PY" src/plot_generation_study.py

  # 3.8 重建三联图导出（图2：test / onerepublic 各 4 档遮盖 × 样本 00/01）
  run_if_missing "artifacts/long_pack_prog/index.csv" \
    "$PY" src/long_pack.py --data data/bimmuda_long_1024 --model runs/long_prog_1024 \
    --checkpoint best_pitch.pt --out artifacts/long_pack_prog \
    --splits test onerepublic --n 2 --levels 0.25 0.5 0.75 0.9 --seed 2026 --device cuda
fi

# ===========================================================================
# 4. scaling 实验（图8 的数据来源；独立脚本 scripts/scaling_linux.sh）
# ===========================================================================
if [ "$STAGE" = "scaling" ] || { [ "$STAGE" = "all" ] && [ "${SKIP_SCALING:-0}" != "1" ]; }; then
  step "4/6 scaling 实验（数据效率 + 模型宽度 -> research/scaling/*.csv + fig08/09/09b）"
  bash scripts/scaling_linux.sh
elif [ "$STAGE" = "all" ]; then
  echo
  echo "[跳过] SKIP_SCALING=1，跳过 scaling 实验（fig08/fig09/fig09b 将无数据自动跳过）"
fi

# ===========================================================================
# 5. 重拼 demos/long_1024（把产物落到配图脚本读取的位置）
# ===========================================================================
if [ "$STAGE" = "all" ] || [ "$STAGE" = "export" ]; then
  step "5/6 重拼 demos/long_1024"
  need_demo=0
  for f in metrics/compare.json metrics/summary.csv metrics/long_per_sample.json \
           metrics/window_length_compare.json \
           reconstruction/test/level25/00/reference.png \
           reconstruction/test/level90/00/prediction.png \
           reconstruction/onerepublic/level25/00/reference.png; do
    [ -f "$REPO_ROOT/demos/long_1024/$f" ] || need_demo=1
  done
  if [ "$need_demo" = "0" ]; then
    echo "[跳过] demos/long_1024 关键文件已齐全"
  else
    [ -f runs/long_compare/compare.json ] || die "缺少 runs/long_compare/compare.json，请先完成 eval 阶段"
    [ -f runs/long_eval_final/summary.csv ] || die "缺少 runs/long_eval_final/summary.csv，请先完成 eval 阶段"
    [ -f artifacts/long_pack_prog/index.csv ] || die "缺少 artifacts/long_pack_prog/index.csv，请先完成 eval 阶段"
    if [ -d "$REPO_ROOT/demos/long_1024" ]; then
      bak="$REPO_ROOT/demos/long_1024.bak.$(date +%Y%m%d-%H%M%S)"
      cp -a "$REPO_ROOT/demos/long_1024" "$bak"
      echo "[备份] 已备份旧 demos/long_1024 -> $bak"
    fi
    args=(--gen artifacts/long_gen_final --pack artifacts/long_pack_prog \
          --data data/bimmuda_long_1024 --out "$REPO_ROOT/demos/long_1024" \
          --n-gen 10 --n-real 3)
    if [ -f artifacts/hier_gen_sparse/generation.json ]; then
      args+=(--hier artifacts/hier_gen_sparse)
    fi
    "$PY" src/make_long_demo.py "${args[@]}"
  fi
fi

# ===========================================================================
# 6. 报告配图（archive/legacy_report_figure_kit）
# ===========================================================================
if [ "$STAGE" = "all" ] || [ "$STAGE" = "figures" ]; then
  step "6/6 生成报告配图"
  KIT="$REPO_ROOT/archive/legacy_report_figure_kit/plot_report_figures.py"
  if [ ! -f "$KIT" ]; then
    echo "[提醒] 未找到 $KIT；请把 archive/legacy_report_figure_kit/ 文件夹拷到仓库根目录 $REPO_ROOT 下"
  else
    "$PY" "$KIT" --repo "$REPO_ROOT" "$@"
    echo "[完成] 配图输出目录：$REPO_ROOT/archive/legacy_report_figures_out"
  fi
fi

echo
echo "==== 全流程结束（stage=$STAGE）===="
