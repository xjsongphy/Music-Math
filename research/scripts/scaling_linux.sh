#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scaling 实验流程（图8 / fig08、图9 / fig09、图9b / fig09b 的数据来源）—— 多卡并行版
#
# 产出：
#   research/scaling/data_efficiency.csv   （数据效率：用 12.5/25/50/100% 的训练曲目）
#   research/scaling/model_width.csv       （模型规模：width = 96/128/192/256）
#   research/scaling/train_curves.csv      （训练曲线簇：每条线 = 一次完整训练，逐 epoch 的
#                                           固定 mask val pitch CE / token CE，横轴含
#                                           tokens_seen / steps / flops_est）
#   research/scaling/train_curves_summary.csv（每个 run 的终点 / 最好值 / 选模 epoch）
#   archive/legacy_report_figures_out/fig08_scaling.png   （若仓库根有 archive/legacy_report_figure_kit/）
#   archive/legacy_report_figures_out/fig09_scaling_training_curves.png（训练曲线簇图）
#   archive/legacy_report_figures_out/fig09b_scaling_width_flops.png（宽度簇 x=6ND 算力对比图）
#
# 做法（不改任何训练代码）：
#   1) src/scaling_data.py     从 data/bimmuda_long_1024 按「整首歌」抽训练子集
#                              （固定 seed 洗牌、子集嵌套；val/test/onerepublic 不变）
#                              -> data/scaling/bimmuda_long_1024_fracXXXX
#   2) src/cli.py train        每个 run 启动一个独立进程，用 CUDA_VISIBLE_DEVICES
#                              绑定到不同 GPU 并发跑（最多同时 = 可用 GPU 数）
#                              -> runs/scale_data_XXXX、runs/scale_width_<W>
#   3) src/scaling_eval.py     统一口径评估 -> <run>/scaling_eval.json
#                              val_token_ce  = 固定掩码 val token CE（10%/50% 遮盖取平均，
#                                              与训练日志的 _fixed_losses 完全同口径）
#                              val_pitch_10  = val 10% 遮盖音高起音准确率（one-shot，3 次重复，micro 汇总）
#                              val_pitch_50 / test_pitch_10 同理
#   4) src/scaling_collect.py  汇总成 archive/legacy_report_figure_kit 表头完全一致的 CSV -> research/scaling/
#   5) src/scaling_curves.py   从每个 run 的 history.json 生成训练曲线簇
#                              -> research/scaling/{train_curves,train_curves_summary}.csv
#   6) archive/legacy_report_figure_kit/plot_report_figures.py
#                              画 fig08（scaling 点）、fig09（训练曲线簇）、fig09b（宽度簇 x=FLOPs）
#                              -> archive/legacy_report_figures_out/
#
# 训练预算（这次加大到收敛）：
#   EPOCHS=400（默认）为「全量数据、width 扫描」的训练轮数；对应原项目 1024 直接模型
#   完整 300 epoch 的预算再留余量。所有 run 的选模仍按验证集音高 CE（best_pitch.pt）。
#   数据效率扫描默认 EQUAL_TOKENS=1：小的数据比例按 1/比例 放大 epochs
#   （0.5->800, 0.25->1600, 0.125->3200），使四个点的「训练 token 曝光
#   = train_windows × 1024 × epochs」完全相同（≈ 全量 400 epoch 的量），
#   每个 run 的计算量也大致相同；这样曲线差异反映的是数据量而不是训练步数。
#   若想固定 epochs（不放大），设 EQUAL_TOKENS=0。
#   训练结束后脚本会打印各 run 的选模 epoch：若选模落在最后一轮附近，说明可能
#   仍未完全收敛，可再增大 EPOCHS 重跑（旧的轮数不符的 run 会自动归档）。
#
# 多卡：
#   默认用 nvidia-smi 自动挑选「空闲显存 >= GPU_MIN_FREE_MB」的 GPU；也可手动指定：
#     GPUS="0 1 2 3" bash scripts/scaling_linux.sh
#   每个 GPU 同时只跑一个 run（训练和评估都在同一张卡上依次完成）；
#   按计算量从大到小调度（width 256 等重任务先发），GPU 少于 run 数时自动分批。
#
# 用法（任意目录；脚本会自动进入 research/）：
#   bash research/scripts/scaling_linux.sh
#   GPUS="0 1 2 3 4 5 6 7" EPOCHS=600 bash research/scripts/scaling_linux.sh
#   FORCE=1 bash research/scripts/scaling_linux.sh       # 重跑评估并重汇总（不重训）
#
# 断点续跑：runs/<id>/history.json 存在即视为训练完成；<run>/scaling_eval.json 存在即跳过评估。
#           若已有 run 的 config.json 里 epochs 与本次目标不同，会整体移到
#           runs/_archive/<id>_ep<旧轮数>（不会被 collector 扫到），然后按新轮数重训。
#           训练中断（目录存在但无 history.json）会提示人工检查，不会自动删除。
#
# 可选环境变量：
#   PY=/path/to/python          指定 Python（默认 research/.venv/bin/python）
#   GPUS="0 1 2"                指定使用的 GPU 编号（默认自动探测空闲卡）
#   GPU_MIN_FREE_MB=4000        自动探测时空闲显存阈值（MB）
#   FORCE=1                     无视已存在的 scaling_eval.json，重新评估并汇总
#   EPOCHS=400                  全量数据 run 的训练轮数（数据比例点按 EQUAL_TOKENS 换算）
#   EQUAL_TOKENS=1              1=数据效率各点等 token 曝光（默认）；0=所有 run 都用 EPOCHS
#   FRACTIONS="0.125 0.25 0.5 1.0"   数据效率扫描的数据比例
#   WIDTHS="96 128 192 256"          模型宽度扫描（192 = 2.59M，原项目主模型宽度）
#   日志：research/runs/_logs_scaling/<run>.log
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."                                    # -> research/
REPO_ROOT="$(cd .. && pwd)"
PY="${PY:-$PWD/.venv/bin/python}"
FORCE="${FORCE:-0}"
FRACTIONS="${FRACTIONS:-0.125 0.25 0.5 1.0}"
WIDTHS="${WIDTHS:-96 128 192 256}"
EPOCHS="${EPOCHS:-400}"
EQUAL_TOKENS="${EQUAL_TOKENS:-1}"
GPU_MIN_FREE_MB="${GPU_MIN_FREE_MB:-4000}"
LOGDIR="runs/_logs_scaling"

step() { printf '\n---------- %s ----------\n' "$*"; }
die()  { echo "[错误] $*" >&2; exit 1; }

[ -x "$PY" ] || die "未找到 $PY；请先建 research/.venv（uv sync 或 python -m venv --system-site-packages .venv）或设置 PY="
[ -f data/bimmuda_long_1024/windows.npz ] && [ -f data/bimmuda_long_1024/windows.jsonl ] \
  || die "缺少 data/bimmuda_long_1024/；请先运行 bash scripts/fetch_data_linux.sh（或 run_all_linux.sh data）"

# ---- 探测/校验 GPU ---------------------------------------------------------
if [ -z "${GPUS:-}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPUS="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | \
            awk -F, -v need="$GPU_MIN_FREE_MB" '($2+0) >= need { printf "%s ", $1+0 }' || true)"
  fi
  if [ -z "${GPUS// /}" ]; then
    echo "[提醒] 未自动探测到空闲 GPU（nvidia-smi 不可用或空闲显存 < ${GPU_MIN_FREE_MB} MB），回退为 GPUS=0 单卡；可用 GPUS=\"0 1 2\" 手动指定"
    GPUS="0"
  fi
fi
read -r -a GPU_ARR <<< "$GPUS"
[ "${#GPU_ARR[@]}" -ge 1 ] || die "GPUS 为空"
echo "[gpu] 使用 GPU: ${GPU_ARR[*]}（${#GPU_ARR[@]} 张，最多同时跑 ${#GPU_ARR[@]} 个 run）"

# CUDA 可用性检查（只在第一张选中的卡上验证）
CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "$PY" - <<'EOF' || die "PyTorch CUDA 不可用（检查驱动/环境 research/.venv 或 PY）"
import sys, torch
print("torch", torch.__version__, "| cuda_available", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
sys.exit(0 if torch.cuda.is_available() else 1)
EOF

mkdir -p runs data/scaling scaling "$LOGDIR"

frac_tag() { awk -v f="$1" 'BEGIN { printf "%04d", int(f * 1000 + 0.5) }'; }

# 已存在的 run 若 epochs 与本次目标不同，归档到 runs/_archive/（不匹配 collector 的 scale_* 通配）
archive_if_epochs_changed() {
  local id="$1" want="$2" old dst
  [ -f "runs/$id/history.json" ] && [ -f "runs/$id/config.json" ] || return 0
  old="$("$PY" - "runs/$id/config.json" <<'EOF' 2>/dev/null || echo "?"
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf8")).get("epochs", "?"))
except Exception:
    print("?")
EOF
)"
  [ "$old" = "$want" ] && return 0
  mkdir -p runs/_archive
  dst="runs/_archive/${id}_ep${old}"
  if [ -e "$dst" ]; then dst="${dst}_$(date +%Y%m%d-%H%M%S)"; fi
  mv "runs/$id" "$dst"
  echo "[归档] runs/$id 旧轮数 epochs=${old} != 目标 ${want}，已移到 $dst 并按新轮数重训"
}

# 单个 run：先训练（若缺）再评估（若缺）；在子 shell 里后台执行
launch_job() {
  local gpu="$1" kind="$2" id="$3" data="$4" width="$5" ep="$6"
  local log="$LOGDIR/${id}.log"
  : > "$log"
  local need_train=0
  if [ ! -f "runs/$id/history.json" ]; then
    if [ -d "runs/$id" ]; then
      echo "[提醒] runs/$id 存在但没有 history.json（可能训练中断）；请人工检查后删除/改名再重跑，本次未完成 $id"
      return 1
    fi
    need_train=1
  fi
  if [ "$need_train" = "1" ]; then
    echo "[训练] $id（GPU $gpu，epochs=$ep，width=$width，$kind）-> $log"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/cli.py train --data "$data" --out "runs/$id" \
      --epochs "$ep" --batch 32 --width "$width" --layers 4 --heads 4 --lr 2e-4 \
      --pitch-weight 4 --transpose --arch hybrid --reweight m02 --max-len 1024 \
      --seed 2026 --device cuda >> "$log" 2>&1 || { echo "[失败] $id 训练失败，见 $log"; return 1; }
  fi
  if [ ! -f "runs/$id/best_pitch.pt" ]; then
    echo "[失败] runs/$id 缺少 best_pitch.pt（训练未产出 checkpoint）"
    return 1
  fi
  if [ "$FORCE" = "1" ] || [ ! -f "runs/$id/scaling_eval.json" ]; then
    echo "[评估] $id（GPU $gpu）"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" src/scaling_eval.py --data "$data" --model "runs/$id" \
      --checkpoint best_pitch.pt --out "runs/$id/scaling_eval.json" \
      --repeats 3 --seed 2026 --device cuda >> "$log" 2>&1 || { echo "[失败] $id 评估失败，见 $log"; return 1; }
  else
    echo "[跳过] $id 已训练且已评估（runs/$id/scaling_eval.json 已存在）"
  fi
  return 0
}

# ===========================================================================
# 1. 构造按歌曲抽样的训练子集（val/test/onerepublic 保持不变）
# ===========================================================================
step "1/4 构造数据效率子集（FRACTIONS: $FRACTIONS）"
# shellcheck disable=SC2086
"$PY" src/scaling_data.py --out-root data/scaling --fractions $FRACTIONS --seed 2026

# ===========================================================================
# 2. 生成任务清单：id|kind|data|width|epochs|weight（weight 大者先发，减少尾部等待）
# ===========================================================================
specs=()
for F in $FRACTIONS; do
  TAG="$(frac_tag "$F")"
  ID="scale_data_${TAG}"
  DATA="data/scaling/bimmuda_long_1024_frac${TAG}"
  if [ "$EQUAL_TOKENS" = "1" ]; then
    EP="$(awk -v e="$EPOCHS" -v f="$F" 'BEGIN { printf "%d", int(e / f + 0.5) }')"
    WGT="1"
  else
    EP="$EPOCHS"
    WGT="$(awk -v f="$F" 'BEGIN { printf "%g", f }')"
  fi
  specs+=("${ID}|data|${DATA}|192|${EP}|${WGT}")
done
for W in $WIDTHS; do
  ID="scale_width_${W}"
  WGT="$(awk -v w="$W" 'BEGIN { printf "%g", (w / 192) * (w / 192) }')"
  specs+=("${ID}|width|data/bimmuda_long_1024|${W}|${EPOCHS}|${WGT}")
done

specs_sorted=()
while IFS= read -r line; do
  [ -n "$line" ] && specs_sorted+=("$line")
done < <(printf '%s\n' "${specs[@]}" | sort -t'|' -k6,6gr)

step "2/4 多卡并行训练 + 评估（EPOCHS=$EPOCHS，EQUAL_TOKENS=$EQUAL_TOKENS，共 ${#specs_sorted[@]} 个 run）"
for sp in "${specs_sorted[@]}"; do
  IFS='|' read -r id kind data width ep weight <<< "$sp"
  echo "  - ${id}: width=${width} epochs=${ep} data=${data}"
done

# ===========================================================================
# 3. 按 GPU 分批并发（每张卡同一时刻一个 run；波次内并行、波次间 wait）
# ===========================================================================
idx=0
failed=0
total="${#specs_sorted[@]}"
while [ "$idx" -lt "$total" ]; do
  wave_pids=()
  gi=0
  while [ "$gi" -lt "${#GPU_ARR[@]}" ] && [ "$idx" -lt "$total" ]; do
    sp="${specs_sorted[$idx]}"; idx=$((idx + 1))
    IFS='|' read -r id kind data width ep weight <<< "$sp"
    archive_if_epochs_changed "$id" "$ep"
    launch_job "${GPU_ARR[$gi]}" "$kind" "$id" "$data" "$width" "$ep" &
    wave_pids+=("$!")
    gi=$((gi + 1))
  done
  for p in "${wave_pids[@]}"; do
    wait "$p" || failed=$((failed + 1))
  done
done

if [ "$failed" -gt 0 ]; then
  echo "[错误] 有 $failed 个 run 失败/未完成；修复后重跑本脚本（已成功的会自动跳过），日志在 $LOGDIR/"
  exit 1
fi

# ===========================================================================
# 4. 汇总 CSV / 训练曲线 + 收敛自检 + 画 fig08 / fig09 / fig09b
# ===========================================================================
step "3/4 汇总 scaling CSV / 训练曲线并做收敛自检"
"$PY" src/scaling_collect.py --runs runs --out scaling
"$PY" src/scaling_curves.py --runs runs --out scaling

"$PY" - <<'EOF'
import json
from pathlib import Path
print("[收敛检查] 选模 epoch 距最后一轮很近（>=90%）的 run 可能仍未完全收敛，可增大 EPOCHS 重跑：")
for d in sorted(Path("runs").glob("scale_*")):
    cfg_p, sel_p = d / "config.json", d / "selection_pitch.json"
    if not cfg_p.is_file():
        continue
    ep = int(json.loads(cfg_p.read_text(encoding="utf8")).get("epochs") or 0)
    if not sel_p.is_file():
        print(f"  {d.name}: epochs={ep}  (无 selection_pitch.json)")
        continue
    se = json.loads(sel_p.read_text(encoding="utf8")).get("epoch")
    flag = ""
    if ep and se is not None and se >= 0.9 * ep:
        flag = "  <-- 选模在最后一轮附近，建议增大 EPOCHS 重训"
    print(f"  {d.name}: epochs={ep} best_epoch={se}{flag}")
EOF

step "4/4 生成 fig08 / fig09 / fig09b（scaling 曲线）"
KIT="$REPO_ROOT/archive/legacy_report_figure_kit/plot_report_figures.py"
if [ -f "$KIT" ]; then
  "$PY" "$KIT" --repo "$REPO_ROOT" --only fig08,fig09,fig09b
  for pair in "fig08:$REPO_ROOT/archive/legacy_report_figures_out/fig08_scaling.png" \
              "fig09:$REPO_ROOT/archive/legacy_report_figures_out/fig09_scaling_training_curves.png" \
              "fig09b:$REPO_ROOT/archive/legacy_report_figures_out/fig09b_scaling_width_flops.png"; do
    name="${pair%%:*}"; path="${pair#*:}"
    if [ -f "$path" ]; then
      echo "[完成] $name 输出：$path"
    else
      echo "[提醒] $name 未生成：$path 不存在；若 $name=fig09/fig09b 多半是服务器上的 kit 还是旧版（无该图），请同步最新 archive/legacy_report_figure_kit/plot_report_figures.py 后重跑：$PY \"$KIT\" --repo \"$REPO_ROOT\" --only $name"
    fi
  done
else
  echo "[提醒] 未找到 $KIT；CSV 已写入 $PWD/scaling/，把 archive/legacy_report_figure_kit/ 拷到 $REPO_ROOT 后跑 --only fig08,fig09,fig09b"
fi

echo
echo "==== scaling 流程结束：$PWD/scaling/{data_efficiency,model_width,train_curves,train_curves_summary}.csv ===="
