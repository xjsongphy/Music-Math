#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 补全训练所需的原始数据（BiMMuDa）并生成全部冻结数据集（Linux）。
#
# 背景：BiMMuDa 数据集不随仓库分发（上游无 LICENSE，仅私人课程研究使用），
#       需要在上游仓库的固定 commit 上重新拉取，再用本仓库管线生成：
#         research/data/bimmuda/               原始数据（bimmuda_dataset/ + metadata/）
#         research/data/bimmuda_4_4/           短窗 64-token 清单（含 songs.csv 冻结划分）
#         research/data/bimmuda_long_{64,128,256,512,1024}/   完整歌曲连续长窗
#
# 用法（在任意目录）：
#   bash research/scripts/fetch_data_linux.sh
#
# 可选环境变量：
#   BIMMUDA_ROOT=/path/to/bimmuda   已有一份原始数据时直接用它（跳过 git 拉取）
#   PY=/path/to/python              指定 Python（默认 research/.venv/bin/python，其次 python3）
#
# 依赖：Python 3.11 + numpy + mido（即 research/.venv，先 `cd research && uv sync`），
#       以及 git、curl/git 可访问 GitHub。
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."                                   # -> research/
REPO_ROOT="$(cd .. && pwd)"

if [ -z "${PY:-}" ]; then
  if [ -x ".venv/bin/python" ]; then PY="$PWD/.venv/bin/python"; else PY="$(command -v python3 || true)"; fi
fi
[ -n "$PY" ] || { echo "[错误] 找不到 Python；请先在 research/ 下执行 uv sync"; exit 1; }

"$PY" - <<'EOF' || { echo "[错误] 当前 Python 缺少 numpy / mido；请先在 research/ 下执行 uv sync"; exit 1; }
import numpy, mido  # noqa: F401
EOF

BIMMUDA_REPO="https://github.com/madelinehamilton/BiMMuDa.git"
BIMMUDA_SHA="d9b2222f723432ab1b6474cf059d9c9c1e1f73fe"   # 2026-03-31 固定版本
RAW="${BIMMUDA_ROOT:-data/bimmuda}"

# ---- 1. 原始数据：拉取固定 commit -----------------------------------------
if [ ! -f "$RAW/metadata/bimmuda_per_song_metadata.csv" ] || [ ! -d "$RAW/bimmuda_dataset" ]; then
  echo "[data] 拉取 BiMMuDa @ $BIMMUDA_SHA -> $RAW"
  mkdir -p "$RAW"
  if [ ! -d "$RAW/.git" ]; then
    git -C "$RAW" init -q
    git -C "$RAW" remote add origin "$BIMMUDA_REPO" 2>/dev/null || true
  fi
  if ! git -C "$RAW" fetch --depth 1 origin "$BIMMUDA_SHA" 2>/dev/null; then
    echo "[data] 浅抓取指定 commit 失败，回退为完整 clone 后 checkout"
    rm -rf "$RAW"
    git clone --no-checkout "$BIMMUDA_REPO" "$RAW"
    git -C "$RAW" fetch --depth 1 origin "$BIMMUDA_SHA" 2>/dev/null || true
  fi
  if git -C "$RAW" rev-parse --verify -q FETCH_HEAD >/dev/null; then
    git -C "$RAW" checkout -q FETCH_HEAD
  else
    git -C "$RAW" checkout -q "$BIMMUDA_SHA"
  fi
  got="$(git -C "$RAW" rev-parse HEAD)"
  [ "$got" = "$BIMMUDA_SHA" ] || { echo "[错误] HEAD=$got 不是固定 commit $BIMMUDA_SHA"; exit 1; }
else
  echo "[data] 复用已有原始数据：$RAW"
fi

for f in "$RAW/metadata/bimmuda_per_song_metadata.csv" "$RAW/metadata/bimmuda_per_melody_metadata.csv"; do
  [ -f "$f" ] || { echo "[错误] 缺少 $f；BiMMuDa 目录结构不完整"; exit 1; }
done
[ -d "$RAW/bimmuda_dataset" ] || { echo "[错误] 缺少 $RAW/bimmuda_dataset"; exit 1; }
n_mid="$(find "$RAW/bimmuda_dataset" -name '*.mid' | wc -l | tr -d ' ')"
n_full="$(find "$RAW/bimmuda_dataset" -name '*_full.mid' | wc -l | tr -d ' ')"
echo "[data] 原始 MIDI：$n_mid 个（其中 _full.mid $n_full 个；短窗只用 section 级，长窗只用 _full）"
[ "$n_mid" -gt 0 ] || { echo "[错误] bimmuda_dataset 下没有 .mid 文件"; exit 1; }

# ---- 2. 短窗清单（提供 songs.csv 冻结 song-level 划分，长窗依赖它）--------
echo "[build] bimmuda_4_4（16 拍窗 / 步长 8 拍，4/4 单声部）"
"$PY" src/cli.py prepare --root "$RAW" --out data/bimmuda_4_4

# ---- 3. 完整歌曲连续长窗 ---------------------------------------------------
for L in 64 128 256 512 1024; do
  echo "[build] bimmuda_long_$L（length=$L, stride=$((L / 2))）"
  "$PY" src/long_data.py --root "$RAW" --out "data/bimmuda_long_$L" --length "$L" --stride "$((L / 2))"
done

# ---- 4. 校验冻结数量（与报告 / demos/long_1024/RESULTS.md 记录一致）-------------
"$PY" - <<'EOF'
import json, sys
from pathlib import Path

def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))

ok = True
s = load("data/bimmuda_4_4/stats.json")
exp = {"train": 2996, "val": 458, "test": 338, "onerepublic": 27}
got = s.get("windows", {})
print("[check] bimmuda_4_4 windows:", got, " (expected", exp, ")")
if any(int(got.get(k, -1)) != v for k, v in exp.items()):
    ok = False

exp_long = {
    64:   {"train": 8271, "test": 861},
    128:  {"train": 4514, "test": 486},
    256:  {"train": 2364, "test": 252},
    512:  {"train": 1169, "test": 125},
    1024: {"train": 484, "val": 59, "test": 49, "onerepublic": 5},
}
for L, e in exp_long.items():
    st = load(f"data/bimmuda_long_{L}/stats.json")
    g = st.get("windows", {})
    print(f"[check] bimmuda_long_{L} windows:", g, " (expected", e, ")")
    if any(int(g.get(k, -1)) != v for k, v in e.items()):
        ok = False

if not ok:
    print("[警告] 窗口数量与文档记录不一致：请先核对 BiMMuDa commit、mido 版本与 stats.json；"
          "确认无误再继续训练（冻结划分依赖 songs.csv）。")
    sys.exit(0)
print("[check] 全部窗口数量与文档一致")
EOF

echo "[done] 原始数据与冻结数据集就绪："
echo "       原始:      $RAW"
echo "       短窗:      data/bimmuda_4_4"
echo "       长窗:      data/bimmuda_long_{64,128,256,512,1024}"
