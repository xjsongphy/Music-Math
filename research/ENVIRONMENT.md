# 环境与机器信息（记录于 2026-12-09）

## 本机
- OS: Windows 10.0.26300, x64, Git Bash
- CPU: 20 logical cores
- RAM: 34.1 GB total, ~17.6 GB available
- GPU: NVIDIA GeForce RTX 4070 Ti SUPER, 17.17 GB VRAM, driver CUDA UMD 13.5
- Disk D: 118.5 GB free
- 项目根: `D:\大学\大四上\音乐与数学\Music&Math`
- **单一仓库**：`D:\大学\大四上\音乐与数学\Music&Math/.git`（根目录）。`research/` 为子目录；旧嵌套 `.git` 已移除，历史备份在 `archive/research_history_2026-12-10.bundle`。

## Python 环境（conda）
| env | Python | torch | CUDA |
| --- | --- | --- | --- |
| base | 3.12.9 | 2.10.0+cpu | 否 |
| **ml（选用）** | 3.10.16 | 2.6.0+cu126 | 是 |
| eng | 3.10.18 | 2.7.1+cu128 | 是 |
| py311 | 3.11 | 无 torch | - |

**训练/评估统一使用** `C:/Users/xjsongphy/miniconda3/envs/ml/python.exe`（CUDA 4070 Ti SUPER）。
已在该环境安装：mido, music21, pretty_midi, psutil, soundfile（numpy/scipy/matplotlib/pandas/tqdm 原生已有）。
FluidSynth 未确认；WAV 用程序合成（scipy/soundfile），不依赖外部音源。

## 已知约束
- 仅 17 GB 显存且桌面占用约 3 GB，模型保持小规模（≤5M 参数，seq≤128，batch≤64）。
- CPU 20 核可用于数据管线与评估并行。
- 网络可用（GitHub 200），数据下载到 `research/data/`（不提交大文件）。

## 用户附加约束（2026-12-09）
- 训练/评估必须使用 CUDA（RTX 4070 Ti SUPER）。
- Python 环境由 **uv** 管理：`research/.venv`，依赖见 `research/pyproject.toml`（torch 来自 download.pytorch.org/whl/cu126）。
- 只使用现成数据集（BiMMuDa），不添加额外曲子或数据源。
- 代码模块化。

## 环境口径（2026-12-09 用户确认）
- **唯一正式环境**：`research/.venv`（uv 管理，torch 2.14.1+cu126）。
- 所有训练/评估/生成/导出命令必须使用 `research/.venv/Scripts/python.exe`。
- `C:/Users/xjsongphy/miniconda3/envs/ml` 仅用于 uv 建立前的临时诊断，不再用于正式实验。
- 用户附加要求见 `USER_REQUIREMENTS.md`。
