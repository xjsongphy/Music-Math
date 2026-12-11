"""Assemble the long-sequence final demo folder with a clickable HTML index."""
from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
from pathlib import Path

import numpy as np

from data import load_windows
from long_analysis import plot_similarity


def copy_files(src: Path, dst: Path, names):
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        if (src / n).exists():
            shutil.copyfile(src / n, dst / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--gen-model", type=Path, default=Path("runs/long_gen_1024"))
    ap.add_argument("--hier", type=Path, help="optional hierarchical generation artifact")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-gen", type=int, default=10)
    ap.add_argument("--n-real", type=int, default=3)
    a = ap.parse_args()
    out = a.out
    saved_results = (out / "RESULTS.md").read_text(encoding="utf8") if (out / "RESULTS.md").exists() else ""
    if out.exists():
        shutil.rmtree(out)
    for d in ("generated", "reconstruction", "structure", "models", "metrics"):
        (out / d).mkdir(parents=True)
    # generated pack
    gen_index = list(csv.DictReader((a.gen / "index.csv").open(encoding="utf8")))
    gen_cards = []
    for i in range(min(a.n_gen, len(gen_index))):
        src = a.gen / "audio" / f"{i:02d}"
        dst = out / "generated" / f"{i:02d}"
        copy_files(src, dst, ["generated.wav", "generated.mid", "generated.png"])
        copy_files(a.gen / "similarity", out / "structure", [f"{i:02d}.png"])
        row = gen_index[i]
        gen_cards.append(dict(i=i, wav=f"generated/{i:02d}/generated.wav",
                              mid=f"generated/{i:02d}/generated.mid",
                              png=f"generated/{i:02d}/generated.png",
                              sim=f"structure/{i:02d}.png", row=row))
    hier_cards = []
    if a.hier and (a.hier / "generation.json").exists():
        (out / "hierarchical").mkdir()
        (out / "structure").mkdir(exist_ok=True)
        hg = json.loads((a.hier / "generation.json").read_text())
        hier_dirs = sorted(p for p in (a.hier / "audio").iterdir() if p.is_dir())
        for i, src in enumerate(hier_dirs[:min(3, a.n_gen)]):
            dst = out / "hierarchical" / f"{i:02d}"
            copy_files(src, dst, ["hierarchical.wav", "hierarchical.mid", "hierarchical.png"])
            sim_src = a.hier / "similarity" / f"{i:02d}.png"
            if sim_src.exists():
                shutil.copyfile(sim_src, out / "structure" / f"hier_{i:02d}.png")
            hier_cards.append(dict(i=i, wav=f"hierarchical/{i:02d}/hierarchical.wav",
                                   mid=f"hierarchical/{i:02d}/hierarchical.mid",
                                   png=f"hierarchical/{i:02d}/hierarchical.png",
                                   sim=f"structure/hier_{i:02d}.png", row=hg["metrics"]))
    # reconstruction pack
    rec_cards = []
    if (a.pack / "index.csv").exists():
        for r in csv.DictReader((a.pack / "index.csv").open(encoding="utf8")):
            src = a.pack / r["folder"]
            dst = out / "reconstruction" / r["folder"]
            for stem in ("reference", "noisy", "prediction"):
                copy_files(src / stem, dst / stem, [f"{stem}.wav", f"{stem}.mid", f"{stem}.png"])
            rec_cards.append(dict(r, dir=str(dst.relative_to(out)).replace("\\", "/")))
    # real structure examples
    windows, meta = load_windows(a.data, "test")
    for i in range(min(a.n_real, len(windows))):
        plot_similarity(windows[i], out / "structure" / f"real_{i}.png",
                        title=f"real {meta[i]['artist']} - {meta[i]['title']}")
    # metrics + models
    for name in ("generation.json", "per_sample.json", "long_per_sample.json", "index.csv"):
        if (a.gen / name).exists():
            shutil.copyfile(a.gen / name, out / "metrics" / f"long_{name}")
    if a.hier and (a.hier / "generation.json").exists():
        for name in ("generation.json", "long_per_sample.json", "rhythm_per_sample.json"):
            if (a.hier / name).exists():
                shutil.copyfile(a.hier / name, out / "metrics" / f"hier_{name}")
    for p in (Path("runs/window_length_compare.md"), Path("runs/window_length_compare.json")):
        if p.exists():
            shutil.copyfile(p, out / "metrics" / p.name)
    if Path("runs/window_length_compare.png").exists():
        shutil.copyfile("runs/window_length_compare.png", out / "metrics" / "window_length_compare.png")
    if Path("runs/window_generation_compare.png").exists():
        shutil.copyfile("runs/window_generation_compare.png", out / "metrics" / "window_generation_compare.png")
    for d in (Path("runs/long_compare"), Path("runs/long_eval_final")):
        if d.exists():
            for p in list(d.glob("*.json")) + list(d.glob("*.md")) + list(d.glob("*.csv")):
                shutil.copyfile(p, out / "metrics" / p.name)
    for name, path in {
        "long_rec_best_pitch.pt": Path("runs/long_prog_1024/best_pitch.pt"),
        "long_rec_model_config.json": Path("runs/long_prog_1024/model_config.json"),
        "long_gen_best_token.pt": a.gen_model / "best_token.pt",
        "long_gen_model_config.json": a.gen_model / "model_config.json",
    }.items():
        if path.exists():
            shutil.copyfile(path, out / "models" / name)

    def esc(x):
        return html.escape(str(x))

    gcards = []
    for c in gen_cards:
        r = c["row"]
        gcards.append(f"""
        <div class="card"><h3>{c['i']:02d}. 2 分钟纯生成</h3>
        <p class="muted">density {float(r.get('density',0)):.2f} · span {r.get('pitch_span')} · stepwise {float(r.get('stepwise_ratio',0)):.2f} · offdiag {float(r.get('offdiag_mean',0)):.2f} · lag16 {float(r.get('lag16',0)):.2f}</p>
        <audio controls preload="none" src="{esc(c['wav'])}"></audio>
        <div class="files"><a href="{esc(c['wav'])}">WAV</a><a href="{esc(c['mid'])}">MIDI</a><a href="{esc(c['png'])}">piano roll</a><a href="{esc(c['sim'])}">self-sim</a></div>
        <img src="{esc(c['sim'])}" loading="lazy"></div>""")
    hcards = []
    for c in hier_cards:
        r = c["row"]
        hcards.append(f"""
        <div class="card"><h3>{c['i']:02d}. 层次化负结果</h3>
        <p class="muted">density {float(r.get('density',0)):.2f} · rest {float(r.get('rest_fraction',0)):.2f} · stepwise {float(r.get('stepwise_ratio',0)):.2f} · offdiag {float(r.get('offdiag_mean',0)):.2f}</p>
        <audio controls preload="none" src="{esc(c['wav'])}"></audio>
        <div class="files"><a href="{esc(c['wav'])}">WAV</a><a href="{esc(c['mid'])}">MIDI</a><a href="{esc(c['png'])}">piano roll</a><a href="{esc(c['sim'])}">self-sim</a></div>
        <img src="{esc(c['sim'])}" loading="lazy"></div>""")
    rcards = []
    for c in rec_cards:
        d = c["dir"]
        rcards.append(f"""
        <div class="card wide"><h3>重建 · {esc(c['title'])} · {int(float(c['level'])*100)}% masked</h3>
        <div class="row">
          <div><h4>reference</h4><audio controls preload="none" src="{d}/reference/reference.wav"></audio></div>
          <div><h4>noisy preview</h4><audio controls preload="none" src="{d}/noisy/noisy.wav"></audio></div>
          <div><h4>prediction</h4><audio controls preload="none" src="{d}/prediction/prediction.wav"></audio></div>
        </div><div class="files"><a href="{d}/reference/reference.wav">ref</a><a href="{d}/prediction/prediction.wav">pred</a><a href="{d}/prediction/prediction.png">piano roll</a></div></div>""")
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Long melody diffusion demo</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#1c2430;background:#fafbfc}}
h1{{margin-bottom:.2rem}} h2{{margin-top:2rem;border-bottom:2px solid #d9e2ec}} .muted{{color:#5b6b7c;font-size:.88rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:1rem}} .card{{background:#fff;border:1px solid #e3e9f0;border-radius:10px;padding:1rem}}
.card.wide{{grid-column:1/-1}} .card img{{width:100%;border-radius:6px;margin-top:.5rem}} audio{{width:100%}}
.row{{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}} .files a{{margin-right:.7rem;font-size:.85rem}}
.note{{background:#fff7e6;border-left:4px solid #f0b429;padding:.7rem 1rem;border-radius:6px}} code{{background:#eef2f7;padding:.1rem .3rem}}</style></head><body>
<h1>长序列单声部旋律扩散 · 约 2 分钟</h1>
<p class="muted">1024 tokens @ 120 BPM ≈ 128 s. 数据：BiMMuDa 完整歌曲连续窗口；OneRepublic holdout。音频为统一钢琴音色。</p>
<div class="note"><b>先听：</b>生成 00、03、05、07；重建 01_test_0.50。自相似矩阵越接近块状/对角线结构，说明重复段落越明显。</div>
<h2>一、纯生成（10 个固定 seed）</h2><div class="grid">{''.join(gcards)}</div>
{('<h2>二、层次化生成：先节奏后音高</h2><div class="grid">' + ''.join(hcards) + '</div>') if hcards else ''}
<h2>{'三' if hcards else '二'}、未见长旋律重建</h2><div class="grid">{''.join(rcards)}</div>
<h2>{'四' if hcards else '三'}、真实参考的自相似矩阵</h2><div class="grid">{''.join(f'<div class="card"><h3>real {i}</h3><img src="structure/real_{i}.png"></div>' for i in range(min(a.n_real, len(windows))))}</div>
<h2>{'五' if hcards else '四'}、窗口长度对照</h2><div class="card"><img src="metrics/window_length_compare.png">
<p class="muted">64→1024 token 的重建音高/F1/结构相关；1024 与渐进式为最终模型。详细数字见 metrics/window_length_compare.md。</p>
<img src="metrics/window_generation_compare.png">
<p class="muted">各长度生成模型的 density/rest/自相似与同长度真实数据对比。</p></div>
<h2>{'六' if hcards else '五'}、指标与限制</h2>
<p>完整指标见 <code>metrics/</code>。自相似矩阵按 16 token/小节计算，特征为 chroma + onset 位置 + 音程直方图。</p>
<p>指标不能证明“好听”；请以试听为准。未做主观听感判断。</p>
</body></html>"""
    (out / "index.html").write_text(page, encoding="utf8")
    if saved_results:
        (out / "RESULTS.md").write_text(saved_results, encoding="utf8")
    (out / "README.md").write_text("""# LONG_DEMO

打开 `index.html` 试听约 2 分钟（1024 token @120 BPM）的生成旋律、长旋律重建和自相似矩阵。

- `generated/`：10 条固定 seed 的 WAV/MIDI/Piano Roll。
- `hierarchical/`：层次化节奏→音高负结果（不作为最终交付，仅对照）。
- `structure/`：生成样本与真实参考的 bar-level 自相似矩阵。
- `reconstruction/`：未见 test/OneRepublic 长旋律在 25/50/75/90% 遮盖下的 reference/noisy/prediction。
- `models/`：长序列重建（渐进式）与生成 checkpoint。
- `metrics/`：长序列评估、窗口长度对照、结构指标与生成统计；`RESULTS.md` 为结果与限制说明。

生成模型与重建模型分开（reweight=mix/pw0 vs m02/pw4）。OneRepublic 仅私人课程研究。
""", encoding="utf8")
    print("wrote", out, "generated", len(gcards), "recon", len(rcards))


if __name__ == "__main__":
    main()
