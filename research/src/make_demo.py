"""Assemble the final curated demo folder + clickable HTML index.

Selection is fixed in advance (not chosen by metric): 10 top-k20 seeds,
2 top-k40 seeds, and reconstruction cases spanning good/mid/hard plus OneRepublic.
"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path


def copy_triplet(src_dir: Path, dst_dir: Path, stem: str):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("wav", "mid", "png"):
        s = src_dir / f"{stem}.{ext}"
        if s.exists():
            shutil.copyfile(s, dst_dir / f"{stem}.{ext}")


def main():
    root = Path(__file__).resolve().parents[1]          # research/
    out = Path(__file__).resolve().parents[2] / "demos" / "short_64"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    gen_dir, rec_dir, mod_dir, met_dir = (out / x for x in ("generated", "reconstruction", "models", "metrics"))
    for d in (gen_dir, rec_dir, mod_dir, met_dir):
        d.mkdir()

    gen_items = []
    sources = [("gen_mix_k20", "k20", list(range(10))), ("gen_mix_k40", "k40", [0, 1])]
    per_sample = {name: json.loads((root.parent / "archive" / "legacy_artifacts" / name / "per_sample.json").read_text(encoding="utf8"))
                  for name, _, _ in sources}
    idx = 0
    for name, tag, ids in sources:
        for k in ids:
            idx += 1
            dst = gen_dir / f"{idx:02d}_{tag}_{k:02d}"
            copy_triplet(root.parent / "archive" / "legacy_artifacts" / name / "audio" / f"{k:02d}", dst, "generated")
            row = per_sample[name][k]
            seed = f"run 2026 / sample {k}"
            gen_items.append(dict(
                num=idx, tag=tag, seed=seed, row=row,
                wav=f"generated/{dst.name}/generated.wav",
                png=f"generated/{dst.name}/generated.png",
                mid=f"generated/{dst.name}/generated.mid"))

    rec_cases = [
        ("test", 0.50, "2", "test_mid", "Ode to Billie Joe"),
        ("test", 0.50, "4", "test_low", "Foolish Games"),
        ("test", 0.90, "5", "test_high_noise", "I'm Real (Murder Remix)"),
        ("onerepublic", 0.50, "0", "onerepublic_mid", "Apologize (2008_05_1#0)"),
        ("onerepublic", 0.50, "5", "onerepublic_hard", "Counting Stars (2014_05_3#0)"),
        ("onerepublic", 0.50, "2", "onerepublic_good", "Apologize (2008_05_1#96)"),
    ]
    rec_items = []
    for i, (split, level, k, label, title) in enumerate(rec_cases, 1):
        src = root.parent / "artifacts" / "recon_hybrid" / split / f"level{int(level*100):02d}" / f"{int(k):02d}"
        dst = rec_dir / f"{i:02d}_{label}"
        for stem in ("reference", "noisy", "prediction"):
            copy_triplet(src / stem, dst / stem, stem)
        rec_items.append(dict(num=i, label=label, title=title, level=level, split=split,
                              dir=f"reconstruction/{dst.name}"))

    model_files = {
        "tr_hybrid_best_pitch.pt": root / "runs/tr_hybrid/best_pitch.pt",
        "tr_hybrid_model_config.json": root / "runs/tr_hybrid/model_config.json",
        "tr_hybrid_selection_pitch.json": root / "runs/tr_hybrid/selection_pitch.json",
        "gen_mix_best_token.pt": root / "runs/gen_mix/best_token.pt",
        "gen_mix_model_config.json": root / "runs/gen_mix/model_config.json",
        "gen_mix_selection_token.json": root / "runs/gen_mix/selection_token.json",
        "baseline_t128_best.pt": root / "runs/baseline_t128/best.pt",
        "baseline_t128_model_config.json": root / "runs/baseline_t128/model_config.json",
    }
    for name, src in model_files.items():
        if src.exists():
            shutil.copyfile(src, mod_dir / name)
    for name in ("RESULTS.md", "SEED_SUMMARY.md", "ABLATION.md"):
        src = root.parent / "archive" / "legacy_artifacts" / name
        if src.exists():
            shutil.copyfile(src, met_dir / name)
    for name in ("gen_mix_k20", "gen_mix_k40"):
        src = root.parent / "archive" / "legacy_artifacts" / name / "generation.json"
        if src.exists():
            shutil.copyfile(src, met_dir / f"{name}_generation.json")

    def esc(x):
        return html.escape(str(x))

    cards = []
    for it in gen_items:
        r = it["row"]
        cards.append(f"""
        <div class="card">
          <h3>{it['num']:02d}. 纯生成 · {it['tag']} · {it['seed']}</h3>
          <p class="muted">notes {r.get('n_notes')} · density {r.get('density', 0):.2f} · span {r.get('pitch_span') or 0} · stepwise {r.get('stepwise_ratio') or 0:.2f} · repeat {r.get('repeat_ratio') or 0:.2f}</p>
          <audio controls preload="none" src="{esc(it['wav'])}"></audio>
          <div class="files"><a href="{esc(it['wav'])}">WAV</a><a href="{esc(it['mid'])}">MIDI</a><a href="{esc(it['png'])}">piano roll</a></div>
          <img src="{esc(it['png'])}" loading="lazy">
        </div>""")
    rec_cards = []
    for it in rec_items:
        d = it["dir"]
        rec_cards.append(f"""
        <div class="card wide">
          <h3>{it['num']:02d}. 重建 · {it['label']} · {esc(it['title'])} · {int(it['level']*100)}% masked</h3>
          <div class="row">
            <div><h4>reference</h4><audio controls preload="none" src="{d}/reference/reference.wav"></audio></div>
            <div><h4>noisy preview</h4><audio controls preload="none" src="{d}/noisy/noisy.wav"></audio></div>
            <div><h4>prediction</h4><audio controls preload="none" src="{d}/prediction/prediction.wav"></audio></div>
          </div>
          <div class="files"><a href="{d}/reference/reference.wav">ref WAV</a><a href="{d}/prediction/prediction.wav">pred WAV</a><a href="{d}/prediction/prediction.png">pred piano roll</a></div>
        </div>""")
    page = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>Pop Melody Diffusion - Final Demo</title>
<style>
 body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#1c2430;background:#fafbfc}}
 h1{{margin-bottom:.2rem}} h2{{margin-top:2.2rem;border-bottom:2px solid #d9e2ec;padding-bottom:.3rem}}
 .muted{{color:#5b6b7c;font-size:.9rem;margin:.2rem 0 .6rem}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:1rem}}
 .card{{background:#fff;border:1px solid #e3e9f0;border-radius:10px;padding:1rem;box-shadow:0 1px 3px rgba(0,0,0,.04)}}
 .card.wide{{grid-column:1/-1}} .card h3{{margin:.1rem 0 .4rem;font-size:1rem}}
 .card img{{width:100%;border-radius:6px;margin-top:.6rem;border:1px solid #eef2f7}}
 audio{{width:100%;margin:.35rem 0}} .row{{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}}
 .files a{{margin-right:.8rem;font-size:.85rem}} .note{{background:#fff7e6;border-left:4px solid #f0b429;padding:.7rem 1rem;border-radius:6px}}
 code{{background:#eef2f7;padding:.1rem .3rem;border-radius:4px;font-size:.9em}}
</style></head><body>
<h1>欧美流行单声部旋律 · 离散扩散最终演示</h1>
<p class="muted">模型：Hybrid Conv+Transformer（重建 <code>tr_hybrid</code>；生成 <code>gen_mix</code>）。数据：BiMMuDa，OneRepublic 全部 holdout。音频为统一钢琴音色，BPM 110。</p>
<div class="note"><b>建议先听：</b>纯生成 01、03、05、07；重建 01（普通 test）、04（Apologize）。全部为固定 seed 选出的代表样本，不是按听感/指标挑出的“最好”。</div>
<h2>一、纯生成（32 条中的固定代表 12 条）</h2>
<div class="grid">{''.join(cards)}</div>
<h2>二、重建对比（reference / 缺失静音预览 / 模型重建）</h2>
<div class="grid">{''.join(rec_cards)}</div>
<h2>三、指标与限制</h2>
<p>3 seeds test pooled/micro：10% 噪声 pitch <b>0.422±0.001</b>、token 0.699、note F1 0.372；50% pitch 0.342；90% 0.202。OneRepublic 10% pitch <b>0.520±0.026</b>。完整表见 <code>metrics/</code>。</p>
<p>生成密度 1.17–1.18（真实 1.26），valid/nonempty 100%（修复后），无精确训练重复；转调/节奏 n-gram 最近邻 0.007，与留出真实数据 0.0071 同量级。统计接近不等于好听；主观听感请以本页音频为准。</p>
<p>限制：精确音高恢复仍约 0.42@10%；生成音域/音程偏大；未纳入复合拍号与 8 小节；noisy 预览只是静音标记，不是扩散输入。</p>
</body></html>"""
    (out / "index.html").write_text(page, encoding="utf8")

    readme = """# FINAL_DEMO — 直接从这里开始

打开 `index.html`（浏览器）即可按顺序试听，不需要进入 `research/runs/`。

## 推荐
- 纯生成先听：`generated/01_k20_00`、`03_k20_02`、`05_k20_04`、`07_k20_06`
- 重建先听：`reconstruction/01_test_mid`（普通 test，50%）、`04_onerepublic_mid`（Apologize，50%）
- 高噪声/失败案例：`reconstruction/03_test_high_noise`、`05_onerepublic_hard`

## 内容
- `generated/`：12 条固定代表（运行 seed 2026；10 条 top-k20 + 2 条 top-k40），WAV/MIDI/PNG。
- `reconstruction/`：6 个案例，每个含 reference / noisy / prediction 的 WAV/MIDI/PNG。
- `models/`：重建最优 `tr_hybrid_best_pitch.pt`、生成最优 `gen_mix_best_token.pt`、兼容 baseline `baseline_t128_best.pt` 及 config。
- `metrics/`：RESULTS、SEED_SUMMARY、ABLATION、generation JSON。

## 说明
- 选择规则预先固定（固定 seed / 固定案例），不是按指标或听感挑选“最好”。
- OneRepublic 两个案例仅用于私人课程研究，不再分发。
- 我未做主观听感判断；这里只提供可试听文件与符号指标。
"""
    (out / "README.md").write_text(readme, encoding="utf8")
    print("wrote", out, "generated", len(gen_items), "reconstruction", len(rec_items))


if __name__ == "__main__":
    main()
