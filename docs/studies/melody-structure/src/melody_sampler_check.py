"""Exploratory follow-up on density. Vary the reveal rule, keeping all seeds."""
import argparse
from pathlib import Path

import numpy as np
import torch

from diffusion import load_model, generate_batch
from melody_generate import canonical, read, SEEDS, panel
from melody_study import digest, save_csv, save_json
from melody_groups import measure, METRICS, bootstrap
from melody_long import write_track, verify
from melody_listen import page, player
from verify_melody import Links


def sampler_figure(out):
    """Compare all valid seeds with the held-out mean, preserving pairings."""
    import csv
    from melody_figures import frame, style, Output, GREEN, BLUE, GOLD, GREY
    from matplotlib.ticker import PercentFormatter
    sub=out/"random_reveal"
    with (sub/"per_seed.csv").open(encoding="utf-8-sig") as f:
        samples=list(csv.DictReader(f))
    with (out/"summary.csv").open(encoding="utf-8-sig") as f:
        ref={r["metric"]:float(r["mean"]) for r in csv.DictReader(f) if r["group"]=="real" and r["mean"]}
    with style():
        fig=frame("05    /    补充实验", "只改变揭盖方式，旋律结构如何变化？",
            "每条细线连接同一个种子的两次采样，圆点为配对样本均值。绿色虚线为真实旋律组均值。仅保留两种方法都有定义的配对。",h=6.3)
        for i,(k,name) in enumerate([("density","每拍起音数"),("jump","峰谷两侧平均音程（半音）"),("sustain","拍间起音的跨拍比例")]):
            rows={(int(r["seed"]),r["mode"]):float(r[k]) for r in samples if r[k]}
            pairs=np.array([[rows[s,"confidence"],rows[s,"random"]] for s in SEEDS
                            if (s,"confidence") in rows and (s,"random") in rows])
            ax=fig.add_axes([.075+.315*i,.19,.243,.51])
            ax.set_title(name+"   ·   n="+str(len(pairs)),fontsize=10.5,loc="left",pad=12)
            ax.set_xlim(-.26,1.26)
            ax.set_ylim(0,1.16*max(pairs.max(),ref[k]))
            ax.set_xticks([0,1],["置信度优先","随机揭盖"])
            ax.grid(axis="y",lw=.7,color="#e3ebf0")
            ax.plot([0,1],pairs.T,color=GREY,alpha=.22,lw=.85)
            ax.axhline(ref[k],color=GREEN,ls="--",lw=1.6)
            values=pairs.mean(axis=0)
            ax.plot([0,1],values,color=BLUE,lw=2)
            for j,y in enumerate(values):
                ax.scatter(j,y,s=82,color=[GOLD,BLUE][j],edgecolor="white",zorder=5)
                ax.annotate(f"{y:.1%}" if i==2 else f"{y:.2f}",(j,y),xytext=(0,12),
                            textcoords="offset points",ha="center",color=[GOLD,BLUE][j],weight="bold",
                            bbox=dict(facecolor="white",edgecolor="none",pad=1.8))
            if i==2:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
        Output(sub).save("samplers",fig)
    p=sub/"index.html"
    text=p.read_text(encoding="utf8")
    if "samplers.png" not in text:
        text=text.replace('<a href="comparison.csv">','<figure><img src="samplers.png" alt="同种子采样比较"><a href="samplers.svg">矢量图</a></figure><a href="comparison.csv">')
        p.write_text(text,encoding="utf8")
    from melody_gallery import gallery
    gallery(out)
    verified=dict(tracks=verify(sub),links=Links(p).links)
    save_json(sub/"verification.json",verified)
    print(verified)


def run(out):
    cfg = read(out/"generation.json")
    ckpt = Path(cfg["run"])/"gen_1024/best_token.pt"
    if (digest(ckpt)!=cfg["checkpoint"]["generated"] or not torch.cuda.is_available()
            or digest(out/"generated.npz")!=cfg["archives"]["generated"]["sha256"]):
        raise ValueError("Check device, checkpoint or primary samples")
    sub = out/"random_reveal"
    sub.mkdir(exist_ok=False)
    model,_ = load_model(ckpt,"cuda")
    raw = panel(model,SEEDS,torch,generate_batch,mode="sample")
    del model
    fixed = np.stack([canonical(x)[0] for x in raw])
    np.savez_compressed(sub/"generated.npz",raw=raw,tokens=fixed,seeds=SEEDS)
    save_json(sub/"sampling.json", dict(parent="../generation.json",sampler="sample",
              checkpoint=digest(ckpt),seeds=list(SEEDS),temperature=1.,top_k=20,steps=128,
              filter="none",exploratory=True))
    with np.load(out/"generated.npz") as a:
        primary = a["tokens"]
    per,stats = [],[]
    for i,seed in enumerate(SEEDS):
        for name,x in [("confidence",primary[i]),("random",fixed[i])]:
            metrics,_ = measure(x[:960])
            per.append(dict(seed=seed,mode=name,**metrics))
    save_csv(sub/"per_seed.csv",per)
    for key in METRICS:
        left,right = ([r[key] for r in per if r["mode"]==name] for name in ("confidence","random"))
        pairs = [b-a for a,b in zip(left,right) if a is not None and b is not None]
        a,b = ([x for x in v if x is not None] for v in (left,right))
        delta,lo,hi = bootstrap(pairs)
        stats.append(dict(metric=key,n_confidence=len(a),n_random=len(b),pairs=len(pairs),
                          confidence=bootstrap(a)[0],random=bootstrap(b)[0],delta=delta,lo=lo,hi=hi))
    save_csv(sub/"comparison.csv",stats)
    tracks=[]
    body="""<b>补充实验　 / 　相同权重与随机种子</b><h1>换一种揭盖顺序会怎样？</h1>
    <p>两组均从全遮盖开始，使用同一生成网络、温度 1 和 top-k 20。主实验每步先填最有把握的位置，补充实验对仍被遮盖的每格以 1/t 的概率揭盖。两者均按预测概率抽取音符。</p>
    <p>看到主实验密度偏低后增加的探索性对照。每组 32 个样本，均无剔除。统计取前 60 小节，试听保留 64 小节。相同种子不表示同一首旋律。</p>
    <a href="comparison.csv">总体与配对差</a><a href="per_seed.csv">逐种子明细</a>"""
    for seed,x in zip(SEEDS,raw):
        t=write_track(sub,"random_"+str(seed),"随机揭盖",x)
        tracks.append(dict(id=seed,tracks=[t]))
        body+=f'<article><h3>种子 {seed}</h3>'
        for label,path in [("按置信度","../long/gen_"+str(seed)),("随机揭盖",t["key"])]:
            body+=player(path,label)+f'<a href="{path}.musicxml" download>下载{label}乐谱</a>'
        body+='</article>'
    save_json(sub/"tracks.json",tracks)
    (sub/"index.html").write_text(page("采样方式对比",body),encoding="utf8")
    sampler_figure(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
