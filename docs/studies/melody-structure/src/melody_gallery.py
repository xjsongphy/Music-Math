"""Audio and scores for the common 60-bar study. Keep all 64 generated bars for listening."""
import csv
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

import melody_analysis as ma
from melody_generate import read, SEEDS
from melody_groups import phrases, METRICS, ORDER, sources, canonical
from melody_study import save_json

TOPICS = ("motif", "contour", "rhythm")
TITLES = ("重复动机", "旋律轮廓", "节拍与跨拍延音")
NOTES = (
    "先听前句，再听后句。对照同一首曲子里相隔至少四小节的两段，留意节奏相似时音高是否也重复。",
    "听标出的三个起音。先判断中间是高点还是低点，再看重建后有没有同音、漏音或幅度变化。",
    "数四拍，听标出的拍间起音能否延续到下一个拍头。注意下一拍重新起音和保持原音的区别。",
)


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def event(x, topic, generated):
    if topic == "motif":
        targets = phrases(x)[1]
        if generated:
            pick = max(targets, key=lambda t:t["near4"], default=None)
        else:
            pick = next((t for t in targets if t["exact4"]), None)
        if pick is None:
            return None
        starts = [(pick[k]-1)*16 for k in ("ref", "bar")]
        a,b = (x[i:i+64] for i in starts)
        shared = np.flatnonzero((a>=4) & (b>=4)).tolist()
        return dict(starts=starts, marks=shared, jaccard=pick["near4"],
                    exact=pick["exact4"], common=len(shared))
    if topic == "contour":
        item = next((t for t in ma.turns(x) if t["kind"] in ("peak","valley")),None)
        if item is None:
            return None
        pos = [item[k] for k in ("left","center","right")]
    else:
        events = ma.syncopations(x,x,np.zeros(len(x),bool),0)
        if not events:
            return None
        item = events[0]
        pos = [item["onset"],item["beat"]]
    start = min(max(0, (pos[0]//16-1)*16),len(x)-64)
    return dict(starts=[start],marks=[k-start for k in pos],details=item)


def describe(x, topic, info):
    if topic == "motif":
        a,b = (x[i:i+64] for i in info["starts"])
        sa, sb = a >= 4, b >= 4
        overlap = int((sa & sb).sum())
        count = int((sa | sb).sum())
        same = "完全一致" if np.array_equal(a,b) else "有差异"
        return f"共同起音 {overlap}/{count} 格，编码{same}"
    pos = [info["starts"][0]+k for k in info["marks"]]
    if topic == "contour":
        def token(k):
            t = int(x[k])
            return str(t+20) if t >= 4 else ("休止" if t==1 else "延音")
        return "标记位置的 MIDI 音高为 " + " → ".join(map(token,pos))
    a,b = pos
    if x[a] < 4:
        return "拍间指定位置未起音"
    return ("保持到下一拍" if np.all(x[a+1:b+1]==0) else "没有连续保持到下一拍")


def examples(out, aligned, rows):
    from melody_media import export_excerpt
    study = []
    for j, topic in enumerate(TOPICS):
        case = []
        for generated in (False,True):
            group = "gen" if generated else "real"
            options = [row for row in rows if row["group"]==group]
            for row in options[j:]+options[:j]:
                pos = event(aligned[row["index"]],topic,generated)
                if pos is not None:
                    break
            else:
                case.append(None)
                continue
            if generated:
                versions = dict(Generated=aligned[row["index"]])
                title = "生成样本 "+row["id"]
            else:
                index = next(r["index"] for r in rows if r["group"]=="rec50" and r["id"]==row["id"])
                versions = dict(Original=aligned[row["index"]],Rec50=aligned[index])
                title = row["title"]
            panels = []
            for i,start in enumerate(pos["starts"]):
                path = f"examples/{topic}_{group}_{i}"
                export_excerpt(out/path, {key:a[start:start+64] for key,a in versions.items()},
                               title+" · "+TITLES[j], pos["marks"], start_bar=1+start//16)
                panels.append(dict(folder=path,bar=1+start//16))
            case.append(dict(title=title,id=row["id"],panels=panels,event=pos,
                             notes={k:describe(x,topic,pos) for k,x in versions.items()}))
        study.append(dict(topic=topic,groups=case))
    save_json(out/"examples.json",study)
    return study


def tracks(out, aligned, rows):
    from melody_long import write_track
    folder = out/"long"
    folder.mkdir(exist_ok=True)
    with np.load(out/"generated.npz") as a:
        generated = {str(k):x for k,x in zip(a["seeds"],a["raw"])}
    result = []
    for row in rows:
        g,key = row["group"],row["id"]
        if g=="rec50":
            continue
        if g=="gen":
            versions = [write_track(folder, "gen_"+key, "生成", generated[key])]
        else:
            i = next(r["index"] for r in rows if r["id"]==key and r["group"]=="rec50")
            versions = [write_track(folder, "real_"+key, "原曲", aligned[row["index"]]),
                        write_track(folder, "rec50_"+key, "50% 重建", aligned[i])]
        result.append(dict(id=key,title=row["title"],group=g,tracks=versions))
        if len(result)%10==0:
            print("Exported",len(result),"of 53 song/seed entries",flush=True)
    save_json(folder/"tracks.json",result)
    return result


def gallery(out):
    from melody_listen import page, player
    cfg = read(out/"generation.json")
    cases = read(out/"examples.json")
    entries = read(out/"long/tracks.json")
    body = """<b>音乐与数学　 / 　BiMMuDa　 · 　个人实验</b>
    <h1>当旋律从零开始</h1>
    <p>把真实旋律、遮盖后的重建和独立生成放在一起听。每一段都用同一合成音色，4/4 拍，120 BPM。仅供组内课程研究。</p>
    <nav><a href="#motif">01　重复动机</a><a href="#contour">02　旋律轮廓</a>
    <a href="#rhythm">03　节拍与跨拍延音</a><a href="#long">两分钟试听</a><a href="#fit">训练与数据</a></nav>
    <p>21 首测试曲各取首个窗口，按 MIDI 校正弱起。每档重建先在同曲内平均三次，再对歌曲等权。
    32 个固定种子均从全遮盖独立采样，全部保留。统计统一使用前 60 个完整小节。</p>
    <p>谱例中的原曲与 50% 重建来自同一组位置，展示第一次遮盖。生成样本只作并列比较，没有配对原曲。绿色标出关注位置，数字小节从 1 起算。</p>"""
    if (out/"random_reveal/index.html").exists():
        body+='<article><b>补充对照</b><h3>用相同的 32 个种子改变揭盖方式</h3><p>这里将置信度优先和随机揭盖的音频逐对列出，三组主图中的生成部分仍用置信度优先。</p><a href="random_reveal/index.html">查看同种子对照图与试听</a></article>'
    labels = dict(Original="原曲", Rec50="50% 重建", Generated="自主生成")
    for j,case in enumerate(cases):
        topic = case["topic"]
        body+=f'<section id="{topic}"><b>实验 0{j+1}</b><h2>{TITLES[j]}</h2><p>{NOTES[j]}</p>'
        body+=f'<figure><a href="{topic}.png"><img src="{topic}.png" alt="{TITLES[j]}统计"></a><a href="{topic}.svg">下载矢量图</a><a href="summary.csv">查看统计表</a></figure>'
        if j==0:
            body+='<p>原曲示范首对精确重复，生成示范固定样本内部最相似的一对起音节奏。绿色为两句共有的起音位置。这些是用于听辨的个例。</p>'
        for i,item in enumerate(case["groups"]):
            if not item:
                body+='<p>该组无合格谱例。</p>'
                continue
            body+='<article><b>'+("独立生成" if i else "原曲和同位置重建")+'</b><h3>'+escape(item["title"])+'</h3>'
            for key,note in item["notes"].items():
                body+=f'<small>{labels[key]}　{escape(note)}</small><br>'
            for panel in item["panels"]:
                p,k = panel["folder"],panel["bar"]
                body+=f'<h4>第 {k}–{k+3} 小节　·　从第 {(k-1)*2} 秒开始</h4>'
                body+=f'<a href="{p}/score.svg"><img loading="lazy" src="{p}/score.svg" alt="四小节谱例"></a>'
                for key in item["notes"]:
                    body+=player(p+"/"+key,labels[key])
                body+=f'<a href="{p}/score.musicxml" download>下载 MusicXML 谱例</a>'
            body+='</article>'
        body+='</section>'
    body+='<section id="long"><h2>两分钟试听与完整乐谱</h2><p>展开曲目即可试听。生成曲保留 64 小节，测试曲和重建版按相同起点对齐至 60 小节。WAV 末尾留半秒衰减。生成编号为随机种子。</p>'
    for g,title in [("gen","32 首生成旋律"),("real","21 首测试旋律与重建")]:
        body+='<article><h3>'+title+'</h3>'
        for row in entries:
            if row["group"]!=g:
                continue
            text = escape(row["title"])
            body+=f'<details style="padding:.66em 0;border-bottom:1px solid #dce5e4"><summary style="cursor:pointer">{text}　·　{row["tracks"][0]["notes"]} 个起音</summary>'
            for t in row["tracks"]:
                stem = "long/"+t["key"]
                body+=player(stem,t["label"])+f'<a href="{stem}.musicxml" download>下载{t["label"]}完整乐谱</a>'
            body+='</details>'
        body+='</article>'
    body+='</section><section id="fit"><h2>训练与数据</h2>'
    body+=f'<p>从本机重建权重继续训练 250 轮，验证集选中第 {cfg["selection"]["epoch"]} 轮。生成用 128 步置信度采样，温度 1，top-k 20。</p>'
    body+='<figure><img src="fit.png" alt="生成模型训练曲线"><a href="fit.svg">下载矢量图</a><a href="history.csv">逐轮记录</a></figure>'
    for stem,name in [("summary","各组均值与区间"),("contrasts","组间差值"),("units","逐曲与逐种子"),
                      ("measurements","逐次度量"),("motif_sites","动机位置"),("sample_audit","生成与同采样器对照")]:
        body+=f'<a href="{stem}.csv">{name}</a>'
    body+='<p>control 为旧重建网络用同一批种子从全遮盖出发的附加对照，不纳入三组主图。无有效事件的比例留空。</p></section>'
    (out/"index.html").write_text(page("旋律结构 · 三组对比",body),encoding="utf8")


def export(out):
    with np.load(out/"aligned.npz") as a:
        aligned = a["tokens"]
    rows = read(out/"excerpt_rows.json")
    examples(out,aligned,rows)
    tracks(out,aligned,rows)
    gallery(out)


def verify(out):
    from melody_long import verify as verify_long
    from verify_melody import Links,media_check,midi_notes
    from representation import tokens_to_notes
    from PIL import Image
    for k in (*TOPICS,"fit"):
        with Image.open(out/(k+".png")) as im:
            im.verify()
        ET.parse(out/(k+".svg"))
    checks = dict(links=Links(out/"index.html").links,
                  long_tracks=verify_long(out/"long"),
                  short_tracks=sum(media_check(p) for p in (out/"examples").glob("*/media.json")))
    assert checks["long_tracks"] == 74
    with np.load(out/"aligned.npz") as a:
        aligned = a["tokens"]
    assert aligned.shape == (400,960)
    for i,(g,key,_,rep,start,raw) in enumerate(sources(out)):
        fixed = canonical(raw)[0]
        assert np.array_equal(aligned[i],fixed[start:start+960])
        if rep==0 and g in ("real","rec50","gen"):
            z = fixed if g=="gen" else aligned[i]
            notes = tokens_to_notes(z)[0]
            expected = [(n.start*4,(n.start+n.duration)*4,n.pitch) for n in notes]
            assert expected == midi_notes(out/"long"/f"{g}_{key}.mid",120,len(z))
    summary = table(out/"summary.csv")
    assert len(summary)==len(ORDER)*len(METRICS)
    for r in summary:
        if r["mean"]:
            assert np.isfinite([float(r[k]) for k in ("mean","lo","hi")]).all()
    assert len(table(out/"measurements.csv"))==400
    assert len(table(out/"sample_audit.csv"))==2*len(SEEDS)
    checks.update(aligned_windows=len(aligned), seed_count=len(SEEDS))
    save_json(out/"verification.json",checks)
    print(checks,flush=True)
