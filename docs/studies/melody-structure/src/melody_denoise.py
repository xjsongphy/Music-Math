"""CUDA inference and conditional comparisons. The original training code is unchanged."""
import numpy as np
import torch

from diffusion import STEPS, load_model
from representation import MASK, PITCH_BASE
from metrics import token_scores
from melody_study import LEVELS, SEED, PAIR_LEVELS, identify, save_csv, phase_mask
import melody_analysis as ma
from melody_figures import plot_recon


def load(directory):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA PyTorch installation and GPU are required.")
    model,cfg = load_model(directory/'best_pitch.pt','cuda')
    if cfg['max_len']!=1024 or cfg['steps']!=128 or cfg['arch']!='hybrid' or cfg['vocab']!=89:
        raise ValueError("Expected the 1024-step melody Hybrid configuration")
    return model.eval()


@torch.inference_mode()
def predict(model,x,hidden,level,batch,seed):
    """Same one-shot choice as evaluate.reconstruct_batch, exposing probabilities."""
    out = {}
    # Sampling uses one independent draw from the same logits, never a reverse chain.
    rng = torch.Generator(device='cuda').manual_seed(seed) if seed is not None else None
    for i in range(0,len(x),batch):
        sl = slice(i,i+batch)
        clean = torch.as_tensor(x[sl],device='cuda',dtype=torch.long)
        h = torch.as_tensor(hidden[sl],device='cuda',dtype=torch.bool)
        t = torch.full((len(clean),),round(STEPS*level),device='cuda',dtype=torch.long)
        logits = model(clean.masked_fill(h,MASK),t)
        lp = logits.float().log_softmax(-1)
        top,idx = lp.topk(3)
        p = lp.exp()
        fields = dict(pred=torch.where(h,logits.argmax(-1),clean).byte(),
                      logp=lp.gather(-1,clean.unsqueeze(-1)).squeeze(-1),
                      onset_p=p[...,PITCH_BASE:].sum(-1),
                      candidates=idx.byte(),candidate_p=top.exp())
        if rng is not None:
            draw = torch.multinomial(p.flatten(0,1),1,generator=rng).reshape_as(clean)
            fields['sample'] = torch.where(h,draw,clean).byte()
        for k,v in fields.items():
            out.setdefault(k,[]).append(v.cpu().numpy())
    result = {k:np.concatenate(v) for k,v in out.items()}
    assert np.array_equal(result['pred'][~hidden],x[~hidden])
    return result


def standard(model,out,clean,meta,valid,turns,masks,freq,batch):
    grid, events, sync, sampled, pooled = [],[],[],[],[]
    demo = {}
    for step,h in enumerate(masks):
        level, rep = LEVELS[step//3], step%3
        data = predict(model,clean,h,level,batch,SEED+step)
        pred = data['pred']
        np.savez_compressed(out/f'level{round(level*100):02d}_{rep}.npz',
                            hidden=h, clean=clean, **data)
        if step==6:
            demo.update(ordinary=pred,sample=data['sample'])
        window_counts=[]
        for i,(x,p,m) in enumerate(zip(clean,pred,meta)):
            base = dict(identify(m),level=level,repeat=rep,index=i)
            window_counts.append(token_scores(x,p,h[i]))
            if m['downbeat'] is None:
                continue
            start,ok=phase_mask(m,valid[i])
            for row in ma.grid_metrics(x,p,h[i],start,ok):
                phase=row['phase']
                eligible = ok & h[i] & ((np.arange(len(x))+start)%16==phase)
                row['p_onset_sum']=float(data['onset_p'][i,eligible].sum())
                grid.append(dict(base,**row,train_majority=freq[phase]['train_majority'],
                                 train_p=freq[phase]['train_p']))
            sync.extend(dict(base,**row) for row in ma.syncopations(x,p,h[i],start)
                        if ok[row['onset']] and row['affected'])
        keys = ('hidden','token_correct','pitch_total','pitch_correct')
        pooled.append(dict(level=level,repeat=rep,**{k:sum(r.get(k,0) for r in window_counts) for k in keys}))
        for r in turns:
            i,k = r['index'],r['center']
            if not h[i,k]:
                continue
            for key,table in [('pred',events),('sample',sampled)]:
                row = ma.turn_scores(clean[i],data[key][i],h[i],r)
                table.append(dict(row,level=level,repeat=rep,logp=data['logp'][i,k],
                                  top_token=int(data['candidates'][i,k,0])))
    save_csv(out/'pooled_window_counts.csv',pooled)
    save_csv(out/'single_draw_turns.csv',sampled)
    return grid,events,sync,sampled,demo


def paired(model,out,clean,pairs,batch):
    """Three interventions with the same scored target in every triplet."""
    rows, cache, details, predictions = [],{},[],[]
    for pair_id,row in enumerate(pairs):
        i,target = row['index'],row['target']
        x = clean[i]
        for level in PAIR_LEVELS:
            for rep in range(3):
                ms,j = ma.pair_masks(x,row,level,rep)
                h = np.stack(list(ms.values()))
                data = predict(model,np.stack([x]*3),h,level,batch,None)
                for k,name in enumerate(ms):
                    pred = data['pred'][k]
                    assert np.all(h[k,j]) and np.all(x[j]>=4)
                    if row['bars']==4 and level==.50 and rep==0:
                        cache[i,target,name]=pred
                    n = len(predictions)
                    predictions.append(pred)
                    rows.append(dict(row,pair=pair_id,level=level,repeat=rep,condition=name,
                                     cache_index=n,pitch_total=len(j),
                                     pitch_correct=int((x[j]==pred[j]).sum()),
                                     logp=float(data['logp'][k,j].mean())))
                    for slot in j:
                        details.append(dict(cache_index=n,slot=int(slot),truth=int(x[slot]),
                            pred=int(pred[slot]),logp=data['logp'][k,slot],onset_p=data['onset_p'][k,slot],
                            top3=' '.join(map(str,data['candidates'][k,slot])),
                            top3_p=' '.join(map(str,data['candidate_p'][k,slot]))))
    if predictions:
        np.savez_compressed(out/'paired_predictions.npz',pred=np.stack(predictions),clean=clean)
        save_csv(out/'paired_sites.csv',details)
    return rows,cache


@torch.inference_mode()
def trajectory(model,out):
    """Single exact ancestral path. Independent of the conditional experiments."""
    from melody_media import export_excerpt
    rng = torch.Generator(device='cuda').manual_seed(SEED)
    tokens=torch.full((1,1024),MASK,device='cuda',dtype=torch.long)
    missing=torch.ones_like(tokens,dtype=torch.bool)
    states, masks = [tokens[0].byte().cpu().numpy()], [missing[0].cpu().numpy()]
    for t in range(STEPS,0,-1):
        logits=model(tokens,torch.tensor([t],device='cuda'))
        values=torch.multinomial(logits[0].softmax(-1),1,generator=rng).T
        reveal = missing & (torch.rand(tokens.shape,device='cuda',generator=rng)<1/t)
        tokens=torch.where(reveal,values,tokens)
        missing=missing & ~reveal
        states.append(tokens[0].byte().cpu().numpy())
        masks.append(missing[0].cpu().numpy())
    np.savez_compressed(out/'reverse.npz',tokens=states,hidden=masks,steps=np.arange(STEPS,-1,-1))
    export_excerpt(out/'reverse',{f't{t}':states[STEPS-t][:64] for t in (128,96,64,32,0)},
                   '反向采样 · 独立示例')


def run(model,sub,clean,meta,valid,turns,pairs,masks,freq,batch,show_path):
    cache = sub/'predictions'
    cache.mkdir()
    grid,events,sync,sampled,demo=standard(model,cache,clean,meta,valid,turns,masks,freq,batch)
    motifs,demo['motifs']=paired(model,cache,clean,pairs,batch)
    for table,name in [(grid,'grid'),(events,'turns'),(sync,'sync'),(motifs,'pairs')]:
        save_csv(cache/(name+'.csv'),table)
    plot_recon(sub,grid,events,motifs,sync)
    plot_recon(sub/'single_draw',[],sampled,[],[])
    if show_path:
        trajectory(model,sub)
    return demo
