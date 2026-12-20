"""Absorbing-state discrete diffusion (D3PM) over grid melody tokens.

Forward:  q(x_t = MASK | x_0 = k) = 1 - abar_t,  abar_t = (T - t) / T.
Reverse:  for a still-masked site, stay masked w.p. (t-1)/t, otherwise reveal
          a sample from the model's x_0 distribution.  This is the exact
          ancestral posterior for the linear absorbing schedule.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from representation import MASK, PAD, VOCAB

STEPS = 128


class WindowDataset(Dataset):
    def __init__(self, tokens, transpose=False, shifts=None):
        self.tokens = [np.asarray(t, dtype=np.int64) for t in tokens]
        self.transpose = transpose
        self.shifts = shifts or (-12, -7, -5, -2, 2, 5, 7, 12)
        self.rng = np.random.default_rng(12345)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, i):
        x = self.tokens[i]
        if not self.transpose:
            return x
        shift = int(self.rng.choice(self.shifts))
        y = x.copy()
        pitch = x >= 4
        y[pitch] = x[pitch] + shift
        if y[pitch].max() >= VOCAB or y[pitch].min() < 4:
            return x
        return y


def collate(batch):
    width = max(len(x) for x in batch)
    out = torch.full((len(batch), width), PAD, dtype=torch.long)
    for i, x in enumerate(batch):
        out[i, :len(x)] = torch.as_tensor(x)
    return out


def _embeddings(tokens, time, width, max_len):
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    return positions


class Denoiser(nn.Module):
    """Bidirectional Transformer denoiser (the original baseline)."""

    def __init__(self, width=128, layers=4, heads=4, dropout=0.1, max_len=256):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.pos = nn.Embedding(max_len, width)
        self.bar = nn.Embedding(16, width)
        self.time = nn.Embedding(STEPS + 1, width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=dropout,
                                           batch_first=True, activation="gelu",
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)
        self.max_len = max_len

    def forward(self, tokens, time):
        n = tokens.shape[1]
        positions = torch.arange(n, device=tokens.device)
        bar = positions % 16
        emb = self.tok(tokens) + self.pos(positions)[None] + self.bar(bar)[None] \
            + self.time(time)[:, None]
        hidden = self.encoder(emb, src_key_padding_mask=(tokens == PAD))
        return self.out(self.norm(hidden))


class ConvBlock(nn.Module):
    def __init__(self, width, dilation, dropout=0.0):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(width, 2 * width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, time_emb):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        scale, shift = self.film(time_emb).chunk(2, dim=-1)
        h = h * (1 + scale[:, None]) + shift[:, None]
        return x + self.drop(F.gelu(self.norm(h)))


class ConvDenoiser(nn.Module):
    """Dilated TCN with time FiLM; local inductive bias, no attention."""

    def __init__(self, width=192, layers=6, heads=4, dropout=0.1, max_len=256):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.pos = nn.Embedding(max_len, width)
        self.bar = nn.Embedding(16, width)
        self.time = nn.Embedding(STEPS + 1, width)
        dilations = [1, 2, 4, 8, 16, 32][:layers] if layers <= 6 else \
            [1, 2, 4, 8, 16, 32] + [1] * (layers - 6)
        self.blocks = nn.ModuleList([ConvBlock(width, d, dropout) for d in dilations])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)
        self.max_len = max_len

    def forward(self, tokens, time):
        n = tokens.shape[1]
        positions = torch.arange(n, device=tokens.device)
        emb = self.tok(tokens) + self.pos(positions)[None] \
            + self.bar(positions % 16)[None] + self.time(time)[:, None]
        for block in self.blocks:
            emb = block(emb, self.time(time))
        return self.out(self.norm(emb))


class HybridDenoiser(nn.Module):
    """Two dilated conv blocks followed by a shallow Transformer."""

    def __init__(self, width=192, layers=4, heads=4, dropout=0.1, max_len=256):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.pos = nn.Embedding(max_len, width)
        self.bar = nn.Embedding(16, width)
        self.time = nn.Embedding(STEPS + 1, width)
        self.convs = nn.ModuleList([ConvBlock(width, d, dropout) for d in (1, 2, 4)])
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=dropout,
                                           batch_first=True, activation="gelu",
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)
        self.max_len = max_len

    def forward(self, tokens, time):
        n = tokens.shape[1]
        positions = torch.arange(n, device=tokens.device)
        emb = self.tok(tokens) + self.pos(positions)[None] \
            + self.bar(positions % 16)[None] + self.time(time)[:, None]
        for block in self.convs:
            emb = block(emb, self.time(time))
        hidden = self.encoder(emb, src_key_padding_mask=(tokens == PAD))
        return self.out(self.norm(hidden))



class LoopDenoiser(nn.Module):
    """Reuse a small Transformer core several times (parameter-efficient depth)."""

    def __init__(self, width=192, layers=2, heads=4, dropout=0.1, max_len=256, loops=3):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.pos = nn.Embedding(max_len, width)
        self.bar = nn.Embedding(16, width)
        self.time = nn.Embedding(STEPS + 1, width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.core = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.loop = nn.Embedding(loops, width)
        self.loops = loops
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)
        self.max_len = max_len

    def forward(self, tokens, time):
        n = tokens.shape[1]
        pos = torch.arange(n, device=tokens.device)
        emb = self.tok(tokens) + self.pos(pos)[None] + self.bar(pos % 16)[None]             + self.time(time)[:, None]
        for i in range(self.loops):
            emb = self.core(emb + self.loop.weight[i][None, None, :])
        return self.out(self.norm(emb))


class SparseDenoiser(nn.Module):
    """Local attention inside chunks + global attention over chunk summaries."""

    def __init__(self, width=192, layers=2, heads=4, dropout=0.1, max_len=256,
                 sparse_window=128):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.pos = nn.Embedding(max_len, width)
        self.bar = nn.Embedding(16, width)
        self.time = nn.Embedding(STEPS + 1, width)
        self.local = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, width * 4, dropout=dropout,
                                       batch_first=True, activation="gelu", norm_first=True)
            for _ in range(layers)])
        self.glob = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, width * 4, dropout=dropout,
                                       batch_first=True, activation="gelu", norm_first=True)
            for _ in range(layers)])
        self.window = sparse_window
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)
        self.max_len = max_len

    def forward(self, tokens, time):
        n = tokens.shape[1]
        pos = torch.arange(n, device=tokens.device)
        emb = self.tok(tokens) + self.pos(pos)[None] + self.bar(pos % 16)[None]             + self.time(time)[:, None]
        pad = max(0, self.window - n % self.window)
        if pad:
            emb = torch.cat([emb, emb[:, -1:].expand(-1, pad, -1)], dim=1)
        b, m, d = emb.shape
        for loc, glo in zip(self.local, self.glob):
            chunks = emb.reshape(b, m // self.window, self.window, d)
            chunks = chunks.reshape(b * (m // self.window), self.window, d)
            chunks = loc(chunks)
            emb = chunks.reshape(b, m, d)
            # Per-bar summaries (64 for 1024 tokens), following Museformer's coarse level.
            summary = emb.reshape(b, m // 16, 16, d).mean(2)
            summary = glo(summary)
            emb = emb + summary.repeat_interleave(16, dim=1)
        emb = emb[:, :n]
        return self.out(self.norm(emb))


class MoEFFN(nn.Module):
    def __init__(self, width, hidden, experts=2):
        super().__init__()
        self.gate = nn.Linear(width, experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
            for _ in range(experts)])

    def forward(self, x):
        logits = self.gate(x)
        probs = torch.softmax(logits, dim=-1)
        top = probs.argmax(-1)
        out = 0.0
        for i, expert in enumerate(self.experts):
            out = out + torch.where((top == i)[..., None], expert(x) * probs[..., i:i+1], 0.0)
        return out


class MoEBlock(nn.Module):
    def __init__(self, width, heads, dropout, experts=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = MoEFFN(width, width * 4, experts)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class MoEDenoiser(nn.Module):
    def __init__(self, width=192, layers=4, heads=4, dropout=0.1, max_len=256, experts=2):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, width)
        self.pos = nn.Embedding(max_len, width)
        self.bar = nn.Embedding(16, width)
        self.time = nn.Embedding(STEPS + 1, width)
        self.blocks = nn.ModuleList([MoEBlock(width, heads, dropout, experts) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, VOCAB, bias=False)
        self.max_len = max_len

    def forward(self, tokens, time):
        n = tokens.shape[1]
        pos = torch.arange(n, device=tokens.device)
        emb = self.tok(tokens) + self.pos(pos)[None] + self.bar(pos % 16)[None]             + self.time(time)[:, None]
        for block in self.blocks:
            emb = block(emb)
        return self.out(self.norm(emb))


ARCHS = {"transformer": Denoiser, "conv": ConvDenoiser, "hybrid": HybridDenoiser,
         "loop": LoopDenoiser, "sparse": SparseDenoiser, "moe": MoEDenoiser}


def build_model(cfg, device="cuda"):
    cls = ARCHS[cfg.get("arch", "transformer")]
    kwargs = dict(width=cfg["width"], layers=cfg["layers"], heads=cfg.get("heads", 4),
                  dropout=cfg.get("dropout", 0.1), max_len=cfg.get("max_len", 256))
    if cls is LoopDenoiser:
        kwargs["loops"] = cfg.get("loops", 3)
    elif cls is SparseDenoiser:
        kwargs["sparse_window"] = cfg.get("sparse_window", 128)
    elif cls is MoEDenoiser:
        kwargs["experts"] = cfg.get("experts", 2)
    model = cls(**kwargs)
    return model.to(device)


def corrupt(tokens, time, generator=None):
    """Sample x_t given x_0 and a batch of integer times in 1..STEPS."""
    if generator is None:
        generator = torch.Generator(device="cpu").manual_seed(torch.seed())
    prob = time.float() / STEPS
    draw = torch.rand(tokens.shape, generator=generator, device="cpu")
    hide = (draw < prob[:, None]) & (tokens != PAD)
    return tokens.masked_fill(hide, MASK), hide


@torch.inference_mode()
def sample(model, width, start_time, observed=None, mask=None, generator=None,
           temperature=1.0, greedy=False, device="cuda"):
    """Reverse sampling. observed/mask (bool, True=hidden) support reconstruction."""
    model.eval()
    if observed is None:
        tokens = torch.full((1, width), MASK, dtype=torch.long, device=device)
        missing = torch.ones((1, width), dtype=torch.bool, device=device)
    else:
        tokens = torch.as_tensor(observed, dtype=torch.long, device=device)[None]
        missing = torch.as_tensor(mask, dtype=torch.bool, device=device)[None]
        tokens = tokens.masked_fill(missing, MASK)
    for step in range(start_time, 0, -1):
        if not missing.any():
            break
        logits = model(tokens, torch.tensor([step], device=device))[0]
        if greedy:
            picks = logits.argmax(-1)
        else:
            picks = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).squeeze(-1)
        reveal = missing[0] & (torch.rand(missing.shape[1], generator=generator, device="cpu").to(device) < 1.0 / step)
        if reveal.any():
            tokens[0, reveal] = picks[reveal]
            missing[0, reveal] = False
    return tokens[0].cpu().numpy()


@torch.inference_mode()
def generate_batch(model, n, width, start_time=STEPS, generator=None, temperature=1.0,
                   mode="sample", device="cuda", top_k=0, logit_bias=None):
    """Unconditional batched reverse sampling from all-MASK."""
    model.eval()
    gen = generator
    if gen is not None and gen.device.type != torch.device(device).type:
        gen = torch.Generator(device=device).manual_seed(gen.initial_seed())
    tokens = torch.full((n, width), MASK, dtype=torch.long, device=device)
    missing = torch.ones((n, width), dtype=torch.bool, device=device)
    bias = None
    if logit_bias is not None:
        bias = torch.as_tensor(logit_bias, dtype=torch.float32, device=device)
    for step in range(start_time, 0, -1):
        logits = model(tokens, torch.full((n,), step, dtype=torch.long, device=device))
        if bias is not None:
            logits = logits + bias
        if top_k and top_k < logits.shape[-1]:
            kth = logits.topk(top_k, dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < kth, -1e9)
        probs = torch.softmax(logits / temperature, dim=-1)
        if mode in ("greedy", "confidence"):
            picks = logits.argmax(-1)
        else:
            picks = torch.multinomial(probs.reshape(-1, VOCAB), 1, generator=gen).reshape(n, width)
        if mode in ("confidence", "confidence_sample"):
            conf = probs.max(-1).values.masked_fill(~missing, -1e9)
            k = torch.ceil(missing.sum(1).float() / step).long().clamp(min=1)
            kmax = int(k.max())
            _, order = torch.topk(conf, kmax, dim=1)
            reveal = torch.zeros_like(missing)
            for row in range(n):
                reveal[row, order[row, :int(k[row])]] = True
        else:
            draw = torch.rand(missing.shape, generator=gen, device=device)
            reveal = missing & (draw < 1.0 / step)
        tokens[reveal] = picks[reveal]
        missing[reveal] = False
    return tokens.cpu().numpy()


def _fixed_losses(model, batch, t_value, device):
    x = batch
    t = torch.full((len(x),), t_value, dtype=torch.long)
    noisy, hide = corrupt(x.cpu(), t, torch.Generator().manual_seed(4242 + t_value))
    if not hide.any():
        return None, None
    logits = model(noisy.to(device), t.to(device))
    target = x.to(device)
    tok = float(F.cross_entropy(logits[hide.to(device)], target[hide.to(device)]).item())
    pm = (hide.to(device) & (target >= 4))
    pitch = float(F.cross_entropy(logits[pm], target[pm]).item()) if pm.any() else None
    return tok, pitch


def train_model(train_tokens, val_tokens, out_dir, epochs=40, batch=32, lr=3e-4,
                seed=2026, steps=STEPS, width=128, layers=4, device="cuda",
                log_every=1, max_minutes=None, pitch_weight=1.0, transpose=False,
                arch="transformer", heads=4, dropout=0.1, reweight="m02", max_len=256,
                init_from=None, loops=3, experts=2, sparse_window=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    cfg = dict(arch=arch, width=width, layers=layers, heads=heads, dropout=dropout,
               steps=steps, vocab=VOCAB, max_len=max_len, loops=loops, experts=experts,
               sparse_window=sparse_window)
    model = build_model(cfg, device)
    if init_from:
        ckpt = torch.load(init_from, map_location="cpu", weights_only=True)
        state = model.state_dict()
        for k, v in ckpt.items():
            if k in state and state[k].shape == v.shape:
                state[k] = v
            elif k == "pos.weight" and k in state:
                n = min(len(v), len(state[k]))
                state[k][:n] = v[:n]
        model.load_state_dict(state)
        print(f"initialized from {init_from}", flush=True)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    train_loader = DataLoader(WindowDataset(train_tokens, transpose=transpose), batch_size=batch,
                              shuffle=True, collate_fn=collate, generator=gen, drop_last=False)
    val_loader = DataLoader(WindowDataset(val_tokens), batch_size=batch, collate_fn=collate)
    val_gen = torch.Generator().manual_seed(seed + 999)
    val_fixed = torch.as_tensor(np.stack([np.asarray(v, dtype=np.int64) for v in val_tokens[:128]]))
    t_low, t_mid, t_high = round(0.1 * steps), round(0.5 * steps), round(0.9 * steps)
    best_pitch = math.inf
    best_token = math.inf
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = count = 0
        for tokens in train_loader:
            tokens = tokens.to(device)
            t = torch.randint(1, steps + 1, (len(tokens),), generator=gen)
            noisy, hide = corrupt(tokens.cpu(), t, gen)
            noisy, hide = noisy.to(device), hide.to(device)
            logits = model(noisy, t.to(device))
            weight = torch.ones_like(tokens[hide], dtype=torch.float)
            weight[tokens[hide] >= 4] = 1.0 + pitch_weight
            # M02-style weighting: emphasize less-noisy steps that reconstruction needs.
            base_w = (steps - t - 1).clamp(min=0).float() / steps
            if reweight == "none":
                base_w = torch.ones_like(base_w)
            elif reweight == "mix":
                base_w = 0.5 + 0.5 * base_w
            step_weight = base_w.to(device)
            weight = weight * step_weight[:, None].expand_as(tokens)[hide]
            loss = (F.cross_entropy(logits[hide], tokens[hide], reduction='none') * weight).sum() \
                / max(1, int(hide.sum()))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * int(hide.sum())
            count += int(hide.sum())
        sched.step()
        train_loss = total / max(count, 1)
        model.eval()
        vtotal = vweight = 0.0
        with torch.no_grad():
            for tokens in val_loader:
                tokens = tokens.to(device)
                t = torch.randint(1, steps + 1, (len(tokens),), generator=val_gen)
                noisy, hide = corrupt(tokens.cpu(), t, val_gen)
                noisy, hide = noisy.to(device), hide.to(device)
                logits = model(noisy, t.to(device))
                base_w = (steps - t - 1).clamp(min=0).float() / steps
                if reweight == "none":
                    base_w = torch.ones_like(base_w)
                elif reweight == "mix":
                    base_w = 0.5 + 0.5 * base_w
                step_weight = base_w.to(device)
                loss = (F.cross_entropy(logits[hide], tokens[hide], reduction="none")
                        * step_weight[:, None].expand_as(tokens)[hide]).sum()
                vtotal += loss.item()
                vweight += float(step_weight[:, None].expand_as(tokens)[hide].sum())
        val_loss = vtotal / max(vweight, 1e-9)
        low_tok, low_pitch = _fixed_losses(model, val_fixed, t_low, device)
        mid_tok, mid_pitch = _fixed_losses(model, val_fixed, t_mid, device)
        high_tok, high_pitch = _fixed_losses(model, val_fixed, t_high, device)
        score_pitch = (low_pitch + mid_pitch) / 2 if low_pitch is not None else math.inf
        score_token = (low_tok + mid_tok) / 2 if low_tok is not None else math.inf
        record = dict(epoch=epoch, train_loss=round(train_loss, 5), val_loss=round(val_loss, 5),
                      val_low=round(low_tok, 5) if low_tok else None,
                      val_mid=round(mid_tok, 5) if mid_tok else None,
                      val_pitch_low=round(low_pitch, 5) if low_pitch else None,
                      val_pitch_mid=round(mid_pitch, 5) if mid_pitch else None,
                      val_pitch_high=round(high_pitch, 5) if high_pitch else None,
                      lr=sched.get_last_lr()[0], minutes=round((time.time() - started) / 60, 2))
        history.append(record)
        if epoch % log_every == 0:
            print(json.dumps(record), flush=True)
        if score_pitch < best_pitch:
            best_pitch = score_pitch
            torch.save(model.state_dict(), Path(out_dir) / "best_pitch.pt")
            (Path(out_dir) / "model_config.json").write_text(json.dumps({**cfg}), encoding="utf8")
            selection = dict(epoch=epoch, score_pitch=score_pitch, pitch_low=low_pitch,
                             pitch_mid=mid_pitch, pitch_high=high_pitch, token_low=low_tok,
                             token_mid=mid_tok)
            (Path(out_dir) / "selection_pitch.json").write_text(json.dumps(selection), encoding="utf8")
        if score_token < best_token:
            best_token = score_token
            torch.save(model.state_dict(), Path(out_dir) / "best_token.pt")
            (Path(out_dir) / "selection_token.json").write_text(json.dumps(
                dict(epoch=epoch, score_token=score_token, token_low=low_tok,
                     token_mid=mid_tok, pitch_low=low_pitch, pitch_mid=mid_pitch)), encoding="utf8")
        if max_minutes and (time.time() - started) / 60 > max_minutes:
            print(f"time budget reached at epoch {epoch}", flush=True)
            break
    with (Path(out_dir) / "history.json").open("w") as f:
        json.dump(history, f, indent=1)
    import shutil
    if (Path(out_dir) / "best_pitch.pt").exists():
        shutil.copyfile(Path(out_dir) / "best_pitch.pt", Path(out_dir) / "best.pt")
    return model, history


def load_model(path, device="cuda"):
    path = Path(path)
    cfg = json.loads((path.parent / "model_config.json").read_text(encoding="utf8"))
    model = build_model(cfg, device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model, cfg
