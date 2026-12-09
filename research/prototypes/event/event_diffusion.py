"""Absorbing (MASK) discrete diffusion over event sequences.

Forward (linear absorbing schedule, T=64):
    q(x_t = MASK | x_0) = t / T
Reverse (exact ancestral posterior for the linear schedule):
    a still-masked event stays masked with probability (t-1)/t and is otherwise
    revealed by one joint draw from the model's x_0 distribution, i.e.
    (pitch, duration) are sampled together from the two softmax heads.

The denoiser is a small bidirectional Transformer over 64 events; the input
embedding sums pitch token, duration, position and diffusion-time embeddings.
Heads: pitch over 86 classes (85 pitches + REST) and duration over 64 classes
(1..64 sixteenth-note ticks).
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

from event_data import MAX_DUR, MASK, N_OUT, PAD, VOCAB_IN, WINDOW

STEPS = 64


def _generator(device, seed=None):
    if device.type == "cuda":
        g = torch.Generator(device=device)
    else:
        g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)
    return g


def load_arrays(path):
    data = np.load(Path(path) / "event_windows.npz")
    return dict(pitch=data["pitch"], dur=data["dur"], n_events=data["n_events"])


class EventDenoiser(nn.Module):
    def __init__(self, width=160, layers=4, heads=4, dropout=0.1, max_len=WINDOW):
        super().__init__()
        self.pitch = nn.Embedding(VOCAB_IN, width)          # 0..85 pitch/REST, 86 MASK, 87 PAD
        self.dur = nn.Embedding(MAX_DUR + 1, width)         # 0 = pad / hidden
        self.pos = nn.Embedding(max_len, width)
        self.time = nn.Embedding(STEPS + 1, width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm_p = nn.LayerNorm(width)
        self.norm_d = nn.LayerNorm(width)
        self.head_p = nn.Linear(width, N_OUT, bias=False)
        self.head_d = nn.Linear(width, MAX_DUR, bias=False)

    def forward(self, pitch, dur, t):
        b, n = pitch.shape
        pos = torch.arange(n, device=pitch.device)
        emb = self.pitch(pitch) + self.dur(dur) + self.pos(pos)[None] + self.time(t)[:, None]
        hidden = self.encoder(emb, src_key_padding_mask=(pitch == PAD))
        return self.head_p(self.norm_p(hidden)), self.head_d(self.norm_d(hidden))


def corrupt(pitch, dur, t, generator=None):
    """Sample x_t given x_0 and integer times t in 1..STEPS (mask whole events)."""
    if generator is None:
        generator = _generator(pitch.device)
    prob = t.float() / STEPS
    draw = torch.rand(pitch.shape, generator=generator, device=pitch.device)
    hide = (draw < prob[:, None]) & (pitch != PAD)
    return pitch.masked_fill(hide, MASK), dur.masked_fill(hide, 0), hide


def _loss(logits_p, logits_d, pitch, dur, hide):
    lp = F.cross_entropy(logits_p[hide], pitch[hide])
    ld = F.cross_entropy(logits_d[hide], dur[hide] - 1)   # 1..64 -> 0..63
    return lp + ld, lp, ld


def _logits_at(model, pitch, dur, step):
    t = torch.full((len(pitch),), step, dtype=torch.long, device=pitch.device)
    return model(pitch, dur, t)


def train_model(train, val, out_dir, epochs=150, batch=64, lr=3e-4, seed=2026, width=160,
                layers=4, dropout=0.1, patience=30, device="cuda", log_every=1):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    tp = torch.as_tensor(train["pitch"], dtype=torch.long, device=dev)
    td = torch.as_tensor(train["dur"], dtype=torch.long, device=dev)
    vp = torch.as_tensor(val["pitch"], dtype=torch.long, device=dev)
    vd = torch.as_tensor(val["dur"], dtype=torch.long, device=dev)

    model = EventDenoiser(width=width, layers=layers, dropout=dropout).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    gen = _generator(dev, seed)
    best, stale, history = math.inf, 0, []
    started = time.time()
    n = len(tp)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        total = count = 0
        for begin in range(0, n, batch):
            idx = perm[begin:begin + batch]
            p, d = tp[idx], td[idx]
            t = torch.randint(1, STEPS + 1, (len(p),), generator=gen, device=dev)
            np_, nd, hide = corrupt(p, d, t, gen)
            logits_p, logits_d = model(np_, nd, t)
            loss, _, _ = _loss(logits_p, logits_d, p, d, hide)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * int(hide.sum())
            count += int(hide.sum())
        sched.step()
        # deterministic validation corruption (same masks every epoch)
        model.eval()
        vgen = _generator(dev, seed + 999)
        vtotal = vcount = 0
        vpitch = vdur = 0.0
        with torch.inference_mode():
            for begin in range(0, len(vp), 256):
                p, d = vp[begin:begin + 256], vd[begin:begin + 256]
                t = torch.randint(1, STEPS + 1, (len(p),), generator=vgen, device=dev)
                np_, nd, hide = corrupt(p, d, t, vgen)
                logits_p, logits_d = model(np_, nd, t)
                loss, lp, ld = _loss(logits_p, logits_d, p, d, hide)
                vtotal += float(loss) * int(hide.sum())
                vpitch += float(lp) * int(hide.sum())
                vdur += float(ld) * int(hide.sum())
                vcount += int(hide.sum())
        val_loss = vtotal / max(vcount, 1)
        record = dict(epoch=epoch, train_loss=total / max(count, 1), val_loss=val_loss,
                      val_pitch_ce=vpitch / max(vcount, 1), val_dur_ce=vdur / max(vcount, 1),
                      lr=sched.get_last_lr()[0], minutes=round((time.time() - started) / 60, 2))
        history.append(record)
        if epoch % log_every == 0:
            print(json.dumps(record), flush=True)
        if val_loss < best - 1e-4:
            best, stale = val_loss, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
            (out_dir / "model_config.json").write_text(json.dumps(dict(
                width=width, layers=layers, dropout=dropout, steps=STEPS, vocab_in=VOCAB_IN,
                n_out=N_OUT, max_dur=MAX_DUR, window=WINDOW, n_params=n_params,
                epoch=epoch, val_loss=val_loss)), encoding="utf8")
        else:
            stale += 1
            if stale >= patience:
                print(f"early stop: no val improvement for {patience} epochs", flush=True)
                break
    (out_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf8")
    (out_dir / "train_config.json").write_text(json.dumps(dict(
        seed=seed, epochs=epochs, batch=batch, lr=lr, width=width, layers=layers,
        dropout=dropout, patience=patience, device=str(device), params=n_params,
        train_windows=int(n), val_windows=int(len(vp)), best_val_loss=best,
        epochs_run=len(history), minutes=round((time.time() - started) / 60, 2)),
        indent=2), encoding="utf8")
    return model, history


def load_model(run_dir, device="cuda"):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "model_config.json").read_text(encoding="utf8"))
    model = EventDenoiser(width=cfg["width"], layers=cfg["layers"],
                          dropout=cfg.get("dropout", 0.1), max_len=cfg.get("window", WINDOW))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    model.eval().to(device)
    return model, cfg


@torch.inference_mode()
def sample_events(model, pitch0=None, dur0=None, hidden=None, start_time=STEPS,
                  temperature=1.0, generator=None, device="cuda", max_batch=128):
    """Reverse ancestral sampling with the exact absorbing posterior.

    ``pitch0``/``dur0`` (int arrays, possibly padded with PAD) give the observed
    context and ``hidden`` (bool, True = reconstruct) the events to inpaint.
    Without arguments a fully masked batch of one 64-event melody is generated.
    Returns (pitch uint8[B, W], dur uint8[B, W]).
    """
    dev = torch.device(device)
    if pitch0 is None:
        pitch = torch.full((1, WINDOW), MASK, dtype=torch.long, device=dev)
        dur = torch.zeros((1, WINDOW), dtype=torch.long, device=dev)
        missing = torch.ones((1, WINDOW), dtype=torch.bool, device=dev)
    else:
        pitch = torch.as_tensor(pitch0, dtype=torch.long, device=dev)
        dur = torch.as_tensor(dur0, dtype=torch.long, device=dev)
        missing = torch.as_tensor(hidden, dtype=torch.bool, device=dev).clone()
        pitch = pitch.masked_fill(missing, MASK)
        dur = dur.masked_fill(missing, 0)
        missing &= pitch != PAD
    out_p, out_d = [], []
    for begin in range(0, len(pitch), max_batch):
        p = pitch[begin:begin + max_batch].clone()
        d = dur[begin:begin + max_batch].clone()
        miss = missing[begin:begin + max_batch].clone()
        for step in range(int(start_time), 0, -1):
            if not miss.any():
                break
            logits_p, logits_d = _logits_at(model, p, d, step)
            if temperature <= 0:                      # deterministic (argmax) reveal
                pick_p = logits_p.argmax(-1)
                pick_d = logits_d.argmax(-1) + 1
                probs_p = probs_d = None
            else:
                probs_p = torch.softmax(logits_p / temperature, dim=-1)
                probs_d = torch.softmax(logits_d / temperature, dim=-1)
                pick_p = torch.multinomial(probs_p.reshape(-1, N_OUT), 1,
                                           generator=generator).reshape(p.shape)
                pick_d = torch.multinomial(probs_d.reshape(-1, MAX_DUR), 1,
                                           generator=generator).reshape(d.shape) + 1
            draw = torch.rand(miss.shape, generator=generator, device=p.device)
            reveal = miss & (draw < 1.0 / step)
            if reveal.any():
                p[reveal] = pick_p[reveal]
                d[reveal] = pick_d[reveal]
                miss[reveal] = False
        out_p.append(p.cpu().numpy().astype(np.uint8))
        out_d.append(d.cpu().numpy().astype(np.uint8))
    return np.concatenate(out_p), np.concatenate(out_d)
