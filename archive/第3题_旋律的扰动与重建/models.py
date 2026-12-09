"""Three distributions over (pitch or rest, quantized duration) event sequences."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from corpus import REST, MAX_TICKS, logline

PITCHES = REST + 1
MASK_P, PAD_P = PITCHES, PITCHES + 1
MASK_D = MAX_TICKS + 1                # duration 0 is padding
STEPS = 32
METHODS = ("iid", "markov", "diffusion")


def normalized(weights):
    return weights / weights.sum(axis=-1, keepdims=True)


class Counts:
    """Smoothed pitch chain, with event durations conditional on pitch."""
    def __init__(self, mode, marginal, initial, transition, durations):
        self.mode = mode
        self.marginal = marginal
        self.initial = initial
        self.transition = transition
        self.durations = durations

    @staticmethod
    def fit(samples, path):
        freq = np.full(PITCHES, 1e-5)
        starts = np.zeros(PITCHES)
        transitions = np.zeros((PITCHES, PITCHES))
        durations = np.zeros((PITCHES, MAX_TICKS))
        for seq in samples:
            p, d = seq.T
            np.add.at(freq, p, 1)
            starts[p[0]] += 1
            np.add.at(transitions, (p[:-1], p[1:]), 1)
            np.add.at(durations, (p, d.astype(int) - 1), 1)
        marginal = normalized(freq)
        np.savez(path, marginal=marginal, initial=normalized(starts + marginal),
                 transition=normalized(transitions + marginal),
                 durations=normalized(durations + normalized(durations.sum(axis=0) + 1e-5)))

    def restore(self, observed, mask, t, rng):
        result = observed.copy()
        if not mask.any():
            return result
        if self.mode == "iid":
            result[mask, 0] = rng.choice(PITCHES, mask.sum(), p=self.marginal)
        else:
            # Forward filtering + backward sampling conditions on BOTH visible neighbors.
            alpha = np.empty((len(mask), PITCHES))
            for i, missing in enumerate(mask):
                if not missing:
                    alpha[i] = 0
                    alpha[i, observed[i, 0]] = 1
                elif i == 0:
                    alpha[i] = self.initial
                else:
                    alpha[i] = normalized(alpha[i - 1] @ self.transition)
            for i in range(len(mask) - 1, -1, -1):
                if mask[i]:
                    weights = alpha[i]
                    if i + 1 < len(mask):
                        weights = normalized(weights * self.transition[:, result[i + 1, 0]])
                    result[i, 0] = rng.choice(PITCHES, p=weights)
        for i in np.flatnonzero(mask):
            result[i, 1] = 1 + rng.choice(MAX_TICKS, p=self.durations[result[i, 0]])
        return result


class Denoiser(nn.Module):
    def __init__(self, window, width=96):
        super().__init__()
        self.pitches = nn.Embedding(PAD_P + 1, width, padding_idx=PAD_P)
        self.durations = nn.Embedding(MASK_D + 1, width, padding_idx=0)
        self.position = nn.Embedding(window, width)
        self.time = nn.Embedding(STEPS + 1, width)
        layer = nn.TransformerEncoderLayer(width, 4, width * 3, dropout=0.1,
                                           batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.out_pitch = nn.Linear(width, PITCHES)
        self.out_duration = nn.Linear(width, MAX_TICKS)

    def forward(self, pitch, duration, time):
        positions = torch.arange(pitch.shape[1], device=pitch.device)
        emb = self.pitches(pitch) + self.durations(duration) + self.position(positions) + self.time(time)[:, None]
        state = self.encoder(emb, src_key_padding_mask=(pitch == PAD_P))
        return self.out_pitch(state), self.out_duration(state)

    @torch.inference_mode()
    def restore(self, observed, mask, t, rng):
        result = observed.copy()
        missing = mask.copy()
        device = next(self.parameters()).device
        for step in range(t, 0, -1):
            if not missing.any():
                break
            # Under m(t)=t/T, each still-masked site is revealed with probability 1/t.
            reveal = missing & (rng.random(len(missing)) < 1 / step)
            if not reveal.any():
                continue
            x = torch.as_tensor(result, dtype=torch.long, device=device)
            hidden = torch.as_tensor(missing, device=device)
            p = x[:, 0].masked_fill(hidden, MASK_P)
            d = x[:, 1].masked_fill(hidden, MASK_D)
            logits = self(p[None], d[None], torch.tensor([step], device=device))
            for field, head in enumerate(logits):
                probs = head[0].cpu().double().numpy()
                for i in np.flatnonzero(reveal):
                    row = probs[i]
                    result[i, field] = field + rng.choice(len(row), p=normalized(np.exp(row - row.max())))
            missing[reveal] = False
        return result


def collate(sequences):
    width = max(map(len, sequences))
    pitches = torch.full((len(sequences), width), PAD_P)
    durations = torch.zeros_like(pitches)
    for i, seq in enumerate(sequences):
        x = torch.as_tensor(seq.astype(np.int64))
        pitches[i, :len(seq)] = x[:, 0]
        durations[i, :len(seq)] = x[:, 1]
    return pitches, durations


def epoch_loss(model, loader, device, generator, optimizer=None):
    model.train(optimizer is not None)
    total = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for pitches, durations in loader:
            time = torch.randint(1, STEPS + 1, (len(pitches),), generator=generator)
            mask = ((torch.rand(pitches.shape, generator=generator) < time[:, None] / STEPS)
                    & (pitches != PAD_P))
            n = int(mask.sum())
            if not n:
                continue
            p, d, t, m = (x.to(device) for x in (pitches, durations, time, mask))
            a, b = model(p.masked_fill(m, MASK_P), d.masked_fill(m, MASK_D), t)
            loss = F.cross_entropy(a[m], p[m]) + F.cross_entropy(b[m], d[m] - 1)
            if not torch.isfinite(loss).item():
                raise ValueError("non-finite training or validation loss")
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * n
            count += n
    return total / count if count else None


def fit_diffusion(train, val, stage, window, epochs, batch, seed, device):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=batch, shuffle=True, collate_fn=collate, generator=generator)
    valid = DataLoader(val, batch_size=batch, collate_fn=collate)
    model = Denoiser(window).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = math.inf
    with (stage / "learning.jsonl").open("w") as history:
        for epoch in range(1, epochs + 1):
            loss = epoch_loss(model, loader, device, generator, optimizer)
            # Identical corruption across epochs makes checkpoint comparisons meaningful.
            check = epoch_loss(model, valid, device, torch.Generator().manual_seed(seed + 1))
            logline(history, epoch=epoch, train_loss=loss, val_loss=check)
            if loss is None:
                continue
            if check is None or check < best:
                best = check if check is not None else best
                torch.save(model.state_dict(), stage / "diffusion.pt")
    if not (stage / "diffusion.pt").exists():
        raise ValueError("no masked training targets; use more events or epochs")


def load_model(directory, method, device):
    path = Path(directory)
    info = json.loads((path / "config.json").read_text(encoding="utf8"))
    if method not in info["methods"]:
        raise ValueError(f"{method} was not trained in {directory}")
    if method == "diffusion":
        model = Denoiser(info["window"])
        model.load_state_dict(torch.load(path / "diffusion.pt", map_location="cpu", weights_only=True))
        return model.to(device).eval()
    with np.load(path / "counts.npz", allow_pickle=False) as arrays:
        return Counts(method, **{key: arrays[key] for key in arrays.files})

