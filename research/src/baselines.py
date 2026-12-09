"""Cheap non-diffusion references: identity, unigram iid, first-order Markov."""
from __future__ import annotations

import numpy as np

from representation import HOLD, MASK, PAD, REST, VOCAB


class Identity:
    name = "identity"

    def restore(self, observed, hidden, rng=None):
        out = observed.copy()
        out[hidden] = REST
        return out


class Unigram:
    name = "iid"

    def __init__(self, windows):
        counts = np.ones(VOCAB)
        for w in windows:
            counts += np.bincount(w, minlength=VOCAB)
        self.prob = counts / counts.sum()

    def restore(self, observed, hidden, rng=None):
        rng = rng or np.random.default_rng(0)
        out = observed.copy()
        out[hidden] = rng.choice(VOCAB, int(hidden.sum()), p=self.prob)
        return out


class Markov:
    """First-order chain with Laplace smoothing; starts from the unigram marginal."""
    name = "markov"

    def __init__(self, windows):
        counts = np.ones((VOCAB, VOCAB))
        starts = np.ones(VOCAB)
        for w in windows:
            counts[np.arange(len(w) - 1), w[:-1]] += 0  # placeholder to keep shape
            for a, b in zip(w[:-1], w[1:]):
                counts[a, b] += 1
            starts[w[0]] += 1
        self.trans = counts / counts.sum(axis=1, keepdims=True)
        self.start = starts / starts.sum()

    def restore(self, observed, hidden, rng=None):
        rng = rng or np.random.default_rng(0)
        out = observed.copy()
        n = len(out)
        # forward filter over observed tokens, then sample backwards
        alpha = np.zeros((n, VOCAB))
        for i in range(n):
            if hidden[i]:
                alpha[i] = self.start if i == 0 else alpha[i - 1] @ self.trans
            else:
                alpha[i] = 0.0
                alpha[i, observed[i]] = 1.0
            s = alpha[i].sum()
            alpha[i] /= s if s else 1.0
        for i in range(n - 1, -1, -1):
            if not hidden[i]:
                continue
            weights = alpha[i].copy()
            if i + 1 < n:
                weights *= self.trans[:, out[i + 1]]
            weights /= weights.sum()
            out[i] = rng.choice(VOCAB, p=weights)
        return out


def fit_all(train_windows):
    return [Identity(), Unigram(train_windows), Markov(train_windows)]
