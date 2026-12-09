"""Documented self-test entry: discrete diffusion math + representation round-trip.

Run: .venv/Scripts/python.exe src/selftest.py
"""
from __future__ import annotations

import numpy as np
import torch

from diffusion import STEPS, corrupt
from representation import (GRID, HOLD, MASK, PAD, REST, Note, notes_to_tokens,
                            repair_holds, tokens_to_notes)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("ok:", msg)


def test_forward():
    T, K = 8, 5
    q = []
    abar = 1.0
    for t in range(1, T + 1):
        beta = 1.0 / (T - t + 1)
        Q = (1 - beta) * np.eye(K)
        Q[:, 4] += beta                      # absorbing column
        Q[4] = 0; Q[4, 4] = 1                # absorbing row stays
        check(np.allclose(Q.sum(1), 1), f"Q_{t} rows normalized")
        abar *= (1 - beta)
        q.append(Q)
    check(abs(abar - 0.0) < 1e-12, "cumulative alpha_bar_T = 0")
    # closed form alpha_bar_t = (T-t)/T
    for t in range(T):
        prod = np.prod([1 - 1 / (T - s + 1) for s in range(1, t + 1)])
        check(abs(prod - (T - t) / T) < 1e-12, f"closed-form alpha_bar_{t}")


def test_posterior():
    T = 16
    for t in range(1, T + 1):
        stay = ((t - 1) / T) / (t / T)
        reveal = 1.0 - stay
        check(abs(stay - (t - 1) / t) < 1e-12 and abs(reveal - 1 / t) < 1e-12,
              f"posterior stay/reveal at t={t}")


def test_corrupt():
    rng = torch.Generator().manual_seed(0)
    x = torch.randint(4, 80, (2000, 64))  # avoid PAD=2
    for t in (1, 8, 32, 64, 127):
        noisy, hide = corrupt(x, torch.full((len(x),), t), rng)
        frac = float(hide.float().mean())
        check(abs(frac - t / STEPS) < 0.01, f"empirical mask fraction t={t}")
        check(bool((noisy[hide] == MASK).all()), f"masked sites are MASK t={t}")


def test_representation():
    notes = [Note(0.0, 1.0, 60), Note(1.0, 1.0, 60), Note(2.0, 2.0, 64), Note(5.0, 0.5, 62)]
    tok = notes_to_tokens(notes, 8.0)
    back, invalid = tokens_to_notes(tok)
    check(invalid == 0, "no invalid HOLD in clean encode")
    check(len(back) == 4 and [n.pitch for n in back] == [60, 60, 64, 62],
          "pitches round-trip")
    check(abs(back[2].duration - 2.0) < 1e-9, "duration round-trip")
    tok2 = notes_to_tokens(back, 8.0)
    check(np.array_equal(tok2, tok), "re-encode is bit-identical")
    # repair a dangling HOLD
    bad = np.array([HOLD, HOLD, 64, REST, PAD], dtype=np.uint8)
    fixed, n = repair_holds(bad)
    check(n == 2 and fixed[0] == REST and fixed[1] == REST, "dangling HOLDs repaired")
    # all-rest decode is empty, valid
    empty, inv = tokens_to_notes(np.full(64, REST, dtype=np.uint8))
    check(not empty and inv == 0, "all-rest decodes empty without invalid HOLD")


if __name__ == "__main__":
    test_forward()
    test_posterior()
    test_corrupt()
    test_representation()
    print("ALL SELF-TESTS PASSED")
