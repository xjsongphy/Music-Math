# Event-based melody representation + absorbing discrete diffusion (prototype)

Standalone prototype of an **event representation** for monophonic pop melody:
every event is one *onset or rest* plus a duration in 16th-note ticks, instead of
the grid representation (HOLD/REST/pitch token per 16th step) used by
`research/src`.  The question: does re-tokenising melody as events make pitch
easier to recover under absorbing (MASK) diffusion?

Everything here is built from the **same** BiMMuDa 4/4 section transcriptions and
the **same frozen song splits** as `research/data/bimmuda_4_4/songs.csv`.
Nothing under `research/src`, `research/runs` or `research/data` is modified
(the grid checkpoint is read only, in `compare_grid.py`).

## 1. Representation and data

| item | value |
| --- | --- |
| event | `pitch ∈ 0..84` (MIDI 24..108) or `REST=85`; `duration ∈ 1..64` 16th-tick |
| runtime tokens | `MASK=86` (absorbing), `PAD=87` (short final window) |
| window | 64 events, stride 32 events (~35 beats of music per window) |
| sections / songs | 882 / 290 (train 230, val 31, test 27, onerepublic 2 songs) |
| windows | train 1016, val 162, test 105, onerepublic 10 (total 1293) |
| events | 44,808 note events + 7,425 rest events over 143,956 ticks |
| padding | 14.4% of slots (1 padded window per section shorter than 64 events) |

Rests are real events for leading/internal/trailing silence, chunked to
`duration ≤ 64`. Durations in the corpus: 1 (15.2k), 2 (23.2k), 4 (6.0k),
3 (2.4k), 6 (1.8k), then a long tail up to 64 (25 events).

**Round-trip check** (`roundtrip.json`, 200 random windows): decode →
`(start, dur, pitch)` notes → re-encode is **bit-identical for 100%** of windows;
0 invalid/zero-duration events, 0 overlaps in decoded output.  Encoding-side
audit over the whole corpus: 43 notes overlap-trimmed, 33 dropped because they
vanished under trimming, 0 durations capped, 0 out-of-range pitches.

## 2. Model and training

`EventDenoiser` (`event_diffusion.py`): embedding of pitch token + duration +
event position + diffusion time, 4-layer bidirectional Transformer (width 160,
4 heads, dropout 0.1, **1.31M parameters**), two heads: pitch over 86 classes
(85 pitches + REST) and duration over 64 classes.

* forward: `q(x_t = MASK) = t/64`, whole events masked (pitch → MASK, duration → 0)
* loss: `CE_pitch + CE_duration` on masked events only
* reverse: exact absorbing ancestral rule — a still-masked event stays masked
  with probability `(t-1)/t`, otherwise `(pitch, duration)` are drawn jointly
  from the model's `x_0` distribution; `temperature=0` gives the greedy (argmax)
  variant. Observed events are fixed, so the same routine does inpainting and
  unconditional generation.
* AdamW, lr 3e-4 cosine, batch 64, ≤200 epochs, early stop (patience 40):
  best epoch 148, **val loss 3.4151** (pitch CE 2.18, duration CE 1.24);
  seed 2026, repeat 2027 for stability. ~0.2 s/epoch (188 epochs in 0.66 min).
* A 4.85M-parameter / 6-layer variant reached the same val loss (3.430), so the
  smaller model is kept (`runs/exp_a256` is left on disk as that ablation).

## 3. Commands

```sh
cd "D:/大学/大四上/音乐与数学/Music&Math/research/prototypes/event"
PY=../../.venv/Scripts/python.exe      # torch 2.14.1+cu126, RTX 4070 Ti SUPER

$PY event_data.py                      # event_windows.npz/.jsonl, stats.json, roundtrip.json
$PY run_all.py train                   # runs/seed2026 (seed 2026, 200 epochs, patience 40)
$PY run_all.py train --seed 2027       # stability repeat
$PY run_all.py eval                    # reconstruction + 32 generation samples + exports
$PY run_all.py eval --model runs/seed2027
$PY compare_grid.py                    # read-only re-eval of runs/grid_pw4 (level-matched)
$PY run_all.py report                  # merge everything into report.json
```

All randomness is seeded (`2026`; eval masks `2026+repeat`, generation `2027`).

## 4. Reconstruction on the frozen test split (3 repeats)

Masking removes whole events; metrics are over masked events (`±SEM` over
windows). "greedy" = argmax reveal, "sampled" = ancestral draw.

**Exact pitch on masked note events** (105 windows, 27 songs)

| level | event sampled | event greedy | copy-last (event space) | unigram |
| --- | --- | --- | --- | --- |
| 10% | 0.178 ± .014 | **0.273 ± .019** | 0.255 ± .020 | 0.042 |
| 25% | 0.171 ± .009 | 0.265 ± .016 | 0.238 ± .016 | 0.049 |
| 50% | 0.168 ± .009 | 0.263 ± .016 | 0.234 ± .013 | 0.054 |
| 75% | 0.155 ± .008 | 0.260 ± .015 | 0.228 ± .011 | 0.051 |
| 90% | 0.132 ± .006 | 0.235 ± .014 | 0.214 ± .011 | 0.051 |

**Other event metrics (greedy / sampled)**

| level | within-2 semitones | duration acc | joint (pitch+dur) | note F1 |
| --- | --- | --- | --- | --- |
| 10% | 0.510 / 0.386 | 0.571 / 0.423 | 0.165 / 0.075 | 0.821 / 0.796 |
| 25% | 0.523 / 0.392 | 0.580 / 0.431 | 0.159 / 0.078 | 0.596 / 0.586 |
| 50% | 0.516 / 0.400 | 0.581 / 0.429 | 0.170 / 0.083 | 0.415 / 0.457 |
| 75% | 0.520 / 0.391 | 0.577 / 0.423 | 0.163 / 0.075 | 0.293 / 0.350 |
| 90% | 0.487 / 0.348 | 0.561 / 0.398 | 0.143 / 0.054 | 0.204 / 0.255 |

Copy-last reference: within-2 0.618→0.447, duration 0.516→0.456, F1 0.805→0.217.
Second seed (2027) matches the trend: greedy pitch 0.255/0.253/0.243/0.246/0.236,
sampled 0.149/0.165/0.158/0.151/0.133.

**OneRepublic (10 windows, held out entirely)**: greedy pitch
0.289/0.351/0.308/0.302/0.284, sampled 0.143/0.204/0.202/0.165/0.158,
copy-last 0.185/0.187/0.204/0.201/0.199. Same ordering as test.

## 5. Comparison with the grid baseline

Quoted grid numbers (16th-note tokens, `research/src`, 89-way softmax): at 10%
masking `pitch_onset_acc ≈ 0.20`, copy-last ≈ 0.28; `token_acc` by level
0.690/0.735/0.665/0.614/0.496. They do not include grid *pitch* accuracy at the
higher levels, so `compare_grid.py` re-evaluates the existing checkpoint
`research/runs/grid_pw4` on its own 338 test windows with the identical protocol
(same levels, 3 repeats, seed 2026, same decay rule):

| level | grid sampled pitch | grid greedy pitch | grid copy-last | grid greedy token |
| --- | --- | --- | --- | --- |
| 10% | 0.212 | 0.263 | 0.207 | 0.666 |
| 25% | 0.226 | 0.294 | 0.232 | 0.645 |
| 50% | 0.196 | 0.261 | 0.242 | 0.587 |
| 75% | 0.156 | 0.227 | 0.223 | 0.513 |
| 90% | 0.118 | 0.175 | 0.182 | 0.438 |

Decode-matched deltas (event − grid): greedy **+0.009 / −0.029 / +0.001 /
+0.033 / +0.059**, sampled −0.034 / −0.055 / −0.029 / −0.002 / +0.014.

### Verdict

**The event representation does not fix pitch reconstruction at low masking.**
At 10% masking the event model is at parity with the grid model under the same
decoder (+0.009 greedy, −0.034 sampled, both ≈1 SEM) and stays at the level of
the copy-last baseline (0.273 vs 0.255 event-space, quoted grid ~0.28); at 25–50%
the grid model is as good or better. Under the sampling rule used for the quoted
grid numbers, events are *not* better (0.178 vs 0.212).

**What events do buy:** (i) robustness at heavy masking — +0.033 at 75% and
+0.059 at 90% (greedy) — because pitch is a free-standing factor instead of
competing with HOLD/REST; (ii) a separately learned duration factor with 0.56–0.58
exact accuracy at every noise level, which the grid tokenisation cannot report;
(iii) note-level F1 at 10% is the best of all methods (0.821 vs 0.805 copy-last).
The remaining gap to copy-last at 10% shows the bottleneck is the pitch model /
data scale (1.0k training windows, ~47k pitch labels), not the tokenisation.

Caveats: the reference checkpoint's grid token accuracy (0.557 at 10%) is below
the quoted 0.690 of the project's main grid run, so cross-model deltas are
indicative rather than exact; the event test set is 105 windows vs 338 grid
windows; and `±SEM` does not correct for window overlap inside a song.

## 6. Unconditional generation (32 samples of 64 events)

`generation.json`, `samples_generated.npz`, `examples/gen/gen_00..07.{mid,wav,png}`.

| metric | generated | real train windows |
| --- | --- | --- |
| valid / nonempty rate | 1.00 / 1.00 | – |
| notes per window | 52.8 | 46.5 |
| density (notes / 16th step) | 0.434 | 0.360 |
| length | 32.5 beats | 35.5 beats |
| rest-token fraction | 0.176 | 0.148 |
| mean / median duration (ticks) | 2.05 / 1.47 | 2.38 / 1.88 |
| pitch span (semitones) | 15.6 | 11.1 |
| mean abs interval | 3.54 | 2.00 |
| stepwise ratio (≤2 st) | 0.473 | 0.722 |
| repeat ratio | 0.217 | 0.331 |
| 4-gram repetition | 0.056 | – |
| nearest train 6-gram Jaccard | 0.016 | – |

Samples are valid and not copied from training windows, but they are too
dense/leapy compared with real melodies (larger intervals, fewer steps and
repeats) — expected for a 1.3M-parameter model on 1k windows trained for 148
epochs. Exports use `research/src/render.py` (`write_midi`, `write_wav`,
`write_pianoroll` on the grid view of the decoded events).

## 7. Files, known issues

* `event_data.py` – encoding/decoding, windowing, round-trip audit, dataset build.
* `event_diffusion.py` – model, corruption, training loop, ancestral sampler.
* `event_eval.py` – metrics, copy-last/unigram baselines, generation stats, export.
* `run_all.py` – CLI (`build/train/eval/report/gen/all`).
* `compare_grid.py` – read-only level-matched grid reference.
* `event_windows.npz|jsonl`, `stats.json`, `roundtrip.json`, `detail.jsonl`,
  `generation.json`, `grid_reference.json`, `report.json`, `runs/seed2026`,
  `runs/seed2027`, `runs/exp_a256`, `examples/gen/`.

Issues found and recorded:

1. `research/src/diffusion.py` currently declares `STEPS = 128` while the saved
   grid checkpoints use 64; `compare_grid.py` sets the module constant locally
   (matching `model_config.json`) instead of touching the source.
2. `research/runs/eval_smoke/summary.csv` has a one-column shift, so only the
   JSON was used as reference there.
3. The grid numbers quoted above come from the main project run; the only grid
   checkpoint left in `runs/` reproduces the 10% pitch level (~0.21) but not its
   token accuracy (0.557 vs 0.690), so all cross-representation deltas are also
   given decode-matched against that checkpoint.
4. The fully masked prior is weak (`t = 64`: the model predicts REST for 100% of
   events), which costs the first reverse steps; greedy damage is limited because
   only ~1/64 of the events are revealed per step.
