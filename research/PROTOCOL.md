# FROZEN PROTOCOL v1 — 2026-12-09

Changes to this file require a new version and re-running the baseline. Old results are never overwritten.

## Data (D01 BiMMuDa only)
- Source: `https://github.com/madelinehamilton/BiMMuDa`, commit `d9b2222f723432ab1b6474cf059d9c9c1e1f73fe` (last commit 2026-03-31), cloned 2026-12-09.
- Article CC BY 4.0; repo has no LICENSE file. Used privately for coursework; do not redistribute scores/audio-derived material.
- Unit: section-level human melody transcriptions `<year>_<pos>_<k>.mid`; `_full.mid` excluded (duplicates sections).
- 4/4 sections only (1,004 of 1,153 melody IDs; other meters excluded and counted in `stats.json`).
- Melody is monophonic; sub-grid release gaps (<1/16) are merged to the next onset; no chords.
- Grid: 4 steps per quarter note (16th), windows 16 beats = 64 steps, stride 8 beats. Sections shorter than half a window are dropped.
- Song-level artist-disjoint split by SHA-256 artist bucket: train / val / test / onerepublic. **All OneRepublic-related songs (Apologize 2008_05, Counting Stars 2014_05) are excluded from train/val/model selection.**
- Frozen manifest: `data/bimmuda_4_4/{windows.npz,windows.jsonl,songs.csv,stats.json}`; counts: train 2,996 / val 458 / test 338 / onerepublic 27 windows; 230/31/27/2 songs.
- **Only this dataset is used.** No additional songs or sources are added. Transposition (±semitones) is used ONLY as a training-time augmentation and is disabled for val/test.

## Representation (v1 baseline)
Tokens uint8: 0 HOLD, 1 REST, 2 PAD, 3 MASK, 4..88 = MIDI 24..108 onset.
Round-trip is exact (`reencode_equal=1.0` on 8 random windows; 0 invalid HOLDs).

## Diffusion
- Absorbing (mask) D3PM, linear schedule: cumulative mask probability t/T, T=128.
- Reverse: for a still-masked site, stay masked w.p. (t-1)/t, else sample from the model's x0 softmax (exact ancestral posterior for absorbing kernels). Optional greedy variant reported separately.
- Objective: CE on masked positions, weighted by (T-t-1)/T (M02) and by pitch-token weight (1+pw). Models trained with pw∈{0,2,4,16}.
- Networks compared: bidirectional Transformer, dilated TCN (FiLM time), Conv+Transformer hybrid; widths/layers recorded per run.
- Checkpoint selection: mean of fixed-corruption validation CE at t=0.1T and 0.5T (not test, not OneRepublic).

## Evaluation (reconstruction)
- Splits: val, test, onerepublic. Masking levels 10/25/50/75/90% of tokens, 3 repeats, shared masks across methods.
- Methods: identity (fill REST), unigram iid, first-order Markov, diffusion (sampled), diffusion-greedy reported separately.
- Metrics: masked-token accuracy overall / pitch-onset / REST / HOLD; note-level precision/recall/F1 (onset tolerance 1 grid, pitch exact), note pitch accuracy, duration MAE, contour accuracy; invalid HOLDs; realized mask fraction.
- Examples exported at 50%: original / noisy (REST preview) / prediction, MIDI+WAV+PNG.
- No test/OneRepublic result is used for model selection.

## Generation
- 32 fixed seeds, 64 tokens (4 bars), T=128, from all-MASK, temperature 1.0 and greedy variants.
- Metrics: valid/nonempty rate, note density, pitch range, stepwise ratio, mean |interval|, n-gram repetition, nearest-train Jaccard (6-gram), exact train match, key estimate.
- Degenerate references: random unigram, constant MIDI 60, all REST, repeated motif.
- Exports: 16 MIDI/WAV/PNG with an index CSV under one fixed timbre (BPM 110, program 0).

## Known limitations
- Token-level masking includes HOLD positions whose pitch is ambiguous by construction; exact-pitch accuracy is therefore a conservative score.
- Note metrics currently cover the whole window (visible + masked); token metrics are masked-only.
- Timing is quantized to 16ths; triplets/grace notes are approximated.
- Subjective listenability is not claimed; only symbolic statistics and files are reported.

---

## v1.1 addendum — 2026-12-09 (after architecture + sampler diagnostics)
- Note-level metrics are **masked-only** (target notes whose onset token is hidden; predicted notes at hidden slots). Visible copied notes no longer inflate identity.
- Removed tautological `note_pitch_acc` (a note match already requires equal pitch).
- Reconstruction samplers reported separately:
  - `oneshot`: single x0 argmax prediction at t=round(level·T) — primary reconstruction number (all reverse steps collapsed).
  - `confidence`: MaskGIT-style confidence reveal — iterative variant.
  - `sample`: exact absorbing ancestral with random reveal — historically the lowest; kept for transparency.
- Loss reweight modes: `m02` (T-t-1)/T for reconstruction, `none` for generation, `mix` = 0.5+0.5·m02.
- Best architecture so far: Hybrid (3 dilated conv blocks + 4-layer Transformer, d=192), T=128, transpose augmentation, pw4, pitch-CE checkpoint.
- **Full test (338 windows, 3 repeats, one-shot)**: diffusion pitch@10% 0.239 / token 0.590; Markov pitch 0.038 / token 0.467; identity pitch 0.
- **OneRepublic (27 windows)**: pitch@10% 0.199 / token 0.589; @25% pitch 0.330; @50% 0.228.
- Generation uses a separate checkpoint (`best_token.pt`) and, when needed, a separately trained non-reweighted model.
- Old `第3题_旋律的扰动与重建/` archived (not deleted) to `archive/`; new framework is authoritative for pop research.

---

## v1.2 data boundary fix — 2026-12-09
- 14% of v1 windows began with HOLD because a note sustained across the window boundary; the onset lay before the window. These HOLDs were decoded as invalid and distorted real-data stats.
- v2 (`data/bimmuda_4_4_v2`, `data/bimmuda_4_4_s4_v2`): leading HOLD run of each window is replaced by REST; 511 windows affected (stride 8). Audit field `leading_holds_trimmed`.
- v1 results are retained. New models will be trained on v2 and compared on v2 test windows; do not mix v1/v2 numbers.

---

## v1.3 evaluation correction — 2026-12-09 (critical)
- Bug: `run_reconstruction` did not pass `mode=sampler`, so `--sampler oneshot` silently ran random-reveal ancestral sampling.
- Bug: metrics were macro-averaged per window with missing classes scored as 0; 18% of test windows have no masked pitch site at 10%, deflating pitch.
- Fix: pass sampler; token/note metrics return counts; evaluator reports **pooled/micro** accuracy and F1 plus macro variants; missing denominators are None, not 0; invalid HOLD rate and hidden fraction reported.
- Corrected test 10% hybrid: pitch 0.421, token 0.699, note F1 0.369 (was 0.239/0.591/0.201).
- All new tables use `runs/hybrid_eval_fixed/summary.csv`; older per-window CSVs are retained but not authoritative.

## v1.4 generation policy — 2026-12-09
- Reconstruction and generation use different checkpoints/objectives: `m02`+pw4 for reconstruction; `mix` reweight + pw0 for generation (`runs/gen_mix`).
- Generation: 32 fixed seeds, T=128, 64 tokens, sample mode, temperature 1.0, top-k ∈ {20,40} (both exported).
- Invalid HOLDs are repaired to REST **after** sampling; repair count reported. All exported WAV/MIDI use repaired tokens.
- Hyperparameters chosen by distance to real training moments (density, rest fraction, span, stepwise ratio, mean interval, repeat) plus diversity constraints (NN Jaccard, no exact matches), not by listening or by picking the best-looking sample.
- Memory checks: exact train match, token 6-gram NN, transposition/rhythm interval 6-gram NN vs held-out real baseline.

---

## v2.0 long-sequence phase — 2026-12-11
- Data: complete `_full.mid` songs only, contiguous windows; no cross-song splicing. Song-level artist-disjoint split inherited from `data/bimmuda_4_4/songs.csv`.
- Windows: 64/128/256/512/1024 tokens, stride = L/2; leading HOLD trimmed to REST; min 8 onsets. Stats in each `data/bimmuda_long_*/stats.json`:
  - 64: 8271/1056/861/92; 128: 4514/594/486/49; 256: 2364/312/252/25; 512: 1169/153/125/12; 1024: 484/59/49/5 (train/val/test/OneRepublic windows).
- Model: same hybrid Conv+Transformer, T=128, position embedding extended to max_len=1024. Direct 1024 training first; progressive (256→512→1024) as fallback.
- Generation: 1024 tokens at BPM 120 = 128 s (≈2:08); 10+ seeds; repair dangling HOLDs.
- Long analysis: bar (16-token) chroma+rhythm+interval features, cosine self-similarity, lag profile (4/8/16/32 bars), high-similarity ratio, exact repeated musical bars (silence excluded), key stability per 8-bar chunk, quarter-wise local stats.
- Reconstruction: one-shot x0 primary; token/pitch/note metrics overall and by quarter position; test/OneRepublic.
- Logging: `history.json` is canonical; stdout `.log` is transient and deduplicated (see LOGGING.md).
