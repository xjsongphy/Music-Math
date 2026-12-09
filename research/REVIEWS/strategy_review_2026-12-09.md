# Strategy review — 2026-12-09

Read-only audit of `research/` (~22:55). Numbers are cited to files or re-measured from
`runs/tr_hybrid/best.pt`, `runs/grid_tr_pw4/best.pt` and `runs/gen_none/best_pitch.pt` under the frozen
protocol (seed 2026, 3 repeats, 338 test windows, one-shot x0 decode where stated).

**Bottom line.** Two measurement defects (D1, D3) understate reconstruction by ~+0.09 pooled pitch and
~+0.08 macro F1. The generation failure is diagnosed by intervention: `(1+pw)` is a target-dependent
class weight whose fixed point `q ∝ w·p` reproduces the bad density arithmetically.

## Q1 — Why generation is over-dense/short

Probe all-MASK at t=128: `grid_tr_pw4` onset .779 / hold .115 / rest .106 (density 3.11); `tr_hybrid`
.735/.140/.125 (2.94); `gen_none` (pw0, no reweight) .323/.409/.268 (1.29) vs corpus .318/.436/.246.

Class-weighted CE with weight 5 on pitch classes has the fixed point `q(y) ∝ w_y p(y)` → onset .70 /
hold .19 / rest .11, i.e. the measured marginal; duration follows, `1/(1−q_hold) = 0.31` beats vs
observed .297 and corpus .692. The excess is arithmetic. M02 `(T−t−1)/T` compounds it (t=127,128 get
zero weight, so the all-masked input where generation starts is untrained) but is not the main term.

Intervention (done): `gen_none` generates density 1.293–1.314 (corpus 1.271), rest .249–.280 (.246),
duration .637–.666 (.692), repeat .289–.342 (.298) — the reported failure is gone. What remains is
**register**: span 12.3–13.8 vs 9.3, stepwise .63 vs .71.

Isolate in order: (i) the all-MASK marginal probe (one forward pass, separates loss from sampler);
(ii) pw0 vs pw4 with identical seeds (prior vs trajectory); (iii) one group bias on onset/hold/rest
logits fitted on val. Representation, decoder and t-schedule experiments cannot explain a marginal
predictable from the loss.

## Q2 — Highest-leverage reconstruction step (gain per GPU-minute)

Re-measured, hybrid, one-shot, test, pooled over masked sites — pitch/token at
10/25/50/75/90% masking: .421/.699, .396/.673, .339/.627, .282/.546, .207/.482; macro note F1
.280/.308/.271/.222/.161 and micro F1 .369/.355/.313/.263/.204.

1. **Decoding (one-shot argmax)**: +.087 pitch / +.083 macro-F1 at 10% over the arm actually run (D1),
   zero training — the largest lever in the project.
2. **Augmentation beyond transposition** (bar-phase rotation, inversion about the window tonic):
   transpose alone gave +.061; expect +.02–.05 F1, 3 min/run.
3. **Objective hygiene**: pw0 already gives token .752 vs .699 with a calibrated marginal; pw0/pw4
   trade precision (.418 vs .328) against recall (.303 vs .423), micro-F1 .351 vs .369 (<1.5 SEM), so
   pw2 is the natural middle arm.
4. **8-bar context**: halves window count, expect ±.02 — do it for musicality, not reconstruction.
5. **pc+octave / relative pitch / key conditioning** — measured null: octave accuracy .69 already
   exceeds exact .42; key-constrained decoding *hurts* (.369→.306 at 10%); accuracy is equal on diatonic
   and non-diatonic targets (.421 vs .423). Errors are not key violations. Worst ratio of all options.
6. **Larger model** — measured null: val-10% single-step hybrid .426, tr 6×192 .431, tr 8×256 .420,
   TCN .375, all within 1 SEM. Kill.

## Q3 — Fair reconstruction reporting

Primary: **masked-only pooled (micro) note F1** (exact pitch, ±1-grid onset) with precision/recall and
predicted/reference note ratio; secondary: pooled token and pooled exact-pitch accuracy; macro note F1
labelled alongside. Decoder: **one-shot x0 argmax** — pitch .421 vs .321, token .699 vs .583, macro-F1
.280 vs .202 at 10%; at 50% .339/.627/.271 vs .255/.467/.196. Confidence (.316/.695/.274) and greedy
(.320/.694/.276) never beat it. Keep ancestral as a labelled secondary row with temperature.

Do not lead with `pitch_onset_acc` as implemented (D3): a per-window macro with 18% structural zeros at
10% masking, and it rewards prior distortion. Select on val micro-F1 rather than val pitch CE and report
the val→test drop (.417→.351 for pw0; .347→.280 macro for pw4).

## Q4 — Decoder constraint and repair accounting

Corpus facts that forbid the usual repairs: 13.4% of windows (511/3819) begin with HOLD, corpus
`invalid_holds` averages .506/window, and 30.4% of notes are one grid step long.

1. Never repair a leading HOLD: `repair_holds()` (`representation.py:139`) rewrites all orphan HOLDs
   including index 0, damaging 13% of references. Gate on `i>0` and previous ∈ {HOLD, REST, MASK, PAD};
   the new `cmd_generate` repair is fine for generation only.
2. No minimum duration ≥2 grids (it would falsify 30% of real notes). If used, apply it to reference and
   prediction and report reference self-F1 under the same repair as the ceiling.
3. Enforce only legal support: −∞ on PAD/MASK at the final step and outside pitch range [42, 97].
4. Report on identical masks: `F1_raw(model)`, `F1_repaired(model)`, `F1_raw(best baseline)`,
   `Δrepair = F1_repaired − F1_raw`, reference damage `1 − F1(repaired reference)`; count interior
   invalid HOLDs apart from boundary.

## Q5 — Provenance / memorisation

6-gram Jaccard to the nearest train window: held-out test→train .190 (p95 .333, max .500);
transposition-invariant .250 (max .581); generated .026 (max .194), transposed .055 (max .253); no exact
matches. Use a **band**: suspicious only above the held-out p95 (~.33 / .42 transposed); 0/32 exceed it.
The interval/rhythm 6-gram NN reported for `gen_mix` (0.007) matches the held-out band (0.0071) and is
the better statistic to standardise on. The 6-gram Jaccard instead shows the opposite defect: generated
melodies are *less* idiomatic than held-out ones. Add (a) nearest-neighbour artist/song ID per sample
(template collapse), (b) interval-sequence matching after transposition and duration normalisation, (c)
train-vs-val gap with bootstrap over songs.

## Q6 — Next 2 GPU-hours

**E13 decoder+metric re-freeze** (0 train min, ~15 min): pass `mode` through `evaluate.py:94`, add
pooled/micro metrics and the repaired arm, regenerate the split tables. Accept: reproduce
.421/.699/.369 ± .02 at 10%.

**E14 objective 2×2** (pw∈{0,4} × reweight∈{none,m02}, hybrid 4×192, uniform-u t; 4×3.1 min + eval).
Win: pooled micro-F1 ≥ .39 *and* pooled pitch ≥ .40 at test 10%. Kill: nothing beats .369 by 2 SEM (≈.02).

**E15 generation register** (0 train, ~10 min): sample tonic/register from the train distribution, clamp
pitch support to ±7 semitones, 64 samples from `gen_none`. Accept: span ≤10.5, stepwise ≥.68, density
1.2–1.4. Kill: span >12 → needs a register embedding, defer.

Spare ~1 h → E16 augmentation (rotation+inversion). 300 epochs = 3.1 min, so cost is not the constraint;
cap E14 at 4 runs for the 20-run limit.

## Discrepancies

- **D1** `evaluate.py:94` drops `sampler`; `mode="sample"` always runs, so `hybrid_eval_oneshot` is the
  random-reveal ancestral arm and the .256→.344 confidence claim is unreproducible
  (`hybrid_eval_conf` .239/.581 is indistinguishable). AGENTS §8 "val 10% pitch .436" is the t=13 CE
  probe, not a reconstruction metric.
- **D2** `evaluate.aggregate()` takes keys from `rows[0]`, so metrics absent from the first window vanish
  for the whole level (test 0.1 has no pitch_pc/within2/octave/duration MAE).
- **D3** `metrics.token_scores` scores a window lacking that class as 0 (`max(1, …)`): at 10% masking 18%
  of test windows have no masked pitch site, 33% no REST, 7% no HOLD; pooled .421 → reported .322.
  `note_pitch_acc` is likewise a hit indicator (1 iff tp>0), not an accuracy.
- **D4** `invalid_holds` is a count/window (model .406 vs corpus .506) — unusable as a defect rate.
- **D5** The two eval `summary.csv` files disagree on `hidden` (count vs fraction) and columns; neither
  records its checkpoint.
- **D6** At review time `runs/gen_mix` did not exist; it now does (pw0, reweight=mix, top-k 20/40, density
  1.17–1.18), corroborating the diagnosis. `gen_none` best_pitch @214, val pitch CE 2.33 vs tr_hybrid 1.86.
- **D7** Event `verdict.delta_vs_grid = .0726` uses the quoted .20 grid baseline (matched decode: +.0093).
  Its note F1 (.795/.902) counts visible notes and is not comparable to the frozen protocol's .20–.37.
- **D8** "Generation valid/nonempty 100%" is false: `valid_rate = .9375`; both failures are leading
  HOLDs, which are corpus-legal. Note also that `cli.py`/`diffusion.py` changed during this review.
