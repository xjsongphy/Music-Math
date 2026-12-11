# Hypotheses and decisions (rolling)

Format: H-id [status] hypothesis → experiment → evidence → decision.

## H1 [partial] Data domain/quality is adequate but small
- BiMMuDa 4/4: 882 usable sections → 3,819 windows (2,996 train). Range MIDI 42–97; 20.3 notes/window; HOLD 43.6%, REST 24.6%, onset 31.8%.
- Audit: 113 sections <4 notes, 149 non-4/4, 19 missing metadata, 44 sparse windows.
- Decision: keep BiMMuDa only (user constraint). No extra songs.

## H2 [rejected for low noise] Event-level representation fixes pitch
- Prototype (`prototypes/event/`): 1,293 event windows; 100% round-trip; absorbing diffusion with pitch+duration heads.
- Test exact pitch (greedy): event 0.273 @10%, 0.263 @50%, 0.235 @90% vs grid 0.263/0.261/0.175 (re-eval of grid_pw4).
- Decision: no low-noise benefit; event helps only heavy masking and duration factorization. Grid remains primary, event kept as comparison.

## H3 [kept] Noise/loss schedule matters more than kernel
- Linear absorbing with T=64 and uniform-t CE: val pitch @10% = 0.20.
- M02-style loss reweighting (T-t-1)/T + T=128: val pitch @10% = 0.287 (pw0), 0.375 (pw4), top-3 0.673.
- Decision: keep reweighting; T=128; pitch weight is a Pareto knob.

## H4 [supported] Underfitting, not overfitting
- Train vs val pitch @10%: 0.354 vs 0.287 (pw0); 0.354 vs 0.375 for pw4 at t=2. Gap small; both low.
- Single-batch (32 windows) 400-epoch overfit: train loss 0.686 but pitch @10% only 0.281 → optimization/representation bottleneck, not memorization.
- Decision: test capacity + augmentation + architectures.

## H5 [kept] Sampling strategy changes scores
- Same pw4 checkpoint: sampled 0.235 / temp 0.2 0.296 / greedy 0.311 / one-shot argmax 0.291 @10%.
- Decision: report sampled as primary, greedy separately; do not tune test on sampler choice.

## H6 [open] Longer/shorter context and meter coverage
- All windows are 16 beats. 12/8, 6/8, 3/4 sections (149) excluded.
- Next: test 8-bar/128-step windows and include compound meters with a beat grid, if budget allows.

## H7 [open] Augmentation and architecture
- Training-only transposition (±2,±5,±7,±12 st): pitch @10% 0.375 → 0.436 (pw4, Transformer 6×192).
- Architecture comparison running: Transformer 8×256, TCN 6×192, hybrid 4×192; all with transpose+pw4.
- Decision pending measured pitch/token trade-off.

## H8 [open] Objective trade-off
- pw0: token 0.743 / pitch 0.287 @10%; pw4: token 0.685 / pitch 0.375; pw16: token ~0.62 / pitch 0.45 (val, T=64 run).
- Decision: keep pw0 for generation/token quality, pw4 as reconstruction-pitch model; report both. No single winner claimed.

## H9 [rejected] Boundary HOLD trimming improves reconstruction
- v2 trims leading HOLD (511 windows) to REST; all splits have 0 invalid HOLDs.
- v2 model vs v1 model evaluated on v2 test (one-shot, 3 repeats):
  - 10%: pitch 0.420 vs 0.423, token 0.696 vs 0.700, F1 0.367 vs 0.372
  - 50%: 0.343 vs 0.342, token 0.625 vs 0.625, F1 0.318 vs 0.316
  - 90%: 0.203 vs 0.203, token 0.483 vs 0.479, F1 0.204 vs 0.202
- Decision: no material gain; keep v1 for final results. v2 retained as an audit artifact.

## H10 [open] Direct 1024-token training learns usable long-range structure
- Data has 484 train windows / 187 songs; direct model may underfit or over-repeat.
- Predict: val pitch CE improves, but generated self-similarity may collapse to loops; compare lag profile and high-sim ratio to real test.
- Kill criterion: if 10-sample pitch/density is far from real and lag16/lag32 exceed real with no phrase variation, switch to progressive or segmented generation.

## H11 [confirmed] Progressive 512→1024 beats direct 1024 at lower cost
- Init 1024 model from the 512 checkpoint (pos rows copied for 0–511), 150 epochs at lr 1.5e-4.
- val 10% pitch .701 vs direct .676; test 10% pitch .755 / token .887 / F1 .696 / struct .978 (direct .715/.870/.653/.974).
- 50%: .531 vs .519; 90%: .272 vs .266. No test-based selection: progressive also wins on validation.
- Decision: use `runs/long_prog_1024` as the reconstruction checkpoint; keep direct run as comparison.

## H12 [open] Real long-range structure is partly recoverable under masking
- Evaluate 1024 test windows at 10–90% masking; compare pitch accuracy by quarter and structure metrics of reconstructions.
- Distinguish local note recovery from structure recovery.

## H13 [confirmed for short; probing long] Reconstruction objective is unsuitable for unconditional generation
- Probe: `long_rec_1024` best_pitch at 1024 all-MASK -> density 3.68, rest 0.024, span 38, offdiag 0.778, high-sim 0.211, key share 1.0.
- Real 1024 test: density 0.80, rest 0.377, span 18.3, offdiag 0.273, high-sim 0.032.
- Decision: train a separate long generation model with reweight=mix, pw0, same architecture; keep rec model for reconstruction.

## H12 [confirmed, nuanced] Long-range structure is partly recoverable; exact repetition is not
- Progressive 1024 (best model) test 3 repeats: pitch .750/.681/.542/.386/.270 at 10/25/50/75/90%; token .886/.851/.782/.679/.550; note F1 .692/.621/.489/.348/.241.
- Structure vs reference: self-sim corr .977/.932/.830/.656/.386; exact duplicate-bar ratio .386/.274/.126/.057/.093 vs target .465.
- OneRepublic: pitch .864/.753/.648/.426/.276; token .906/.844/.777/.650/.522; F1 .803/.686/.581/.379/.249; struct .988/.935/.822/.626/.367.
- The model recovers similarity geometry and improves with progressive training, but **under-reproduces exact repeated bars**.
- Decision: report local note recovery and structure recovery separately; don't claim exact long-term repetition recovery.

## H14 [open] Loop Transformer improves depth per parameter on small long-melody data
- 2-layer core reused 3–4 times with loop embeddings; params ~<1M, effective depth 6–8.
- Predict: better long-range than 4-layer baseline at equal/lower params; test val pitch CE + structure.
- Kill: no val gain after matched wall-clock.

## H15 [open] Local/global sparse attention is better suited to 1024-token melody
- Local windows (e.g., 128) + global summary tokens; lower attention cost, stronger locality.
- Risk: loses long-range; compare lag16/32 and structure correlation.

## H16 [open] Small MoE is viable with 484 windows
- 2–4 experts, top-1/top-2, small d; params increase; data may be insufficient.
- Predict overfitting/no gain; record as negative if so.

## H17 [confirmed] Direct 1024 generation: local quality good, exact motif repetition absent
- 10 healthy seeds: density .783 vs real .939; span 19.4 vs 17.7; offdiag .316 vs .283; lag16 .315 vs .308; high-sim .012 vs .034.
- Exact duplicate ratio .066 vs real .465; motif4 rep 0 vs .275.
- Motif-conditioned ABAB injection failed (nonempty 70%, offdiag .054, motif4 .04) due silent motifs/inpainting collapse.
- Decision: report direct generation as the learned result; do not claim long-range repetition recovery. Structure-conditioned variant is a negative result.

## H14 [rejected] Loop Transformer on 484 windows
- Loop d192 core2×4, 80 epochs: val pitch CE ~2.59 at 10% vs baseline ~1.0; no recovery.
- Param-matched Transformer d192 L2 control, 80 epochs: val pitch CE 2.82; test 10% pitch .136/token .401/F1 .112 (50% .156/.377; 90% .152/.350).
- Decision: reject both; the 4-layer Hybrid (test 10% .715/.870/.653) remains best. Depth, not looping, matters at this scale.

## H15 [revised, rejected] Sparse per-bar summaries
- Original SparseDenoiser had only 8 chunk summaries for 1024 tokens; survey (Museformer) argues for 64 per-bar summaries and lag links.
- Revised implementation: local window 128 + 64 per-bar summaries (d192 L3); E041, 80 epochs.
- Result: val pitch CE 2.34; test 10% pitch .231/token .593/F1 .197; 50% .205/.575/.189; 90% .209/.496/.172; structure corr .937/.665/.391. Still far below the global 4-layer Hybrid.
- Decision: reject; sparse locality loses long-range note accuracy even when structure correlation looks high.

## H16 [pending/negative expected] Small MoE
- Survey: MoE advantage grows with scale; 484 windows far below that regime; current MoE computes all experts and has no load-balance loss.
- Decision: run only as labelled negative control if budget; do not scale.

## H18 [confirmed] Exact-token repetition understates the direct-generation gap, but the gap is real
- Added transposition-invariant 4-bar motif metrics with identical rhythm: contour-exact, fuzzy (interval tolerance 2), and rhythm-only onset pattern.
- Real 1024 test: fuzzy .330, contour .328, rhythm .358, exact .275.
- Direct 1024 generation (10 samples): fuzzy 0.000, contour 0.000, rhythm 0.000, exact 0.000.
- Conclusion: the failure is not only pitch mismatch; sampled 2-minute melodies contain **no repeated 4-bar rhythmic motif at all**. This motivates hierarchical rhythm planning.

## H19 [rejected as final] Rhythm-first hierarchical generation
- Stage 1 rhythm diffusion (1024, d192 L4, mix, 200ep): val token CE .233, but unconditional samples are too dense:
  onset .36–.46 (real .248), rest .10–.29 (real .39); logit bias −0.1 gives ~.31 mean but bimodal (.04 or .25–.37).
- Stage 1 also has **no 4-bar rhythm-motif repetition** (≈0), same failure as direct generation.
- Stage 2 pitch infill: masking all onsets with the reconstruction model collapses to HOLD/REST (density ≈0, hundreds invalid HOLDs).
  Constraining onset positions to pitch tokens fixes density:
  - `confidence` fill becomes mechanically repetitive: density 1.25, offdiag .638, high-sim .485, 17.3 exact-duplicate bars.
  - `sample` fill restores natural structure (offdiag .387, high-sim .027, exact-dup 1.6 bars) but density 1.25,
    rest .288, span 34.8, interval 4.64 — local melody too dense/wide.
- Decision: keep two-stage code and results as a negative study. Direct 1024 generation remains the final generated deliverable.
  Hierarchy improves neither rhythm repetition nor local pitch realism at this data scale.

## H20 [rejected] Progressive generation (512→1024) improves 2-minute generation
- Init `long_gen_1024` from the 512 generation checkpoint; 150 ep, mix/pw0.
- 10 samples temp1 top-k20: density .596 (real .939), rest .508, span 16.0, stepwise .664,
  offdiag .232 (too low), high-sim .084, exact-dup .228.
- Worse than direct 1024 generation on density/structure calibration; direct remains final.
