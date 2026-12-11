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

## H11 [open] Progressive 256→512→1024 beats direct training
- Start from 256 model (more windows), expand positional embeddings, fine-tune at 512/1024.
- Compare with direct 1024 at equal wall-clock/epochs.

## H12 [open] Real long-range structure is partly recoverable under masking
- Evaluate 1024 test windows at 10–90% masking; compare pitch accuracy by quarter and structure metrics of reconstructions.
- Distinguish local note recovery from structure recovery.

## H13 [confirmed for short; probing long] Reconstruction objective is unsuitable for unconditional generation
- Probe: `long_rec_1024` best_pitch at 1024 all-MASK -> density 3.68, rest 0.024, span 38, offdiag 0.778, high-sim 0.211, key share 1.0.
- Real 1024 test: density 0.80, rest 0.377, span 18.3, offdiag 0.273, high-sim 0.032.
- Decision: train a separate long generation model with reweight=mix, pw0, same architecture; keep rec model for reconstruction.

## H12 [confirmed, nuanced] Long-range structure is partly recoverable; exact repetition is not
- 1024 test (one-shot, 3 repeats): pitch .715/.640/.519/.363/.266 at 10/25/50/75/90%; token .870/.838/.771/.674/.539; note F1 .653/.583/.464/.331/.235.
- Structure vs reference: self-sim corr .974/.923/.822/.629/.377; key-match .993/.966/.905/.878/.823; lag-profile MAE .009/.022/.044/.105/.279.
- Exact duplicate-bar ratio: prediction .366/.250/.114/.061/.119 vs target .465/.465/.465/.465/.465. Model recovers similarity geometry but **under-reproduces exact repeated bars**.
- OneRepublic 1024: pitch .846@10%, .617@50%; struct corr .987/.805; key match 1.0.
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
