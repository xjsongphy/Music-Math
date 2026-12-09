# Literature review — 2026-12-09

Details and equations: `../REFERENCES.md`. This note records only what changes our implementation.

## Directly usable

M01 is sufficient on its own. For the absorbing kernel no full matrix is needed: $\overline{\bm Q}_t=\bar\alpha_t I+(1-\bar\alpha_t)\bm 1 e_m^\top$, and the posterior collapses to "keep $x_t$ if unmasked; otherwise reveal $x_0$ with probability $(\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$". That is a short, unit-testable sampler. Predicting $x_0$ logits and combining with the posterior (Eq. 4) is what enables masked reconstruction and infilling, so it should be the baseline. Use the auxiliary CE term ($\lambda\approx0.01$) and the MI/$(T-t+1)^{-1}$ schedule for absorbing; the cosine schedule belongs to the uniform kernel. Uniform remains the H3 contrast, but needs the polynomial-ring product and has a dense posterior.

M02 independently validates our representation: 16 steps/bar, 4/4, 88 pitches + note-off + hold, 256–1024 tokens. Its infilling experiment (mask a contiguous span, denoise, compare to the original) is structurally our reconstruction protocol. Its $t/T$ masking and $(T-t-1)/T$ reweighting are cheap H3/H5 ablations.

## Not directly usable

M02's 24-layer Transformer, $T=1024$, 4×2080 Ti and Lakh-derived 1M melodies are out of budget and domain. Critically, its Consistency/Variance metrics are shown by the authors to be confoundable by non-musical note clouds; they must not be our headline metric. Note-level pitch/onset/duration error against identity and n-gram baselines, plus degenerate-sequence controls, is the defensible protocol. Mittal et al. exists ("Symbolic Music Generation with Diffusion Models", ISMIR 2021, arXiv:2103.16091) but is a **continuous** DDPM over MusicVAE latents, not discrete diffusion; cite as related work only.

## Licensing

- BiMMuDa: article is "CC Attribution 4.0"; the repo has **no LICENSE file** (API 404) and no dataset licence in the README. Practical reading: paper reusable with attribution, MIDI data has no explicit grant. Use privately, do not redistribute MIDI or near-verbatim scores, and record the gap.
- Hooktheory: dataset and Sheet Sage weights are CC BY-NC-SA 3.0 (code MIT). Non-commercial **and** share-alike: released derivatives would have to carry the same licence. Acceptable for this course, disqualifying commercially.
- BiMMuDa-only is therefore preferable. Hooktheory adds chords and audio alignment, neither used by our monophonic task, and its 50 h are section-level clips, not full songs. The cost is scale: ~7.1 h / 55k notes means overfitting risk, so small models, augmentation and early stopping matter more than architecture.

## Discrepancies with PROGRAM.md

1. **D01 counts are stale.** Paper: 371 songs / 1,133 melodies / 428.08 min / 55,258 notes (1950–2022). Local repo: 381 song rows, 1,153 melody IDs, 375 `_full.mid`, including 2023–24. Pin a commit and report frozen counts.
2. **D02 unverifiable.** `data/hooktheory.json.gz` is 358,892 B and `gzip -t` fails ("unexpected end of file") vs ~20 MB expected. Schema facts come from the README and `Dataset.ipynb`; the OneRepublic coverage check required by PROGRAM.md is not possible with this file. Re-download before claiming coverage.
3. **M02 is called multi-voice in PROGRAM.md, but its primary model is monophonic melody**; the trio is secondary. It is closer to our task than stated.
4. **M01's uniform formula in PROGRAM.md is correct** (matches Eq. 6); no correction.
