# Architecture survey for 1024-token monophonic melody diffusion — 2026-12-11

Scope: evidence for E035–E037 (loop / sparse / MoE) and any 12–14 GB scale-up. Read-only.
Tags: **[F]** published fact (source in the JSON index), **[M]** measured in this repo today, **[I]** inference.
Boundaries: abstracts for all sources; Museformer, Anticipatory, Music Transformer and Switch additionally grepped in their HTML bodies. Index: `architecture_papers_2026-12-11.json`.

## 0. Our constraint, quantified

- 1024-token windows: 484 train / 59 val / 49 test / 5 OneRepublic; denser stride gives 688 train windows from the same 187 songs.
- Unique tokens ≈ 484×1024 ≈ 0.50 M **[M]**; current model 2.594 M params **[M]** → 0.19 tokens/param. Chinchilla doubles params and tokens together (70 M–16 B, 5–500 B tokens) **[F, 2203.15556]**; "≈20 tokens/param" is the usual extrapolation, not a sentence in the abstract **[I]**.
- Data-constrained scaling: "up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data… with more repetition, the value… decays to zero" **[F, 2305.16264]**. At 250 epochs extra epochs cannot substitute for extra pieces.
- So a scale-up must argue on **mechanism**, not capacity: H4 says the short model was underfit, and E013/E015 put d256/8-head within 1 SEM of d192 **[M]**.

## 1. Architecture families

| Family | Mechanism | Params vs compute | Evidence of data requirement | Verdict for 484×1024 |
|---|---|---|---|---|
| Dense Transformer | full self-attention + FFN | quadratic attention | Chinchilla ratio; M02 needed 76.6 M on ~1 M Lakh melodies | baseline; capacity axis nearly exhausted **[M]** |
| MoE (top-1/2) | router picks k of N FFNs | params ↑, FLOPs ≈ flat | Switch: 7× speedup at same FLOPs, two-expert gains reported but at C4-scale corpora; warns overfitting when params ≫ examples | fail-first, negative control |
| Local+global sparse | window + global/summary tokens | linear in L | Longformer/BigBird need long-doc pretraining corpora; Museformer's music version used 29,940 songs | most promising mechanism, current form too coarse |
| Looped depth | reuse a core k times | params flat, compute ×k | UT/ALBERT at scale; Ouro 7.7 T tokens; SMELT matched-FLOP gains 6.8–18% | cheapest depth test; param-free |
| SSM / hybrid (S4, Mamba) | recurrence or conv state | linear | S4 targets 10k+ steps; Mamba-2 "match or outperform Transformers at small to medium scale" | no small-symbolic evidence; skip |

**Dense Transformer.** Two facts matter: Music Transformer removed the quadratic *memory* of relative position (8.5 GB → 4.2 MB per layer at L=2048, D=512) **[F, 1809.04281]**; and our 1024 model already reaches pitch 0.715 @10% vs 0.42 at 64 tokens **[M]** — context, not parameters, bought that.

**MoE.** GShard (>600 B params, 2048 TPU v3, top-2) **[F, 2006.16668]**, Switch (top-1, up to 7× pretraining speedup at equal FLOPs, trillion-param models, load-balance loss α = 10⁻²) **[F, 2101.03961]**, Mixtral (8 experts, top-2, 47 B total / 13 B active) **[F, 2401.04088]**, DeepSeekMoE (split experts into mN, activate mK, plus always-on shared experts; 16 B ≈ LLaMA2-7B at ~40% compute) **[F, 2401.06066]**, DeepSeek-V3 (671 B/37 B, 14.8 T tokens, auxiliary-loss-free balancing) **[F, 2412.19437]**. Decisive: "the efficiency gap between dense and MoE models widens as we scale up the model size and training budget" **[F, 2402.07871]** — we are in the regime where MoE is least favoured. Routing itself is not the bottleneck: hash routing is competitive with learned routing and needs no balancing loss **[F, 2106.04426]**, but bad routing under-trains experts **[F, 2202.09368]**.
Our `MoEFFN` (`src/diffusion.py:230-245`) differs from all of these: it evaluates **both** experts per token, so there is no FLOP saving, and it has **no load-balance loss** **[M]**. E037 as written measures "more parameters at identical compute, unbalanced" — the literature's weakest configuration.

**Sparse / local+global.** Longformer = sliding window + task-motivated global attention, linear **[F, 2004.05150]**; BigBird adds random+global blocks and is a universal approximator with O(1) global tokens **[F, 2007.14062]**; StreamingLLM shows plain window attention collapses past the cache unless the first tokens are kept as sinks **[F, 2309.17453]**.
The music version is Museformer: 29,940 Lakh songs (1,727 h), 15,042 tokens/song, 158 tokens/bar; 4 layers, d=512, 8 heads, FFN 2048 (~16.6 M); each token attends fully to the previous 1st/2nd/4th/8th bars (picked by similarity statistics) and coarsely to a **per-bar summary token** **[F, 2210.10349, body]**. Our `SparseDenoiser` with `sparse_window=128` yields only **8** chunk-mean summaries for 1024 tokens, added back additively **[M]**. Consequences: (i) 8 vectors are the only path between 8-bar blocks, so exact copying at lag 16/32 bars is architecturally suppressed — matching the measured under-reproduction of exact repeated bars (0.37 vs 0.465) **[M]**; (ii) at our length Museformer keeps 64 bar summaries with full attention among them **[I]**, so the same sparsity budget preserves bar-to-bar structure.

**Looped depth.** Universal Transformer shares one block across recurrent steps with per-position ACT halting **[F, 1807.03819]**; ALBERT's cross-layer sharing is the parameter-cutting precedent **[F, 1909.11942]**; a looped 13-layer Transformer can emulate a small computer **[F, 2301.13196]**; adaptive loops improve length generalisation **[F, 2409.15647]**. At scale: recurrent depth 3.5 B/800 B tokens reaches compute equivalent to 50 B params **[F, 2502.05171]**; Ouro 1.4 B/2.6 B at 7.7 T tokens matches up to 12 B **[F, 2510.25741]**; MoR routes per-token recursion depth over a shared stack **[F, 2507.10524]**. SMELT is the caution: with per-token FLOPs, parameters and KV cache **matched**, naive looping loses, and only "loop the middle half twice" wins (6.8–18% training FLOPs, gain growing with sequence length) **[F, 2609.01343]**.
Useful accident: `loop d192 core2×3` = **1.149 M** and `transformer d192 L2` = **1.149 M** **[M]** — a parameter-matched pair with 3× the depth. Loop count is nearly free in params (×3 → ×4 adds 192), so loops are a compute dial, not a capacity dial **[M]**.

**SSM/hybrid.** S4 targets ≥10k steps **[F, 2111.00396]**; Mamba-2's core is 2–8× faster and "match or outperform Transformers at small to medium scale" **[F, 2312.00752, 2405.21060]**. No symbolic-music, 484-sequence evidence exists, and a causal streaming state conflicts with bidirectional masked reconstruction. Skip.

## 2. Music literature: what we had, what is missing

Covered already: M01 D3PM, M02 Plasser 2023 (1024 tokens = 64 bars, 24 L/512 d, 76.6 M, ~1 M Lakh melodies), Mittal 2021 (continuous DDPM over MusicVAE latents, 2-bar — not D3PM), D01 BiMMuDa, D02 SheetSage. None answers "which architecture for 484 windows".

New, relevant, with data scale stated:

- **Music Transformer** (2018/ICLR 2019): relative attention; the long-range claim is about memory, not about beating full attention on small data **[F]**.
- **Pop Music Transformer** (ACM MM 2020): beat/bar tokenisation makes structure easier — our bar+beat embeddings encode the same prior **[F, 2002.00212]**.
- **Museformer** (NeurIPS 2022): fine+coarse attention over structure-related bars, 30k songs **[F]**. What transfers is *which* bars are linked, not sparsity per se.
- **SymphonyNet** (ISMIR 2022): MMR tokenisation, Music BPE, linear decoder, large symphony corpus **[F, 2205.05448]**.
- **Anticipatory Music Transformer** (TMLR): interleaved controls for infilling; **context 1024 tokens**, 128 M/360 M/780 M params on Lakh MIDI **[F, 2306.08620, body]** — at our exact length the recipe is still 50–300× our parameters on ~10³× our pieces.
- **Hierarchical structure**: multi-scale note/chord/section Transformer with parallel section decoders **[F, 2205.08579]**; theme conditioning forcing motif recurrence **[F, 2111.04093]**; TOMI (ISMIR 2025) organises clips/sections/tracks via an LLM **[F, 2506.23094]**.
- **Long form without long token sequences**: audio latent diffusion up to 4m45s **[F, 2404.10301]**; YuE, trillions of tokens, 5 min **[F, 2503.08638]**; and most directly **PhraseVAE/PhraseLDM (Dec 2025)**, which compresses a polyphonic phrase to one 64-d latent and generates a whole song in a single pass, up to 128 bars (8 min @64 bpm) **[F, 2512.11348]**. This is the strongest external argument that 1024 raw tokens is not the only route to two minutes.
- **Diffusion for symbolic music**: Polyffusion (piano-roll diffusion, inpainting as control) **[F, 2307.10329]**; MusicGen is audio, 30 s, not comparable **[F, 2306.05284]**.

Transfer verdict: only (a) bar-level summary structure, (b) links at lags 1/2/4/8 bars, (c) phrase-level abstraction transfer. Width, depth and expert counts do not: every cited system has ≥10³× our pieces.

## 3. Recommendation

Runs cost ~7 GPU-min each (E034) **[M]**; two seeds per candidate fit the budget.

| # | Candidate | Params **[M]** | Compute vs baseline **[I]** | Evidence | Expected | Priority |
|---|---|---|---|---|---|---|
| C0 | hybrid d192 L4 (current) | 2.594 M | 1.0× | E034/E035 control | reference | — |
| C1 | loop d192 core2, loops=3 (param-matched to dense L2) | 1.149 M | ~1.5× | UT, ALBERT, SMELT, Ouro | depth without capacity; may help or stall | 1 |
| C2 | sparse d192 L3, window 128, **per-bar summaries (64) not 8** | 2.928 M | ~0.35× | Museformer, Longformer, BigBird | best chance at exact repetition; risk at lag 32 | 1 |
| C3 | hybrid d256 L6 (capacity control) | 6.071 M | ~2.4× | Chinchilla ratio, E013 | ≤1 SEM gain, overfit risk | 2 |
| C4 | MoE d192 L4, 2 experts + aux loss | 3.223 M | 1.0× (all experts computed) | Switch, Krajewski | no gain; record as negative | 3 (only with balancing) |

Risks, named: **overfit** (C3: stop at first val minimum; watch train/val pitch-CE gap), **routing collapse** (C4: log routing entropy and per-expert share; α=10⁻² per Switch **[F]**; entropy <0.1 nats = collapse), **long-range loss** (C2: report lag-16/32 profile and exact-repeated-bar ratio, not only pitch CE), **dead loops** (C1: `LoopDenoiser` injects time once, not per loop **[M]**; verify loop-3 output differs from loop-1).

Fair-comparison protocol (frozen, no blind tuning):
1. Same manifest `bimmuda_long_1024`, split, `T=128` linear schedule, mask sampler, `m02`+`pw4` reconstruction objective, batch 32, 250 epochs, seed 2026; second seed only for survivors.
2. Report tokens seen (484×1024×epochs), params and GPU-minutes; never compare at equal epochs across different batch sizes.
3. Selection: val pitch CE at fixed t=0.1T and 0.5T (existing checkpoint rule); no test/OneRepublic peeking.
4. Primary: one-shot pooled test pitch/token/note-F1 at 10/25/50/75/90%; secondary: structure (self-similarity correlation, lag-16/32 MAE, exact repeated-bar ratio, key match) and per-quarter pitch.
5. Generation uses the separate `mix`/pw0 checkpoint (protocol v1.4); density/rest/span/stepwise/off-diagonal self-similarity against the real test distribution.
6. Pre-registered kill: no val pitch-CE gain > 1 SEM over C0 after 2 seeds → reject the family; one mechanism per run; failures in `EXPERIMENTS.tsv`.

**Are 12–14 GB models justified by 484–688 windows? No [I].** The constraint is unique pieces (187 songs, ~0.5 M tokens), not VRAM: at 0.19 tokens/param we are already ~100× below the data-sufficient ratio, so 6 M params makes it ~230× worse, and E013/E015 show the capacity axis is flat **[M]**. Spend memory on batch/effective tokens and two seeds; test a 2048-token window (~240 windows) only after C1/C2. The only legitimate large run is C3, a labelled control with early stopping.

**If both fail**, the literature points to phrase-level latents (PhraseLDM) or hierarchical planning, not more width.
