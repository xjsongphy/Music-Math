# Paper deep dive — 2026-12-09

Complements `../REFERENCES.md` (equations) and `lit_review_2026-12-09.md` (scope). This adds full-text reads, code verification, and local measurements. Every number is cited to a section/table or labelled *measured here*.

## 0. Evidence base

M01 Austin et al. D3PM, M02 Plasser et al. SCHmUBERT, X01 Mittal et al., X02 MaskGIT, X03 MDLM, X04 Polyffusion — PDFs in `data/papers/`, text in `data/extracted/<id>/`. Depth A (full body + tables) for all except X04 (B: §3–4).

**Extraction boundary.** `mineru-open-api extract` (precision path) failed with `HTTP 401 … "user authenticate failed"` (`msgCode A0202`) although `auth --show` reported a stored token. `flash-extract` worked for five PDFs but refused d3pm/mdlm (>20 pages) and maskgit (>10 MB) even with `--pages`; d3pm/mdlm were split 1–20 / 21–40, and MaskGIT was read from ar5iv HTML (saved as `.md`), so its tables are HTML-parsed. No claim below rests on an unread page.

**Code.** `plassma/symbolic-music-discrete-diffusion` @ `82a2bc0` cloned to `data/code_review/smdd/`; six files of `google-research/.../d3pm/text` (commit `5b09c22`) fetched to `data/code_review/d3pm_google/`. Sheet Sage skipped: transcription front-end, no diffusion math.

## 1. Architecture and representation

| | M01 (text8) | M02 SCHmUBERT | X01 Mittal | X02 MaskGIT | X03 MDLM |
|---|---|---|---|---|---|
| Tokens | 27 chars | 90 = 88 pitch + note-off + hold, 16/bar | MusicVAE 42-d latents | 1024 VQ codes | BPE |
| Length | 256 | 1024 (64 bars) | 32 | 256–1024 | 128/1024 |
| Net | 12L/768d/12h | 24L/512d/8h + conv k4s4 (¼ len), 76.6M | 6L/128d/8h, 25.6M | 24L/768d/8h, 227M | DiT+RoPE |
| $T$ | 1000 (also 256, 20) | 1024 **= length** | 1000 | iterations only | $t\in[0,1]$ |
| Schedule | $\beta_t{=}(T{-}t{+}1)^{-1}$ | mask prob $t/T$ | linear 1e-6→1e-2 | $\gamma(r){=}\cos$, $r{\sim}U$ | linear, invariant |
| $t$ conditioning | yes | **none** | sinusoidal+FiLM | **none** | optional |

In M02, $T$ is tied to length: `self.NOTES = self.bars * 16; self.total_steps = self.NOTES` (`hparams/default_hparams.py:50-51`) — "T=1024" is only the 64-bar setting. That tie is principled: with $\beta_t=(T-t+1)^{-1}$,
$$\textstyle\prod_{s\le t}\frac{T-s}{T-s+1}=\frac{T-t}{T}\;\Rightarrow\;P(x_t{=}m\mid x_0)=\frac{t}{T},$$
so "mask fraction $=t/T$" *is* the absorbing-kernel schedule, derived in M01 App. A.7 from the mutual-information schedule $I(\mathbf x_t;\mathbf x_0)\approx(1-t/T)H(\mathbf x_0)$. Our $T{=}64$ over 64 tokens is therefore not a heuristic.

## 2. Losses

All four discrete systems use **CE on masked positions only**, differing in normalisation:

* **M01** Eq. 5: $L_\lambda=L_{\mathrm{vb}}+\lambda\mathbb E[-\log\tilde p_\theta(\mathbf x_0\mid\mathbf x_t)]$, $\lambda=0.01$ (text) / $0.001$ (images). Code `base_loss = mask*cross_entropy + (1-mask)*kl; loss = base_loss + hybrid_loss` (`d3pm_google/text_diffusion.py:2651-2652`).
* **M02**: reweighted ELBO, weight $(T-t-1)/T$, denominator $\ln2\cdot N$ (bits over the **whole** sequence). Code says `weight = (1 - (t/self.num_timesteps))` (`smdd/models/absorbing_diffusion.py:125`), dropping the $-1$.
* **X02**: $-\mathbb E\sum_{i:m_i=1}\log p(y_i\mid Y_{\bar M})$, mask ratio $\gamma(r)$, $r\sim U[0,1)$ — **no $t$-weighting**.
* **X03** Eq. 8/10: $\mathbb E_q\int_0^1\frac{\alpha_t'}{1-\alpha_t}\log\langle\mathbf x_\theta,\mathbf x\rangle dt$ = per-masked-token weight $1/(1-\alpha_t)$. Summed over the $\approx(1-\alpha_t)N$ masked sites the total is constant, so in practice **divide masked CE by $N$, not by the number of masked tokens**.

Our baseline (`src/diffusion.py:135-141`) divides by `hide.sum()`, multiplies by `(steps-t-1)/steps`, and doubles pitch weight; per-$t$ mass is $\propto u(1-u)$, peaking at 50 % masking. No paper justifies that as a reconstruction aid — it is Bond-Taylor et al.'s *generation* recipe. Regularisation actually used: label smoothing 0.1 and dropout 0.1 (X02), dropout 0.2 and EMA 0.995 every 10 steps (M02), grad-clip 0.25 (M01). No class-weighted losses anywhere; imbalance is handled by *reporting* per-class metrics.

## 3. Training scale and reported validation loss

| | Data | Steps | Batch | Hardware | Val |
|---|---|---|---|---|---|
| M01 | text8 | 0.5–1M | 8/device | TPU | 1.45 bits/char (mask, $T{=}1000$); 1.47 @256; 1.56 @20; uniform 1.61; AR 1.23 |
| M02 | 1M Lakh melodies | 190k | 50 | 4×2080Ti, 24 h | **0.087** melody, 0.046 trio (Table 1) |
| X01 | Lakh/MusicVAE | 500k | 64 | 1×V100, 6.5 h | none |
| X02 | ImageNet | 300 ep | 256 | 4×4 TPU | none (FID 6.18 @ 8 steps) |
| X03 | LM1B/OWT | 1M–10M | — | — | PPL within 14 % of AR |

**The 0.087 trap.** M02's val loss is $L=\mathbb E_u[(1-u)\,u\,\overline{\mathrm{CE}}(u)]/\ln2$, $u=t/T$, $\overline{\mathrm{CE}}$ = mean CE per masked token. Under uniform $t$ and flat $\overline{\mathrm{CE}}$, $L\approx\overline{\mathrm{CE}}/(6\ln2)$, so 0.087 bits/token $\Rightarrow \overline{\mathrm{CE}}\approx0.36$ nats per masked token. Our `runs/baseline_s2026` reports 1.3585 nats/masked token ≈ **0.33 bits/token in M02's units** — ~3.8× worse on 1/300 of the data. The inversion assumes uniform $t$ and a flat curve (±50 %), and M02 print no per-$t$ curve, so it cannot be inverted exactly. Avoid this reporting defect in our logs.

## 4. Evaluation: nobody reports exact recovery

M02 infills the central 512 of 1024 tokens and scores framewise self-similarity (§4.1–4.2, Table 2: pitch C 0.997 / Var 0.970) — near 1 for *any* plausible fill, because 512 surrounding tokens already fix the pitch/duration distribution. M02 §5.2 renders a Super Mario *image* as notes the metric cannot distinguish from the theme. X01 and X04 (Table 2) likewise use only distribution similarity + listening tests. **No published exact masked-pitch recovery number exists for symbolic music.** Comparable likelihood anchors exist only for text (M01 1.45 bits/char; X03 AR+14 %), so our 30–37 % has no literature denominator.

*Measured here* (458 val windows, 3 000-token train, seed 0, scored only at masked sites):

| Predictor | 10 % masked: token / **pitch** acc | CE nats/masked |
|---|---|---|
| unigram sample ($H{=}2.04$) | 0.251 / **0.021** | 2.15 |
| markov-1 | 0.429 / **0.035** | — |
| copy-previous | 0.439 / **0.148** | 1.88 |
| 1-NN training window | 0.527 / **0.070** | — |
| counts on (left, right, bar-pos) | 0.637 / **0.035** | 1.76 (pitch 3.82) |
| our diffusion (`runs/eval_smoke`) | 0.693 / **0.050** | 1.36 (mixed $t$) |

Zero duplicate windows and zero artist overlap train/val, so retrieval cannot cheat — the ceiling is generalisation. Note `note_pitch_acc=1.0` in `summary.csv` is tautological (a note match *requires* equal pitch); do not quote it.

**Diagnosis.** The model beats every trivial baseline on token accuracy (0.693 vs 0.637) but sits *below* copy-previous on pitch (0.050 vs 0.148). It learned the HOLD/REST/rhythm grammar and little about pitch. Average CE hides this: pitch is 34 % of sites at CE≈4 nats while HOLD/REST sit near 0.6.

## 5. Sampling rules

* **M01** x0-parameterisation (Eq. 4): if $x_t\neq m$ keep; if $x_t=m$ reveal $x_0$ w.p. $(\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$ else stay masked. Code `get_qt_given_q0` returns `p*self.I + (1-p)*mask` (`text_diffusion.py:818-820`).
* **M02** code: reveal each masked site w.p. $1/t$ (`absorbing_diffusion.py:173`), temp 1.0. §3.1 says $1/(T-t)$ — inconsistent with both Alg. 1 and code.
* **X02**: sample all masked sites, keep the $\lceil\gamma(s)N\rceil$ most confident, re-mask the rest. Ablation Table 3: cosine, $T{=}10$ → FID 6.06; linear $T{=}16$ → 7.51; more iterations hurt.
* **X03**: carry-over (unmasked latents are copied, never re-predicted) and zero masking probability (`[MASK]` logit $=-\infty$) — one line each, strictly reduces the model's job.

Our `sample(observed, mask)` already implements the M01/M02 rule, but reveals **random** sites and re-predicts the whole window every step.

## 6. Code evidence

`d3pm_google/text_diffusion.py:786-793` — cumulative schedule, forced full mask at $T$:
```
betas = np.concatenate([np.array([0.0]), self.schedule(np.arange(self.num_steps))])
alphas = 1 - betas
state = np.cumprod(alphas)
state[-1] = 0.0
```
`…:818-827` — $\overline Q_t=\bar\alpha_t I+(1-\bar\alpha_t)\mathbf 1 e_m^\top$:
```
p = self.state[t]
return p * jnp.eye(dim) + (1 - p) * self._get_mask()
```
`smdd/models/absorbing_diffusion.py:65,111-127`:
```
mask = torch.rand_like(x_t.float()) < (t.view(...).float() / self.num_timesteps)
cross_entropy_loss = [F.cross_entropy(x, x_0_ignore[:,:,i], ignore_index=-1, reduction='none').sum(1) ...]
vb_loss = cross_entropy_loss / t
elif self.loss_type == 'reweighted_elbo':
    weight = (1 - (t / self.num_timesteps))
    loss = weight * cross_entropy_loss
```
`…:173-185` — random unmasking at rate $1/t$:
```
changes = torch.rand(x_T.shape) < 1 / t.float().view(-1, *((1,)*(len(x_T.shape)-1)))
changes = torch.bitwise_xor(changes, torch.bitwise_and(changes, unmasked))
x_0_logits = self._denoise_fn(x_T, t=t)
x_T[changes] = x_0_hat[changes]
```
`smdd/models/transformer.py:131-152` — **`t` is accepted and never used**: `def forward(self, idx, t=None)` … `x = token_embeddings + position_embeddings`. SCHmUBERT is a bidirectional MLM over a mask-ratio input distribution; MDLM Table 12 and X02 corroborate that dropping $t$ costs little. `smdd/utils/eval_utils.py:148-155` is the only metric; `grep -r accuracy` finds one hit in a POC script, so no token accuracy exists in the repo.

## 7. Three configurations for 3 k × 64 tokens

Our baseline: 867 456 params, 4 700 steps, **0.67 min per 100 epochs** (`runs/baseline_s2026/history.json`). Twelve GPU-hours is ≈1000× the compute spent: **compute is not the constraint — data, objective and model selection are.**

**C1 — principled loss (cheapest, do first).** Keep the architecture; use MDLM normalisation `loss = (ce*mask).sum()/N` (denominator $N$, not `hide.sum()`), drop `(T-t-1)/T`, drop `pitch_weight`. Add SUBS: $-\infty$ on the MASK logit, carry-over of unmasked inputs. Log CE separately for pitch/HOLD/REST at fixed $u\in\{0.1,0.25,0.5,0.75,0.9\}$. Use a stratified (low-discrepancy) $t$ sampler.

**C2 — better reverse rule (concurrent; reconstruction only).** Replace random $1/t$ revealing with MaskGIT confidence selection: keep the top $\lceil\gamma(s)N\rceil$ confident masked sites, $\gamma(s)=\cos(\pi s/2)$, 8–16 steps. This removes the "reveal a wrong pitch early, never revisit it" failure, which dominates when only ~6 sites are masked.

**C3 — capacity (only if C1/C2 leave a train/val gap).** 6L/256d/8h (~4 M params), dropout 0.1, label smoothing 0.05, EMA 0.999, transpose augmentation (already in `WindowDataset`), AdamW 3e-4 + warmup, 20–40 k steps, early stop on **pitch CE**. M02 needed 76 M for 1 M windows; 4 M for 3 k keeps the ratio comparable. Do not copy 24×512.

**$T$.** Keep $T=N=64$ with $\beta_t=(T-t+1)^{-1}$; $T>N$ only refines resolution.

## 8. What counts as a good fit here?

No published number exists for this quantity, so targets are anchored to §4. *Measured-here* classical references are mine; the thresholds are extrapolations, flagged as such.

1. **Loss** (25 % masking): pitch CE ≤ **2.5 nats** (classical 3.82, uniform 4.48); HOLD/REST ≤ **0.4** (classical 0.63); overall ≤ **1.0** (ours 1.36, classical 1.76). In M02 units, overall ≤ **0.10 bits/token** (they report 0.087 at 300× data).
2. **Reconstruction** (10 % masking): token ≥ **0.80** (ours 0.693); exact pitch ≥ **0.20–0.25** (ours 0.050, copy-previous 0.148). 0.20 is my first bar for *learned* pitch structure, not a literature value.
3. **Curve shape.** Expect a real val minimum. If train CE drops below ~0.8 while val pitch CE stalls, the model is data-bound: stop, spend on regularisation/augmentation, not capacity.
4. **Not comparable:** M02's 0.087, Table 2's 0.99 infilling scores, Mittal's metrics, M01's bits/char. Comparable in direction only: M02's loss family, X02's sampling ablation, X03's objective.

## 9. Uncertainty

The 0.36-nat inversion of 0.087 assumes uniform $t$ and a flat CE curve (±50 %); if M02's 5 % validation slice shares source files with training, their true figure is worse. My baselines use one split, 458 windows — the 0.148 vs 0.050 *ordering* is solid, the gap size is not. C1–C3 are mechanism-based predictions, not results.
