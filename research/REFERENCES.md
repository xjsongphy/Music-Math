# REFERENCES — verified 2026-12-09

Depth: A = full text; B = main text + cited appendices; C = abstract/README.

| ID | Citation | URL | Access | Depth | Key claims | Caveats |
|---|---|---|---|---|---|---|
| M01 | Austin, Johnson, Ho, Tarlow, van den Berg. *Structured Denoising Diffusion Models in Discrete State-Spaces.* NeurIPS 2021. | arxiv.org/abs/2107.03006 (v3 HTML) | 2026-12-09 | B: §2–3.4, App. A.2.1–A.2.2, A.4.1, A.7 | D3PM; uniform/absorbing/discretized-Gaussian kernels; x0-parameterization; KL + auxiliary CE loss; MI schedule | No music experiments. Equations from v3; uniform cumulative form is derived, not printed as one equation. |
| M02 | Plasser, Peter, Widmer. *Discrete Diffusion Probabilistic Models for Symbolic Music Generation.* IJCAI 2023. | arxiv.org/abs/2305.09489 | 2026-12-09 | A (HTML v1) | SCHmUBERT: absorbing D3PM; fixed 16th grid; Lakh MIDI; note-level infilling; classifier guidance; metric warning | Primary model is **monophonic melody**; trio is a variant. Metrics are the gameable Consistency/Variance. Two sampling conventions appear. |
| D01 | Hamilton, Clemente, Hall, Pearce. *The Billboard Melodic Music Dataset (BiMMuDa).* TISMIR 7(1):113–128, 2024. | doi.org/10.5334/tismir.168; github.com/madelinehamilton/BiMMuDa | 2026-12-09 | B: abstract, §1–4, Tables 3–7, README | 371 songs, 1,133 section melodies, 428.08 min, 55,258 notes. Monophonic lead-vocal MIDI + MuseScore + lyrics + metadata (key, mode, BPM, section). **No chords.** Article: "CC Attribution 4.0". | Repo has **no LICENSE file** (API 404) and no dataset licence in README. Living release: local copy = 381 song rows, 1,153 melody IDs, 375 `_full.mid`, incl. 2023–24 → paper counts are stale. Pin a commit. 5 singles have no melody. |
| D02 | Donahue, Thickstun, Liang. *Melody transcription via generative pre-training.* ISMIR 2022 (Sheet Sage). | arxiv.org/abs/2212.01884; github.com/chrisdonahue/sheetsage#hooktheory-dataset | 2026-12-09 | B: abstract, README Hooktheory + Licensing, `notebooks/Dataset.ipynb` | "50 hours of aligned melody and harmony annotations". JSON keyed by Hooktheory ID; 26,175 annotations (notebook); 16,629 TRAIN after `AUDIO_AVAILABLE`+`MELODY`−`TEMPO_CHANGES`; 8:1:1 by artist. No audio. | Dataset **and model weights** CC BY-NC-SA 3.0; code MIT. Annotations are section-level TheoryTab clips, not full songs. Local `hooktheory.json.gz` = 358,892 B, `gzip -t` fails ("unexpected end of file") vs ~20 MB expected → contents/OneRepublic unverifiable. |
| X01 | Mittal, Engel, Hawthorne, Simon. *Symbolic Music Generation with Diffusion Models.* ISMIR 2021. | arxiv.org/abs/2103.16091 | 2026-12-09 | C | Exists; continuous DDPM over MusicVAE latents (2-bar monophonic), non-autoregressive, infilling. | **Not** discrete diffusion; do not call it D3PM. |

## M01 equations (absorbing vs uniform)

Forward, one-hot rows, $[\bm Q_t]_{ij}=q(x_t{=}j\mid x_{t-1}{=}i)$:

$$q(\bm x_t\mid \bm x_{t-1})=\mathrm{Cat}(\bm x_t;\bm p=\bm x_{t-1}\bm Q_t),\quad
q(\bm x_t\mid\bm x_0)=\mathrm{Cat}(\bm x_t;\bm p=\bm x_0\overline{\bm Q}_t),\ \overline{\bm Q}_t=\bm Q_1\cdots\bm Q_t .$$

**Uniform** (Eq. 6): $\bm Q_t=(1-\beta_t)\bm I+\frac{\beta_t}{K}\bm 1\bm 1^\top$ (diag $1-\frac{K-1}{K}\beta_t$, off-diag $\beta_t/K$); doubly stochastic → uniform stationary.

**Absorbing** (Eq. 7): $\bm Q_t=(1-\beta_t)\bm I+\beta_t\bm 1\bm e_m^\top$; entries $1$ if $i{=}j{=}m$, $1-\beta_t$ if $i{=}j\neq m$, $\beta_t$ if $j{=}m,i\neq m$, else $0$. Stationary = $\delta_m$, **not** uniform.

**Cumulative.** Absorbing (A.4.1): $\overline{\bm Q}_t=\tilde\alpha_t\bm I+(1-\tilde\alpha_t)\bm 1\bm e_m^\top$, $\tilde\alpha_t=\prod_{i=0}^{t}(1-\beta_i)$. Uniform: $\overline{\bm Q}_t=\bar\alpha_t\bm I+(1-\bar\alpha_t)\bm 1\bm 1^\top/K$, $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$ — derived from the paper's $X^2=X$ polynomial-ring argument.

**Posterior** (Eq. 3):

$$q(\bm x_{t-1}\mid\bm x_t,\bm x_0)=\mathrm{Cat}\!\left(\bm x_{t-1};\bm p=\frac{\bm x_t\bm Q_t^\top\odot \bm x_0\overline{\bm Q}_{t-1}}{\bm x_0\overline{\bm Q}_t\bm x_t^\top}\right).$$

Absorbing: if $x_t\neq m$, $x_{t-1}=x_t$; if $x_t=m$, $P(x_{t-1}{=}x_0)=(\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$ and $P(m)=(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$.

**x0-parameterization** (Eq. 4): with network logits $\tilde p_\theta(\tilde{\bm x}_0\mid\bm x_t)$,

$$p_\theta(\bm x_{t-1}\mid\bm x_t)\propto\sum_{\tilde{\bm x}_0} q(\bm x_{t-1},\bm x_t\mid\tilde{\bm x}_0)\,\tilde p_\theta(\tilde{\bm x}_0\mid\bm x_t),$$

which preserves the sparsity of $\bm Q_t$ (absorbing: reverse moves only out of $m$) and allows $k$-step sampling; KL $=0$ iff $\tilde p_\theta$ is a point mass on $\bm x_0$.

**Loss** (Eq. 5): $L_\lambda=L_{\mathrm{vb}}+\lambda\mathbb E_{q(\bm x_0)}\mathbb E_{q(\bm x_t|\bm x_0)}[-\log\tilde p_\theta(\bm x_0\mid\bm x_t)]$; $\lambda=0.01$ best for absorbing, $L_{\mathrm{vb}}$ alone for uniform; $T=1000$. **Schedule:** cosine for uniform; $I(\bm x_t;\bm x_0)\approx(1-t/T)H(\bm x_0)$, which for absorbing equals Sohl-Dickstein's $(T-t+1)^{-1}$ (A.7). Absorbing beats uniform on text8 (1.45 vs 1.61 bits/char).

## M02 details

- 16 steps/bar, 4/4, 16–64 bars → 256–1024 tokens; 90 values/step = 88 pitches + note-off + hold. Fixed grid, **not** event-level.
- Absorbing mask with probability $t/T$, $T=1024$; loss reweighted by $(T-t-1)/T$; predicts all masked tokens jointly.
- Sampling: start all `[MASK]`; predict $x_0$; keep predicted tokens with probability $1/(T-t)$ (§3.1). Alg. 1 instead replaces masks with probability $1/t$ — conventions differ; check code.
- Infilling: mask arbitrary positions/tracks (central 512 tokens. Metrics: Consistency/Variance of Gaussian pitch/duration over 4-bar windows, 2-bar hop; 1,000 vs 1,000.
- Warning (abstract, verbatim): "present a simple algorithm that can confound our metrics with completely spurious, non-musical samples"; §5.2 renders a Super Mario image as notes the metrics cannot distinguish from the theme.

## Code/implementation evidence (2026-12-09)

Full texts + code review: `REVIEWS/paper_deep_dive_2026-12-09.md`, `REVIEWS/paper_index_2026-12-09.json`. Local checkouts (read-only): `data/code_review/smdd/` @ `82a2bc0`; `data/code_review/d3pm_google/` (6 files of `google-research/.../d3pm/text` @ `5b09c22`).

| Claim | Verified at |
|---|---|
| Cumulative absorbing kernel $\overline Q_t=\bar\alpha_t I+(1-\bar\alpha_t)\mathbf 1e_m^\top$, forced full mask at $T$ | `d3pm_google/text_diffusion.py:786-793, 818-827` |
| D3PM loss $= \text{mask}\cdot\mathrm{CE}+(1-\text{mask})\cdot\mathrm{KL}+\lambda\,\mathrm{CE}$; $\lambda=0.01$ for mask diffusion | `text_diffusion.py:2651-2652`; `text/configs.py` (`mask_diffusion`) |
| M02 forward: mask w.p. $t/T$ | `smdd/models/absorbing_diffusion.py:65` |
| M02 loss: paper `(T-t-1)/T` vs code `(1 - t/T)`; denominator `ln2*numel` | `absorbing_diffusion.py:125-127`; paper §3.1 Eq. 6 |
| M02 sampling: reveal w.p. `1/t` (random), temp on logits | `absorbing_diffusion.py:173-185`; paper Alg. 1; §3.1 says `1/(T-t)` — code and Alg. 1 disagree with §3.1 |
| M02 has **no** time conditioning (`def forward(self, idx, t=None)`, `t` unused) | `smdd/models/transformer.py:131-152` |
| M02 $T$ = sequence length (`total_steps = bars*16`), 90-token melody vocab | `smdd/hparams/default_hparams.py:50-51, 57` |
| M02 train scale: lr 5e-4, batch 16 (code) / 50 (paper Table 1), dropout 0.2, EMA 0.995, 24 layers, 512 d | `set_up_hparams.py`, `default_hparams.py` |
| M02 metrics: only Consistency/Variance; **no token/pitch accuracy anywhere** | `smdd/utils/eval_utils.py:148-155`; `grep -r accuracy` → 1 POC hit |
| MaskGIT: CE on masked tokens only, mask ratio $\gamma(r)$, $r\sim U[0,1)$, no $t$-weighting; confidence-based decoding | ar5iv HTML §3.1–3.3 (PDF extraction blocked) |
| MDLM: per-masked-token weight $1/(1-\alpha_t)$ ⇒ divide masked CE by $N$; SUBS substitutions | paper Eq. 8, §3.2.3 |

Local reference numbers computed on BiMMuDa 4/4 windows (val, 10 % masking; details in the deep-dive §4): copy-previous pitch accuracy 0.148, count-model (left, right, bar-position) 0.035, unigram 0.021, 1-NN window 0.070; our diffusion checkpoint 0.050. `note_pitch_acc` in `runs/eval_smoke/summary.csv` is 1.0 by construction and must not be reported as pitch accuracy.
