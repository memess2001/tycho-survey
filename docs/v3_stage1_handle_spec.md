# Tycho Survey `v3` — Stage 1 Route-C Pre-Registered Specification: Layer-0 Content-Independent Handle (`ε₀(t)`) & Positional Attention Across Pretraining

> **Parent Plan:** [notes/v3_restart_route_choice_2026-12-15.md](../notes/v3_restart_route_choice_2026-12-15.md) (§3 & §3.5, commits `1f03ad4` / `40dd679`, Advisor Claude) and [docs/NEW_ROADMAP.md](NEW_ROADMAP.md).
> **Status:** **DRAFT SPEC — FROZEN BEFORE ANY PRODUCTION RUN.**
> **Hard Execution Gate (Step 0):** Per §3.5, **no production sweep will launch until (1) `s82:~/tycho-survey/work/v3_stage1/` per-checkpoint JSON summaries and `stage1_analysis.json` are committed, (2) Advisor Claude completes independent verification of Stage-1 Candidates #2–#4, and (3) Advisor Claude reviews and signs off on this spec.**
> **Timebox:** **1 week** from execution start (checkpoint review date: `2026-12-22`). At timebox end, decide whether to deepen, fold in surviving parts of Candidate #2, or move to the next Stage-1 sensor.

---

## 1. Scientific Scope & Three Pre-Committed Interpretation Rules (§3.5)

In our synthetic two- and four-layer copying study (`docs/paper_relay/draft_v6.md`, `1ed0fad`), RoPE Transformers with zero-initialized biases and no `<BOS>` token kept Layer-0 content-independent input energy near `~2%` (`ε₀ ≈ 0.02`), whereas adding a constant handle or `<BOS>` raised `ε₀` and drove Layer 0 into positional attention—and suppressing the token-embedding mean caused `blocks.0.ln1.bias` to rebuild an equivalent handle after step 1,000.

Real autoregressive language models lack the synthetic task's fixed 11–31 lag-band copy prior. Therefore, **this Stage-1 probe does NOT test whether real LLMs contain shifted relays.** It tests the concrete precursor question:

> **Across real open-checkpoint Transformer pretraining trajectories, does a content-independent component `ε₀(t)` emerge in Layer-0's attention input? When does it appear, which architectural source generates it (token-embedding common mean, normalization bias, or `<BOS>` position), and does its timing track Layer-0 content-independent positional attention?**

### Pre-Committed Interpretation Rules (Mandatory, Non-Negotiable)
1. **Family-by-family reporting first:** Every model family (`Pythia`, `OLMo-1`, `OLMo-2`) is reported independently to answer *"does `ε₀(t)` exist, when does it rise, and where does it come from?"* without bundling results with Stage-1 Candidate #1, Candidate #2, or the synthetic copying paper.
2. **Strict consistency bar:** Only if the pre-registered predictions (§6) pass in **at least two independent model families** *and* the 3-way source decomposition points to a shared handle source may we write *"consistent with the handle mechanism in the copying study"*—never *"the same mechanism"*.
3. **Null results are valid outcomes:** If real models show negligible `ε₀(t)` (`< 0.02` throughout training), flat trajectories, or Layer-0 positional attention decoupled from `ε₀(t)`, we report that cleanly as evidence that the Layer-0 handle is specific to the synthetic toy regime.

---

## 2. Target Architectures, Live-Verified Topologies, and Checkpoint Grids

All model configs, normalization modules, bias flags, special token IDs, and branch revisions below were verified live against the HuggingFace Hub API on `2026-12-15`.

### 2.1 Three-Family Architectural Comparison (Why This Trio Is a Natural Ablation)

| Family | HF Model(s) | Layer-0 Attention Input `x_in` | Pre-Attn Norm Bias (`β`) | QKV Attention Bias (`b_Q, b_K`) | RoPE Coverage & Base | Document Boundary Token (`t = 0`) |
|---|---|---|---|---|---|---|
| **Pythia** (`gpt_neox`) | `pythia-{70m,160m,410m}` (base + `seed1..3`) + `pythia-1b` (**13 models**) | `LayerNorm(h₀; γ, β)` (Pre-LN, parallel residual) | **YES** (`input_layernorm.bias`) | **YES** (`query_key_value.bias`) | **Partial 25%** (`θ = 10⁴`; 75% unrotated) | `<\|endoftext\|>` (`bos_token_id = eos_token_id = 0`) |
| **OLMo-1** (`olmo`) | `allenai/OLMo-1B-0724-hf` (**1 model**) | `OlmoLayerNorm(h₀)` (**non-parametric** Pre-LN, no `γ`, no `β`) | **NO** (`β ≡ 0`) | **NO** (`attention_bias = False`) | **Full 100%** (`θ = 10⁴`) | `<\|endoftext\|>` (`eos_token_id = 50279`; `bos_token_id = None` in HF config!) |
| **OLMo-2** (`olmo2`) | `allenai/OLMo-2-0425-1B` (**1 model**) | Raw `h₀ = embed_tokens(ids)` (**Post-RMSNorm**, no pre-attn norm) | **NO** (`β ≡ 0`) | **NO** (`attention_bias = False`; bias-free `q_norm`/`k_norm`) | **Full 100%** (`θ = 5×10⁵`) | `<\|endoftext\|>` (`bos_token_id = eos_token_id = 100257`) |

**Two critical architectural subtleties captured explicitly by this design:**
1. **Separator-token parity fix:** In `allenai/OLMo-1B-0724-hf`, `tokenizer.bos_token_id` is `None` while `eos_token_id = 50279` (`<|endoftext|>`) serves as the document boundary during Dolma packing. The old Stage-1 scanner (`scan_checkpoint.py` L142) silently omitted `t = 0` `<|endoftext|>` on OLMo-1 while prepending it on Pythia and OLMo-2. Here, we standardize `sep_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id` (`0`, `50279`, `100257`) and evaluate **both** `with_bos` (prepending `sep_id` at `t = 0` for all three families) and `no_bos` (same sequences without `sep_id`).
2. **Pythia's `query_key_value.bias` and partial RoPE:** Beyond `input_layernorm.bias`, Pythia also has additive `b_Q, b_K` biases and 75% unrotated head dimensions, whereas OLMo-1 and OLMo-2 have zero attention biases and 100% RoPE. We therefore measure **Layer-0 attention input `x_in`** as the primary observable (§4.1) *and* **pre-RoPE `Q, K` space** (after `q_norm`/`k_norm` in OLMo-2) as a mandatory secondary observable (§4.2) so `qkv.bias` handles cannot hide unseen.

### 2.2 Frozen Checkpoint Grids (CPU-Only on `s82`, Total `314` Checkpoints)

To get sharp early onset timing within the 1-week budget (pure Layer-0/1 forward pass + full-model attention pass takes seconds per checkpoint on `s82`, zero backward passes, zero ablation loops):

- **Pythia Primary Scale Ladder (`pythia-70m`, `160m`, `410m`, `1b` — 4 base models × 26 checkpoints = 104):**
  - Ultra-early log grid (11): `step0, step1, step2, step4, step8, step16, step32, step64, step128, step256, step512` (`0 → 1.07B` tok)
  - Early-to-mid (10): `step1000, step2000, step3000, step4000, step6000, step8000, step12000, step16000, step25000, step40000` (`2.1B → 84B` tok)
  - Mid-to-late (5): `step64000, step80000, step96000, step128000, step143000` (`134B → 300B` tok)
- **Pythia Multi-Seed Replication (`70m-seed{1,2,3}`, `160m-seed{1,2,3}`, `410m-seed{1,2,3}` — 9 models × 18 checkpoints = 162):**
  - `step0, step4, step16, step64, step128, step256, step512, step1000, step2000, step4000, step8000, step16000, step32000, step64000, step80000, step96000, step128000, step143000` (all 9 repos live-verified on HF; `pythia-1b` has no public multi-seed repos).
- **OLMo-1B-0724-hf (`allenai/OLMo-1B-0724-hf` — 28 checkpoints, live-verified):**
  - Dense early window (10): `step0-tokens0B, step1000-tokens2B, step2000-tokens4B, step3000-tokens6B, step4000-tokens8B, step5000-tokens10B, step6000-tokens12B, step8000-tokens16B, step10000-tokens20B, step12000-tokens25B`
  - Mid + matched 300B + 3T tail (18): `step16000-tokens33B, step20000-tokens41B, step25000-tokens52B, step32000-tokens67B, step40000-tokens83B, step50000-tokens104B, step64000-tokens134B, step80000-tokens167B, step96000-tokens201B, step112000-tokens234B, step128000-tokens268B, step143000-tokens299B, step200000-tokens419B, step300000-tokens628B, step500000-tokens1048B, step750000-tokens1572B, step1000000-tokens2096B, step1454000-tokens3048B`
- **OLMo-2-0425-1B (`allenai/OLMo-2-0425-1B` — 20 checkpoints, live-verified):**
  - All available early points + matched 300B + 4T tail: `stage1-step0-tokens0B, stage1-step300-tokens1B, stage1-step10000-tokens21B, stage1-step20000-tokens42B, stage1-step23100-tokens49B, stage1-step30000-tokens63B, stage1-step40000-tokens84B, stage1-step50000-tokens105B, stage1-step60000-tokens126B, stage1-step70000-tokens147B, stage1-step80000-tokens168B, stage1-step100000-tokens210B, stage1-step120000-tokens252B, stage1-step140000-tokens294B, stage1-step200000-tokens420B, stage1-step300000-tokens630B, stage1-step500000-tokens1049B, stage1-step1000000-tokens2098B, stage1-step1500000-tokens3146B, stage1-step1907359-tokens4001B`
  - *Explicit resolution caveat:* `OLMo-2-0425-1B` has no public checkpoints between `step300` (`0.6B` tok) and `step10000` (`21B` tok), and `OLMo-1B-0724-hf` starts at `step1000` (`2B` tok). Fine sub-1B-token onset ordering (P3a) is therefore tested primarily on Pythia's 13 trajectories, while OLMo-1 and OLMo-2 are scored at their available token grids without extrapolating inside unobserved gaps.

---

## 3. Evaluation Corpora & Dual-Corpus / Random-Token Controls

Directly addressing the §3.5 sample-sensitivity concern (Stage 1 originally relied on a single 32-passage set), every checkpoint is evaluated on **four deterministic input batches** (fixed sequence length `T = 128`, `B = 32` sequences = `4,096` tokens per batch, `fp32` computations):

1. **`D_core_bos` (Primary):** The existing 32 frozen expository passages (`scripts/v3/probes.py::CORE_PASSAGES`), with each model's `sep_id` prepended at `t = 0` (`t = 1..127` content tokens).
2. **`D_core_nobos` (Causal `<BOS>` inference control):** The exact same 32 passages tokenized without prepending `sep_id` (`t = 0..127` all content tokens).
3. **`D_alt_bos` (Disjoint second-corpus control):** A newly frozen set of **32 disjoint, stylistically varied passages** (mixing narrative fiction, conversational dialogue, code/technical snippets, lists, and news-style prose—distinct from `CORE_PASSAGES`'s encyclopedic expository tone), with `sep_id` at `t = 0`. Every primary statistic is recomputed on `D_alt_bos` to rule out corpus-specific artifacts.
4. **`D_rand_bos` (Content-free IID token control):** 32 sequences with `sep_id` at `t = 0` and interior tokens `t = 1..127` drawn uniformly IID (fixed seed `20261215`) from each model's non-special vocabulary (`[100, vocab_size - 200]` excluding special tokens), directly testing whether Layer-0's offset attention profile persists with zero linguistic content (analogous to Figure 2A of `draft_v6.md`).

---

## 4. Exact Mathematical Definitions of Observables

All tensors are cast to `fp32` before computing norms, means, and KL divergences. Let $X \in \mathbb{R}^{B \times T \times d}$ denote the **exact tensor entering Layer-0 attention** (`h_0` for OLMo-2; `input_layernorm(h_0)` for Pythia and OLMo-1).

### 4.1 Layer-0 Input Content-Independent Energy Share `ε₀(t)` & Exact 3-Way Source Decomposition

Define the interior (`t = 1..T-1`) and all-position (`t = 0..T-1`) second-moment energies:
$$E_{\text{int}} = \frac{1}{B(T-1)} \sum_{b=0}^{B-1} \sum_{p=1}^{T-1} \|X[b,p]\|_2^2, \qquad E_{\text{all}} = \frac{1}{BT} \sum_{b=0}^{B-1} \sum_{p=0}^{T-1} \|X[b,p]\|_2^2.$$

1. **Primary interior handle share `ε₀^{int}` (sequence-length invariant) + unbiased cross-passage estimator `ε̂₀^{int}`:**
   Let $\mu_{\text{int}} = \frac{1}{B(T-1)} \sum_{b, p \ge 1} X[b, p]$ and let $\bar{X}_b^{\text{int}} = \frac{1}{T-1} \sum_{p=1}^{T-1} X[b, p]$ be passage $b$'s interior mean.
   $$\varepsilon_0^{\text{int}} \equiv \frac{\|\mu_{\text{int}}\|_2^2}{E_{\text{int}}}, \qquad \hat{\varepsilon}_0^{\text{int}} \equiv \frac{\frac{1}{B(B-1)} \sum_{b \ne b'} \langle \bar{X}_b^{\text{int}},\, \bar{X}_{b'}^{\text{int}} \rangle}{E_{\text{int}}}.$$
   *Why both?* The plug-in $\varepsilon_0^{\text{int}}$ matches our copying-paper definition (`const_share_l0`) and satisfies exact closed decomposition below; the U-statistic $\hat{\varepsilon}_0^{\text{int}}$ removes finite-sample $1/B$ noise and within-passage topic autocorrelation (equals $0$ in expectation on zero-mean IID inputs). Primary decision thresholds (§6) use **$\hat{\varepsilon}_0^{\text{int}}$** (and report plug-in $\varepsilon_0^{\text{int}}$ alongside).

2. **Exact Closed Decomposition of Interior Sources (Source 1: Embedding Mean vs. Source 2: Normalization Bias):**
   Write $X[b, p] = U[b, p] + \beta$, where $\beta \in \mathbb{R}^d$ is `input_layernorm.bias` in Pythia and $\beta \equiv 0$ in OLMo-1 / OLMo-2, and $U[b, p]$ is the zero-bias normalized (or raw, in OLMo-2) token embedding. Then $\mu_{\text{int}} = \mu_U + \beta$ identically, giving an **exact additive partition of $\varepsilon_0^{\text{int}}$** (closure error $< 10^{-6}$):
   $$\varepsilon_0^{\text{int}} = \underbrace{\frac{\|\mu_U\|_2^2}{E_{\text{int}}}}_{s_{\text{emb}}^{\text{int}}} + \underbrace{\frac{\|\beta\|_2^2}{E_{\text{int}}}}_{s_{\text{bias}}^{\text{int}}} + \underbrace{\frac{2\langle \mu_U, \beta\rangle}{E_{\text{int}}}}_{s_{\text{cross}}^{\text{int}}}.$$
   We also record:
   - **Norm-bias share of the interior handle:** $f_{\text{bias}} \equiv \|\beta\|_2^2 / (\|\mu_U\|_2^2 + \|\beta\|_2^2 + 10^{-30})$ and alignment $\cos(\mu_U, \beta)$;
   - **Raw pre-norm embedding mean share (corpus & full vocabulary):** $\varepsilon_{\text{raw\_emb}}^{\text{corpus}} = \|\mathbb{E}_{b,p\ge 1}[h_0]\|_2^2 / \mathbb{E}_{b,p\ge 1}[\|h_0\|_2^2]$ and $\varepsilon_{\text{raw\_emb}}^{\text{vocab}} = \|\mathbb{E}_{v \in V}[W_E[v]]\|_2^2 / \mathbb{E}_{v \in V}[\|W_E[v]\|_2^2]$ (separates Zipfian token-frequency weighting from uniform embedding-matrix drift).

3. **Source 3 — `<BOS>` Position (`p = 0`) Contribution:**
   Under `with_bos`, $X[b, 0] \equiv x_{\text{bos}}$ is identical across all $B$ passages (100% content-independent at $p = 0$). We report three complementary quantities:
   - **Length-invariant `<BOS>` energy ratio:** $r_{\text{bos}} \equiv \|x_{\text{bos}}\|_2^2 / E_{\text{int}}$ (`r_bos ≈ 1` for an ordinary token; `r_bos ≫ 1` if `<BOS>` is a Layer-0 input outlier);
   - **Exact all-position additive partition (`T = 128`):**
     $$\varepsilon_0^{\text{all}} = \underbrace{\frac{(T-1) E_{\text{int}}}{T E_{\text{all}}} \varepsilon_0^{\text{int}}}_{\text{interior (emb + bias + cross)}} + \underbrace{\frac{\|x_{\text{bos}}\|_2^2}{T E_{\text{all}}}}_{s_{\text{bos}}^{\text{all}}\ (\text{BOS position } p=0)}$$
     (plus the unbiased position-by-position estimator $\hat{\varepsilon}_0^{\text{posall}} = \frac{1}{T E_{\text{all}}} \sum_{p=0}^{T-1} \frac{1}{B(B-1)}\sum_{b \ne b'} \langle X[b,p], X[b',p]\rangle$, which also checks whether any non-BOS position $p \ge 1$ carries position-locked energy);
   - **Inference-time `<BOS>` contrast:** Direct comparison of `D_core_bos` vs. `D_core_nobos` on all Layer-0 attention metrics (§4.3).

### 4.2 Secondary Q/K-Space Handle (`ε_Q^{int}, ε_K^{int}` Before RoPE)

To ensure Pythia's additive `query_key_value.bias` and OLMo-2's `q_norm`/`k_norm` do not create unmeasured handles, we extract pre-RoPE Layer-0 queries and keys $Q, K \in \mathbb{R}^{B \times H \times T \times d_h}$ (after `q_norm`/`k_norm` in OLMo-2, before applying rotary matrices) on `D_core_bos` (`t = 1..T-1`), and record:
- Interior constant energy share $\hat{\varepsilon}_Q^{\text{int}}, \hat{\varepsilon}_K^{\text{int}}$ (both across all $d_h$ dims, and for Pythia split into **RoPE dims `0..d_rot-1`** vs. **unrotated dims `d_rot..d_h-1`**!);
- Exact additive breakdown of $Q, K$ interior means into **linear projection $W_{Q/K} x_{\text{in}}$** vs. **attention bias $b_{Q/K}$** (for Pythia; `0` for OLMo-1/2).

### 4.3 Layer-0 Attention: Non-BOS Positional Allocation vs. `<BOS>` Attention

Evaluated over interior query positions $t \in [16, 127]$ (`112` queries per sequence, guaranteeing $\ge 16$ keys) on `D_core_bos`, `D_core_nobos`, `D_alt_bos`, and `D_rand_bos`:

1. **Non-BOS Positional Attention (Primary for Prediction P3 — cleanly separated from `<BOS>` per Xu 2026 `arXiv:2606.02378`):**
   On non-BOS keys $k \in [1, t]$, renormalize $\tilde{A}_{b,h}(t, k) = A_{b,h}(t, k) / (\sum_{k'=1}^t A_{b,h}(t, k') + 10^{-12})$ (and on `D_core_nobos`, evaluate over $k \in [0, t]$). Let $\bar{A}_h(t, k) = \frac{1}{B}\sum_b \tilde{A}_{b,h}(t, k)$ and $U_t(k) = 1/t$. By the **exact Pythagorean KL identity**:
   $$I_{\text{total}}(h) = \mathbb{E}_{b,t}\!\left[\mathrm{KL}(\tilde{A}_{b,h}(t,\cdot)\,\|\,U_t)\right] = \underbrace{\mathbb{E}_t\!\left[\mathrm{KL}(\bar{A}_h(t,\cdot)\,\|\,U_t)\right]}_{I_{\text{pos}}(h)\text{ (positional, nats)}} + \underbrace{\mathbb{E}_{b,t}\!\left[\mathrm{KL}(\tilde{A}_{b,h}(t,\cdot)\,\|\,\bar{A}_h(t,\cdot))\right]}_{I_{\text{content}}(h)\text{ (content, nats)}}.$$
   *(Finite-sample bias note: to ensure $I_{\text{pos}}(h)$ is not inflated by $B = 32$ sampling noise when attention is content-driven, we also compute the split-half / cross-validated positional KL and the **unbiased pre-softmax logit positional variance ratio** `pos_logit_share_nonbos_l0` matching `relay_lit_controls_wave7_s6.py` lines 277–285!)*
   - Primary scalar trajectory metrics for Layer 0:
     - **`I_pos_nonbos_l0`:** head-mean of $I_{\text{pos}}(h)$ in nats (plus head-max and fraction of heads with $I_{\text{pos}}(h) \ge 0.5$ nats);
     - **`pos_kl_share_nonbos_l0`:** $\sum_h I_{\text{pos}}(h) / (\sum_h I_{\text{total}}(h) + 10^{-12}) \in [0, 1]$;
     - **`pos_logit_share_nonbos_l0`:** unbiased cross-passage pre-softmax logit positional variance ratio over $k \in [1, t]$;
     - **Offset-band breakdown** (head-mean & head-max on raw $A$ and renormalized $\tilde{A}$): `self_l0` ($d=0$), `prev1_l0` ($d=1$), `local_1_4_l0` ($d \in [1,4]$), `mid_5_15_l0` ($d \in [5,15]$), `far_16plus_l0` ($d \ge 16, k \ge 1$);
     - **Random-token transfer:** `I_pos_nonbos_l0_rand` on `D_rand_bos`, and Pearson/cosine profile similarity `corr_real_rand_l0` between $\bar{A}_{\text{real}}$ and $\bar{A}_{\text{rand}}$ over relative offsets $d \in [0, 31]$.

2. **`<BOS>` Attention (`k = 0`, tracked separately):**
   - `bos_attn_l0_mean`, `bos_attn_l0_max`, `bos_head_frac_l0_gt03`, `bos_head_frac_l0_gt05` (directly checking Xu 2026's Layer-0 zero-BOS-sink floor across Pythia, OLMo-1, and newly OLMo-2).
   - **Free same-pass secondary context (does NOT enter primary P1–P3 pass/fail):** `ε̂₁^{int}(t)` at Layer-1 attention input (with same 3-way decomposition), `bos_attn_l1_mean`, `bos_attn_deep_mean` (mean over layers $l \ge 2$), and `outlier_pos0 / outlier_interior` at $h_0, h_1$ (allows post-hoc checking against Candidate #2 if warranted after Step 0).

---

## 5. Built-In Instrument Integrity Checks (`IC-H1` – `IC-H5`)

Every scanned checkpoint verifies and logs:
- **`IC-H1` (Exact Source Closure):** $|\varepsilon_0^{\text{int}} - (s_{\text{emb}}^{\text{int}} + s_{\text{bias}}^{\text{int}} + s_{\text{cross}}^{\text{int}})| < 10^{-6}$ and $|\varepsilon_0^{\text{all}} - (\frac{(T-1)E_{\text{int}}}{T E_{\text{all}}}\varepsilon_0^{\text{int}} + s_{\text{bos}}^{\text{all}})| < 10^{-6}$.
- **`IC-H2` (Hook & Q/K Identity):** On a 4-sequence check, feeding the hooked `x_in` through Layer-0's Q/K/RoPE computation reproduces HuggingFace's internal Layer-0 attention matrix `attns[0]` to `max_abs_err < 1e-4` (`fp32`).
- **`IC-H3` (KL Pythagorean Closure):** $|I_{\text{total}}(h) - (I_{\text{pos}}(h) + I_{\text{content}}(h))| < 10^{-5}$ for every head $h$.
- **`IC-H4` (Determinism & Zero-Mean Null Check):** Re-running `D_core_bos` gives `0.0` diff; running the U-statistic estimator on a synthetic IID $\mathcal{N}(0, I_d)$ tensor of shape `(32, 128, d)` gives $|\hat{\varepsilon}_0^{\text{int}}| < 0.002$ (confirming zero finite-sample inflation).
- **`IC-H5` (Dual-Corpus Consistency):** Log `|ε̂₀^{int}(D_core) - ε̂₀^{int}(D_alt)|` and `|I_pos(D_core) - I_pos(D_alt)|` at every checkpoint; flag any primary pass/fail verdict that flips between `D_core_bos` and `D_alt_bos`.

---

## 6. Pre-Registered Predictions, Falsification Rules, and Independent Forecasts

All pass/fail thresholds are **frozen below prior to running any checkpoint**. Primary decisions use `D_core_bos` and must replicate in direction and threshold on `D_alt_bos` to count as `PASS` (if `D_core_bos` and `D_alt_bos` disagree on a threshold, grade `CORPUS-SENSITIVE / UNCONFIRMED`).

### Prediction P1 — Early Rise of `ε̂₀^{int}(t)` Followed by Plateau or Decline
- **Test (evaluated per family separately):**
  - **PASS** for a family if: (i) at `step0`, $|\hat{\varepsilon}_0^{\text{int}}(0)| < 0.01$; (ii) $\max_t \hat{\varepsilon}_0^{\text{int}}(t) \ge 0.05$; (iii) the peak occurs within the first `25%` of total training tokens (Pythia `≤ 75B` / `step36k`, OLMo-1 `≤ 750B` [and checked inside matched `≤ 75B`], OLMo-2 `≤ 1,000B` [and checked inside matched `≤ 75B`]) *or* reaches `≥ 50%` of its global max within the first `10%` of tokens (`≤ 30B` on Pythia/matched window); and (iv) the final checkpoint does not exceed `1.10×` the early peak (plateau or decline).
  - **FAIL / NULL (valid outcome per Rule 3):** $\max_t \hat{\varepsilon}_0^{\text{int}}(t) < 0.02$ (no material content-independent handle forms in Layer-0 input), OR `ε̂₀^{int}` stays flat until late training (never reaches `50%` of peak within the first `25%` of tokens). *(Values in `[0.02, 0.05)` are graded `WEAK / BORDERLINE`.)*

### Prediction P2 — Architectural Source Contrast (Pythia Norm Bias vs. Bias-Free OLMo-2 & OLMo-1)
- **Test (two explicit sub-criteria):**
  - **P2a (Pythia bias share):** Across Pythia's 13 trajectories, median norm-bias share of the interior handle $f_{\text{bias}} = \|\beta\|^2 / (\|\mu_U\|^2 + \|\beta\|^2)$ at peak $\hat{\varepsilon}_0^{\text{int}}$ is **`≥ 0.25`** AND median $s_{\text{bias}}^{\text{int}} \ge 0.02$.
    - *Falsified if:* median $f_{\text{bias}} < 0.10$ or $s_{\text{bias}}^{\text{int}} < 0.01$ (meaning LayerNorm bias is negligible even in Pythia).
  - **P2b (OLMo-2 vs. Pythia-1B at matched `0–300B` tokens):** In `OLMo-2-0425-1B` (bias-free Post-RMSNorm), either (i) peak $\hat{\varepsilon}_0^{\text{int}}$ over `0–300B` tokens is **`≤ 0.50×`** `Pythia-1B`'s peak, **OR** (ii) its half-peak onset token count $t_{50}(\hat{\varepsilon}_0^{\text{int}})$ is **`≥ 2.0×`** `Pythia-1B`'s. *(Separately report `OLMo-1B-0724-hf` vs. `Pythia-1B` over `0–300B` tokens to isolate bias removal within Pre-LN.)*
    - *Falsified if:* `OLMo-2-1B` reaches `> 0.50×` `Pythia-1B`'s peak (with `Pythia-1B ≥ 0.05`) AND rises within `< 2.0×` of `Pythia-1B`'s onset tokens.

### Prediction P3 — Temporal Link Between `ε̂₀^{int}(t)` Rise and Layer-0 Non-BOS Positional Attention
- **Test (evaluated separately on `I_pos_nonbos_l0` and `bos_attn_l0`):**
  - **P3a (Pythia high-resolution early onset & correlation across 13 trajectories, `step0..step16000`):**
    On trajectories where both $\max \hat{\varepsilon}_0^{\text{int}} \ge 0.02$ and $\max I_{\text{pos}}^{\text{nonbos}} \ge 0.30$ nats:
    1. Log-interpolated half-peak onset satisfies $t_{50}(\hat{\varepsilon}_0^{\text{int}}) \le 1.5 \times t_{50}(I_{\text{pos}}^{\text{nonbos}})$ (i.e., `ε̂₀` rises before or contemporaneously with Layer-0 positional attention, not lagging far behind) in **`≥ 10/13`** trajectories; AND
    2. Early-window (`step0..step16000`) Spearman rank correlation $\rho_S(\hat{\varepsilon}_0^{\text{int}}(t),\, I_{\text{pos}}^{\text{nonbos}}(t)) \ge 0.60$ (median across the 13 trajectories, with `≥ 10/13` positive).
    - *Falsified if:* Layer-0 positional attention reaches half-peak strictly before `ε̂₀` ($t_{50}(I_{\text{pos}}) < 0.5 \times t_{50}(\hat{\varepsilon}_0^{\text{int}})$) in `> 50%` of trajectories, OR median early Spearman $\rho_S < 0.40$.
  - **P3b (Cross-family check & random-token transfer):**
    Report the same Spearman correlation $\rho_S$ and onset ordering separately for `OLMo-1B` (`0–300B`) and `OLMo-2-1B` (`0–300B`, noting coarse early grid), plus `corr_real_rand_l0` on `D_rand_bos` at peak `I_pos_nonbos_l0`. If `OLMo-2-1B` forms strong Layer-0 positional attention ($\max I_{\text{pos}}^{\text{nonbos}} \ge 0.50$ nats) while $\max \hat{\varepsilon}_0^{\text{int}} < 0.02$, **P3 is falsified as a cross-family requirement** (showing real RoPE+QK-Norm models form Layer-0 positional heads without an `x_in` handle).
  - **P3c (Layer-0 BOS attention control — separated per Xu 2026 `arXiv:2606.02378`):**
    Report `bos_attn_l0_mean`, `bos_attn_l0_max`, and `bos_head_frac_l0_gt05` alongside `bos_attn_deep_mean` ($l \ge 2$). Note explicitly whether `OLMo-2-1B` shares the zero Layer-0 BOS-sink floor reported for Pythia-1B and OLMo-1B in `2606.02378`.

### Side-by-Side Independent Pre-Launch Forecasts (Committed Before Execution)

| Prediction | Advisor Claude (`1f03ad4` / `40dd679`, directional) | Antigravity (Independent Quantitative Forecast) |
|---|---|---|
| **P1: `ε̂₀^{int}(t)` rise** | Rises early, then stabilizes or declines (if near 0, valid null result). | **Pythia:** **PASS** — peaks `0.08–0.45` inside `step64–step8k` across ≥ 11/13 trajectories, then plateaus/modestly declines. **OLMo-1B:** **WEAK/BORDERLINE** (`0.02–0.12`, embedding mean only). **OLMo-2-1B:** **LOW/NULL** (`0.005–0.08`, raw un-normed embedding mean only); `r_bos` stays `< 3×` at `h₀`. |
| **P2: Source contrast** | Pythia `ε₀` has substantial norm-bias share; bias-free OLMo-2 is lower or later. | **P2a PASS:** Pythia `f_bias ∈ [0.25, 0.75]` at peak, with `qkv.bias` providing a strong additional Q/K handle (`ε̂_Q, ε̂_K > ε̂₀`). **P2b PASS:** OLMo-2-1B and OLMo-1B peak `ε̂₀^{int}` both `≤ 0.5×` Pythia-1B. |
| **P3: Timing vs. L0 positional attn** | `ε₀` rise correlates with / precedes Layer-0 positional attention. | **Split forecast (high falsification risk!):** **P3a PASS in Pythia** (median early `ρ_S ≥ 0.65`, `≥ 10/13` rise together/preceding; `corr_real_rand_l0 ≥ 0.70` at peak). **P3b FAILS as cross-family requirement in OLMo-2:** predict `OLMo-2-1B` STILL builds strong Layer-0 local/previous-token heads (`I_pos_nonbos_l0 ≥ 0.50` nats) despite low `ε̂₀^{int}`, via `q_norm/k_norm` + RoPE. **P3c:** `bos_head_frac_l0_gt05 == 0` in Pythia-1B and OLMo-1B (replicating `2606.02378`), and `< 0.15` in OLMo-2-1B; `with_bos` vs `no_bos` alters `I_pos_nonbos_l0` minimally (`< 15%`). |

*(Advisor Claude may add numerical bounds to his column during spec review before execution starts.)*

---

## 7. Literature Audit Companion Checklist (Route B Gate — §1 & §3)

Before deciding at the 1-week checkpoint whether any surviving slice of Candidate #2 folds into Route C, we verify the 5 papers flagged in `1f03ad4`:
1. **Gallego-Feliciano et al. (2025, `arXiv:2508.03616v2`):** Pythia 14M–12B layer-wise massive activations; peaked log-exponential fit $f(t) = A e^{-\lambda x}\log(x) + K$ already documents early/late-layer rise-and-fall. *(Stage-1 report claim already retracted.)*
2. **McClendon et al. (2026, `arXiv:2610.00423v2`):** Weight decay + AdamW causally control massive-activation rise/decay and late competitive consolidation onto few channels.
3. **Gu et al. (2024, `arXiv:2410.10781v2`):** Attention sinks emerge dynamically during pretraining on both real and random tokens, act as softmax-driven key biases, and depend on LR / weight decay / architecture.
4. **Xu (2026, `arXiv:2606.02378v2`):** Tracks induction, previous-token, and BOS-attractor heads across Pythia-1B, OLMo-1B-0724-hf, and OLMoE-1B-7B; establishes **zero BOS-sink heads in Layers 0–1 across all revisions**, OLMo-1B's sharp BOS-sink phase transition (`~7% → ~70%`), and 10–20× earlier induction emergence.
5. **Zhu et al. (2026, `arXiv:2611.23508v1`):** Inference-time `BOS Summary` relaxing causal mask on BOS query row (does not study pretraining handle emergence).

---

## 8. Planned Implementation & Deliverables (Only After Step 0 + Spec Sign-Off)

- **Script:** `scripts/v3/scan_handle_probe.py` (standalone, compact, reusing `UnifiedAdapter` and `CORE_PASSAGES` plus frozen `ALT_PASSAGES`, NUMA-pinned multi-worker CPU execution on `s82`, per-job HF cache eviction so disk stays `< 20 GB`).
- **Smoke test first:** Run on 3 verification checkpoints (`pythia-70m@step0/step1000`, `OLMo-1B-0724-hf@step1000-tokens2B`, `OLMo-2-0425-1B@stage1-step300-tokens1B`) and confirm 100% pass on `IC-H1..IC-H5` before launching the 314-checkpoint sweep.
- **Committed outputs:** Per-checkpoint JSON summary table `docs/results/v3_stage1_handle/handle_probe_results.json` (compact, `< 5 MB`, every checkpoint row reproducible), summary scorecard `docs/results/v3_stage1_handle/handle_probe_scorecard.json`, and 3-family comparison figure.
