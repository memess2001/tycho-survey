# Tycho Survey `v3` — Stage 1 Route-C Pre-Registered Specification (`v0.2.1`): Layer-0 Content-Independent Handle (`ε₀(t)`, Q/K `H(t)`) & Positional Attention Across Pretraining

> **Parent Plan & Reviews:** [notes/v3_restart_route_choice_2026-12-15.md](../notes/v3_restart_route_choice_2026-12-15.md) (`1f03ad4` / `40dd679`) and [notes/v3_step0_audit_and_handle_spec_review_2026-12-15.md](../notes/v3_step0_audit_and_handle_spec_review_2026-12-15.md) (`9098056` & `5e08ac1`, Advisor Claude).
> **Status:** **`v0.2.1` — APPROVED FOR SMOKE TEST (`5e08ac1` §5).** Step-0 gate passed (`9098056`); all 3 `v0.2` revisions and 5 SHA-256 digests verified (`5e08ac1`); `IC-H6` updated to the noise-calibrated χ² criterion below. Smoke test runs next (reporting exact `IC-H1..H6` numbers for advisor sign-off before launching the full 314-checkpoint sweep).
> **Timebox:** **1 week** from execution start (review checkpoint: `2026-12-22`).

---

## 1. Scientific Scope & Three Pre-Committed Interpretation Rules (`40dd679` §3.5)

In our synthetic two- and four-layer copying study (`docs/paper_relay/draft_v6.md`, `1ed0fad`), RoPE Transformers with zero-initialized biases and no `<BOS>` token kept Layer-0 content-independent input energy near `~2%` (`ε₀ ≈ 0.02`), whereas adding a constant handle or `<BOS>` raised `ε₀` and drove Layer 0 into positional attention—and zeroing the token-embedding mean caused `blocks.0.ln1.bias` to rebuild an equivalent handle after step 1,000.

Real autoregressive language models lack the synthetic task's fixed 11–31 lag-band copy prior. **This Stage-1 probe does NOT test whether real LLMs contain shifted relays.** It tests the concrete precursor question:

> **Across real open-checkpoint Transformer pretraining trajectories, does a content-independent handle emerge in Layer-0's attention input (`ε₀(t)`) and pre-RoPE Q/K space (`H(t)`), where does it come from (token-embedding common mean, normalization bias, QKV bias, `q_norm`/`k_norm`, or `<BOS>` position), and how much of Layer-0's positional attention does it explain (`S_h`)?**

### Pre-Committed Interpretation Rules (Mandatory, Non-Negotiable)
1. **Family-by-family reporting first:** Every model family (`Pythia`, `OLMo-1`, `OLMo-2`) is reported independently to answer *"does a handle exist, when does it rise, and where does it come from?"* without bundling results with Stage-1 Candidate #1, Candidate #2, or the synthetic copying paper.
2. **Strict consistency bar:** Only if the pre-registered predictions (§6) pass in **at least two independent model families** *and* source decomposition points to a shared handle source may we write *"consistent with the handle mechanism in the copying study"*—never *"the same mechanism"*.
3. **Null results are valid outcomes:** If real models show negligible `ε₀(t)` (`< 0.02`), flat trajectories, or real-text Layer-0 positional attention dominated by token co-occurrence (`S_h < 0.50`) rather than the content-independent handle, we report that cleanly as evidence that the handle mechanism is specific to the synthetic toy regime.

---

## 2. Target Architectures, Verified Weight-Decay Rules, and Checkpoint Grids

All model configs, `transformers 5.24.1` forward methods (verified on `s82`), official training weight-decay configs, tokenizer special IDs, and HuggingFace branch revisions below were verified live on `2026-12-15`.

### 2.1 Three-Family Architectural & Weight-Decay Comparison

| Family | HF Model(s) | Layer-0 Attn Input `x_in` | Norm Bias (`β`) & WD | QKV Bias (`b_Q, b_K`) & WD | `embed_tokens` WD | RoPE & Boundary Token (`t = 0`) |
|---|---|---|---|---|---|---|
| **Pythia** (`gpt_neox`) | `pythia-{70m,160m,410m}` (base + `seed1..3`) + `pythia-1b` (**13 models**) | `LayerNorm(h₀; γ, β)` (Pre-LN, parallel residual) | **YES** (`input_layernorm.bias`); **`wd = 0.0`** | **YES** (`query_key_value.bias`); **`wd = 0.0`** | **`wd = 0.1`** | Partial **25%** (`θ = 10⁴`; 75% unrotated); `sep_id = 0` (`<\|endoftext\|>`) |
| **OLMo-1** (`olmo`) | `allenai/OLMo-1B-0724-hf` (**1 model**) | `OlmoLayerNorm(h₀)` (**non-parametric** Pre-LN: no `γ`, no `β`) | **NO** (`β ≡ 0`) | **NO** (`include_bias = false`) | **`wd = 0.0`** (`decay_embeddings: false` default) | Full **100%** (`θ = 10⁴`); `sep_id = 50279` (`eos_token_id`; `bos_token_id = None` in HF!) |
| **OLMo-2** (`olmo2`) | `allenai/OLMo-2-0425-1B` (**1 model**) | Raw `h₀ = embed_tokens(ids)` (**Post-RMSNorm**, no pre-attn norm) | **NO** (`β ≡ 0`); `q_norm`/`k_norm` `RMSNorm` weights **`wd = 0.1`** | **NO** (`include_bias = false`) | **`wd = 0.0`** (`decay_embeddings: false`) | Full **100%** (`θ = 5×10⁵`); `sep_id = 100257` (`<\|endoftext\|>`) |

**Primary-source verification of weight-decay rules (crucial for interpreting P1 & P2):**
- **Pythia:** `EleutherAI/pythia/models/*/pythia-*.yml` sets `"weight-decay": 0.1`, and `EleutherAI/gpt-neox@v2.0/megatron/model/utils.py::get_params_for_weight_decay_optimization` excludes all `LayerNorm`/`RMSNorm`/`ScaleNorm` parameters and **all `bias` parameters** (`n == "bias"`) from weight decay (`wd = 0.0`), while **leaving `embed_tokens` in the `wd = 0.1` group**.
- **OLMo-1 (`0724`):** `allenai/OLMo/configs/official-0724/OLMo-1B.yaml` sets `weight_decay: 0.1`, `layer_norm_with_affine: false`, `include_bias: false`, `bias_for_layer_norm: false`; inheriting `olmo/config.py::OptimizerConfig` defaults `decay_norm_and_bias: false` and **`decay_embeddings: false`** (`wd = 0.0` on embeddings).
- **OLMo-2 (`0425`):** `allenai/OLMo/configs/official-0425/OLMo2-1B-stage1.yaml` sets `weight_decay: 0.1`, `include_bias: false`, `bias_for_layer_norm: false`, **`decay_norm_and_bias: true`** (`wd = 0.1` on `q_norm`/`k_norm`/post-norm weights), and **`decay_embeddings: false`** (`wd = 0.0` on embeddings).
- **Interpretive implication disclosed upfront:** Because Pythia leaves `input_layernorm.bias` and `qkv.bias` **un-decayed** while decaying `embed_tokens` at `0.1`, Pythia biases may drift upward throughout training (potentially causing P1's plateau/decline clause (iv) to fail even when a strong early handle forms), and any Pythia vs. OLMo difference in P2 reflects **both** architectural bias presence and this optimizer weight-decay asymmetry.

### 2.2 Frozen Checkpoint Grids (CPU-Only on `s82`, Total `314` Checkpoints)

- **Pythia Primary Scale Ladder (`pythia-70m`, `160m`, `410m`, `1b` — 4 base models × 26 checkpoints = 104):**
  - Ultra-early log grid (11): `step0, step1, step2, step4, step8, step16, step32, step64, step128, step256, step512` (`0 → 1.07B` tok)
  - Early-to-mid (10): `step1000, step2000, step3000, step4000, step6000, step8000, step12000, step16000, step25000, step40000` (`2.1B → 84B` tok)
  - Mid-to-late (5): `step64000, step80000, step96000, step128000, step143000` (`134B → 300B` tok)
- **Pythia Multi-Seed Replication (`70m-seed{1,2,3}`, `160m-seed{1,2,3}`, `410m-seed{1,2,3}` — 9 models × 18 checkpoints = 162):**
  - `step0, step4, step16, step64, step128, step256, step512, step1000, step2000, step4000, step8000, step16000, step32000, step64000, step80000, step96000, step128000, step143000` (all 9 repos live-verified on HF; `pythia-1b` has no public multi-seed repos).
- **OLMo-1B-0724-hf (`allenai/OLMo-1B-0724-hf` — 28 checkpoints):**
  - `step0-tokens0B, step1000-tokens2B, step2000-tokens4B, step3000-tokens6B, step4000-tokens8B, step5000-tokens10B, step6000-tokens12B, step8000-tokens16B, step10000-tokens20B, step12000-tokens25B, step16000-tokens33B, step20000-tokens41B, step25000-tokens52B, step32000-tokens67B, step40000-tokens83B, step50000-tokens104B, step64000-tokens134B, step80000-tokens167B, step96000-tokens201B, step112000-tokens234B, step128000-tokens268B, step143000-tokens299B, step200000-tokens419B, step300000-tokens628B, step500000-tokens1048B, step750000-tokens1572B, step1000000-tokens2096B, step1454000-tokens3048B`.
- **OLMo-2-0425-1B (`allenai/OLMo-2-0425-1B` — 20 checkpoints):**
  - `stage1-step0-tokens0B, stage1-step300-tokens1B, stage1-step10000-tokens21B, stage1-step20000-tokens42B, stage1-step23100-tokens49B, stage1-step30000-tokens63B, stage1-step40000-tokens84B, stage1-step50000-tokens105B, stage1-step60000-tokens126B, stage1-step70000-tokens147B, stage1-step80000-tokens168B, stage1-step100000-tokens210B, stage1-step120000-tokens252B, stage1-step140000-tokens294B, stage1-step200000-tokens420B, stage1-step300000-tokens630B, stage1-step500000-tokens1049B, stage1-step1000000-tokens2098B, stage1-step1500000-tokens3146B, stage1-step1907359-tokens4001B`.
  - *Resolution caveat:* `OLMo-2-0425-1B` has no public checkpoints between `step300` (`~0.6B` tok) and `step10000` (`21B` tok), and `OLMo-1B` starts at `step1000` (`2B` tok). Fine early onset ordering (P3a) is therefore tested strictly on Pythia's 13 trajectories.

---

## 3. Frozen Evaluation Corpora, `D_rand` Generator, and SHA-256 Digests

All inputs are frozen in **[scripts/v3/handle_probe_inputs.py](../scripts/v3/handle_probe_inputs.py)** and committed **prior to any production run**. Sequence length is fixed at **`T = 112`** across all four batches (verified live on `s82` against all three HF tokenizers: `CORE_PASSAGES` min length `114` tokens, `ALT_PASSAGES` min length `143` tokens — **`0/64` passages wrap or self-repeat** across any tokenizer!).

1. **`D_core_bos` (`32 × 112`, Primary):** `CORE_PASSAGES` (`32` expository passages from `scripts/v3/probes.py`), prepending each family's `sep_id` (`0` / `50279` / `100257`) at `t = 0`.
2. **`D_core_nobos` (`32 × 112`, `<BOS>` inference control):** Exact same 32 passages without prepending `sep_id`.
3. **`D_alt_bos` (`32 × 112`, Disjoint multi-genre corpus control):** `ALT_PASSAGES` (`32` brand-new passages spanning fiction, dialogue, Python/SQL/shell code, recipes, journalism, checklists, math proofs, memos, legal clauses, reviews, and Q&A), prepending `sep_id` at `t = 0`.
4. **`D_rand_bos` (`64 × 112`, Content-free IID token control & `IC-H6` testbed):** Generated deterministically with Python stdlib `random.Random(20261215)`, `sep_id` at `t = 0`, and interior tokens `t = 1..111` sampled uniformly IID from verified non-special ranges (verified `0` overlap with `tokenizer.all_special_ids` on `s82`):
   - `gpt_neox` (`Pythia`): `sep_id = 0`, range **`[2, 50253]`** (excludes special `{0, 1}` and GPT-NeoX padding/unused tail `>= 50254`).
   - `olmo` (`OLMo-1B-0724-hf`): `sep_id = 50279`, range **`[2, 50253]`** (excludes special `{1, 50279}`, pad `50280`, and unused tail).
   - `olmo2` (`OLMo-2-0425-1B`): `sep_id = 100257`, range **`[0, 100255]`** (excludes all cl100k special tokens `>= 100256`, incl. `100257`, `100277`).

### Frozen Canonical JSON SHA-256 Digests (Verified Before Execution)

| Frozen Input Object (`scripts/v3/handle_probe_inputs.py`) | Shape / Count | SHA-256 Digest |
|---|---|---|
| `CORE_PASSAGES` | `32` passages | `22a459a3da5f2b9cb0f5c1f00d5d576a917e99bd3dab8e5ed18ad01a2033ce43` |
| `ALT_PASSAGES` | `32` passages | `2be2645d4280052c2805169f0ca364011eb7b2e4b4d96945503c97820ab29074` |
| `D_rand_bos` (`gpt_neox`, seed `20261215`, `[2, 50253]`) | `64 × 112` IDs | `44e0668268b708f85a7783cd5e5256b1a147d12963edabd4639c39d08e9b1537` |
| `D_rand_bos` (`olmo`, seed `20261215`, `[2, 50253]`) | `64 × 112` IDs | `940f3e394778c09ce97f4e3f93cf132321b88ce2c0c65c5e03778638f2f2f428` |
| `D_rand_bos` (`olmo2`, seed `20261215`, `[0, 100255]`) | `64 × 112` IDs | `b58205b80fc7daa0c46570b0c45b4d3df9a6f0282e1d91962f91d4d1a532cfa7` |

---

## 4. Exact Mathematical Definitions of Observables

All norms, means, scores, and KL divergences are computed in `fp32`. Let $X \in \mathbb{R}^{B \times T \times d}$ denote the **exact tensor entering Layer-0 attention** (`h_0` for OLMo-2; `input_layernorm(h_0)` for Pythia and OLMo-1).

### 4.1 Input-Space Content-Independent Energy Share `ε₀(t)` & 3-Way Source Decomposition (Used for P1 & P2)

Define interior (`p = 1..T-1`) and all-position (`p = 0..T-1`) second-moment energies:
$$E_{\text{int}} = \frac{1}{B(T-1)} \sum_{b=0}^{B-1} \sum_{p=1}^{T-1} \|X[b,p]\|_2^2, \qquad E_{\text{all}} = \frac{1}{BT} \sum_{b=0}^{B-1} \sum_{p=0}^{T-1} \|X[b,p]\|_2^2.$$

1. **Primary interior handle share `ε₀^{int}` + unbiased cross-passage estimator `ε̂₀^{int}`:**
   Let $\mu_{\text{int}} = \frac{1}{B(T-1)} \sum_{b, p \ge 1} X[b, p]$ and $\bar{X}_b^{\text{int}} = \frac{1}{T-1}\sum_{p=1}^{T-1} X[b, p]$.
   $$\varepsilon_0^{\text{int}} \equiv \frac{\|\mu_{\text{int}}\|_2^2}{E_{\text{int}}}, \qquad \hat{\varepsilon}_0^{\text{int}} \equiv \frac{\frac{1}{B(B-1)} \sum_{b \ne b'} \langle \bar{X}_b^{\text{int}},\, \bar{X}_{b'}^{\text{int}} \rangle}{E_{\text{int}}}.$$
   Primary decision thresholds in P1–P2 use **$\hat{\varepsilon}_0^{\text{int}}$** (zero $1/B$ finite-sample bias and zero within-passage topic autocorrelation), reporting plug-in $\varepsilon_0^{\text{int}}$ alongside.

2. **Exact Closed Partition of Interior Sources (Source 1: Embedding Mean vs. Source 2: Normalization Bias):**
   Write $X[b, p] = U[b, p] + \beta$, where $\beta$ is `input_layernorm.bias` in Pythia ($\beta \equiv 0$ in OLMo-1/2) and $U[b, p]$ is the zero-bias normalized (or raw, in OLMo-2) token embedding. Then $\mu_{\text{int}} = \mu_U + \beta$ identically:
   $$\varepsilon_0^{\text{int}} = \underbrace{\frac{\|\mu_U\|_2^2}{E_{\text{int}}}}_{s_{\text{emb}}^{\text{int}}} + \underbrace{\frac{\|\beta\|_2^2}{E_{\text{int}}}}_{s_{\text{bias}}^{\text{int}}} + \underbrace{\frac{2\langle \mu_U, \beta\rangle}{E_{\text{int}}}}_{s_{\text{cross}}^{\text{int}}}.$$
   We also report $f_{\text{bias}} \equiv \|\beta\|_2^2 / (\|\mu_U\|_2^2 + \|\beta\|_2^2 + 10^{-30})$, $\cos(\mu_U, \beta)$, and raw pre-norm embedding mean shares on both corpus tokens ($\varepsilon_{\text{raw\_emb}}^{\text{corpus}}$) and unweighted full vocabulary ($\varepsilon_{\text{raw\_emb}}^{\text{vocab}}$).

3. **Source 3 — `<BOS>` Position (`p = 0`) Contribution:**
   Under `with_bos`, $X[b, 0] \equiv x_{\text{bos}}$ is constant across passages:
   - Length-invariant `<BOS>` energy ratio: $r_{\text{bos}} \equiv \|x_{\text{bos}}\|_2^2 / E_{\text{int}}$;
   - Exact all-position partition ($T = 112$): $\varepsilon_0^{\text{all}} = \frac{(T-1)E_{\text{int}}}{T E_{\text{all}}} \varepsilon_0^{\text{int}} + \frac{\|x_{\text{bos}}\|_2^2}{T E_{\text{all}}}$ (defining $s_{\text{bos}}^{\text{all}} \equiv \|x_{\text{bos}}\|_2^2 / (T E_{\text{all}})$), plus unbiased position-wise $\hat{\varepsilon}_0^{\text{posall}}$;
   - Direct `D_core_bos` vs. `D_core_nobos` comparison on all Layer-0 attention metrics.

### 4.2 Q/K-Space Handle Identity, Amplitude `H(t)`, Explainable Share `S_h(t)`, and Source Attribution (Used for P3 & `IC-H6`, per `9098056` §2.1 #1)

In Layer 0 of every RoPE Transformer (`Pythia`, `OLMo-1`, `OLMo-2`), pre-RoPE query $q_{h,t}$ depends only on token $x_t$ and pre-RoPE key $k_{h,s}$ depends only on $x_s$ (no positional embedding enters Layer 0). Splitting each head's pre-RoPE vectors on the rotary dimensions $0 \dots d_{\text{rot}}-1$ (after `q_norm`/`k_norm` in OLMo-2) into their interior cross-token means and zero-mean fluctuations, $q_{h,t} = \bar{q}_h + \tilde{q}_{h,t}$ and $k_{h,s} = \bar{k}_h + \tilde{k}_{h,s}$, the scaled attention score for lag $\Delta = t - s \in [1, 31]$ is:
$$s_h(t, s) = \frac{1}{\sqrt{d_h}} q_{h,t}^\top R(\Delta) k_{h,s} + \frac{1}{\sqrt{d_h}} q_{h,t}^{\text{nr}\top} k_{h,s}^{\text{nr}}$$
(where the unrotated term is absent in full-RoPE OLMo-1/2 and $\Delta$-independent in expectation in partial-RoPE Pythia).

- **Exact Mathematical Identity on `D_rand_bos` ($s \ne t$):** Because $\tilde{q}_{h,t}$ and $\tilde{k}_{h,s}$ are independent and zero-mean on IID random tokens:
  $$\mathbb{E}_{\text{rand}}[s_h(t, s)] = \underbrace{\frac{1}{\sqrt{d_h}} \bar{q}_h^\top R(\Delta) \bar{k}_h}_{\bar{s}_{\text{handle}, h}(\Delta)} + C_h^{\text{nr}}, \qquad \Delta = t - s \in [1, 31].$$
  On **real text**, one additional term appears: $\bar{s}_{\text{cooc}, h}(\Delta) \equiv \frac{1}{\sqrt{d_h}} \mathbb{E}_{\text{real}}[\tilde{q}_{h,t}^\top R(\Delta) \tilde{k}_{h,s}]$ (token co-occurrence at distance $\Delta$).

Evaluating empirical mean score profiles $\bar{s}_h(\Delta)$ over queries $t \in [32, 111]$ (`80` queries per sequence, so every lag $\Delta \in [1, 31]$ averages over an identical `80 × B` non-BOS pairs: `2,560` pairs on `D_core`/`D_alt`, `5,120` pairs on `D_rand`), we define:

1. **Per-head and Layer-0 mean Q/K handle amplitude $H(t)$:**
   $$H_h(t) \equiv \mathrm{Var}_{\Delta \in [1, 31]}\!\left(\bar{s}_{\text{handle}, h}(\Delta)\right), \qquad H(t) \equiv \frac{1}{H_{\text{heads}}} \sum_{h=1}^{H_{\text{heads}}} H_h(t),$$
   where $\bar{q}_h, \bar{k}_h$ are interior means over $p \in [1, 111]$ on the evaluated batch (`D_core_bos`, `D_alt_bos`, or `D_rand_bos`; we also log raw $\hat{\varepsilon}_Q^{\text{int}}, \hat{\varepsilon}_K^{\text{int}}$ split into rotary vs. unrotated dims).
2. **Real-text handle-explainable share $S_h(t)$:**
   $$S_h(t) \equiv \frac{\sum_{h=1}^{H_{\text{heads}}} \mathrm{Var}_{\Delta \in [1, 31]}\!\left(\bar{s}_{\text{handle}, h}(\Delta)\right)}{\sum_{h=1}^{H_{\text{heads}}} \mathrm{Var}_{\Delta \in [1, 31]}\!\left(\bar{s}_{\text{real}, h}(\Delta)\right)}.$$
   Because $\bar{s}_{\text{handle}}$ and $\bar{s}_{\text{cooc}}$ can constructively or destructively interfere ($S_h$ can exceed $1$ under cancellation), and because the denominator $\mathrm{Var}_\Delta(\bar{s}_{\text{real}, h})$ includes finite-sample estimation noise $\mathrm{mean}_\Delta(\mathrm{SE}_{\text{real}, h}^2)$ that biases raw $S_h$ downward when signal is weak (`5e08ac1` §5), we also report the noise-debiased share $S_h^{\text{debiased}} \equiv \frac{\sum_h \mathrm{Var}_\Delta(\bar{s}_{\text{handle}, h})}{\sum_h \max(\mathrm{Var}_\Delta(\bar{s}_{\text{real}, h}) - \mathrm{mean}_\Delta(\mathrm{SE}_{\text{real}, h}^2),\, 10^{-8})}$, exact variance-explained $R^2_{\text{handle}} \equiv 1 - \frac{\sum_h \mathrm{Var}_\Delta(\bar{s}_{\text{real}, h} - \bar{s}_{\text{handle}, h})}{\sum_h \mathrm{Var}_\Delta(\bar{s}_{\text{real}, h})}$, head-averaged cosine $\cos_\Delta(\bar{s}_{\text{handle}}, \bar{s}_{\text{real}})$, and per-head median $S_{h,\text{head}}$ over heads with $\mathrm{Var}_\Delta(\bar{s}_{\text{real}, h}) \ge 0.05$.
3. **Architecture-Specific Source Attribution of Q/K Handle $H(t)$:**
   - **OLMo-2 (`W_Q μ_E` vs. per-token `q_norm`/`k_norm`, per `9098056` §2.1 #1; note `q_norm`/`k_norm` are full `H·d_h` `Olmo2RMSNorm` applied prior to head reshaping, and `H_lin_only` and `H_demean` are non-additive counterfactuals per `5e08ac1` §5):**
     - **`H_lin_only`:** Freeze per-token RMS denominators of `q_norm` and `k_norm` at their interior median scalars (`rms_q_med`, `rms_k_med`, keeping learned `q_norm.weight`/`k_norm.weight`), isolating pure linear propagation of embedding mean $W_Q \mu_E, W_K \mu_E$.
     - **`H_demean`:** Subtract the interior embedding mean $h_0' = h_0 - \mu_E$ **before** `W_Q`/`q_norm` and `W_K`/`k_norm`, isolating pure nonlinear mean creation by per-token `q_norm`/`k_norm` on zero-mean inputs!
     - Also report pre-norm linear mean share $\hat{\varepsilon}_{Q,\text{pre}}$ vs. post-norm $\hat{\varepsilon}_Q$ (and same for $K$).
   - **Pythia (exact 3-way linear vector split):** Because Pythia has no QK-Norm, $\bar{q}_h = W_{Q,h}\mu_U + W_{Q,h}\beta + b_{Q,h}$ (and identically for $\bar{k}_h$) closes to $< 10^{-6}$. Report each component's vector norm share and single-source counterfactual handle amplitudes `H_emb_only`, `H_lnbias_only`, `H_qkvbias_only`.
   - **OLMo-1:** Pure linear propagation $\bar{q}_h = W_{Q,h}\mu_U$, $\bar{k}_h = W_{K,h}\mu_U$ (zero biases, no QK-Norm).

### 4.3 Layer-0 Attention: Non-BOS Positional Allocation vs. `<BOS>` Attention

Evaluated over interior queries $t \in [16, 111]$ (`96` queries per sequence) on `D_core_bos`, `D_core_nobos`, `D_alt_bos`, and `D_rand_bos`:

1. **Non-BOS Positional Attention (`I_pos_nonbos_l0`, cleanly separated from `<BOS>` per Xu 2026 `arXiv:2606.02378`):**
   On non-BOS keys $k \in [1, t]$ (or $k \in [0, t]$ on `D_core_nobos`), renormalize $\tilde{A}_{b,h}(t, k) = A_{b,h}(t, k) / (\sum_{k'=1}^t A_{b,h}(t, k') + 10^{-12})$, let $\bar{A}_h(t, k) = \frac{1}{B}\sum_b \tilde{A}_{b,h}(t, k)$ and $U_t(k) = 1/t$:
   $$I_{\text{total}}(h) = \mathbb{E}_{b,t}\!\left[\mathrm{KL}(\tilde{A}_{b,h}(t,\cdot)\,\|\,U_t)\right] = \underbrace{\mathbb{E}_t\!\left[\mathrm{KL}(\bar{A}_h(t,\cdot)\,\|\,U_t)\right]}_{I_{\text{pos}}(h)\text{ (positional, nats)}} + \underbrace{\mathbb{E}_{b,t}\!\left[\mathrm{KL}(\tilde{A}_{b,h}(t,\cdot)\,\|\,\bar{A}_h(t,\cdot))\right]}_{I_{\text{content}}(h)\text{ (content, nats)}}.$$
   We log head-mean **`I_pos_nonbos_l0`** (primary for P3), head-max, `pos_kl_share_nonbos_l0`, unbiased pre-softmax logit positional share `pos_logit_share_nonbos_l0`, offset-band means (`self`, `prev1`, `local_1_4`, `mid_5_15`, `far_16plus`), and `D_rand_bos` positional KL `I_pos_nonbos_l0_rand` + offset profile correlation `corr_real_rand_l0`.
2. **`<BOS>` Attention (`k = 0`) & Free Same-Pass Context:**
   - `bos_attn_l0_mean`, `bos_attn_l0_max`, `bos_head_frac_l0_gt03`, `bos_head_frac_l0_gt05`;
   - Secondary same-pass context (excluded from P1–P3 grading): Layer-1 input `ε̂₁^{int}(t)` (with 3-way split), `bos_attn_l1_mean`, `bos_attn_deep_mean` ($l \ge 2$), and `outlier_pos0 / outlier_interior` at $h_0, h_1$.

---

## 5. Built-In Instrument Integrity Checks (`IC-H1` – `IC-H6`)

Every scanned checkpoint verifies and logs:
- **`IC-H1` (Exact Input-Source Closure):** $|\varepsilon_0^{\text{int}} - (s_{\text{emb}}^{\text{int}} + s_{\text{bias}}^{\text{int}} + s_{\text{cross}}^{\text{int}})| < 10^{-6}$ and $|\varepsilon_0^{\text{all}} - (\frac{(T-1)E_{\text{int}}}{T E_{\text{all}}}\varepsilon_0^{\text{int}} + s_{\text{bos}}^{\text{all}})| < 10^{-6}$ (plus Pythia 3-way $\bar{q}_h, \bar{k}_h$ relative vector closure `< 1e-6`).
- **`IC-H2` (Hook & Attention Identity):** On a 4-sequence check, computing scaled RoPE attention from hooked `x_in` / `Q, K` reproduces HuggingFace's internal `attns[0]` to `max_abs_err < 1e-4` (`fp32`).
- **`IC-H3` (KL Pythagorean Closure):** $|I_{\text{total}}(h) - (I_{\text{pos}}(h) + I_{\text{content}}(h))| < 10^{-5}$ for every head $h$.
- **`IC-H4` (Determinism & Zero-Mean Null Check):** Repeated `D_core_bos` pass matches to `0.0`; U-statistic $\hat{\varepsilon}_0^{\text{int}}$ on synthetic IID $\mathcal{N}(0, I_d)$ `(32, 112, d)` has $|\hat{\varepsilon}_0^{\text{int}}| < 0.002$.
- **`IC-H5` (Dual-Corpus Consistency):** Log `|ε̂₀^{int}(D_core) - ε̂₀^{int}(D_alt)|`, `|H(D_core) - H(D_alt)|`, `|S_h(D_core) - S_h(D_alt)|`, and `|I_pos(D_core) - I_pos(D_alt)|`; flag any primary verdict that flips between `D_core_bos` and `D_alt_bos`.
- **`IC-H6` (Exact Layer-0 RoPE Identity on `D_rand_bos`, noise-calibrated per `5e08ac1` §5):** On `D_rand_bos` (`64 × 112`, `5,120` pairs per lag $\Delta \in [1, 31]$), for each sequence $b \in \{0,\dots,63\}$ and head $h$ compute the lag-centered score curve $\tilde{s}_{h,b}(\Delta) = s_{h,b}(\Delta) - \mathrm{mean}_{\Delta' \in [1,31]}(s_{h,b}(\Delta'))$, its across-sequence mean $\tilde{s}_{\text{rand}, h}(\Delta)$, and empirical across-sequence standard error $\mathrm{SE}_h(\Delta) = \mathrm{std}_b(\tilde{s}_{h,b}(\Delta), \text{ddof}=1)/\sqrt{64}$. Compare against the centered analytic curve $\tilde{s}_{\text{handle}, h}(\Delta) = \bar{s}_{\text{handle}, h}(\Delta) - \mathrm{mean}_\Delta(\bar{s}_{\text{handle}, h})$:
  1. Compute $\chi^2_h = \sum_{\Delta=1}^{31} \left(\frac{\tilde{s}_{\text{rand}, h}(\Delta) - \tilde{s}_{\text{handle}, h}(\Delta)}{\mathrm{SE}_h(\Delta) + 10^{-12}}\right)^2$ and upper-tail $p_{\chi^2, h} = 1 - F_{\chi^2_{30}}(\chi^2_h)$; **PASS** requires $p_{\chi^2, h} \ge 0.001 / H_{\text{heads}}$ (Bonferroni-adjusted at $\alpha = 0.001$ over $H_{\text{heads}}$ heads, df = 30) for every head $h$; AND
  2. For high-SNR heads with $\mathrm{Std}_\Delta(\tilde{s}_{\text{handle}, h}) \ge 10 \times \mathrm{mean}_\Delta(\mathrm{SE}_h(\Delta))$, Pearson $r(\tilde{s}_{\text{rand}, h}, \tilde{s}_{\text{handle}, h}) \ge 0.98$.
  - **Hard bug-stop:** Because `IC-H6` is a mathematical identity for Layer 0 across all three families, any failure halts analysis as an implementation bug. *(Note per `5e08ac1` §5: `D_rand_bos` uniformly samples rare tokens whose embeddings undergo `wd = 0.1` in Pythia; this affects comparative interpretation of `D_rand_bos` vs. real text, not the `IC-H6` identity itself.)*

---

## 6. Pre-Registered Predictions, Falsification Rules, and Side-by-Side Forecasts (`v0.2`)

Primary verdicts use `D_core_bos` and must replicate in direction and threshold on `D_alt_bos` to count as `PASS` (disagreement graded `CORPUS-SENSITIVE / UNCONFIRMED`).

### Prediction P1 — Early Rise of Input-Space `ε̂₀^{int}(t)` Followed by Plateau or Decline
- **Test (evaluated per family separately):**
  - **Early-rise criteria (i)–(iii):** (i) $|\hat{\varepsilon}_0^{\text{int}}(0)| < 0.01$; (ii) $\max_t \hat{\varepsilon}_0^{\text{int}}(t) \ge 0.05$; (iii) reaches `≥ 50%` of global max within the first `10%` of training tokens (Pythia `≤ 30B`; OLMo-1/2 `≤ 30B` matched window or `≤ 10%` full budget) or peaks within the first `25%` of tokens.
  - **Plateau/decline criterion (iv):** final checkpoint $\le 1.10 \times$ early peak.
  - **Explicit disclosure (`9098056` §2.2):** Report **(i)–(iii)** and **(iv)** separately. Because Pythia biases receive `wd = 0.0` (§2.1), failing (iv) due to slow monotone growth does **not** mean "no handle."
  - **FAIL / NULL (valid outcome per Rule 3):** $\max_t \hat{\varepsilon}_0^{\text{int}}(t) < 0.02$ (no material input-layer handle), or never reaches `50%` of peak within the first `25%` of tokens. *(Values in `[0.02, 0.05)` graded `WEAK / BORDERLINE`.)*

### Prediction P2 — Architectural Source Contrast (Pythia Norm Bias vs. Bias-Free OLMo-2 & OLMo-1)
- **P2a (Pythia norm-bias share):** Across Pythia's 13 trajectories, median $f_{\text{bias}} = \|\beta\|^2 / (\|\mu_U\|^2 + \|\beta\|^2)$ at peak $\hat{\varepsilon}_0^{\text{int}}$ is **`≥ 0.25`** AND median $s_{\text{bias}}^{\text{int}} \ge 0.02$. *(Falsified if median $f_{\text{bias}} < 0.10$ or $s_{\text{bias}}^{\text{int}} < 0.01$.)*
- **P2b (OLMo-2 vs. Pythia-1B over matched `0–300B` tokens):** In `OLMo-2-0425-1B`, either peak $\hat{\varepsilon}_0^{\text{int}}$ is **`≤ 0.50×`** `Pythia-1B`'s peak, **OR** half-peak onset $t_{50}(\hat{\varepsilon}_0^{\text{int}})$ is **`≥ 2.0×`** `Pythia-1B`'s. *(Separately report `OLMo-1B` vs. `Pythia-1B` over `0–300B` tokens. Falsified if OLMo-2 exceeds `0.50×` Pythia-1B's peak [when Pythia-1B `≥ 0.05`] AND rises within `< 2.0×` of Pythia-1B's onset tokens.)*

### Prediction P3 — Q/K Handle Amplitude `H(t)` Timing & Real-Text Explainable Share `S_h` (`9098056` §2.1 #1–2)
- **P3a (Pythia early timing — FIXED DENOMINATOR = `13` trajectories, `step0..step16000`):**
  Evaluated across **all `13` Pythia trajectories** (`70M×4, 160M×4, 410M×4, 1B×1`); any trajectory failing inclusion ($\max H(t) < 0.01$ or $\max I_{\text{pos}}^{\text{nonbos}} < 0.30$ nats) is counted as **NOT PASSING** in the `x/13` numerator (never excluded from the denominator):
  1. Log-interpolated half-peak onset satisfies $t_{50}(H) \le 1.5 \times t_{50}(I_{\text{pos}}^{\text{nonbos}})$ in **`≥ 10/13`** trajectories; AND
  2. Early-window (`step0..step16000`) Spearman correlation $\rho_S(H(t),\, I_{\text{pos}}^{\text{nonbos}}(t)) \ge 0.60$ (median across all `13` trajectories, with **`≥ 10/13`** positive).
  - *Falsified if:* $t_{50}(I_{\text{pos}}^{\text{nonbos}}) < 0.5 \times t_{50}(H)$ in `> 6/13` trajectories, OR fewer than `10/13` satisfy onset ordering, OR median early $\rho_S < 0.40$.
- **P3b (Real-text handle share `S_h` across families + `D_rand_bos` check + OLMo-2 source split):**
  At peak $I_{\text{pos}}^{\text{nonbos}}$ on real text (`D_core_bos`, confirmed on `D_alt_bos`), evaluate $S_h$ separately per family:
  - **PASS** for a family if $S_h \ge 0.50$ (and $R^2_{\text{handle}} \ge 0.35$, $\cos_\Delta > 0$): the content-independent Q/K handle explains the majority of Layer-0's real-text positional score variance (Pythia criterion: `≥ 9/13` trajectories with $S_h \ge 0.50$).
  - **FALSIFIED** for a family if $I_{\text{pos}}^{\text{nonbos}} \ge 0.30$ nats yet $S_h < 0.50$ (meaning token co-occurrence $\bar{s}_{\text{cooc}}$ dominates over the content-independent Q/K handle in that family).
  - Additionally report (i) final-checkpoint `I_pos_nonbos_l0` on `D_rand_bos` (`≥ 0.10` nats threshold), (ii) OLMo-2's `H_lin_only` vs. `H_demean` split (`W_Q μ_E` vs. `q_norm`/`k_norm`), and (iii) Pythia's 3-way `H_emb_only` / `H_lnbias_only` / `H_qkvbias_only` split.
- **P3c (Layer-0 `<BOS>` attention control — separated per Xu 2026 `arXiv:2606.02378`):**
  Report `bos_attn_l0_mean`, `bos_attn_l0_max`, and `bos_head_frac_l0_gt05` alongside `bos_attn_deep_mean` ($l \ge 2$), testing whether Pythia-1B, OLMo-1B, and OLMo-2-1B all exhibit the Layer-0 zero-BOS-sink floor (`bos_head_frac_l0_gt05 == 0`).

### Side-by-Side Quantitative Forecasts (Committed Prior to Execution)

*(Advisor Claude's forecasts are cited verbatim from `notes/v3_step0_audit_and_handle_spec_review_2026-12-15.md` §3, commit `9098056`, written after reading Antigravity's `v0.1` forecasts.)*

| Item | Advisor Claude (`9098056` §3) | Antigravity (`690c2fb` v0.1 + updated Q/K v0.2) |
|---|---|---|
| **P1 Pythia** | `max ε̂₀ ≥ 0.05`: `≥ 10/13`; half-peak before `step2000` (`~4B`): `≥ 10/13`; clause (iv) holds on only `6–9/13` (so overall P1 may fail on (iv)). | `max ε̂₀ ∈ [0.08, 0.45]` inside `step64–8k` on `≥ 11/13`; given verified `wd = 0.0` on Pythia biases (§2.1), agree clause (iv) is at risk on ~half of seeds while (i)–(iii) pass cleanly. |
| **P1 OLMo-1 / OLMo-2** | `max ε̂₀`: OLMo-1 `0.03–0.30`, OLMo-2 `0.02–0.20` (**not null**, disagreeing with AG). | OLMo-1 `0.02–0.12` (weak/borderline); OLMo-2 `0.005–0.08` (**low/null** on `x_in`, `r_bos < 3×` at `h₀`). *(Head-to-head split with Claude on OLMo-2 `ε̂₀`!)* |
| **P2a (Pythia bias)** | Median `f_bias ∈ [0.10, 0.60]` (does not bet on `≥ 0.25`). | **PASS:** median `f_bias ∈ [0.25, 0.75]` at peak, plus `qkv.bias` contributes a major share of Pythia Q/K handle `H(t)`. |
| **P2b (OLMo-2 vs Pythia)** | OLMo-2 peak `≤ 0.5×` Pythia-1B or onset `≥ 2×` later: ~50/50 slightly leaning pass. | **PASS:** both OLMo-2-1B and OLMo-1B peak `ε̂₀^{int} ≤ 0.5×` Pythia-1B over `0–300B`. |
| **`IC-H6`** | Must pass (mathematical identity); failure = code bug. | Agree 100% — hard bug-stop. |
| **P3a & P3b (Q/K `H(t)` & `S_h`)** | Final `D_rand_bos` `I_pos ≥ 0.1` nats in all 3 families; at real-text `I_pos` peak, Pythia `≥ 9/13` have `S_h ≥ 0.5`, **OLMo-2 has `S_h < 0.5`** (co-occurrence larger); Pythia `≥ 10/13` have `t₅₀(H) ≤ 1.5 × t₅₀(I_pos)`. | **Pythia:** P3a **PASS** (`≥ 10/13` onset & median early `ρ_S ≥ 0.65`), `≥ 9/13` have `S_h ≥ 0.50` (driven jointly by `LN.bias` + `qkv.bias`). **OLMo-2:** Agree `S_h < 0.50` (co-occurrence dominates real text) AND predict `H_demean` (`q_norm`/`k_norm` nonlinearity) accounts for `≥ 30%` of OLMo-2's non-zero Q/K handle `H(t)` even when `ε̂₀^{int}` is small! Final `D_rand_bos` `I_pos ≥ 0.1` nats in Pythia & OLMo-1, uncertain (`0.05–0.3`) in OLMo-2. |
| **P3c (L0 BOS floor)** | Same as AG: `0` BOS-sink heads in Layer 0 on Pythia-1B and OLMo-1B. | `bos_head_frac_l0_gt05 == 0` in Pythia-1B & OLMo-1B (replicating `2606.02378`), `< 0.15` in OLMo-2-1B; `with_bos` vs `no_bos` shifts `I_pos_nonbos_l0` by `< 15%`. |

---

## 7. Implementation Plan (After Advisor Claude Sign-Off on `v0.2`)

1. Implement `scripts/v3/scan_handle_probe.py` importing frozen inputs directly from `scripts/v3/handle_probe_inputs.py` and asserting exact SHA-256 digests on startup.
2. Run **3-checkpoint smoke test** on `s82` (`pythia-70m@step1000`, `OLMo-1B-0724-hf@step1000-tokens2B`, `OLMo-2-0425-1B@stage1-step300-tokens1B`) verifying `100%` pass on `IC-H1..IC-H6` (especially `IC-H6` on `D_rand_bos`!) before launching the full 314-checkpoint CPU sweep.
3. Commit compact outputs to `docs/results/v3_stage1_handle/` (`handle_probe_results.json`, `handle_probe_scorecard.json`, and 3-family comparison figure) within the 1-week timebox.
