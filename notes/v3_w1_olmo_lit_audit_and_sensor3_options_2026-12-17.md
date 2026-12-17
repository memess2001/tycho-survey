# Tycho Survey v3 — OLMo Re-Injection Literature Audit & Sensor #3 Options

- **Date:** 2026-12-17
- **Trigger:** Advisor Claude's review of the W1 dissection (`notes/v3_w1_dissection_review_2026-12-17.md`, `3ca9ff1` §3).
- **Status of Sensor #2:** Full sweep closed. `Pythia` half of W1 archived as *unexplained by the 3 pre-committed readouts, weak, and non-scaling* (`docs/results/v3_w1_dissection/w1_dissection_report.md` updated). `OLMo` half retained as candidate pending full-PDF verification of the closest prior/concurrent hit below.

---

## Part 1. 30-Minute Literature Audit: OLMo Mid-Late MLP Input-Embedding Re-Injection

### 1.1 Exact Empirical Claim Under Audit

Across `OLMo-1B-0724-hf` (Pre-LN, SwiGLU, `tie_word_embeddings=False`), `OLMo-2-0425-1B` (Post-RMSNorm, SwiGLU, `False`), and `OLMo-2-1124-7B` (Post-RMSNorm, SwiGLU, `False`), at **~60%–73% relative depth** (`L11/16`, `L19–20/32`), the **context-averaged MLP write increment** $\alpha_v = \mathbb{E}_{p,k}[\Delta h_{l,\text{mlp}}(v, p, k)] - \mu$ aligns strongly positively with the centered **input** token embedding $E[x]$ (`z = +4.0` to `+10.0` vs 512 random vocab embeddings, `100.0th` percentile of the 50k–100k vocabulary, `11/16` to `16/16` top-1 retrieval across 8+ consecutive layers in `7B`), alongside a `6×–24×` surge in raw MLP pure-token energy above the mid-layer trough. In `OLMo-2-7B`, the effect is absent at `42B` (`z = +0.1`), turns on by `298B` (`z = +10.3`), and its peak layer migrates deeper with training (`42% → 52% → 61%` through `3,896B`). By contrast, `Pythia` (`1B–6.9B`, parallel-residual Pre-LN, also `tie_word_embeddings=False`) has `z = 0.0–0.7` everywhere after `L0`.

### 1.2 Closest Hits & Overlap Matrix

*(Note on verification depth: all entries below were verified from web/arXiv/OpenReview abstracts and summaries on 2026-12-17; **none of the full PDFs were downloaded and read line-by-line**, especially OpenReview `#47429`. We explicitly flag what requires full-PDF inspection.)*

| Paper | Venue / ID / Date | What It Reports | Overlap with OLMo W1? | Residual Delta (if `#47429` PDF does not already cover it) |
|---|---|---|---|---|
| ***Residual Connections with Explicit Embedding Reweighting*** (EER) | **OpenReview ICLR 2027 submission `#47429`** (posted Sep 2026) | **DIRECT / CLOSEST HIT.** Reports that in pretrained Pre-LN Transformers (including Pythia and other families), the residual state's projection onto a token's *own* input embedding **grows substantially with depth** and far exceeds projections onto other tokens, driven indirectly by attention & MLP layers. Proposes EER (state-dependent positive re-injection of $E[x]$, `+0.007%` params, `-0.022..-0.025` nats loss at 356M–900M). | **HIGH — takes the headline observation** ("pretrained LLMs implicitly re-inject/reweight a token's own input embedding across depth"). | Must read `#47429` PDF to check whether it measured: (i) *single-layer MLP increment cosine* $\alpha_v$ (vs raw cumulative $\langle h_l, E[x]\rangle$, which can grow with $\|h_l\|$ or include attention); (ii) the **OLMo (`z=+4..+10`) vs Pythia (`z≈0`) split**; (iii) sharp `60–73%` localization; and (iv) **training-time emergence & depth migration (`42% → 52% → 61%`)**. |
| ***TIDE: Every Layer Knows the Token Beneath the Context*** (Jaiswal et al.) + **PLE / Engram** | `arXiv:2605.06216` (May 2026) | *Assumes* standard Transformers discard raw token identity after `L0` ("single-injection assumption") and proposes architectural `EmbeddingMemory` / gated re-injection into every layer. | **Low (complementary).** Proposes a manual fix; does not document spontaneous MLP re-injection in OLMo. | Our result is the *emergent* counterpart inside vanilla OLMo, directly explaining why `EER`/`TIDE` help. |
| ***Residual Connections and the Causal Shift*** (Lys et al.) | `arXiv:2602.14760` (Feb 2026) | Analyzes **tied** embedding spaces; shows hidden states shift from input-aligned ($t_i$) to output-aligned ($t_{i+1}$), treating residual current-token anchoring as a misalignment to mitigate via residual attenuation. | **Low / opposite framing.** Tied embeddings only; does not isolate untied $E[x]$ MLP writes or a `60–73%` resurgence. | In untied `OLMo-1B/2-1B`, `L11` *simultaneously* writes `+E[x]` (`z=+4..+7`) while suppressing $W_U[x]$ (`0.0–0.4%`). |
| ***Weight Tying Biases Token Embeddings Towards the Output Space*** (Lopardo et al.) | `arXiv:2603.26663` (Mar 2026, Findings of ACL 2026) | Shows untying separates $W_E$ and $W_U$ into distinct near-orthogonal spaces; tying biases the shared matrix toward output prediction. | **Context only.** Does not measure mid-late MLP writes along $E[x]$. | Explains geometrically why untied OLMo can align $\alpha_v$ with $+E[x]$ without promoting $W_U[x]$. |
| ***The Bottom-up Evolution of Representations in the Transformer*** (Voita et al.) | `arXiv:1905.09418` (EMNLP 2019) | Mutual-information study: MLMs (BERT) compress and recreate token identity at top layers; causal LMs progressively discard past token identity. | **Contrast.** Predicts monotonic decay in causal LMs, not a mid-late MLP re-injection wave. | — |
| ***Do Language Models Use Their Depth Efficiently?*** (Csordás et al.) | `arXiv:2505.13898` (May 2025) | Analyzes Llama 3.1, Qwen 3, and **OLMo-2**; reports second-half layers contribute smaller relative updates and map across matching relative depths. | **Low.** Does not isolate MLP alignment with $E[x]$. | — |
| ***LLM Layers Immediately Correct Each Other*** (Patrawala et al.) | `arXiv:2609.07876` (Sep 2026) | Identifies TLCM (adjacent-layer negative cosine opposition) across 5/7 families including **OLMo-7B, OLMo-2-1B, OLMo-2-7B**, emerging at ~21% pretraining (~0.5T tokens). | **None on W1** *(but directly overlaps earlier archived Observation W2!)*. | Confirms W2 should remain archived. |
| ***Neural Collapse Is Forbidden: Information Floors*** (Abrahão) / ***Layer by Layer*** (Skean et al.) | `arXiv:2607.09487` / `arXiv:2502.02013` | Studies within-token/class variance floors (including OLMo-2) and why intermediate layers excel on MTEB. | **Low.** Does not measure MLP increment alignment with $E[x]$. | — |
| ***Inside the LLM Word Factory*** (Busigin & Pinter) | `arXiv:2606.08562` (Jun 2026) | Maps subword-to-word detokenization across early-to-middle Attention + MLP layers. | **Low.** Focuses on early-mid word assembly, not `60–73%` $E[x]$ re-injection. | — |

### 1.3 Important Empirical Caveat: `rand_pref` vs `rand_pure` (Context vs. Token Frequency)

In `3ca9ff1` §2, we noted that OLMo's `cos_emb z` drops in `rand_pure` (`+4.0 → +0.6` in `OLMo-1B`, `+7.1 → +0.9` in `OLMo-2-1B`, `+7.6 → +2.9` in `OLMo-2-7B`), suggesting context dependence. **Important check:** `rand_pure` changes *both* the prefix context (random tokens) and the target words (swapping the 16 common English words for rare/random tokens). Checking `rand_pref` (same 16 common words, scrambled random prefix) in our saved JSONs shows the `s_tok (zdim)` W1 bump actually **increases**:

| Model (Final) | `core_pref` Δ | `alt_pref` Δ | `rand_pref` Δ (same words, random prefix) | `rand_pure` Δ (random words, random prefix) |
|---|---:|---:|---:|---:|
| `OLMo-1B` (`3,048B`) | `+0.184` | `+0.187` | **`+0.224`** | `+0.095` |
| `OLMo-2-1B` (`4,001B`) | `+0.286` | `+0.281` | **`+0.318`** | `+0.209` |
| `OLMo-2-7B` (`3,896B`) | `+0.242` | `+0.255` | **`+0.383`** | `+0.307` |

Because `probe_w1_dissection.py` projected `core_pref` and `rand_pure` onto $E[x]$ but **did not project `rand_pref`**, we should **not** yet claim the drop in `rand_pure` `z` is purely due to context rather than target-token frequency.

### 1.4 Recommendation for the OLMo Half

1. **Gate on reading `EER` (`OpenReview #47429`) full PDF first** (takes ~15 minutes).
   - If `#47429` already plots per-layer MLP vs Attention writes on OLMo/Pythia (or tracks training checkpoints), **archive the OLMo half immediately** and put 100% of `s7` GPU time into Sensor #3.
   - If `#47429` only reports cumulative residual dot-product growth $\langle h_l, E[x]\rangle$ on converged endpoints (without MLP-increment isolation, OLMo-vs-Pythia contrast, or `42B → 3.9T` migration), then — **and only if we think the sharper mechanistic/developmental delta is worth ~1 hour** — run one tiny `s7` replication on:
     - **`TinyLlama-1.1B`** (`llama`, Pre-RMSNorm, SwiGLU, `tie_word_embeddings=False`, `L=22`, 4–5 checkpoints up to `3T`),
     - **`LLM360/Amber`** (`llama`, Pre-RMSNorm, SwiGLU, `tie_word_embeddings=False`, `L=32`, 4 checkpoints up to `1.3T`) — *note `SmolLM2-1.7B` has `tie_word_embeddings=True`, verified directly from HF `config.json`, so do not use it as an untied control*,
     - **`OLMo-1B` / `OLMo-2-1B`** final with **`rand_pref` projection + `Attn` write projection + `cos(W_E, W_U)`** added to cleanly separate context from token frequency and MLP from Attention.

---

## Part 2. Sensor #3 Options — Targeting Abrupt Training-Time Events

Per `3ca9ff1` §3.2, our first two sensors mostly surfaced **converged static structure**, which is heavily researched and prone to collision. Sensor #3 explicitly targets **abrupt, localized, non-monotonic training-time events** (*sudden jumps, regressions, hand-offs, and layer/head swaps*) while aggregate loss looks smooth.

### Already-Crowded Dimensions (Explicitly Excluded)

Our collision sweep confirmed these checkpoint-trajectory dimensions are already heavily covered in 2025–2026:
- **Weight/activation SVD & effective rank condensation waves** (two-stage Stage-1 condensation + Stage-2 re-expansion on Pythia/OLMo, plus `arXiv:2502.20779` *Triple Phase Transitions* and *Diffract*).
- **Single-block bypass / layer-ablation trajectories** (`arXiv:2610.01165`, *Persistent Depth Ordering amid Shifting Block-Bypass Responses*, Pythia & OLMo-2).
- **Adjacent-layer cosine cancellation** (`arXiv:2609.07876`, *TLCM*, Pythia/OLMo/OLMo-2).
- **Scalar induction-head & attention-sink timelines** (`arXiv:2606.02378`, *When Do Attention Circuits Form?*, Pythia-1B/OLMo-1B/OLMoE).
- **SAE / crosscoder feature tracking** (`arXiv:2509.05291`, `arXiv:2509.17196`).
- **Static & endpoint K/Q/V-composition maps** (*The Communication Map of a Transformer*, Aug 2026; *Unpack*, Sep 2026).

---

### Option 1 (Recommended — Cleanest White Space): Adjacent-Checkpoint Parameter-Normalized Functional Churn & Cross-Head Role Hand-Off (`Δ_func / Δ_param`)

- **Core question:** During pretraining, do internal attention heads and MLP layers evolve smoothly in proportion to their parameter updates, or do they undergo **localized "silent rewiring bursts"** and **discrete cross-head / cross-layer role hand-offs** while aggregate validation loss decreases smoothly?
- **Exact observables for every consecutive checkpoint pair `(t, t+1)`** (evaluated on 32 fixed diverse passages, `D_core` + `D_alt` + `D_rand` null):
  1. **Normalized attention-head functional churn:**
     $$C_{\text{head}}^{(l,h)}(t \to t+1) = \frac{\text{mean}_{i}\,\text{JSD}\!\left(A^{(l,h)}_t[i,\cdot] \,\|\, A^{(l,h)}_{t+1}[i,\cdot]\right)}{\|\Delta W_{QK}^{(l,h)}\|_F / \|W_{QK}^{(l,h)}\|_F + \epsilon}$$
     Dividing by relative weight-step norm removes the trivial learning-rate schedule envelope so only *disproportionate* functional reorganizations spike.
  2. **Cross-head bipartite role-swap / hand-off matrix:** Compute the full pairwise attention-map similarity matrix $S_{(l,h),(l',h')} = 1 - \text{JSD}(A^{(l,h)}_t \| A^{(l',h')}_{t+1})$ across all heads (both within-layer and cross-layer). Solve maximum-weight Hungarian matching and flag **off-diagonal hand-offs** where head $A$ at time $t$ matches a *different* head $B$ at $t+1$ markedly better than either stays matched to itself ($S_{AB} - \frac{1}{2}(S_{AA}+S_{BB}) > \tau$).
  3. **Normalized MLP write-direction & gate-mask churn:** $1 - \cos(\Delta h_{l,\text{mlp}}(t), \Delta h_{l,\text{mlp}}(t+1))$ and gated-activation support Jaccard distance (SwiGLU / GELU sign/top-k mask), each normalized by $\|\Delta W_{\text{mlp}}^{(l)}\|_F / \|W_{\text{mlp}}^{(l)}\|_F$.
  4. **Silent-rewiring filter:** Contrast each spike against aggregate $|\Delta \text{CE}(t \to t+1)|$ and against **multi-seed Pythia replication** (`70M/160M/410M × 3–4 seeds`) + `OLMo-1B` + `OLMo-2-1B` + `TinyLlama-1.1B` (plus LR-decay / warmup / Pythia-410M-seed3 reset as built-in positive controls!).
- **Automatic IC checks:** `IC-C1` exact identity `t == t` gives `JSD = 0, ΔW = 0, 100%` diagonal Hungarian match (verified automatically on Pythia `step0 == step1`!); `IC-C2` attention-row sum-to-1 and HF stale-weight guard (from `f38b78c`); `IC-C3` `D_rand` and `D_alt` replication.
- **Collision check (30 min):**
  - `arXiv:2505.15353` (*Revealing Language Model Trajectories via KL Divergence*) measures **output-logit** KL and global weight distance across Pythia checkpoints, not internal per-head/MLP functional churn or cross-head bipartite role-swapping.
  - `arXiv:2606.02378` tracks *scalar* capability scores (induction, BOS-sink) of each head, not full `JSD` normalized by `||ΔW||` or off-diagonal head hand-offs.
  - *Verdict:* **Lowest collision risk** and directly detects *sudden jumps* (`> 5σ` normalized spikes) and *swaps* (Hungarian off-diagonal flips).
- **Cost on `s7` (RTX PRO 6000 96 GB):** ~1.5–2 hours for ~300 checkpoints (1 batched forward pass/ckpt; only compact summary tensors + 1-line `W_QK / W_mlp` norm diffs carried in RAM between adjacent checkpoints, with `HF_HOME` wiped after each step).

---

### Option 2 (Strong Alternative): Multi-Horizon Context-Utilization Inversion (`k = 1..512`) & Per-Lag Input-Jacobian Reallocation

- **Core question:** Does a model's ability to use longer context improve monotonically across pretraining, or are there **abrupt horizon-inversion windows** (where extra context `k = 64 → 512` suddenly turns on, stalls, or *regresses* negatively) accompanied by **sudden reallocations of input-to-output Jacobian sensitivity** across lag distance $d$?
- **Exact observables at every checkpoint `t`** (512–1,024 fixed target tokens split across prose, code, and repeated-span sequences, `D_core` + `D_alt` + shuffled-prefix `D_rand` null):
  1. **Exact matched context-horizon curve `CE_t(k)`** for $k \in \{1, 2, 4, 8, 16, 32, 64, 128, 256, 512\}$ and incremental gain $g_t(k_1 \to k_2) = \text{CE}_t(k_1) - \text{CE}_t(k_2)$. Detect abrupt step-changes in effective horizon and negative/dipping $g_t$ windows.
  2. **Per-lag input-to-output Jacobian spectrum** $J_t(d) = \|\partial \text{logit}_t(y^*) / \partial e_{i-d}\|_2$ for lags $d = 0..255$, BOS position, and exact prior-occurrence lag $d_{\text{match}}$ (exact, causal — unlike raw attention weights!). Flag abrupt reallocations of relative sensitivity mass across distance bands (`local d<=4`, `mid 5..32`, `long 33..255`, `BOS`, `match`).
  3. **Secondary coherent micro-forgetting check:** Test whether the top-5% tokens spiking $\Delta \text{CE}_t(i) > +0.5$ nats between `t` and `t+1` cluster by category or lag significantly above a random-pair permutation null (and replicate across Pythia seeds).
- **Collision check:**
  - `arXiv:2308.15419` (Chang & Bergen 2024, *Characterizing Learning Curves: Learning, Forgetting, and Stability*) already studies example-level loss/forgetting curves on Pythia — overlaps with (3), so (3) is kept strictly secondary/control.
  - Long-context benchmarks (RULER, etc.) examine *final* checkpoints, not dense `CE_t(k)` horizon-inversions or exact $\partial \text{logit}/\partial e_{i-d}$ lag-Jacobian reallocation across pretraining checkpoints of Pythia/OLMo/TinyLlama.
  - *Verdict:* **Moderate-low collision risk**, very strong mechanistic grounding (exact Jacobian, zero architectural dependence on attention vs MLP), fast on `s7` (~1.5 hours).

---

### Option 3 (Contrast / Higher Collision Risk): Per-Category Direct-Logit Attribution (DLA) Sign-Flip & Commit-Depth Jump Sensor

- **Core question:** For fixed token categories (`copy/repeat`, `function-word`, `subword-continuation`, `entity`, `number/code`, `punctuation`), when does a layer-module `(l, m)` abruptly **flip the sign** of its direct logit contribution $\Delta \text{logit}_{l,m}(y^*)$ (promotion $\leftrightarrow$ suppression) or abruptly migrate a prediction's logit-lens commit depth $L_{\text{commit}}(x, t)$ across layers?
- **Collision check:** **Higher overlap** with `arXiv:2610.04119` (*Copying Before Suppression*, below-chance IOI dips), `arXiv:2610.01165` (*Persistent Depth Ordering*, block-bypass trajectories on Pythia/OLMo-2), `arXiv:2609.07876` (*TLCM*, adjacent-layer correction on OLMo), and `Tuned Lens` / `LensLapse`.
- **Verdict:** **Not recommended as primary Sensor #3** unless combined with Option 1 to explain a *specific* rewiring spike found first by Option 1.

---

### Summary Comparison & Two-Way Decision

| Option | Target Event Type | Multi-Seed / Multi-Family? | Collision Risk | `s7` Runtime | Recommendation |
|---|---|---|---|---:|---|
| **Option 1: `Δ_func / Δ_param` Churn & Role Hand-Off** | Silent abrupt rewiring bursts, discrete head/layer swaps | Pythia 4 seeds + OLMo-1 + OLMo-2 (+ TinyLlama) | **Low** | ~1.5–2 h | **Primary pick** |
| **Option 2: `CE_t(k)` Horizon Inversion & Lag-Jacobian** | Long-context phase jumps, negative-gain dips, lag reallocation | Same | **Low-moderate** | ~1.5 h | Strong runner-up |
| **Option 3: DLA Sign-Flip & Commit-Depth Jump** | Layer promotion↔suppression flips, commit-depth jumps | Same | **High** | ~1.0 h | Skip (use only as follow-up lens) |

*Note on data hygiene:* All future Sensor #3 scripts will inherit the HF stale-`model.safetensors` guard (`f38b78c`) and record an automatic cross-revision duplicate fingerprint check.
