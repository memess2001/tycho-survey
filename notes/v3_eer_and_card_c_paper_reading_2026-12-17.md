# Verification Note: OpenReview #47429 (EER) & Card C Paper Reading (Chang & Bergen 2025)

- **Date:** 2026-12-17
- **Trigger:** `notes/v3_hypothesis_first_plan_2026-12-17.md` (`62e2bdd`) §0(a) and §2 Card C.

---

## 1. OpenReview #47429 (EER) Verification (`§0(a)`)

- **Title:** *Residual Connections with Explicit Embedding Reweighting* (Anonymous)
- **Venue:** ICLR 2027 Conference Submission (`ICLR.cc/2027/Conference/-/Submission`), Submission `#47429`
- **Official Forum URL:** https://openreview.net/forum?id=N7pc8LQlwG
- **Official PDF path (from API metadata):** `https://openreview.net/pdf/1cbdb6bfedb016d5bd00cc379efb973ad28b4f32.pdf`
- **Timestamps (UTC):** Created `2026-09-18 18:45 UTC` (`cdate=1789757139132`), Rebuttal revision `2026-11-14 14:29 UTC` (`mdate=1794666581418`).
- **Access disclosure (honest status):**
  - The public OpenReview API v2 search endpoint (`https://api2.openreview.net/notes/search?term=Residual+Connections+with+Explicit+Embedding+Reweighting`) **succeeded** and returned the complete official submission record, BibTeX, PDF path, and verbatim abstract below.
  - Direct unauthenticated HTTP requests to `https://api2.openreview.net/notes?id=N7pc8LQlwG` and `https://openreview.net/pdf?id=N7pc8LQlwG` returned **HTTP 403 Forbidden** (`<title>Error 403 | OpenReview</title>`). Therefore, **we have NOT opened the full PDF body, figures, or reviews** (and did not attempt to bypass the 403). The researcher can inspect the PDF directly in a logged-in browser via the forum URL above if desired.

### Verbatim Official Abstract (from `api2.openreview.net/notes/search`, `id=N7pc8LQlwG`)

> In a pre-norm Transformer, each token's input embedding enters the residual stream with a fixed coefficient of one. **We find that pretrained language models nevertheless reweight the embedding implicitly: across six models from four families, the residual state's projection onto each token's own embedding grows substantially with depth and far exceeds its projection onto other tokens' embeddings.** This reweighting is produced indirectly, by attention and MLP layers that, after the first, see the embedding only mixed with earlier updates. To provide a direct path for it, we introduce Explicit Embedding Reweighting (EER), a lightweight module that adds the original embedding with a positive coefficient predicted from the current state. EER keeps the identity shortcut and stores no layer outputs or extra embedding tables. At three scales (356M–900M parameters), EER lowers validation loss by 0.022–0.025 nats with about 0.007% additional parameters. At 900M parameters, it raises average zero-shot accuracy on seven tasks by 1.39 points, is competitive with Attention Residuals, and further improves SATFormer and identity Hyper-Connections. Ablations show that its state-dependent coefficient outperforms fixed, per-layer, and token-only coefficients.

### Disposition Note Under `62e2bdd` §0(a)

The bolded sentence in the official abstract matches the §0(a) archive trigger verbatim (*"残差流在自身输入嵌入上的投影随深度增长"*). However, because the PDF returned HTTP 403, we cannot yet verify from the body/figures which six models were evaluated, whether they separated *single-layer MLP increment cosine* from *cumulative residual dot product*, or whether they observed the `OLMo` (`z = +4..+10`) vs `Pythia` (`z ≈ 0`) split and `OLMo-2-7B` `42% → 52% → 61%` depth migration. No TinyLlama/Amber replication is being run; awaiting Advisor Claude's sign-off on archiving the OLMo half based on the verbatim abstract (or logging the narrower *MLP-only / training-migration* sub-claim as a low-priority backlog card).

---

## 2. Full-Paper Reading Notes for Card C: Chang & Bergen (NeurIPS 2025)

- **Citation:** Tyler A. Chang & Benjamin K. Bergen, *Bigram Subnetworks: Mapping to Next Tokens in Transformer Language Models*, NeurIPS 2025, `arXiv:2504.15471v3` (3 Dec 2025, 23 pp., downloaded from `https://arxiv.org/pdf/2504.15471.pdf` and read directly in full).
- **Code:** `https://github.com/tylerachang/bigram-subnetworks`

### What They Actually Tested & Measured

1. **Models covered (§3.1, p. 3):** **ONLY Pre-LN GELU models up to 1B parameters** — specifically `Pythia` (`70M, 160M, 410M, 1B`, parallel residual, untied) and `GPT-2` (`small, medium, large`, plus a retrained `GPT-2 small*` with checkpoints from Chang et al. 2024, sequential, tied). Checkpoints tracked for `Pythia 160M`, `Pythia 1B`, and `GPT-2 small*`. **Zero** Post-RMSNorm (`OLMo-2`), **zero** `OLMo-1`, **zero** `Llama` / `SwiGLU` models.
2. **Primary Method 1 — Continuous Sparsification (§3.1–§4.2, pp. 3–5):** Optimizes a binary mask $M$ over all frozen parameters *except* input/output embeddings and LayerNorms:
   $$\text{Loss}(M, x) = \text{CE}(P_{\text{bigram}}(x), \text{MaskedModel}_M(x)) + \lambda \frac{\|M\|_1}{|M|}$$
   on OSCAR English web text (`seq_len=128, bs=32`). Evaluates **Pearson $r$ between masked-model surprisals and empirical bigram surprisals** (`r > 0.95` at ~10M active params; `0.17%` of non-embedding params in `Pythia-1B` gives `r = 0.959`).
   - **L0 concentration (§4.2, Fig. 2):** The plurality of active parameters sits in `L0` MLP across all checkpoints — **even at step 0 random initialization** (citing larger early-layer gradients, Shleifer et al. 2021). Later in training, bigram subnetwork parameters spread slightly across layers (by `143k` in `Pythia-1B`: `82.1%` MLP, `17.9%` attention, of which `11.6%` V/O and `6.3%` Q/K).
3. **Primary Method 2 — Ridge-Regression Eigenvalue Rotation (§5.1, pp. 6–7, Fig. 3):** On `128K` tokens, fits $L_{\text{in}}: X_\ell \to X_{\text{in}}$ and $L_{\text{out}}: X_\ell \to X_{\text{out}}$ (ridge $\alpha = 1$) and computes the median eigenvalue rotation angle $\arctan(b/a) \in [0^\circ, 180^\circ]$. In `GPT-2 large` and `Pythia 160M`, Layer 0 sharply rotates activations away from $X_{\text{in}}$ (`0° → 56.2°` / `47.0°`) and toward $X_{\text{out}}$ (`70.5° → 46.3°` / `68.5° → 34.5°`).
4. **Critical Caveat on Untuned Logit Lens (§A.4–§A.5, pp. 16–17):** Chang & Bergen **explicitly do NOT claim** models produce intermediate bigram predictions readable via untuned logit lens at `L0`:
   > *"Unfortunately, this untuned logit lens is relatively unreliable in early layers (Belrose et al., 2023), where bigram subnetworks are concentrated. In contrast, a tuned lens... can reach bigram surprisal correlations of $r > 0.90$ even when applied directly to input token embeddings (§A.4)... In our work, we do not claim that language models make intermediate bigram predictions in early layers."*
5. **Trained-embedding ablation (§A.4, Table 2):** Patching trained embeddings + unembeddings into a *randomly initialized* `Pythia-1B` still yields a bigram subnetwork with `r = 0.986`, whereas embeddings alone (empty subnetwork) do not (`0.628`–`0.680`).

### Implication for Designing Card C Properly

In our W1 dissection, even **`Pythia-1B` `L0`** only scored `ctr_bg = +0.19` (`dir_bg = +0.22`) on our untuned logit-lens Spearman over top-1,000 WikiText tokens (below `0.30`; only `OLMo-1B` hit `+0.33`, while `OLMo-2-1B/7B` were `+0.02 / -0.03`). Therefore, Card C's draft criterion (*"Pythia L0 ≥ 0.30"*) using untuned logit-lens Spearman does **not** reproduce Chang & Bergen's method and is vulnerable to the exact §A.5 false-negative caveat they warned about.

To test Card C **faithfully** against Chang & Bergen on `Pythia-1B`, `OLMo-1B`, `OLMo-2-1B`, and `OLMo-2-7B` (takes `< 1` hour on `s7` once we get to Card C):
1. **Metric C1 (Basis-invariant, exact §5.1 replication):** Ridge-regression median eigenvalue rotation angle $(L_{\text{in}}, L_{\text{out}})$ at every layer $\ell = 0 \dots L-1$ — directly tests whether Post-RMSNorm `OLMo-2` lacks the sharp Layer-0 current→next rotation seen in `Pythia` and `GPT-2`!
2. **Metric C2 (Layer-wise single-MLP ablation & continuous-sparsification/single-layer-only bigram surprisal $r$):** Keep *only* MLP layer $\ell$ (plus embeddings/final norm) — plus ablate *only* MLP layer $\ell$ — and measure exact bigram surprisal correlation $r$ and $\Delta \text{CE}$ on a 128K-token held-out stream. (Faithful, fast, basis-invariant surrogate to §3.1/§6.3; optionally run full §3.1 continuous sparsification on `OLMo-2-1B` vs `Pythia-1B` in ~15 min on `s7`!)
3. **Metric C3 (Reference only):** Untuned `lm_head(final_norm(alpha_v))` Spearman across layers (already computed in our 19 W1 JSONs; `Pythia-1B` `L0=+0.19`, `OLMo-1B` `L0=+0.33`, `OLMo-2-1B` `L0=+0.02`, `OLMo-2-7B` `L0=-0.03`), plus the §5.2 cross-layer covariance similarity drop between `L0` and `L1`.

---

## 3. Quick Design Note for Card B (Before Running)

Inspected `scripts/v3/train_stage2.py` (89M-param `stage2_70m` preset: `12L, d=512, 8H, d_ff=1376, seq_len=512, vocab=50257`, `65,536` tok/step, `15,260` steps = 1B tokens, ~45–75 min/run on `s7` RTX PRO 6000). One subtle detail in `build_optimizer` (line 574): **`embed_tokens` currently has `weight_decay = 0.0`**, matching OLMo-2.
- When adding biases (`q_proj.bias`, `k_proj.bias`, `v_proj.bias` inside `ModernAttention`, before `q_norm`/`k_norm`, and optionally `o_proj.bias`), note that:
  - Arm 1 (`bias_nowd`): `bias` has `wd=0.0`, `embed_tokens` has `wd=0.0` (both undecayed, matching Pythia).
  - Arm 2 (`bias_wd01`): `bias` has `wd=0.1`, `embed_tokens` has `wd=0.0` (only `embed_tokens` undecayed!).
  - Arm 3 (`no_bias` = default `post_olmo2`): no bias, `embed_tokens` has `wd=0.0` — **and running seeds `42, 43, 44` (2 new seeds) simultaneously supplies Candidate 1's missing seed-variance bar!**
  - Arm 4 (`no_handle`): no bias, subtract `embed_tokens.weight[1:].mean(0)` from `embed_tokens.weight` after every `opt.step()` (strictly preserving `<BOS>` token 0 if desired, or subtracting global non-BOS mean inside forward as a zero-mean projection on content tokens!).
- Also verify whether `q_norm`/`k_norm` (RMSNorm without bias, placed *after* `q_proj`/`k_proj` in `post_olmo2`) change the `H` attribution cleanly, and note we should also confirm whether Card B's four arms should run on `post_olmo2` (default Stage 2) and whether a `pre_ln` bias arm is needed (since `RMSNorm` has no bias, `qkv.bias` is the cleanest bias addition in `post_olmo2`).
