# Tycho Survey v3 — Card C Report: Layer-0 Bigram & Rotation Concentration (Pre-LN vs. Post-RMSNorm)

- **Date:** 2026-12-17
- **Plan / Prompt:** `notes/v3_hypothesis_first_plan_2026-12-17.md` (`62e2bdd`, §2 Card C), exploration tier (`notes/process_two_speed_2026-12-15.md`).
- **Full-Paper Reading Notes (completed before running):** `notes/v3_eer_and_card_c_paper_reading_2026-12-17.md` (`a2361ac`, §2) on Chang & Bergen, *Bigram Subnetworks: Mapping to Next Tokens in Transformer Language Models* (NeurIPS 2025, `arXiv:2504.15471v3`, 23 pp.).
- **Scripts:** `scripts/v3/probe_card_c_bigram.py` (`43dd299`), `scripts/v3/analyze_card_c.py`.
- **Artifacts:**
  - All 5 raw per-model JSONs (80 KB total): `docs/results/v3_card_c/*.json`
  - Summary CSV: `docs/results/v3_card_c/card_c_summary.csv`
  - 4-panel figure: `docs/results/v3_card_c/fig_v3_card_c_bigram.png`

---

## 1. Executive Verdict

**PASS / WORTH PURSUING — the Card C "dispersed across depth" trigger fired across all four metrics, at both `1B` and `7B`.**

In `notes/v3_hypothesis_first_plan_2026-12-17.md` §2, Card C's branch rule was: *if `OLMo-2` merely shifts the Layer-0 bigram transformation to an adjacent early layer (e.g., `L1`), log it as a minor shift; if it is dispersed across deep layers, it is worth pursuing.*

Across **four independent tests** (two basis-invariant geometric replications of Chang & Bergen §5.1–§5.2, plus single-MLP causal sufficiency/necessity and unigram-controlled logit lens), **Post-RMSNorm `OLMo-2` (`1B` and `7B`) does NOT merely shift Layer 0 to Layer 1 — the sharp Layer-0 discontinuity disappears and spreads smoothly across depth**:

- **Rotation away from `X₀` (`C1`, Chang & Bergen §5.1):** `Pythia-1B` and `Pythia-2.8B` perform **`86.5%`** (`72.9° / 84.2°`) and **`83.3%`** (`71.7° / 86.1°`) of their entire rotation in `L0` alone; `OLMo-1B` performs **`44.9%`** (`34.5° / 76.9°`). **`OLMo-2-1B` performs only `5.3%` (`3.7° / 69.7°`) and `OLMo-2-7B` performs only `4.3%` (`3.3° / 76.7°`)** — ramping smoothly across the entire network (`1B`: `0 → 3.7 → 7.6 → 13.4 → 20.7 → 27.7 → 35.3 → … → 69.7°`; `7B`: `0 → 3.3 → 8.0 → 11.7 → 17.4 → 28.5 → 42.3 → 52.0 → 58.7 → … → 76.7°`).
- **Covariance drop (`C2`, Chang & Bergen §5.2):** `cov(X₀, X₁)` collapses to `0.107` / `0.091` in `Pythia-1B/2.8B` and `0.236` in `OLMo-1B`, but stays **`0.774` in `OLMo-2-1B` and `0.823` in `OLMo-2-7B`**, decaying gradually over the first ~25–30% of layers.
- **Single-MLP causal necessity (`C3`, full-model zero ablation of `MLP₀`):** Destroying `MLP₀` raises WikiText-103 `CE` by **`+6.54` / `+8.02` nats** in `Pythia-1B/2.8B` (and wipes out `partial_r(bg | uni)` by **`−0.326` / `−0.314`**) and **`+3.84` nats** (`−0.095`) in `OLMo-1B`. In `OLMo-2`, ablating `MLP₀` causes only **`+0.66` nats (`Δpartial_r = +0.001`) at `1B`** and **`+0.105` nats (`Δpartial_r = +0.005`) at `7B`** — `L0` is not even the largest single-MLP `ΔCE` (last layer `L15 = +0.68` at `1B`, `L31 = +0.233` at `7B`).
- **Single-MLP causal sufficiency (`C3`, `keep-only-MLP₀` above empty `W_U · norm(W_E)`):** Adding `MLP₀` alone boosts unigram-controlled bigram `partial_r(bg | uni)` by **`+0.325`** in `Pythia-1B` (`0.028 → 0.353`) and **`+0.287`** in `Pythia-2.8B` (`0.083 → 0.370`). In `OLMo-2`, `MLP₀` alone adds **`−0.009` at `1B`** (`0.179 → 0.170`) and **`+0.021` at `7B`** (`0.298 → 0.319`), less than `Attn₀` (`+0.038`).

**Important honest caveats (before calling this a new discovery):**
1. **Why we must subtract `empty_model`:** In `OLMo-2-7B` (untied `d = 4096`), the *empty* model (`lm_head(final_norm(W_E))`, `CE = 13.16`) already has `partial_r(bg | uni) = +0.298` (close to the full model's `+0.292`), and `OLMo-1B` empty is `+0.246`. Therefore the draft literal criterion ("logit lens first `≥ 0.30`") fires at `state 1` on `OLMo-2-7B` (`0.299 → 0.353`) even though `MLP₀` contributes almost nothing; evaluating `Δ` over empty and ablation `ΔCE / Δpartial_r` resolves this cleanly.
2. **Co-varying norm jump (`rms[1] / rms[0]`):** Across all 5 models, `rms[1] / rms[0]` ranks identically to `L0` concentration: `Pythia-2.8B` `39.01×`, `Pythia-1B` `28.42×`, `OLMo-1B` `5.30×`, `OLMo-2-1B` `1.11×`, `OLMo-2-7B` `1.07×`. Pre-LN `LayerNorm(X₀)` immediately amplifies tiny embeddings (`0.008–0.022`) to `~0.04–0.73`, whereas `OLMo-2`'s Post-RMSNorm places normalization *after* each sublayer and equilibrates its learned gain near `rms(X₀)`. These 5 models cannot by themselves separate (a) normalization placement (Pre-LN vs Post-RMSNorm), (b) residual-scale jump `rms[1]/rms[0]`, (c) activation (GELU vs SwiGLU), (d) parallel vs sequential blocks, or (e) vocab/training tokens (`300B` vs `3–4T`).
3. **Not yet exact §3.1 continuous sparsification:** Chang & Bergen's primary metric optimizes a sparse binary mask over all non-embedding parameters; our `C1` and `C2` reproduce their §5.1–§5.2 geometric tests faithfully, while `C3` is a fast layer-level causal counterpart.

---

## 2. Method & Integrity

- **Why not plain untuned logit-lens Spearman?** As documented in `notes/v3_eer_and_card_c_paper_reading_2026-12-17.md` §2, Chang & Bergen tested *only* Pre-LN GELU models up to 1B (`Pythia 70M–1B`, `GPT-2 small–large`) and explicitly warn in §A.5 that untuned logit lens yields false negatives in early layers. Furthermore, raw `bigram_r` is confounded by unigram frequency (in `Pythia-1B`, `keep-only-Attn₀` gets raw `bigram_r = 0.373` solely from unigram frequency, dropping to `partial_r(bg | uni) = −0.006` once unigram surprisal is partialed out).
- **Data & bigram reference:** `10M` streaming `Salesforce/wikitext` (`wikitext-103-raw-v1`, train split) tokens per tokenizer to estimate Dirichlet-smoothed `P_bg(y | a)` (`α = 10`, `seen_bigram_frac = 0.862` for all 3 tokenizers) and `P_uni(y)`. Evaluated on strictly disjoint validation split (`512 × 128 = 65,536` tokens for full/logit-lens; `256 × 128 = 32,768` tokens for `C3` ablations; `512 × 128` for `C1/C2` on `≤ 2.8B` and `256 × 128` on `7B`).
- **Residual hook & zero-mask checks:** Uses `AllLayerWriteAdapter` (`OLMo-2` hooks `post_attention_layernorm` and `post_feedforward_layernorm` outputs, the exact tensors added to the residual stream). HF stale-weight guard enabled.
  - **`IC-C1` (full logits vs `lm_head(final_norm(X_L))`):** `0.00e+00` on all `5/5` models.
  - **`IC-C2` (empty-model `CE` vs direct `lm_head(final_norm(X_0))`):** `1e-6` to `5e-6` on all `5/5` models.
- **Regularization sensitivity guard (`rel_alpha`):** To ensure Chang & Bergen's fixed `α = 1.0` did not over-regularize `X₀`, we also computed `α_rel = 10⁻³ · mean(diag(XᵀX))` at `{0, 1, 2, L−1, L}` and uncentered `R²`. Results agree within `≤ 0.4°` on all 5 models (e.g., `OLMo-2-1B` `L1`: `3.69°` vs `3.7°`, `R²_in = 0.898`; `OLMo-2-7B` `L1`: `3.41°` vs `3.3°`, `R²_in = 0.980`).

---

## 3. Master 5-Model Table

| Model (`L, d`) | `rms₀ → rms₁` (`ratio`) | `C1 rot_in` `L1 / L_end` (`% L0`) | `C1 rot_out` `ΔL0` | `C2 cov(0,1)` (med int.) | `empty` `pr` (`CE`) | `keepM₀` `pr` (`Δ`) | `keepA₀ / B₀` `Δpr` | `ablM₀` `ΔCE` (`Δpr`) | Worst `ablM` `ΔCE` (`Δpr`) | `lens pr ≥ 0.30` (state `ℓ/L`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pythia-1B` (`16, 2048`) | `0.022 → 0.616` (`28.4×`) | `72.9° / 84.2°` (**86.5%**) | `−27.5°` | `0.107` (`0.918`) | `+0.028` (`12.65`) | `+0.353` (**`+0.325`**) | `−0.034 / +0.306` | **`+6.54`** (`−0.326`) | `L0 +6.54` (`L0 −0.326`) | `1 / 16` (`0.06`) |
| `Pythia-2.8B` (`32, 2560`) | `0.019 → 0.728` (`39.0×`) | `71.7° / 86.1°` (**83.3%**) | `−17.6°` | `0.091` (`0.945`) | `+0.083` (`12.50`) | `+0.370` (**`+0.287`**) | `+0.012 / +0.272` | **`+8.02`** (`−0.314`) | `L0 +8.02` (`L0 −0.314`) | `1 / 32` (`0.03`) |
| `OLMo-1B` (`16, 2048`) | `0.008 → 0.043` (`5.30×`) | `34.5° / 76.9°` (**44.9%**) | `−9.4°` | `0.236` (`0.886`) | `+0.246` (`10.25`) | `+0.281` (`+0.035`) | `+0.041 / +0.110` | **`+3.84`** (`−0.095`) | `L0 +3.84` (`L0 −0.095`) | `1 / 16` (`0.06`) |
| `OLMo-2-1B` (`16, 2048`) | `0.128 → 0.142` (`1.11×`) | `3.7° / 69.7°` (**5.3%**) | `−3.6°` | `0.774` (`0.829`) | `+0.179` (`13.58`) | `+0.170` (**`−0.009`**) | `+0.001 / +0.006` | **`+0.66`** (`+0.001`) | `L15 +0.68` (`L11 −0.042`) | `15 / 16` (`0.94`) |
| `OLMo-2-7B` (`32, 4096`) | `0.0665 → 0.0714` (`1.07×`) | `3.3° / 76.7°` (**4.3%**) | `−1.3°` | `0.823` (`0.925`) | `+0.298` (`13.16`) | `+0.319` (**`+0.021`**) | `+0.038 / +0.053` | **`+0.105`** (`+0.005`) | `L31 +0.233` (`L23 −0.022`) | `1 / 32` *(from `0.299`)* |

*(Note: `pr` = `partial_r(model_surp, bg_surp | uni_surp)`. On `OLMo-2-1B`, `lens_pr` stays flat `0.174–0.198` through `state 10` (`63%` depth), then climbs `0.246 → 0.253 → 0.289 → 0.290 → 0.308 → 0.324` across `states 11–16`. Full-model `CE / ab_partial_r`: `Pythia-1B 3.347 / +0.361`, `Pythia-2.8B 3.095 / +0.340`, `OLMo-1B 2.958 / +0.355`, `OLMo-2-1B 3.135 / +0.328`, `OLMo-2-7B 2.796 / +0.292`. On `OLMo-2-7B`, `C1` was evaluated on 20 layers `{0,1,2,3,4,6,8,…,30,31,32}` and `C2/C3/C4` on all 32 layers.)*

---

## 4. Brief Literature Check (Pending Full-PDF Audit Before Any Confirmation)

Exact verified arXiv titles in this neighborhood (only `2504.15471v3` has been read in full so far):
- **Chang & Bergen (NeurIPS 2025, `arXiv:2504.15471v3`):** *Bigram Subnetworks: Mapping to Next Tokens in Transformer Language Models* — establishes the `L0` MLP bigram concentration and `§5.1` rotation jump on Pre-LN GELU (`Pythia`, `GPT-2`). Note they cite larger early-layer gradients (Shleifer et al. 2021) as a mechanism for `L0` plurality even at step 0.
- **Sun et al. (2025, `arXiv:2502.05795`):** *The Curse of Depth in Large Language Models* — analyzes Pre-LN depth-variance explosion and deep-layer redundancy (and LayerNorm Scaling); full PDF not yet read.
- **Kim et al. (2025, `arXiv:2502.02732`):** *Peri-LN: Revisiting Normalization Layer in the Transformer Architecture* — analyzes peripheral normalization and variance control; full PDF not yet read.
- **Csordás, Manning & Potts (2025, `arXiv:2505.13898`):** *Do Language Models Use Their Depth Efficiently?* — analyzes depth utilization / layer skipping across modern LLMs including OLMo; full PDF not yet read.
- **OLMo Team (2025, `arXiv:2501.00656`):** *2 OLMo 2 Furious* — introduces `OLMo-2`'s reordered Post-RMSNorm + QK-Norm; full PDF not yet audited for `L0` rotation/bigram.
- Also check Lad et al. (*The Remarkable Robustness of LLMs: Stages of Inference?*) and any papers citing `2504.15471` before escalating Card C.

**Preliminary novelty status:** Known that Pre-LN suffers from deep-layer redundancy / early-layer concentration ("curse of depth") and that `OLMo-2` / `Peri-LN` stabilizes residual variance. What appears untested in Chang & Bergen (`2504.15471`) is that **the entire sharp `L0` bigram-rotation and `MLP₀`-ablation cliff (`83–87%` of rotation in `L0`, `+6.5` to `+8.0` nat `ΔCE`) vanishes in `OLMo-2` (`4–5%` in `L0`, `+0.11` to `+0.66` nat `ΔCE`) and turns into a smooth ramp across depth**. Whether this is already reported in `2502.05795`, `2502.02732`, `2505.13898`, or a `2504.15471` follow-up — and whether it is a trivial consequence of `rms[1]/rms[0] ~ 1` — must be checked directly before escalating.

---

## 5. Proposed Next Checks (Do NOT Run Until Advisor Claude Reviews Together With Cards A & B)

1. **Read full PDFs** of `2502.05795`, `2502.02732`, `2505.13898`, and papers citing `2504.15471`.
2. **De-confound normalization vs. SwiGLU / vocab (~30 min on `s7`):** Add a standard **Pre-LN RMSNorm SwiGLU** model (e.g., `Llama-3-8B` or `Qwen2.5-1.5B`) and a **Peri-LN** model (e.g., `Gemma-2-2B`).
3. **Training-time trajectory on `OLMo-2-1B` (~20 min on `s7`):** Run `probe_card_c_bigram.py` on `step 10k, 100k, 300k, 1M` (when `R₀` decays from `>> 1` toward `~1` per Stage 2 Candidate 1) to test whether `OLMo-2` *starts* with a Pre-LN-like `L0` rotation cliff and *evacuates* it as `post_*_layernorm` gains shrink. (Note: do **not** assume this matches Candidate 1 until tested.)
4. **Controlled causal test + §3.1 continuous sparsification:** Run exact Chang & Bergen §3.1 continuous sparsification on `OLMo-2-1B` vs `Pythia-1B`, and/or test `C1/C3` on our own matched 89M `pre_ln` vs `post_olmo2` vs `post_matched_gamma` models from `train_stage2.py`.
