# Tycho Survey v3 — Card D Report: Layer-0 Dependence vs. `rms₁ / rms₀`

- **Date:** 2026-12-18
- **Verdict:** **FAIL — ARCHIVE CARD D.**
- **Trigger & Stopping Rule:** `notes/v3_first_batch_review_2026-12-17.md` (`8aeba6c`, §4).
- **Pre-Registered Predictions & 4-PDF Audit:** `notes/v3_card_d_lit_audit_and_test1_predictions_2026-12-18.md` (**commit `f004e54`**, pushed `2026-12-18 01:23:30 +0900` — **strictly before** Test 1B was launched at `01:25:30 +0900`).
- **Artifacts:** `scripts/v3/probe_card_d.py`, `scripts/v3/analyze_card_d.py`, `docs/results/v3_card_d/rms_only/*.json` (4 blind Test 1A files), `docs/results/v3_card_d/ablate/*.json` (9 Test 1B files), `card_d_summary_9.csv`, `card_d_scorecard.json`, `fig_v3_card_d_l0_scale.png`.

![Card D Test 1B](fig_v3_card_d_l0_scale.png)

---

## 1. Executive Summary & Verdict

The hypothesis that `rms₁ / rms₀` governs Layer-0 dependence (and Layer-0 `MLP₀` bigram concentration) across Transformer architectures **failed the pre-registered blind out-of-sample test (Test 1B)**:

1. **Binary threshold rules (3 threshold-bearing unseen models): `1/3` PASS** on the primary metric `max(zA0, zM0)` — and **`1/3` PASS on every other ablation metric** (`max(mA0, mM0)`, `zM0`, `mM0`, `zB0`, `mB0`):
   - `Qwen/Qwen2.5-1.5B` (`19.75× ≥ 10`): `max(zA0, zM0) = +11.05` nats (`≥ 2.0` **PASS**; `zA0 = +11.05`, `zM0 = +2.27`).
   - `LGAI-EXAONE/EXAONE-4.0-1.2B*` (`1.88× ≤ 2`, Post-RMSNorm + QK-Norm): `max(zA0, zM0) = +3.63` nats (`≤ 1.0` **FAIL**; `mM0 = +3.74`).
   - `ibm-granite/granite-3.1-2b-base` (`0.86× ≤ 2`, **Pre-RMSNorm + μP crucible base model**, `full_ce = 2.38`): `max(zA0, zM0) = +7.46` nats (`≤ 1.0` **FAIL** — also triggers the pre-registered `≥ 2.0` falsification criterion; mean ablation `mA0 = +2.67`, `mM0 = +1.04`).
   - Even one of the **original 5 Card C models**, `OLMo-2-0425-1B` (`1.11×`), violates `≤ 1.0` nat once `Attn₀` is ablated (`zA0 = +2.21`, `mA0 = +1.22`; Card C had only ablated `MLP₀ = +0.66`). Only `OLMo-2-1124-7B` (`1.07×`, `zA0 = +0.54`, `zM0 = +0.11`) sits below `1.0` nat.
2. **Combined rank correlation (`n = 9`, threshold `ρ ≥ 0.80`, exact two-sided permutation `p`):**
   - **Primary `max(zA0, zM0)`:** **`ρ = +0.583` (`p = 0.1080`) → FAIL** *(base-only `n = 8` excl. `EXAONE-4.0-1.2B*`: `ρ = +0.524`, `p = 0.1966`)*.
   - `zM0` alone: `ρ = +0.767` (`p = 0.0214`) → **FAIL** (`< 0.80`; `n = 8`: `+0.738`).
   - `d_keepM0_pr` (keep-only `MLP₀` bigram gain over empty model): `ρ = +0.417` (`p = 0.2696`) → **FAIL**.
   - On the original 5 Card C models alone, `rms₁ / rms₀` had `ρ = +1.000` (`p = 0.0167`) with `max_z0`, `max_m0`, `zM0`, and `mM0`; adding 4 unseen families broke that perfect monotonicity.
   - *(Transparent exception:)* Mean-ablation `max(mA0, mM0)` is the sole metric reaching `0.80` on `n = 9` (`ρ = +0.817`, `p = 0.0108`; `unseen_4` `ρ = +1.000`, `p = 0.0833`), but drops to `+0.738` (`p = 0.0458`) when excluding post-trained `EXAONE-4.0-1.2B*` and still fails `1/3` binary rules (`Granite = 2.67`, `EXAONE = 3.74`).
3. **Stopping rule executed:** Per `8aeba6c` §4 and `f004e54`, **Test 2** (retraining the 3 missing Stage-2 89M arms, ~6 GPU hours) and **Test 3** (`OLMo-2-1B`/`7B` checkpoint trajectories) were **NOT** run. Card D is archived.

*(What remains intact: our earlier Candidate 1 / Stage-2 finding that, **within** the OLMo-2 Post-RMSNorm + QK-Norm architecture, `embed_scale = 50` and RMSNorm gain WD modulate early Layer-0 evacuation with `|Δval_bpb| < 0.005`. What fails is the claim that `rms₁ / rms₀` predicts Layer-0 dependence or bigram concentration across architectures.)*

---

## 2. Protocol & Integrity / Reproducibility Checks

- **Dataset & tokenization:** Exact `256 × 128 = 32,768` WikiText-103 validation tokens (`wt103_val.txt`, SHA-256 `93abc2e0cd803097893a176fd0de13e75c77a1414c5e64af7bbcf705068938c5`) and Dirichlet-smoothed (`α = 10.0`) empirical unigram/bigram surprisals over ~10M WikiText-103 train tokens (`wt103_train_62mb.txt`, SHA-256 `2fdea26dcf3d2338efd5d61501d92498d8cdf85261036bd4eec6998974a8ad16`).
- **Precision & compute:** All 9/9 Test 1B runs executed in **`fp32`** on `s7` GPU (total ~28 min including HF downloads; temporary HF caches on `s7` and `s82` deleted afterward).
- **IC assertions:** **9/9 PASS** — `max IC-D0` (residual closure `‖h₁ − (h₀ + Δh_a + Δh_m)‖_∞ / ‖h₁‖_∞`) = **`0.0e+00`**; `max IC-D1` (`|CE_empty − CE_direct(h₀)|`) = **`1.0e-05`** (`SmolLM2-1.7B`; `0.0` on the other 8).
- **Test 1A (`s82` CPU `fp32`) vs. Test 1B (`s7` GPU `fp32`):** `|Δ(rms₁/rms₀)| = 0.000000` on all 4/4 unseen models.
- **Card C vs. Test 1B cross-check (5 existing models):** `|ΔzM0| ≤ 1.0e-05` (`0.00000` on 4/5, `-0.00001` on `OLMo-1B`) and `Δd_keepM0_pr = 0.00000` on all 5/5. *(Note: `card_c_summary.csv` listed `OLMo-2-1B` `full_ce = 3.13522` from `n_seqs_eval = 512`, while its `n_seqs_ablate = 256` `ab_ce = 3.10062` matches Test 1B's `3.10062` identically.)*

---

## 3. Full 9-Model Results (Sorted by `rms₁ / rms₀`)

All `ΔCE` values are in **nats** (`zero` = zero-ablation, `mean` = dataset mean-ablation; `zM1` = Layer-1 MLP zero-ablation control). `dKM0`, `dKA0`, `dKB0` are `keep-only` `Δpartial_r(bigram | unigram)` relative to the empty model; `dZM0p` is `Δpartial_r` when zero-ablating `MLP₀`. `cos = cos(h₀, Δh₀)` and `∠(h₀, h₁)` are exact from global RMS norms via the law of cosines (`h₁ = h₀ + Δh₀`).

| Model (`*` = post-trained) | Split | Norm / Scale | Tied | `rms₁/rms₀` | `‖Δh₀‖/‖h₀‖` | `cos` | `∠(h₀,h₁)` | `full CE` | `zA0` | `zM0` | **`maxZ`** | `mA0` | `mM0` | `maxM` | `zB0` | `zM1` | `dKM0` | `dKA0` | `dZM0p` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Granite-3.1-2B-base` | **NEW** | Pre-RMSNorm+μP | Y | **0.857** | 1.000 | −0.633 | 64.6° | 2.38 | 7.46 | 1.29 | **7.46** | 2.67 | 1.04 | 2.67 | 7.64 | 0.24 | +0.049 | −0.099 | −0.046 |
| `OLMo-2-7B` (`3896B`) | old | Post-RMSNorm+QK | N | **1.074** | 0.554 | −0.139 | 30.7° | 2.77 | 0.54 | 0.11 | **0.54** | 0.36 | 0.07 | 0.36 | 1.44 | 0.09 | +0.021 | +0.038 | +0.005 |
| `OLMo-2-1B` (`4001B`) | old | Post-RMSNorm+QK | N | **1.111** | 0.670 | −0.159 | 36.5° | 3.10 | 2.21 | 0.66 | **2.21** | 1.22 | 0.57 | 1.22 | 1.96 | 0.54 | −0.009 | +0.001 | +0.001 |
| `EXAONE-4.0-1.2B*` | **NEW** | Post-RMSNorm+QK | Y | **1.876** | 1.834 | −0.230 | 72.1° | 6.37 | 1.95 | 3.63 | **3.63** | 0.66 | 3.74 | 3.74 | 4.78 | 0.43 | +0.015 | −0.005 | −0.183 |
| `OLMo-1B` (`3048B`) | old | Pre-LN (np) | N | **5.299** | 5.089 | +0.115 | 72.6° | 2.95 | 4.17 | 3.84 | **4.17** | 4.76 | 3.50 | 4.76 | 6.68 | 2.40 | +0.035 | +0.041 | −0.095 |
| `SmolLM2-1.7B` | **NEW** | Pre-RMSNorm | Y | **8.174** | 8.141 | −0.029 | 84.6° | 2.79 | 4.25 | 8.42 | **8.42** | 3.66 | 7.64 | 7.64 | 7.17 | 7.71 | +0.112 | −0.074 | −0.371 |
| `Qwen2.5-1.5B` | **NEW** | Pre-RMSNorm+bias | Y | **19.749** | 19.734 | −0.010 | 87.7° | 2.85 | 11.05 | 2.27 | **11.05** | 8.89 | 2.89 | 8.89 | 8.94 | 0.58 | −0.033 | +0.132 | −0.039 |
| `Pythia-1B` (`143k`) | old | Pre-LN (par)+bias | N | **28.456** | 28.392 | +0.047 | 85.3° | 3.34 | 2.17 | 6.54 | **6.54** | 0.78 | 6.66 | 6.66 | 5.89 | 0.80 | +0.325 | −0.034 | −0.326 |
| `Pythia-2.8B` (`143k`) | old | Pre-LN (par)+bias | N | **39.093** | 39.024 | +0.056 | 85.3° | 3.09 | 4.34 | 8.02 | **8.02** | 0.45 | 6.79 | 6.79 | 7.23 | 0.12 | +0.287 | +0.012 | −0.314 |

### Pre-Registered Prediction Scoring (`f004e54`)

| Metric | `Qwen2.5` (`≥ 2`) | `EXAONE*` (`≤ 1`) | `Granite` (`≤ 1`) | Binary | `ρ₉` (`p_exact`) | `ρ₈` excl. EXAONE* (`p`) | `ρ₄` unseen (`p`) | `ρ₅` Card C (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`max(zA0, zM0)` (primary)** | 11.05 (**P**) | 3.63 (**F**) | 7.46 (**F**) | **1/3** | **+0.583** (0.1080) | +0.524 (0.1966) | +0.800 (0.3333) | +1.000 (0.0167) |
| `max(mA0, mM0)` | 8.89 (**P**) | 3.74 (**F**) | 2.67 (**F**) | **1/3** | +0.817 (0.0108) | +0.738 (0.0458) | +1.000 (0.0833) | +1.000 (0.0167) |
| `zM0` alone | 2.27 (**P**) | 3.63 (**F**) | 1.29 (**F**) | **1/3** | +0.767 (0.0214) | +0.738 (0.0458) | +0.400 (0.7500) | +1.000 (0.0167) |
| `mM0` alone | 2.89 (**P**) | 3.74 (**F**) | 1.04 (**F**) | **1/3** | +0.750 (0.0255) | +0.738 (0.0458) | +0.400 (0.7500) | +1.000 (0.0167) |
| `zB0` (whole Block₀) | 8.94 (**P**) | 4.78 (**F**) | 7.64 (**F**) | **1/3** | +0.367 (0.3363) | +0.262 (0.5364) | — | — |
| `mB0` (whole Block₀) | 10.37 (**P**) | 5.11 (**F**) | 5.37 (**F**) | **1/3** | +0.750 (0.0255) | +0.714 (0.0576) | — | — |
| `zA0` / `mA0` | — | — | — | — | +0.267 / +0.083 | +0.167 / 0.000 | +0.400 / +0.800 | +0.700 / +0.100 |
| `d_keepM0_pr` | — | — | — | — | +0.417 (0.2696) | +0.452 (0.2675) | — | — |

---

## 4. Post-Hoc Diagnostics *(Do NOT Rescue Card D)*

1. **Why `Granite-3.1-2B-base` broke `rms₁ / rms₀`:** `Granite` uses μP scaling (`embedding_multiplier = 12.0`, `residual_multiplier = 0.22`, `logits_scaling = 8.0`, `attention_multiplier = 1/64`, no QKV/MLP bias). Its `rms₁ / rms₀ = 0.857` is smaller than `OLMo-2-7B`'s `1.074` *not* because Layer 0 writes little, but because `Δh₀` **cancels `h₀`** (`cos(h₀, Δh₀) = −0.6326`, `‖Δh₀‖/‖h₀‖ = 1.0001`), rotating the stream by `64.6°` (vs. `OLMo-2-7B` `30.7°`, `OLMo-2-1B` `36.5°`). Moreover, `zA0 = +7.46` drops to `mA0 = +2.67` under mean ablation (`4.79` nats from `Attn₀`'s constant mean shift alone, plus `+2.67` nats token-dependent), while `zM1 = +0.24` (`31×` smaller).
2. **Post-hoc geometric predictors (`n = 9`):**
   - `‖Δh₀‖ / ‖h₀‖`: `ρ(max_z0) = +0.733` (`p = 0.0311`), `ρ(max_m0) = +0.867` (`p = 0.0045`), `ρ(mB0) = +0.833` (`p = 0.0083`).
   - `∠(h₀, h₁)`: `ρ(max_z0) = +0.833` (`p = 0.0083`), `ρ(max_m0) = +0.950` (`p = 0.0003`), `ρ(mB0) = +0.917` (`p = 0.0013`).
   - `‖Δh₀,mlp‖ / ‖h₁‖`: `ρ(zM0) = +0.867` (`p = 0.0045`), `ρ(mM0) = +0.917` (`p = 0.0013`); `‖Δh₀,attn‖ / ‖h₁‖`: `ρ(zA0) = +0.350`, `ρ(mA0) = +0.483`.
   - *Skeptical caveat:* `∠(h₀, h₁)` directly quantifies how much `Block₀` alters residual-stream direction, so its correlation with `Block₀` ablation disruption is largely geometric/near-tautological (and we should not promote it into a new card without an independent architectural/training predictor; also recall `OLMo-1B` in `8aeba6c` §3 showed rotation/probe decoupling from ablation).
3. **Sub-layer & bigram heterogeneity:**
   - `Qwen2.5-1.5B` (`19.75×`, QKV bias) concentrates Layer-0 dependence in **`Attn₀`** (`zA0 = +11.05`, `mA0 = +8.89`) rather than `MLP₀` (`+2.27`, `+2.89`), with `d_keepA0_pr = +0.132` vs. `d_keepM0_pr = −0.033`.
   - `SmolLM2-1.7B` (`8.17×`) shows massive ablation cost in **both** `MLP₀` (`+8.42`) and `MLP₁` (`+7.71`).
   - `EXAONE-4.0-1.2B*` (`1.88×`, Post-RMSNorm + QK-Norm) relies heavily on `MLP₀` (`zM0 = +3.63`, `mM0 = +3.74`, `dZM0p = −0.183`, vs. `zM1 = +0.43`).
   - Strong `keep-only MLP₀` bigram gain (`+0.325`, `+0.287`) is unique to `Pythia-1B/2.8B` (untied, parallel residual) among the 9 models.

---

## 5. Summary of 4-PDF Full-Text Literature Audit

Full page-by-page audit (plus PyMuPDF vector/raster inspection, with text claims and vector-extracted plot coordinates strictly separated) is recorded in `notes/v3_card_d_lit_audit_and_test1_predictions_2026-12-18.md` (`f004e54` §1):

- **`2501.00656v3` (OLMo 2, 58/58 pp.):** No `rms₁/rms₀` (§3.2 excludes embeddings), no `γ`/WD on RMSNorm, no Layer-0 ablation; only §3.4.2 Fig. 10 embedding-matrix L2 norm ± WD.
- **`2502.02732v3` (Peri-LN, 37/37 pp.):** No `rms₁/rms₀`, no Layer-0 ablation; Fig. 9(b) Output-LN `γ` starts at `1.0`, rises to `~2.1` deep, dips to `~0.7–0.8` in layers 0–4.
- **`2502.05795v6` (Curse of Depth, 32/32 pp.):** No `rms₁/rms₀` (App. A.1.2 assumes `σ²_{x_k} ≥ 1`), no `MLP₀/Attn₀` ablation, no Post-RMSNorm/Peri-LN. *Correction from vector PDF:* Figs. 2, 3, 7 **do** plot whole-block 0-indexed Layer-0 pruning drops without printing numbers in prose (e.g., `LLaMA-130M` ARC-e: Pre-LN `−14.18`, LNS `−6.43`, Post-LN `−1.13`; `BERT-Large −0.16` vs. `Qwen3-8B −49.16`).
- **`2505.13898v3` (Csordás et al., 44/44 pp.):** *Correction from vector PDF:* Figs. 18–20 **do** plot `‖Δh_l‖₂ / ‖h_l‖₂` including `l = 0`, though prose never cites `l = 0` and Figs. 18–19 clip at `y = 1.5` (hiding `Qwen 3 8B/14B/32B` `l = 0` values `6.19/8.47/14.81`; unclipped `OLMo 2 7B` `‖h₁‖₂/‖h₀‖₂ = 1.07×` matches our `1.074×`). Whole-block skipping only, zero intermediate checkpoints.

---

## 6. Limitations & Confounds

- **Post-trained model in Test 1:** `LGAI-EXAONE/EXAONE-4.0-1.2B` is a post-trained hybrid-reasoning model (`eos_token = '[|endofturn|]'`, `add_bos_token = False`; raw WT-103 `full_ce = 6.37` without `[BOS]`). It was selected blind before any ablation and is therefore kept in primary scoring; dropping it (`n = 8`) still leaves Test 1 failed (`Granite` fails `≤ 1` on all 6 metrics; `ρ₈` drops to `+0.524` for `max_z0` and `+0.738` for `max_m0`).
- **Tied vs. untied embeddings:** All 4 unseen official ungated models have tied embeddings (`empty_ce = 69.7–151.9` due to self-similarity logits), while all 5 existing Card C models are untied (`empty_ce = 10.2–13.6`). This confounds `keep-only` logit-lens metrics (`d_keep*`), though not full-model Layer-0 ablation (`zA0/zM0/mA0/mM0`).
- **Gated models excluded:** `meta-llama/Llama-3.2-1B` and `google/gemma-2-2b` are `gated=manual` on HF and were not queried (no unofficial mirrors used).
- **Explicitly not run (per `8aeba6c` §4 stopping rule):** Test 2 (Stage-2 89M retraining of `post_olmo2_nowd`, `post_olmo2_wd02`, `post_scale_emb`), Test 3 (`OLMo-2-1B`/`7B` checkpoint trajectories), and Chang & Bergen §3.1 continuous sparsification.
