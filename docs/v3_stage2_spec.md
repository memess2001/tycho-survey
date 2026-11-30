# Tycho Survey `v3` Stage 2 — Pre-Registered Causal Surgery Specification (`v2.0`)

> **Branch:** `origin/v3-roadmap` (`docs/ROADMAP.md` and `origin/relay-confirm` @ `88aeb84` strictly untouched).
> **Status:** `v2.0` pre-registered **BEFORE** launching Stage 2 de-confounding runs (`Arms A/B/C/D`) or multi-seed confirmation, incorporating all findings from Claude's independent audit ([notes/v3_first_look_2026-11-30.md](../notes/v3_first_look_2026-11-30.md)).

---

## 1. Scientific Question & Corrected Literature Positioning

Stage 1 ([v3_stage1_overnight_report.md](results/v3_stage1_overnight_report.md)) and Claude's independent recomputation (`scripts/v3/v3_first_look_audit.py`) established that `OLMo-2` (`1B`, `7B`, `13B`) initializes inside-branch Post-RMSNorm gains at $\gamma = 1.0$ against `embed_tokens` `std = 0.02` ($\mathcal{R}_0(0) = 50.8$), causing Layer 0 to dominate Layer 1's input (`dA0 = 6.85–9.53 nats`) until decoupled weight decay on norm gains (`decay_norm_and_bias = true`, `wd = 0.1`, `decay_embeddings = false`) pulls mean $\gamma$ down along $\exp(-0.1 \int \eta\,dt)$ toward the embedding scale (`∫lr ≈ 11.5–18.2`, `R_0 ≈ 1.0–2.9`).

### Literature Positioning (Audited 2026-11-30)
1. **Swin Transformer V2** (`_init_respostnorm`): Origin of inside-branch residual post-norm; official implementation initializes post-norm gains to **`0`** (not `1`).
2. **ReZero (`2003.04887`), SkipInit, Fixup, LayerScale (`2103.17239`)**: Established that initializing residual branch gains small accelerates early optimization and stabilizes deep Transformers. **Small-gain init on all layers is NOT new.**
3. **Takase et al. (`2312.16903`, *Spike No More*)** & **OLMo-2 Paper (`2501.00656v3`) §3.4.2**: Takase et al. analyzed "small sub-layers + large shortcut (`embed_std ~ 1`)" for spike stability; OLMo-2 §3.4.2 explicitly cited Takase, tested embedding-enlarging remedies, found they hurt convergence speed, and instead disabled weight decay on embeddings while keeping `decay_norm_and_bias = true`.
4. **Kim et al. (ICML 2025, *Peri-LN*)**, **Sun et al. (NeurIPS 2025, *Curse of Depth*)**, & **Lad et al. (2024, *Stages of Inference*)**: Peri-LN noted frozen $\gamma \equiv 1$ hurts loss; Curse of Depth analyzed Pre-LN deep-layer variance growth; Lad et al. attributed static Pre-LN Layer-0 fragility to detokenization.
5. **Narrow Open Question Tested Here:** `OLMo-2` adopted Swin V2's post-norm without Swin V2's zero-init, creating a weight-decay-clocked early Layer-0 dependence regime. **Does this Layer-0 mismatch specifically carry a reproducible, unconfounded optimization/loss cost once separated from (i) global LayerScale (`all 24 γ = 0.02`), (ii) AdamW relative-LR scaling, and (iii) the weight-decay clock itself?**

---

## 2. Model, Data, and Evaluation Protocol (`v2.0`)

| Component | Specification (`stage2_70m` / `89.43M` total, `37.9M` non-embedding) | Notes |
|---|---|---|
| Architecture | 12L, `d=512`, `8` heads, `d_ff=1376` SwiGLU, RoPE ($\theta=10^4$), QK-Norm, untied `lm_head`, no biases | Exact `OLMo-2` block design |
| Data | Pre-packed uint16 `FineWeb-Edu (sample-10BT)` (`train.bin` `1.05B` tok, `val.bin` `2.0M` tok, exact `bpt = 4.61979`), `seq_len = 512` | Identical binary shard & order per seed across all arms |
| Budget & LR | `1.0B` tokens (`15,260` steps × `65,536` tok/step), warmup `400` steps, cosine decay to `0.1×`, `peak_lr = 2.0e-3`, `AdamW (0.9, 0.95)`, `wd = 0.1` (0 on `embed_tokens`) | Calibrated in `86ac3c3` (`∫lr ≈ 17`) |
| **Eval Sample Size (`v2.0` upgrade)** | **`val_seqs = 1,024`** (`524,288` tokens, `16×` larger than v1.0's `64`) and **`diag_seqs = 64`** (`32,768` tokens, `8×` larger than v1.0's `8`) | Eliminates `1–2 nat` ablation jitter and narrows val noise; takes `< 15s` per eval on A100 |

---

## 3. Pre-Registered Stage 2 `v2.0` De-Confounding Matrix (Run on Seed 42 BEFORE Multi-Seed)

All arms share identical architecture, data shard, `peak_lr = 2.0e-3`, and `val_seqs = 1,024 / diag_seqs = 64`:

| Arm ID | Exact Change vs Default `post_olmo2` | Initial $\mathcal{R}_0(0)$ | What It Isolates & Pre-Registered Falsification Prediction |
|---|---|---|---|
| **Baseline: `post_olmo2`** | Default OLMo-2 (`emb_std=0.02`, `all γ=1.0`, `wd_gamma=0.1`) | `50.0` | Apples-to-apples `1,024`-seq baseline (`mean γ` tracks `exp(-0.1 ∫lr)`). |
| **Reference: `post_matched_gamma`** | All `24` gains `γ_init = 0.02` (= LayerScale/ReZero-like) | `1.0` | Apples-to-apples `1,024`-seq reference for full small-gain init. |
| **Arm A: `post_olmo2_nowd`** | Default `post_olmo2` with `gamma_wd = 0.0` **ONLY on the `24` block gains (`attn_norm`, `mlp_norm`)**; `q_norm`, `k_norm`, and `final_norm` stay at `wd = 0.1` | `50.0` | Direct test of the Weight-Decay Clock without perturbing QK-Norm attention sharpness or `final_norm`. |
| **Arm B: `post_scale_emb`** | `emb_std = 0.02`, `all γ = 1.0`, **`embed_scale = 50.0`** (constant multiplier!) | `1.0` | **True confound-free $\mathcal{R}_0(0) = 1$ control:** preserves *exact* AdamW relative LR on BOTH `embed_tokens` (`50η / 1.0 = η / 0.02`) AND all `24` block gains (`η / 1.0`), while matching `post_matched_gamma`'s step-0 write-to-stream ratio at all 12 layers. |
| **Arm C: `post_l0_gamma`** | **ONLY Layer-0 block gains (`L0 attn_norm, mlp_norm`) = `0.02`**; `L1..L11` keep `1.0` | `1.0` | Separates Layer-0 embedding matching from global LayerScale; because `RMS(h_1) ≈ 0.035` vs `γ_1 = 1.0` (`29×` mismatch at L1), tests whether the bottleneck migrates cleanly to Layer 1 (`dA1 + dM1`). |
| **Arm D (Optional): `post_olmo2_wd02`** | Default `post_olmo2` with `gamma_wd = 0.2` **ONLY on the `24` block gains (`attn_norm`, `mlp_norm`)**; `q_norm`, `k_norm`, and `final_norm` stay at `wd = 0.1` | `50.0` | Tests `2×` faster WD clock so default `post_olmo2` traverses full evacuation inside `1.0B` tokens without touching QK-Norm sharpness. |

### Pre-Registered Directional Predictions (Committed BEFORE Launching Any `v2.1` GPU Run)

| Arm | Claude (`2a7a01c`, `v3_first_look_2026-11-30.md` §9) | Antigravity (committed pre-launch) | Key Head-to-Head Discriminator |
|---|---|---|---|
| **Arm A (`post_olmo2_nowd`)** | Mean block gain stays `≥ 0.8`; end `R_0 ≥ 5`, `dA0 > 4` | **Agree:** mean block gain `≥ 0.8`, end `R_0 ≥ 5`, `dA0 > 4`, plus deeper erasure `minCosA < -0.45` (if gain drops `< 0.5`, WD-clock fails for both!) | Falsifies WD-clock if `γ` drops via gradients alone |
| **Arm B (`post_scale_emb`)** | `dA0 < 0.5` throughout; final `val_bpb` does NOT beat `post_olmo2` by `> 0.005`; **`26M`-tok lead `< 0.026`** | `dA0 < 0.5` throughout; **`minCosA > -0.25`** (unlike old Arm 4's `-0.47`); **`26M`-tok lead `≥ 0.026`** (step-0 all-layer ratio drives most early speedup!); final `val_bpb` beats `post_olmo2` by `0.002–0.008` | **`26M`-tok lead (`< 0.026` vs `≥ 0.026`)** distinguishes step-0 scale geometry from `50×` γ AdamW relative LR, with **SwiGLU non-homogeneous pre-activation operating regime (`~0.009` vs `~0.45`, per Claude `9f7e7bf`) as a second candidate factor**! |
| **Arm C (`post_l0_gamma`)** | `dA0 < 0.5` throughout; **`dA1 + dM1` peak `> 2`**; `26M`-tok lead `< 0.026` | **Agree:** `dA0 < 0.5`, bottleneck migrates to Layer 1 (`peak dA1 + dM1 > 2.0` from `29×` L1 mismatch), `26M`-tok lead `< 0.026` | Confirms whether L0-only init simply shifts the mismatch to Layer 1 |
| **Arm D (`post_olmo2_wd02`)** | End `R_0 < 1`, `dA0 < 1` | **Agree:** end `R_0 < 1`, `dA0 < 1`, plus transient positive Hydra bridge (`peak E_sL0 > +0.5` on `64`-seq diag) | Confirms `2×` WD clock completes full evacuation inside `1B` tokens |

---

## 4. Primary Decision Metric & Multi-Seed Sizing Rule

- **Single Primary Metric (for any follow-up multi-seed confirmation):**
  $$\Delta_{\mathrm{bpb}}(s) \equiv \mathrm{val\_bpb}_{\text{1024-seq}}(\text{candidate}, s) - \mathrm{val\_bpb}_{\text{1024-seq}}(\texttt{post\_olmo2}, s)$$
  evaluated at step `15,260` (`1.0B` tokens), **paired by seed $s$**.
- **Power / Seed-Count Rule:** Do NOT assume `N = 3` suffices (a 3/3 sign test has two-sided `p = 0.25`; need `6/6` for sign test `p = 0.031`). After Seed 42 de-confounding identifies which arm (if any) shows a clean unconfounded effect (`|Δ_bpb| ≥ 0.005` or distinct Layer-0/Layer-1 mechanism), estimate between-seed `σ` from `3` seeds of `post_olmo2` first, then set total `N` (e.g., `N = 5–6`) via paired `t`-test power calculation before committing final compute.

---

## 5. Online Instrument Integrity (`IC-v3.2`)

Every logged checkpoint checks cancellation-safe residual reconstruction error `max |h_out - (h_in + dA + dM)| / max(|h_in|, |dA|, |dM|, |h_out|) <= 1e-5` in `fp32`, and records `val_seqs`, `diag_seqs`, `wd_gamma`, `embed_scale`, and full layer-wise `dA[0..11]`, `dM[0..11]`, `gamma_attn[0..11]`, `gamma_mlp[0..11]`, `cosA_stream[0..11]` in `run_meta.json` and `metrics.jsonl`.

---

## 6. Revision History

- **v1.0 (`99cd2b3`, 2026-11-27):** Initial 5-arm pre-registration (`peak_lr = 1e-3`, `val_seqs = 256` in spec, `Arm 4` originally specified `embed_scale = 50` then changed in the same commit to `emb_std = 1.0` based on an inverted AdamW relative-LR argument).
- **v1.1 (`86ac3c3` & `1fdc6bf`, 2026-11-27):** Changed default `peak_lr` from `1e-3` to `2e-3` so `∫lr ≈ 17` matches `OLMo-2` crossing scale; adjusted auto-batch VRAM threshold for L4 (`32×4` on `<38 GB`, `128×1` on `≥70 GB`). Pilot Seed 42 (`d6b12f6`) ran under `val_seqs = 64`, `diag_seqs = 8` (deviating from v1.0 spec's `256` val seqs).
- **v2.0 (`8ea27c5`, 2026-11-30):** Incorporated Claude's independent audit (`notes/v3_first_look_2026-11-30.md`): (1) fixed literature positioning (`Swin V2`, `ReZero`, `LayerScale`, `Takase 2312.16903`, `OLMo-2 §3.4.2`) and corrected WD-clock attribution; (2) corrected reversed AdamW relative-LR reasoning on `embed_scale = 50` vs `emb_std = 1.0`; (3) upgraded evaluation to `val_seqs = 1,024`, `diag_seqs = 64`; (4) paused v1.0 multi-seed and added de-confounding Arms `A / B / C / D`; (5) froze single paired primary metric `Δ_bpb(s)` and explicit power-based seed-sizing rule.
- **v2.1 (2026-11-30, pre-launch fix per Claude `2a7a01c`):** Restricted `gamma_wd` in `build_optimizer` strictly to the `24` residual-branch block gains (`attn_norm`, `mlp_norm`), keeping all `25` remaining 1D gains (`q_norm`, `k_norm`, `final_norm`) at standard `wd = 0.1` so Arms A & D do not perturb QK-Norm attention sharpness; added `gamma_q_norm`, `gamma_k_norm`, `gamma_final_norm` RMS logging to `metrics.jsonl`; committed side-by-side directional predictions (Claude vs Antigravity) for Arms `A / B / C / D` prior to launching GPU runs.
