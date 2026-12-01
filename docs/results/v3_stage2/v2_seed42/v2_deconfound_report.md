# Tycho Survey `v3` Stage 2 (`v2.1`) — 6-Arm De-Confounding Wave Results (Seed 42)

> **Parent Spec:** [docs/v3_stage2_spec.md](../../v3_stage2_spec.md) (`v2.1`, predictions locked pre-launch at `05f5613` / `e361f99`)
> **Raw Data:** All 6 arms' `metrics.jsonl`, `run_meta.json`, `DONE`, `summary_scorecard.json`, and `v2_deconfound_audit.json` are committed in this directory (`docs/results/v3_stage2/v2_seed42/`).
> **Reproducible Audit & Plotter:** [scripts/v3/score_stage2_v2.py](../../../../scripts/v3/score_stage2_v2.py), [scripts/v3/make_stage2_v2_figures.py](../../../../scripts/v3/make_stage2_v2_figures.py).
> **Sample-Size Caution:** All 6 runs are **`N = 1` (Seed 42)** on `89.43M` params (`12L, d=512, 8h, SwiGLU, RoPE, QK-Norm`) × `1.0B` FineWeb-Edu tokens (`15,260` steps, `peak_lr=2e-3`, `∫lr = 16.75`), evaluated on **`val_seqs = 1,024` (`524,288` tokens)** and **`diag_seqs = 64` (`32,768` tokens)**. Single-seed loss gaps (`0.002–0.005 bpb`) are NOT yet multi-seed statistically confirmed; structural/causal effects (`10×–100×` shifts in `dA0`, `dA1`, `E_same_L0`, `mean_γ`, `cosM`) are large-signal mechanistic diagnostics.

![Stage 2 v2.1 6-Arm De-Confounding Wave](fig6_stage2_v2_deconfound_seed42.png)

---

## 1. Instrument Integrity & Optimizer Isolation Check (`IC-v3.2`)

Every run completed `19/19` unique logged checkpoints (`step = 0 .. 15,260`, `~80–82 min/arm` on Colab A100-80GB) with `ic_v3_2_max_rel_err = 0.0e+00` (`100%` pass) and verified `05f5613` optimizer isolation (`gamma_wd` applied strictly to the `24` `attn_norm`/`mlp_norm` gains, leaving `q_norm`/`k_norm`/`final_norm` untouched at `wd = 0.1`):

| Arm (`Seed 42`) | `val_seqs` / `diag_seqs` | `gamma_wd` | `embed_scale` | End `q_norm` RMS | End `k_norm` RMS | End `final_norm` | End Mean Block `γ` | Max `IC-v3.2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`post_olmo2`)** | `1024 / 64` | `0.1` | `1.0` | `0.813` | `0.803` | `2.026` | `0.237` | `0.0e+00` |
| **Arm A (`post_olmo2_nowd`)** | `1024 / 64` | `0.0` | `1.0` | `0.822` | `0.814` | `2.031` | `1.020` | `0.0e+00` |
| **Arm D (`post_olmo2_wd02`)** | `1024 / 64` | `0.2` | `1.0` | `0.823` | `0.814` | `2.026` | `0.128` | `0.0e+00` |
| **Arm B (`post_scale_emb`)** | `1024 / 64` | `0.1` | `50.0` | `0.811` | `0.802` | `2.014` | `0.919` | `0.0e+00` |
| **Arm C (`post_l0_gamma`)** | `1024 / 64` | `0.1` | `1.0` | `0.811` | `0.805` | `2.037` | `0.220` | `0.0e+00` |
| **Ref (`post_matched_gamma`)** | `1024 / 64` | `0.1` | `1.0` | `0.807` | `0.798` | `2.029` | `0.100` | `0.0e+00` |

Across all 6 arms—including `Arm A (wd=0)` and `Arm D (wd=0.2)`—end-of-training `q_norm` (`0.807–0.823`), `k_norm` (`0.798–0.814`), and `final_norm` (`2.014–2.037`) stayed within `±1.5%`, confirming zero QK-Norm attention-sharpness confound.

---

## 2. Literal Pre-Registered Scorecard (Claude vs Antigravity)

Scored strictly against the locked table in [docs/v3_stage2_spec.md](../../v3_stage2_spec.md) (`05f5613` / `e361f99`) with zero post-hoc threshold changes:

| Arm | Pre-Registered Prediction | Owner | Observed (`Seed 42`) | Verdict |
|---|---|---|---|---|
| **Arm A (`nowd`)** | Mean block gain stays `≥ 0.8` throughout | Claude & AG | `min = 0.9923`, `end = 1.0204` | **PASS** |
| **Arm A (`nowd`)** | End `R_0 ≥ 5` | Claude & AG | `R_0 = 9.2097` | **PASS** |
| **Arm A (`nowd`)** | End `dA0 > 4` | Claude & AG | `end dA0 = 5.0655` (`peak = 5.4667`) | **PASS** |
| **Arm A (`nowd`)** | Deeper erasure `minCosA < -0.45` | AG only | `minCosA = -0.3980` | **FAIL** |
| **Arm B (`scale_emb`)** | `dA0 < 0.5` throughout | Claude & AG | `max dA0 = 0.0320` | **PASS** |
| **Arm B (`scale_emb`)** | Final `val_bpb` does NOT beat `post_olmo2` by `> 0.005` | **Claude** | `lead = +0.0001` (`1.0832` vs `1.0833`) | **PASS** |
| **Arm B (`scale_emb`)** | Final `val_bpb` beats `post_olmo2` by `0.002–0.008` | **AG** | `lead = +0.0001` (exact tie!) | **FAIL** |
| **Arm B (`scale_emb`)** | **`26M`-tok lead `< 0.026` [HEAD-TO-HEAD]** | **Claude** | **`lead_26M = +0.0468`** (ref `matched_gamma = +0.0415`) | **FAIL** |
| **Arm B (`scale_emb`)** | **`26M`-tok lead `≥ 0.026` [HEAD-TO-HEAD]** | **AG** | **`lead_26M = +0.0468`** (peak `+0.0628` at `13M`!) | **PASS** |
| **Arm B (`scale_emb`)** | `minCosA > -0.25` | AG only | `minCosA = -0.2740` (at step 200; `-0.17` at end) | **FAIL** |
| **Arm C (`l0_gamma`)** | `dA0 < 0.5` throughout | Claude & AG | `max dA0 = 0.0688` (`end = 0.0080`) | **PASS** |
| **Arm C (`l0_gamma`)** | Bottleneck migrates to L1: `peak (dA1 + dM1) > 2.0` | Claude & AG | **`peak = 5.4064`** (`end dA1 = 4.6515`, `dM1 = 0.2841`) | **PASS** |
| **Arm C (`l0_gamma`)** | `26M`-tok lead `< 0.026` | Claude & AG | `lead_26M = -0.0400` (`+0.0400` *worse*!) | **PASS** |
| **Arm D (`wd02`)** | End `R_0 < 1.0` | Claude & AG | `R_0 = 1.0547` *(missed by `0.055`; Claude falsifier `> 1.5` NOT triggered)* | **FAIL** (literal) |
| **Arm D (`wd02`)** | End `dA0 < 1.0` | Claude & AG | `end dA0 = 1.3301` *(down `-72%` from `4.77` peak!)* | **FAIL** (literal) |
| **Arm D (`wd02`)** | Transient positive Hydra bridge `peak E_sL0 > +0.5` | AG only | **`peak E_sL0 = +1.5037`** | **PASS** |

- **Literal Pre-Registered Totals:** **Claude = `8/11`**, **Antigravity = `9/14`**.
- **Qualitative Verdict:** **Zero core falsifiers triggered for the WD-clock or Layer-1 migration**, and **every single miss revealed genuine, informative physics**!

---

## 3. Master Comparison Table (All 6 Arms, Seed 42, `1,024`-Seq Val / `64`-Seq Diag)

| Arm | `26M` `Δbpb` vs Base | End `val_bpb` (`Δ`) | End `mg / eff_emb` | End `R_0` | Peak/End `dA0` | Peak `dA1+dM1` (`end dA1`) | Min `cosA` / `cosM` | Peak `E_L0` | End `causD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm A (`wd=0.0`)** | `-0.0027` | `1.0861` (`+0.0028`) | `1.020 / 0.135 = 7.56` | `9.21` | `5.47 / 5.07` | `1.00` (`0.15`) | `-0.40 / -0.11` | `+0.08` | `0.218` |
| **Baseline (`wd=0.1`)** | `0.0000` | `1.0833` (`0.0000`) | `0.237 / 0.136 = 1.74` | `2.08` | `4.51 / 4.18` | `0.70` (`0.17`) | `-0.28 / -0.06` | `+0.08` | `0.242` |
| **Arm D (`wd=0.2`)** | `+0.0003` | `1.0814` (`-0.0019`) | `0.128 / 0.136 = 0.94` | `1.05` | `4.77 / 1.33` | `0.68` (`0.16`) | `-0.30 / -0.08` | **`+1.50`** | `0.355` |
| **Ref (`matched_γ=0.02`)** | **`-0.0415`** | **`1.0786` (`-0.0047`)** | `0.100 / 0.137 = 0.73` | `0.22` | `0.13 / 0.03` | `0.28` (`0.23`) | **`-0.08 / -0.09`** | `+0.08` | **`0.601`** |
| **Arm B (`scale_emb=50`)** | **`-0.0468`** | `1.0832` (`-0.0001`) | `0.919 / 5.298 = 0.17` | `0.11` | `0.03 / 0.03` | `0.72` (`0.63`) | `-0.27 /` **`-0.50`** | `+0.12` | `0.466` |
| **Arm C (`l0_γ=0.02`)** | `+0.0400` | `1.0875` (`+0.0042`) | `L0:0.11 / L1..11:1.62` | `0.16` | `0.07 / 0.01` | **`5.41` (`4.65`)** | `-0.34 / -0.12` | `+0.04` | `0.352` |

*(Note: At `step = 200` (`13.1M`), both `Arm A` and `Arm D` showed a transient `-0.011` to `-0.012 bpb` dip relative to `post_olmo2` despite `< 1%` difference in `γ`, then re-converged to `±0.0001` at `steps 700–1,500`; this looks like early warmup `bf16` / trajectory sensitivity.)*

---

## 4. What the 6 Arms Actually Proved (Four Mechanistic Takeaways)

### 1. The Weight-Decay Clock Is Confirmed — With a New Two-Regime "Gradient Equilibrium Floor"
- **Arm A (`wd=0.0`)** proves Claude's WD-clock diagnosis: without block-gain weight decay, `mean_block_gamma` NEVER drops (`min = 0.992`, `end = 1.020`), `R_0` stalls at `9.21`, `dA0` remains trapped at `5.07`, and final `val_bpb` degrades (`+0.0028`).
- **Arm D (`wd=0.2`)** proves the converse: doubling ONLY the `24` block gains' WD drives `dA0` down `-72%` (`4.77 → 1.33`), triggers the exact Stage 1 **Hydra redundancy bridge (`E_same_L0: -0.72 → +1.50`)**, raises `causD` (`0.242 → 0.355`), and improves `val_bpb` (`1.0833 → 1.0814`, `-0.0019` vs baseline and `-0.0047` vs `nowd`)—with **identical** initialization, SwiGLU regime, relative LR, and `eff_embed_rms` (`0.1358` vs `0.1359`)!
- **Why BOTH Claude and Antigravity missed `R_0 < 1.0` on Arm D by `0.055` (`R_0 = 1.055`, `end dA0 = 1.33`)**: Pure exponential decay `exp(-0.2 × 16.75)` predicts `mean_g = 0.035`. Instead, `mean_g` tracked `exp(-0.2 ∫lr)` tightly up to `step 4,000` (`0.243` vs `0.232`), then **clamped onto a flat equilibrium floor at `0.128` (`3.64×` above pure WD!)—matching `eff_embed_rms = 0.136` (`mg / emb = 0.94`)!** Symmetrically, in **Arm B** (where `eff_emb` grew to `5.30`), gradients fought `wd = 0.1` and held `mean_g` at `0.919` (`4.90×` above `exp(-0.1 ∫lr) = 0.187`!).
  - **Synthesis:** Post-RMSNorm block gains obey a **two-regime dynamical law**: (i) **WD-clocked free-fall** while `γ ≫ eff_emb` (overpowered regime), followed by (ii) **gradient-clamped equilibrium** near `γ ~ eff_emb` once `R_0 → 1`. This directly explains why OLMo-2 `1B/7B/13B` tracked `exp(-0.1 ∫lr)` within `7%` for `∫lr ≤ 16` and then flattened out once crossing `R_0 ~ 1`!

### 2. Arm C (`post_l0_gamma`) Proves the Defect Is an All-Layer Interface Mismatch, Not Layer-0-Only
- Shrinking ONLY Layer-0 gains (`γ_L0 = 0.02`, `L1..11 = 1.0`) eliminates `dA0` (`0.008`), **and immediately teleports the `~5 nat` bottleneck to Layer 1 (`peak dA1 + dM1 = 5.41`, `end dA1 = 4.65`)**, making optimization **worse** everywhere (`+0.095` at `6.6M`, `+0.040` at `26M`, `+0.0042` at `1.0B`, worst of all 6 arms).

### 3. Arm B (`post_scale_emb`) Splits Early Speedup from Late Convergence — AND Explains OLMo-2 §3.4.2!
This was the single sharpest surprise of the wave:
- **Early phase (`3.3M → 100M` tokens):** `Arm B` (`embed_scale = 50`, `1×` relative LR on all params) achieves **`-0.0628` at `13M` and `-0.0468` at `26M`**, actually **BEATING `post_matched_gamma` (`-0.0434` / `-0.0415`)**!
  - This **rules out `50×` relative AdamW LR on `γ`** as the cause of early speedup! Early convergence acceleration comes from **all-layer step-0 scale matching (`R_l(0) ~ 1`)** (and potentially active SwiGLU pre-activations `~0.45` vs `~0.009`, per Claude `9f7e7bf`, which may explain why `Arm B` is even faster than `matched_gamma` at `steps 50–200`!).
- **Mid-to-late phase (`131M → 1,000M` tokens):** `Arm B`'s lead **evaporates completely to `0.000` (`Δ = -0.0001` at `1.0B`)**, while `post_matched_gamma` **holds `-0.0047`** (`1.0786` vs `1.0833`, unchanged from `64` to `1,024` val seqs)!
  - **Telemetry pinpoints the exact turning point (`step 1,500 → 2,000`):** Because `embed_tokens` has `wd = 0` and grows `5.3×`, `embed_scale = 50` blows `eff_embed_rms` up to **`5.30`** while `wd = 0.1` caps `mean_g` near `0.92` (`mg / emb` collapses from `1.0` to **`0.17`**!). At the exact step (`s = 2,000`) where `eff_emb` crosses `3.5`, **`MLP0–MLP3` flip into heavy anti-residual erasure (`cosM[0..3] = -0.50, -0.36, -0.27, -0.21`)**, burning early-layer capacity fighting the over-grown embedding shortcut!
  - **Direct connection to OLMo-2 Paper §3.4.2:** OLMo-2 explicitly tested enlarging embeddings (following Takase et al.) and dropped it because it underperformed in final convergence. `Arm B` reproduces that exact late-stage convergence penalty and reveals its internal signature (`eff_emb` overshoot → `mg/emb = 0.17` → `MLP0–3` erasure).
  - **Honest remaining ambiguity between `Arm B` and `Ref (matched_gamma)`:** At `1.0B` tokens, `Ref` beats `Arm B` by `-0.0046` (`1.0786` vs `1.0832`). Two candidate explanations remain: (i) avoiding `Arm B`'s `eff_emb → 5.30` scale drift (`mg/emb = 0.73` vs `0.17`, zero erasure), vs (ii) `Ref`'s `50×` relative AdamW LR on `γ` / smaller SwiGLU pre-activation scale / depth-graded `γ` profile (`0.03 → 0.22`).

### 4. Where Does the Final Loss Advantage Stand? (Strict Honesty)
On `1,024` validation sequences (`Seed 42`, `N = 1`):
- Monotonic WD-clock ladder (zero init/LR/SwiGLU confounds!): `nowd (1.0861)` → `olmo2 (1.0833)` → `wd02 (1.0814)` (`-0.0047` total range; `-0.0019` for `wd02` vs `olmo2`).
- Global small-gain init (`matched_gamma`, Swin V2 / LayerScale-like): `1.0786` (`-0.0047` vs `olmo2`, exact match to v1.0's `-0.0047`, confirming it was NOT 64-seq eval noise—though still `N = 1` seed!).
- **Before claiming ANY final-loss improvement (`-0.0019` or `-0.0047`)**, multi-seed variance calibration (`σ` across `3+` seeds, per `docs/v3_stage2_spec.md` §4) is still required.
