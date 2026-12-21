# Card K Results Report (v3, Revised per Review `4b6d788`; All 8 Models / 22 Run Files)

- Generated (UTC): `2026-12-21T07:57:14Z` | Git: `e953006`
- Spec: `notes/v3_card_k_spec_2026-12-18.md` (`0abd4a8`) | Review: `notes/v3_card_k_review_2026-12-21.md` (`4b6d788`)
- Sealed Pre-Run Predictions (all committed before first scan at `2026-12-18T12:37Z`): Claude `0abd4a8` (`11:38Z`), Antigravity `31100e1` (`12:20Z`), Researcher `f049fc2` (`12:22Z`; saw Claude's summary, independent of Antigravity)
- Run files: `22` (8 models: `OLMo-2-0425-1B`, `OLMo-1B-0724-hf`, `Pythia-70M/160M/410M/1.4B/1B/1B-deduped`)
- Integrity checks: **ALL PASS** — `IC-K1` self-id max err `2.22e-16`, `IC-K2` fp16 round-trip max diff `2.89e-07` (`≤ 1e-4`), `IC-K3` schedule max diff `1.53e-05`, `IC-K4` QKV split max err `4.44e-16`.
- **HF bug caught by `IC-K5`**: `EleutherAI/pythia-1b-deduped` had identical stale `pytorch_model.bin` (LFS OID `0677b767d0e8`) across `step0..step143000`; caught immediately on `21k->24k` (`R=1.0`), switched to distinct `model.safetensors` (`F16`) in `f481102`, and rescanned cleanly.

## 0. Forensic Calibration of Optimizer Decay Clock `D` (Unused Vocab Padding Rows)

Unused padding rows at the end of `embed_in` (`g_s ≡ 0` identically) directly measure the true optimizer decay clock `D`. This settled Pythia-1B's peak LR (`2.5e-4`, NOT README `3.0e-4`), verified OLMo-1B-0724 `mitchish1` to `2e-6` and OLMo-2 `decay_embeddings=false` exactly, and revealed that Pythia ran `gpt-neox v1.0/v2.0`'s clamped cosine (`max(min_lr, 0.5*peak*(1+cos(pi*(min(s,end-warm)-warm)/end)))`) rather than `gpt-neox main`'s later rescaled cosine. All primary Pythia numbers below use the verified `v1.0` `D` (sensitivity vs `neox_main` changes `κ` by `≤ 0.015`, zero verdicts affected).

| Model | Pair | Padding `R` median | Padding `cos` | Predicted `D` | `D − R` | Note |
|---|---|---:|---:|---:|---:|---|
| `olmo1-1b-0724` | `364k->399k` | `0.302644` | `1.000000` | `0.302642` | `-0.000002` | mitchish1 config exact to 2e-6 |
| `olmo2-1b` | `1.34M->1.41M` | `1.000000` | `1.000000` | `1.000000` | `+0.000000` | decay_embeddings=false exact |
| `pythia-70m` | `36k->39k` | `0.774963` | `1.000000` | `0.774676` | `-0.000287` | gpt-neox v1.0 (main gives 0.7718) |
| `pythia-70m` | `36k->50k` | `0.324706` | `1.000000` | `0.324268` | `-0.000438` | gpt-neox v1.0 (main gives 0.3170) |
| `pythia-70m` | `36k->143k` | `0.017650` | `0.999999` | `0.017700` | `+0.000050` | gpt-neox v1.0 (main gives 0.0114) |
| `pythia-160m` | `36k->84k` | `0.161245` | `1.000000` | `0.161189` | `-0.000056` | gpt-neox v1.0 exact |
| `pythia-410m` | `36k->84k` | `0.401502` | `1.000000` | `0.401487` | `-0.000015` | gpt-neox v1.0 exact |
| `pythia-1b` | `36k->84k` | `0.467504` | `0.999997` | `0.467441` | `-0.000063` | proves peak_lr=2.5e-4 (3.0e-4 gives 0.4015) |
| `pythia-1b-deduped` | `36k->84k` | `0.467521` | `1.000000` | `0.467441` | `-0.000080` | proves peak_lr=2.5e-4; safetensors |
| `pythia-1.4b` | `36k->80k` | `0.562032` | `1.000000` | `0.561974` | `-0.000058` | gpt-neox v1.0 exact |

## 1. K-a: OLMo-2-0425-1B (6 Scale-Invariant Matrices) — Pre-Registered Verdict & Three-Part Decomposition

- **Pre-registered verdict (`t₀ ∈ {1.34M, 1.53M}`, `n=192`): `FAIL` (anchored `κ = 1.963 > 1.25`)**
  - Anchored power law `R = a + (1 − a) D^κ`: `κ` = 1.963 [1.667, 2.508] (n=192) (pass `[0.8, 1.25]`), `R²` = 0.9588 [0.9501, 0.9687] (n=192) (pass `≥ 0.95` — **PASS**), `a` = 0.895 [0.885, 0.903] (n=192)
  - Anchored 1-param linear (`κ=1`): `R²_lin` = 0.8896 [0.7763, 0.9310] (n=192)
  - Drop-first-point (`Δ ≥ 20k`): `κ_drop1` = 1.694 [1.410, 2.118] (n=192) (moves toward `1.0` as predicted in `31100e1`)
  - All 4 starts pooled (`500k, 950k, 1.34M, 1.53M`): anchored `κ` = 2.117 [1.860, 2.519] (n=384), `R²` = 0.9406 [0.9245, 0.9589] (n=384)
- **Revised mechanism interpretation (per review `4b6d788` — replaces earlier '2×/5× clock failure' claim)**:
  - Anchored `κ ≈ 2` is primarily an **artifact of pinning `R(1) = 1`** across a rapid `~2%` drop that already occurs before the first `10k`-step sample (`D_1 ≈ 0.83–0.87`). Fitting an equal-parameter **free-intercept straight line** `R = c + b D` (i.e., `κ = 1` plus a fast drop `1 − c − b` below `D = 1`) beats the anchored power law on **`192/192`** OLMo-2 6-SI matrices (`R²` median **`0.9967`** vs `0.9588`). Releasing the intercept in a 3-parameter power law `R = c + b D^κ` yields `κ = 0.69` (NOT `2`).
  - **Three-part weight decomposition on OLMo-2-1B** (`t₀ ∈ {1.34M, 1.53M}`): (1) **~87%** (`c = 0.869`) of weight energy remains locked through `D ≈ 0.3`; (2) **~11%** (`b = 0.111`) forgets linearly in the Kosson decay clock `D` (`κ = 1`, `R² = 0.9967`), consistent with Kosson's random-walk prediction on the unlocked slow subspace; (3) **~2%** (`1 − c − b = 0.018`) disappears within the first `10k`-step interval (matching Antigravity's pre-run prediction `31100e1` that fast OU modes + `R(1)=1` anchoring pull `κ` upward).
  - **Angle (`cos`) caveat**: Anchored `κ_cos = 5.00` drops to free-intercept `κ_cos = 2.36` (line beats anchored on `174/192`, `R² = 0.9689` vs `0.9298`). Because `cos = R / (‖W₁‖/‖W₀‖)` and weight norms shrink by `2–5%` over the window, `cos` mixes norm shrinkage with forgetting and is not an independent clock measure.
- **Companion observation (Kosson equilibrium norm)**: Across 2.2T tokens (`500k → 1.53M`, as `η` falls `2.6×`), `‖W‖_F / √(ηC/2λ)` holds to **1–6%** on `W_V` (`0.95→1.00`), `W_up` (`0.97→1.01`), `W_O` (`0.94→0.97`), `W_down` (`0.94→0.98`) and **14–21%** on `W_Q` (`0.84→0.86`), `W_K` (`0.79→0.81`). Both the equilibrium norm law (from scale-invariance orthogonality) and the `κ = 1` decay clock on the ~11% slow component hold well; what departs from pure random-walk forgetting is that ~87% is locked by restoring curvature and ~2% relaxes rapidly before the first sample.

### 1a. Model Comparison: Anchored Power Law vs. Equal-Parameter Straight Line (`κ = 1` + Fast Drop) vs. 3-Param Free Power

| Group | `n` | Anchored `κ` | Anchored `R²` | Line drop `1−c−b` | Line `c` / `b` | Line `R²` | Free `κ` | Line beats Anchored |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| OLMo-2 six SI (R) | 192 | 1.96 | 0.9588 | +0.0179 | 0.869 / 0.111 | 0.9967 | 0.69 | **192/192** |
| OLMo-2 six SI (cos) | 192 | 5.00 | 0.9298 | +0.0254 | 0.936 / 0.038 | 0.9689 | 2.36 | **174/192** |
| OLMo-2 W_Q (R) | 32 | 2.68 | 0.9416 | +0.0326 | 0.848 / 0.123 | 0.9971 | 0.92 | **32/32** |
| OLMo-2 W_K (R) | 32 | 2.68 | 0.9448 | +0.0357 | 0.836 / 0.129 | 0.9973 | 0.98 | **32/32** |
| OLMo-2 W_V (R) | 32 | 1.59 | 0.9715 | +0.0112 | 0.885 / 0.105 | 0.9940 | 0.49 | **32/32** |
| OLMo-2 W_O (R) | 32 | 1.69 | 0.9663 | +0.0125 | 0.885 / 0.104 | 0.9935 | 0.47 | **32/32** |
| OLMo-2 W_up (R) | 32 | 1.91 | 0.9639 | +0.0172 | 0.872 / 0.116 | 0.9971 | 0.66 | **32/32** |
| OLMo-2 W_down (R) | 32 | 1.95 | 0.9598 | +0.0172 | 0.879 / 0.109 | 0.9963 | 0.59 | **32/32** |
| OLMo-2 W_gate (R) | 32 | 2.25 | 0.9555 | +0.0200 | 0.878 / 0.099 | 0.9981 | 0.82 | **32/32** |
| OLMo-2 lm_head (R, n=2) | 2 | 0.30 | 0.9907 | -0.0120 | 0.774 / 0.238 | 0.9664 | 0.06 | **0/2** |
| OLMo-1 W_O/W_down (R) | 64 | 3.08 | 0.9387 | +0.0169 | 0.905 / 0.081 | 0.9855 | 1.44 | **64/64** |
| OLMo-1 W_Q/W_K (R) | 64 | 1.90 | 0.9827 | +0.0051 | 0.950 / 0.045 | 0.9941 | 1.26 | **61/64** |
| Pythia-70M t=36k O/down (R) | 12 | 0.09 | 0.9871 | -0.0111 | 0.864 / 0.150 | 0.9522 | 0.02 | **0/12** |
| Pythia-160M t=36k O/down (R) | 24 | 0.15 | 0.9854 | -0.0178 | 0.772 / 0.242 | 0.9478 | 0.02 | **1/24** |
| Pythia-410M t=87k O/down (R) | 48 | 0.67 | 0.9788 | -0.0160 | 0.228 / 0.787 | 0.9912 | 0.02 | **48/48** |

### 1b. Extrapolated Fast Drop (`1 − c − b`, Line Model) Across Starts and Learning Rates

Note: `1 − c − b` is extrapolated to `D = 1` across different first-sample gaps (`D_1 ∈ [0.70, 0.94]`), so the monotonic decline with `η₀` on OLMo-2 (~`η^{0.7..1.0}`) is suggestive rather than resolved until sampled at finer step spacing.

| Model & Start | `lr₀` | First gap | First `D` | `W_Q` | `W_K` | `W_V` | `W_O` | `W_up` | `W_down` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `olmo2-1b` `t₀=500000` | `3.63e-04` | +10,000 | 0.696 | 0.0561 | 0.0575 | 0.0211 | 0.0234 | 0.0326 | 0.0327 |
| `olmo2-1b` `t₀=950000` | `2.77e-04` | +10,000 | 0.759 | 0.0496 | 0.0519 | 0.0180 | 0.0196 | 0.0301 | 0.0295 |
| `olmo2-1b` `t₀=1340000` | `1.86e-04` | +10,000 | 0.832 | 0.0374 | 0.0398 | 0.0121 | 0.0132 | 0.0217 | 0.0212 |
| `olmo2-1b` `t₀=1530000` | `1.43e-04` | +10,000 | 0.868 | 0.0297 | 0.0325 | 0.0084 | 0.0096 | 0.0165 | 0.0161 |
| `olmo1-1b-0724` `t₀=364000` | `3.47e-04` | +2,000 | 0.933 | 0.0068 | 0.0057 | 0.0151 | 0.0168 | 0.0223 | 0.0229 |
| `olmo1-1b-0724` `t₀=727000` | `2.16e-04` | +3,000 | 0.937 | 0.0043 | 0.0040 | 0.0113 | 0.0095 | 0.0197 | 0.0194 |

## 2. K-b: OLMo-2-0425-1B Internal Controls (Primary Starts Pooled)

| Role | `κ` median [IQR] | `Δκ` vs 6-SI | `|Δκ| ≥ 0.2` | `a` median [IQR] | `R²` median [IQR] | `R_end` med | `cos_end` med | `nr_end` med | Interpretive note |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---|
| `w_gate` | 2.250 [2.082, 2.329] (n=32) | `+0.287` | **PASS** | 0.905 [0.902, 0.911] (n=32) | 0.9555 [0.9465, 0.9629] (n=32) | 0.9074 | 0.9485 | 0.9596 | Passes anchored rule, but nearly identical to 6-SI in 3-part fit (`drop 0.020` vs `0.018`, `c 0.878` vs `0.869`, `b 0.099` vs `0.111`, `R²_line=0.9981`) |
| `lm_head` | 0.301 [0.227, 0.375] (n=2) | `-1.661` | **PASS** | 0.305 [0.153, 0.458] (n=2) | 0.9907 [0.9884, 0.9931] (n=2) | 0.8371 | 0.8575 | 0.9762 | `n=2` (2 starts × 1 matrix), no fast drop (`-0.012`), anchored beats line `2/2`; descriptive only |
| `norm_gamma` | 0.020 [0.020, 0.020] (n=130) | `-1.943` | **PASS (degenerate)** | 1.000 [0.989, 1.000] (n=130) | -3.5187 [-3.8604, 0.7955] (n=130) | 1.0011 | 0.9998 | 1.0017 | **DEGENERATE FIT** (`κ` pinned at lower bound `0.02`, `a=1.000`, `R²<0`, `R_end≥1.0`); K-b pass is uninformative (see `wd` provenance below) |

**Norm `γ` subroles & weight-decay provenance**: Verified from official `allenai/OLMo` source that OLMo-2 `γ` **IS weight-decayed (`wd = 0.1`)** — `configs/official-0425/OLMo2-1B-stage1.yaml` L54 (`decay_norm_and_bias: true`), `olmo/optim.py` L862–866 (`LayerNormBase` weights routed to `decay` set), and `olmo/model.py` L228 (`class RMSLayerNorm(LayerNormBase)`). Thus `R_end = 1.02–1.05` (`cos = 0.9999`) is not a `wd=0` artifact, but because `attn_norm`/`mlp_norm`/`final_norm` grow outward (`R > 1.0`), the bounded power-law fit collapses onto `a = 1.000, κ = 0.02, R² < 0` and is **degenerate**:
- `attn_norm`: `κ` = 0.020 [0.020, 0.020] (n=32), `a` = 1.000 [1.000, 1.000] (n=32), `R_end` = `1.0208`, `cos_end` = `0.9999`, `nr_end` = `1.0209`
- `mlp_norm`: `κ` = 0.020 [0.020, 0.020] (n=32), `a` = 1.000 [1.000, 1.000] (n=32), `R_end` = `1.0222`, `cos_end` = `0.9999`, `nr_end` = `1.0223`
- `q_norm`: `κ` = 0.020 [0.020, 0.097] (n=32), `a` = 0.986 [0.931, 0.999] (n=32), `R_end` = `0.9986`, `cos_end` = `0.9995`, `nr_end` = `0.9990`
- `k_norm`: `κ` = 0.020 [0.020, 0.271] (n=32), `a` = 0.989 [0.947, 0.999] (n=32), `R_end` = `0.9986`, `cos_end` = `0.9996`, `nr_end` = `0.9993`
- `final_norm`: `κ` = 0.020 [0.020, 0.020] (n=2), `a` = 1.000 [1.000, 1.000] (n=2), `R_end` = `1.0464`, `cos_end` = `0.9994`, `nr_end` = `1.0470`

## 3. K-c: Cross-Family `κ` Summary (Three-Way Split, Confounded by Training Stage & Optimizer `eps`)

| Group | `κ` median [IQR] |
|---|---:|
| `olmo1_post_resid` | 3.082 [2.181, 3.404] (n=64) |
| `olmo1_post_qk` | 1.902 [1.777, 2.097] (n=64) |
| `olmo1_post_all_lin` | 2.622 [1.940, 3.108] (n=224) |
| `pythia_70_160_post_resid_v1` | 0.164 [0.120, 0.376] (n=72) |
| `pythia_70_160_post_resid_main` | 0.159 [0.115, 0.316] (n=72) |
| `pythia_70_160_post_qk_v1` | 0.118 [0.051, 0.275] (n=72) |
| `pythia_70_160_post_resid_cos_v1` | 0.101 [0.069, 0.164] (n=72) |
| `pythia_410_post87k_resid_v1` | 0.666 [0.641, 0.708] (n=48) |
| `pythia_410_1.4b_trans_resid_v1` | 0.278 [0.226, 0.462] (n=192) |
| `pythia_410_1.4b_trans_qk_v1` | 0.278 [0.208, 0.348] (n=192) |
| `pythia_1.4b_trans_resid_cos_v1` | 0.831 [0.518, 1.053] (n=96) |
| `pythia_1b_std_resid_v1` | 0.220 [0.114, 0.291] (n=64) |
| `pythia_1b_dedup_resid_v1` | 0.220 [0.116, 0.299] (n=64) |

Key K-c takeaways (revised per review `4b6d788`):
- **`OLMo-1B-0724` (Pre-LN, `eps=1e-5`, `clip_qkv=8.0`, 0.76T–1.52T tok, `τ₀ = 13.8–24.2`)**: Anchored `κ = 3.08` (`O/down`) and `1.90` (`Q/K`) **falsifies** all three parties' `κ < 1` prediction on OLMo-1B. Under the equal-parameter straight line (`R = c + b D`), line beats anchored on **`64/64`** `O/down` (`R² = 0.9855` vs `0.9387`, `drop = 0.017`) and **`61/64`** `Q/K` (`R² = 0.9941` vs `0.9827`, `drop = 0.005`), and free-intercept `κ` drops to **`1.26–1.44`** (still slightly `> 1`, far below `3.1`). Its norms sit uniformly at **`0.29–0.34 × ‖W‖_eq`** across all roles — consistent with a global optimizer setting such as Adam `eps = 1e-5` (exact config citations in §7.2).
- **`Pythia` (Pre-LN, `eps=1e-8`, 40B–150B tok, `τ₀ = 0.4–5.9`)**: Anchored `κ = 0.05–0.71` (`≪ 1`) and `a = 0.00` (concave-down curves across *median* layers). In the 3-parameter free power fit, `κ` hits the lower bound `0.02`, meaning `R` decreases roughly linearly in `τ`/steps — **active constant-rate learning drift, not stationary exponential forgetting**. Because Pythia's `τ₀` (`0.4–5.9`) is an order of magnitude earlier than OLMo's (`13.8–46.0`), family architecture (`Pre-LN` vs `Post-LN`) is completely confounded with training stage; although Pythia's `κ < 1` satisfies the pre-registered K-c rule, it does not measure the equilibrium forgetting clock the spec targeted. (On `410M/1B/1.4B`, norms also arch `1.00→1.03→0.89`, climbing to `2.07 × ‖W‖_eq`, while `1.4B` pure-angle `κ_cos = 0.831 [0.518, 1.053]`; on `70M/160M`, `κ_cos = 0.101`.)

## 4. Per-(Model, Start) Table (Role Medians; Pythia Uses Verified `v1.0` `D`)

| Model | `t₀` | Tag | `D` variant | `τ₀` | `n` (`[0.3,0.95]`) | `√(η_end/η₀)` | `w_q` `κ`/`a` | `w_k` `κ`/`a` | `w_o` `κ`/`a` | `w_down` `κ`/`a` | `w_gate` `κ`/`a` | `‖W‖₀/eq` (`w_o`) | `‖W‖_end/eq` (`w_o`) |
|---|---:|---|---|---:|---|---:|---|---|---|---|---|---:|---:|
| `olmo1-1b-0724` | 364000 | `primary_post_transient` | `primary` | 13.81 | 8 (8) | 0.985 | 2.21 / 0.96 | 2.05 / 0.96 | 3.54 / 0.95 | 3.30 / 0.92 | 3.31 / 0.91 | 0.29 | 0.29 |
| `olmo1-1b-0724` | 727000 | `primary_post_transient` | `primary` | 24.15 | 8 (7) | 0.945 | 1.79 / 0.96 | 1.82 / 0.96 | 1.55 / 0.92 | 2.94 / 0.93 | 3.04 / 0.92 | 0.33 | 0.34 |
| `olmo2-1b` | 500000 | `secondary_high_lr_sparse` | `primary` | 19.30 | 5 (3) | 0.990 | 2.71 / 0.88 | 2.62 / 0.87 | 2.14 / 0.93 | 2.04 / 0.91 | 2.22 / 0.89 | 0.93 | 0.94 |
| `olmo2-1b` | 950000 | `secondary_high_lr_sparse` | `primary` | 33.83 | 6 (4) | 0.975 | 2.86 / 0.89 | 2.87 / 0.88 | 2.08 / 0.93 | 2.28 / 0.91 | 2.42 / 0.90 | 0.94 | 0.95 |
| `olmo2-1b` | 1340000 | `primary_post_transient` | `primary` | 42.86 | 7 (6) | 0.955 | 2.78 / 0.89 | 2.80 / 0.88 | 1.72 / 0.91 | 2.15 / 0.91 | 2.34 / 0.91 | 0.96 | 0.96 |
| `olmo2-1b` | 1530000 | `primary_post_transient` | `primary` | 45.97 | 8 (8) | 0.940 | 2.55 / 0.88 | 2.55 / 0.88 | 1.46 / 0.90 | 1.88 / 0.89 | 2.12 / 0.90 | 0.97 | 0.98 |
| `pythia-1.4b` | 21000 | `transient_tau_lt_2` | `primary` | 0.40 | 8 (8) | 0.324 | 0.23 / 0.00 | 0.28 / 0.00 | 0.13 / 0.00 | 0.21 / 0.00 | — | 0.66 | 2.00 |
| `pythia-1.4b` | 36000 | `transient_tau_lt_2` | `primary` | 0.67 | 7 (7) | 0.340 | 0.25 / 0.00 | 0.31 / 0.00 | 0.28 / 0.00 | 0.33 / 0.00 | — | 0.80 | 2.00 |
| `pythia-1.4b` | 57000 | `kd_matched_tau1` | `primary` | 1.00 | 4 (4) | 0.386 | 0.31 / 0.00 | 0.40 / 0.00 | 0.43 / 0.00 | 0.44 / 0.00 | — | 0.93 | 2.07 |
| `pythia-160m` | 18000 | `kd_matched_tau1` | `primary` | 1.03 | 4 (4) | 0.977 | 0.03 / 0.95 | 0.13 / 0.00 | 0.04 / 0.00 | 0.07 / 0.00 | — | 0.69 | 0.70 |
| `pythia-160m` | 36000 | `primary_post_transient` | `primary` | 2.02 | 8 (8) | 0.854 | 0.09 / 0.48 | 0.13 / 0.00 | 0.14 / 0.00 | 0.16 / 0.00 | — | 0.72 | 0.74 |
| `pythia-160m` | 72000 | `primary_post_transient` | `primary` | 3.53 | 8 (8) | 0.443 | 0.26 / 0.00 | 0.32 / 0.00 | 0.43 / 0.00 | 0.38 / 0.00 | — | 0.78 | 1.07 |
| `pythia-1b` | 21000 | `sensitivity_transient_tau_lt_2` | `primary` | 0.50 | 8 (8) | 0.604 | 0.18 / 0.00 | 0.19 / 0.00 | 0.10 / 0.00 | 0.19 / 0.00 | — | 0.69 | 1.18 |
| `pythia-1b` | 21000 | `sensitivity_transient_tau_lt_2` | `v1_peak_3.0e-04` | 0.60 | 8 (7) | 0.604 | 0.15 / 0.00 | 0.15 / 0.00 | 0.08 / 0.00 | 0.16 / 0.00 | — | 0.63 | 1.08 |
| `pythia-1b` | 36000 | `sensitivity_transient_tau_lt_2` | `primary` | 0.84 | 8 (8) | 0.340 | 0.29 / 0.00 | 0.29 / 0.00 | 0.28 / 0.00 | 0.34 / 0.00 | — | 0.83 | 1.92 |
| `pythia-1b` | 36000 | `sensitivity_transient_tau_lt_2` | `v1_peak_3.0e-04` | 1.01 | 8 (7) | 0.340 | 0.24 / 0.00 | 0.24 / 0.00 | 0.23 / 0.00 | 0.28 / 0.00 | — | 0.76 | 1.75 |
| `pythia-1b-deduped` | 21000 | `sensitivity_transient_tau_lt_2` | `primary` | 0.50 | 8 (8) | 0.604 | 0.15 / 0.00 | 0.18 / 0.00 | 0.10 / 0.00 | 0.19 / 0.00 | — | 0.69 | 1.18 |
| `pythia-1b-deduped` | 21000 | `sensitivity_transient_tau_lt_2` | `v1_peak_3.0e-04` | 0.60 | 8 (7) | 0.604 | 0.13 / 0.00 | 0.15 / 0.00 | 0.08 / 0.00 | 0.16 / 0.00 | — | 0.63 | 1.07 |
| `pythia-1b-deduped` | 36000 | `sensitivity_transient_tau_lt_2` | `primary` | 0.84 | 8 (8) | 0.340 | 0.27 / 0.00 | 0.29 / 0.00 | 0.28 / 0.00 | 0.34 / 0.00 | — | 0.82 | 1.90 |
| `pythia-1b-deduped` | 36000 | `sensitivity_transient_tau_lt_2` | `v1_peak_3.0e-04` | 1.01 | 8 (7) | 0.340 | 0.22 / 0.00 | 0.24 / 0.00 | 0.23 / 0.00 | 0.29 / 0.00 | — | 0.75 | 1.73 |
| `pythia-410m` | 36000 | `transient_tau_lt_2_and_kd_tau1` | `primary` | 1.01 | 8 (8) | 0.452 | 0.22 / 0.00 | 0.25 / 0.00 | 0.24 / 0.00 | 0.28 / 0.00 | — | 0.82 | 1.44 |
| `pythia-410m` | 72000 | `transient_tau_lt_2` | `primary` | 1.76 | 7 (7) | 0.443 | 0.31 / 0.00 | 0.37 / 0.00 | 0.54 / 0.00 | 0.52 / 0.00 | — | 0.97 | 1.68 |
| `pythia-410m` | 87000 | `post_transient_narrow_D` | `primary` | 1.96 | 8 (7) | 0.536 | 0.34 / 0.00 | 0.44 / 0.00 | 0.71 / 0.00 | 0.65 / 0.00 | — | 1.10 | 1.69 |
| `pythia-70m` | 11000 | `kd_matched_tau1` | `primary` | 1.02 | 4 (4) | 0.993 | 0.04 / 0.72 | 0.06 / 0.14 | 0.02 / 0.99 | 0.03 / 0.50 | — | 0.57 | 0.60 |
| `pythia-70m` | 36000 | `primary_post_transient` | `primary` | 3.37 | 8 (8) | 0.927 | 0.05 / 0.50 | 0.07 / 0.00 | 0.07 / 0.00 | 0.10 / 0.00 | — | 0.58 | 0.60 |
| `pythia-70m` | 72000 | `primary_post_transient` | `primary` | 5.88 | 8 (7) | 0.656 | 0.09 / 0.05 | 0.12 / 0.06 | 0.12 / 0.00 | 0.15 / 0.00 | — | 0.67 | 0.83 |

## 5. K-d: Singh et al. (2024) Bridge on Pythia — Matched `D` Reverses the Trend, Confounded by `10.7×` More Steps

**Important confound correction (per review `4b6d788`)**: Although matching `D` eliminates and reverses Singh et al.'s upward trend across Pythia scale (satisfying the pre-registered K-d prediction), **the matched-`D` reversal cannot be attributed to model width**. Because Pythia's learning rate shrinks `5×` from `70M` to `1.4B` (`lr₀` at `36k`: `8.6e-4 → 1.7e-4`), reaching `D ≈ 0.45` requires **`10.7×` more optimizer steps** on `1.4B` (`107,000` steps) than on `70M` (`10,000` steps). Since Pythia is still in an active constant-rate drift regime (§3), drift accumulates with step count and fully accounts for the lower `R` on larger models. What K-d validly establishes is that on public Pythia checkpoints, Singh et al.'s 'larger models have higher cosine similarity' trend is inseparably confounded with Pythia's LR-vs-scale schedule (and Singh et al. never ran a fixed-width LR sweep on Pythia/Transformers; §7.4).

### 5a. Raw step pair `36k → 143k` (unmatched `D` — replicates Singh et al.'s upward trend)
| Model | `D` (v1.0) | `all cos` | `linear cos` | `linear R` | `embed cos` | `embed R` | `embed ‖W‖² share` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 0.0177 | 0.7655 | 0.4491 | 0.5614 | 0.2919 | 0.4048 | 0.311 |
| `pythia-160m` | 0.0889 | 0.8001 | 0.6245 | 0.5936 | 0.3252 | 0.5722 | 0.201 |
| `pythia-410m` | 0.2981 | 0.7262 | 0.7120 | 0.6808 | 0.7789 | 0.5608 | 0.216 |
| `pythia-1.4b` | 0.4463 | 0.8200 | 0.8299 | 0.7406 | 0.8321 | 0.6754 | 0.120 |
| `pythia-1b` | 0.3648 | 0.8438 | 0.8387 | 0.6835 | 0.8054 | 0.6174 | 0.212 |
| `pythia-1b-deduped` | 0.3648 | 0.7700 | 0.8228 | 0.6875 | 0.8008 | 0.6135 | 0.194 |

### 5b. Matched `D ≈ 0.75` from `t₀=36k`
| Model | `t₁` | `Δsteps` | `lr₀` | `D` (v1.0) | `all cos` | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 39000 | 3,000 | `8.63e-04` | 0.7747 | 0.9858 | 1.0011 | 0.9889 | 1.0048 | 0.9478 | 0.9590 |
| `pythia-160m` | 42000 | 6,000 | `5.18e-04` | 0.7393 | 0.9830 | 0.9851 | 0.9709 | 0.9427 | 0.9318 | 0.9495 |
| `pythia-410m` | 48000 | 12,000 | `2.59e-04` | 0.7462 | 0.9581 | 0.9683 | 0.9569 | 0.8751 | 0.9200 | 0.9457 |
| `pythia-1.4b` | 54000 | 18,000 | `1.73e-04` | 0.7535 | 0.9460 | 0.9647 | 0.9333 | 0.8566 | 0.9261 | 0.9345 |
| `pythia-1b` | 50000 | 14,000 | `2.16e-04` | 0.7546 | 0.9486 | 0.9643 | 0.9467 | 0.8547 | 0.9272 | 0.9370 |
| `pythia-1b-deduped` | 50000 | 14,000 | `2.16e-04` | 0.7546 | 0.9469 | 0.9656 | 0.9457 | 0.8600 | 0.9258 | 0.9351 |

### 5b. Matched `D ≈ 0.55` from `t₀=36k`
| Model | `t₁` | `Δsteps` | `lr₀` | `D` (v1.0) | `all cos` | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 43000 | 7,000 | `8.63e-04` | 0.5575 | 0.9738 | 0.9891 | 0.9723 | 0.9753 | 0.9086 | 0.9347 |
| `pythia-160m` | 48000 | 12,000 | `5.18e-04` | 0.5568 | 0.9673 | 0.9630 | 0.9394 | 0.9165 | 0.8827 | 0.9203 |
| `pythia-410m` | 62000 | 26,000 | `2.59e-04` | 0.5582 | 0.9009 | 0.9086 | 0.9096 | 0.7932 | 0.8347 | 0.9010 |
| `pythia-1.4b` | 80000 | 44,000 | `1.73e-04` | 0.5620 | 0.8857 | 0.8736 | 0.8772 | 0.7115 | 0.8160 | 0.8825 |
| `pythia-1b` | 68000 | 32,000 | `2.16e-04` | 0.5633 | 0.9079 | 0.8931 | 0.9036 | 0.7551 | 0.8378 | 0.8899 |
| `pythia-1b-deduped` | 68000 | 32,000 | `2.16e-04` | 0.5633 | 0.8908 | 0.8952 | 0.8988 | 0.7600 | 0.8356 | 0.8872 |

### 5b. Matched `D ≈ 0.45` from `t₀=36k` (note `10.7×` step-count & `5×` LR confound)
| Model | `t₁` | `Δsteps` | `lr₀` | `D` (v1.0) | `all cos` | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 46000 | 10,000 | `8.63e-04` | 0.4395 | 0.9634 | 0.9723 | 0.9547 | 0.9505 | 0.8788 | 0.9166 |
| `pythia-160m` | 52000 | 16,000 | `5.18e-04` | 0.4660 | 0.9567 | 0.9444 | 0.9187 | 0.8959 | 0.8502 | 0.9021 |
| `pythia-410m` | 73000 | 37,000 | `2.59e-04` | 0.4641 | 0.8568 | 0.8576 | 0.8737 | 0.7343 | 0.7712 | 0.8716 |
| `pythia-1.4b` | 143000 | 107,000 | `1.73e-04` | 0.4463 | 0.8200 | 0.7406 | 0.8299 | 0.5316 | 0.6754 | 0.8321 |
| `pythia-1b` | 84000 | 48,000 | `2.16e-04` | 0.4674 | 0.8823 | 0.8235 | 0.8765 | 0.6685 | 0.7619 | 0.8591 |
| `pythia-1b-deduped` | 84000 | 48,000 | `2.16e-04` | 0.4674 | 0.8476 | 0.8264 | 0.8688 | 0.6740 | 0.7590 | 0.8557 |

### 5c. Matched `τ₀ ≈ 1.0`, `D ≈ 0.70`
| Model | `t₀` | `τ₀` | `t₁` | `Δsteps` | `D` (v1.0) | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 11000 | 1.02 | 15000 | 4,000 | 0.6747 | 1.0066 | 0.9596 | 1.0203 | 0.9294 | 0.9191 |
| `pythia-160m` | 18000 | 1.03 | 24000 | 6,000 | 0.7093 | 1.0020 | 0.9518 | 1.0067 | 0.9349 | 0.9272 |
| `pythia-410m` | 36000 | 1.01 | 54000 | 18,000 | 0.6541 | 0.9451 | 0.9371 | 0.8414 | 0.8834 | 0.9257 |
| `pythia-1.4b` | 57000 | 1.00 | 90000 | 33,000 | 0.7218 | 0.8924 | 0.9481 | 0.6132 | 0.8572 | 0.9428 |

### 5d. Fitted linear-layer `a` median at `t₀=36k`
- `pythia-70m` (`τ₀=3.37`): `a_pow` = 0.000 [0.000, 0.000] (n=36), `a_lin` = 0.895 [0.882, 0.921] (n=36)
- `pythia-160m` (`τ₀=2.02`): `a_pow` = 0.000 [0.000, 0.000] (n=72), `a_lin` = 0.826 [0.789, 0.854] (n=72)
- `pythia-410m` (`τ₀=1.01`): `a_pow` = 0.000 [0.000, 0.000] (n=144), `a_lin` = 0.677 [0.646, 0.709] (n=144)
- `pythia-1.4b` (`τ₀=0.67`): `a_pow` = 0.000 [0.000, 0.000] (n=144), `a_lin` = 0.629 [0.588, 0.667] (n=144)
- `pythia-1b` (`τ₀=0.84`): `a_pow` = 0.000 [0.000, 0.000] (n=96), `a_lin` = 0.625 [0.600, 0.674] (n=96)
- `pythia-1b-deduped` (`τ₀=0.84`): `a_pow` = 0.000 [0.000, 0.000] (n=96), `a_lin` = 0.620 [0.598, 0.667] (n=96)

## 6. Sealed Prediction Scorecard (All Three Parties — Scored by Pre-Registered Rule; Parentheses Note §1–§5 Qualifications)

| Check | Observed | Researcher (`f049fc2`) | Claude (`0abd4a8`) | Antigravity (`31100e1`) |
|---|---|---|---|---|
| **K-a `κ`** | **FAIL HIGH: `1.963 [1.667, 2.508]`** (anchored artifact of `~2%` fast drop; line `κ=1` `R²=0.9967`) | No bet | PASS `[0.8, 1.25]` (**MISS**) | FAIL HIGH `[1.15, 1.90]` + `κ_drop1` drops (**HIT**, mechanism also right) |
| **K-a `R²`** | **PASS: `0.9588`** (line `R²=0.9967`) | — | PASS `≥ 0.95` (**HIT**) | PASS `[0.980, 0.999]` (verdict **HIT**, range slightly high) |
| **OLMo-2 `a`** | `0.895 [0.885, 0.903]` (line `c=0.869`); `W_Q/K` (`0.88`) `≈` `W_up/down` (`0.90`) | — | `0.3–0.8`, `Q/K > up/down` (**MISS**) | `0.40–0.75`, `Q/K > up/down` (**MISS** — all 3 missed `a ≈ 0.9`) |
| **K-b `W_gate`** | **PASS (`Δκ = +0.287`)** — nearly indistinguishable from 6-SI in 3-part fit | Similar (`|Δκ| < 0.2`) (**MISS** by rule; close in 3-part) | `< κ_6` (`Δκ ≤ −0.2`) (**MISS**) | Similar (`|Δκ| < 0.2`) (**MISS** by rule; close in 3-part) |
| **K-b `lm_head` & `γ`** | `lm_head` `κ=0.30` (`n=2`, descriptive); `γ` **degenerate fit** (`κ=0.02, R²<0, R≥1.0`) | — | `γ` follows clock (**MISS**) | `lm_head < κ_6`, `γ` locked `a ≥ 0.85` (verdict **HIT**, `γ` fit uninformative) |
| **K-c `OLMo-1B-0724`** | **Anchored `κ = 3.08` (`O/down`), `1.90` (`Q/K`)** (free `κ = 1.26–1.44`; `‖W‖/eq=0.29–0.34`) | `κ < 1` (**MISS**) | `κ < 1` (**MISS**) | `κ < 1` (`0.80–0.85`) (**MISS**) |
| **K-c `Pythia`** | **`κ = 0.05–0.71` (`≪ 1`)** (active constant-rate drift, not stationary forgetting) | `κ < 1` (**HIT**, drift) | `κ < 1` (**HIT**, drift); `Q/K` closer to 1 (**MISS**) | `κ < 1` (`0.35–0.85`, **HIT**, drift); `κ_cos > κ_R` (**HIT** on 410M–1.4B) |
| **K-d Singh bridge** | Raw `+0.38`; matched `D` reverses (`−0.04` to `−0.23` in `R`), **confounded by `10.7×` steps** | Mostly gone (`> 50%` cut) (**HIT**) | Cut `> 50%` (**HIT**) | `≥ 60%` gone, residual `[−0.02, +0.15]` (**HIT**) |
| **OLMo-2 norm/eq** | `W_V/O/up/down` `0.94–1.01`, `+2–5%` lag `500k→1.53M` | — | — | `0.85–1.05` → `1.05–1.25` (**PARTIAL HIT** — holds tighter) |

## 7. Provenance & Follow-Up Fact Checks (Requested in Review `4b6d788`)

### 7.1 `OLMo-2-0425-1B` Norm `γ` Weight Decay
- **Confirmed `decay_norm_and_bias: true` (`wd = 0.1`)**:
  - `allenai/OLMo` `configs/official-0425/OLMo2-1B-stage1.yaml` **L52–55**: `weight_decay: 0.1`, `eps: 1e-8`, `decay_norm_and_bias: true`, `decay_embeddings: false` (same in `OLMo2-1B-stage2-seed42.yaml` **L52–55**).
  - `allenai/OLMo` `olmo/optim.py` `get_param_groups` **L862–866**: routes `LayerNormBase` and `nn.LayerNorm` `.weight` parameters into the `decay` group when `cfg.optimizer.decay_norm_and_bias` is true.
  - `allenai/OLMo` `olmo/model.py` **L228**: `class RMSLayerNorm(LayerNormBase)` inherits from `LayerNormBase`.

### 7.2 `OLMo-1B-0724` vs. `OLMo-2-0425-1B` Adam `eps`
- **`OLMo-1B-0724-hf` (`eps = 1e-5`)**: `allenai/OLMo-1B-0724-954000steps-unsharded` `config.yaml` (`run_name: mitchish1`) **L43–53** omits `eps`, so it inherits `OptimizerConfig.eps: float = 1e-5` from `allenai/OLMo` `olmo/config.py` **L510** (passed to `AdamW` in `olmo/optim.py` **L962**). Matches `allenai/OLMo-1B-0724-hf/README.md` **L192** (`1.0E-5`).
- **`OLMo-2-0425-1B` (`eps = 1e-8`)**: `allenai/OLMo` `configs/official-0425/OLMo2-1B-stage1.yaml` **L53** sets `eps: 1e-8` (same in `OLMo2-1B-stage2-seed42.yaml` **L53**), passed via `olmo/optim.py` **L962**.

### 7.3 HuggingFace Dense Checkpoint Availability (for Potential Zero-Training Follow-Up)
- **`allenai/OLMo-1B-0724-hf`**: **YES — 1,446 step branches** (`step0-tokens0B` through `step1454000-tokens3048B`), with **1,434 consecutive `1,000`-step gaps** (every `1,000` steps around both `364k` and `727k`), plus sub-1k restart gaps at `4000→4500→5000` (`500`), `222000→222100→223000→223550→224000` (`100/900/550/450`), and `817000→817847→818000` (`847/153`). Only three multi-1k gaps exist (`91k→94k`, `918k→922k`, `924k→933k`).
- **`allenai/OLMo-2-0425-1B` Stage-2 annealing**: **YES — 3 ingredients (`stage2-ingredient1`, `stage2-ingredient2`, `stage2-ingredient3`)**, each with **24 intermediate checkpoints** every **`1,000` steps** (`step1000-tokens3B` .. `step23000-tokens49B`, plus final `step23852-tokens51B`). Config `OLMo2-1B-stage2-seed42.yaml` (L49–64, L81–88): loads `step1907359`, `linear_with_warmup` (`t_warmup: 0`, `alpha_f: 0`), `lr: 7.4487e-5 → 0` over `50B` tokens (`23,852` steps, `batch=512`, `seq=4096`), `wd=0.1`, `eps=1e-8`, `decay_norm_and_bias: true`, `decay_embeddings: false`.

### 7.4 `Singh et al. (2024, arXiv:2403.07379)` Fixed-Width LR Ablation Check
- **VGG16 / CIFAR-10 (SGD) ONLY**: Appendix `E` intro (p. 24) and `E.5–E.8` (pp. 36–47) compare `LR = 0.1` vs `LR = 0.01` across `WD ∈ {0, 1e-4}` and momentums, noting higher LR increases directional exploration (lowers MDS). Appendix `E.9` (p. 48) co-varies batch size and LR.
- **ViT / ImageNet (AdamW)**: Appendix `E.1` (pp. 24–26) varies `WD` only — no LR or width sweep.
- **Pythia / GPT-NeoX (AdamW, Pile)**: Section 5 (p. 8) and Appendices `B, F, G` (pp. 15, 51–55) analyze **only** the public `14M–12B` checkpoints (where peak LR shrinks `8.3×` with scale), run **zero** fixed-width LR sweeps or fixed-LR width sweeps, and attribute the rising cosine similarity with scale to an infinite-width norm-ratio argument (Appendix `B`, p. 15) that ignores weight decay. **No `width × LR` factorial exists anywhere in the paper.**
