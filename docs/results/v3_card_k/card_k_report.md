# Card K Results Report (v3, All 8 Models / 22 Run Files)

- Generated (UTC): `2026-12-21T07:16:50Z` | Git: `f481102`
- Spec: `notes/v3_card_k_spec_2026-12-18.md` (`0abd4a8`) | Sealed Predictions: Claude `0abd4a8`, Antigravity `31100e1`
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

## 1. K-a: OLMo-2-0425-1B (6 Scale-Invariant Matrices)

- **Primary verdict (`t₀ ∈ {1.34M, 1.53M}`, `n=192`): `FAIL` (fails HIGH: `κ = 1.963 > 1.25`)**
  - `κ` = 1.963 [1.667, 2.508] (n=192) (pass `[0.8, 1.25]`)
  - `R²` = 0.9588 [0.9501, 0.9687] (n=192) (pass `≥ 0.95` — **PASS**)
  - `a` = 0.895 [0.885, 0.903] (n=192) (`~90%` locked!)
  - 1-param linear (`κ=1`) `R²_lin` = 0.8896 [0.7763, 0.9310] (n=192) (clearly worse than `κ ≈ 2`)
  - Pure angle (`cos`): `κ_cos` = 5.000 [4.439, 5.563] (n=192), `a_cos` = 0.952 [0.936, 0.961] (n=192) (**~95% directionally locked; the ~5% noisy fraction relaxes 5× faster than `λ`!**)
  - Drop-first-point (`Δ ≥ 20k`): `κ_drop1` = 1.694 [1.410, 2.118] (n=192) (drops toward `1.0` as predicted); OLS `drop_at_1` = 0.018 [0.012, 0.030] (n=192)
  - All 4 starts pooled (`500k, 950k, 1.34M, 1.53M`): `κ` = 2.117 [1.860, 2.519] (n=384), `R²` = 0.9406 [0.9245, 0.9589] (n=384)
- **Crucial companion observation (Kosson equilibrium norm)**: Across 2.2T tokens (`500k → 1.53M`, as `η` falls `2.6×`), `‖W‖_F / √(ηC/2λ)` holds to **1–6%** on `W_V` (`0.95→1.00`), `W_up` (`0.97→1.01`), `W_O` (`0.94→0.97`), `W_down` (`0.94→0.98`) and **14–21%** on `W_Q` (`0.84→0.86`), `W_K` (`0.79→0.81`). So **Kosson's equilibrium norm law holds accurately on OLMo-2-1B even while the `κ = 1` random-walk forgetting clock fails by 2× (and 5× in angle)!**

## 2. K-b: OLMo-2-0425-1B Internal Controls (Primary Starts Pooled)

| Role | `κ` median [IQR] | `Δκ` vs 6-SI | `|Δκ| ≥ 0.2` | `a` median [IQR] | `R²` median [IQR] | `R_end` med | `cos_end` med | `nr_end` med |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| `w_gate` | 2.250 [2.082, 2.329] (n=32) | `+0.287` | **PASS** | 0.905 [0.902, 0.911] (n=32) | 0.9555 [0.9465, 0.9629] (n=32) | 0.9074 | 0.9485 | 0.9596 |
| `lm_head` | 0.301 [0.227, 0.375] (n=2) | `-1.661` | **PASS** | 0.305 [0.153, 0.458] (n=2) | 0.9907 [0.9884, 0.9931] (n=2) | 0.8371 | 0.8575 | 0.9762 |
| `norm_gamma` | 0.020 [0.020, 0.020] (n=130) | `-1.943` | **PASS** | 1.000 [0.989, 1.000] (n=130) | -3.5187 [-3.8604, 0.7955] (n=130) | 1.0011 | 0.9998 | 1.0017 |

Norm `γ` subroles (primary starts — note `attn_norm`, `mlp_norm`, `final_norm` have `R > 1.0`, i.e., **growing outward** with `cos = 0.9999`, causing bounded `a → 1.0, κ → 0.02, R² < 0`):
- `attn_norm`: `κ` = 0.020 [0.020, 0.020] (n=32), `a` = 1.000 [1.000, 1.000] (n=32), `R_end` = `1.0208`, `cos_end` = `0.9999`, `nr_end` = `1.0209`
- `mlp_norm`: `κ` = 0.020 [0.020, 0.020] (n=32), `a` = 1.000 [1.000, 1.000] (n=32), `R_end` = `1.0222`, `cos_end` = `0.9999`, `nr_end` = `1.0223`
- `q_norm`: `κ` = 0.020 [0.020, 0.097] (n=32), `a` = 0.986 [0.931, 0.999] (n=32), `R_end` = `0.9986`, `cos_end` = `0.9995`, `nr_end` = `0.9990`
- `k_norm`: `κ` = 0.020 [0.020, 0.271] (n=32), `a` = 0.989 [0.947, 0.999] (n=32), `R_end` = `0.9986`, `cos_end` = `0.9996`, `nr_end` = `0.9993`
- `final_norm`: `κ` = 0.020 [0.020, 0.020] (n=2), `a` = 1.000 [1.000, 1.000] (n=2), `R_end` = `1.0464`, `cos_end` = `0.9994`, `nr_end` = `1.0470`

## 3. K-c: Cross-Family `κ` Summary (Three-Way Split!)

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

Key K-c surprise: **Pre-LN vs. Post-LN does NOT determine the sign of `κ − 1`!**
- **`OLMo-1B-0724` (Pre-LN, `eps=1e-5`, `clip_qkv=8.0`, 0.76T–1.52T tok)** has **`κ = 3.08` (`O/down`) and `1.90` (`Q/K`)** — HIGHER than OLMo-2 (`1.96`), **falsifying** both parties' `κ < 1` prediction on OLMo-1B — while its norms sit at **`0.29–0.34 × ‖W‖_eq`** (3× below Kosson's prediction, consistent with `eps=1e-5` damping `g/(√v+eps)`!).
- **`Pythia` (Pre-LN, `eps=1e-8`, 40B–150B tok)** has **`κ = 0.05–0.71` (`≪ 1`)** and `a = 0.00` (concave-down across *median* layers, not just aggregates!). On `410M/1B/1.4B` this is driven primarily by non-stationary norm growth/arching (`nr` arches `1.00→1.03→0.89`, climbing `‖W‖/‖W‖_eq` up to `2.07`, while `1.4B` pure-angle `κ_cos` sits near `1.0`: `0.831 [0.518, 1.053]`); on `70M/160M`, median `w_o/w_down` norms already shrink slightly (`nr_end ≈ 0.88–0.92` at `72k`, while `L3–L5 w_q` blows up `nr = 1.15–1.58`), yet pure-angle drift itself is concave-down (`κ_cos = 0.101`, accelerating coherent drift).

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

## 5. K-d: Singh et al. (2024) Bridge on Pythia — Sign Flips Completely at Matched `D`!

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
| Model | `t₁` | `D` (v1.0) | `all cos` | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` | `embed cos−R` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 39000 | 0.7747 | 0.9858 | 1.0011 | 0.9889 | 1.0048 | 0.9478 | 0.9590 | +0.0112 |
| `pythia-160m` | 42000 | 0.7393 | 0.9830 | 0.9851 | 0.9709 | 0.9427 | 0.9318 | 0.9495 | +0.0177 |
| `pythia-410m` | 48000 | 0.7462 | 0.9581 | 0.9683 | 0.9569 | 0.8751 | 0.9200 | 0.9457 | +0.0258 |
| `pythia-1.4b` | 54000 | 0.7535 | 0.9460 | 0.9647 | 0.9333 | 0.8566 | 0.9261 | 0.9345 | +0.0084 |
| `pythia-1b` | 50000 | 0.7546 | 0.9486 | 0.9643 | 0.9467 | 0.8547 | 0.9272 | 0.9370 | +0.0098 |
| `pythia-1b-deduped` | 50000 | 0.7546 | 0.9469 | 0.9656 | 0.9457 | 0.8600 | 0.9258 | 0.9351 | +0.0093 |

### 5b. Matched `D ≈ 0.55` from `t₀=36k`
| Model | `t₁` | `D` (v1.0) | `all cos` | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` | `embed cos−R` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 43000 | 0.5575 | 0.9738 | 0.9891 | 0.9723 | 0.9753 | 0.9086 | 0.9347 | +0.0261 |
| `pythia-160m` | 48000 | 0.5568 | 0.9673 | 0.9630 | 0.9394 | 0.9165 | 0.8827 | 0.9203 | +0.0376 |
| `pythia-410m` | 62000 | 0.5582 | 0.9009 | 0.9086 | 0.9096 | 0.7932 | 0.8347 | 0.9010 | +0.0663 |
| `pythia-1.4b` | 80000 | 0.5620 | 0.8857 | 0.8736 | 0.8772 | 0.7115 | 0.8160 | 0.8825 | +0.0665 |
| `pythia-1b` | 68000 | 0.5633 | 0.9079 | 0.8931 | 0.9036 | 0.7551 | 0.8378 | 0.8899 | +0.0521 |
| `pythia-1b-deduped` | 68000 | 0.5633 | 0.8908 | 0.8952 | 0.8988 | 0.7600 | 0.8356 | 0.8872 | +0.0516 |

### 5b. Matched `D ≈ 0.45` from `t₀=36k`
| Model | `t₁` | `D` (v1.0) | `all cos` | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` | `embed cos−R` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 46000 | 0.4395 | 0.9634 | 0.9723 | 0.9547 | 0.9505 | 0.8788 | 0.9166 | +0.0377 |
| `pythia-160m` | 52000 | 0.4660 | 0.9567 | 0.9444 | 0.9187 | 0.8959 | 0.8502 | 0.9021 | +0.0519 |
| `pythia-410m` | 73000 | 0.4641 | 0.8568 | 0.8576 | 0.8737 | 0.7343 | 0.7712 | 0.8716 | +0.1004 |
| `pythia-1.4b` | 143000 | 0.4463 | 0.8200 | 0.7406 | 0.8299 | 0.5316 | 0.6754 | 0.8321 | +0.1567 |
| `pythia-1b` | 84000 | 0.4674 | 0.8823 | 0.8235 | 0.8765 | 0.6685 | 0.7619 | 0.8591 | +0.0972 |
| `pythia-1b-deduped` | 84000 | 0.4674 | 0.8476 | 0.8264 | 0.8688 | 0.6740 | 0.7590 | 0.8557 | +0.0967 |

### 5c. Matched `τ₀ ≈ 1.0`, `D ≈ 0.70`
| Model | `t₀` | `τ₀` | `t₁` | `D` (v1.0) | `linear R` | `linear cos` | `linear a (κ=1)` | `embed R` | `embed cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pythia-70m` | 11000 | 1.02 | 15000 | 0.6747 | 1.0066 | 0.9596 | 1.0203 | 0.9294 | 0.9191 |
| `pythia-160m` | 18000 | 1.03 | 24000 | 0.7093 | 1.0020 | 0.9518 | 1.0067 | 0.9349 | 0.9272 |
| `pythia-410m` | 36000 | 1.01 | 54000 | 0.6541 | 0.9451 | 0.9371 | 0.8414 | 0.8834 | 0.9257 |
| `pythia-1.4b` | 57000 | 1.00 | 90000 | 0.7218 | 0.8924 | 0.9481 | 0.6132 | 0.8572 | 0.9428 |

### 5d. Fitted linear-layer `a` median at `t₀=36k`
- `pythia-70m` (`τ₀=3.37`): `a_pow` = 0.000 [0.000, 0.000] (n=36), `a_lin` = 0.895 [0.882, 0.921] (n=36)
- `pythia-160m` (`τ₀=2.02`): `a_pow` = 0.000 [0.000, 0.000] (n=72), `a_lin` = 0.826 [0.789, 0.854] (n=72)
- `pythia-410m` (`τ₀=1.01`): `a_pow` = 0.000 [0.000, 0.000] (n=144), `a_lin` = 0.677 [0.646, 0.709] (n=144)
- `pythia-1.4b` (`τ₀=0.67`): `a_pow` = 0.000 [0.000, 0.000] (n=144), `a_lin` = 0.629 [0.588, 0.667] (n=144)
- `pythia-1b` (`τ₀=0.84`): `a_pow` = 0.000 [0.000, 0.000] (n=96), `a_lin` = 0.625 [0.600, 0.674] (n=96)
- `pythia-1b-deduped` (`τ₀=0.84`): `a_pow` = 0.000 [0.000, 0.000] (n=96), `a_lin` = 0.620 [0.598, 0.667] (n=96)

## 6. Sealed Prediction Scorecard (Claude `0abd4a8` vs. Antigravity `31100e1`)

| Check | Observed | Claude (`0abd4a8`) | Antigravity (`31100e1`) |
|---|---|---|---|
| **K-a `κ`** | **FAIL HIGH: `1.963 [1.667, 2.508]`** (`κ_cos=5.00`, `κ_drop1=1.69`) | PASS `[0.8, 1.25]` (**MISS**) | FAIL HIGH `[1.15, 1.90]` + `κ_drop1` drops (**HIT**) |
| **K-a `R²`** | **PASS: `0.9588`** | PASS `≥ 0.95` (**HIT**) | PASS `[0.980, 0.999]` (verdict **HIT**, range slightly high) |
| **OLMo-2 `a`** | `0.895 [0.885, 0.903]`; `W_Q/K` (`0.88`) `<` `W_up/down` (`0.90`) | `0.3–0.8`, `Q/K > up/down` (**MISS**) | `0.40–0.75`, `Q/K > up/down` (**MISS** — way more locked!) |
| **K-b `W_gate`** | **PASS (`Δκ = +0.287`, `κ=2.25 > κ_6`)** | `< κ_6` (`Δκ ≤ −0.2`) (**MISS sign**) | `|Δκ| < 0.2`, slightly `< κ_6` (**MISS**) |
| **K-b `lm_head` & `γ`** | **PASS**: `lm_head` `κ=0.30` (`Δ=−1.66`); `γ` `a=1.00, R≥1.0` | `γ` follows decay clock (**MISS**) | `lm_head < κ_6` (`0.6–1.1`), `γ` locked `a ≥ 0.85` (**HIT**) |
| **K-c `OLMo-1B-0724`** | **`κ = 3.08` (`O/down`), `1.90` (`Q/K`)** (HIGH, `‖W‖/eq=0.29–0.34`) | `κ < 1` (**MISS**) | `κ < 1` (`0.80–0.85`) (**MISS**) |
| **K-c `Pythia`** | **`κ = 0.05–0.71` (`≪ 1`)**; `1.4B` `κ_cos = 0.83` | `κ < 1` (**HIT**), `Q/K` closer to 1 (**MISS** on 70M–160M, mixed) | `κ < 1` (`0.35–0.85`), `κ_cos > κ_R` (**HIT** on 410M–1.4B!) |
| **K-d Singh bridge** | **SIGN FLIPS**: raw `+0.38`, matched `D` **falls** (`−0.04` to `−0.23` in `R`, `−0.06` to `−0.12` in `cos`) | Rise cut by `> 50%` (**HIT** — cut `> 100%`!) | `≥ 60%` gone, residual `Δ ∈ [−0.02, +0.15]` (**HIT** — actually goes negative!) |
| **OLMo-2 norm/eq** | `W_V/O/up/down` `0.94–1.01`, monotonic `+2–5%` lag `500k→1.53M` | — | `0.85–1.05` early → `1.05–1.25` late (**PARTIAL HIT** — holds even tighter!) |
