# Card L Results Report: Direct Measurement of the Fast Weight Component (v3)

- Generated (UTC): `2026-12-21T11:38:21Z` | Git: `3909719`
- Spec: `notes/v3_card_l_spec_2026-12-21.md` (`e953006`)
- Sealed Pre-Run Predictions: Claude `e953006` (`2026-12-21T07:50Z`), Antigravity `d927e47` (`2026-12-21T08:43:28Z`), Researcher: not predicted
- Earliest Card L download/scan `started_utc`: **`2026-12-21T08:49:01Z`** (strictly after both prediction commits)
- Integrity checks: **ALL PASS** — `IC-K1` max err `2.22e-16`; OLMo-1 padding-row `D` check across all 6 starts (`67` pairs) max `|R−D|` = **`1.62e-04`** (`≤ 1e-3`); OLMo-2 Stage-2 padding-row `|R−1|` = **`0.00e+00`** (`decay_embeddings=false`).

## 0. Prerequisites (Spec §5): Stage-2 Schedule Provenance & Continuity Check

1. **Stage-2 LR schedule source (verified directly from runtime config of `ingredient3`)**:
   - Runtime config: `https://olmo-checkpoints.org/ai2-llm/peteish1/stage2/olmo2-1b-0425_stage2_ingredient3/step1000-unsharded/config.yaml` (`run_name: peteish1-augusta-anneal-20250319_191614`, `seed: 42`).
   - Optimizer (L49–60): `adamw`, `learning_rate: 7.4487e-5`, `weight_decay: 0.1`, `betas: [0.9, 0.95]`, `eps: 1e-8`, `decay_norm_and_bias: true`, `decay_embeddings: false`.
   - Scheduler (L61–66, L1232–1279): `linear_with_warmup`, `t_warmup: 0`, `alpha_f: 0.0`, `max_duration: 50e9T` (`max_steps = 23,842`), `stop_at: 23,852` (identical to `allenai/OLMo` `configs/official-0425/OLMo2-1B-stage2-seed{42,42069,666}.yaml`).
   - Load path (L1225): `gs://ai2-llm/checkpoints/OLMo-small/peteish1/step1907359`.
   - Note on `t₀ = 21,000`: `stage2-ingredient3` terminates at `step23852-tokens51B` (no `step24000`), so `t₀ = 21k` evaluates `[22k, 23k, 23852]`; both `Δ = 1k` and `Δ = 2k` used in L-b exist identically.
2. **Stage-1 → Stage-2 continuity check (`stage1-step1907359-tokens4001B` → `stage2-ingredient3-step1000-tokens3B`)**: **PASS**
   - `all_params`: `R = 0.99971`, `cos = 0.99973`
   - `all_linear_blocks`: `R = 0.99391`, `cos = 0.99505`
   - Unused vocab padding rows (`[-20:]`): `R = 1.000000`, `abs_diff = 0.00e+00`

## 1. Pre-Registered Verdict Summary (Spec §4) & Core Takeaway

| Test | Pre-Registered Pass Line (Spec §4) | Observed | Verdict |
|---|---|---|---|
| **L-a1** (`f̂` vs `η`, 5 OLMo-1 starts) | ≥ 5/7 roles: `ρ ≥ 0.9` AND `p ∈ [0.5, 1.5]` | `0/7` pass (`f̂(250k) < 0` on 5/7 roles!) | **`FAIL`** |
| **L-a2** (timescale `E(1k)/f̂`, `E(5k)/f̂`) | `≥ 0.8` single mode; `< 0.6` & `E(5k)/f̂ < 0.9` continuum | `E(1k)/f̂` = `0.478`, `E(5k)/f̂` = `0.994` (`n=467` pos-`f̂`) | **`intermediate_neither`** |
| **L-a3** (100-step lag at `222k`) | Descriptive (`E(100)/f̂`) | Spec `f̂ < 0` on 7/7 medians (`94/112` neg); raw `1−R(100)/(1−R(1k)) = 0.162`; post-hoc `E_τ(100)/f_τ = 0.060` | Descriptive (spec `f̂` degenerate) |
| **L-a4** (slow-tail `κ`, `Δ ≥ 10k`, 3 starts) | Pooled median `κ ∈ [0.8, 1.25]` | `κ` = 0.233 [0.081, 0.441] (n=336) (`250k: 0.048`, `500k: 0.318`, `750k: 0.482`) | **`FAIL_LOW`** |
| **L-b** (OLMo-2 Stage-2 `ing3`, `E(1k)` vs start) | ≥ 5/6 SI roles: `Spearman ρ ≤ −0.8` | `6/6` pass (`ρ = −1.000` on all 6; raw `b=0`: `6/6`) | **`PASS`** |
| **L-b supplement** (`E(2k) / E(1k) > 1.5`) | Flag if `E(2k) > 1.5 × E(1k)` | Median `E(2k)/E(1k)` = 1.850 [1.821, 1.872] (n=576) | **`FLAGGED (>1.5x)`** |

**Core scientific finding connecting all five results**:
1. **The slow tail (`Δ ≥ 10k`) on `OLMo-1B-0724` does NOT follow Kosson's exponential clock `c + b·D` (`κ = 1`) once `D` drops below ~`0.25`** (`L-a4` **FAIL LOW**: `κ = 0.233`, max across all `336` matrices is `0.968`, pure-angle `κ_cos = 0.423`). Instead, `R(Δ)` continues falling **linearly in `Δτ = −ln D`** (`R = c_τ − s_τ Δτ`, i.e., `κ → 0`), beating `R = c + b·D` on **`112/112`** matrices at `222k` and `250k` (`R² = 0.9989` vs `0.903–0.910`) and **`105/112`** at `500k` (`R² = 0.991` vs `0.969`).
2. **That `L-a4` slow-tail failure directly explains why pre-registered `L-a1` (`0/7`) and `L-a3` broke down**: forcing a straight line in `D` down to `D(80k) = 0.05` tilts the line too steep, pushing `c + b > 1` so `f̂ = 1 − c − b < 0` at `222k` and `250k`. When measured without the broken `D`-linear tail (post-hoc: direct `1 − R(1k)`, direct `E(1k)`, `Δτ`-linear `f_τ`, or `f̂` on the 4 positive starts `500k–1.25M`), the fast drop **clearly increases with learning rate across all 7 roles** (`1 − R(1k)`: `7/7` with `ρ = 1.00`, `p ∈ [0.75, 1.28]`).
3. **The fast drop is NOT a single mode gone within `1,000` steps**: even on well-behaved starts (`500k..1.25M`), `E(1k)/f̂` falls monotonically from `0.606` to `0.345` (and under `Δτ`-tail normalization, `E_τ(100)/f_τ = 0.060`, `E_τ(1k)/f_τ = 0.22–0.36`, `E_τ(5k)/f_τ = 0.63–0.80`) — a **continuous spectrum of relaxation timescales** that slows in step units as `η` shrinks.
4. **In `OLMo-2` Stage-2 annealing (`L-b` PASS `6/6`, `E(2k)/E(1k) = 1.85×` FLAGGED)**, post-hoc splitting `1 − R(1k)` into angle vs. norm reveals a crisp law: **pure directional change `1 − cos(1k)` scales almost exactly as `η²`** (`p = 1.89–1.99`, dropping **`49×–60×`** as `η` drops `7.7×`!), while **norm shrinkage `1 − nr(1k)`** (`∝ η¹`) dominates `1 − R(1k)` late in annealing (75–93% of `1 − R` at `14k–21k`, explaining `E(2k)/E(1k) ≈ 1.85`). An unexpected **`10.5×` directional spike** also appears between Stage-2 steps `19,000` and `20,000` (`t₀=18k` `E(2k)/E(1k) = 3.38×`).

## 2. L-a1: Learning-Rate Dependence Across 5 OLMo-1B-0724 Starts (`250k → 1.25M`)

### 2a. Pre-Registered Metric (`f̂ = 1 − c − b` from `D`-Linear Fit on `Δ ∈ [10k, 80k]`) — **FAIL (`0/7`)**
| Role | `f̂(250k)` | `f̂(500k)` | `f̂(750k)` | `f̂(1.0M)` | `f̂(1.25M)` | `ρ(f̂, η)` | `p` | Pre-Reg Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `w_q` | -0.0052 | +0.0051 | +0.0037 | +0.0014 | +0.0005 | +0.000 | — | **FAIL** |
| `w_k` | -0.0087 | +0.0033 | +0.0026 | +0.0010 | +0.0004 | +0.000 | — | **FAIL** |
| `w_v` | -0.0033 | +0.0109 | +0.0109 | +0.0052 | +0.0038 | -0.100 | — | **FAIL** |
| `w_o` | +0.0008 | +0.0121 | +0.0104 | +0.0061 | +0.0044 | +0.000 | -0.305 | **FAIL** |
| `w_up` | -0.0080 | +0.0174 | +0.0158 | +0.0118 | +0.0073 | +0.000 | — | **FAIL** |
| `w_gate` | +0.0010 | +0.0215 | +0.0196 | +0.0129 | +0.0068 | +0.000 | -0.346 | **FAIL** |
| `w_down` | -0.0052 | +0.0178 | +0.0163 | +0.0112 | +0.0071 | +0.000 | — | **FAIL** |

### 2b. Post-Hoc Diagnostics (Removing the `250k` `D`-Linear Tail Breakdown)
| Role | 4-start `f̂` (`500k..1.25M`) `ρ` / `p` | 5-start `f_τ` (`τ`-linear) `ρ` / `p` | 5-start direct `E(1k)` `ρ` / `p` | 5-start raw `1−R(1k)` `ρ` / `p` |
|---|---|---|---|---|
| `w_q` | `+1.00` / `1.392` | `+1.00` / `1.411` | `+0.90` / `1.406` | `+1.00` / `1.274` |
| `w_k` | `+1.00` / `1.333` | `+1.00` / `1.433` | `+0.90` / `1.394` | `+1.00` / `1.284` |
| `w_v` | `+0.80` / `0.678` | `+0.90` / `0.770` | `+0.90` / `0.857` | `+1.00` / `0.766` |
| `w_o` | `+1.00` / `0.615` | `+1.00` / `0.724` | `+1.00` / `0.850` | `+1.00` / `0.749` |
| `w_up` | `+1.00` / `0.513` | `+1.00` / `0.788` | `+0.90` / `0.851` | `+1.00` / `0.864` |
| `w_gate` | `+1.00` / `0.690` | `+1.00` / `0.918` | `+1.00` / `0.998` | `+1.00` / `1.002` |
| `w_down` | `+1.00` / `0.556` | `+1.00` / `0.774` | `+0.90` / `0.878` | `+1.00` / `0.868` |

## 3. L-a2 & L-a3: Timescale (`E(Δ)/f̂`) and 100-Step Point (`t₀ = 222,000`)

### 3a. Per-Start Saturation & Slow-Tail Model Fit (`D`-Linear vs. Post-Hoc `τ`-Linear on `Δ ≥ 10k`)
| Start `t₀` | `lr₀` | `D(10k)..D(80k)` | Spec `E(1k)/f̂` (pos `n`) | Spec `E(5k)/f̂` | Tail `R²_D` vs `R²_τ` (`τ` wins) | Post-hoc `E_τ(1k)/f_τ` | Post-hoc `E_τ(5k)/f_τ` | Max pad `|R−D|` |
|---:|---:|---|---|---|---|---|---|---:|
| `222000` | `3.80e-04` | `0.685..0.051` | 3.359 [1.301, 5.764] (n=18) | 4.732 [1.956, 8.199] (n=18) | `0.9032` vs **`0.9989`** (`112/112`) | 0.358 [0.316, 0.407] (n=112) | 0.805 [0.753, 0.857] (n=112) | `1.62e-04` |
| `250000` | `3.74e-04` | `0.688..0.054` | 2.672 [1.304, 6.995] (n=30) | 4.108 [2.205, 11.253] (n=30) | `0.9105` vs **`0.9987`** (`112/112`) | 0.341 [0.297, 0.383] (n=112) | 0.797 [0.752, 0.843] (n=112) | `4.34e-05` |
| `500000` | `3.03e-04` | `0.740..0.099` | 0.606 [0.526, 0.754] (n=106) | 1.200 [1.078, 1.398] (n=106) | `0.9694` vs **`0.9912`** (`105/112`) | 0.302 [0.231, 0.325] (n=112) | 0.728 [0.638, 0.755] (n=112) | `1.10e-05` |
| `750000` | `2.07e-04` | `0.814..0.216` | 0.478 [0.413, 0.577] (n=111) | 0.982 [0.924, 1.119] (n=111) | `0.9900` vs **`0.9916`** (`57/112`) | 0.278 [0.206, 0.298] (n=112) | 0.680 [0.573, 0.721] (n=112) | `7.06e-06` |
| `1000000` | `1.15e-04` | `0.893..0.439` | 0.432 [0.365, 0.543] (n=108) | 0.958 [0.845, 1.090] (n=108) | `0.9972` vs **`0.9973`** (`56/112`) | 0.263 [0.212, 0.297] (n=112) | 0.688 [0.585, 0.722] (n=112) | `4.67e-05` |
| `1250000` | `5.41e-05` | `0.948..0.677` | 0.345 [0.280, 0.403] (n=112) | 0.805 [0.725, 0.864] (n=112) | `0.9998` vs **`0.9980`** (`5/112`) | 0.223 [0.199, 0.253] (n=112) | 0.625 [0.553, 0.647] (n=112) | `7.85e-05` |

### 3b. L-a3: 100-Step Point (`t₀ = 222,000`, `lr₀ = 3.80e-04`, `max_pad_diff = 1.62e-04`)
- Pre-registered `D`-linear `f̂` is non-positive on **94/112** matrices (all 7 role medians `< 0`), so `E(100)/f̂` is undefined/degenerate under the `D`-linear tail.
- Raw model-free ratio `(1 − R(100)) / (1 − R(1k))` = **0.162 [0.152, 0.176] (n=112)** (~16.2% of the 1k drop already occurs in 100 steps).
- Post-hoc `τ`-linear tail (`R² = 0.9989`, `112/112` win): pooled **`E_τ(100)/f_τ` = 0.060 [0.050, 0.076] (n=112)**, `E_τ(1k)/f_τ` = 0.358 [0.316, 0.407] (n=112), `E_τ(1550)/f_τ` = 0.461 [0.410, 0.518] (n=112), `E_τ(5k)/f_τ` = 0.805 [0.753, 0.857] (n=112).

| Role | Spec `f̂_D` (pos `n`) | `1−R(100)` | `1−R(1k)` | Post-hoc `f_τ` | `E_τ(100)/f_τ` | `E_τ(1k)/f_τ` | `E_τ(1550)/f_τ` | `E_τ(2k)/f_τ` | `E_τ(5k)/f_τ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w_q` | `-0.0080` (0/16) | 0.00091 | 0.00587 | 0.0171 | 0.051 | 0.295 | 0.394 | 0.456 | 0.748 |
| `w_k` | `-0.0115` (0/16) | 0.00081 | 0.00510 | 0.0142 | 0.052 | 0.296 | 0.393 | 0.454 | 0.750 |
| `w_v` | `-0.0067` (5/16) | 0.00205 | 0.01133 | 0.0252 | 0.072 | 0.376 | 0.474 | 0.539 | 0.801 |
| `w_o` | `-0.0015` (8/16) | 0.00234 | 0.01255 | 0.0266 | 0.083 | 0.421 | 0.532 | 0.600 | 0.853 |
| `w_up` | `-0.0122` (0/16) | 0.00246 | 0.01627 | 0.0424 | 0.053 | 0.338 | 0.442 | 0.510 | 0.782 |
| `w_gate` | `-0.0046` (2/16) | 0.00257 | 0.01770 | 0.0500 | 0.050 | 0.337 | 0.444 | 0.513 | 0.786 |
| `w_down` | `-0.0109` (3/16) | 0.00251 | 0.01645 | 0.0402 | 0.059 | 0.367 | 0.475 | 0.545 | 0.814 |

## 4. L-a4: Slow-Tail Exponent `κ` (`R = c + b·D^κ` on `Δ ≥ 10k`, Starts `250k, 500k, 750k`) — **FAIL LOW**

- Pooled 7-role (`n=336`): `κ` = **0.233 [0.081, 0.441] (n=336)** (max across all 336 matrices = `0.968`; pass `[0.8, 1.25]` → **`FAIL_LOW`**).
- Pure-angle sensitivity: `κ_cos` = 0.423 [0.156, 1.008] (n=336) (still `< 0.5`, proving the concave-down slow tail is NOT merely norm shrinkage).
- By start: `250k` = 0.048 [0.020, 0.111] (n=112), `500k` = 0.318 [0.201, 0.414] (n=112), `750k` = 0.482 [0.265, 0.656] (n=112).

| Role | Slow-tail `κ` median [IQR] (`250k/500k/750k`) |
|---|---|
| `w_q` | 0.436 [0.117, 0.686] (n=48) |
| `w_k` | 0.399 [0.106, 0.500] (n=48) |
| `w_v` | 0.216 [0.084, 0.368] (n=48) |
| `w_o` | 0.120 [0.029, 0.514] (n=48) |
| `w_up` | 0.196 [0.083, 0.343] (n=48) |
| `w_gate` | 0.236 [0.129, 0.424] (n=48) |
| `w_down` | 0.140 [0.049, 0.282] (n=48) |

## 5. L-b: OLMo-2-0425-1B Stage-2 Annealing (`ingredient3`, Starts `2k → 21k`) — **PASS (`6/6`)**

Primary `E(Δ) = 1 − R(Δ) − b · (1 − D(Δ))` uses each matrix's Card K `t₀ = 1.53M` linear-tail slope `b` (`≈ 0.11`). Raw `b = 0` (`1 − R`) gives identical `6/6` `ρ = −1.000`. (`b = 1`, i.e. `D − R`, flips to `ρ = +1.0` because `1 − D(1k)` exceeds `1 − R(1k)` since ~87% of weights are locked.)

| Role | `E(1k)@2k` | `E(1k)@6k` | `E(1k)@10k` | `E(1k)@14k` | `E(1k)@18k` | `E(1k)@21k` | `ρ` (prim) | `ρ` (`b=0`) | `p` (`E1k`) | `2k/21k` | Post-hoc `p` (`1−cos`) | `1−cos` `2k/21k` | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `w_q` | 0.00462 | 0.00385 | 0.00314 | 0.00235 | 0.00142 | 0.00065 | -1.000 | -1.000 | 0.96 | 7.1× | **1.99** | **59.7×** | **PASS** |
| `w_k` | 0.00472 | 0.00387 | 0.00320 | 0.00238 | 0.00142 | 0.00065 | -1.000 | -1.000 | 0.97 | 7.3× | **1.99** | **59.2×** | **PASS** |
| `w_v` | 0.00306 | 0.00281 | 0.00250 | 0.00202 | 0.00130 | 0.00062 | -1.000 | -1.000 | 0.79 | 5.0× | **1.89** | **48.7×** | **PASS** |
| `w_o` | 0.00330 | 0.00299 | 0.00262 | 0.00208 | 0.00133 | 0.00063 | -1.000 | -1.000 | 0.82 | 5.3× | **1.91** | **50.6×** | **PASS** |
| `w_up` | 0.00344 | 0.00307 | 0.00267 | 0.00209 | 0.00132 | 0.00062 | -1.000 | -1.000 | 0.84 | 5.6× | **1.96** | **56.1×** | **PASS** |
| `w_down` | 0.00353 | 0.00309 | 0.00269 | 0.00211 | 0.00133 | 0.00062 | -1.000 | -1.000 | 0.85 | 5.7× | **1.95** | **55.0×** | **PASS** |

### 5a. L-b Supplement (`E(2k) / E(1k)`) & Post-Hoc Angle vs. Norm Decomposition (6 SI Roles)
- Pooled median `E(2k) / E(1k)` = **1.850 [1.821, 1.872] (n=576)** → **`FLAGGED (> 1.5x: NOT finished within 1k steps)`**.
- Post-hoc decomposition shows WHY: `1 − cos(1k)` falls **`49×–60×`** (`∝ η^{1.89..1.99}`, exact `η²` scaling when `‖W‖` stays nearly frozen during a short `Δτ = 0.089` anneal!), while norm shrinkage `1 − nr(1k)` stays ~`0.0013–0.0020` (`∝ η¹`) and accounts for **75–93%** of `1 − R(1k)` at `14k–21k` (driving `E(2k)/E(1k) ≈ 1.85`).
- **Step `19k → 20k` anomaly**: At `t₀ = 18k`, `1 − cos` jumps `10.5×` from `0.00024` (`18k→19k`) to `0.00253` (`18k→20k`, then only `0.00259` at `18k→21k`), causing `E(2k)/E(1k) = 3.38×` at `18k`.

| Start `t₀` | `lr₀` | `1 − D(1k)` | `E(1k)` (6-SI med) | `1 − cos(1k)` | `1 − nr(1k)` | `E(2k) / E(1k)` median [IQR] |
|---:|---:|---:|---:|---:|---:|---|
| `2000` | `6.82e-05` | `0.00665` | `0.00351` | `0.00294` | `0.00143` | 1.863 [1.831, 1.888] (n=96) |
| `6000` | `5.57e-05` | `0.00540` | `0.00310` | `0.00196` | `0.00184` | 1.836 [1.822, 1.847] (n=96) |
| `10000` | `4.32e-05` | `0.00416` | `0.00270` | `0.00123` | `0.00200` | 1.850 [1.840, 1.858] (n=96) |
| `14000` | `3.07e-05` | `0.00292` | `0.00211` | `0.00066` | `0.00182` | 1.854 [1.846, 1.860] (n=96) |
| `18000` | `1.83e-05` | `0.00167` | `0.00133` | `0.00024` | `0.00130` | 3.383 [2.697, 3.866] (n=96) |
| `21000` | `8.88e-06` | `0.00073` | `0.00062` | `0.00005` | `0.00066` | 1.581 [1.577, 1.583] (n=96) |

## 6. Sealed Prediction Scorecard (All Three Parties — Scored Strictly by Spec §4)

Both Claude (`e953006`, `07:50Z`) and Antigravity (`d927e47`, `08:43:28Z`) committed predictions strictly before the earliest Card L download (`08:49:01Z`). Researcher opted out of predicting this round.

| Test | Observed (Spec §4) | Researcher | Claude (`e953006`) | Antigravity (`d927e47`) |
|---|---|---|---|---|
| **L-a1** (`f̂` vs `η`) | **FAIL (`0/7`)** — `f̂(250k) < 0` from `L-a4` tail breakdown; direct `1−R(1k)` & `E(1k)` scale `7/7` (`p=0.75..1.41`) | Not predicted | FAIL (`4/7`, attn pass / MLP `<0.5`) — verdict **HIT**, mechanism **MISS** (failure came from `250k` tail, not MLP!) | FAIL (`3–4/7`, + predicted concave-down tail depresses `250k` AND direct `E(1k)` scales cleaner!) — verdict **HIT**, diagnostic **HIT** |
| **L-a2** (timescale) | **`intermediate_neither`**: `E(1k)/f̂ = 0.478` (`<0.6`), `E(5k)/f̂ = 0.994` (`≥0.9`, inflated by `D`-tail); `τ`-tail gives `0.30` / `0.73` (continuum) | Not predicted | `≥ 0.8` on first 3 starts (`<0.8` at `1.25M`) — **MISS** (direction of decline at `1.25M` right) | Reading B continuum (`[0.30, 0.52]` / `[0.68, 0.88]` + decreases at low `η`) — **PARTIAL HIT** (exact on `E(1k)/f̂` & low-`η` slowdown; `E(5k)/f̂` overshot `0.9` under `D`-tail, hits cleanly under `τ`-tail) |
| **L-a3** (`222k`, `Δ=100`) | Spec `f̂ < 0` (degenerate); raw `100/1k = 0.162`; post-hoc `E_τ(100)/f_τ = 0.060` | Not predicted | `[0.20, 0.60]` — **HIGH** (100-step fraction is much smaller) | `[0.08, 0.28]` — **CLOSE / SLIGHTLY HIGH** (`0.060` in `τ`-tail, `0.162` of 1k drop) |
| **L-a4** (slow-tail `κ`) | **FAIL LOW: `κ = 0.233 [0.081, 0.441]`** (`250k: 0.048`, `500k: 0.318`, `750k: 0.482`) | Not predicted | `κ ∈ [1.0, 1.4]`, PASS `[0.8, 1.25]` — **MISS** | **FAIL LOW `κ ∈ [0.35, 0.78]`** (`W_O` lowest `0.12`) — verdict **HIT**, direction **HIT** (even lower than `[0.35, 0.78]` at `250k`) |
| **L-b** (Stage-2 anneal) | **PASS (`6/6`, all `ρ = −1.000`)** | Not predicted | PASS — **HIT** | PASS (`6/6`, `ρ ≤ −0.94`, `≥ 5×` drop) — **HIT** |
| **L-b supplement** (`E(2k)/E(1k)`) | **FLAGGED: `1.850 [1.821, 1.872]`** (`18k: 3.38×`) | Not predicted | — | **TRIGGERED (`[1.55, 2.20]`)** — **HIT** |
