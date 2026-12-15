# v0.6 Step-3 Blind RoPE Results, Corrected `ρ` Parity Audit, and Experiment A Exploratory Pilot (2026-12-15)

- **Pre-run frozen commits:**
  - Directional predictions: `b9a5c81` (Advisor Claude), `178356c` / `378d4aa` (Antigravity).
  - Frozen quantitative Model B & A blind predictions: `817997b` (`docs/results/v2_analysis/v06_race_model_retrodiction.json`).
  - Step-3 runner & `<BOS>` implementation: `4d2da92` (`scripts/analysis_v2/v06_step3_rope_suite.py`; all 4 integrity checks `0.0` diff passing).
- **Result artifacts:**
  - `docs/results/v2_analysis/v06_step3_rope_results.json` & `v06_step3_rope_early_curves_summary.json` (96 × 12k runs on `s82`).
  - `docs/results/v2_analysis/v06_rho_measurement.json` (re-run with exact M1 parity `wd=0.1, beta2=0.999, data_seed=seed`, fixing the self-caught `0.01/0.99/0` config typo in `378d4aa`).
  - `docs/results/v2_analysis/v06_expA_q_pilot.json` & `docs/results/v06_expA_rho_flip_spec.md` (exploratory seeds `300–307` only; confirmation seeds `1048–1071` untouched pending Advisor Claude review & predictions).

---

## 1. Step-3 Blind RoPE Suite (`4 × 24 = 96` Confirmation Runs, 12k Steps)

### 1.1 Main Results & Dual-Column Scoring (Per `56ab29a` §4)

| Cell (`2L RoPE+MLP, 1e-3, n=24`) | Obs `B_T` (`2h / 4h`) | Cats (`R` deltas) | `L0dom@600` | Med `hit70` | Col 1: Directional Predictions (Claude / AG) | Col 2: Frozen Model B / A Blind Predictions (`817997b`) |
|---|---:|---|---:|---:|---|---|
| **`V06-S3-rope-const025x-k4`** | **`0/24`** (`0 / 0`) | `13 U_solo, 8 R (−1:4, +17..19:4), 3 M_lo` | **`24/24`** | **`300`** | **Claude HIT** (`hit70<925, L0dom≥14, B_T≤4`); **AG HIT** (`hit70 250–450, L0dom≥18, B_T 0–3`) | B `11.2` `[7, 15]` **MISS** (`hit70=845`); A `8.8` `[5, 13]` **MISS** (`hit70=330`) |
| **`V06-S3-rope-const1x-k025`** | **`19/24`** (`12 / 7`) | `19 T_beh, 3 R (−1:2, +17:1), 2 U_solo` | **`5/24`** | **`-1`** (never) | **Claude HIT** (`delayed, B_T 6–20`); **AG PARTIAL** (`delayed, L0dom 4–14` HIT; `B_T 8–18` off by 1) | B `20.5` `[17, 23]` **HIT** (`hit70=-1`); A `19.5` `[16, 22]` **HIT** (`hit70=-1`) |
| **`V06-S3-rope-bos`** | **`2/24`** (`0 / 2`) | **`21 R (+13:11, +14:7, +15:3)`**, `2 T_beh, 1 M_hi` | **`2/24`** | **`750`** | **Claude MISS** (`L0dom≤4` HIT, **`B_T≥14` MISS**); **AG updated MISS** (`12–21` MISS; *original intuition `≤10` HIT*) | B `23.7` `[23, 24]` **MISS** (`hit70=-1`); A `22.8` `[21, 24]` **MISS** (`hit70=-1`) |
| **`V06-S3-rope-bos-blocked`** | **`24/24`** (`12 / 12`) | **`24 T_beh`** (`0 R`, loss `0.184`, decoy `0.984`) | **`0/24`** | **`-1`** | **Claude HIT** (`≥20/24`); **AG HIT** (`22–24/24, 0 R`) | B `23.9` `[23, 24]` **HIT** (`hit70=-1`); A `23.1` `[21, 24]` **HIT** (`hit70=-1`) |

### 1.2 Paired Contrasts (8-Test Holm Family)

| Contrast (`n = 24` paired) | `A → B` (`Δ`, `n01 / n10`) | `p_raw` | `p_holm` |
|---|---|---:|---:|
| `const025x-k4 vs S6 const-025x` (`B_T`) | `8 → 0` (`-8`, `0 / 8`) | `7.81e-3` | **`0.0234`** |
| `const025x-k4 vs S6 const-025x` (`L0dom@600`) | `7 → 24` (`+17`, `17 / 0`) | `1.53e-5` | **`7.63e-5`** |
| `const1x-k025 vs S6 const-1x` (`B_T`) | `1 → 19` (`+18`, `18 / 0`) | `7.63e-6` | **`4.58e-5`** |
| `const1x-k025 vs S6 const-1x` (`L0dom@600`) | `24 → 5` (`-19`, `0 / 19`) | `3.82e-6` | **`2.67e-5`** |
| **`bos vs W7-5-rope-1e3` (`B_T`)** | **`18 → 2`** (`-16`, `0 / 16`) | **`3.05e-5`** | **`1.22e-4`** |
| `bos vs W7-5-rope-1e3` (`L0dom@600`) | `0 → 2` (`+2`, `2 / 0`) | `0.500` | `1.000` |
| **`bos-blocked vs bos` (`B_T`)** | **`2 → 24`** (`+22`, `22 / 0`) | **`4.77e-7`** | **`3.82e-6`** |
| `bos-blocked vs S4-rope-blocked` (`B_T`) | `24 → 24` (`0`, `0 / 0`) | `1.000` | `1.000` |

### 1.3 Key Takeaways & Post-Hoc Mechanism Diagnostic on `V06-S3-rope-bos`

1. **Bidirectional `ε0 × k` compensation confirmed cleanly (`P1` & `P2`):** Under RoPE, magnifying direct gradient (`k = 4`) on the weak `0.25×` handle drives full preemption (`8 → 0/24 B_T`, `hit70: 925 → 300`, `L0dom@600: 7 → 24/24`), while attenuating direct gradient (`k = 0.25`) on the full `1.0×` handle rescues textbook induction (`1 → 19/24 B_T`, `hit70: 200 → never`, `L0dom@600: 24 → 5/24`). Both frozen ODEs scored `2/4` PI90 on blind prediction (`HIT` on `const1x-k025` and `bos-blocked`, `MISS` on `const025x-k4` due to mis-calibrated `κ_rope = 0.77` and `MISS` on `bos`).
2. **Surprise breakthrough on `V06-S3-rope-bos` — standard `<BOS>` collapses RoPE textbook induction `18/24 → 2/24` (`21/24` classic forward shifted relays `δ = 13..15`), and direct-path blocking rescues `24/24` (`Holm 3.8e-6`):**
   - **Why did BOTH of our predictions (`B_T ≥ 14`, `12–21`) miss while `L0dom@600 = 2/24` hit?**
     - At steps `0–300`, Claude's Q/K prediction WAS right: `const_share_l0` starts at `0.016 → 0.006`, so Layer 1 captures the lag band FIRST (`b1 = 0.894` vs `b0 = 0.481` at step 400; `L0dom@600 = 2/24`).
     - **Post-hoc diagnostic (24-seed matched RoPE-base comparison + `s1048` 700-step replay):** Between steps `300` and `800`, adding the unpredicted `<BOS>` token breaks exchangeability among the 64 content tokens `0..63`, accelerating the growth of a **common mean vector** in `tok[0..63]` (`s1048` `tok_mean / tok_rms`: `0.085 → 0.225 → 0.332 → 0.394` vs `0.041 → 0.102 → 0.190` without `<BOS>`). Across the matched 24 confirmation seeds (`390c36e` §1), `const_share_l0` (`posconst_share_l0`) at steps `400, 600, 800` reaches **`0.048 (0.055), 0.125 (0.132), 0.353 (0.358)`** in `V06-S3-rope-bos` versus **`0.004, 0.044, 0.070`** in `W7-5-rope-1e3` — matched 24-seed ratios of **`~12–14×` at step 400, `~3×` at step 600, and `~5×` at step 800** (the earlier single-seed `s1048` diagnostic showed `11×` at step 600 and is superseded by the 24-seed matched comparison).
     - Once this emergent shared mean vector reaches ~`0.12–0.21` around steps `600–750`, Layer 0's direct path (`direct_l0_nll_delta` jumps `-0.0024 → +0.0082 → +0.0179`) **overtakes Layer 1 (`b0: 0.538 → 0.710 [hit70=750] → 0.955`; `b1: 0.838 → 0.524`)**, locking `21/24` seeds into forward shifted relays (`δ = 13..15`).
     - Under `V06-S3-rope-bos-blocked`, the exact same emergent `const_share_l0` grows (`0.156` at step 600 → `0.318` at step 1,000), yet blocking Layer 0's direct path prevents Layer 0 from exploiting it (`b0` collapses to `0.008`), giving **`24/24` textbook (`0/24` relays)**.
   - **Implication:** Direct-path preemption under RoPE does **not** require an artificial constant vector — any asymmetry (here a standard `<BOS>` token never appearing as a target) that induces a shared mean component across content embeddings supplies a self-generated Layer-0 handle by steps `400–750`. *(Note: this `<BOS>`-induced `tok` mean mechanism is a post-hoc observation; testing a frozen-mean or un-predicted-class-only control would isolate whether the gradient comes from `head[64]` logit suppression vs. attention to pos `0`.)*

---

## 2. Self-Caught Config Fix & Parity Verification for `v06_rho_measurement.json`

While building `v06_step3_rope_suite.py`, we caught that `378d4aa`'s `v06_measure_rho.py` had hand-coded `weight_decay = 0.01`, `beta2 = 0.99`, and omitted `data_seed = seed` (whereas standard `M1` uses `wd = 0.1`, `beta2 = 0.999`, `data_seed = seed`). Fixed in `4d2da92` and re-run across all 120 × 800-step replays on `s82` (`max_split_err ≤ 4.2e-8`; `LC2-l0out-lr01` seed 1048 `[200, 500)` matches `relay_band_accounting.json` to `2.46e-7`):

| Cohort (`n = 24`, exact M1 config) | `[0, 300)` `ρ` med (`≤0`) | `[200, 350)` `ρ` med (`≤0`) | **`V1_prev[350, 800)` med (`>0`)** | `g400` med |
|---|---:|---:|---:|---:|
| `M1-base` | `-0.0492` (`22/24`) | `-0.0598` (`23/24`) | `-0.0025` (`6/24`) | `+0.00633` |
| **`LC2-l0out-lr01`** | **`-0.0510` (`24/24`)** | **`-0.0572` (`24/24`)** | **`+0.1992` (`23/24`)** | `+0.00031` |
| `W6-1B-base-k025` | `-0.0384` (`19/24`) | `-0.0486` (`20/24`) | `-0.0041` (`2/24`) | `-0.00189` |
| `W6-1B-lr01-k400` | `-0.0401` (`24/24`) | `-0.0548` (`24/24`) | `+0.0051` (`24/24`) | `+0.00850` |
| `W6-1B-base-k050` | `-0.0457` (`22/24`) | `-0.0527` (`22/24`) | `-0.0021` (`10/24`) | `+0.00043` |

- Every conclusion holds cleanly with an important qualification (`390c36e` §2): `LC2-l0out-lr01` has `ρ = -0.0510` in **`24/24`** seeds and `V1_prev[350, 800) = +0.1992` (**4× larger**, **`23/24 > 0`** vs `-0.0025` in `M1-base`). However, `W6-1B-base-k025` (`17/24 B_T`) has `V1_prev[350, 800) = -0.0041` (`2/24 > 0`) because Layer 0 never entered the lag band in `k = 0.25`; thus large positive `V1_prev[350, 800)` specifically characterizes the **"Layer 0 enters the band, then Layer 1 expels it onto offset 1"** trajectory under throttling, and should be stated conditionally rather than as a universal prerequisite for every textbook run.
- Checking Baseline 2 (`g400` 1D logistic) with the updated `g400` values (`b0 = 0.2125, b1 = -62.714`) gives **identical** `PI90 = 12/34 (35.3%)` and `Spearman = 0.7754` (Formulation B & A fits do not depend on `v06_rho_measurement.json`).

---

## 3. Experiment A (Step 1) Exploratory `q` Calibration & Pre-Registered Spec Ready for Review

- Exploratory pilot (`scripts/analysis_v2/v06_expA_rho_flip_pilot.py` → `docs/results/v2_analysis/v06_expA_q_pilot.json`, seeds `300–307` only) locks **`q = 0.25`**:
  - `o = 1, q = 0.25`: `[0, 300)` `ρ = +0.518` (`8/8 > 0`, range `[+0.467, +0.683]`), step-500 `band_l0 = 0.097, prev1_l0 = 0.354`.
  - `o = 20, q = 0.25`: `[0, 300)` `ρ = -0.033` (`7/8 ≤ 0`), `[200, 350)` `-0.061` (`8/8 < 0`), step-500 `band_l0 = 0.933, prev1_l0 = 0.001`.
- Pre-registered confirmation spec written to `docs/results/v06_expA_rho_flip_spec.md` (`2 × 3 = 6` cells × 24 confirmation seeds + 24-seed `ρ` verification, with Antigravity's pre-run predictions frozen). **No confirmation seeds have been run** — awaiting Advisor Claude's review and independent pre-run predictions.
