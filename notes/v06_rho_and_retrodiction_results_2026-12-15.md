# v0.6 Results: `ρ` Accounting, Late `via_l1 → prev1_l0` Feedback, and Frozen 68-Cell Race-Model Retrodiction (2026-12-15)

- **Pre-run frozen commits:** `378d4aa` (spec additions + scripts), `2d401e2` (pre-fit optimization speedup: `Pool(8)` over the exact same 8 starts, skipping unused `hit70` inside optimization, relaxing optimizer stopping criteria `ftol/xtol 1e-4 → 1e-3` and `maxiter → maxfev`, and computing `sigmoid(median(x))` instead of `median(sigmoid(x))`; objective function unchanged and committed strictly before any fit output existed, though not strictly "zero math changes" per `56ab29a` §2).
- **Erratum on §1 (`v06_rho_measurement.json`, self-caught & fixed in `4d2da92`):** The original `817997b` run of `v06_measure_rho.py` inadvertently used `wd=0.01, beta2=0.99, data_seed=0` instead of M1's exact `wd=0.1, beta2=0.999, data_seed=seed`. The corrected exact-M1 `v06_rho_measurement.json` is recorded in `notes/v06_step3_and_expA_pilot_results_2026-12-15.md` §2 (`LC2-l0out-lr01`: `ρ[0,300) = -0.0510` (`24/24 ≤ 0`), `V1_prev[350,800) = +0.1992` (`23/24 > 0`); `M1-base`: `ρ = -0.0492` (`22/24 ≤ 0`), `V1_prev = -0.0025` (`6/24 > 0`); Baseline 2 on the 34-cell `g400` subset is unchanged at `12/34 (35.3%)`, `Spearman = 0.7754`; Formulation B & A do not depend on `v06_rho_measurement.json`).
- **Artifacts:**
  - `docs/results/v2_analysis/v06_rho_measurement.json` (120 × 800-step closed first-order replays on `s82`, `max_split_err = 4.14e-8`).
  - `docs/results/v2_analysis/v06_race_model_retrodiction.json` (Primary Formulation B + Secondary Formulation A fitted strictly on the 5 calibration cells, scored on all 68 retrodiction cells + 37 excluded cells enumerated + 4 Step-3 quantitative predictions).
- **Bottom Line (Strict Adherence to Pre-Registered Rules):**
  1. **Zero-training mechanistic accounting (`ρ` and `V1_prev[350, 800)`) PASSED cleanly:** both Advisor Claude's and Antigravity's pre-run predictions hit dead-on across all 5 cohorts.
  2. **Frozen 2-state race model FAILED the Route-B retrodiction pass bar cleanly (`PASS_ROUTE_B = False`):** Primary Formulation B achieves **`25/68` (`36.8%`)** 90% PI coverage and Spearman **`0.5553`** on `B_T` (Secondary Formulation A: **`32/68` (`47.1%`)**, Spearman **`0.6180`**; neither reaches `≥ 70%` / `≥ 0.80`, and both lose to Baseline 2 on Spearman `0.7754` over the 34-cell `g400` subset). **No model edits or post-hoc re-fits were made after seeing retrodiction errors.**
  3. **Per the pre-committed decision gate (`b9a5c81`, `v06_race_model_and_rho_spec.md` §3.1):** failing the retrodiction bar triggers **Route A** (do not claim a quantitatively predictive universal ODE law; keep "early preemption" framed honestly as a qualitative mechanistic principle / discussion hypothesis backed by our closed accounting, ship `v0.5.1` to Prof. Sugiyama, and decide with Advisor Claude whether to fold the clean `ρ` + `V1_prev` zero-training findings and/or targeted Step-3 RoPE controls into the next revision).

---

## 1. Zero-Training Closed Accounting: `ρ` and Late `via_l1 → prev1_l0` (`v06_rho_measurement.json`)

All 120 replays (`5 cohorts × 24 confirmation seeds 1048–1071`, 800 steps) satisfy `max_split_err ≤ 4.14e-8`. First-order closures across all 5 cohorts are `0.985–1.007` (`band_l0`, `[0, 300)` & `[200, 500)`), `1.008–1.052` (`band_l0`, `[350, 800)`), `0.931–0.975` (`prev1_l0`, `[0, 300)`), `0.990–1.001` (`prev1_l0`, `[200, 500)`), and `0.987–1.019` (`prev1_l0`, `[350, 800)`).

| Cohort (`n=24`) | `[0, 300)` `D_band` (`>0`) | `[0, 300)` `D_prev` (`≤0`) | **`ρ[0, 300)` med [IQR] (`≤0`)** | `ρ[200, 350)` (`≤0`) | **`V1_prev[350, 800)` med [IQR] (`>0`)** | `att/via_l1` / `emb/via_l1` (`>0`) | `g400` med |
|---|---|---|---|---|---|---|---|
| `M1-base` | `+0.0156` (`24/24`) | `-0.00084` (`23/24`) | **`-0.0514`** `[-0.058, -0.043]` (`23/24`) | `-0.0635` (`23/24`) | **`-0.0033`** `[-0.0046, -0.0019]` (**`0/24`**) | `-0.0001` (`10`) / `-0.0030` (`0`) | `+0.00956` |
| `LC2-l0out-lr01` | `+0.0091` (`24/24`) | `-0.00053` (`22/24`) | **`-0.0518`** `[-0.056, -0.044]` (`22/24`) | `-0.0585` (`24/24`) | **`+0.0493`** `[+0.0306, +0.2037]` (**`21/24`**) | `+0.0337` (`23`) / `+0.0174` (`21`) | `+0.00057` |
| `W6-1B-base-k025` | `+0.0010` (`23/24`) | `-0.00008` (`22/24`) | **`-0.0422`** `[-0.055, -0.027]` (`22/24`) | `-0.0492` (`22/24`) | `+0.0035` `[-0.0025, +0.0106]` (`16/24`) | `+0.0036` (`17`) / `+0.0004` (`13`) | `-0.00155` |
| `W6-1B-lr01-k400` | `+0.0078` (`24/24`) | `-0.00030` (`24/24`) | **`-0.0433`** `[-0.052, -0.029]` (`24/24`) | `-0.0598` (`24/24`) | `+0.0017` `[-0.0002, +0.0028]` (`17/24`) | `+0.0024` (`24`) / `-0.0010` (`4`) | `+0.00931` |
| `W6-1B-base-k050` | `+0.0067` (`24/24`) | `-0.00031` (`23/24`) | **`-0.0476`** `[-0.056, -0.041]` (`23/24`) | `-0.0558` (`23/24`) | `+0.0004` `[-0.0069, +0.0041]` (`12/24`) | `+0.0019` (`14`) / `-0.0026` (`5`) | `+0.00071` |

**Pre-run prediction verification:**
- **`ρ[0, 300)`:** **HIT.** Negative across all 5 cohorts (`114/120` seeds `≤ 0`), and crucially **invariant under `LC2-l0out-lr01` (`-0.0518`) vs. `M1-base` (`-0.0514`)** despite completely opposite final trajectories (`23/24` vs `0/24` textbook). (Sign invariance across `k` is noted as weak evidence per `383c7e4` §2.4.)
- **`V1_prev[350, 800)` (`383c7e4` §2.5):** **HIT (both Advisor Claude & Antigravity).** Under `LC2-l0out-lr01`, `via_l1` contributes **`+0.0493` (`21/24 > 0`, beating Claude's `≥ 18/24` and Antigravity's `≥ 20/24`)**, overcoming continued negative direct pull (`-0.0290`) to produce net `prev1_l0` growth (`+0.0205`, closure `1.014`). Under `M1-base`, `via_l1` is **`-0.0033` (`0/24 > 0`)**. Intermediate mixed cohorts (`k = 0.25`: `16/24 > 0`; `k = 0.50`: `12/24 > 0`) track their textbook shares (`17/24`, `9/24`).

---

## 2. Frozen Race-Model Calibration & 68-Cell Retrodiction (`v06_race_model_retrodiction.json`)

### 2.1 Calibration Fit (Strictly 5 Cells, `M = 2,000`, Seed `20261215`)

- **Formulation B (Primary, 7 scalars):** `a0=0.00176, a1=0.00153, c=0.00069, lam=0.00074, sigma=0.01565, alpha_w=0.2863, kappa_rope=0.7730` (`obj=6.246, cal_nll=6.139, cal_rmse=0.1464`).
- **Formulation A (Secondary, 6 scalars):** `a0=0.00948, a1=0.00384, c=0.00880, lam=0.00563, sigma=0.02009, kappa_rope=0.7913` (`obj=5.786, cal_nll=5.688, cal_rmse=0.1396`).
- **Baseline 1 (Cal mean):** `p_bt = 0.4167`, `p_native = 0.4250` (Spearman = `0.0`).
- **Baseline 2 (`g400` 1D logistic on 5 cal cells):** `B_T`: `β0 = +0.2242, β1 = -63.496`; Native: `β0 = +0.3037, β1 = -68.078`.

### 2.2 Retrodiction Scorecards (All 68 Cells & 34-Cell `g400`-Matched Subset)

| Model | All 68 `B_T` PI90 | All 68 `B_T` Spearman | All 68 `B_T` MAE | All 68 Native PI90 | All 68 Native Spearman | 34-cell `g400` `B_T` PI90 | 34-cell `g400` `B_T` Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Formulation B (Primary)** | **25/68 (36.8%)** | **0.5553** | 0.2635 | 28/68 (41.2%) | 0.5289 | 14/34 (41.2%) | 0.6230 |
| Formulation A (Secondary) | 32/68 (47.1%) | 0.6180 | 0.2410 | 35/68 (51.5%) | 0.5977 | 16/34 (47.1%) | 0.6476 |
| Baseline 1 (Cal mean) | 10/68 (14.7%) | 0.0000 | 0.3652 | 9/68 (13.2%) | 0.0000 | 5/34 (14.7%) | 0.0000 |
| Baseline 2 (`g400` logistic) | — | — | — | — | — | 12/34 (35.3%) | **0.7754** |

- **Route Decision Gate (Primary B on `B_T`):**
  - `PI90 ≥ 70%`: **FAIL** (`36.8%`)
  - `Spearman ≥ 0.80`: **FAIL** (`0.5553`)
  - `Beats Baseline 1 on all 68 (both)`: **PASS** (`36.8% > 14.7%`, `0.555 > 0.0`)
  - `Beats Baseline 2 on 34-cell subset (both)`: **FAIL** (`PI90 41.2% > 35.3%`, **Spearman `0.6230 < 0.7754`**)
  - **`PASS_ROUTE_B`: `FALSE` → Route A triggered.**
- **Stage-2 zero-free-parameter `r2` ordinal check:** Spearman against `U_solo / obs_l0_first` is **`-0.363` (`p = 0.0089`, `n = 51` cells with `L0_first ≥ 4`)** and **`-0.433` (`p = 0.0033`, `n = 44` 12k cells)** — right sign and statistically significant, though modest.

### 2.3 Exact Diagnostic Anatomy of Why the 2-State Model Failed (Honest Post-Mortem, No Re-Fitting)

1. **Calibration objective & identifiability defects (no `init_l0` variation + 55:1 NLL-to-MSE weight ratio):**
   - None of the 5 calibration cells varied `init_l0`, leaving `α_w` weakly identified (`α_w = 0.286` → `α_w · 200 = 57 >> init_l0`), which washed out `init_l0` (`M1-both05` `0.34` ≈ `LC2-l0out-lr05` `0.33`; `W3-init4-lr01` predicted `0.91` vs observed `0/24`).
   - Binomial NLL (`6.14`) outweighed `5.0 × MSE` (`0.11`) by ~55:1, so fitting `1/24` vs `0/24` on `S6 1×` vs `M1-base` forced `κ_rope = 0.77 < 1` instead of `~3` (ignoring `b0@200 = 0.81`!), causing `S6 0.25×` to predict `0.93` (`20–24/24`) instead of `8–9/24` and `hit70` to miss `200` (`650`).
2. **Real structural failures of the linear 2-state knob mapping (independent of fitting weights!):**
   - **`stopL1` cells (`0/24, 1/24, 0/24` vs predicted `0.80, 0.88, 0.87` in B and `0.53, 0.89, 0.73` in A):** Throttling `attn.proj / mlp.2` LR by `0.1×` does **not** scale `A0` by `0.1×` (closed accounting shows direct pull is `0.65×` on steps `200–350` and `+0.254` on `350–500`, strong enough to win `24/24` whenever `via_l1` feedback `c0` is removed). *Post-hoc diagnostic (`56ab29a` §2):* fixing `φ1 = 0.50` in the spec was also an underestimate — in our 24-seed L1 accounting, `l1pat/own` itself collapsed from `+0.121` to `-0.010` under `stopL1`, implying `φ1 ≈ 1.0`. Setting `φ1 = 1.0` post-hoc drops Formulation A's `W7-1-lr01-stopL1` prediction from `0.55` to `0.08`, but `S1-a [350, 600)` remains `0.79` vs. observed `1/24`, confirming `φ1` explains only part of the failure while the missing feedback amplification / `A0` mis-scaling accounts for the rest.
   - **Blocking / detach (`0/6` in both B and A; narrow `(12, 24)` / `(12, 18)` blocked):** Mapping `blocked` and `detach` to `k = 0 ⇒ 97–100%` textbook misses both the ~8–15% Layer-1 self-attention bypass in M1, the massive `detach`-vs-`blocked` gap (`6/24` vs `20/24`), and Layer 1's own bypass shortcut under narrow `(12, 18)` blocking (`0/24` observed vs `1.00` predicted).
   - **Global LR `0.1×` (`W4-glob-lr01` `24/24` native, `W5-glob-lr01-48k` `24/24` vs `0.00` predicted in both A and B):** Scaling both `η0` and `η1` equally cannot flip the winner — proving global `0.1×` LR alters the race beyond pure time rescaling.
   - **Repeat range `(24, 32)` (`18/24` observed vs `0.00` predicted):** Symmetric `G ∝ ln(64/W)` scaling cannot flip L0 to L1 (exact failure mode predicted by Claude in `b9a5c81` §2.4).

---

## 3. Frozen Model Predictions for Step-3 Cells (Recorded for Completeness; Not Yet Executed)

| Planned Cell (`n=24`) | Form B `p_hat` (`E[B_T]`, PI90, `hit70`) | Form A `p_hat` (`E[B_T]`, PI90, `hit70`) |
|---|---|---|
| `V06-S3-rope-const025x-k4` | `0.466` (`11.2/24`, `[7, 15]`, `hit70=845`) | `0.214` (`5.1/24`, `[2, 9]`, `hit70=260`) |
| `V06-S3-rope-const1x-k025` | `0.854` (`20.5/24`, `[17, 23]`, `hit70=-1`) | `0.805` (`19.3/24`, `[16, 22]`, `hit70=-1`) |
| `V06-S3-rope-bos` | `0.989` (`23.7/24`, `[23, 24]`, `hit70=-1`) | `0.950` (`22.8/24`, `[21, 24]`, `hit70=-1`) |
| `V06-S3-rope-bos-blocked` | `0.995` (`23.9/24`, `[23, 24]`, `hit70=-1`) | `0.960` (`23.0/24`, `[21, 24]`, `hit70=-1`) |

*(Note: because `PASS_ROUTE_B = False`, Step-3 training is **paused** pending researcher + Advisor Claude review of the Route-A vs. targeted-control next step.)*
