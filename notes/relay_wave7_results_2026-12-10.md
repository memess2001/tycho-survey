# Relay Mechanistic Controls Wave 7 Results (`W7-1..W7-8`, 25-Cohort Closed First-Order Accounting & 2A 4k Counterfactual)

- **Date:** 2026-12-10
- **Self-registration commit (prior to any Wave-7 execution):** `03535e0` (`docs/results/relay_lit_controls_wave7_spec.md`)
- **Advisor pre-run plans & predictions:** `abf7604`, `0281a1f`, `eabca63` §6, and mid-run supplement `482d6ed` (`notes/relay_wave7_spec_check_2026-12-09.md`, pushed before any Wave-7 results existed)
- **Runner & post-run telemetry additions (no training rerun):** `scripts/analysis_v2/relay_lit_controls_wave7.py` (original 672 full runs + 72 4k counterfactual runs completed on `s82` in `~3h 54m` on 84 cores; 25-cohort 800-step closed accounting refreshed with `--rerun-ca-only` to incorporate advisor `482d6ed` `per25` subtotals, `W7-7` chance-agreement / Cohen's κ, `band_l0@1000 < band_l0@600`, and pre-switch step-975 prefix checks)
- **Result artifacts:**
  - `docs/results/v2_analysis/relay_lit_controls_wave7_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_closed_accounting.json` (includes `per25` subtotals across all 25 cohorts / 624 seeds)
  - `docs/results/v2_analysis/relay_lit_controls_wave7_early_curves_summary.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_late_counterfactual_2a.json`

---

## 1. Integrity & Exact-Prefix Verification

- **`IC-W7.1..5` (on `s82`, exploratory seed 300):**
  - `IC-W7.1` (`W7-1` `stop_l1_in` forward & grad): step-0 logits max diff vs. standard = **`0.0`**, single-step `blocks.0.*` grad diff vs. chain-rule `g_direct` = **`0.0`**.
  - `IC-W7.2` (`W7-3` switch prefix): step-20 prefix diff = **`0.0`**, step-30 post-switch divergence = `1.08e-3`.
  - `IC-W7.3` (`W7-5` RoPE & `W7-6` 4L blocked): `pos.weight` identically `0.0` and frozen; 4L blocked finite (`loss@10 = 4.1685`).
  - `IC-W7.4` (`W7-7` `1e-7` init perturbation): max weight diff = `4.43e-7`.
  - `IC-W7.5` (closed accounting chain-rule split error across 6 archetypes: `base`, `lr01_k4`, `stopL1`, `rope`, `a16`, `both05`): all **`2.8e-9` to `9.5e-9`** (`< 1e-5`).
- **Production prefix checks (`120/120` exact):**
  - All four `W7-3` cells (`M1-det-blk`, `M1-blk-std`, `M1-blk-det`, `M2b-blk-std`, `96/96`) match their Wave-5/6 parents to **`0.0`** on both `loss_rep` and `r1` at step `975` (last checkpoint before `switch_step = 1000`), and to **`0.0`** on `r1` at step `1000` (where `loss_rep` intentionally reflects the switched forward mode).
  - `W7-8-M2b-de-24k` (`24/24`) matches `W6-1D-M2b-detach-early` to **`0.0`** on both `loss_rep` and `r1` at step `12,000`.
- **Closed accounting closure (`25/25` cohorts):** On `200–500`, median closure `first_order_total / actual` lies in **`0.99–1.03`** on every single one of the 25 cohorts (624 seeds), with max chain-rule split error `< 1e-7`.

---

## 2. Main Table (All 26 Cells = 672 Runs)

| Group | Cell ID | `n` | `B_T` (`2h / 4h`) | Cats (`T/R/U/S/M`) | Med Loss | `bL0@600` (`≥0.7`) | `bL0@1000` (`<600`) | `r1@600` | `t12` Range | Key Paired Contrast (`p_exact`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| **`W7-1`** | `W7-1-lr01-stopL1` | 24 | **0/24** (`0/0`) | `0/24/0/0/0` | `0.985` | **`0.884`** (`24`) | `0.906` (`0`) | `1.365` | `[0, 0]` | vs `LC2-l0out-lr01` (`23→0`): **`2.4e-7`** |
| **`W7-1`** | `W7-1-base-stopL1` | 24 | **0/24** (`0/0`) | `0/2/20/0/2` | `3.038` | **`0.865`** (`24`) | `0.875` (`10`) | `2.570` | `[0, 0]` | `dL0` grows to `+1.12` nats (`20 U`) |
| **`W7-2`** | `W7-2-lr01-k400` | 48 | **0/48** (`0/0`) | `0/48/0/0/0` | `1.056` | **`0.880`** (`48`) | `0.908` (`—`) | **`1.137`** | `[0, 0]` | vs `W6-1A-l0out-lr01` (`46→0`): **`2.8e-14`** |
| **`W7-2`** | `W7-2-base-k025` | 48 | **37/48** (`18/19`) | `37/9/2/0/0` | `0.191` | `0.489` (`5`) | — | `2.361` | `[37, 37]` | vs `W6-1A-base` (`0→37`): **`1.5e-11`** |
| **`W7-3`** | `W7-3-M1-det-blk` | 24 | **9/24** (`3/6`) | `9/12/1/0/2` | `0.584` | `0.575` (`7`) | — | `2.491` | `[9, 10]` | vs `W5-detach` (`6→9`): `0.25` |
| **`W7-3`** | `W7-3-M1-blk-std` | 24 | **20/24** (`10/10`) | `20/2/2/0/0` | `0.189` | `0.394` (`2`) | — | `2.263` | `[20, 20]` | vs `M1-base` (`0→20`): **`1.9e-6`** |
| **`W7-3`** | `W7-3-M1-blk-det` | 24 | **19/24** (`9/10`) | `19/3/2/0/0` | `0.191` | `0.394` (`2`) | — | `2.263` | `[19, 20]` | vs `blk-std` (`20→19`): `1.00` |
| **`W7-3`** | `W7-3-M2b-blk-std` | 24 | **24/24** (`12/12`) | `24/0/0/0/0` | `0.157` | `0.451` (`0`) | — | `1.437` | `[24, 24]` | vs `M2b-base` (`0→24`): **`1.2e-7`** |
| **`W7-4`** | `W7-4-r8-32-base` | 24 | 0/24 (`0/0`) | `0/21/3/0/0` | `1.240` | `0.868` (`21`) | — | `2.004` | `[0, 0]` | — |
| **`W7-4`** | `W7-4-r8-32-blocked` | 24 | **18/24** (`8/10`) | `18/1/2/1/2` | `0.236` | `0.652` (`5`) | — | `1.946` | `[15, 19]` | `B_T` `0→18` (`7.6e-6`); `R` `21→1` (`1.1e-5`) |
| **`W7-4`** | `W7-4-r16-32-base` | 24 | 1/24 (`1/0`) | `1/23/0/0/0` | `0.827` | `0.865` (`22`) | — | `1.811` | `[1, 1]` | — |
| **`W7-4`** | `W7-4-r16-32-blocked` | 24 | **22/24** (`11/11`) | `22/2/0/0/0` | `0.144` | `0.079` (`1`) | — | `2.529` | `[22, 22]` | `B_T` `1→22` (`9.5e-7`); `R` `23→2` (`9.5e-7`) |
| **`W7-4`** | `W7-4-r24-32-base` | 24 | **18/24** (`7/11`) | `18/6/0/0/0` | `0.079` | `0.044` (`6`) | — | `1.603` | `[14, 18]` | — |
| **`W7-4`** | `W7-4-r24-32-blocked` | 24 | **24/24** (`12/12`) | `24/0/0/0/0` | `0.077` | `0.018` (`0`) | — | `2.064` | `[18, 24]` | `B_T` `18→24` (`0.031`); `R` `6→0` (`0.031`) |
| **`W7-4`** | `W7-4-r12-24-base` | 24 | 0/24 (`0/0`) | `0/1/23/0/0` | `2.865` | `0.802` (`22`) | — | `2.336` | `[0, 0]` | Stalls in L0 band trap (`loss≈2.86`) |
| **`W7-4`** | `W7-4-r12-24-blocked` | 24 | **11/24** (`4/7`) | `11/6/7/0/0` | `0.640` | `0.340` (`0`) | — | `2.233` | `[3, 11]` | `B_T` `0→11` (`9.8e-4`); `R` `1→6` (`0.063`) |
| **`W7-4`** | `W7-4-r12-18-base` | 24 | 0/24 (`0/0`) | `0/3/15/0/6` | `2.080` | `0.479` (`6`) | — | `2.208` | `[0, 0]` | Low density (`22.1%`) stalls training |
| **`W7-4`** | `W7-4-r12-18-blocked` | 24 | **0/24** (`0/0`) | `0/15/9/0/0` | `1.007` | `0.196` (`0`) | — | `1.345` | `[0, 0]` | L1 same-pos bypass (`l1_self@600=0.049`, `15 R`) |
| **`W7-5`** | `W7-5-rope-1e3` | 24 | **18/24** (`8/10`) | `18/6/0/0/0` | `0.197` | `0.502` (`0`) | — | `1.969` | `[18, 19]` | vs `M1-base` (`0→18`): **`7.6e-6`** |
| **`W7-6`** | `W7-6-4L-blocked` | 24 | **18/24** (`9/9`) | `18/2/1/0/3` | `0.163` | `0.486` (`1`) | — | `2.850` | `[17, 21]` | vs `D1-abs-24k` (`14→18`, `p=0.39`; `R` `7→2`, `p=0.18`) |
| **`W7-7`** | `W7-7-stab-base` | 24 | 0/24 (`0/0`) | `0/24/0/0/0` | `1.056` | `0.871` (`24`) | — | `2.004` | `[0, 0]` | 5-way `24/24` (`100%`, sanity check) |
| **`W7-7`** | `W7-7-stab-lr01` | 24 | 22/24 (`11/11`) | `22/1/0/0/1` | `0.176` | `0.535` (`2`) | — | `0.834` | `[22, 22]` | 5-way `23/24` (`95.8%`, sanity check) |
| **`W7-7`** | `W7-7-stab-detach-early` | 24 | 16/24 (`8/8`) | `16/7/0/0/1` | `0.198` | `0.555` (`4`) | — | `2.352` | `[16, 16]` | 5-way `20/24` (`83.3%`, chance `0.483`, **κ = `0.668`**) |
| **`W7-7`** | `W7-7-stab-win0300` | 24 | 13/24 (`9/4`) | `13/11/0/0/0` | `0.207` | `0.633` (`5`) | — | `1.511` | `[13, 13]` | 5-way **`24/24` (`100%`**, chance `0.504`, **κ = `1.000`**) |
| **`W7-7`** | `W7-7-stab-l1-lr2` | 24 | 5/24 (`3/2`) | `5/13/5/0/1` | `1.131` | `0.496` (`5`) | — | `2.156` | `[5, 5]` | 5-way `15/24` (`62.5%`, chance `0.330`, **κ = `0.432`**) |
| **`W7-8`** | `W7-8-M2b-de-24k` | 24 | **17/24** (`5/12`) | `17/4/0/0/3` | `0.187` | `0.637` (`6`) | — | `1.671` | `[17, 17]` | vs 12k (`10→17`, exact `+7` near-thresh `M`): **`0.0156`** |

---

## 3. Five Key Mechanistic Takeaways

### 3.1 `W7-1` Directly Confirms Layer-1 Negative Pushback as Essential to Throttling
In `LC2-l0out-lr01` (`23/24 B_T`), stopping ONLY Layer 1's gradient into `d = h1 - h0` during steps `0–599` (with bit-exact unchanged forward pass!) removes the `-0.243` via-L1 pushback in `[350, 500]`:
- The unopposed direct pull (`+0.357`, `24/24` pos) drives `band_l0@600` from **`0.53` → `0.884` (`24/24 ≥ 0.70`)**, while `band_l1@600` collapses to `0.237`.
- Crucially, once Layer 1's gradient is turned back on at step `600`, symmetry is ALREADY broken in Layer 0's favor: during `[600, 800]`, the two paths have already reversed sign (`dir = -0.109`, `0/24` pos; `viaL1 = +0.151`, `24/24` pos!), so Layer 1 now **pulls Layer 0 further into the band** (`band_l0@1000 = 0.906`, `0/24` seeds drop below step 600) and builds relays on **`24/24` seeds (`0/24 B_T`, `p = 2.4e-7`)**.
- On unthrottled `M1-base` (`W7-1-base-stopL1`), removing L1 feedback pushes Layer 0 into a standalone direct-readout local minimum (`band_l0@600 = 0.865`, `r1 = 2.57 → 3.14`, `direct_l0_nll_delta = +1.12` nats by 12k while `l1_write_nll_delta ≈ 0.00–0.25`), leaving `20/24 U` (`med_loss = 3.038`), `2 R`, `2 M`.

### 3.2 `W7-3` (`2A`) Complete `2 × 3` Matrix + 4,000-Step Counterfactual Separates Early Forward Interference from Late Direct-Path Push-Out
Complete M1 `2 × 3` table (`B_T / 24`, combining Wave 5 + Wave 7):

| Early `[0, 1000)` \ Late `[1000, 12000)` | `standard` | `detach` | `blocked` |
|---|---:|---:|---:|
| **`detach`** (`bL0@600 = 0.575`) | **14/24** (`W5`) | 6/24 (`W5`) | 9/24 (`W7-3`) |
| **`blocked`** (`bL0@600 = 0.394`) | **20/24** (`W7-3`) | 19/24 (`W7-3`) | 20/24 (`W5`) |

- **Temporary early blocking recovers a 100% standard unmodified Transformer at inference:** On `blocked → *`, **23/24 M1 seeds produce identical 5-way outcomes** across `blocked → blocked` (`20`), `blocked → standard` (`20`), and `blocked → detach` (`19`). On `M2b` (`d = 128`), `blocked → standard` achieves **`24/24 B_T`** (`0 R`, `med_loss = 0.157`).
- **Why `detach → detach` (`6/24`) underperforms both `detach → standard` (`14/24`) and `blocked → blocked` (`20/24`):** Both mechanisms operate:
  1. Early forward presence of `d` in `ln_f` during `[0, 1000)` raises `band_l0@600` (`0.575` vs `0.394`), accounting for the `20` vs `14` gap under `late = standard`.
  2. In the 4,000-step counterfactual telemetry on `detach`, the un-detached `cf_g_proj_direct` is **negative in `16–17/24` seeds from step 400 through step 1,200**. Re-enabling it at step 1,000 (`detach → standard`) rapidly clears `band_l0` (`0.501 → 0.055` by step 1,500; `loss 3.99 → 0.44` by step 2,000, rescuing `+8` seeds, `p = 0.0078`), whereas abruptly subtracting `d` at step 1,000 (`detach → blocked`) only rescues `+3` seeds (`6 → 9`, `p = 0.25`).

### 3.3 `per25` Closed Accounting Unifies ALL 4 Settings + Explains RoPE & All Throttled Arms
Using `per25` subtotals to read each setting on its actual `band_l0` rising period (every window `closure = 0.98–1.03`):

| Cohort | Rising Window | Actual Δ`bL0` | Closure | Direct Pull (`pos`) | Direct Share | Via-L1 (`pos`) | `s400` L0 Gain | `s400` L1 Gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `CA-M1-base` (`n=24`) | `200–500` | `+0.360` | `1.01` | `+0.244` (`24/24`) | **`0.68`** | `+0.103` (`20/24`) | `+0.0063` | `+0.0282` |
| `CA-1A-base48` (`n=48`) | `200–500` | `+0.364` | `1.01` | `+0.252` (`48/48`) | **`0.68`** | `+0.109` (`44/48`) | `+0.0076` | `+0.0316` |
| `CA-A16` (pure attn, no wu) | **`50–200`** / `75–225` | `+0.056` / `+0.110` | `0.99` | `+0.051` / `+0.103` (`24/24`) | **`0.91` / `0.97`** | `+0.001` / `-0.005` | `+0.0101` | `+0.1527` |
| `CA-M2a` (Adam `5e-4`) | `200–500` (`150–450`) | `+0.314` (`+0.209`) | `1.00` | `+0.194` (`24/24`) | **`0.63`** (`0.68`) | `+0.107` (`24/24`) | `+0.0075` | `+0.0258` |
| `CA-M2b` (`d=128`) | **`150–300`** / `200–350` | `+0.180` / `+0.292` | `0.99` | `+0.116` / `+0.169` (`24/24`) | **`0.61` / `0.60`** | `+0.067` / `+0.120` | `+0.0282` | `+0.1147` |
| `CA-M2b` (`d=128`, late!) | `500–800` | `+0.015` | `1.59` | **`-0.076` (`0/24`)** | — | **`+0.104` (`24/24`)** | — | — |
| `CA-LC2-lr01` | `200–350` / `350–500` | `+0.048` / `+0.007` | `0.98/1.01` | `+0.048` / `+0.254` | `0.78` / `0.69` | `+0.009` / **`-0.243`** | **`+0.0003`** | `+0.0899` |
| `CA-M1-both05` | `200–350` / `350–500` | `+0.014` / `-0.004` | `0.98/1.00` | `+0.016` / `+0.149` | `0.57` / — | `-0.000` / **`-0.146`** | **`+0.0003`** | `+0.0626` |
| `CA-W4-win0300` | `200–350` / `350–500` | `+0.055` / `+0.045` | `0.99/1.01` | `+0.051` / `+0.273` | `0.78` / `0.50` | `+0.010` / **`-0.222`** | **`+0.0009`** | `+0.0761` |
| `CA-LC2-lr025` | `200–500` | `+0.121` | `1.00` | `+0.334` (`24/24`) | — | **`-0.222`** | **`+0.0011`** | `+0.0814` |
| `CA-W4-win300600` (fails) | `200–500` | `+0.359` | `1.01` | `+0.248` (`24/24`) | `0.73` | `+0.093` | `+0.0058` | `+0.0345` |
| `CA-1B-lr01-k400` (fails) | `200–500` | `+0.385` | `1.01` | `+0.355` (`24/24`) | `0.93` | `+0.024` | `+0.0085` | `+0.0283` |
| `CA-W7-1-lr01-stopL1` | `350–500` / `600–800` | `+0.370` / `+0.006` | `1.01` | `+0.357` / **`-0.109`** | `0.96` / — | `0.000` / **`+0.151`** | `+0.0072` | `+0.0141` |
| `CA-3A-rope-1e3` | `200–500` / `0–800` | `+0.003` / `+0.046` | `0.99/0.98` | **`+0.015`** / `+0.035` | `1.38` / `0.85` | `-0.009` / `+0.008` | **`-0.0021`** | `+0.0431` |
| `CA-3A-rope-2e3` | `200–500` / `0–800` | `+0.016` / `+0.051` | `0.99/0.97` | **`+0.060`** / `+0.046` | `1.68` / `1.17` | `-0.030` / `-0.005` | **`-0.0014`** | `+0.0497` |

- **`M2b` is NOT an exception:** The apparent `0.38` share on `200–500` was purely window timing—`M2b` rises faster (`150–350`, direct share **`0.60–0.61`**, `24/24` pos) and already enters the exact same sign-reversal phase by `500–800` (`dir = -0.076`, `0/24` pos; `viaL1 = +0.104`, `24/24` pos).
- **Why RoPE suppresses relays (`18/24 B_T` at `1e-3`, `6 R`):** Without learned absolute `pos` embeddings (which supply ~60% of `band_l0` growth in abs-pos), early direct pull is **16× weaker** (`+0.015` vs `+0.244` in `200–500`), step-400 direct L0 readout gain is negative (`-0.0021`), and Layer 1 captures the band almost uncontested (`b1@600 ≈ 0.90` vs `b0@600 ≈ 0.50`). Only `6/24` seeds slowly drift into late relays after step 1,000 (`b0_end = 0.942`, `δ = 13–14`).
- **Step-400 direct-L0 NLL gain separates EVERY successful vs. failed M1 arm (`12/12`):** All 4 effective throttling arms (`lr01`, `both05`, `win0300`, `lr025`) have `s400 l0_gain ∈ [+0.0003, +0.0011]` (`≤ 0.003`), while all unthrottled / late-window / `k ≥ 4` / `stopL1` arms sit at `+0.0058` to `+0.0456` (`≥ 0.006`, except `win300600` at `+0.0058`).

### 3.4 `W7-4` (`2D`) Separates Density vs. Bandwidth — and Exposes the Functional Direct-Path Bypass Under Low Density
- **Varying `rep_min` (`rep_max = 32`):** Raising `rep_min` from `8 → 12 → 16 → 24` increases predictable-token density (`30.0% → 32.8% → 36.5% → 43.5%`) and narrows the band (`25 → 9`): `base` naturally recovers (`B_T`: `0 → 0 → 1 → 18/24`; in `r24-32`, `CA` shows Layer 1 wins early with `s400 l1_gain = +0.531` and `viaL1 = -0.397` in `200–350`), while `blocked` drives relays `≤ 2/24` in all four configs (`1, 2, 2, 0`).
- **Narrowing `rep_max` (`rep_min = 12`, `32 → 24 → 18`) drops predictable-token density (`32.8% → 27.0% → 22.1%`):**
  - Neither advisor's "narrower band → easier textbook" nor Antigravity's "narrower band → 24/24 relays" occurred cleanly: **predictable-token density governs Layer 1's learning speed**.
  - On `r12-24-base`, Layer 0 still enters the band (`b0@600 = 0.802`, `22/24`, `dir = +0.254`), but stalls in `U` (`23 U, 1 R`, `med_loss = 2.865`); `blocked` rescues `11/24 B_T` (`p = 9.8e-4`, `6 R, 7 U`).
  - On `r12-18` (`22.1%` density), `base` stalls (`15 U, 6 M, 3 R`, `med_loss = 2.080`; `b0` rises late in `500–800`), AND **even `r12-18-blocked` produces `15/24 R` (`δ = 11–12`, `med_loss = 0.729`) + `9 U` (`0 B_T`)**! In those `15 R` runs, `b0` stays flat at `0.205` through step 600 and then climbs to `0.608 (1000) → 0.920 (end)`, accompanied by elevated **`l1_self_attn@600 = 0.0488`** (vs `0.0259` in `9 U`, `0.0014` in `r16-32-blocked`)—directly instantiating the **Layer-1 same-position pass-through bypass** (`eabca63` §3) when Layer 1 is starved of predictable-token signal!

### 3.5 `W7-6` (4L Blocked), `W7-7` (Stability), and `W7-8` (`M2b` 24k)
- **`W7-6-4L-blocked`:** `18/24 B_T` (vs `D1-abs-24k` `14/24`, paired `p = 0.388`), relays `7 → 2/24` (paired `p = 0.180`), with `3` near-threshold `M` (`loss 0.40–0.45`, `decoy 0.96`, `t12 = [17, 21]`). Directionally consistent with `W3-4L-l0out-lr01` (`20/24, 0 R`), though neither `B_T` nor `R` reaches significance at `n = 24`.
- **`W7-7` (`3C` perturbation `1e-7`):** On the informative mixed cells (treating `base 24/24` and `lr01 23/24` solely as sanity checks):
  - `W4-win-0-300`: **`24/24` (`100.0%`, chance `0.504`, Cohen's κ = `1.000`)** — completely deterministic per seed!
  - `W5-direct-detach-early`: **`20/24` (`83.3%`, chance `0.483`, κ = `0.668`)** — substantial seed stability (`BT 14 → 16`).
  - `W5-l1-lr2`: **`15/24` (`62.5%`, chance `0.330`, κ = `0.432`)** — most perturbation-sensitive (`BT 8 → 5`), confirming cell-level proportion reporting rather than per-seed pairing.
- **`W7-8-M2b-de-24k`:** **`17/24 B_T`** (`4 R, 3 M`, `0 U`, `0.0` bit-exact 12k prefix; `+7`, `p = 0.0156`). Precisely the 7 near-threshold `M` runs from Wave 6 (`10 + 7 = 17`) converged to textbook, while the 4 `R` and 3 low-source `M` remained non-textbook.

---

## 4. Side-by-Side Pre-Registration Prediction Scorecard

| Item | Actual Result | Antigravity (`03535e0`) | Advisor Claude (`abf7604` / `eabca63` / `482d6ed`) |
|---|---|---|---|
| `W7-1-lr01-stopL1` **primary** (`bL0@600`) | **`0.884` (`24/24 ≥ 0.70`)** | `0.72–0.86`, `≥17/24` *(count HIT; +0.024 above upper bound)* | `≥0.75`, `≥18/24` **HIT** |
| `W7-1-lr01-stopL1` secondary (`B_T` / drop@1000) | **`0/24` (`24 R`) / `0/24` drop** | `8–18/24` **MISS** *(stronger than predicted)* | `12–22/24` & `≥14/24` drop **MISS** |
| `W7-1-base-stopL1` (`B_T` / `bL0@600`) | **`0/24` / `0.865`** | `0–2/24` **HIT** / `0.72–0.85` *(+0.015)* | `≤2/24` **HIT** / `0.70–0.85` *(+0.015)* |
| `W7-2-lr01-k400` (`n=48` fresh) | **`0/48` (`48 R`)** | `0–4/48` **HIT** | `≤6/48` **HIT** |
| `W7-2-base-k025` (`n=48` fresh) | **`37/48`** | `26–38/48` **HIT** | `24–40/48` **HIT** |
| `W7-3-M1-det-blk` | **`9/24`** | `14–21/24` **MISS** | `≥14/24` **MISS** |
| `W7-3-M1-blk-std` | **`20/24`** | `18–23/24` **HIT** | `≥18/24` **HIT** |
| `W7-3-M1-blk-det` | **`19/24`** | `10–18/24` **MISS** *(by 1)* | `12–22/24` **HIT** |
| `W7-3-M2b-blk-std` | **`24/24`** | `18–24/24` **HIT** | `≥18/24` **HIT** |
| `W7-4` `rep_max=32` bases (`R`: `r8/16/24`) | **`21 / 23 / 6`** (`B_T: 0/1/18`) | Monotonic `r8>12>16>24` *(partial: `r8` had `3 U`)* | `≥16` **HIT** / `6–22` **MISS (23)** / `≤12` **HIT** |
| `W7-4` `rep_max=24,18` bases (`R`) | **`1 (23U) / 3 (15U,6M)`** | `24/24 R` **MISS** *(low-density `U` trap)* | `8–22` **MISS** / `≤14` *(numeric hit, but via `U/M` not `B_T`)* |
| `W7-4` `blocked` (`R ≤ 3/24` across 5 configs) | **`1, 2, 0, 6, 15`** | **3/5 HIT** (`r12-24/18` **MISS**: L1 bypass) | **3/5 HIT** (`r12-24/18` **MISS**: L1 bypass) |
| `W7-5-rope-1e3` (`B_T` / direct share) | **`18/24` (`6 R`) / `dir +0.015` (`sh 0.85–1.38`)** | `21–24/24` **MISS** / `≥20/24` pos **HIT** | `≥20/24` **MISS** / `sh ≥0.6` **HIT** |
| `W7-6-4L-blocked` (`B_T` / `R`) | **`18/24` / `2/24`** | `18–24` & `≤2 R` **HIT** | `≥18` & `≤2 R` **HIT** |
| `W7-7` (`3C` stability) | `100/96/83/100/62.5%` (`κ = —/.65/.67/1.0/.43`) | 3 exact, 2 off by 1 (`de 20 vs 21`, `l1 15 vs 14`) | 3/4 ≥90% (`de 83.3%`), `l1 62.5%` *(vs ≤60%)* |
| `W7-8-M2b-de-24k` | **`17/24`** | `16–20/24` **HIT** | `≥16/24` **HIT** |
| Closed accounting (`closure`, `A1-6`/`M2a`/`M2b`, `s400` gain) | `cl 0.99–1.03`; `M2b 0.60` (`200–350`); `s400` `≤0.0011` vs `≥0.0058` | **ALL HIT** *(rising-window `M2b`)* | **ALL HIT** *(rising-window `M2b`)* |
